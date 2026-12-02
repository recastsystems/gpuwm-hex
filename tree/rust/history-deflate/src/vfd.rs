//! `gpuwm_direct`: an HDF5 file driver (a VFD plugin) with the `sec2` driver's semantics, whose large writes go to
//! the disk with `O_DIRECT` and no page cache.
//!
//! THE COST THIS REMOVES (hex history speed, second pass, 27 Nov 2026).  After the first pass a 15 km L127 history
//! frame (13.5 GB file) spent about 70 s of its 80 to 88 s on the RTX 5090 host inside HDF5's buffered `pwrite`: the user's
//! memory cgroup sits at its limit, so every page-cache page the history file takes is reclaimed from somewhere
//! first, and the dirty pages wait for writeback.  `O_DIRECT` writes of the same bytes do neither.
//!
//! WHAT IT IS.  The driver keeps every rule of HDF5 2.2.0's `H5FDsec2.c` that decides a byte or an address of the
//! file: the same feature flags (so the library aggregates and accumulates metadata, sieves raw data and places
//! every object exactly as with `sec2`), no superblock driver block, the same end-of-address and end-of-file
//! bookkeeping, the same truncation at close, the same zero fill past the end on a read.  Only how a write reaches
//! the disk differs, and no byte of the file passes through the page cache:
//! - a write of at least `GPUWM_HEX_HISTORY_DIRECT_MIN_KIB` (default 1024) has its 4 KiB-aligned body copied to a
//!   reused aligned buffer and written by one of `GPUWM_HEX_HISTORY_DIRECT_WRITES` (default 8) threads with
//!   `O_DIRECT`, at most `GPUWM_HEX_HISTORY_DIRECT_QUEUE_MIB` (default 1024) in flight;
//! - every other write, and the unaligned head and tail of a large one, is applied to whole pages held in memory
//!   (each read from the file once), which are written with `O_DIRECT` at close, or when more than
//!   `GPUWM_HEX_HISTORY_DIRECT_SMALL_MIB` (default 128) are held.  A buffered write would take the inode's lock, which
//!   waits behind every direct write in flight: 45 s of a 15 km frame on the RTX 5090 host.
//! The caller's buffer is free when the call returns, as with `sec2`.  Any read, held page or direct write that
//! touches a page of a write still in flight waits for it first, a read is given the held pages over the disk, a
//! direct body drops the held pages it replaces, and close (and a truncate that shrinks the file) writes the held
//! pages and waits for every write, so every reader of the file, HDF5 included, sees `sec2`'s bytes.  The file is extended ahead of the writes
//! (sparse) in growing steps and cut back to `sec2`'s length at truncate and close.
//!
//! The file system must take `O_DIRECT` (ext4, xfs): each file opened for writing first rewrites its own first page
//! with one 4 KiB-aligned `O_DIRECT` write (the same bytes, its length restored).  Where the open or that write is
//! refused, every write of that file is buffered and the driver is `sec2`; the refusal is counted with its errno
//! (`hex_vfd_more`).  HDF5 loads the driver from `HDF5_PLUGIN_PATH` when `HDF5_DRIVER=gpuwm_direct`
//! (`hexcore.history_direct`, the writer processes only).
//!
//! MEMORY.  Every aligned buffer (queued, being written, free for reuse, or being filled) comes from one pool of at
//! most `GPUWM_HEX_HISTORY_DIRECT_QUEUE_MIB` bytes, counted at each buffer's full allocated size; the held pages add
//! at most `GPUWM_HEX_HISTORY_DIRECT_SMALL_MIB` and one small write.  A write whose aligned buffer cannot be
//! allocated, even with every other buffer given back, goes through the page cache as `sec2` writes it (counted:
//! `hex_vfd_more`), never failing the frame or the process; no callback lets a panic reach HDF5.
//!
//! `H5FDsec2.c` is Copyright by The HDF Group, under the BSD-3-Clause-style HDF5 licence; the semantics above are
//! taken from it and the code here is written fresh.  The structure layouts follow HDF5 2.2.0 `H5FDdevelop.h`
//! (`H5FD_CLASS_VERSION` 1; identical to 1.14.6).

use std::alloc::{alloc, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CStr};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

type Hid = i64;
type Haddr = u64;
type Herr = c_int;
const FAIL: Herr = -1;
const SUCCEED: Herr = 0;
const HADDR_UNDEF: Haddr = u64::MAX;
const MAXADDR: Haddr = (1u64 << 63) - 1;
const O_DIRECT: c_int = 0o40000; // x86_64 and aarch64 Linux
const LOCK_SH: c_int = 1;
const LOCK_EX: c_int = 2;
const LOCK_NB: c_int = 4;
const LOCK_UN: c_int = 8;
const ENOSYS: i32 = 38;
const ENOMEM: i32 = 12;
const EIO: i32 = 5;
const ALIGN: u64 = 4096;
const H5F_ACC_RDWR: c_uint = 0x0001;
const H5F_ACC_TRUNC: c_uint = 0x0002;
const H5F_ACC_EXCL: c_uint = 0x0004;
const H5F_ACC_CREAT: c_uint = 0x0010;
const H5F_CLOSE_WEAK: c_int = 1;
const H5FD_CTL_FAIL_IF_UNKNOWN_FLAG: u64 = 0x0001;
const H5PL_TYPE_VFD: c_int = 2;
/// A driver value of our own (user drivers start at 256, H5FDpublic.h `H5_VFD_RESERVED`).
const GPUWM_DIRECT_VALUE: c_int = 0x2a51;
// H5FD_mem_t
const MEM_SUPER: c_int = 1;
const MEM_DRAW: c_int = 3;
// sec2's feature flags (H5FDsec2.c H5FD__sec2_query, HDF5 2.2.0)
const FEAT_AGGREGATE_METADATA: c_ulong = 0x0001;
const FEAT_ACCUMULATE_METADATA: c_ulong = 0x0002 | 0x0004;
const FEAT_DATA_SIEVE: c_ulong = 0x0008;
const FEAT_AGGREGATE_SMALLDATA: c_ulong = 0x0010;
const FEAT_POSIX_COMPAT_HANDLE: c_ulong = 0x0080;
const FEAT_SUPPORTS_SWMR_IO: c_ulong = 0x1000;
const FEAT_DEFAULT_VFD_COMPATIBLE: c_ulong = 0x8000;

extern "C" {
    fn flock(fd: c_int, operation: c_int) -> c_int;
}

/// `struct H5FD_t` (H5FDdevelop.h): the library fills it after `open`.
#[repr(C)]
pub struct H5fdPub {
    driver_id: Hid,
    cls: *const H5fdClass,
    fileno: c_ulong,
    access_flags: c_uint,
    feature_flags: c_ulong,
    maxaddr: Haddr,
    base_addr: Haddr,
    threshold: u64,
    alignment: u64,
    paged_aggr: bool,
}

type Unused = Option<unsafe extern "C" fn()>;

/// `H5FD_class_t` (H5FDdevelop.h, H5FD_CLASS_VERSION 0x01).
#[repr(C)]
pub struct H5fdClass {
    version: c_uint,
    value: c_int,
    name: *const c_char,
    maxaddr: Haddr,
    fc_degree: c_int,
    terminate: Unused,
    sb_size: Unused,
    sb_encode: Unused,
    sb_decode: Unused,
    fapl_size: usize,
    fapl_get: Unused,
    fapl_copy: Unused,
    fapl_free: Unused,
    dxpl_size: usize,
    dxpl_copy: Unused,
    dxpl_free: Unused,
    open: Option<unsafe extern "C" fn(*const c_char, c_uint, Hid, Haddr) -> *mut H5fdPub>,
    close: Option<unsafe extern "C" fn(*mut H5fdPub) -> Herr>,
    cmp: Option<unsafe extern "C" fn(*const H5fdPub, *const H5fdPub) -> c_int>,
    query: Option<unsafe extern "C" fn(*const H5fdPub, *mut c_ulong) -> Herr>,
    get_type_map: Unused,
    alloc: Unused,
    free: Unused,
    get_eoa: Option<unsafe extern "C" fn(*const H5fdPub, c_int) -> Haddr>,
    set_eoa: Option<unsafe extern "C" fn(*mut H5fdPub, c_int, Haddr) -> Herr>,
    get_eof: Option<unsafe extern "C" fn(*const H5fdPub, c_int) -> Haddr>,
    get_handle: Option<unsafe extern "C" fn(*mut H5fdPub, Hid, *mut *mut c_void) -> Herr>,
    read: Option<unsafe extern "C" fn(*mut H5fdPub, c_int, Hid, Haddr, usize, *mut c_void) -> Herr>,
    write: Option<unsafe extern "C" fn(*mut H5fdPub, c_int, Hid, Haddr, usize, *const c_void) -> Herr>,
    read_vector: Unused,
    write_vector: Unused,
    read_selection: Unused,
    write_selection: Unused,
    flush: Unused,
    truncate: Option<unsafe extern "C" fn(*mut H5fdPub, Hid, bool) -> Herr>,
    lock: Option<unsafe extern "C" fn(*mut H5fdPub, bool) -> Herr>,
    unlock: Option<unsafe extern "C" fn(*mut H5fdPub) -> Herr>,
    del: Option<unsafe extern "C" fn(*const c_char, Hid) -> Herr>,
    ctl: Option<unsafe extern "C" fn(*mut H5fdPub, u64, u64, *const c_void, *mut *mut c_void) -> Herr>,
    fl_map: [c_int; 7],
}

struct ClassCell(H5fdClass);
unsafe impl Sync for ClassCell {}

static NAME: &[u8] = b"gpuwm_direct\0";

static CLASS: ClassCell = ClassCell(H5fdClass {
    version: 1,
    value: GPUWM_DIRECT_VALUE,
    name: NAME.as_ptr() as *const c_char,
    maxaddr: MAXADDR,
    fc_degree: H5F_CLOSE_WEAK,
    terminate: None,
    sb_size: None,
    sb_encode: None,
    sb_decode: None,
    fapl_size: 0,
    fapl_get: None,
    fapl_copy: None,
    fapl_free: None,
    dxpl_size: 0,
    dxpl_copy: None,
    dxpl_free: None,
    open: Some(vfd_open),
    close: Some(vfd_close),
    cmp: Some(vfd_cmp),
    query: Some(vfd_query),
    get_type_map: None,
    alloc: None,
    free: None,
    get_eoa: Some(vfd_get_eoa),
    set_eoa: Some(vfd_set_eoa),
    get_eof: Some(vfd_get_eof),
    get_handle: Some(vfd_get_handle),
    read: Some(vfd_read),
    write: Some(vfd_write),
    read_vector: None,
    write_vector: None,
    read_selection: None,
    write_selection: None,
    flush: None,
    truncate: Some(vfd_truncate),
    lock: Some(vfd_lock),
    unlock: Some(vfd_unlock),
    del: Some(vfd_delete),
    ctl: Some(vfd_ctl),
    // H5FD_FLMAP_DICHOTOMY
    fl_map: [MEM_SUPER, MEM_SUPER, MEM_SUPER, MEM_DRAW, MEM_DRAW, MEM_SUPER, MEM_SUPER],
});

/// HDF5's plugin entry points (H5PLextern.h): this library is a VFD plugin named `gpuwm_direct`.
#[no_mangle]
pub extern "C" fn H5PLget_plugin_type() -> c_int {
    H5PL_TYPE_VFD
}

#[no_mangle]
pub extern "C" fn H5PLget_plugin_info() -> *const c_void {
    &CLASS.0 as *const H5fdClass as *const c_void
}

// ------------------------------------------------------------------------------------------------- counters
static OPENS: AtomicU64 = AtomicU64::new(0);
static DIRECT_OPENS: AtomicU64 = AtomicU64::new(0);
static DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);
static DIRECT_WRITES: AtomicU64 = AtomicU64::new(0);
static BUFFERED_BYTES: AtomicU64 = AtomicU64::new(0);
static BUFFERED_WRITES: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static DISK_NS: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static LAST_ERRNO: AtomicU64 = AtomicU64::new(0);
// Where HDF5's own thread spends a direct write (hex_vfd_times).
static COPY_NS: AtomicU64 = AtomicU64::new(0);
static SETLEN_NS: AtomicU64 = AtomicU64::new(0);
static BUFFERED_NS: AtomicU64 = AtomicU64::new(0);
static BUFFER_ALLOCS: AtomicU64 = AtomicU64::new(0);
static SMALL_LOADS: AtomicU64 = AtomicU64::new(0);
static SMALL_PAGES: AtomicU64 = AtomicU64::new(0);
static SMALL_FLUSH_NS: AtomicU64 = AtomicU64::new(0);
static READS: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static READ_NS: AtomicU64 = AtomicU64::new(0);
static WRITE_CALL_NS: AtomicU64 = AtomicU64::new(0);
static TRUNCATE_NS: AtomicU64 = AtomicU64::new(0);
// hex_vfd_more
static REFUSED_OPENS: AtomicU64 = AtomicU64::new(0);
static REFUSED_ERRNO: AtomicU64 = AtomicU64::new(0);
static POOL_PEAK: AtomicU64 = AtomicU64::new(0);
static NOMEM: AtomicU64 = AtomicU64::new(0);
static NOMEM_BUFFERED: AtomicU64 = AtomicU64::new(0);

/// Five more counters (`out` holds 5 u64): files opened for writing whose disk refused the `O_DIRECT` open or the
/// first page's direct write (each written as `sec2` writes it), the errno of the last such refusal, the most bytes
/// of aligned buffers the pool of one file held at once (allocated size, since this process loaded the driver),
/// buffer allocations refused for want of memory, and the writes that went through the page cache for that reason.
/// Returns 5.
///
/// THE BREAKAGE THE LAST ONE PREVENTS (check 2 and its rerun, 27 Nov 2026): no memory for a buffer first aborted
/// the writer (a panic in HDF5's callback); failing that write with ENOMEM instead let the failure reach HDF5's
/// close, and netCDF's report of the objects still open after a failed close crashed the writer (SIGSEGV in
/// `H5Iget_name` from `reportopenobjects`).  Such a write is now written as `sec2` writes it: the same bytes.
#[no_mangle]
pub unsafe extern "C" fn hex_vfd_more(out: *mut u64) -> c_int {
    let values = [
        REFUSED_OPENS.load(Ordering::Relaxed),
        REFUSED_ERRNO.load(Ordering::Relaxed),
        POOL_PEAK.load(Ordering::Relaxed),
        NOMEM.load(Ordering::Relaxed),
        NOMEM_BUFFERED.load(Ordering::Relaxed),
    ];
    if !out.is_null() {
        std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
    }
    values.len() as c_int
}

/// A failure the driver returns to HDF5: counted, with its errno (HDF5 itself says only "HDF error").
fn note_error(code: i32) {
    ERRORS.fetch_add(1, Ordering::Relaxed);
    LAST_ERRNO.store(code as u64, Ordering::Relaxed);
}

/// Run a callback's body; a panic in it becomes a failed call (EIO), never an abort of the writer process.
/// THE BREAKAGE THIS PREVENTS (check 2, 27 Nov 2026): a panic inside HDF5's callback cannot unwind through C, and
/// the whole writer aborted (rc -6), failing every frame in flight.
fn shield<T>(fail: T, body: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(_) => {
            note_error(EIO);
            set_errno(EIO);
            fail
        }
    }
}

/// Twelve more counters (`out` holds 12 u64): nanoseconds HDF5's thread spent copying direct bodies into aligned
/// buffers (allocation included), nanoseconds it spent extending the file ahead (`set_eoa`), nanoseconds applying
/// small writes to held pages (on a file system without `O_DIRECT`: in buffered writes), aligned buffers allocated
/// (the rest were reused), held pages first read from the file, held pages written with `O_DIRECT`, nanoseconds
/// spent queueing them, HDF5's reads, their bytes and nanoseconds, nanoseconds in HDF5's writes (all of them), and
/// nanoseconds in truncate.  Returns 12.
#[no_mangle]
pub unsafe extern "C" fn hex_vfd_times(out: *mut u64) -> c_int {
    let values = [
        COPY_NS.load(Ordering::Relaxed),
        SETLEN_NS.load(Ordering::Relaxed),
        BUFFERED_NS.load(Ordering::Relaxed),
        BUFFER_ALLOCS.load(Ordering::Relaxed),
        SMALL_LOADS.load(Ordering::Relaxed),
        SMALL_PAGES.load(Ordering::Relaxed),
        SMALL_FLUSH_NS.load(Ordering::Relaxed),
        READS.load(Ordering::Relaxed),
        READ_BYTES.load(Ordering::Relaxed),
        READ_NS.load(Ordering::Relaxed),
        WRITE_CALL_NS.load(Ordering::Relaxed),
        TRUNCATE_NS.load(Ordering::Relaxed),
    ];
    if !out.is_null() {
        std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
    }
    values.len() as c_int
}

/// The driver's counters since this process loaded it: opens, opens with O_DIRECT, direct bytes and writes,
/// buffered bytes and writes, nanoseconds HDF5 waited on direct writes, nanoseconds the direct writes took on the
/// disk threads, errors, last errno.  `out` holds 10 u64.  Returns 10.
#[no_mangle]
pub unsafe extern "C" fn hex_vfd_stats(out: *mut u64) -> c_int {
    let values = [
        OPENS.load(Ordering::Relaxed),
        DIRECT_OPENS.load(Ordering::Relaxed),
        DIRECT_BYTES.load(Ordering::Relaxed),
        DIRECT_WRITES.load(Ordering::Relaxed),
        BUFFERED_BYTES.load(Ordering::Relaxed),
        BUFFERED_WRITES.load(Ordering::Relaxed),
        WAIT_NS.load(Ordering::Relaxed),
        DISK_NS.load(Ordering::Relaxed),
        ERRORS.load(Ordering::Relaxed),
        LAST_ERRNO.load(Ordering::Relaxed),
    ];
    if !out.is_null() {
        std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
    }
    values.len() as c_int
}

/// The driver's class, for a caller that registers it itself (`H5FDregister`), e.g. a test.
#[no_mangle]
pub extern "C" fn hex_vfd_class() -> *const c_void {
    H5PLget_plugin_info()
}

/// Adds the time since its start to a counter when dropped (every return of a call).
struct Elapsed(&'static AtomicU64, Instant);
impl Drop for Elapsed {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

// ------------------------------------------------------------------------------------------------- disk threads
/// A page-aligned buffer of `cap` bytes, `len` of them in use.  Buffers are reused across writes (`Pool::buffer`):
/// a fresh allocation per chunk faulted in 13.5 GB of new pages a 15 km frame, each one reclaimed from the user's
/// memory cgroup first (the RTX 5090 host, 27 Nov 2026).
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}
unsafe impl Send for AlignedBuf {}

/// Buffers are allocated in whole steps of this, so chunks of nearby sizes share them.
const BUFFER_STEP: usize = 4 << 20;

impl AlignedBuf {
    /// The allocated size of a pool buffer for `len` bytes.
    fn cap_for(len: usize) -> usize {
        len.max(1).div_ceil(BUFFER_STEP) * BUFFER_STEP
    }
    /// A pool buffer, or None when the memory is not there (the caller fails the write with ENOMEM).
    fn new(len: usize) -> Option<AlignedBuf> {
        let buffer = AlignedBuf::exact(len, AlignedBuf::cap_for(len))?;
        BUFFER_ALLOCS.fetch_add(1, Ordering::Relaxed);
        Some(buffer)
    }
    fn exact(len: usize, cap: usize) -> Option<AlignedBuf> {
        #[cfg(test)]
        if tests::refuse_this_allocation() {
            NOMEM.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let layout = Layout::from_size_align(cap, ALIGN as usize).ok()?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            NOMEM.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(AlignedBuf { ptr, len, cap })
    }
    fn slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, ALIGN as usize).expect("layout");
        unsafe { dealloc(self.ptr, layout) };
    }
}

#[derive(Default)]
struct Pending {
    ranges: Vec<(u64, u64, u64)>, // [start, end), id
    bytes: u64,
    error: Option<i32>,
    next_id: u64,
}

/// The pool's buffers that are not in flight, and the allocated bytes of every pool buffer alive.
#[derive(Default)]
struct Store {
    free: Vec<AlignedBuf>,
    allocated: u64,
}

struct Disk {
    state: Mutex<Pending>,
    cond: Condvar,
    /// Buffers whose writes are done, for the next writes.  THE BREAKAGE THIS PREVENTS (check 2, 27 Nov 2026): the
    /// queue counted bytes in use while every buffer is rounded up to 4 MiB, and the free list kept as much again, so
    /// the printed 2.2 GiB could be passed.  One pool now holds every buffer, counted at its allocated size.
    store: Mutex<Store>,
    returned: Condvar,
}

impl Disk {
    /// Wait until no direct write still in flight touches [start, end).
    fn wait_overlap(&self, start: u64, end: u64) {
        let began = Instant::now();
        let mut state = self.state.lock().unwrap();
        while state.ranges.iter().any(|&(s, e, _)| s < end && start < e) {
            state = self.cond.wait(state).unwrap();
        }
        drop(state);
        WAIT_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    fn wait_all(&self) -> Option<i32> {
        let began = Instant::now();
        let mut state = self.state.lock().unwrap();
        while !state.ranges.is_empty() {
            state = self.cond.wait(state).unwrap();
        }
        WAIT_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        state.error
    }

    fn error(&self) -> Option<i32> {
        self.state.lock().unwrap().error
    }

    fn in_flight(&self) -> usize {
        self.state.lock().unwrap().ranges.len()
    }

    /// A buffer goes back to the pool (its write is done, or it was never queued).
    fn give_back(&self, buffer: AlignedBuf) {
        self.store.lock().unwrap().free.push(buffer);
        self.returned.notify_all();
    }
}

struct Pool {
    disk: Arc<Disk>,
    sender: Option<SyncSender<(u64, u64, AlignedBuf)>>,
    threads: Vec<JoinHandle<()>>,
    cap: u64,
}

impl Pool {
    /// The disk threads for one file, or None when a thread cannot be started (the file is then written as `sec2`
    /// writes it, never by aborting the process).
    fn new(file: Arc<File>, threads: usize, cap: u64) -> Option<Pool> {
        let disk = Arc::new(Disk {
            state: Mutex::new(Pending::default()),
            cond: Condvar::new(),
            store: Mutex::new(Store::default()),
            returned: Condvar::new(),
        });
        let (sender, receiver) = sync_channel::<(u64, u64, AlignedBuf)>(threads * 4);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut handles = Vec::new();
        for k in 0..threads {
            let (disk, file, receiver) = (disk.clone(), file.clone(), receiver.clone());
            let spawned = std::thread::Builder::new().name(format!("hex-vfd-direct-{k}")).spawn(move || loop {
                let job = receiver.lock().unwrap().recv();
                let Ok((id, offset, buffer)) = job else { return };
                let began = Instant::now();
                let result = file.write_all_at(buffer.slice(), offset);
                DISK_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let (len, cap) = (buffer.len as u64, buffer.cap as u64);
                // Back to the pool before the range is cleared: once nothing is in flight, every buffer is home.
                disk.give_back(buffer);
                let mut state = disk.state.lock().unwrap();
                if let Err(error) = result {
                    let code = error.raw_os_error().unwrap_or(EIO);
                    note_error(code);
                    state.error.get_or_insert(code);
                } else {
                    DIRECT_BYTES.fetch_add(len, Ordering::Relaxed);
                    DIRECT_WRITES.fetch_add(1, Ordering::Relaxed);
                }
                state.ranges.retain(|&(_, _, i)| i != id);
                state.bytes -= cap;
                drop(state);
                disk.cond.notify_all();
            });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => {
                    drop(sender);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return None;
                }
            }
        }
        Some(Pool { disk, sender: Some(sender), threads: handles, cap })
    }

    /// An aligned buffer of at least `len` bytes from the pool: the smallest free one that fits, else a new one
    /// while the pool's allocated bytes stay within its cap (else free buffers are given back, else this waits for
    /// a write in flight to finish -- the queue's room).  Err(ENOMEM) when the memory is not there even with every
    /// other buffer given back.
    fn buffer(&self, len: usize) -> Result<AlignedBuf, i32> {
        let need = AlignedBuf::cap_for(len) as u64;
        let began = Instant::now();
        let mut waited = false;
        let done = |waited: bool| {
            if waited {
                WAIT_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        };
        let mut store = self.disk.store.lock().unwrap();
        loop {
            let mut best: Option<usize> = None;
            for (k, held) in store.free.iter().enumerate() {
                if held.cap >= len && best.map_or(true, |b| held.cap < store.free[b].cap) {
                    best = Some(k);
                }
            }
            if let Some(k) = best {
                let mut buffer = store.free.swap_remove(k);
                buffer.len = len;
                done(waited);
                return Ok(buffer);
            }
            if store.allocated == 0 || store.allocated + need <= self.cap {
                if let Some(buffer) = AlignedBuf::new(len) {
                    store.allocated += buffer.cap as u64;
                    POOL_PEAK.fetch_max(store.allocated, Ordering::Relaxed);
                    done(waited);
                    return Ok(buffer);
                }
                // No memory: give every free buffer back and try again, then wait for the writes in flight.
                if !store.free.is_empty() {
                    let freed: u64 = store.free.drain(..).map(|b| b.cap as u64).sum();
                    store.allocated -= freed;
                    continue;
                }
                if store.allocated == 0 {
                    done(waited);
                    return Err(ENOMEM);
                }
            } else if !store.free.is_empty() {
                // None fits and the pool is at its cap: the smallest free one goes, to make room.
                let smallest = (0..store.free.len()).min_by_key(|&k| store.free[k].cap).unwrap();
                let buffer = store.free.swap_remove(smallest);
                store.allocated -= buffer.cap as u64;
                continue;
            }
            if self.disk.in_flight() == 0 {
                // Nothing will come back (a buffer was dropped outside the pool): the count is stale, not memory.
                store.allocated = store.free.iter().map(|b| b.cap as u64).sum();
                continue;
            }
            waited = true;
            store = self.disk.returned.wait(store).unwrap();
        }
    }

    /// Queue `buffer` for [offset, offset + len): waits for older writes of those pages (and, for a buffer larger
    /// than the pool, for the queue to empty).  On an error the buffer goes back to the pool.
    fn submit(&self, offset: u64, buffer: AlignedBuf) -> Result<(), i32> {
        let end = offset + buffer.len as u64;
        self.disk.wait_overlap(offset, end);
        let began = Instant::now();
        let id;
        {
            let mut state = self.disk.state.lock().unwrap();
            while state.bytes > 0 && state.bytes + buffer.cap as u64 > self.cap {
                state = self.disk.cond.wait(state).unwrap();
            }
            if let Some(code) = state.error {
                drop(state);
                self.disk.give_back(buffer);
                return Err(code);
            }
            id = state.next_id;
            state.next_id += 1;
            state.ranges.push((offset, end, id));
            state.bytes += buffer.cap as u64;
        }
        WAIT_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Err(std::sync::mpsc::SendError((_, _, buffer))) = self.sender.as_ref().unwrap().send((id, offset, buffer)) {
            let mut state = self.disk.state.lock().unwrap();
            state.ranges.retain(|&(_, _, i)| i != id);
            state.bytes -= buffer.cap as u64;
            drop(state);
            self.disk.give_back(buffer);
            self.disk.cond.notify_all();
            return Err(EIO);
        }
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sender.take();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

// ------------------------------------------------------------------------------------------------- the file
#[repr(C)]
struct DirectFile {
    public: H5fdPub,
    file: File,
    pool: Option<Pool>,
    eoa: Haddr,
    eof: Haddr,
    /// The length `sec2` would have left on the disk (its writes, its truncations); the physical length can run
    /// ahead of it (direct writes go into a file extended to the end of address space) and is cut back to it.
    sec2_len: u64,
    physical_len: u64,
    device: u64,
    inode: u64,
    min_direct: u64,
    extend_step: u64,
    /// Small writes, and the unaligned ends of large ones, held as whole pages until `flush_small` writes them with
    /// `O_DIRECT` (each page holds what the file holds there with these writes applied).  THE BREAKAGE THIS
    /// PREVENTS: a buffered write to the file takes the inode's lock, which waits for every `O_DIRECT` write in flight
    /// -- 0.25 to 0.8 s each on the RTX 5090 host (probe rows, 27 Nov 2026) -- and the 2,199 small writes of a 15 km frame
    /// took 45 s that way.  At most `small_cap` bytes are held; past it, and at close, they are written.
    small: BTreeMap<u64, Box<[u8]>>,
    small_cap: usize,
    fd: c_int,
}

fn set_errno(code: i32) {
    extern "C" {
        fn __errno_location() -> *mut c_int;
    }
    unsafe { *__errno_location() = code };
}

/// Whether this file's disk takes a 4 KiB-aligned `O_DIRECT` write: the file's first page is read and written back
/// with `O_DIRECT` (zeros past the end, then the length is restored), so no byte of the file changes.  Some(errno)
/// when it is refused.  THE BREAKAGE THIS PREVENTS (check 2, 27 Nov 2026): the writer's probe wrote in the temporary
/// folder (tmpfs on the RTX 5090 host), not on the history folder's disk; a history disk that opens `O_DIRECT` but refuses
/// 4 KiB-aligned writes would have failed every frame with no fallback.
fn direct_refusal(file: &File, direct: &File, _path: &str) -> Option<i32> {
    #[cfg(test)]
    if _path.contains(".refuse-direct") {
        return Some(22); // EINVAL, as a disk with larger alignment says
    }
    let length = match file.metadata() {
        Ok(meta) => meta.len(),
        Err(error) => return Some(error.raw_os_error().unwrap_or(EIO)),
    };
    let Some(mut page) = AlignedBuf::exact(PAGE, PAGE) else { return Some(ENOMEM) };
    let bytes = unsafe { std::slice::from_raw_parts_mut(page.ptr, PAGE) };
    bytes.fill(0);
    let mut done = 0usize;
    while done < PAGE {
        match file.read_at(&mut bytes[done..], done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Some(error.raw_os_error().unwrap_or(EIO)),
        }
    }
    page.len = PAGE;
    let refused = match direct.write_at(page.slice(), 0) {
        Ok(n) if n == PAGE => None,
        Ok(_) => Some(EIO),
        Err(error) => Some(error.raw_os_error().unwrap_or(EIO)),
    };
    if length < PAGE as u64 {
        if let Err(error) = file.set_len(length) {
            return Some(error.raw_os_error().unwrap_or(EIO));
        }
    }
    refused
}

unsafe extern "C" fn vfd_open(name: *const c_char, flags: c_uint, fapl: Hid, maxaddr: Haddr) -> *mut H5fdPub {
    shield(std::ptr::null_mut(), || open_file(name, flags, fapl, maxaddr))
}

unsafe fn open_file(name: *const c_char, flags: c_uint, _fapl: Hid, maxaddr: Haddr) -> *mut H5fdPub {
    if name.is_null() || maxaddr == 0 || maxaddr == HADDR_UNDEF || maxaddr > MAXADDR {
        return std::ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(name).to_str() else { return std::ptr::null_mut() };
    if path.is_empty() {
        return std::ptr::null_mut();
    }
    let rdwr = flags & H5F_ACC_RDWR != 0;
    let mut options = OpenOptions::new();
    options.read(true).write(rdwr).mode(0o666);
    // sec2: O_RDWR or O_RDONLY, with O_TRUNC, O_CREAT, O_EXCL as asked.
    let mut extra = 0;
    if flags & H5F_ACC_TRUNC != 0 {
        extra |= 0o1000; // O_TRUNC
    }
    if flags & H5F_ACC_CREAT != 0 {
        extra |= 0o100; // O_CREAT
    }
    if flags & H5F_ACC_EXCL != 0 {
        extra |= 0o200; // O_EXCL
    }
    options.custom_flags(extra);
    let file = match options.open(path) {
        Ok(file) => file,
        Err(error) => {
            set_errno(error.raw_os_error().unwrap_or(5));
            return std::ptr::null_mut();
        }
    };
    let Ok(meta) = file.metadata() else { return std::ptr::null_mut() };
    OPENS.fetch_add(1, Ordering::Relaxed);
    let pool = if rdwr {
        // A file system that refuses the O_DIRECT open or its first aligned page: every write is buffered, as sec2.
        let refused = |code: i32| {
            REFUSED_OPENS.fetch_add(1, Ordering::Relaxed);
            REFUSED_ERRNO.store(code as u64, Ordering::Relaxed);
            None
        };
        match OpenOptions::new().write(true).custom_flags(O_DIRECT).open(path) {
            Ok(direct) => match direct_refusal(&file, &direct, path) {
                Some(code) => refused(code),
                None => {
                    let threads = env_u64("GPUWM_HEX_HISTORY_DIRECT_WRITES", 8).clamp(1, 64) as usize;
                    let cap = env_u64("GPUWM_HEX_HISTORY_DIRECT_QUEUE_MIB", 1024).max(1) << 20;
                    let pool = Pool::new(Arc::new(direct), threads, cap);
                    if pool.is_some() {
                        DIRECT_OPENS.fetch_add(1, Ordering::Relaxed);
                        pool
                    } else {
                        refused(std::io::Error::last_os_error().raw_os_error().unwrap_or(11))
                    }
                }
            },
            Err(error) => refused(error.raw_os_error().unwrap_or(EIO)),
        }
    } else {
        None
    };
    let boxed = Box::new(DirectFile {
        public: std::mem::zeroed(),
        file,
        pool,
        eoa: 0,
        eof: meta.len(),
        sec2_len: meta.len(),
        physical_len: meta.len(),
        device: meta.dev(),
        inode: meta.ino(),
        min_direct: env_u64("GPUWM_HEX_HISTORY_DIRECT_MIN_KIB", 1024).max(4) << 10,
        extend_step: env_u64("GPUWM_HEX_HISTORY_DIRECT_EXTEND_MIB", 1024).max(1) << 20,
        small: BTreeMap::new(),
        small_cap: (env_u64("GPUWM_HEX_HISTORY_DIRECT_SMALL_MIB", 128).max(1) << 20) as usize,
        fd: -1,
    });
    let mut boxed = boxed;
    boxed.fd = boxed.file.as_raw_fd();
    Box::into_raw(boxed) as *mut H5fdPub
}

unsafe fn this<'a>(file: *const H5fdPub) -> &'a mut DirectFile {
    &mut *(file as *mut DirectFile)
}

const PAGE: usize = ALIGN as usize;
/// The longest run of held pages written in one `O_DIRECT` write.
const SMALL_RUN: usize = 16 << 20;

/// The held page `index`, read from the file first when it is not held yet (zeros past the file's end).
fn small_page(file: &mut DirectFile, index: u64) -> Result<&mut Box<[u8]>, i32> {
    if !file.small.contains_key(&index) {
        let start = index * ALIGN;
        if let Some(pool) = &file.pool {
            pool.disk.wait_overlap(start, start + ALIGN);
        }
        let mut page = Vec::new();
        if page.try_reserve_exact(PAGE).is_err() {
            NOMEM.fetch_add(1, Ordering::Relaxed);
            return Err(ENOMEM);
        }
        page.resize(PAGE, 0u8);
        let mut page = page.into_boxed_slice();
        let mut done = 0usize;
        while done < PAGE {
            match file.file.read_at(&mut page[done..], start + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.raw_os_error().unwrap_or(5)),
            }
        }
        SMALL_LOADS.fetch_add(1, Ordering::Relaxed);
        file.small.insert(index, page);
    }
    Ok(file.small.get_mut(&index).unwrap())
}

/// A write that is not written with `O_DIRECT` at once: applied to the held pages.
fn small_write(file: &mut DirectFile, bytes: &[u8], offset: u64) -> Result<(), i32> {
    let began = Instant::now();
    let mut done = 0usize;
    while done < bytes.len() {
        let at = offset + done as u64;
        let within = (at % ALIGN) as usize;
        let n = (PAGE - within).min(bytes.len() - done);
        let page = small_page(file, at / ALIGN)?;
        page[within..within + n].copy_from_slice(&bytes[done..done + n]);
        done += n;
    }
    BUFFERED_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    BUFFERED_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    BUFFERED_WRITES.fetch_add(1, Ordering::Relaxed);
    if file.small.len() * PAGE > file.small_cap {
        flush_small(file)?;
    }
    Ok(())
}

/// Write every held page with `O_DIRECT` (runs of consecutive pages, queued like any direct write) and let them go.
fn flush_small(file: &mut DirectFile) -> Result<(), i32> {
    let Some(pool) = &file.pool else { return Ok(()) };
    if file.small.is_empty() {
        return Ok(());
    }
    let began = Instant::now();
    let held = std::mem::take(&mut file.small);
    let mut run: Vec<Box<[u8]>> = Vec::new();
    let mut first = 0u64;
    let mut end_of_runs = 0u64;
    let disk_file = &file.file;
    let submit = |first: u64, run: &mut Vec<Box<[u8]>>| -> Result<(), i32> {
        if run.is_empty() {
            return Ok(());
        }
        let buffer = match pool.buffer(run.len() * PAGE) {
            Ok(buffer) => buffer,
            Err(ENOMEM) => {
                // No memory for an aligned buffer: these pages go through the page cache, as sec2 writes them.
                NOMEM_BUFFERED.fetch_add(1, Ordering::Relaxed);
                for (k, page) in run.iter().enumerate() {
                    let at = (first + k as u64) * ALIGN;
                    pool.disk.wait_overlap(at, at + ALIGN);
                    disk_file.write_all_at(page, at).map_err(|e| e.raw_os_error().unwrap_or(EIO))?;
                }
                SMALL_PAGES.fetch_add(run.len() as u64, Ordering::Relaxed);
                run.clear();
                return Ok(());
            }
            Err(code) => return Err(code),
        };
        for (k, page) in run.iter().enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(page.as_ptr(), buffer.ptr.add(k * PAGE), PAGE) };
        }
        SMALL_PAGES.fetch_add(run.len() as u64, Ordering::Relaxed);
        run.clear();
        pool.submit(first * ALIGN, buffer)
    };
    for (index, page) in held {
        if run.is_empty() || index != first + run.len() as u64 || run.len() * PAGE >= SMALL_RUN {
            submit(first, &mut run)?;
            first = index;
        }
        run.push(page);
        end_of_runs = (index + 1) * ALIGN;
    }
    submit(first, &mut run)?;
    if end_of_runs > file.physical_len {
        file.physical_len = end_of_runs;
    }
    SMALL_FLUSH_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}

/// Cut the physical length back to what sec2 would have left, once nothing is in flight.
fn settle_length(file: &mut DirectFile) -> Result<(), i32> {
    flush_small(file)?;
    if let Some(pool) = &file.pool {
        if let Some(code) = pool.disk.wait_all() {
            return Err(code);
        }
    }
    if file.physical_len != file.sec2_len {
        file.file.set_len(file.sec2_len).map_err(|e| e.raw_os_error().unwrap_or(5))?;
        file.physical_len = file.sec2_len;
    }
    Ok(())
}

/// A failed call's errno handed to HDF5, and counted (`hex_vfd_stats` errors and last errno).
fn failed(code: i32) -> Herr {
    note_error(code);
    set_errno(code);
    FAIL
}

unsafe extern "C" fn vfd_close(file: *mut H5fdPub) -> Herr {
    shield(FAIL, || {
        let mut boxed = Box::from_raw(file as *mut DirectFile);
        let settled = settle_length(&mut boxed);
        let pool = boxed.pool.take();
        drop(pool);
        drop(boxed);
        match settled {
            Ok(()) => SUCCEED,
            Err(code) => failed(code),
        }
    })
}

unsafe extern "C" fn vfd_cmp(a: *const H5fdPub, b: *const H5fdPub) -> c_int {
    let (a, b) = (this(a), this(b));
    match (a.device, a.inode).cmp(&(b.device, b.inode)) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "C" fn vfd_query(_file: *const H5fdPub, flags: *mut c_ulong) -> Herr {
    if !flags.is_null() {
        *flags = FEAT_AGGREGATE_METADATA
            | FEAT_ACCUMULATE_METADATA
            | FEAT_DATA_SIEVE
            | FEAT_AGGREGATE_SMALLDATA
            | FEAT_POSIX_COMPAT_HANDLE
            | FEAT_SUPPORTS_SWMR_IO
            | FEAT_DEFAULT_VFD_COMPATIBLE;
    }
    SUCCEED
}

unsafe extern "C" fn vfd_get_eoa(file: *const H5fdPub, _type: c_int) -> Haddr {
    this(file).eoa
}

unsafe extern "C" fn vfd_set_eoa(file: *mut H5fdPub, kind: c_int, addr: Haddr) -> Herr {
    shield(FAIL, || set_eoa(file, kind, addr))
}

unsafe fn set_eoa(file: *mut H5fdPub, _type: c_int, addr: Haddr) -> Herr {
    let file = this(file);
    file.eoa = addr;
    // Extend the physical file to the end of address space ahead of the writes, so a direct write lands inside the
    // file and need not extend it (an extending O_DIRECT write takes the inode's lock alone).  The length sec2 would
    // leave is kept apart and restored at truncate and close.
    // A truncate that grows the file waits for every direct write in flight (ext4 `inode_dio_wait`): 8.8 s of a
    // 15 km frame in 1 GiB steps (the RTX 5090 host, 27 Nov 2026).  So the steps grow with the file: half its length, at least
    // GPUWM_HEX_HISTORY_DIRECT_EXTEND_MIB (default 1024) and at most 8 GiB.  The file stays sparse past its data
    // (no block is allocated by the truncate), so a full disk is not reached any earlier.
    if file.pool.is_some() && addr != HADDR_UNDEF && addr > file.physical_len {
        let began = Instant::now();
        let step = (file.physical_len / 2).clamp(file.extend_step, (8u64 << 30).max(file.extend_step));
        let target = addr.div_ceil(step) * step;
        if file.file.set_len(target).is_ok() {
            file.physical_len = target;
        }
        SETLEN_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    SUCCEED
}

unsafe extern "C" fn vfd_get_eof(file: *const H5fdPub, _type: c_int) -> Haddr {
    this(file).eof
}

unsafe extern "C" fn vfd_get_handle(file: *mut H5fdPub, _fapl: Hid, handle: *mut *mut c_void) -> Herr {
    if handle.is_null() {
        return FAIL;
    }
    // sec2 hands out a pointer to its descriptor (the buffered one here).
    let file = this(file);
    *handle = &mut file.fd as *mut c_int as *mut c_void;
    SUCCEED
}

fn page_range(addr: u64, size: u64) -> (u64, u64) {
    (addr / ALIGN * ALIGN, (addr + size).div_ceil(ALIGN) * ALIGN)
}

unsafe extern "C" fn vfd_read(file: *mut H5fdPub, t: c_int, dxpl: Hid, addr: Haddr, size: usize, buf: *mut c_void) -> Herr {
    shield(FAIL, || read_file(file, t, dxpl, addr, size, buf))
}

unsafe fn read_file(file: *mut H5fdPub, _t: c_int, _dxpl: Hid, addr: Haddr, size: usize, buf: *mut c_void) -> Herr {
    if addr == HADDR_UNDEF || buf.is_null() || addr.checked_add(size as u64).map_or(true, |end| end > MAXADDR) {
        return FAIL;
    }
    let file = this(file);
    let began = Instant::now();
    READS.fetch_add(1, Ordering::Relaxed);
    READ_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    let _timer = Elapsed(&READ_NS, began);
    if let Some(pool) = &file.pool {
        let (start, end) = page_range(addr, size as u64);
        pool.disk.wait_overlap(start, end);
    }
    let out = std::slice::from_raw_parts_mut(buf as *mut u8, size);
    let mut done = 0usize;
    // sec2 reads what the file holds and zero-fills past its end; the physical file may run past sec2's length
    // with zeros, which reads the same.
    while done < size {
        match file.file.read_at(&mut out[done..], addr + done as u64) {
            Ok(0) => {
                out[done..].fill(0);
                break;
            }
            Ok(n) => done += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return failed(error.raw_os_error().unwrap_or(EIO)),
        }
    }
    // Held pages are newer than the disk there.
    if !file.small.is_empty() {
        let end = addr + size as u64;
        for (&index, page) in file.small.range(addr / ALIGN..end.div_ceil(ALIGN)) {
            let page_start = index * ALIGN;
            let from = page_start.max(addr);
            let to = (page_start + ALIGN).min(end);
            out[(from - addr) as usize..(to - addr) as usize]
                .copy_from_slice(&page[(from - page_start) as usize..(to - page_start) as usize]);
        }
    }
    SUCCEED
}

fn buffered(file: &DirectFile, bytes: &[u8], offset: u64) -> Result<(), i32> {
    if let Some(pool) = &file.pool {
        let (start, end) = page_range(offset, bytes.len() as u64);
        pool.disk.wait_overlap(start, end);
    }
    let began = Instant::now();
    let written = file.file.write_all_at(bytes, offset).map_err(|e| e.raw_os_error().unwrap_or(5));
    BUFFERED_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    written?;
    BUFFERED_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    BUFFERED_WRITES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

unsafe extern "C" fn vfd_write(file: *mut H5fdPub, t: c_int, dxpl: Hid, addr: Haddr, size: usize, buf: *const c_void) -> Herr {
    shield(FAIL, || write_file(file, t, dxpl, addr, size, buf))
}

unsafe fn write_file(file: *mut H5fdPub, _t: c_int, _dxpl: Hid, addr: Haddr, size: usize, buf: *const c_void) -> Herr {
    if addr == HADDR_UNDEF || buf.is_null() || addr.checked_add(size as u64).map_or(true, |end| end > MAXADDR) {
        return FAIL;
    }
    let file = this(file);
    let _timer = Elapsed(&WRITE_CALL_NS, Instant::now());
    let bytes = std::slice::from_raw_parts(buf as *const u8, size);
    let end = addr + size as u64;
    let result = (|| -> Result<(), i32> {
        let Some(pool) = &file.pool else { return buffered(file, bytes, addr) };
        if let Some(code) = pool.disk.error() {
            return Err(code);
        }
        let body_start = addr.div_ceil(ALIGN) * ALIGN;
        let body_end = end / ALIGN * ALIGN;
        if body_end > body_start && body_end - body_start >= file.min_direct {
            let head = (body_start - addr) as usize;
            let body = (body_end - body_start) as usize;
            let began = Instant::now();
            match pool.buffer(body) {
                Ok(buffer) => {
                    std::ptr::copy_nonoverlapping(bytes[head..].as_ptr(), buffer.ptr, body);
                    COPY_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    pool.submit(body_start, buffer)?;
                }
                Err(ENOMEM) => {
                    // No memory for an aligned buffer even with every other one given back: this body goes
                    // through the page cache, as sec2 writes it (after any direct write of its pages).
                    NOMEM_BUFFERED.fetch_add(1, Ordering::Relaxed);
                    buffered(file, &bytes[head..head + body], body_start)?;
                }
                Err(code) => return Err(code),
            }
            // The body replaces whole pages: any held copy of them is older.
            let stale: Vec<u64> = file.small.range(body_start / ALIGN..body_end / ALIGN).map(|(&k, _)| k).collect();
            for index in stale {
                file.small.remove(&index);
            }
            if head > 0 {
                small_write(file, &bytes[..head], addr)?;
            }
            if body_end < end {
                small_write(file, &bytes[head + body..], body_end)?;
            }
            return Ok(());
        }
        small_write(file, bytes, addr)
    })();
    match result {
        Ok(()) => {
            if end > file.eof {
                file.eof = end;
            }
            if end > file.sec2_len {
                file.sec2_len = end;
            }
            if end > file.physical_len {
                file.physical_len = end;
            }
            SUCCEED
        }
        Err(code) => failed(code),
    }
}

unsafe extern "C" fn vfd_truncate(file: *mut H5fdPub, dxpl: Hid, closing: bool) -> Herr {
    shield(FAIL, || truncate_file(file, dxpl, closing))
}

unsafe fn truncate_file(file: *mut H5fdPub, _dxpl: Hid, closing: bool) -> Herr {
    let file = this(file);
    let _timer = Elapsed(&TRUNCATE_NS, Instant::now());
    // sec2: when the end of address space differs from the end of file, the file is cut (or extended) to it.
    let before = file.sec2_len;
    if file.eoa != file.eof {
        file.sec2_len = file.eoa;
        file.eof = file.eoa;
    }
    // HDF5 also truncates at every flush (netCDF's sync).  Waiting there for every write in flight and cutting the
    // file back (to extend it again at the next write) cost 8 to 23 s of a 15 km frame (the RTX 5090 host, 27 Nov 2026), and
    // writing the held pages there made the next small write to the same page wait for that write behind the queue.
    // So a flush that does not shrink the file changes only the bookkeeping: the bytes HDF5 sees are the same (every
    // read waits for the writes it touches and is given the held pages), and the space past sec2's length is a hole
    // that reads as zeros, as sec2's file would past its end.  The file on the disk is complete at close, which is
    // the only time the history writer's caller reads it.  A flush that shrinks the file, and the last truncate
    // before close, settle it: held pages written, every write done, the file cut to sec2's length.
    if !closing && file.sec2_len >= before {
        return SUCCEED;
    }
    match settle_length(file) {
        Ok(()) => SUCCEED,
        Err(code) => failed(code),
    }
}

unsafe extern "C" fn vfd_lock(file: *mut H5fdPub, rw: bool) -> Herr {
    let file = this(file);
    let operation = if rw { LOCK_EX } else { LOCK_SH } | LOCK_NB;
    if flock(file.file.as_raw_fd(), operation) < 0 {
        let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        // sec2 ignores ENOSYS only when file locks are disabled best-effort; a file system with no locks at all
        // is accepted here the same way (the history writer is the file's only user).
        if code != ENOSYS {
            return FAIL;
        }
    }
    SUCCEED
}

unsafe extern "C" fn vfd_unlock(file: *mut H5fdPub) -> Herr {
    let file = this(file);
    if flock(file.file.as_raw_fd(), LOCK_UN) < 0 {
        let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if code != ENOSYS {
            return FAIL;
        }
    }
    SUCCEED
}

unsafe extern "C" fn vfd_delete(name: *const c_char, _fapl: Hid) -> Herr {
    if name.is_null() {
        return FAIL;
    }
    let Ok(path) = CStr::from_ptr(name).to_str() else { return FAIL };
    match std::fs::remove_file(path) {
        Ok(()) => SUCCEED,
        Err(_) => FAIL,
    }
}

unsafe extern "C" fn vfd_ctl(_f: *mut H5fdPub, _op: u64, flags: u64, _i: *const c_void, _o: *mut *mut c_void) -> Herr {
    if flags & H5FD_CTL_FAIL_IF_UNKNOWN_FLAG != 0 {
        return FAIL;
    }
    SUCCEED
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::ffi::CString;

    thread_local! {
        /// Aligned allocations this test thread may still make before they fail (negative: no limit).  Only HDF5's
        /// thread (here the test's) allocates pool buffers, so other tests are not touched.
        static ALLOCS_LEFT: Cell<i64> = const { Cell::new(-1) };
    }

    pub(super) fn refuse_this_allocation() -> bool {
        ALLOCS_LEFT.with(|left| match left.get() {
            n if n < 0 => false,
            0 => true,
            n => {
                left.set(n - 1);
                false
            }
        })
    }

    #[test]
    fn a_write_with_no_memory_for_its_buffer_goes_through_the_page_cache_with_the_same_bytes() {
        // Fails before check 2's fix: `assert!` in AlignedBuf::new panicked inside HDF5's callback and the writer
        // aborted (rc -6).  Now every write succeeds, those without a buffer through the page cache (counted), and
        // the file holds exactly the bytes written; the process goes on.
        let path = temp("nomem");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        let mut model = vec![0u8; 0];
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            assert!(!f.is_null());
            if this(f).pool.is_none() {
                assert_eq!(vfd_close(f), 0);
                let _ = std::fs::remove_file(&path);
                return; // no O_DIRECT here: no pool buffers to refuse
            }
            this(f).min_direct = 64 << 10;
            let buffered = NOMEM_BUFFERED.load(Ordering::Relaxed);
            ALLOCS_LEFT.with(|left| left.set(2));
            for k in 0..4u64 {
                // Each body needs a larger buffer than the one before, so none is reused; odd offsets and lengths
                // leave held head and tail pages around each body.
                let size = ((6 + 5 * k) << 20) as usize + 1234;
                let data: Vec<u8> = (0..size).map(|i| (i as u64 * 7 + k) as u8).collect();
                let addr = k * (32 << 20) + 777;
                vfd_set_eoa(f, 0, addr + size as u64);
                assert_eq!(vfd_write(f, 3, 0, addr, size, data.as_ptr() as *const c_void), 0);
                model.resize(addr as usize + size, 0);
                model[addr as usize..].copy_from_slice(&data);
            }
            // The held pages are flushed with no memory either.
            assert_eq!(vfd_truncate(f, 0, true), 0);
            assert_eq!(vfd_close(f), 0);
            ALLOCS_LEFT.with(|left| left.set(-1));
            assert!(NOMEM_BUFFERED.load(Ordering::Relaxed) >= buffered + 3);
        }
        let disk = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(disk.len(), model.len());
        assert!(disk == model);
    }

    #[test]
    fn the_pool_never_holds_more_than_its_cap_counted_at_allocated_size() {
        // Fails before check 2's fix: the queue counted bytes in use (buffers are rounded up to 4 MiB) and the
        // free list kept as much again beside it.
        let path = temp("pool");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        let mut seed = 5u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed >> 17
        };
        let mut model = vec![0u8; 0];
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            assert!(!f.is_null());
            if this(f).pool.is_none() {
                assert_eq!(vfd_close(f), 0);
                let _ = std::fs::remove_file(&path);
                return;
            }
            this(f).min_direct = 64 << 10;
            let cap = 16u64 << 20;
            this(f).pool.as_mut().unwrap().cap = cap;
            let mut addr = 0u64;
            for _ in 0..60 {
                let size = (next() % (9 << 20)) as usize + (64 << 10);
                let data: Vec<u8> = (0..size).map(|_| next() as u8).collect();
                vfd_set_eoa(f, 0, addr + size as u64);
                assert_eq!(vfd_write(f, 3, 0, addr, size, data.as_ptr() as *const c_void), 0);
                model.resize(addr as usize + size, 0);
                model[addr as usize..].copy_from_slice(&data);
                let allocated = this(f).pool.as_ref().unwrap().disk.store.lock().unwrap().allocated;
                // One buffer larger than the cap is let through alone; these are all smaller.
                assert!(allocated <= cap, "pool holds {allocated} of {cap}");
                addr += size as u64 + (next() % 3) * 4096;
            }
            vfd_set_eoa(f, 0, model.len() as u64);
            assert_eq!(vfd_truncate(f, 0, true), 0);
            assert_eq!(vfd_close(f), 0);
        }
        let disk = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(disk == model);
    }

    #[test]
    fn a_disk_that_refuses_a_direct_page_gets_sec2s_buffered_writes() {
        // Fails before check 2's fix: nothing tried the history file's own disk before the first direct write.
        let path = temp("x.refuse-direct");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        let refused = REFUSED_OPENS.load(Ordering::Relaxed);
        let data: Vec<u8> = (0..(5usize << 20) + 77).map(|k| (k % 253) as u8).collect();
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            assert!(!f.is_null());
            assert!(this(f).pool.is_none());
            assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
            vfd_set_eoa(f, 0, data.len() as u64 + 9);
            assert_eq!(vfd_write(f, 3, 0, 9, data.len(), data.as_ptr() as *const c_void), 0);
            assert_eq!(vfd_truncate(f, 0, true), 0);
            assert_eq!(vfd_close(f), 0);
        }
        assert!(REFUSED_OPENS.load(Ordering::Relaxed) > refused);
        assert_eq!(REFUSED_ERRNO.load(Ordering::Relaxed), 22);
        let disk = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(&disk[..9], &[0u8; 9]);
        assert!(disk[9..] == data[..]);
    }

    #[test]
    fn the_first_page_probe_leaves_an_empty_file_empty() {
        let path = temp("probe");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            assert!(!f.is_null());
            assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
            assert_eq!(vfd_close(f), 0);
        }
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        let _ = std::fs::remove_file(&path);
    }

    fn temp(name: &str) -> std::path::PathBuf {
        // The crate's own folder: a disk that takes O_DIRECT (a tmpfs /tmp would not exercise the direct writes).
        let dir = std::env::current_dir().unwrap().join(format!(".hex-vfd-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&dir);
        dir
    }

    #[test]
    fn the_class_layout_is_hdf5s() {
        // H5FD_class_t on x86_64 (HDF5 2.2.0): 4 + 4 + 8 + 8 + 4(+4), then 34 pointers and sizes (terminate to
        // ctl), then 7 ints (+4).
        assert_eq!(std::mem::size_of::<H5fdClass>(), 32 + 34 * 8 + 28 + 4);
        assert_eq!(std::mem::offset_of!(H5fdClass, open), 32 + 11 * 8);
        assert_eq!(std::mem::offset_of!(H5fdClass, ctl), 32 + 33 * 8);
        assert_eq!(std::mem::offset_of!(H5fdClass, fl_map), 32 + 34 * 8);
        assert_eq!(std::mem::size_of::<H5fdPub>(), 80);
    }

    #[test]
    fn writes_of_every_shape_read_back_as_written() {
        std::env::set_var("GPUWM_HEX_HISTORY_DIRECT_MIN_KIB", "4");
        let path = temp("shapes");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            assert!(!f.is_null());
            let mut model = vec![0u8; 0];
            let mut put = |f: *mut H5fdPub, addr: u64, data: Vec<u8>, model: &mut Vec<u8>| {
                vfd_set_eoa(f, 0, (addr + data.len() as u64).max(vfd_get_eoa(f, 0)));
                assert_eq!(vfd_write(f, 3, 0, addr, data.len(), data.as_ptr() as *const c_void), 0);
                let end = addr as usize + data.len();
                if model.len() < end {
                    model.resize(end, 0);
                }
                model[addr as usize..end].copy_from_slice(&data);
            };
            let mut seed = 7u64;
            let mut bytes = |n: usize| -> Vec<u8> {
                (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u8 }).collect()
            };
            put(f, 0, bytes(96), &mut model);
            put(f, 96, bytes(3 << 20), &mut model);           // unaligned head and tail, direct body
            put(f, 4096 * 900 + 5, bytes(65536 + 17), &mut model);
            put(f, 100, bytes(2 << 20), &mut model);          // rewrites pages still in flight
            put(f, 8192, bytes(300), &mut model);
            let mut back = vec![0u8; model.len() + 50];
            assert_eq!(vfd_read(f, 3, 0, 0, back.len(), back.as_mut_ptr() as *mut c_void), 0);
            assert_eq!(&back[..model.len()], &model[..]);
            assert!(back[model.len()..].iter().all(|&b| b == 0));
            vfd_set_eoa(f, 0, model.len() as u64);
            assert_eq!(vfd_truncate(f, 0, true), 0);
            assert_eq!(vfd_close(f), 0);
        }
        let disk = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(DIRECT_WRITES.load(Ordering::Relaxed) >= 1 || DIRECT_OPENS.load(Ordering::Relaxed) == 0);
        assert_eq!(disk.len(), 4096 * 900 + 5 + 65536 + 17);
    }

    #[test]
    fn held_small_writes_mixed_with_direct_bodies_read_and_land_as_written() {
        // Random writes of every size over a 48 MiB file, read back while held and in flight, then from the disk.
        let path = temp("mixed");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        let mut seed = 99u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed >> 17
        };
        let mut model = vec![0u8; 0];
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            assert!(!f.is_null());
            {
                let file = this(f);
                file.min_direct = 64 << 10;
                file.small_cap = 256 << 10; // flush held pages many times on the way
            }
            for round in 0..400 {
                let size = match next() % 4 {
                    0 => (next() % 600) as usize + 1,
                    1 => (next() % 20_000) as usize + 1,
                    2 => (next() % (300 << 10)) as usize + 1,
                    _ => (next() % (3 << 20)) as usize + 1,
                };
                let addr = next() % (48 << 20);
                let data: Vec<u8> = (0..size).map(|_| next() as u8).collect();
                vfd_set_eoa(f, 0, (addr + size as u64).max(vfd_get_eoa(f, 0)));
                assert_eq!(vfd_write(f, 3, 0, addr, size, data.as_ptr() as *const c_void), 0);
                let end = addr as usize + size;
                if model.len() < end {
                    model.resize(end, 0);
                }
                model[addr as usize..end].copy_from_slice(&data);
                if round % 11 == 0 {
                    // netCDF's sync: HDF5 truncates to its end of address space, not closing.
                    vfd_set_eoa(f, 0, model.len() as u64);
                    assert_eq!(vfd_truncate(f, 0, false), 0);
                }
                if round % 7 == 0 {
                    let from = (next() % model.len() as u64) as usize;
                    let len = ((next() % (2 << 20)) as usize + 1).min(model.len() - from);
                    let mut back = vec![1u8; len];
                    assert_eq!(vfd_read(f, 3, 0, from as u64, len, back.as_mut_ptr() as *mut c_void), 0);
                    assert!(back == model[from..from + len], "read at {from} of {len} in round {round}");
                }
            }
            vfd_set_eoa(f, 0, model.len() as u64);
            assert_eq!(vfd_truncate(f, 0, true), 0);
            assert_eq!(vfd_close(f), 0);
        }
        let disk = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(disk.len(), model.len());
        assert!(disk == model);
    }

    #[test]
    fn a_flush_that_shrinks_the_file_reads_zeros_past_the_cut_as_sec2_does() {
        let path = temp("shrink");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            this(f).min_direct = 64 << 10;
            let data: Vec<u8> = (0..(3usize << 20)).map(|k| (k % 251) as u8 + 1).collect();
            vfd_set_eoa(f, 0, data.len() as u64);
            assert_eq!(vfd_write(f, 3, 0, 0, data.len(), data.as_ptr() as *const c_void), 0);
            let cut = (1u64 << 20) + 5;
            vfd_set_eoa(f, 0, cut);
            assert_eq!(vfd_truncate(f, 0, false), 0);
            assert_eq!(vfd_get_eof(f, 0), cut);
            vfd_set_eoa(f, 0, 4 << 20);
            let mut back = vec![9u8; 4 << 20];
            assert_eq!(vfd_read(f, 3, 0, 0, back.len(), back.as_mut_ptr() as *mut c_void), 0);
            assert!(back[..cut as usize] == data[..cut as usize]);
            assert!(back[cut as usize..].iter().all(|&b| b == 0));
            let tail = vec![7u8; 100];
            assert_eq!(vfd_write(f, 3, 0, 2 << 20, tail.len(), tail.as_ptr() as *const c_void), 0);
            vfd_set_eoa(f, 0, (2 << 20) + 100);
            assert_eq!(vfd_truncate(f, 0, true), 0);
            assert_eq!(vfd_close(f), 0);
            let disk = std::fs::read(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!(disk.len(), (2 << 20) + 100);
            assert!(disk[..cut as usize] == data[..cut as usize]);
            assert!(disk[cut as usize..2 << 20].iter().all(|&b| b == 0));
            assert!(disk[2 << 20..].iter().all(|&b| b == 7));
        }
    }

    #[test]
    fn close_cuts_the_file_to_the_length_sec2_leaves() {
        let path = temp("length");
        let name = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let f = vfd_open(name.as_ptr(), H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC, 0, MAXADDR);
            vfd_set_eoa(f, 0, 10_000_000); // extends the physical file ahead
            let data = vec![9u8; 5000];
            assert_eq!(vfd_write(f, 1, 0, 0, data.len(), data.as_ptr() as *const c_void), 0);
            assert_eq!(vfd_get_eof(f, 0), 5000);
            assert_eq!(vfd_close(f), 0); // no truncate: sec2 leaves the 5000 bytes it wrote
        }
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 5000);
        let _ = std::fs::remove_file(&path);
    }
}
