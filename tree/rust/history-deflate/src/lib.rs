//! The hex history frame encoder: every chunk of a frame compressed on every
//! core and written to the file in order, byte for byte the file HDF5's own
//! single-thread shuffle + deflate pipeline writes.
//!
//! THE STAGE THIS TAKES OFF ONE THREAD (B4, hex global map 2026-10-16; the
//! 15 km x L127 frames of 26 Nov 2026).  A history frame is a netCDF-4 file
//! whose variables carry the shuffle and zlib level-1 filters.  HDF5 runs that
//! pipeline chunk by chunk on the one thread that called it.
//!
//! VERSION 2 (to 26 Nov 2026) precomputed chunks on worker threads into a
//! store that HDF5's filter entries looked up by content.  Workers finished out
//! of order and waited for room after building; a chunk HDF5 asked for while
//! any worker waited was compressed by HDF5 itself, and its late entry stayed
//! in the store for the rest of the frame.  About 15 such orphans filled the
//! 2 GiB store at 15 km L127, and HDF5 compressed 450 to 554 of 707 chunks on
//! one thread: a 13.5 GB frame took five minutes.
//!
//! VERSION 3 (this file):
//!
//! * **An ordered window.**  Workers claim chunks in the order the writer
//!   consumes them (variables in the order the caller pushes them, which is
//!   sorted order; chunks in HDF5's linear order) and reserve their room
//!   *before* building, in claim order, so the chunk the writer needs next is
//!   always the first to get room.  Nothing waits for room after it is built.
//!   A chunk whose variable the caller dropped is discarded when it is
//!   inserted, and every entry still held at the end is counted as `unused`.
//! * **Direct chunk writes.**  The writer thread hands a finished stream to
//!   `H5Dwrite_chunk`, so HDF5's filter pipeline, its chunk buffer and its
//!   copies leave the writer thread.  HDF5 allocates a chunk's file space when
//!   the chunk leaves its chunk cache, so the caller writes directly only the
//!   chunks HDF5 would have written at that same moment
//!   (`hexcore.history_encode.direct_chunks`) and sends the rest through
//!   `H5Dwrite`, where the filter entries below return the precomputed bytes
//!   after a full byte comparison.  The file is the single-thread file, byte
//!   for byte.
//! * **Codecs.**  `CODEC_ZLIB` is `compress2` from the zlib the HDF5 library
//!   links (the default: the same bytes).  `CODEC_LIBDEFLATE` is libdeflate
//!   (MIT) at the same level with the zlib wrapper: a valid stream for HDF5
//!   filter 1 that every deflate reader inflates to the same values, in
//!   different bytes (the opt-in `deflate-fast`).
//!
//! HDF5 is only called from the thread that calls `hex_he_write_direct` or
//! HDF5 itself; workers touch only the caller's arrays and the codec.

pub mod vfd;

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MARKER: &[u8] = b"hex-history-deflate-v3\0";
const H5Z_FILTER_DEFLATE: c_int = 1;
const H5Z_FILTER_SHUFFLE: c_int = 2;
const H5Z_FLAG_REVERSE: c_uint = 0x0100;
const Z_OK: c_int = 0;
const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;
const H5P_DEFAULT: i64 = 0;
/// A consumer that waits this long for one chunk names the stall instead of hanging.
const STALL: Duration = Duration::from_secs(900);

pub const CODEC_ZLIB: c_int = 0;
pub const CODEC_LIBDEFLATE: c_int = 1;

type FilterFn =
    unsafe extern "C" fn(c_uint, usize, *const c_uint, usize, *mut usize, *mut *mut c_void) -> usize;
// zlib: int compress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen, int level)
pub type Compress2 =
    unsafe extern "C" fn(*mut u8, *mut std::os::raw::c_ulong, *const u8, std::os::raw::c_ulong, c_int) -> c_int;
type RegisterFn = unsafe extern "C" fn(*const H5ZClass2) -> c_int;
type OpenFn = unsafe extern "C" fn() -> c_int;
type AllocFn = unsafe extern "C" fn(usize, c_uint) -> *mut c_void;
type FreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
// herr_t H5Dwrite_chunk(hid_t dset_id, hid_t dxpl_id, uint32_t filters, const hsize_t *offset,
//                       size_t data_size, const void *buf)
type WriteChunkFn = unsafe extern "C" fn(i64, i64, u32, *const u64, usize, *const c_void) -> c_int;

/// HDF5's H5Z_class2_t (H5Zpublic.h, H5Z_CLASS_T_VERS 1).
#[repr(C)]
struct H5ZClass2 {
    version: c_int,
    id: c_int,
    encoder_present: c_uint,
    decoder_present: c_uint,
    name: *const c_char,
    can_apply: *const c_void,
    set_local: *const c_void,
    filter: Option<FilterFn>,
}

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

struct Lib {
    /// HDF5's own deflate class (the exported `H5Z_DEFLATE`), never written.
    deflate: *const H5ZClass2,
    shuffle: *const H5ZClass2,
    register: RegisterFn,
    original: FilterFn,
    original_shuffle: FilterFn,
    alloc: AllocFn,
    free: FreeFn,
    compress2: Compress2,
    write_chunk: Option<WriteChunkFn>,
    hdf5_path: String,
}
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

static LIB: OnceLock<Lib> = OnceLock::new();
static ACTIVE: Mutex<Option<Arc<Session>>> = Mutex::new(None);
static WORKERS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

/// One variable of the frame, as the caller lays it out (C ABI).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HexJob {
    /// float32 source.  `transposed` 1: C order (levels, cells) while the file
    /// holds (1, cells, levels); 0: C order (cells, levels), the file's order.
    /// (cells,) when levels == 0.
    pub src: *const f32,
    pub levels: u64,
    pub cells: u64,
    /// The file variable's chunk (1, chunk_cells, chunk_levels) or (1, chunk_cells).
    pub chunk_cells: u64,
    pub chunk_levels: u64,
    pub level: c_int,
    pub shuffle: c_int,
    pub fill_bits: u32,
    pub transposed: c_int,
    /// Chunks at linear index >= hook_from go through HDF5's H5Dwrite and the
    /// filter entries, so they also keep their unshuffled and shuffled bytes.
    pub hook_from: u64,
    /// One more chunk that goes through H5Dwrite (u64::MAX: none): a variable whose chunks all stay in HDF5's
    /// cache sends its first chunk that way, because HDF5 creates the chunk index on a dataset's first write.
    pub hook_also: u64,
}
unsafe impl Send for HexJob {}
unsafe impl Sync for HexJob {}

impl HexJob {
    fn three_d(&self) -> bool {
        self.levels > 0
    }
    fn n_cells(&self) -> u64 {
        self.cells.div_ceil(self.chunk_cells)
    }
    fn n_levels(&self) -> u64 {
        if self.three_d() { self.levels.div_ceil(self.chunk_levels) } else { 1 }
    }
    fn chunk_elements(&self) -> usize {
        (self.chunk_cells * if self.three_d() { self.chunk_levels } else { 1 }) as usize
    }
    fn chunks(&self) -> u64 {
        self.n_cells() * self.n_levels()
    }
    fn hooked(&self, within: u64) -> bool {
        within >= self.hook_from || within == self.hook_also
    }
}

/// A built chunk.
struct Built {
    within: u64,
    raw_bytes: usize,
    level: c_int,
    /// Empty when the codec failed (left to HDF5).
    compressed: Vec<u8>,
    shuffled: Option<Vec<u8>>,
    unshuffled: Option<Vec<u8>>,
    key_unshuffled: u64,
    key_shuffled: u64,
    shuffle_used: AtomicBool,
    /// Bytes this entry holds against the budget.
    held: usize,
}

impl Built {
    fn bytes(&self) -> usize {
        self.compressed.capacity()
            + self.shuffled.as_ref().map_or(0, Vec::capacity)
            + self.unshuffled.as_ref().map_or(0, Vec::capacity)
    }
}

#[derive(Default, Clone)]
struct JobStats {
    codec_ns: u64,
    write_ns: u64,
    wait_ns: u64,
    bytes_in: u64,
    bytes_out: u64,
    direct: u64,
    hooked: u64,
    dropped: bool,
}

#[derive(Default)]
struct State {
    jobs: Vec<HexJob>,
    /// (job, chunk within job), in consumption order.
    chunks: Vec<(u32, u64)>,
    first: Vec<usize>,
    done: Vec<bool>,
    ready: HashMap<usize, Built>,
    next_claim: usize,
    head: usize,
    reserved: usize,
    peak: usize,
    /// Bytes of entries handed to HDF5's cache path.  They leave when HDF5 flushes the chunk, which may wait
    /// for later chunks of the same variable, so they never hold back a claim; HDF5's chunk cache bounds them
    /// (its size plus the chunks a variable leaves in it until the next definition).
    hooked: usize,
    peak_hooked: usize,
    input_closed: bool,
    done_workers: usize,
    /// Entries handed to HDF5's filter path, not yet consumed by the deflate entry.
    hooks: Vec<Arc<Built>>,
    /// Entries whose unshuffled bytes the caller still holds for H5Dwrite.
    held: HashMap<u64, Arc<Built>>,
    next_handle: u64,
    stats: Vec<JobStats>,
    late_dropped: u64,
    dropped_entries: u64,
    worker_wait_ns: u64,
    codec_failures: u64,
}

pub struct Session {
    st: Mutex<State>,
    cv: Condvar,
    codec: c_int,
    budget: usize,
    window: usize,
    workers: usize,
    compress2: Option<Compress2>,
    cancel: AtomicBool,
    started: Instant,
    hook_hits: AtomicU64,
    misses: AtomicU64,
    shuffle_hits: AtomicU64,
    shuffle_misses: AtomicU64,
    /// Shadow mode (see [`hex_he_shadow`]): the filter entries record each chunk's tag instead of filtering.
    shadow: AtomicBool,
    shadow_tags: Mutex<Vec<u64>>,
}

fn err_out(buf: *mut c_char, len: usize, text: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let bytes = text.as_bytes();
    let n = bytes.len().min(len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

unsafe fn last_dlerror() -> String {
    let e = dlerror();
    if e.is_null() { "unknown dlerror".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
}

unsafe fn sym(handle: *mut c_void, name: &[u8]) -> Result<*mut c_void, String> {
    let p = dlsym(handle, name.as_ptr() as *const c_char);
    if p.is_null() {
        Err(format!("{} not found: {}", String::from_utf8_lossy(&name[..name.len() - 1]), last_dlerror()))
    } else {
        Ok(p)
    }
}

/// The ABI marker the Python seam checks before it trusts this library.
#[no_mangle]
pub extern "C" fn hex_hd_version() -> *const c_char {
    MARKER.as_ptr() as *const c_char
}

/// Bind to the HDF5 library already loaded in this process (the one netCDF
/// uses, named by path) and to the zlib that library resolves `compress2`
/// from.  Returns 0, or -1 with the reason in `err`.
#[no_mangle]
pub unsafe extern "C" fn hex_hd_init(hdf5_path: *const c_char, err: *mut c_char, errlen: usize) -> c_int {
    if LIB.get().is_some() {
        return 0;
    }
    let path = CStr::from_ptr(hdf5_path).to_string_lossy().into_owned();
    let handle = dlopen(hdf5_path, RTLD_NOW | RTLD_NOLOAD);
    if handle.is_null() {
        err_out(err, errlen, &format!("{path} is not loaded in this process: {}", last_dlerror()));
        return -1;
    }
    let result = (|| -> Result<Lib, String> {
        // H5Z_register is the library's internal registration, which replaces
        // the table entry of an id already registered (the public H5Zregister
        // refuses predefined ids); H5Z_DEFLATE is the exported deflate class.
        let open: OpenFn = std::mem::transmute(sym(handle, b"H5open\0")?);
        let register: RegisterFn = std::mem::transmute(sym(handle, b"H5Z_register\0")?);
        let class = sym(handle, b"H5Z_DEFLATE\0")? as *const H5ZClass2;
        let shuffle = sym(handle, b"H5Z_SHUFFLE\0")? as *const H5ZClass2;
        let alloc: AllocFn = std::mem::transmute(sym(handle, b"H5allocate_memory\0")?);
        let free: FreeFn = std::mem::transmute(sym(handle, b"H5free_memory\0")?);
        // dlsym on the library's handle searches it and then its dependencies,
        // so this is the compress2 HDF5's own deflate filter calls.
        let compress2: Compress2 = std::mem::transmute(sym(handle, b"compress2\0")?);
        let write_chunk: Option<WriteChunkFn> =
            sym(handle, b"H5Dwrite_chunk\0").ok().map(|p| std::mem::transmute::<*mut c_void, WriteChunkFn>(p));
        if open() < 0 {
            return Err("H5open failed".into());
        }
        let c = &*class;
        if c.version != 1 || c.id != H5Z_FILTER_DEFLATE {
            return Err(format!("deflate class has version {} id {}, not an H5Z_class2_t version 1", c.version, c.id));
        }
        let original = c.filter.ok_or("the deflate class has no filter function")?;
        let s = &*shuffle;
        if s.version != 1 || s.id != H5Z_FILTER_SHUFFLE {
            return Err("shuffle class is not H5Z_class2_t version 1".into());
        }
        let original_shuffle = s.filter.ok_or("the shuffle class has no filter function")?;
        Ok(Lib { deflate: class, shuffle, register, original, original_shuffle,
                 alloc, free, compress2, write_chunk, hdf5_path: path.clone() })
    })();
    match result {
        Ok(lib) => {
            let _ = LIB.set(lib);
            0
        }
        Err(e) => {
            err_out(err, errlen, &e);
            -1
        }
    }
}

/// 1 when the bound HDF5 exports H5Dwrite_chunk.
#[no_mangle]
pub extern "C" fn hex_he_direct_available() -> c_int {
    LIB.get().map_or(0, |l| l.write_chunk.is_some() as c_int)
}

fn sample_hash(b: &[u8]) -> u64 {
    let n = b.len();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    if n >= 8 {
        let samples = 256usize;
        let span = n - 8;
        for i in 0..=samples {
            let at = span * i / samples;
            let mut w = [0u8; 8];
            w.copy_from_slice(&b[at..at + 8]);
            h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
        }
    } else {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The chunk exactly as HDF5's pipeline hands it to deflate: file order
/// (1, cells, levels) row-major, out-of-extent elements set to the fill value,
/// then the shuffle filter's byte planes (into `out`, n*4 bytes).  When `raw`
/// is given it receives the unshuffled file-order bytes too.
fn build_chunk(job: &HexJob, within: u64, out: &mut [u8], mut raw: Option<&mut [u8]>) {
    let three_d = job.three_d();
    let nl_chunks = job.n_levels();
    let (ci, li) = (within / nl_chunks, within % nl_chunks);
    let cc = job.chunk_cells as usize;
    let lc = if three_d { job.chunk_levels as usize } else { 1 };
    let n = cc * lc;
    assert_eq!(out.len(), n * 4);
    let c0 = (ci as usize) * cc;
    let l0 = (li as usize) * lc;
    let cells = job.cells as usize;
    let levels = if three_d { job.levels as usize } else { 1 };
    let fill = job.fill_bits.to_le_bytes();
    let shuffle = job.shuffle != 0 && n > 1;
    let src = job.src;
    let transposed = job.transposed != 0;
    let get = |gc: usize, gl: usize| -> [u8; 4] {
        if gc < cells && gl < levels {
            let index = if !three_d { gc } else if transposed { gl * cells + gc } else { gc * levels + gl };
            unsafe { (*src.add(index)).to_bits().to_le_bytes() }
        } else {
            fill
        }
    };
    if shuffle {
        let (p0, rest) = out.split_at_mut(n);
        let (p1, rest) = rest.split_at_mut(n);
        let (p2, p3) = rest.split_at_mut(n);
        // Keep a small tile of every level resident: scanning the full cell
        // axis at each level repeatedly evicts the strided destination lines.
        let tile = if transposed { 64 } else { cc.max(1) };
        for c_start in (0..cc).step_by(tile) {
            let c_end = (c_start + tile).min(cc);
            for l in 0..lc {
                let gl = l0 + l;
                for c in c_start..c_end {
                    let bits = get(c0 + c, gl);
                    let e = c * lc + l;
                    p0[e] = bits[0];
                    p1[e] = bits[1];
                    p2[e] = bits[2];
                    p3[e] = bits[3];
                    if let Some(r) = raw.as_deref_mut() {
                        r[4 * e..4 * e + 4].copy_from_slice(&bits);
                    }
                }
            }
        }
    } else {
        for c in 0..cc {
            for l in 0..lc {
                let bits = get(c0 + c, l0 + l);
                let e = c * lc + l;
                out[4 * e..4 * e + 4].copy_from_slice(&bits);
                if let Some(r) = raw.as_deref_mut() {
                    r[4 * e..4 * e + 4].copy_from_slice(&bits);
                }
            }
        }
    }
}

/// compressBound (zlib 1.2.9+), plus slack.
fn zlib_bound(n: usize) -> usize {
    n + (n >> 12) + (n >> 14) + (n >> 25) + 13 + 64
}

/// One worker's codec: the zlib entry HDF5 uses, or a libdeflate compressor.
enum Codec {
    Zlib(Compress2),
    Libdeflate(*mut libdeflate_sys::libdeflate_compressor, c_int),
}

impl Codec {
    fn new(kind: c_int, compress2: Option<Compress2>) -> Result<Codec, String> {
        match kind {
            CODEC_ZLIB => compress2.map(Codec::Zlib).ok_or_else(|| "no zlib compress2 bound".into()),
            CODEC_LIBDEFLATE => Ok(Codec::Libdeflate(std::ptr::null_mut(), -1)),
            other => Err(format!("unknown codec {other}")),
        }
    }
    /// The stream for `input` at `level`, or None when the codec failed.
    fn compress(&mut self, input: &[u8], level: c_int) -> Option<Vec<u8>> {
        match self {
            Codec::Zlib(f) => {
                let cap = zlib_bound(input.len());
                let mut out: Vec<u8> = Vec::with_capacity(cap);
                let mut dest_len = cap as std::os::raw::c_ulong;
                let rc = unsafe {
                    f(out.as_mut_ptr(), &mut dest_len, input.as_ptr(), input.len() as std::os::raw::c_ulong, level)
                };
                if rc != Z_OK {
                    return None;
                }
                unsafe { out.set_len(dest_len as usize) };
                out.shrink_to_fit();
                Some(out)
            }
            Codec::Libdeflate(c, have) => unsafe {
                if *have != level || c.is_null() {
                    if !c.is_null() {
                        libdeflate_sys::libdeflate_free_compressor(*c);
                    }
                    *c = libdeflate_sys::libdeflate_alloc_compressor(level);
                    *have = level;
                    if c.is_null() {
                        return None;
                    }
                }
                let cap = libdeflate_sys::libdeflate_zlib_compress_bound(*c, input.len());
                let mut out: Vec<u8> = Vec::with_capacity(cap);
                let n = libdeflate_sys::libdeflate_zlib_compress(*c, input.as_ptr() as *const c_void, input.len(),
                                                                 out.as_mut_ptr() as *mut c_void, cap);
                if n == 0 {
                    return None;
                }
                out.set_len(n);
                out.shrink_to_fit();
                Some(out)
            },
        }
    }
}

impl Drop for Codec {
    fn drop(&mut self) {
        if let Codec::Libdeflate(c, _) = self {
            if !c.is_null() {
                unsafe { libdeflate_sys::libdeflate_free_compressor(*c) };
            }
        }
    }
}

struct Claim {
    index: usize,
    job: HexJob,
    j: usize,
    within: u64,
    estimate: usize,
}

impl Session {
    fn new(threads: usize, budget: usize, window: usize, codec: c_int, compress2: Option<Compress2>) -> Arc<Session> {
        Arc::new(Session {
            st: Mutex::new(State::default()),
            cv: Condvar::new(),
            codec,
            budget: budget.max(1 << 20),
            window: window.max(2),
            workers: threads.max(1),
            compress2,
            cancel: AtomicBool::new(false),
            started: Instant::now(),
            hook_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            shuffle_hits: AtomicU64::new(0),
            shuffle_misses: AtomicU64::new(0),
            shadow: AtomicBool::new(false),
            shadow_tags: Mutex::new(Vec::new()),
        })
    }

    /// What a chunk holds against the budget while it is built: its shuffled bytes, the codec's output at
    /// its bound, and for the cache path its unshuffled bytes.  Once built it holds only what it keeps, so
    /// worker scratch is inside the budget too and the budget alone bounds the encoder's memory.
    fn estimate(job: &HexJob, within: u64) -> usize {
        let raw = job.chunk_elements() * 4;
        raw + zlib_bound(raw) + if job.hooked(within) { raw } else { 0 }
    }

    fn push(&self, job: HexJob) -> Result<usize, String> {
        if job.src.is_null() || job.cells == 0 || job.chunk_cells == 0 || (job.levels > 0 && job.chunk_levels == 0) {
            return Err("a job has an empty array or chunk".into());
        }
        let mut s = self.st.lock().unwrap();
        if s.input_closed {
            return Err("the frame's input is closed".into());
        }
        let index = s.jobs.len();
        let start = s.chunks.len();
        s.first.push(start);
        for within in 0..job.chunks() {
            s.chunks.push((index as u32, within));
            s.done.push(false);
        }
        s.jobs.push(job);
        s.stats.push(JobStats::default());
        self.cv.notify_all();
        Ok(index)
    }

    fn close_input(&self) {
        let mut s = self.st.lock().unwrap();
        s.input_closed = true;
        self.cv.notify_all();
    }

    /// Claim the next chunk in consumption order and reserve its room before
    /// it is built.  None: input closed and every chunk claimed, or cancelled.
    fn claim(&self) -> Option<Claim> {
        let mut s = self.st.lock().unwrap();
        let waited = Instant::now();
        loop {
            if self.cancel.load(Ordering::Relaxed) {
                return None;
            }
            let i = s.next_claim;
            if i < s.chunks.len() {
                let (j, within) = s.chunks[i];
                let j = j as usize;
                if s.stats[j].dropped || s.done[i] {
                    s.next_claim += 1;
                    continue;
                }
                let job = s.jobs[j];
                let estimate = Self::estimate(&job, within);
                // The window is anchored at the chunk the writer needs next,
                // and room is granted in claim order, so that chunk always
                // gets room first (with nothing reserved, any chunk fits).
                if i < s.head + self.window && (s.reserved + estimate <= self.budget || s.reserved == 0) {
                    s.next_claim += 1;
                    s.reserved += estimate;
                    s.peak = s.peak.max(s.reserved);
                    s.worker_wait_ns += waited.elapsed().as_nanos() as u64;
                    return Some(Claim { index: i, job, j, within, estimate });
                }
            } else if s.input_closed {
                return None;
            }
            s = self.cv.wait(s).unwrap();
        }
    }

    fn worker(self: Arc<Self>) {
        let mut codec = Codec::new(self.codec, self.compress2);
        while let Some(c) = self.claim() {
            let started = Instant::now();
            let raw_len = c.job.chunk_elements() * 4;
            let hook = c.job.hooked(c.within);
            // Scratch lives only while its reservation does.
            let mut scratch = vec![0u8; raw_len];
            let mut unshuffled = if hook { Some(vec![0u8; raw_len]) } else { None };
            build_chunk(&c.job, c.within, &mut scratch, unshuffled.as_deref_mut());
            let compressed = match codec.as_mut() {
                Ok(codec) => codec.compress(&scratch, c.job.level),
                Err(_) => None,
            };
            let codec_ns = started.elapsed().as_nanos() as u64;
            let (key_unshuffled, key_shuffled) = if hook {
                (sample_hash(unshuffled.as_deref().unwrap()), sample_hash(&scratch))
            } else {
                (0, 0)
            };
            let mut s = self.st.lock().unwrap();
            s.stats[c.j].codec_ns += codec_ns;
            if s.stats[c.j].dropped || s.done[c.index] {
                // A late entry of a dropped variable: discarded at insert.
                s.reserved -= c.estimate;
                s.late_dropped += 1;
                self.cv.notify_all();
                continue;
            }
            let failed = compressed.is_none();
            if failed {
                s.codec_failures += 1;
            }
            let shuffled = if hook && !failed { Some(std::mem::take(&mut scratch)) } else { None };
            let mut built = Built {
                within: c.within, raw_bytes: raw_len, level: c.job.level,
                compressed: compressed.unwrap_or_default(),
                shuffled, unshuffled: if failed { None } else { unshuffled },
                key_unshuffled, key_shuffled, shuffle_used: AtomicBool::new(false), held: 0,
            };
            built.held = built.bytes();
            s.reserved = s.reserved - c.estimate + built.held;
            s.peak = s.peak.max(s.reserved);
            s.ready.insert(c.index, built);
            self.cv.notify_all();
        }
        let mut s = self.st.lock().unwrap();
        s.done_workers += 1;
        self.cv.notify_all();
    }

    fn advance(s: &mut State) {
        while s.head < s.done.len() && s.done[s.head] {
            s.head += 1;
        }
    }

    /// Wait for chunk `k` of job `j` and take it out of the window.
    fn take(&self, j: usize, k: u64) -> Result<Built, String> {
        let mut s = self.st.lock().unwrap();
        if j >= s.jobs.len() || k >= s.jobs[j].chunks() {
            return Err(format!("job {j} has no chunk {k}"));
        }
        if s.stats[j].dropped {
            return Err(format!("job {j} was dropped"));
        }
        let index = s.first[j] + k as usize;
        let waited = Instant::now();
        loop {
            if let Some(built) = s.ready.remove(&index) {
                s.done[index] = true;
                Self::advance(&mut s);
                s.stats[j].wait_ns += waited.elapsed().as_nanos() as u64;
                self.cv.notify_all();
                return Ok(built);
            }
            if s.done[index] {
                return Err(format!("chunk {k} of job {j} was already taken"));
            }
            if s.done_workers >= self.workers {
                return Err(format!("every encoder worker has stopped before chunk {k} of job {j}"));
            }
            if waited.elapsed() > STALL {
                return Err(format!("chunk {k} of job {j} not built after {} s (head {}, claimed {}, reserved {} B)",
                                   STALL.as_secs(), s.head, s.next_claim, s.reserved));
            }
            s = self.cv.wait_timeout(s, Duration::from_millis(500)).unwrap().0;
        }
    }

    fn release(&self, held: usize) {
        let mut s = self.st.lock().unwrap();
        s.reserved -= held;
        self.cv.notify_all();
    }

    fn drop_job(&self, j: usize) {
        let mut s = self.st.lock().unwrap();
        if j >= s.jobs.len() || s.stats[j].dropped {
            return;
        }
        s.stats[j].dropped = true;
        let first = s.first[j];
        for index in first..first + s.jobs[j].chunks() as usize {
            if let Some(built) = s.ready.remove(&index) {
                s.reserved -= built.held;
                s.dropped_entries += 1;
            }
            s.done[index] = true;
        }
        Self::advance(&mut s);
        self.cv.notify_all();
    }

    fn stats_json(&self, hdf5: &str, restored: bool) -> String {
        let s = self.st.lock().unwrap();
        let unused = s.ready.len() + s.hooks.len();
        let direct: u64 = s.stats.iter().map(|t| t.direct).sum();
        let hook_hits = self.hook_hits.load(Ordering::Relaxed);
        let worker_ns: u64 = s.stats.iter().map(|t| t.codec_ns).sum();
        let mut jobs = String::from("[");
        for (i, t) in s.stats.iter().enumerate() {
            if i > 0 {
                jobs.push(',');
            }
            jobs.push_str(&format!(
                "{{\"chunks\":{},\"codec_seconds\":{:.3},\"write_seconds\":{:.3},\"wait_seconds\":{:.3},\"bytes_in\":{},\"bytes_out\":{},\"direct\":{},\"hooked\":{},\"dropped\":{}}}",
                s.jobs[i].chunks(), t.codec_ns as f64 * 1e-9, t.write_ns as f64 * 1e-9, t.wait_ns as f64 * 1e-9,
                t.bytes_in, t.bytes_out, t.direct, t.hooked, t.dropped));
        }
        jobs.push(']');
        format!(
            concat!("{{\"schema\":\"gpuwm-hex.history-deflate/v3\",\"hdf5\":\"{}\",\"codec\":\"{}\",\"workers\":{},",
                    "\"window\":{},\"chunks\":{},\"hits\":{},\"direct\":{},\"hook_hits\":{},\"misses\":{},",
                    "\"shuffle_hits\":{},\"shuffle_misses\":{},\"unused\":{},\"late_dropped\":{},\"dropped_entries\":{},",
                    "\"codec_failures\":{},\"worker_seconds\":{:.3},\"worker_wait_seconds\":{:.3},\"frame_seconds\":{:.3},",
                    "\"peak_bytes\":{},\"peak_cache_bytes\":{},\"budget_bytes\":{},\"restored\":{},\"jobs\":{}}}"),
            hdf5.replace('\\', "\\\\").replace('"', "\\\""),
            if self.codec == CODEC_LIBDEFLATE { "libdeflate" } else { "zlib" },
            self.workers, self.window, s.chunks.len(), direct + hook_hits, direct, hook_hits,
            self.misses.load(Ordering::Relaxed), self.shuffle_hits.load(Ordering::Relaxed),
            self.shuffle_misses.load(Ordering::Relaxed), unused, s.late_dropped, s.dropped_entries,
            s.codec_failures, worker_ns as f64 * 1e-9, s.worker_wait_ns as f64 * 1e-9,
            self.started.elapsed().as_secs_f64(), s.peak, s.peak_hooked, self.budget, restored, jobs,
        )
    }

    fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        let _s = self.st.lock().unwrap();
        self.cv.notify_all();
    }
}

fn active() -> Option<Arc<Session>> {
    ACTIVE.lock().unwrap().clone()
}

/// Shuffle entry while a frame is open: a chunk the caller sent through
/// H5Dwrite is matched by content (sampled hash, then every byte) and its
/// shuffled bytes are copied in; anything else goes to HDF5's own function.
unsafe extern "C" fn shuffle_filter(
    flags: c_uint, cd_nelmts: usize, cd_values: *const c_uint, nbytes: usize,
    buf_size: *mut usize, buf: *mut *mut c_void,
) -> usize {
    let lib = match LIB.get() { Some(lib) => lib, None => return 0 };
    let original = lib.original_shuffle;
    if flags & H5Z_FLAG_REVERSE != 0 || cd_nelmts < 1 || cd_values.is_null()
        || *cd_values != 4 || buf.is_null() || (*buf).is_null()
        || buf_size.is_null() || *buf_size < nbytes {
        return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
    }
    let Some(session) = active() else {
        return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
    };
    if session.shadow.load(Ordering::Relaxed) {
        // A shadow dataset's chunk: left as it is, so the deflate entry reads its tag.
        return nbytes;
    }
    let input = std::slice::from_raw_parts(*buf as *const u8, nbytes);
    let key = sample_hash(input);
    let candidates: Vec<Arc<Built>> = {
        let s = session.st.lock().unwrap();
        s.hooks.iter().filter(|e| e.key_unshuffled == key && e.raw_bytes == nbytes
                              && !e.shuffle_used.load(Ordering::Relaxed)).cloned().collect()
    };
    for entry in candidates {
        if entry.unshuffled.as_deref() == Some(input) {
            if let Some(shuffled) = &entry.shuffled {
                std::ptr::copy_nonoverlapping(shuffled.as_ptr(), *buf as *mut u8, nbytes);
                entry.shuffle_used.store(true, Ordering::Relaxed);
                session.shuffle_hits.fetch_add(1, Ordering::Relaxed);
                return nbytes;
            }
        }
    }
    session.shuffle_misses.fetch_add(1, Ordering::Relaxed);
    original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf)
}

/// Deflate entry while a frame is open.
unsafe extern "C" fn filter(
    flags: c_uint, cd_nelmts: usize, cd_values: *const c_uint, nbytes: usize, buf_size: *mut usize,
    buf: *mut *mut c_void,
) -> usize {
    let lib = match LIB.get() {
        Some(lib) => lib,
        None => return 0,
    };
    let original = lib.original;
    if flags & H5Z_FLAG_REVERSE != 0 || cd_nelmts < 1 || cd_values.is_null() || buf.is_null()
        || (*buf).is_null() || buf_size.is_null() {
        return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
    }
    let Some(session) = active() else {
        return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
    };
    if session.shadow.load(Ordering::Relaxed) {
        // A shadow dataset's chunk leaves HDF5's cache: record its tag (its first element), store one byte.
        if nbytes >= 4 {
            let tag = f32::from_le_bytes(std::slice::from_raw_parts(*buf as *const u8, 4).try_into().unwrap());
            session.shadow_tags.lock().unwrap().push(tag as u64);
            return 1;
        }
        return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
    }
    let level = *cd_values as c_int;
    let input = std::slice::from_raw_parts(*buf as *const u8, nbytes);
    let key = sample_hash(input);
    let candidates: Vec<Arc<Built>> = {
        let s = session.st.lock().unwrap();
        s.hooks.iter().filter(|e| e.key_shuffled == key && e.raw_bytes == nbytes && e.level == level)
            .cloned().collect()
    };
    let mut found = None;
    for entry in candidates {
        if entry.shuffled.as_deref() == Some(input) {
            found = Some(entry);
            break;
        }
    }
    let Some(entry) = found else {
        session.misses.fetch_add(1, Ordering::Relaxed);
        return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
    };
    let len = entry.compressed.len();
    if *buf_size >= len {
        std::ptr::copy_nonoverlapping(entry.compressed.as_ptr(), *buf as *mut u8, len);
    } else {
        let out = (lib.alloc)(len, 0) as *mut u8;
        if out.is_null() {
            session.misses.fetch_add(1, Ordering::Relaxed);
            return original(flags, cd_nelmts, cd_values, nbytes, buf_size, buf);
        }
        std::ptr::copy_nonoverlapping(entry.compressed.as_ptr(), out, len);
        (lib.free)(*buf);
        *buf = out as *mut c_void;
        *buf_size = len;
    }
    {
        let mut s = session.st.lock().unwrap();
        if let Some(pos) = s.hooks.iter().position(|e| Arc::ptr_eq(e, &entry)) {
            s.hooks.swap_remove(pos);
            s.hooked -= entry.held;
            session.cv.notify_all();
        }
    }
    session.hook_hits.fetch_add(1, Ordering::Relaxed);
    len
}

unsafe fn register_entries(lib: &Lib) -> Result<(), String> {
    for (original, entry) in [(lib.deflate, filter as FilterFn), (lib.shuffle, shuffle_filter as FilterFn)] {
        let original = &*original;
        // Leaked on purpose: the table holds a copy, and this is a few bytes per frame.
        let mine = Box::leak(Box::new(H5ZClass2 {
            version: original.version, id: original.id, encoder_present: original.encoder_present,
            decoder_present: original.decoder_present, name: original.name, can_apply: original.can_apply,
            set_local: original.set_local, filter: Some(entry),
        }));
        if (lib.register)(mine) < 0 {
            return Err(format!("H5Z_register refused the replacement entry for filter {}", original.id));
        }
    }
    Ok(())
}

/// Open a frame: start `threads` workers with `budget_bytes` of room and a
/// window of `window` chunks, using `codec`, and point HDF5's shuffle and
/// deflate entries at the exact-byte filters.  Jobs are pushed with
/// [`hex_he_push`]; their arrays must stay alive and unchanged until
/// [`hex_hd_end`] returns.
#[no_mangle]
pub unsafe extern "C" fn hex_he_begin(
    threads: c_uint, budget_bytes: u64, window: c_uint, codec: c_int, err: *mut c_char, errlen: usize,
) -> c_int {
    let Some(lib) = LIB.get() else {
        err_out(err, errlen, "hex_hd_init has not bound an HDF5 library");
        return -1;
    };
    if ACTIVE.lock().unwrap().is_some() {
        err_out(err, errlen, "a frame is already open");
        return -1;
    }
    if codec != CODEC_ZLIB && codec != CODEC_LIBDEFLATE {
        err_out(err, errlen, &format!("unknown codec {codec}"));
        return -1;
    }
    let session = Session::new(threads as usize, budget_bytes as usize, window as usize, codec, Some(lib.compress2));
    {
        let mut handles = WORKERS.lock().unwrap();
        for _ in 0..session.workers {
            let s = session.clone();
            handles.push(std::thread::spawn(move || s.worker()));
        }
    }
    *ACTIVE.lock().unwrap() = Some(session);
    if let Err(e) = register_entries(lib) {
        let _ = hex_hd_end(std::ptr::null_mut(), 0);
        err_out(err, errlen, &e);
        return -1;
    }
    0
}

/// Add one variable; returns its job number, or -1 with the reason in `err`.
#[no_mangle]
pub unsafe extern "C" fn hex_he_push(job: *const HexJob, err: *mut c_char, errlen: usize) -> i64 {
    let Some(session) = active() else {
        err_out(err, errlen, "no frame is open");
        return -1;
    };
    match session.push(*job) {
        Ok(i) => i as i64,
        Err(e) => {
            err_out(err, errlen, &e);
            -1
        }
    }
}

/// No more variables will be pushed for this frame.
#[no_mangle]
pub extern "C" fn hex_he_close_input() {
    if let Some(session) = active() {
        session.close_input();
    }
}

/// Write chunks [first, first + count) of job `job` straight into dataset
/// `dset` with H5Dwrite_chunk, in order, each as soon as it is built.
#[no_mangle]
pub unsafe extern "C" fn hex_he_write_direct(
    job: u64, first: u64, count: u64, dset: i64, err: *mut c_char, errlen: usize,
) -> c_int {
    let ks: Vec<u64> = (first..first + count).collect();
    hex_he_write_direct_list(job, ks.as_ptr(), ks.len(), dset, err, errlen)
}

/// Write the listed chunks of job `job` straight into dataset `dset`, in the
/// listed order (the order HDF5's chunk cache would have written them).
#[no_mangle]
pub unsafe extern "C" fn hex_he_write_direct_list(
    job: u64, ks: *const u64, n: usize, dset: i64, err: *mut c_char, errlen: usize,
) -> c_int {
    let ks: Vec<u64> = if n == 0 { Vec::new() } else { std::slice::from_raw_parts(ks, n).to_vec() };
    let Some(session) = active() else {
        err_out(err, errlen, "no frame is open");
        return -1;
    };
    let Some(write_chunk) = LIB.get().and_then(|l| l.write_chunk) else {
        err_out(err, errlen, "the bound HDF5 has no H5Dwrite_chunk");
        return -1;
    };
    let j = job as usize;
    let spec = {
        let s = session.st.lock().unwrap();
        match s.jobs.get(j) {
            Some(spec) => *spec,
            None => {
                err_out(err, errlen, &format!("no job {j}"));
                return -1;
            }
        }
    };
    for k in ks {
        let built = match session.take(j, k) {
            Ok(b) => b,
            Err(e) => {
                err_out(err, errlen, &e);
                return -1;
            }
        };
        if built.compressed.is_empty() {
            session.release(built.held);
            err_out(err, errlen, &format!("the codec failed on chunk {k} of job {j}"));
            return -1;
        }
        let nl = spec.n_levels();
        let (ci, li) = (built.within / nl, built.within % nl);
        let offset: [u64; 3] = [0, ci * spec.chunk_cells, li * spec.chunk_levels];
        let started = Instant::now();
        let rc = write_chunk(dset, H5P_DEFAULT, 0, offset.as_ptr(), built.compressed.len(),
                             built.compressed.as_ptr() as *const c_void);
        let write_ns = started.elapsed().as_nanos() as u64;
        {
            let mut s = session.st.lock().unwrap();
            let t = &mut s.stats[j];
            t.write_ns += write_ns;
            t.bytes_in += built.raw_bytes as u64;
            t.bytes_out += built.compressed.len() as u64;
            t.direct += 1;
            s.reserved -= built.held;
            session.cv.notify_all();
        }
        drop(built);
        if rc < 0 {
            err_out(err, errlen, &format!("H5Dwrite_chunk failed on chunk {k} of job {j} (rc {rc})"));
            return -1;
        }
    }
    0
}

/// Take chunk `k` of job `job` for HDF5's own H5Dwrite: returns 0 and its
/// unshuffled file-order bytes (valid until [`hex_he_release`] with `handle`),
/// 1 when the codec failed on it (the caller writes its own block and HDF5
/// compresses it), or -1 with the reason.
#[no_mangle]
pub unsafe extern "C" fn hex_he_take_hook(
    job: u64, k: u64, data: *mut *const u8, len: *mut usize, handle: *mut u64, err: *mut c_char, errlen: usize,
) -> c_int {
    let Some(session) = active() else {
        err_out(err, errlen, "no frame is open");
        return -1;
    };
    let j = job as usize;
    let built = match session.take(j, k) {
        Ok(b) => b,
        Err(e) => {
            err_out(err, errlen, &e);
            return -1;
        }
    };
    if built.compressed.is_empty() || built.unshuffled.is_none() {
        session.release(built.held);
        return 1;
    }
    let entry = Arc::new(built);
    let mut s = session.st.lock().unwrap();
    let id = s.next_handle;
    s.next_handle += 1;
    let raw = entry.unshuffled.as_ref().unwrap();
    *data = raw.as_ptr();
    *len = raw.len();
    *handle = id;
    let t = &mut s.stats[j];
    t.bytes_in += entry.raw_bytes as u64;
    t.bytes_out += entry.compressed.len() as u64;
    t.hooked += 1;
    s.reserved -= entry.held;
    s.hooked += entry.held;
    s.peak_hooked = s.peak_hooked.max(s.hooked);
    session.cv.notify_all();
    s.hooks.push(entry.clone());
    s.held.insert(id, entry);
    0
}

/// The caller's H5Dwrite of a taken chunk has returned.
#[no_mangle]
pub extern "C" fn hex_he_release(handle: u64, write_ns: u64, job: u64) {
    if let Some(session) = active() {
        let mut s = session.st.lock().unwrap();
        s.held.remove(&handle);
        if let Some(t) = s.stats.get_mut(job as usize) {
            t.write_ns += write_ns;
        }
    }
}

/// Shadow mode on (1) or off (0); 2 counts the tags so far.  While it is on, the filter entries do not
/// filter: the shuffle entry leaves a chunk as it is and the deflate entry
/// records the chunk's first element (the caller's tag) and stores one byte.
/// The caller writes a throwaway in-memory dataset shaped like a real one,
/// each chunk tagged with its number, and so learns the order in which HDF5's
/// chunk cache sends chunks to the file.  Turning it off returns the tags.
#[no_mangle]
pub unsafe extern "C" fn hex_he_shadow(on: c_int, tags: *mut u64, cap: usize) -> i64 {
    let Some(session) = active() else { return -1 };
    if on == 2 {
        // How many tags so far, shadow mode unchanged.
        return session.shadow_tags.lock().unwrap().len() as i64;
    }
    session.shadow.store(on != 0, Ordering::Relaxed);
    let mut got = session.shadow_tags.lock().unwrap();
    if on != 0 {
        got.clear();
        return 0;
    }
    let n = got.len().min(cap);
    if n > 0 && !tags.is_null() {
        std::ptr::copy_nonoverlapping(got.as_ptr(), tags, n);
    }
    let all = got.len() as i64;
    got.clear();
    all
}

/// Discard job `job`'s chunks (the caller writes that variable another way).
#[no_mangle]
pub extern "C" fn hex_he_drop(job: u64) {
    if let Some(session) = active() {
        session.drop_job(job as usize);
    }
}

/// Close the frame: restore HDF5's shuffle and deflate entries, stop and join
/// the workers, and write the frame's counts as JSON into `out`.
#[no_mangle]
pub unsafe extern "C" fn hex_hd_end(out: *mut c_char, outlen: usize) -> c_int {
    let Some(lib) = LIB.get() else { return -1 };
    let restored_deflate = (lib.register)(lib.deflate);
    let restored_shuffle = (lib.register)(lib.shuffle);
    let session = ACTIVE.lock().unwrap().take();
    let Some(session) = session else { return -1 };
    session.stop();
    for h in WORKERS.lock().unwrap().drain(..) {
        let _ = h.join();
    }
    let text = session.stats_json(&lib.hdf5_path, restored_deflate >= 0 && restored_shuffle >= 0);
    err_out(out, outlen, &text);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zlib() -> Compress2 {
        unsafe {
            let h = dlopen(b"libz.so.1\0".as_ptr() as *const c_char, RTLD_NOW);
            assert!(!h.is_null(), "libz.so.1");
            std::mem::transmute(sym(h, b"compress2\0").unwrap())
        }
    }

    fn field(levels: usize, cells: usize, seed: u32) -> Vec<f32> {
        let mut v = Vec::with_capacity(levels * cells);
        let mut x = seed.wrapping_mul(2654435761);
        for l in 0..levels {
            for c in 0..cells {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let noise = (x % 1000) as f32 * 1e-4;
                v.push(280.0 - 0.5 * l as f32 + (c as f32 * 1e-4).sin() * 3.0 + noise);
            }
        }
        v
    }

    fn job(src: &[f32], levels: u64, cells: u64, cc: u64, lc: u64, hook_from: u64) -> HexJob {
        HexJob { src: src.as_ptr(), levels, cells, chunk_cells: cc, chunk_levels: lc, level: 1, shuffle: 1,
                 fill_bits: 9.969_21e36_f32.to_bits(), transposed: 1, hook_from, hook_also: u64::MAX }
    }

    /// Reference: the chunk built alone and compressed alone.
    fn reference(j: &HexJob, within: u64) -> Vec<u8> {
        let mut out = vec![0u8; j.chunk_elements() * 4];
        build_chunk(j, within, &mut out, None);
        Codec::new(CODEC_ZLIB, Some(zlib())).unwrap().compress(&out, 1).unwrap()
    }

    fn run(session: &Arc<Session>, jobs: &[HexJob], delay_every: u64) -> (u64, Vec<Vec<u8>>) {
        let mut handles = Vec::new();
        for _ in 0..session.workers {
            let s = session.clone();
            handles.push(std::thread::spawn(move || s.worker()));
        }
        let mut taken = 0;
        let mut firsts = Vec::new();
        let ids: Vec<usize> = jobs.iter().map(|j| session.push(*j).unwrap()).collect();
        session.close_input();
        for (id, j) in ids.iter().zip(jobs) {
            for k in 0..j.chunks() {
                let built = session.take(*id, k).unwrap();
                if k == 0 {
                    firsts.push(built.compressed.clone());
                }
                session.release(built.held);
                taken += 1;
                if delay_every > 0 && taken % delay_every == 0 {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
        for h in handles {
            h.join().unwrap();
        }
        (taken, firsts)
    }

    #[test]
    fn ordered_window_leaves_nothing_behind_under_a_tight_budget() {
        // 16 variables (4 arrays, each pushed 4 times) of 25 chunks: 400 chunks
        // with room for about four, the writer pausing now and then.
        let (levels, cells) = (127usize, 20_000usize);
        let arrays: Vec<Vec<f32>> = (0..4).map(|s| field(levels, cells, s + 1)).collect();
        let jobs: Vec<HexJob> = (0..16).map(|i| job(&arrays[i % 4], levels as u64, cells as u64, 4001, 26, u64::MAX))
            .collect();
        assert_eq!(jobs[0].chunks(), 25);
        let chunk = jobs[0].chunk_elements() * 4;
        let session = Session::new(8, 4 * zlib_bound(chunk), 64, CODEC_ZLIB, Some(zlib()));
        let (taken, firsts) = run(&session, &jobs, 7);
        assert_eq!(taken, 400);
        let s = session.st.lock().unwrap();
        assert!(s.ready.is_empty() && s.hooks.is_empty(), "orphans left");
        assert_eq!(s.reserved, 0);
        assert!(s.peak <= session.budget, "peak {} over budget {}", s.peak, session.budget);
        drop(s);
        for (i, first) in firsts.iter().enumerate() {
            assert_eq!(*first, reference(&jobs[i], 0), "job {i} chunk 0 differs from compress2 alone");
        }
    }

    #[test]
    fn edge_chunks_carry_the_fill_and_file_order_sources_match_transposed() {
        let (levels, cells) = (13usize, 1003usize);
        let a = field(levels, cells, 9);
        let mut file_order = vec![0f32; levels * cells];
        for l in 0..levels {
            for c in 0..cells {
                file_order[c * levels + l] = a[l * cells + c];
            }
        }
        let t = job(&a, levels as u64, cells as u64, 400, 5, 0);
        let mut f = t;
        f.src = file_order.as_ptr();
        f.transposed = 0;
        for within in 0..t.chunks() {
            let (mut x, mut y) = (vec![0u8; t.chunk_elements() * 4], vec![0u8; t.chunk_elements() * 4]);
            let (mut rx, mut ry) = (vec![0u8; x.len()], vec![0u8; x.len()]);
            build_chunk(&t, within, &mut x, Some(&mut rx));
            build_chunk(&f, within, &mut y, Some(&mut ry));
            assert_eq!(x, y);
            assert_eq!(rx, ry);
        }
        // The last chunk's padding is the fill value's bytes.
        let mut raw = vec![0u8; t.chunk_elements() * 4];
        let mut out = vec![0u8; raw.len()];
        build_chunk(&t, t.chunks() - 1, &mut out, Some(&mut raw));
        assert_eq!(&raw[raw.len() - 4..], &9.969_21e36_f32.to_bits().to_le_bytes());
    }

    #[test]
    fn a_dropped_variable_frees_its_room_and_late_entries() {
        let (levels, cells) = (31usize, 9000usize);
        let a = field(levels, cells, 3);
        let jobs: Vec<HexJob> = (0..6).map(|_| job(&a, levels as u64, cells as u64, 1000, 8, u64::MAX)).collect();
        let session = Session::new(4, 64 << 20, 16, CODEC_ZLIB, Some(zlib()));
        let mut handles = Vec::new();
        for _ in 0..session.workers {
            let s = session.clone();
            handles.push(std::thread::spawn(move || s.worker()));
        }
        let ids: Vec<usize> = jobs.iter().map(|j| session.push(*j).unwrap()).collect();
        session.close_input();
        session.drop_job(ids[0]);
        session.drop_job(ids[3]);
        for &id in &ids {
            if id == ids[0] || id == ids[3] {
                assert!(session.take(id, 0).is_err());
                continue;
            }
            for k in 0..jobs[id].chunks() {
                let b = session.take(id, k).unwrap();
                session.release(b.held);
            }
        }
        for h in handles {
            h.join().unwrap();
        }
        let s = session.st.lock().unwrap();
        assert!(s.ready.is_empty());
        assert_eq!(s.reserved, 0);
    }

    #[test]
    fn libdeflate_streams_inflate_to_the_chunk() {
        let a = field(7, 5000, 4);
        let j = job(&a, 7, 5000, 5000, 7, u64::MAX);
        let mut out = vec![0u8; j.chunk_elements() * 4];
        build_chunk(&j, 0, &mut out, None);
        let stream = Codec::new(CODEC_LIBDEFLATE, None).unwrap().compress(&out, 1).unwrap();
        unsafe {
            let d = libdeflate_sys::libdeflate_alloc_decompressor();
            let mut back = vec![0u8; out.len()];
            let mut got = 0usize;
            let rc = libdeflate_sys::libdeflate_zlib_decompress(d, stream.as_ptr() as *const c_void, stream.len(),
                                                               back.as_mut_ptr() as *mut c_void, back.len(), &mut got);
            libdeflate_sys::libdeflate_free_decompressor(d);
            assert_eq!(rc, 0);
            assert_eq!(got, out.len());
            assert_eq!(back, out);
        }
        assert_eq!(&stream[..1], &[0x78], "a zlib stream (HDF5 filter 1)");
    }

    /// The 15 km L127 shape at full size: 16 fields (4 arrays x 4), 400
    /// chunks of [1, 524289, 26], the old 2 GiB budget.  About 21 GB of input:
    /// run it explicitly (`cargo test --release -- --ignored`).
    #[test]
    #[ignore]
    fn fifteen_km_l127_400_chunks_two_gib_no_orphans() {
        let (levels, cells) = (127usize, 2_621_442usize);
        let arrays: Vec<Vec<f32>> = (0..4).map(|s| field(levels, cells, s + 11)).collect();
        let jobs: Vec<HexJob> = (0..16).map(|i| job(&arrays[i % 4], levels as u64, cells as u64, 524_289, 26, u64::MAX))
            .collect();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let session = Session::new(threads, 2 << 30, threads * 3, CODEC_ZLIB, Some(zlib()));
        let started = Instant::now();
        let (taken, _) = run(&session, &jobs, 0);
        let s = session.st.lock().unwrap();
        println!("chunks {taken} workers {threads} peak {} budget {} wall {:.1}s orphans {}",
                 s.peak, session.budget, started.elapsed().as_secs_f64(), s.ready.len() + s.hooks.len());
        assert_eq!(taken, 400);
        assert!(s.ready.is_empty() && s.hooks.is_empty());
        assert!(s.peak <= session.budget);
    }
}
