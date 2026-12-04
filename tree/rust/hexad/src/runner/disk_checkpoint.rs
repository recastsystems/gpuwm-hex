//! Bounded transfers from immutable, flat checkpoint files. The open handle pins the
//! file identity even when the reverse schedule removes or replaces its directory entry.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

pub(super) const CHUNK: usize = 16 << 20;

pub(super) struct DiskImage {
    file: Mutex<File>,
    bytes: usize,
}

impl DiskImage {
    pub(super) fn open(path: &Path, bytes: usize) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let found = file.metadata().map_err(|e| e.to_string())?.len();
        if found != bytes as u64 {
            return Err(format!("{}: expected {bytes} checkpoint bytes, found {found}", path.display()));
        }
        Ok(Self { file: Mutex::new(file), bytes })
    }

    /// Each span has (allocation, offset in file, length, address on device).
    /// The visitor sees one chunk at a time, in the same order as the stock DMA.
    pub(super) fn visit(
        &self,
        spans: &[(u64, usize, usize, u64)],
        chunk: usize,
        mut use_bytes: impl FnMut(usize, usize, u64, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut file = self.file.lock().map_err(|_| "checkpoint reader panicked")?;
        let mut position = file.stream_position().map_err(|e| e.to_string())? as usize;
        let mut buffer = vec![0; chunk.min(self.bytes)];
        for (i, &(id, offset, len, addr)) in spans.iter().enumerate() {
            if offset.checked_add(len).is_none_or(|end| end > self.bytes) {
                return Err(format!("checkpoint allocation {id} is outside the saved file"));
            }
            if position != offset {
                file.seek(SeekFrom::Start(offset as u64)).map_err(|e| e.to_string())?;
            }
            for sub in (0..len).step_by(chunk) {
                let n = chunk.min(len - sub);
                file.read_exact(&mut buffer[..n]).map_err(|e| format!("checkpoint read {id} at {sub}: {e}"))?;
                use_bytes(i, sub, addr + sub as u64, &buffer[..n])?;
            }
            position = offset + len;
        }
        Ok(())
    }
}

/// Counts in the original allocation coordinates; a trailing partial word is one word.
pub(super) fn word_counts(start: usize, actual: &[u8], expected: &[u8], residue: &[(usize, usize)])
    -> (u64, u64, Option<usize>) {
    assert_eq!(actual.len(), expected.len());
    if actual == expected { return (0, 0, None); }
    let (mut bad, mut excluded, mut first) = (0, 0, None);
    for (w, (a, b)) in actual.chunks(4).zip(expected.chunks(4)).enumerate() {
        if a == b { continue; }
        let at = start + 4*w;
        if residue.iter().any(|&(off, len)| at >= off && at-off < len) {
            excluded += 1;
        } else {
            bad += 1;
            first.get_or_insert(at);
        }
    }
    (bad, excluded, first)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_streamed_restore_and_redo_after_unlink() {
        let path = std::env::temp_dir().join(format!("hexad-recover-{}",std::process::id()));
        let bytes: Vec<_> = (0..83u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let image = DiskImage::open(&path, bytes.len()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let spans = [(2,0,35,100),(8,40,43,200)];
        let mut got = Vec::new();
        let mut counts = (0,0,None);
        image.visit(&spans,16,|i, sub, addr, data| {
            assert_eq!(spans[i].3+sub as u64,addr);
            got.extend_from_slice(data);
            let mut copy=data.to_vec();
            if i==1 && sub==32 { copy[1]^=1; copy[10]^=1; }
            let (bad, exc, first)=word_counts(sub,&copy,data,&[(32,4)]);
            counts.0+=bad; counts.1+=exc;
            if first.is_some(){counts.2=first;}
            Ok(())
        }).unwrap();
        assert_eq!(got,[&bytes[..35],&bytes[40..]].concat());
        assert_eq!(counts,(1,1,Some(40)));
        assert!(image.visit(&[(2,80,5,0)],16,|_,_,_,_|Ok(())).is_err());
    }
}
