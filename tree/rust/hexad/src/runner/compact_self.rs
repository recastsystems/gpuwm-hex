//! Compact host snapshots for field-weighted self-dot checks.
use super::SelfOut;
use std::ops::Range;

pub(crate) struct Layout {
    // Each original physical byte span and its byte offset in the compact buffer.
    spans: Vec<(Range<usize>, usize)>,
    pub(crate) units: Vec<(u64, usize, usize)>,
    pub(crate) bytes: usize,
    arena_bytes: usize,
}

impl Layout {
    pub(crate) fn new(arena_bytes: usize, units: &[(u64, usize, usize)]) -> Option<Self> {
        let mut ranges = Vec::with_capacity(units.len());
        for &(_, start, words) in units {
            let end = start.checked_add(words.checked_mul(4)?)?;
            if end > arena_bytes { return None; }
            if words != 0 { ranges.push(start..end); }
        }
        ranges.sort_unstable_by_key(|r| r.start);
        let mut joined: Vec<Range<usize>> = Vec::new();
        for range in ranges {
            if let Some(last) = joined.last_mut().filter(|r| range.start < r.end) {
                last.end = last.end.max(range.end);
            } else {
                joined.push(range);
            }
        }
        let mut bytes = 0;
        let spans: Vec<_> = joined.into_iter().map(|r| {
            let start = bytes;
            bytes += r.len();
            (r, start)
        }).collect();
        // Dense pool-unit checks use the ordinary transfer pipeline.
        if bytes > (256 << 20) || bytes > arena_bytes / 4 { return None; }
        let compact_units = units.iter().map(|&(id, lo, n)| {
            if n == 0 { return (id, 0, 0); }
            let index = spans.partition_point(|(r, _)| r.end <= lo);
            let (range, start) = &spans[index];
            (id, start + (lo - range.start), n)
        }).collect();
        Some(Self { spans, units: compact_units, bytes, arena_bytes })
    }

    pub(crate) fn gather(&self, mut copy: impl FnMut(Range<usize>, &mut [u8]) -> Result<(), String>) -> Result<Vec<u8>, String> {
        let mut packed = vec![0; self.bytes];
        for (r, start) in &self.spans {
            copy(r.clone(), &mut packed[*start..*start + r.len()])?;
        }
        Ok(packed)
    }

    fn original_offset(&self, compact: usize) -> usize {
        let index = self.spans.partition_point(|(_, start)| *start <= compact) - 1;
        let (range, start) = &self.spans[index];
        range.start + (compact - start)
    }

    pub(crate) fn expand(&self, mut out: SelfOut) -> SelfOut {
        let mut y = vec![0; self.arena_bytes];
        for (range, start) in &self.spans {
            y[range.clone()].copy_from_slice(&out.y[*start..*start + range.len()]);
        }
        out.y = y;
        for (_, offset, _, _) in &mut out.parts { *offset = self.original_offset(*offset); }
        if let Some(floor) = &mut out.floor {
            for (offset, _, _) in &mut floor.scale { *offset = self.original_offset(*offset); }
        }
        for row in &mut out.dumps {
            let compact = row["first_byte"].as_u64().expect("self-dot dump's first_byte is unsigned");
            row["first_byte"] = self.original_offset(compact as usize).into();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{floor_receipt, self_weights_pow2, FloorSpec};

    #[test]
    fn compact_matches_dense_word_for_word_and_in_all_diagnostics() {
        let n = 1024;
        let bytes = |words: Vec<f32>| words.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let s = bytes((0..n).map(|k| [f32::NAN, 0., -0., -1.5, 0.03, 2.1e-29, 7e18, -23.5, 0.5][k%9]).collect());
        let g = bytes((0..n).map(|k| [0., -0., -0.7, 1., f32::NAN][k%5]).collect());
        let primal = bytes((0..n).map(|k| 0.7*k as f32).collect());
        let floor = FloorSpec::parse("4:11=8,17=6,99=7").unwrap();
        for overlap in [false, true] {
            // Out of address order, two pieces with one id, a stacked plane, a zero-size unit and two adjacent units.
            let units = [(11, 532, 16), (17, 64, 15), (30001, if overlap {96} else {248}, 20),
                         (11, 700, 4), (8, 332, 0), (25, 596, 11)];
            let layout = Layout::new(s.len(), &units).unwrap();
            let pack = |src: &[u8]| layout.gather(|r, dst| { dst.copy_from_slice(&src[r]); Ok(()) }).unwrap();
            let (ps, pg, pp) = (pack(&s), pack(&g), pack(&primal));
            for only in [None, Some(&[11u64, 17][..]), Some(&[][..])] {
                for pow in [0, 5, -7] {
                    for fs in [None, Some(&floor)] {
                        let original = self_weights_pow2(&s, &g, &units, only, Some(100), Some(&primal), fs, pow);
                        let compact = layout.expand(self_weights_pow2(&ps, &pg, &layout.units, only, Some(100), Some(&pp), fs, pow));
                        assert_eq!(original.y, compact.y);
                        assert_eq!(original.p.to_bits(), compact.p.to_bits());
                        assert_eq!(original.pcomp.0.to_bits(), compact.pcomp.0.to_bits());
                        assert_eq!(original.pcomp.1.to_bits(), compact.pcomp.1.to_bits());
                        assert_eq!((original.used, original.skipped, original.words), (compact.used, compact.skipped, compact.words));
                        assert_eq!(original.per, compact.per);
                        assert_eq!(original.parts, compact.parts);
                        assert_eq!(original.dumps, compact.dumps);
                        assert_eq!(original.floor.as_ref().map(floor_receipt), compact.floor.as_ref().map(floor_receipt));
                        assert_eq!(original.floor.map(|f| f.scale), compact.floor.map(|f| f.scale));
                    }
                }
            }
        }
    }

    #[test]
    fn compact_rejects_dense_and_invalid_maps_and_preserves_empty_arenas() {
        assert!(Layout::new(1024, &[(0, 0, 65)]).is_none());
        assert!(Layout::new(1024, &[(0, 1024, 1)]).is_none());
        assert!(Layout::new(1024, &[(0, usize::MAX, 1)]).is_none());
        assert!(Layout::new(usize::MAX, &[(0, 0, usize::MAX)]).is_none());
        let empty = Layout::new(4096, &[]).unwrap();
        assert_eq!(empty.bytes, 0);
        assert_eq!(empty.gather(|_, _| unreachable!()).unwrap(), vec![] as Vec<u8>);
    }
}
