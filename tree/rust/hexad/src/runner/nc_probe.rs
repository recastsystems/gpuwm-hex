// SPDX-License-Identifier: Apache-2.0
// Diagnostic for one forecast launch. Sampling columns reduces the size of the
// independent-column TEMPO problem. All level and species values are retained.
use super::*;

unsafe fn gather(
    cuda: &Cuda,
    arena: &mut Arena,
    ptr: u64,
    levels: usize,
    nc: usize,
    cols: &[usize],
) -> Result<u64, String> {
    if ptr == 0 {
        return Ok(0);
    }
    let v = get::<f32>(cuda, ptr, levels * nc)?;
    let mut selected = Vec::with_capacity(levels * cols.len());
    for row in v.chunks_exact(nc) {
        selected.extend(cols.iter().map(|&c| row[c]));
    }
    let dst = arena.take(4 * selected.len())?;
    put(cuda, dst, &selected)?;
    Ok(dst)
}

pub(super) unsafe fn run(
    op: &TempoAdw,
    cuda: &Cuda,
    arena: &mut Arena,
    full: &Snap,
    seed: u64,
) -> Result<Value, String> {
    let nc = full.columns;
    let nz = full.nz;
    let counts = get::<f32>(cuda, full.fpost[12], nz * nc)?;
    let mut maxima = vec![0.0_f32; nc];
    for row in counts.chunks_exact(nc) {
        for (max, value) in maxima.iter_mut().zip(row) {
            *max = max.max(*value);
        }
    }
    let mut wet: Vec<_> = (0..nc).filter(|&i| maxima[i] > 0.0).collect();
    wet.sort_by(|&a, &b| maxima[a].total_cmp(&maxima[b]));
    let mut cols: Vec<_> = (0..16).map(|i| (nc - 1) * i / 15).collect();
    if !wet.is_empty() {
        cols.extend((0..32).map(|i| wet[(wet.len() - 1) * i / 31]));
    }
    cols.sort_unstable();
    cols.dedup();

    let mut s = full.clone();
    s.columns = cols.len();
    let n = s.columns;
    for k in 0..18 {
        s.fsnap[k] = gather(cuda, arena, full.fsnap[k], nz, nc, &cols)?;
        s.fpost[k] = gather(cuda, arena, full.fpost[k], nz, nc, &cols)?;
    }
    for k in 0..10 {
        s.ssnap[k] = gather(cuda, arena, full.ssnap[k], 1, nc, &cols)?;
        s.spost[k] = gather(cuda, arena, full.spost[k], 1, nc, &cols)?;
    }
    for k in 0..4 {
        s.ppost[k] = gather(cuda, arena, full.ppost[k], nz, nc, &cols)?;
    }
    s.blsnap = gather(cuda, arena, full.blsnap, 2 * nz, nc, &cols)?;
    let mut ft = [0u64; 20];
    ft[..18].copy_from_slice(&s.fsnap);
    let mut st = [0u64; 12];
    st[..10].copy_from_slice(&s.ssnap);
    s.ftab = arena.take(20 * 8)?;
    s.stab = arena.take(12 * 8)?;
    put(cuda, s.ftab, &ft)?;
    put(cuda, s.stab, &st)?;
    let start = arena.used;
    op.set_bl(cuda, s.blsnap)?;
    let control = op.launch_dot_in(cuda, arena, &s, seed, 1e-10, true)?;
    op.set_bl(cuda, 0)?;
    arena.used = start;
    // Use the exact window dispatch selected by the image environment, including its
    // float32/float64 interface. Accumulate both bilinear forms in float64.
    let total = (18 * nz + 10) * n;
    let a = arena.take(total * 8)?;
    let b = arena.take(total * 8)?;
    let mut led = dev::Ledger::new(cuda, 8 << 20)?;
    let outputs: Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> = (|| {
        let floor = [
            1., 1., 0.1, 1., 1e-6, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1., 1., 1., 1., 1., 1., 1e-9, 1e-3,
        ];
        let mut rng = Rng::new(seed);
        let mut x = vec![0.0; total];
        for k in 0..18 {
            if s.fsnap[k] == 0 {
                continue;
            }
            let p = get::<f32>(cuda, s.fsnap[k], nz * n)?;
            for (i, v) in p.iter().enumerate() {
                x[k * nz * n + i] = (rng.normal() * ((v.abs() as f64) + floor[k])) as f32 as f64;
            }
        }
        let mut y = vec![0.0; total];
        for v in &mut y[9 * nz * n..10 * nz * n] {
            *v = rng.normal() as f32 as f64;
        } // output f12 is nc
        put(cuda, a, &x)?;
        op.apply(cuda, arena, &s, a, b, false, false, &mut led)?;
        led.flush(cuda)?;
        let tx = get::<f64>(cuda, b, total)?;
        put(cuda, a, &y)?;
        op.apply(cuda, arena, &s, a, b, true, false, &mut led)?;
        led.flush(cuda)?;
        let aty = get::<f64>(cuda, b, total)?;
        Ok((x, y, tx, aty))
    })();
    led.unload(cuda);
    let (x, y, tx, aty) = outputs?;
    let mut scores = Vec::new();
    for cast in [false, true] {
        let cv = |v: f64| if cast { v as f32 as f64 } else { v };
        let l: f64 = y.iter().zip(&tx).map(|(&w, &v)| w * cv(v)).sum();
        let r: f64 = x.iter().zip(&aty).map(|(&w, &v)| w * cv(v)).sum();
        let lt: f64 = y.iter().zip(&tx).map(|(&w, &v)| (w * cv(v)).abs()).sum();
        let rt: f64 = x.iter().zip(&aty).map(|(&w, &v)| (w * cv(v)).abs()).sum();
        if ![r, l, lt, rt].iter().all(|v| v.is_finite()) || lt == 0. || rt == 0. {
            return Err("nonfinite or zero nc dot".into());
        }
        scores.push(
            json!({"cast_output_f32":cast,"lhs":l,"rhs":r,"abs_lhs_terms":lt,"abs_rhs_terms":rt,
                           "signed_dot_eps":(r-l)/(f32::EPSILON as f64*l.abs().max(r.abs())),
                           "signed_term_eps":(r-l)/(f32::EPSILON as f64*lt.max(rt))}),
        );
    }
    let term_eps = scores[1]["signed_term_eps"]
        .as_f64()
        .ok_or("missing term metric")?;
    let status = if control["status"] == "PASS" && term_eps.abs() <= 4.0 {
        "PASS"
    } else {
        "FAIL"
    };
    Ok(
        json!({"status":status,"what":"Independent nc-only weight after float32 output casting, tolerance four float32 epsilons of the larger absolute term sum, with a passing taped control",
        "columns":cols, "positive_nc_columns":wet.len(), "original_columns":nc,
        "seed":seed, "control":control,"window_scores":scores,
        "tlf_stats":op.tlf_stats.get(), "block_reverse_loaded":op.block_native.is_some()}),
    )
}
