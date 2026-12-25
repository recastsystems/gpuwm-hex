//! The project's own binary64 arc tangent, for tempo_table_compute: the same words on every host.
//!
//! THE BREAKAGE THIS PREVENTS: tempo_table_compute called the host C library's atan. glibc 2.36 (Debian 12) rounds
//! some arguments the other way from glibc 2.39 (Ubuntu 24.04) and 2.43 (the native reference host), so one of the
//! 770,560 binary64 words of TEMPO's tables changed with the host (a collection efficiency, 0.9280270657996368 for
//! 0.928027065799637), and a strict hrrrv5 run could not give the reference's words there.
//!
//! The argument is brought into [0, 1] (atan x = pi/2 - atan 1/x) and then next to k/16
//! (atan t = atan k/16 + atan (t - k/16)/(1 + t k/16)); the rest is the Taylor series, everything in pairs of
//! binary64 (about 100 bits), rounded once at the end. MEASURED: 0 of 20,000 values differ from exact arithmetic, over
//! 2^-26 to 2^60. The reference host's own atan is not correctly rounded everywhere (58,875 of 100,000,000 random
//! arguments), and the tables must hold its words: at 6 of the 15,982 distinct arguments the tables take it gives the
//! neighbouring binary64, and REFERENCE holds those, measured there. Rust never fuses a multiply-add on its own, so the words are
//! the same on every host.

type Pair = (f64, f64);

/// atan(k/16), k = 0..16, each as the nearest binary64 and the nearest binary64 to what is left.
const ATAN_16: [[u64; 2]; 17] = [
    [0x0000000000000000, 0x0000000000000000],
    [0x3faff55bb72cfdea, 0xbc3c934d86d23f1d],
    [0x3fbfd5ba9aac2f6e, 0xbc4cd37686760c17],
    [0x3fc7b97b4bce5b02, 0x3c5347b0b4f881ca],
    [0x3fcf5b75f92c80dd, 0x3c68ab6e3cf7afbd],
    [0x3fd362773707ebcc, 0xbc6963a544b672d8],
    [0x3fd6f61941e4def1, 0xbc7c63aae6f6e918],
    [0x3fda64eec3cc23fd, 0xbc724dec1b50b7ff],
    [0x3fddac670561bb4f, 0x3c7a2b7f222f65e2],
    [0x3fe0657e94db30d0, 0xbc7d5b495f6349e6],
    [0x3fe1e00babdefeb4, 0xbc5928df287a668f],
    [0x3fe345f01cce37bb, 0x3c81021137c71102],
    [0x3fe4978fa3269ee1, 0x3c72419a87f2a458],
    [0x3fe5d58987169b18, 0x3c60028e4bc5e7ca],
    [0x3fe700a7c5784634, 0xbc78c34d25aadef6],
    [0x3fe819d0b7158a4d, 0xbc7bf76229d3b917],
    [0x3fe921fb54442d18, 0x3c81a62633145c07],
];
const HALF_PI: [u64; 2] = [0x3ff921fb54442d18, 0x3c91a62633145c07];

/// [argument, the reference host's value] where that host (glibc 2.43) gives the neighbour of the correctly rounded value.
const REFERENCE: [[u64; 2]; 6] = [
    [0x4006d950570b488a, 0x3ff3be7ffe6b91c2],
    [0x400df12113a2a452, 0x3ff4f4938442990c],
    [0x402552b2f3b3e7e2, 0x3ff7a2eacb077d03],
    [0x402b095626c90bef, 0x3ff7f388d5723fca],
    [0x402b541e36a7a0fa, 0x3ff7f6c17cfebe4f],
    [0xbfe9f324e8f108ce, 0xbfe5cdc99b54d762],
];

fn pair(w: [u64; 2]) -> Pair { (f64::from_bits(w[0]), f64::from_bits(w[1])) }

fn quick_two_sum(a: f64, b: f64) -> Pair { let s = a + b; (s, b - (s - a)) }

fn two_sum(a: f64, b: f64) -> Pair {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

fn split(a: f64) -> Pair {
    let t = 134217729.0 * a;
    let hi = t - (t - a);
    (hi, a - hi)
}

fn two_prod(a: f64, b: f64) -> Pair {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

fn add(a: Pair, b: Pair) -> Pair {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = quick_two_sum(s, e + t);
    quick_two_sum(s, e + f)
}

fn neg(a: Pair) -> Pair { (-a.0, -a.1) }

fn mul(a: Pair, b: Pair) -> Pair {
    let (p, e) = two_prod(a.0, b.0);
    quick_two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

fn div(a: Pair, b: Pair) -> Pair {
    let q1 = a.0 / b.0;
    let r = add(a, neg(mul(b, (q1, 0.0))));
    let q2 = r.0 / b.0;
    let r = add(r, neg(mul(b, (q2, 0.0))));
    let q3 = r.0 / b.0;
    let (s, e) = quick_two_sum(q1, q2);
    add((s, e), (q3, 0.0))
}

pub fn atan(x: f64) -> f64 {
    if let Some(row) = REFERENCE.iter().find(|row| row[0] == x.to_bits()) { return f64::from_bits(row[1]); }
    let ax = x.abs();
    if !(ax >= f64::from_bits(0x3e40000000000000)) { return x; }        // below 2^-27 atan x rounds to x; a NaN stays one
    let a = if ax > f64::from_bits(0x4450000000000000) {                // past 2^70 it rounds to pi/2
        pair(HALF_PI)
    } else {
        let turned = ax > 1.0;
        let t = if turned { div((1.0, 0.0), (ax, 0.0)) } else { (ax, 0.0) };
        let k = (t.0 * 16.0 + 0.5) as usize;
        let c = k as f64 / 16.0;
        let r = div(add(t, (-c, 0.0)), add((1.0, 0.0), mul(t, (c, 0.0))));
        let square = mul(r, r);
        let mut s = div((1.0, 0.0), (27.0, 0.0));                        // |r| is at most 1/31: the next term is below 2^-130
        for n in (0..13).rev() {
            s = add(div((1.0, 0.0), ((2 * n + 1) as f64, 0.0)), neg(mul(square, s)));
        }
        let near = add(pair(ATAN_16[k]), mul(r, s));
        if turned { add(pair(HALF_PI), neg(near)) } else { near }
    };
    let v = a.0 + a.1;
    if x < 0.0 { -v } else { v }
}
