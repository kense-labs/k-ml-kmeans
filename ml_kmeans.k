namespace ml_kmeans;

import std;
import math;
import .internal.ml_kmeans_core;

struct KMeansResult {
    ok:      bool    = false,
    rc:      i64     = 0,
    k:       i64     = 0,
    inertia: f64     = 0.0,
    centers: f64[4]  = [0.0; 4],
    assign:  i64[16] = [0; 16],
}

inline fn kmeans_diagnostic(rc: i64) -> const u8[:] {
    if rc == 0 { return "ok"; }
    return "invalid cluster count k (1..4), sample size, or max_iter";
}

inline fn fit_clusters(xs: const f64[:], k: i64, max_iter: i64) -> KMeansResult {
    let n = xs.len;
    if k < 1 || k > 4 || n < k || n > 16 || max_iter < 1 {
        return KMeansResult { ok: false, rc: 1, .. };
    }
    var out = KMeansResult { ok: true, rc: 0, k: k, .. };
    for c in 0..k { out.centers[c] = xs[(c * n) / k]; }
    for it in 0..max_iter {
        for i in 0..n {
            out.assign[i] = ml_kmeans_core::nearest_center(xs[i], out.centers[..], k);
        }
        var sums: f64[4] = [0.0; 4];
        var cnts: i64[4] = [0; 4];
        for i in 0..n {
            let c = out.assign[i] & 3;
            sums[c] += xs[i];
            cnts[c] += 1;
        }
        for c in 0..k {
            if cnts[c] > 0 { out.centers[c] = sums[c] / (cnts[c] * 1.0); }
        }
    }
    var inertia = 0.0;
    for i in 0..n {
        let c = ml_kmeans_core::nearest_center(xs[i], out.centers[..], k) & 3;
        out.assign[i] = c;
        let d = xs[i] - out.centers[c];
        inertia += d * d;
    }
    out.inertia = inertia;
    return out;
}
