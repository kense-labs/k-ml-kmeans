namespace ml_kmeans_core;

import std;
import math;

inline fn nearest_center(x: f64, centers: const f64[:], k: i64) -> i64 {
    var best: i64 = 0;
    var best_d = abs(x - centers[0]);
    for c in 1..k {
        let d = abs(x - centers[c]);
        if d < best_d { best_d = d; best = c; }
    }
    return best;
}
