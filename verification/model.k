import std;
import ml_kmeans from "..";

fn law(index: i64, expected: bool, actual: bool, post: bool) {
    print(index, " ", if expected { 1 } else { 0 }, " ", if actual { 1 } else { 0 }, " ", if post { 1 } else { 0 });
}

fn main() {
    var idx: i64 = 0;
    let xs = [0.0, 1.0, 5.0, 6.0];
    for k in 0..6 {
        for it in 0..2 {
            let mi = if it == 0 { 0 } else { 8 };
            let res = ml_kmeans::fit_clusters(xs[..], k, mi);
            let expected = k >= 1 && k <= 4 && mi >= 1;
            let post = if expected {
                res.rc == 0 && res.k == k && res.inertia >= 0.0 && (k != 4 || res.inertia < 1.0e-12)
            } else {
                res.rc == 1
            };
            law(idx, expected, res.ok, post);
            idx += 1;
        }
    }
}
