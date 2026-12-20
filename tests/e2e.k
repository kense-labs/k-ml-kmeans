import std;
import math;
import ml_kmeans from "..";

fn main() {
    let xs = [0.0, 1.0, 10.0, 11.0];
    let r = ml_kmeans::fit_clusters(xs[..], 2, 10);
    assert(r.ok && abs(r.inertia - 1.0) < 1.0e-12 && r.assign[0] == r.assign[1] && r.assign[2] == r.assign[3] && r.assign[0] != r.assign[2]);

    let bad = ml_kmeans::fit_clusters(xs[..], 5, 10);
    assert(!bad.ok && bad.rc == 1);
    assert(ml_kmeans::kmeans_diagnostic(bad.rc) == "invalid cluster count k (1..4), sample size, or max_iter");
    print("E2E OK");
}
