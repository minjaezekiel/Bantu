// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/06_unsupervised.b — PCA, k-means, DBSCAN and a mixture model,
//  on data whose answer is known.
//
//      bantu run samples/bkit/06_unsupervised.b
//
//  Clustering is the easiest place in machine learning to fool yourself: every
//  algorithm returns labels, and labels always look like a result. So the data
//  here is generated with a structure, and each estimator is asked for the
//  thing it is actually able to get right.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/cluster.b" as cluster;
include "../../bkit/decompose.b" as decompose;
include "../../bkit/preprocess.b" as pre;

print("");
print("  1. PCA finds a plane that is actually there");
print("  ──────────────────────────────────────────");
// 300 points on a 2-d plane inside 5-d space, plus a little noise off it.
nd_seed(17);
$Z = nd_random_normal([300, 2], 0.0, 1.0, null);
$basis = nd_random_normal([2, 5], 0.0, 1.0, null);
$X5 = nd_add(nd_matmul($Z, $basis),
             nd_multiply(nd_random_normal([300, 5], 0.0, 1.0, null), 0.01, null), null);
$p = decompose.PCA(5);
$p.fit($X5, null);
print("  variance ratio per component " + str(nd_to_list($p.explained_variance_ratio())));
print("  the first two hold "
      + str((nd_get($p.explained_variance_ratio(), 0)
             + nd_get($p.explained_variance_ratio(), 1)) * 100.0)
      + "% of it, which is the plane");
// n_components as a FRACTION asks for "enough for this much variance".
$p2 = decompose.PCA(0.99);
$p2.fit($X5, null);
print("  PCA(0.99) resolved to " + str($p2.n_components()) + " components");
$R = $p2.inverse_transform($p2.transform($X5));
print("  reconstruction error from those: "
      + str(nd_get(nd_max(nd_abs(nd_subtract($R, $X5, null), null), null, null), 0)));

print("");
print("  2. k-means: the right k, and a wrong one");
print("  ───────────────────────────────────────");
nd_seed(23);
$C = nd([[0.0, 0.0], [8.0, 0.0], [4.0, 7.0]], "f64");
$parts = [];
$i = 0;
while ($i < 3) {
    $c = nd_reshape(nd_take($C, nd_astype(nd([1.0 * $i], "f64"), "i64"), 0), [1, 2]);
    append($parts, nd_add(nd_random_normal([200, 2], 0.0, 0.6, null), $c, null));
    $i = $i + 1;
}
$B = nd_concat($parts, 0);
each ($k in [2, 3, 4, 5]) {
    nd_seed(99);
    $km = cluster.KMeans({"n_clusters": $k, "n_init": 10});
    $km.fit($B, null);
    print("  k = " + str($k) + "   inertia " + str($km.inertia())
          + "   iterations " + str($km.n_iter()));
}
print("  inertia always falls as k rises -- it is not a model-selection score.");
print("  The elbow is at k = 3, which is where the DROP stops being large.");

print("");
print("  3. k-means assumes round, equal clusters; DBSCAN does not");
print("  ────────────────────────────────────────────────────────");
// Two concentric rings: no centre-based method can separate them, and this is
// the standard picture of why.
nd_seed(31);
def ring($n, $r, $jitter) {
    $th = nd_multiply(nd_random_uniform([$n], 0.0, 1.0), 6.283185307179586, null);
    $rr = nd_add(nd_full([$n], $r, "f64"),
                 nd_multiply(nd_random_normal([$n], 0.0, 1.0, null), $jitter, null), null);
    return nd_concat([nd_reshape(nd_multiply($rr, nd_cos($th, null), null), [$n, 1]),
                      nd_reshape(nd_multiply($rr, nd_sin($th, null), null), [$n, 1])], 1);
}
$rings = nd_concat([ring(300, 1.0, 0.08), ring(600, 3.0, 0.08)], 0);
$truth = nd_concat([nd_zeros([300], "f64"), nd_ones([600], "f64")], 0);
def purity($labels, $truth, $n) {
    // The fraction of rows whose label agrees with the majority label of their
    // true group -- a crude but honest "did it find the structure" score.
    $tot = 0.0;
    each ($g in [0.0, 1.0]) {
        $mask = nd_equal($truth, $g, null);
        $mine = nd_compress($mask, $labels, 0);
        $best = 0.0;
        each ($l in nd_to_list(nd_unique($labels))) {
            $c = nd_get(nd_sum(nd_astype(nd_equal($mine, $l, null), "f64"), null, null), 0);
            if ($c > $best) { $best = $c; }
        }
        $tot = $tot + $best;
    }
    return $tot / (1.0 * $n);
}
nd_seed(5);
$km2 = cluster.KMeans({"n_clusters": 2, "n_init": 10});
$km2.fit($rings, null);
print("  k-means purity on two rings: " + str(purity($km2.labels(), $truth, 900)));
$db = cluster.DBSCAN({"eps": 0.35, "min_samples": 5});
$db.fit($rings, null);
print("  DBSCAN found " + str($db.n_clusters()) + " clusters and "
      + str($db.n_noise()) + " noise points");
print("  DBSCAN purity:               " + str(purity($db.labels(), $truth, 900)));
print("  DBSCAN has no predict(): it labels the rows it saw and builds no model");
print("  to apply to new ones.");

print("");
print("  4. a mixture model gives probabilities, not just labels");
print("  ──────────────────────────────────────────────────────");
// n_init is the parameter people leave at 1 and then distrust the model. EM
// climbs to a LOCAL optimum, and its starting point is one k-means run, which
// has local optima of its own -- so a single restart can converge, confidently,
// onto a fit that merges two blobs and splits a third.
each ($ni in [1, 10]) {
    nd_seed(41);
    $gm = cluster.GaussianMixture({"n_components": 3, "max_iter": 200,
                                   "reg_covar": 1.0e-6, "n_init": $ni});
    $gm.fit($B, null);
    $P = $gm.predict_proba($B);
    $maxp = nd_get(nd_reshape(nd_mean(nd_max($P, 1, false), null, false), [1]), 0);
    print("  n_init " + str($ni) + ":  weights " + str(nd_to_list($gm.weights()))
          + "   lower bound " + str($gm.lower_bound())
          + "   mean responsibility " + str($maxp));
}
print("  the truth is a third each. The first fit converged -- in fewer");
print("  iterations than the second -- to a worse lower bound, which is the");
print("  only thing that distinguishes them from inside the algorithm.");
print("  Separated blobs make the responsibilities ~1; on overlapping data they");
print("  would not be, and that is the information a hard label throws away.");
print("");
