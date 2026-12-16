// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/gate_synthetic.b — the two K12 gates that need no download:
//
//      k-means   synthetic blobs with known centres, recovered to 1e-6
//      PCA       agreement with numba's SVD to 1e-10, and with an INDEPENDENT
//                eigendecomposition of the covariance to 1e-8
//
//  Usage:  bantu run samples/bkit/gate_synthetic.b
//
//  WHY PCA IS CHECKED TWICE. `PCA.fit` IS the SVD of the centred matrix, so
//  comparing it with that SVD is a tautology dressed as a gate -- it passes at
//  exactly 0.0 and would keep passing if the centring were dropped. The gate
//  that can fail is the one against the OTHER route to the same answer: the
//  eigenvectors of X'X/(n-1), which §10 rejected as the implementation
//  precisely because it squares the condition number. Both are computed here,
//  and the tautological one is reported as what it is.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/cluster.b" as cluster;
include "../../bkit/decompose.b" as decompose;

$KM_GATE   = 1.0e-6;
$PCA_GATE  = 1.0e-10;
$EIGH_GATE = 1.0e-8;

def maxabs($a) { return nd_get(nd_max(nd_abs($a, null), null, null), 0); }
def diff($a, $b) { return maxabs(nd_subtract($a, $b, null)); }
def ok($flag) { if ($flag) { return "ok  "; } return "FAIL"; }
// |x - y| for two plain numbers. Bantu has abs() for numbers, but a 0-d array
// handle passed to it reads as 0 (language trap), so the arguments are read out
// of their arrays BEFORE they get here, never after.
def adiff($x, $y) {
    $d = $x - $y;
    if ($d < 0.0) { return 0.0 - $d; }
    return $d;
}

print("");
print("  k-means and PCA — the gates that need no dataset");
print("  ─────────────────────────────────────────────────────────────────");

// ════════════════════════════════════════════════════════════════════════════
//  k-means: four blobs, 250 points each, sigma 0.35 around centres 10 apart.
//  Separated by ~28 sigma, so the generating partition IS the optimal one and
//  "did it find the right answer" has a defined meaning.
// ════════════════════════════════════════════════════════════════════════════
nd_seed(20261216);
$CENTRES = nd([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]], "f64");
$PER = 250;
$K   = 4;
$blobs = [];
$truth = [];
$i = 0;
while ($i < $K) {
    $c = nd_reshape(nd_take($CENTRES, nd_astype(nd([1.0 * $i], "f64"), "i64"), 0),
                    [1, 2]);
    append($blobs, nd_add(nd_random_normal([$PER, 2], 0.0, 0.35, null), $c, null));
    $j = 0;
    while ($j < $PER) { append($truth, 1.0 * $i); $j = $j + 1; }
    $i = $i + 1;
}
$X = nd_concat($blobs, 0);
$t = nd($truth, "f64");
$N = $K * $PER;

// Re-seeded BEFORE the fit, not before the data: k-means++ draws from the same
// stream the blobs came out of, so "same seed, same answer" is a claim about
// the state at FIT time. Seeding once at the top and fitting twice compares two
// different stream positions and fails for the right reason, which is how this
// line came to be here.
nd_seed(31337);
$km = cluster.KMeans({"n_clusters": $K, "n_init": 10});
$t0 = clock();
$km.fit($X, null);
$kmMs = clock() - $t0;
$lab = $km.labels();
$cen = $km.cluster_centers();

$pureAll = true;
$worstC  = 0.0;
$i = 0;
while ($i < $K) {
    $mask = nd_equal($t, 1.0 * $i, null);
    $rows = nd_astype(nd_compress($mask, nd_arange(0.0, 1.0 * $N, 1.0), 0), "i64");
    $mine = nd_take($X, $rows, 0);
    $mean = nd_mean($mine, 0, false);
    $mylab = nd_compress($mask, $lab, 0);
    $first = nd_get($mylab, 0);
    $same  = nd_get(nd_sum(nd_astype(nd_equal($mylab, $first, null), "f64"),
                           null, null), 0);
    if ($same != 1.0 * $PER) { $pureAll = false; }
    $got = nd_reshape(nd_take($cen, nd_astype(nd([1.0 * $first], "f64"), "i64"), 0), [2]);
    $e = diff($got, $mean);
    if ($e > $worstC) { $worstC = $e; }
    $i = $i + 1;
}

// Every label is one of 0..k-1 and every cluster is used -- a k-means that
// dropped an empty cluster would still be "pure" above.
$used = nd_size(nd_unique($lab));

// Inertia, recomputed from the centres rather than trusted: sum over rows of
// the squared distance to the assigned centre.
$assigned = nd_take($cen, nd_astype($lab, "i64"), 0);
$inertia  = nd_get(nd_sum(nd_square(nd_subtract($X, $assigned, null), null),
                          null, null), 0);
$inertiaErr = adiff($inertia, $km.inertia());

// Reproducibility ([C4]): the same seed gives the same answer, bit for bit.
nd_seed(31337);
$km2 = cluster.KMeans({"n_clusters": $K, "n_init": 10});
$km2.fit($X, null);
$repro = (nd_tobytes($km2.cluster_centers()) == nd_tobytes($cen));

print("");
print("  k-means on " + str($N) + " points, " + str($K) + " blobs   ("
      + str($kmMs) + " ms, " + str($km.n_iter()) + " iterations)");
print("    " + ok($pureAll) + "  every blob is one cluster, uncut");
print("    " + ok($used == $K) + "  all " + str($K)
      + " clusters are used (no empty cluster dropped)");
print("    " + ok($worstC <= $KM_GATE) + "  |centre - blob mean| = "
      + str($worstC) + "   (gate " + str($KM_GATE) + ")");
print("    " + ok($inertiaErr <= 1.0e-9) + "  inertia agrees with the "
      + "recomputed sum of squares to " + str($inertiaErr));
print("    " + ok($repro) + "  the same seed gives bit-identical centres");

// ════════════════════════════════════════════════════════════════════════════
//  PCA: 200 x 6, correlated by construction (a random matrix times a random
//  mixing matrix), so the components are not the coordinate axes.
// ════════════════════════════════════════════════════════════════════════════
nd_seed(7);
$A = nd_matmul(nd_random_normal([200, 6], 0.0, 1.0, null),
               nd_random_normal([6, 6], 0.0, 1.0, null));
$n = 200;
$p = decompose.PCA(3);
$p.fit($A, null);

$mu = nd_mean($A, 0, true);
$Ac = nd_subtract($A, $mu, null);

// Route 1: numba's SVD. V, NOT Vt -- numba returns [U, S, V] where NumPy
// returns Vh, which is the one convention in this file that bites (trap 36).
$usv = nd_svd($Ac);
$V   = nd_transpose($usv[2], null);
$svdErr = 0.0;
$r = 0;
while ($r < 3) {
    $a = nd_ravel(nd_slice($p.components(), [[$r, $r + 1, 1], null]));
    $b = nd_ravel(nd_slice($V, [[$r, $r + 1, 1], null]));
    // A singular vector is defined up to sign; bkit pins it, the raw SVD does
    // not, so the comparison aligns first and the SIGN is gated separately.
    if (nd_get(nd_sum(nd_multiply($a, $b, null), null, null), 0) < 0.0) {
        $b = nd_multiply($b, 0.0 - 1.0, null);
    }
    $e = diff($a, $b);
    if ($e > $svdErr) { $svdErr = $e; }
    $r = $r + 1;
}

// Route 2: the eigendecomposition of the covariance. A DIFFERENT algorithm
// over a DIFFERENT matrix, which is what makes it able to fail.
$cov  = nd_divide(nd_matmul(nd_transpose($Ac, null), $Ac), 1.0 * ($n - 1), null);
$eig  = nd_eigh($cov);
$evals = $eig[0];
$evecs = $eig[1];
// nd_eigh returns ascending eigenvalues; PCA's are descending.
$eighErr = 0.0;
$varErr  = 0.0;
$r = 0;
while ($r < 3) {
    $col = 6 - 1 - $r;
    $a = nd_ravel(nd_slice($p.components(), [[$r, $r + 1, 1], null]));
    $b = nd_ravel(nd_slice($evecs, [null, [$col, $col + 1, 1]]));
    if (nd_get(nd_sum(nd_multiply($a, $b, null), null, null), 0) < 0.0) {
        $b = nd_multiply($b, 0.0 - 1.0, null);
    }
    $e = diff($a, $b);
    if ($e > $eighErr) { $eighErr = $e; }
    $ve = adiff(nd_get($p.explained_variance(), $r), nd_get($evals, $col));
    if ($ve > $varErr) { $varErr = $ve; }
    $r = $r + 1;
}

// Orthonormality, and the projection: transform(X) must be U*S on the centred
// matrix, which is the definition of the scores.
$C  = $p.components();
$gram = nd_matmul($C, nd_transpose($C, null));
$orth = diff($gram, nd_eye(3, null, null));
$Z    = $p.transform($A);
$US   = nd_matmul($Ac, nd_transpose($C, null));
$projErr = diff($Z, $US);

// Full rank round trip: with every component kept, inverse_transform is exact.
$full = decompose.PCA(6);
$full.fit($A, null);
$rt = diff($full.inverse_transform($full.transform($A)), $A);

print("");
print("  PCA on 200 x 6, 3 components");
print("    (tautology, reported) |component - numba SVD V| = " + str($svdErr)
      + "   (gate " + str($PCA_GATE) + ")");
print("    " + ok($eighErr <= $EIGH_GATE) + "  |component - eigh(cov) vector| = "
      + str($eighErr) + "   (gate " + str($EIGH_GATE) + ")");
print("    " + ok($varErr <= $EIGH_GATE) + "  |explained_variance - eigenvalue| = "
      + str($varErr));
print("    " + ok($orth <= 1.0e-12) + "  components are orthonormal to "
      + str($orth));
print("    " + ok($projErr <= $PCA_GATE) + "  transform(X) = Xc * V' to "
      + str($projErr));
print("    " + ok($rt <= 1.0e-10) + "  full-rank round trip to " + str($rt));

$green = $pureAll && ($used == $K) && ($worstC <= $KM_GATE)
      && ($inertiaErr <= 1.0e-9) && $repro
      && ($svdErr <= $PCA_GATE) && ($eighErr <= $EIGH_GATE)
      && ($varErr <= $EIGH_GATE) && ($orth <= 1.0e-12)
      && ($projErr <= $PCA_GATE) && ($rt <= 1.0e-10);
print("");
if ($green) { print("  RESULT: ALL GREEN"); }
else        { print("  RESULT: FAILURES PRESENT"); }
