// ════════════════════════════════════════════════════════════════════════
//  bkit_neighbors_test.b — kNN classifier and regressor.
//
//  THE FIRST SECTION IS THE ONE THAT MATTERS, and it is first for the reason
//  bkit_cluster_test.b's first section is: the search is `‖a‖² − 2a·b + ‖b‖²`
//  with the cross term as one matmul, and that identity already shipped a sign
//  error once whose only symptom was a plausible-looking answer ([K70]). Here
//  it is worse, because `neighbors.b` RETURNS the distances and takes their
//  square root, so the defensive clamp at zero is on the critical path.
//
//  So the query is gated against a brute force that shares NOTHING with it:
//
//    * the distances come from an explicit triple loop, not a rearrangement;
//    * the SELECTION comes from repeated minimum-scanning with the lowest
//      index winning a tie, not from `nd_argsort`.
//
//  Both halves matter. A reference that reused `nd_argsort` would agree with a
//  broken gather, and a reference that reused `sqdist` would agree with a sign
//  error.
//
//  Run:  bantu run tests/bkit_neighbors_test.b
// ════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "../bkit/base.b" as base;
include "../bkit/neighbors.b" as nb;
include "../bkit/linear.b" as lin;

$R = {"pass": 0, "fail": 0};
def ok($cond, $name) {
    if ($cond) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else { $R.fail = $R.fail + 1; print("  FAIL  " + $name); }
}
def eq($got, $want, $name) {
    if (str($got) == str($want)) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name + "  (got " + str($got) + ", want " + str($want) + ")");
    }
}
def close($got, $want, $tol, $name) {
    if (abs($got - $want) <= $tol) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name + "  (got " + str($got) + ", want " + str($want) + ")");
    }
}
def raises($fn, $name) {
    try { $fn(); $R.fail = $R.fail + 1; print("  FAIL  " + $name + " (did not raise)"); }
    catch ($e) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
}
// [K56]: every section is wrapped, so a throw names its section instead of
// ending the run and leaving the remaining tiers unmeasured.
def section_threw($name, $e) {
    $R.fail = $R.fail + 1;
    print("  FAIL  SECTION THREW: " + $name + " -- " + str($e));
}
def sc($x) { return np.get(np.reshape($x, [1]), [0]); }
def maxAbsDiff($a, $b) {
    return sc(np.max(np.abs(np.subtract($a, $b, null), null), null, false));
}
def bits($a) { return nd_tobytes($a, "f64"); }

// ── the independent reference ───────────────────────────────────────────────
// Distances by an explicit loop over features, and selection by repeated
// minimum with the LOWEST INDEX winning a tie -- which is the total order a
// stable argsort produces, so the two must agree exactly and not merely
// numerically.
def bfKNN($Q, $T, $k) {
    $m = np.shape($Q)[0];
    $n = np.shape($T)[0];
    $f = np.shape($Q)[1];
    $D = [];
    $I = [];
    $i = 0;
    while ($i < $m) {
        $row = [];
        $j = 0;
        while ($j < $n) {
            $s = 0.0;
            $c = 0;
            while ($c < $f) {
                $dd = np.get($Q, [$i, $c]) - np.get($T, [$j, $c]);
                $s = $s + $dd * $dd;
                $c = $c + 1;
            }
            append($row, sqrt($s));
            $j = $j + 1;
        }
        $dk = [];
        $ik = [];
        $used = [];
        $u = 0;
        while ($u < $n) { append($used, 0); $u = $u + 1; }
        $t = 0;
        while ($t < $k) {
            $best = 0 - 1;
            $bv = 0.0;
            $j = 0;
            while ($j < $n) {
                if ($used[$j] == 0) {
                    // STRICT less-than, so an equal distance leaves the earlier
                    // index in place: the lowest index wins a tie.
                    if ($best < 0 || $row[$j] < $bv) { $best = $j; $bv = $row[$j]; }
                }
                $j = $j + 1;
            }
            $used[$best] = 1;
            append($dk, $row[$best]);
            append($ik, $best);
            $t = $t + 1;
        }
        append($D, $dk);
        append($I, $ik);
        $i = $i + 1;
    }
    return [$D, $I];
}

print("========================================");
print("  bkit/neighbors.b — kNN");
print("========================================");

print("");
print("== the query, against an independent brute force ==");
try {
np.seed(101);
$T = np.random([23, 4], 0.0 - 3.0, 3.0);
$Q = np.random([9, 4], 0.0 - 3.0, 3.0);
$kk = 5;
$ref = bfKNN($Q, $T, $kk);
$mdl = nb.KNeighborsRegressor({"n_neighbors": $kk});
$mdl.fit($T, np.random([23], 0.0, 1.0));
$got = $mdl.kneighbors($Q);
$worst = maxAbsDiff($got[0], nd($ref[0], "f64"));
print("        worst distance difference from the triple loop: " + str($worst));
ok($worst < 1.0e-12,
   "every returned distance matches the explicit loop -- the identity and the "
   + "sqrt, not a rearrangement of them");
// The INDICES must agree EXACTLY. This is the assertion that gates the flat
// index gather: a gather off by a row would return the right distances in the
// wrong order, or the wrong neighbour's distance entirely.
ok(bits(np.astype($got[1], "f64")) == bits(nd($ref[1], "f64")),
   "and every returned index matches, exactly -- which is what gates the "
   + "row*n + idx gather");
// A hand-computable case, because a reference implementation can be wrong in
// the same direction as the thing it checks.
$hT = nd([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]], "f64");
$h  = nb.KNeighborsRegressor({"n_neighbors": 3});
$h.fit($hT, nd([1.0, 2.0, 3.0], "f64"));
$hq = $h.kneighbors(nd([[0.0, 0.0]], "f64"));
eq(np.to_list($hq[0]), [[0, 1, 5]],
   "(3,4) is at distance exactly 5 from the origin, and 0 and 1 come first");
eq(np.to_list($hq[1]), [[0, 2, 1]], "with the indices in that order");
} catch ($e) { section_threw("the query against brute force", $e); }

print("");
print("== the tie-break is the LOWEST INDEX, and it is total ==");
try {
// Four training rows at IDENTICAL positions, so every distance ties. A stable
// argsort must return 0,1,2,3 -- and the brute-force reference, which breaks
// ties by lowest index on purpose, must agree.
$tT = nd([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [9.0, 9.0]], "f64");
$tm = nb.KNeighborsRegressor({"n_neighbors": 3});
$tm.fit($tT, nd([1.0, 2.0, 3.0, 4.0, 5.0], "f64"));
$tq = $tm.kneighbors(nd([[1.0, 1.0]], "f64"));
eq(np.to_list($tq[1]), [[0, 1, 2]],
   "four tied neighbours resolve to the three lowest indices -- nd_argsort is "
   + "stable, and that is a measured property, not an assumption");
$tref = bfKNN(nd([[1.0, 1.0]], "f64"), $tT, 3);
eq(np.to_list($tq[1]), $tref[1],
   "and the independent lowest-index reference agrees");
// Two fits must agree: the search draws nothing at all.
$tm2 = nb.KNeighborsRegressor({"n_neighbors": 3});
$tm2.fit($tT, nd([1.0, 2.0, 3.0, 4.0, 5.0], "f64"));
ok(bits(np.astype($tm2.kneighbors(nd([[1.0, 1.0]], "f64"))[1], "f64"))
   == bits(np.astype($tq[1], "f64")),
   "and two fits agree with no seeding -- a kNN search draws nothing");
} catch ($e) { section_threw("the tie-break", $e); }

print("");
print("== the CHUNK SIZE must not change the answer ==");
try {
// The chunk is a memory knob: at n = 10,000 the full [m, n] block would be
// 800 MB, where 512 query rows peak at 40 MB. So it has to be invisible in the
// result -- including one query at a time, and one chunk larger than the data.
$chunks = [1, 2, 7, 512, 5000];
$rd = null;
$ri = null;
$ci = 0;
while ($ci < len($chunks)) {
    $m = nb.KNeighborsRegressor({"n_neighbors": 5, "chunk": $chunks[$ci]});
    $m.fit($T, np.random([23], 0.0, 1.0));
    $g = $m.kneighbors($Q);
    if ($rd == null) { $rd = bits($g[0]); $ri = bits(np.astype($g[1], "f64")); }
    else {
        ok(bits($g[0]) == $rd && bits(np.astype($g[1], "f64")) == $ri,
           "chunk = " + str($chunks[$ci]) + " gives byte-identical distances "
           + "and indices");
    }
    $ci = $ci + 1;
}
} catch ($e) { section_threw("the chunk size", $e); }

print("");
print("== the classifier: a vote, and what it does with a tie ==");
try {
$cX = nd([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0],
          [5.0, 0.0], [5.1, 0.0], [5.2, 0.0]], "f64");
$cy = nd([7.0, 7.0, 7.0, 9.0, 9.0, 9.0], "f64");
$c1 = nb.KNeighborsClassifier({"n_neighbors": 1});
$c1.fit($cX, $cy);
eq(np.to_list($c1.classes()), [7, 9], "classes_ is the sorted distinct labels");
eq($c1.n_classes(), 2, "and there are two of them");
// k = 1 IS the nearest-neighbour rule, so on the training data it must return
// the training labels exactly -- a closed form, not a tolerance.
ok(bits($c1.predict($cX)) == bits($cy),
   "k = 1 on the training data returns the training labels EXACTLY");
// A hand-counted vote. Query at 0.15: the three nearest are 0.2, 0.1, 0.0 --
// all label 7 -- so 3/3. Query at 2.6 with k = 4: 0.2, 5.0 (2.4 away), 5.1 and
// 0.1, which is 2 and 2 -- a tie, and the TIE GOES TO THE LOWEST CLASS LABEL.
$cP = $c1.predict_proba(nd([[0.15, 0.0]], "f64"));
eq(np.to_list($cP), [[1, 0]], "a query inside one cluster votes 1 to 0");
$c4 = nb.KNeighborsClassifier({"n_neighbors": 4});
$c4.fit($cX, $cy);
$tieq = nd([[2.6, 0.0]], "f64");
$tP = $c4.predict_proba($tieq);
eq(np.to_list($tP), [[0.5, 0.5]],
   "a query equidistant between the clusters splits the vote exactly 2-2");
eq(np.to_list($c4.predict($tieq)), [7],
   "and the tie resolves to the LOWEST class label, through argmax's own "
   + "lowest-index rule");
// predict must BE the argmax of predict_proba, or the two describe different
// models.
$allP = $c4.predict_proba($cX);
$pick = np.take($c4.classes(),
                np.astype(np.reshape(np.argmax($allP, 1, false), [6]), "i64"), 0);
ok(bits($c4.predict($cX)) == bits($pick),
   "predict IS classes_[argmax(predict_proba)]");
ok(maxAbsDiff(np.sum($allP, 1, false), np.ones([6], "f64")) < 1.0e-12,
   "the probabilities sum to 1 per row");
ok(sc(np.min($allP, null, false)) >= 0.0, "and none is negative");
// String labels are not supported (y is numeric), but non-contiguous numeric
// labels are, and that is the thing searchsorted has to get right.
$sy = nd([100.0, 100.0, 100.0, 0.0 - 5.0, 0.0 - 5.0, 0.0 - 5.0], "f64");
$cs = nb.KNeighborsClassifier({"n_neighbors": 1});
$cs.fit($cX, $sy);
eq(np.to_list($cs.classes()), [0 - 5, 100],
   "labels need not be 0..C-1: classes_ is sorted, and -5 sorts first");
ok(bits($cs.predict($cX)) == bits($sy),
   "and predict returns the ORIGINAL labels, not their codes");
} catch ($e) { section_threw("the classifier", $e); }

print("");
print("== weights = \"distance\": the zero-distance rule is a CLOSED FORM ==");
try {
// nd_divide by zero returns inf SILENTLY -- only scalar division raises -- so
// a query coinciding with a training row gives 1/0 = inf, and normalising a row
// containing one gives inf/inf = NaN. The rule is that such a row gives weight
// 1 to the zeros and 0 to everything else, which makes this gate exact: on the
// training data, every row's own label must come back WHATEVER k is, because
// the point itself is at distance zero and takes all the weight.
$k = 1;
while ($k <= 6) {
    $wm = nb.KNeighborsClassifier({"n_neighbors": $k, "weights": "distance"});
    $wm.fit($cX, $cy);
    ok(bits($wm.predict($cX)) == bits($cy),
       "k = " + str($k) + ": every training row predicts its OWN label, "
       + "exactly");
    $k = $k + 1;
}
$wP = nb.KNeighborsClassifier({"n_neighbors": 6, "weights": "distance"});
$wP.fit($cX, $cy);
$P6 = $wP.predict_proba($cX);
ok(sc(np.sum(np.astype(np.isnan($P6, null), "f64"), null, false)) == 0.0,
   "and no responsibility is NaN -- which is what inf/inf would have given");
ok(sc(np.max(np.min($P6, 1, false), null, false)) == 0.0
   && sc(np.min(np.max($P6, 1, false), null, false)) == 1.0,
   "the rows are exactly one-hot: all the weight on the coincident point");
// Away from the training rows the weighting is 1/d and must actually differ
// from uniform -- otherwise the parameter does nothing and every assertion
// above it is about the zero rule alone.
$off = nd([[1.2, 0.0]], "f64");
$u2 = nb.KNeighborsClassifier({"n_neighbors": 4});
$u2.fit($cX, $cy);
$d2 = nb.KNeighborsClassifier({"n_neighbors": 4, "weights": "distance"});
$d2.fit($cX, $cy);
ok(maxAbsDiff($u2.predict_proba($off), $d2.predict_proba($off)) > 0.01,
   "and off the training rows, 1/d genuinely disagrees with uniform");
// Hand-computed: query at 1.2 with k = 4 takes 0.2, 0.1, 0.0 (label 7, at
// 1.0, 1.1, 1.2) and 5.0 (label 9, at 3.8). Uniform gives 3/4; 1/d gives
// (1/1.0 + 1/1.1 + 1/1.2) / (that + 1/3.8).
$w7 = 1.0 / 1.0 + 1.0 / 1.1 + 1.0 / 1.2;
$w9 = 1.0 / 3.8;
close(np.get($d2.predict_proba($off), [0, 0]), $w7 / ($w7 + $w9), 1.0e-12,
      "and the weighted proportion is the hand-computed 1/d sum");
} catch ($e) { section_threw("weights = distance", $e); }

print("");
print("== the regressor: two closed forms ==");
try {
$rX = nd([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]], "f64");
$ry = nd([1.0, 2.0, 3.0, 100.0, 200.0, 300.0], "f64");
// k = n with uniform weights IS the global mean, for every query.
$rn = nb.KNeighborsRegressor({"n_neighbors": 6});
$rn.fit($rX, $ry);
$gm = sc(np.mean($ry, null, false));
ok(maxAbsDiff($rn.predict(nd([[0.0], [50.0], [0.0 - 99.0]], "f64")),
              np.full([3], $gm, "f64")) < 1.0e-12,
   "k = n with uniform weights is the global mean for every query -- the "
   + "degenerate closed form");
// k = 1 is the nearest target.
$r1 = nb.KNeighborsRegressor({"n_neighbors": 1});
$r1.fit($rX, $ry);
ok(bits($r1.predict($rX)) == bits($ry),
   "k = 1 on the training data returns the targets exactly");
// A hand-computed interior case: query at 1.4 with k = 3 takes rows 1, 2, 0
// (targets 2, 3, 1), mean 2.
$r3 = nb.KNeighborsRegressor({"n_neighbors": 3});
$r3.fit($rX, $ry);
close(np.get($r3.predict(nd([[1.4]], "f64")), [0]), 2.0, 1.0e-12,
      "and an interior query is the plain mean of its three neighbours");
// R2 comes from the protocol's own score(), so a perfect k = 1 fit scores 1.
close($r1.score($rX, $ry), 1.0, 1.0e-12, "score is R2, and k = 1 scores 1.0");
// THE DISTANCE-WEIGHTED REGRESSOR NEEDS A VALUE, not a smoke test. A mutation
// that divided by k instead of by the sum of the weights survived the first
// battery, because with UNIFORM weights the sum of the weights IS k -- so every
// assertion above this one is equally true of the wrong denominator, and the
// only distance-weighted check was "no NaN".
//
// Query at 0.5 with k = 3 takes rows 0 (d = 0.5), 1 (d = 0.5) and 2 (d = 1.5),
// so the weights are 2, 2 and 2/3 and their sum is 4.667 -- not 3. Hand
// computed: (1·2 + 2·2 + 3·(2/3)) / (2 + 2 + 2/3) = 8 / 4.667.
$rw = nb.KNeighborsRegressor({"n_neighbors": 3, "weights": "distance"});
$rw.fit($rX, $ry);
$num = 1.0 * 2.0 + 2.0 * 2.0 + 3.0 * (1.0 / 1.5);
$den = 2.0 + 2.0 + 1.0 / 1.5;
close(np.get($rw.predict(nd([[0.5]], "f64")), [0]), $num / $den, 1.0e-12,
      "a distance-weighted prediction is the hand-computed weighted mean, "
      + "divided by the WEIGHT SUM and not by k");
ok(abs($num / $den - $num / 3.0) > 0.5,
   "and on this fixture the two denominators differ by more than 0.5, so the "
   + "assertion above can actually tell them apart");
} catch ($e) { section_threw("the regressor", $e); }

print("");
print("== what it refuses ==");
try {
raises(def() { return nb.KNeighborsClassifier({"n_neighbors": 0}); },
       "n_neighbors 0 is refused");
raises(def() { return nb.KNeighborsClassifier({"n_neighbors": 1.5}); },
       "a fractional n_neighbors is refused");
raises(def() { return nb.KNeighborsClassifier({"chunk": 0}); },
       "a chunk of 0 is refused");
raises(def() { return nb.KNeighborsClassifier({"weights": "inverse"}); },
       "an unknown weights name is refused");
raises(def() { return nb.KNeighborsClassifier({"n_neighbours": 3}); },
       "a mistyped key is refused (K24)");
raises(def() {
    $m = nb.KNeighborsClassifier(null);
    return $m.set_params({"weights": "inverse"});
}, "and set_params refuses the VALUE too, not only the key (K68)");
// k > n is an ERROR, not a clamp: a clamped k answers a different question.
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 7});
    return $m.fit($cX, $cy);
}, "n_neighbors greater than the row count is refused, NOT clamped");
raises(def() { return nb.KNeighborsClassifier({"n_neighbors": 2}).predict($cX); },
       "predict before fit is refused");
raises(def() { return nb.KNeighborsClassifier(null).kneighbors($cX); },
       "kneighbors before fit is refused");
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 2});
    $m.fit($cX, $cy);
    return $m.predict(np.random([3, 9], 0.0, 1.0));
}, "predict with the wrong feature count is refused");
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 2});
    return $m.fit($cX, null);
}, "a missing y is refused");
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 2});
    return $m.fit(nd([1.0, 2.0, 3.0], "f64"), nd([1.0, 2.0, 3.0], "f64"));
}, "a 1-d X is refused");
// NaN is refused BY NAME rather than sorted unpredictably: a distance to a NaN
// row is NaN, and NaN's position in a sort is not a thing to rely on.
//
// THE FIRST VERSION OF THIS GATE COULD NOT FAIL, and a mutation battery is what
// said so. It built the NaN as the literal `0.0 / 0.0`, which is a SCALAR
// division by zero and therefore RAISES in Bantu -- so the fixture threw before
// `fit` ever saw it, `raises` passed, and removing the guard entirely changed
// nothing. Array division is the one that yields NaN quietly, which is both how
// to build the fixture and why the guard has to exist.
$nanX = np.divide(nd([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], "f64"),
                  nd([[1.0, 1.0], [0.0, 1.0], [1.0, 1.0]], "f64"), null);
eq(sc(np.sum(np.astype(np.isnan($nanX, null), "f64"), null, false)), 1,
   "the NaN fixture really does contain one NaN -- asserted, because the "
   + "version that did not was a gate that could not fail");
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 2});
    return $m.fit($nanX, nd([0.0, 1.0, 0.0], "f64"));
}, "a NaN in the training X is refused by name");
// INFINITY IS REFUSED AS WELL, and writing this gate is what found the reason.
// The first attempt built the fixture as 1/0, which is inf rather than NaN, so
// an isnan guard let it straight through -- and inf is the WORSE of the two: a
// NaN distance at least sorts unpredictably, where every inf distance TIES, so
// a stable argsort hands back rows 0..k-1. k arbitrary neighbours, in order,
// with nothing to suggest the query meant nothing.
$infX = np.divide(nd([[1.0, 0.0]], "f64"), nd([[0.0, 1.0]], "f64"), null);
eq(sc(np.sum(np.astype(np.isinf($infX, null), "f64"), null, false)), 1,
   "the inf fixture really does contain one inf and no NaN");
eq(sc(np.sum(np.astype(np.isnan($infX, null), "f64"), null, false)), 0,
   "which is the distinction an isnan-only guard missed");
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 2});
    $m.fit($cX, $cy);
    return $m.predict($infX);
}, "an inf in a QUERY is refused -- a guard on one side of an estimator is not "
   + "a guard, and isnan alone is not the guard either");
$nanQ = np.divide(nd([[0.0, 0.0]], "f64"), nd([[0.0, 1.0]], "f64"), null);
raises(def() {
    $m = nb.KNeighborsRegressor({"n_neighbors": 2});
    $m.fit($cX, $cy);
    return $m.kneighbors($nanQ);
}, "and a NaN query is refused through kneighbors as well");
raises(def() {
    $m = nb.KNeighborsClassifier({"n_neighbors": 2});
    return $m.fit(np.divide(nd([[1.0, 0.0], [1.0, 1.0], [2.0, 2.0]], "f64"),
                            nd([[0.0, 1.0], [1.0, 1.0], [1.0, 1.0]], "f64"), null),
                  nd([0.0, 1.0, 0.0], "f64"));
}, "and an inf in the training X is refused too");
} catch ($e) { section_threw("what it refuses", $e); }

print("");
print("== clone is independent ==");
try {
$orig = nb.KNeighborsClassifier({"n_neighbors": 3, "weights": "distance"});
$cl = $orig.clone();
ok(!$cl.fitted(), "a clone is unfitted");
eq($cl.get_params().n_neighbors, 3, "and carries the parameters");
eq($cl.get_params().weights, "distance", "including the non-default ones");
$orig.fit($cX, $cy);
$cl2 = $orig.clone();
ok(!$cl2.fitted(),
   "a clone of a FITTED model is unfitted -- the one that matters (K2)");
ok($orig.fitted(), "and the source stays fitted");
// The parameter dict must not be shared, or set_params on one reaches the other.
$cl3 = $orig.clone();
$cl3.set_params({"n_neighbors": 1});
eq($orig.get_params().n_neighbors, 3,
   "and the two do not share a parameter dict");
$orig.set_params({"n_neighbors": 2});
ok(!$orig.fitted(), "set_params invalidates the fit");
} catch ($e) { section_threw("clone is independent", $e); }

// ── independent references for the three likelihoods ───────────────────────
// Each is the DEFINITION, written as a triple loop over rows, classes and
// features, sharing no matmul and no broadcast with the implementation. A
// reference that reused the GEMM would agree with a transposed parameter
// matrix; these cannot.
def bfGaussJLL($X, $mu, $vr, $logprior) {
    $n = np.shape($X)[0];
    $C = np.shape($mu)[0];
    $f = np.shape($X)[1];
    $out = [];
    $i = 0;
    while ($i < $n) {
        $row = [];
        $c = 0;
        while ($c < $C) {
            $s = np.get($logprior, [$c]);
            $k = 0;
            while ($k < $f) {
                $v = np.get($vr, [$c, $k]);
                $d = np.get($X, [$i, $k]) - np.get($mu, [$c, $k]);
                $s = $s - 0.5 * log(2.0 * 3.14159265358979323846 * $v)
                        - 0.5 * $d * $d / $v;
                $k = $k + 1;
            }
            append($row, $s);
            $c = $c + 1;
        }
        append($out, $row);
        $i = $i + 1;
    }
    return nd($out, "f64");
}
def bfMultiJLL($X, $logtheta, $logprior) {
    $n = np.shape($X)[0];
    $C = np.shape($logtheta)[0];
    $f = np.shape($X)[1];
    $out = [];
    $i = 0;
    while ($i < $n) {
        $row = [];
        $c = 0;
        while ($c < $C) {
            $s = np.get($logprior, [$c]);
            $k = 0;
            while ($k < $f) {
                $s = $s + np.get($X, [$i, $k]) * np.get($logtheta, [$c, $k]);
                $k = $k + 1;
            }
            append($row, $s);
            $c = $c + 1;
        }
        append($out, $row);
        $i = $i + 1;
    }
    return nd($out, "f64");
}
def bfBernJLL($B, $logt, $logprior) {
    $n = np.shape($B)[0];
    $C = np.shape($logt)[0];
    $f = np.shape($B)[1];
    $out = [];
    $i = 0;
    while ($i < $n) {
        $row = [];
        $c = 0;
        while ($c < $C) {
            $s = np.get($logprior, [$c]);
            $k = 0;
            while ($k < $f) {
                $t = exp(np.get($logt, [$c, $k]));
                $x = np.get($B, [$i, $k]);
                // The DEFINITION: present features contribute log θ, ABSENT
                // features contribute log(1 − θ). The second half is the term
                // the whole model turns on.
                $s = $s + $x * log($t) + (1.0 - $x) * log(1.0 - $t);
                $k = $k + 1;
            }
            append($row, $s);
            $c = $c + 1;
        }
        append($out, $row);
        $i = $i + 1;
    }
    return nd($out, "f64");
}

print("");
print("== GaussianNB, against the definition ==");
try {
np.seed(7);
$gX = np.concat([np.add(np.randn([30, 4], 0.0, 0.7), nd([0.0, 0.0, 0.0, 0.0], "f64"), null),
                 np.add(np.randn([30, 4], 0.0, 0.7), nd([4.0, 4.0, 0.0, 0.0], "f64"), null),
                 np.add(np.randn([30, 4], 0.0, 0.7), nd([0.0, 0.0, 4.0, 4.0], "f64"), null)], 0);
$gy = np.concat([np.zeros([30], "f64"), np.ones([30], "f64"),
                 np.full([30], 2.0, "f64")], 0);
$gnb = nb.GaussianNB(null);
$gnb.fit($gX, $gy);
eq(np.to_list($gnb.classes()), [0, 1, 2], "classes_ is the sorted labels");
eq(np.to_list($gnb.class_count()), [30, 30, 30], "class_count_ counts the rows");
ok(maxAbsDiff($gnb.class_prior(), np.full([3], 1.0 / 3.0, "f64")) < 1.0e-15,
   "and the learned priors are the class frequencies");
$lp = np.reshape(np.log($gnb.class_prior(), null), [3]);
$ref = bfGaussJLL($gX, $gnb.theta(), $gnb.var(), $lp);
$w = maxAbsDiff($gnb.joint_log_likelihood($gX), $ref);
print("        worst difference from the triple loop: " + str($w));
ok($w < 1.0e-10,
   "the joint log likelihood matches the definition, computed as a triple loop "
   + "sharing no broadcast with it");
// The means ARE the per-class means, which is checkable without the model.
$c0 = np.take($gX, np.astype(np.arange(0.0, 30.0, 1.0), "i64"), 0);
ok(maxAbsDiff(np.reshape(np.take($gnb.theta(),
                  np.astype(nd([0.0], "f64"), "i64"), 0), [4]),
              np.mean($c0, 0, false)) < 1.0e-14,
   "theta_ row 0 IS the first class's column means");
// The variance is the MAXIMUM-LIKELIHOOD one (/n_c), not the unbiased (/n_c-1),
// because that is the variance the density above is the density of.
ok(maxAbsDiff(np.subtract(np.reshape(np.take($gnb.var(),
                  np.astype(nd([0.0], "f64"), "i64"), 0), [4]),
                          $gnb.epsilon(), null),
              np.var($c0, 0, false)) < 1.0e-14,
   "and var_ is the ML variance plus epsilon, not the unbiased one");
eq(np.to_list($gnb.predict($gX)), np.to_list($gy),
   "three separated Gaussians are classified perfectly");
$P = $gnb.predict_proba($gX);
ok(maxAbsDiff(np.sum($P, 1, false), np.ones([90], "f64")) < 1.0e-12,
   "the posteriors sum to 1 per row");
ok(maxAbsDiff($P, np.exp($gnb.predict_log_proba($gX), null)) < 1.0e-15,
   "and predict_proba IS exp(predict_log_proba)");
} catch ($e) { section_threw("GaussianNB", $e); }

print("");
print("== var_smoothing is load-bearing, and the fixture proves it ==");
try {
// A feature CONSTANT WITHIN A CLASS has zero variance, and a Gaussian with zero
// variance is a division by zero and an unbounded density. Column 1 is 5.0 for
// every row of class 0.
$cX = nd([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0],
          [8.0, 1.0], [9.0, 2.0], [7.0, 3.0]], "f64");
$cy = nd([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], "f64");
$ok1 = nb.GaussianNB(null);
$ok1.fit($cX, $cy);
$J = $ok1.joint_log_likelihood($cX);
ok(sc(np.sum(np.astype(np.logical_not(np.isfinite($J, null), null), "f64"),
             null, false)) == 0.0,
   "with the default var_smoothing, a class with a constant column still gives "
   + "a finite likelihood");
ok(np.get($ok1.var(), [0, 1]) > 0.0,
   "because the zero variance has been floored to " + str(np.get($ok1.var(), [0, 1])));
close($ok1.epsilon(), 0.000000001 * sc(np.max(np.var($cX, 0, false), null, false)),
      1.0e-20,
      "and epsilon IS var_smoothing x the largest feature variance -- "
      + "scale-relative, because an absolute floor is enormous in millivolts "
      + "and nothing in millions");
// var_smoothing = 0 is PERMITTED and this is what it means. The assertion is
// the parameter's whole justification: without it the answer is not merely
// less accurate, it is not a number.
$bad = nb.GaussianNB({"var_smoothing": 0.0});
$bad.fit($cX, $cy);
$Jb = $bad.joint_log_likelihood($cX);
ok(sc(np.sum(np.astype(np.logical_not(np.isfinite($Jb, null), null), "f64"),
             null, false)) > 0.0,
   "and with var_smoothing = 0 the SAME fixture gives a non-finite likelihood "
   + "-- which is why it is not optional");
} catch ($e) { section_threw("var_smoothing", $e); }

print("");
print("== MultinomialNB, against the definition, and alpha ==");
try {
// Three "documents" per class over five "tokens".
$mX = nd([[3.0, 1.0, 0.0, 0.0, 0.0], [4.0, 2.0, 0.0, 0.0, 1.0], [2.0, 3.0, 1.0, 0.0, 0.0],
          [0.0, 0.0, 2.0, 4.0, 0.0], [0.0, 1.0, 3.0, 3.0, 0.0], [0.0, 0.0, 1.0, 5.0, 2.0]], "f64");
$my = nd([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], "f64");
$mnb = nb.MultinomialNB(null);
$mnb.fit($mX, $my);
$mlp = np.reshape(np.log($mnb.class_prior(), null), [2]);
$mref = bfMultiJLL($mX, $mnb.feature_log_prob(), $mlp);
$mw = maxAbsDiff($mnb.joint_log_likelihood($mX), $mref);
print("        worst difference from the triple loop: " + str($mw));
ok($mw < 1.0e-12,
   "the joint log likelihood matches the definition -- which is also what "
   + "catches a TRANSPOSED feature_log_prob, since the GEMM would still have "
   + "a conformable shape at C = f");
eq(np.to_list($mnb.feature_count()), [[9, 6, 1, 0, 1], [0, 1, 6, 12, 2]],
   "feature_count_ is the per-class token totals");
// theta is smoothed counts over their row sum, which is checkable by hand:
// class 0 token 0 is (9 + 1) / (17 + 5) = 10/22.
close(exp(np.get($mnb.feature_log_prob(), [0, 0])), 10.0 / 22.0, 1.0e-14,
      "and theta is the Lidstone-smoothed proportion, by hand: 10/22");
eq(np.to_list($mnb.predict($mX)), [0, 0, 0, 1, 1, 1],
   "the six documents are classified correctly");
// ALPHA IS LOAD-BEARING, and this is the design's claim made testable. Token 3
// never appears in class 0 (feature_count_ row 0 is [9, 6, 1, 0, 1]), so with
// alpha = 0 its log theta is log(0) = -inf and ANY document containing it is
// impossible for class 0 -- including one that is otherwise overwhelmingly
// class 0.
//
// THE FIRST FIXTURE HERE DID NOT SHOW THAT, and the reason is worth keeping.
// It used nine of token 0 as the class-0 evidence, and token 0 never appears in
// class 1 -- so with alpha = 0 BOTH classes came out -inf, the argmax fell
// through to the lowest label, and the prediction did not move at all. For the
// parameter's effect to be visible, the document's other tokens must be seen in
// BOTH classes: nine of token 1 (6 in class 0 against 1 in class 1, so it is
// class-0 evidence), one of token 2, and the one unseen token 3.
$doc = nd([[0.0, 9.0, 1.0, 1.0, 0.0]], "f64");
$a1 = nb.MultinomialNB({"alpha": 1.0});
$a1.fit($mX, $my);
eq(np.to_list($a1.predict($doc)), [0],
   "with alpha = 1 a document of nine class-0-indicative tokens is class 0");
$a0 = nb.MultinomialNB({"alpha": 0.0});
$a0.fit($mX, $my);
$j0 = $a0.joint_log_likelihood($doc);
eq(sc(np.sum(np.astype(np.isinf($j0, null), "f64"), null, false)), 1,
   "with alpha = 0 exactly ONE of the two classes goes to -inf -- and it has "
   + "to be exactly one, or the argmax falls through to the lowest label and "
   + "the mistake is invisible");
ok(np.get($j0, [0, 0]) < 0.0 - 1.0e300 && np.get($j0, [0, 1]) > 0.0 - 1.0e300,
   "the -inf is CLASS 0's: one unseen token makes the whole class impossible");
eq(np.to_list($a0.predict($doc)), [1],
   "so alpha = 0 classifies it class 1 -- the wrong answer, produced by the "
   + "parameter being zero rather than by the data");
} catch ($e) { section_threw("MultinomialNB", $e); }

print("");
print("== BernoulliNB: the ABSENT-FEATURE term, two ways ==");
try {
$bnb = nb.BernoulliNB({"binarize": null});
$bX = nd([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0],
          [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], "f64");
$by = nd([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], "f64");
$bnb.fit($bX, $by);
$blp = np.reshape(np.log($bnb.class_prior(), null), [2]);
$bref = bfBernJLL($bX, $bnb.feature_log_prob(), $blp);
$bw = maxAbsDiff($bnb.joint_log_likelihood($bX), $bref);
print("        worst difference from the triple loop: " + str($bw));
ok($bw < 1.0e-12,
   "the joint log likelihood matches the definition, INCLUDING the (1 − x) "
   + "log(1 − theta) half that the x · log theta form hides inside a constant");
// THE CLOSED FORM. At the all-zero row, every feature is absent, so the whole
// likelihood IS the absent term -- and MultinomialNB's is exactly zero there.
// That makes the difference between the two models computable rather than
// merely observable.
$zrow = np.zeros([1, 4], "f64");
$absentIndep = 0.0;
$k = 0;
while ($k < 4) {
    $absentIndep = $absentIndep + log(1.0 - exp(np.get($bnb.feature_log_prob(), [0, $k])));
    $k = $k + 1;
}
close(np.get($bnb.absent_log_prob(), [0, 0]), $absentIndep, 1.0e-14,
      "absent_log_prob_ IS the independent sum of log(1 − theta)");
close(np.get($bnb.joint_log_likelihood($zrow), [0, 0]),
      $absentIndep + np.get($blp, [0]), 1.0e-14,
      "and at the all-zero row the likelihood is EXACTLY that sum plus the "
      + "log prior -- the closed form the absent term has to satisfy");
// The DISAGREEMENT with Multinomial, which is the other half of the gate: it is
// not enough that Bernoulli computes something, it has to compute something
// else. (§10.4's TruncatedSVD gate has the same shape: agreement after
// centring AND disagreement before.)
$mb = nb.MultinomialNB(null);
$mb.fit($bX, $by);
close(np.get($mb.joint_log_likelihood($zrow), [0, 0]), np.get($blp, [0]), 1.0e-14,
      "MultinomialNB at the all-zero row is JUST the log prior -- it has no "
      + "absent-feature term at all");
$gap = np.get($mb.joint_log_likelihood($zrow), [0, 0])
       - np.get($bnb.joint_log_likelihood($zrow), [0, 0]);
close($gap, 0.0 - $absentIndep, 1.0e-14,
      "so the two models differ there by exactly Sum log(1 − theta) = "
      + str($absentIndep));
ok(abs($absentIndep) > 1.0,
   "and that term is worth " + str($absentIndep) + " -- not a rounding "
   + "difference, which is what makes the disagreement meaningful");
// On data where absence is informative the two must actually predict
// differently, or the term is real but inert.
$probe = nd([[0.0, 0.0, 0.0, 0.0]], "f64");
$bnb3 = nb.BernoulliNB({"binarize": null});
$bX3 = nd([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0],
           [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]], "f64");
$bnb3.fit($bX3, $by);
$mb3 = nb.MultinomialNB(null);
$mb3.fit($bX3, $by);
ok(np.get($bnb3.predict($probe), [0]) != np.get($mb3.predict($probe), [0]),
   "an all-absent row is class 1 to Bernoulli and class 0 to Multinomial -- "
   + "the absent term changes the ANSWER, not only the number");
// binarize as a threshold, and as null meaning "already binary".
$bt = nb.BernoulliNB({"binarize": 2.5});
$bt.fit(nd([[3.0, 0.0], [4.0, 1.0], [0.0, 3.0], [1.0, 4.0]], "f64"),
        nd([0.0, 0.0, 1.0, 1.0], "f64"));
eq(np.to_list($bt.feature_count()), [[2, 0], [0, 2]],
   "a threshold of 2.5 binarises before counting");
raises(def() {
    $m = nb.BernoulliNB({"binarize": null});
    return $m.fit(nd([[3.0, 0.0], [4.0, 1.0], [0.0, 3.0], [1.0, 4.0]], "f64"),
                  nd([0.0, 0.0, 1.0, 1.0], "f64"));
}, "and binarize = null refuses data that is not already 0/1, rather than "
   + "silently reinterpreting it");
// BINARISATION HAPPENS AT PREDICT TOO, and a mutation that skipped it survived
// the first battery: every fixture above either passes data that is already
// 0/1 -- where binarising is a no-op -- or checks only feature_count_, which is
// a FIT-time quantity. The same shape as [K74]: a transform on one side of an
// estimator is not the transform.
//
// The assertion is an INVARIANCE, which is stronger than a value: above the
// threshold, the magnitude cannot matter. Bernoulli's likelihood is
// x·(log θ − log(1−θ)) + Σ log(1−θ), so an unbinarised 40 would multiply the
// first term FORTYFOLD.
$bz = nb.BernoulliNB({"binarize": 2.5});
$bzX = nd([[3.0, 0.0, 9.0], [4.0, 1.0, 8.0], [0.0, 3.0, 0.0], [1.0, 4.0, 1.0]], "f64");
$bzy = nd([0.0, 0.0, 1.0, 1.0], "f64");
$bz.fit($bzX, $bzy);
$raw    = nd([[9.0, 0.0, 40.0]], "f64");
$scaled = nd([[3.0, 1.0, 99.0]], "f64");   // the SAME pattern above/below 2.5
ok(maxAbsDiff($bz.joint_log_likelihood($raw),
              $bz.joint_log_likelihood($scaled)) < 1.0e-15,
   "two rows with the same above/below-threshold PATTERN have identical "
   + "likelihoods -- binarisation at predict makes the magnitude irrelevant, "
   + "and without it a 40 would count forty times");
// And against the hand-binarised input, which is the other direction of the
// same claim.
$hand = nd([[1.0, 0.0, 1.0]], "f64");
$bznull = nb.BernoulliNB({"binarize": null});
$bznull.fit(np.astype(np.greater($bzX, 2.5, null), "f64"), $bzy);
ok(maxAbsDiff($bz.joint_log_likelihood($raw),
              $bznull.joint_log_likelihood($hand)) < 1.0e-15,
   "and thresholding inside predict agrees exactly with thresholding outside it");
} catch ($e) { section_threw("BernoulliNB", $e); }

print("");
print("== naive Bayes returns LABELS, not codes ==");
try {
// A mutation returning the class CODE instead of the label survived the first
// battery, because every naive Bayes fixture above uses labels 0, 1, 2 -- which
// ARE their own codes. [K72]'s pattern a fourth time: the right answer and the
// wrong answer are the same number. The kNN sections already use -5 and 100 for
// exactly this reason; naive Bayes did not.
$lX = nd([[5.0, 0.0], [4.0, 1.0], [0.0, 5.0], [1.0, 4.0], [2.0, 2.0], [3.0, 3.0]], "f64");
$ly = nd([0.0 - 7.0, 0.0 - 7.0, 42.0, 42.0, 1000.0, 1000.0], "f64");
$each = [nb.GaussianNB(null), nb.MultinomialNB(null), nb.BernoulliNB({"binarize": 2.5})];
$names = ["GaussianNB", "MultinomialNB", "BernoulliNB"];
$i = 0;
while ($i < 3) {
    $m = $each[$i];
    $m.fit($lX, $ly);
    eq(np.to_list($m.classes()), [0 - 7, 42, 1000],
       $names[$i] + ": classes_ is the sorted distinct labels, not 0..C-1");
    $p = $m.predict($lX);
    // Every prediction must be ONE OF THE LABELS. Returning codes would give
    // 0, 1, 2 -- none of which is a label here.
    eq(np.size(np.unique(np.concat([$p, $m.classes()], 0))), 3,
       $names[$i] + ": every prediction is one of the three labels, so the "
       + "codes are not leaking out");
    $i = $i + 1;
}
} catch ($e) { section_threw("labels not codes", $e); }

print("");
print("== never a product of probabilities ==");
try {
// THE CLAIM: computed in log space throughout. The fixture is one where the
// product underflows -- 400 tokens, so the per-row log likelihood is a few
// thousand negative and exp() of it is exactly zero. A model that divided
// probabilities would produce 0/0 here and argmax over zeros, which returns
// class 0 for every row: a wrong answer that looks like a working model.
np.seed(13);
$uX = np.concat([np.astype(np.randint([20, 400], 0.0, 9.0), "f64"),
                 np.astype(np.randint([20, 400], 0.0, 9.0), "f64")], 0);
$uX = np.add($uX, np.concat([np.concat([np.full([20, 200], 30.0, "f64"),
                                        np.zeros([20, 200], "f64")], 1),
                             np.concat([np.zeros([20, 200], "f64"),
                                        np.full([20, 200], 30.0, "f64")], 1)], 0),
             null);
$uy = np.concat([np.zeros([20], "f64"), np.ones([20], "f64")], 0);
$un = nb.MultinomialNB(null);
$un.fit($uX, $uy);
$uJ = $un.joint_log_likelihood($uX);
print("        most negative log likelihood: " + str(sc(np.min($uJ, null, false))));
ok(sc(np.min($uJ, null, false)) < 0.0 - 700.0,
   "the log likelihoods reach " + str(sc(np.min($uJ, null, false)))
   + ", well past where exp() underflows to zero");
ok(sc(np.max(np.exp(np.min($uJ, 1, false), null), null, false)) == 0.0,
   "exp() of them IS exactly zero -- so a model that formed the product would "
   + "be taking an argmax over zeros");
$uP = $un.predict_proba($uX);
ok(sc(np.sum(np.astype(np.isnan($uP, null), "f64"), null, false)) == 0.0,
   "yet no posterior is NaN");
ok(maxAbsDiff(np.sum($uP, 1, false), np.ones([40], "f64")) < 1.0e-12,
   "the rows still sum to 1");
eq(np.to_list($un.predict($uX)), np.to_list($uy),
   "and all forty rows are still classified correctly");
} catch ($e) { section_threw("never a product", $e); }

print("");
print("== priors: supplied, validated, and carried by clone ==");
try {
// A supplied prior must change the answer, or the parameter does nothing.
$pX = nd([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], "f64");
$py = nd([0.0, 0.0, 0.0, 0.0, 1.0], "f64");
$probe2 = nd([[1.0, 1.0]], "f64");
$plearn = nb.MultinomialNB({"alpha": 1.0});
$plearn.fit($pX, $py);
$pflat = nb.MultinomialNB({"alpha": 1.0, "priors": [0.001, 0.999]});
$pflat.fit($pX, $py);
ok(maxAbsDiff($plearn.class_prior(), nd([0.8, 0.2], "f64")) < 1.0e-15,
   "learned priors are the class frequencies, 4/5 and 1/5");
ok(maxAbsDiff($pflat.class_prior(), nd([0.001, 0.999], "f64")) < 1.0e-15,
   "and a supplied prior is used as given");
ok(np.get($plearn.predict($probe2), [0]) != np.get($pflat.predict($probe2), [0]),
   "and it changes the prediction -- otherwise the parameter is decoration");
raises(def() { return nb.GaussianNB({"priors": [0.5, 0.5, 0.5]}).fit($pX, $py); },
       "a priors list of the wrong length is refused AT FIT, since the class "
       + "count is not known before then");
raises(def() { return nb.GaussianNB({"priors": [0.3, 0.3]}).fit($pX, $py); },
       "priors that do not sum to 1 are refused");
raises(def() { return nb.GaussianNB({"priors": [1.5, 0.0 - 0.5]}); },
       "a negative prior is refused at construction");
raises(def() { return nb.GaussianNB({"priors": 0.5}); },
       "and a priors that is not a list is refused");
// [K74] recorded that clone()'s dict copy is EQUIVALENT only while every
// parameter value is a scalar. `priors` is a LIST, so this is the case that
// makes the copy load-bearing, and it is now asserted rather than reasoned
// about.
$src = nb.MultinomialNB({"priors": [0.25, 0.75]});
$cp  = $src.clone();
eq($cp.get_params().priors, [0.25, 0.75], "a clone carries the priors LIST");
$cp.set_params({"priors": [0.9, 0.1]});
eq($src.get_params().priors, [0.25, 0.75],
   "and changing the clone's priors does not reach the source -- the one case "
   + "where clone's dict copy is not merely defensive");
} catch ($e) { section_threw("priors", $e); }

print("");
print("== naive Bayes: what it refuses, on BOTH sides ==");
try {
raises(def() { return nb.GaussianNB({"var_smoothing": 0.0 - 1.0}); },
       "a negative var_smoothing is refused");
raises(def() { return nb.MultinomialNB({"alpha": 0.0 - 0.5}); },
       "a negative alpha is refused");
raises(def() { return nb.MultinomialNB({"alpa": 1.0}); },
       "a mistyped key is refused (K24)");
raises(def() {
    $m = nb.BernoulliNB(null);
    return $m.set_params({"alpha": 0.0 - 1.0});
}, "and set_params refuses the VALUE too (K68)");
raises(def() { return nb.GaussianNB(null).predict($mX); },
       "predict before fit is refused");
raises(def() { return nb.MultinomialNB(null).joint_log_likelihood($mX); },
       "and so is joint_log_likelihood before fit");
raises(def() {
    $m = nb.GaussianNB(null);
    $m.fit($mX, $my);
    return $m.predict(np.random([2, 9], 0.0, 1.0));
}, "the wrong feature count is refused");
raises(def() { return nb.GaussianNB(null).fit($mX, null); }, "a missing y is refused");
// MultinomialNB's non-negativity, ON BOTH SIDES -- which is [K74]'s lesson
// applied on purpose rather than after a battery found it missing.
raises(def() {
    $m = nb.MultinomialNB(null);
    return $m.fit(np.multiply($mX, 0.0 - 1.0, null), $my);
}, "a negative count is refused at FIT");
raises(def() {
    $m = nb.MultinomialNB(null);
    $m.fit($mX, $my);
    return $m.predict(np.multiply($mX, 0.0 - 1.0, null));
}, "and a negative count is refused at PREDICT -- a guard on one side is not a "
   + "guard (K74)");
// And finiteness, also on both sides, through the same helper kNN uses.
$nanM = np.divide($mX, np.concat([np.zeros([1, 5], "f64"),
                                  np.ones([5, 5], "f64")], 0), null);
raises(def() { return nb.GaussianNB(null).fit($nanM, $my); },
       "a non-finite training X is refused");
raises(def() {
    $m = nb.GaussianNB(null);
    $m.fit($mX, $my);
    return $m.predict($nanM);
}, "and a non-finite query is refused");
} catch ($e) { section_threw("naive Bayes refusals", $e); }

// ── an independent objective and gradient for the SVM ──────────────────────
// Written as explicit loops from the definition in §11.8, so the stationarity
// gate does not go through the implementation's own arithmetic. These are the
// SVM's equivalent of the triple-loop likelihoods above.
//
//   f(w, b) = ½‖w‖² + C Σᵢ max(0, 1 − yᵢ(xᵢ·w + b))²
//
// y here is ±1, with the LOWER class label mapped to −1, which is the mapping
// `fit` documents.
def svmObj($X, $ys, $w, $b, $C) {
    $n = np.shape($X)[0];
    $f = np.shape($X)[1];
    $reg = 0.0;
    $k = 0;
    while ($k < $f) { $reg = $reg + $w[$k] * $w[$k]; $k = $k + 1; }
    $loss = 0.0;
    $i = 0;
    while ($i < $n) {
        $z = $b;
        $k = 0;
        while ($k < $f) { $z = $z + np.get($X, [$i, $k]) * $w[$k]; $k = $k + 1; }
        $m = 1.0 - np.get($ys, [$i]) * $z;
        if ($m > 0.0) { $loss = $loss + $m * $m; }
        $i = $i + 1;
    }
    return 0.5 * $reg + $C * $loss;
}
// ∇f as a list [∂b, ∂w₀, …]. The intercept is unpenalised, which is why its
// entry has no w term.
def svmGrad($X, $ys, $w, $b, $C) {
    $n = np.shape($X)[0];
    $f = np.shape($X)[1];
    $g = [0.0];
    $k = 0;
    while ($k < $f) { append($g, $w[$k]); $k = $k + 1; }
    $i = 0;
    while ($i < $n) {
        $z = $b;
        $k = 0;
        while ($k < $f) { $z = $z + np.get($X, [$i, $k]) * $w[$k]; $k = $k + 1; }
        $yi = np.get($ys, [$i]);
        $r = 1.0 - $yi * $z;
        if ($r > 0.0) {
            $g[0] = $g[0] - 2.0 * $C * $yi * $r;
            $k = 0;
            while ($k < $f) {
                $g[$k + 1] = $g[$k + 1] - 2.0 * $C * $yi * $r * np.get($X, [$i, $k]);
                $k = $k + 1;
            }
        }
        $i = $i + 1;
    }
    return $g;
}
def gnorm($g) {
    $s = 0.0;
    $i = 0;
    while ($i < len($g)) { $s = $s + $g[$i] * $g[$i]; $i = $i + 1; }
    return sqrt($s);
}
def pm1($y, $lo) {
    return np.subtract(np.multiply(np.astype(np.not_equal($y, $lo, null),
                                             "f64"), 2.0, null), 1.0, null);
}

print("");
print("== LinearSVC: STATIONARITY, which is the definition of the optimum ==");
try {
np.seed(5);
$sX = np.concat([np.add(np.randn([40, 3], 0.0, 0.8), nd([2.0, 2.0, 0.0], "f64"), null),
                 np.add(np.randn([40, 3], 0.0, 0.8),
                        nd([0.0 - 2.0, 0.0 - 2.0, 0.0], "f64"), null)], 0);
$sy = np.concat([np.ones([40], "f64"), np.zeros([40], "f64")], 0);
$sv = nb.LinearSVC({"C": 1.0});
$sv.fit($sX, $sy);
ok($sv.converged(), "it converges (" + str($sv.n_iter()) + " Newton steps)");
$ys1 = pm1($sy, 0.0);
$wl = np.to_list($sv.coef());
$g  = svmGrad($sX, $ys1, $wl, $sv.intercept(), 1.0);
$g0 = svmGrad($sX, $ys1, [0.0, 0.0, 0.0], 0.0, 1.0);
print("        ||grad|| at the solution: " + str(gnorm($g))
      + "   at w = 0: " + str(gnorm($g0)));
ok(gnorm($g) <= 0.000000001 * gnorm($g0),
   "the gradient at the returned w is tol x its value at zero -- computed by "
   + "an INDEPENDENT loop from the definition, so this is stationarity and not "
   + "the solver agreeing with itself");
// OPTIMALITY BY PERTURBATION. The objective is convex, so a point no
// perturbation improves is the global minimum -- which makes this a proof
// rather than a smoke test.
$f0 = svmObj($sX, $ys1, $wl, $sv.intercept(), 1.0);
close($f0, $sv.objective(), 1.0e-9,
      "the independent objective agrees with the reported one");
$worse = true;
$kk = 0;
while ($kk < 3) {
    $dl = [0.01, 0.0 - 0.01];
    $di = 0;
    while ($di < 2) {
        $wp = [$wl[0], $wl[1], $wl[2]];
        $wp[$kk] = $wp[$kk] + $dl[$di];
        if (svmObj($sX, $ys1, $wp, $sv.intercept(), 1.0) <= $f0) { $worse = false; }
        $di = $di + 1;
    }
    $kk = $kk + 1;
}
$di = 0;
while ($di < 2) {
    $dl = [0.01, 0.0 - 0.01];
    if (svmObj($sX, $ys1, $wl, $sv.intercept() + $dl[$di], 1.0) <= $f0) {
        $worse = false;
    }
    $di = $di + 1;
}
ok($worse,
   "and every one-coordinate perturbation of w and b makes the objective "
   + "WORSE -- which, the objective being convex, is the global optimum and "
   + "not merely a stopping point");
// An independent coarse grid, which catches a gross error that a local
// perturbation test would not.
$best = $f0;
$a = 0.0 - 1.5;
while ($a <= 1.5) {
    $b2 = 0.0 - 1.5;
    while ($b2 <= 1.5) {
        if (svmObj($sX, $ys1, [$a, $b2, 0.0], 0.0, 1.0) < $best) { $best = 0.0 - 1.0; }
        $b2 = $b2 + 0.25;
    }
    $a = $a + 0.25;
}
ok($best == $f0, "and no point of a coarse grid over (w0, w1) beats it either");
} catch ($e) { section_threw("LinearSVC: stationarity", $e); }

print("");
print("== LinearSVC: the two-point CLOSED FORM ==");
try {
// Two points at ±1 on the first axis. The hard-margin constraints are
// w0 + b >= 1 and w0 - b >= 1, and minimising ½‖w‖² gives w = (1, 0), b = 0 --
// so the separator is the perpendicular bisector and the margin is exactly 2.
// With C large the squared hinge approaches that.
$tX = nd([[0.0 - 1.0, 0.0], [1.0, 0.0]], "f64");
$ty = nd([0.0, 1.0], "f64");
$tv = nb.LinearSVC({"C": 1000000.0});
$tv.fit($tX, $ty);
close(np.get($tv.coef(), [0]), 1.0, 1.0e-5,
      "w0 is 1 -- the hand-computed max-margin weight");
close(np.get($tv.coef(), [1]), 0.0, 1.0e-9,
      "w1 is 0, since the second axis separates nothing");
close($tv.intercept(), 0.0, 1.0e-9, "and the intercept is 0, by symmetry");
close($tv.margin(), 2.0, 1.0e-5, "so the margin is exactly 2");
eq(np.to_list($tv.predict($tX)), [0, 1], "and both points are on their own side");
// The SIGN CONVENTION is readable off classes_, not remembered: the lower label
// maps to -1, so a positive decision_function means classes_[1].
ok(np.get($tv.decision_function($tX), [0]) < 0.0
   && np.get($tv.decision_function($tX), [1]) > 0.0,
   "decision_function is negative for classes_[0] and positive for classes_[1]");
} catch ($e) { section_threw("LinearSVC: the closed form", $e); }

print("");
print("== LinearSVC: the LINE SEARCH, and what it rules out ==");
try {
// Monotone descent is the line search's whole job, so it is asserted at every
// accepted iterate rather than trusted. The iterate it rules out is specific
// and §11.8 names it: if w ever grows enough that EVERY point clears its
// margin, the active set is empty, the model minimises ‖w‖² alone, the solve
// returns w = 0 -- and then everything is active again, so the iteration can
// cycle. w = 0 has a worse objective than what came before, which is exactly
// what Armijo backtracking refuses.
$hist = $sv.objective_history();
ok(len($hist) >= 2, "the fit recorded " + str(len($hist)) + " iterates");
$mono = true;
$i = 1;
while ($i < len($hist)) {
    if ($hist[$i] > $hist[$i - 1]) { $mono = false; }
    $i = $i + 1;
}
ok($mono, "and the objective is non-increasing at EVERY one of them");
ok($hist[len($hist) - 1] < $hist[0],
   "ending strictly below where it started (" + str($hist[0]) + " -> "
   + str($hist[len($hist) - 1]) + ")");
// The empty-active-set regime is reached by a large C on separable data, where
// the optimum has a big ‖w‖ and few violations. If the cycle were possible this
// is where it would happen, so convergence here is the gate.
$big = nb.LinearSVC({"C": 100000.0});
$big.fit($sX, $sy);
ok($big.converged(),
   "and at C = 1e5 on separable data -- where the optimum has a large ||w|| and "
   + "the active set nearly empties -- it still converges, in "
   + str($big.n_iter()) + " steps");
$hb = $big.objective_history();
$mono2 = true;
$i = 1;
while ($i < len($hb)) {
    if ($hb[$i] > $hb[$i - 1]) { $mono2 = false; }
    $i = $i + 1;
}
ok($mono2, "monotonically there too");
} catch ($e) { section_threw("LinearSVC: the line search", $e); }

print("");
print("== LinearSVC: the tolerance is RELATIVE, and here is why ==");
try {
// THE BATTERY'S SURVIVOR. Replacing the relative test `||g|| <= tol*||g(0)||`
// with an absolute `||g|| <= tol` changed nothing on any fixture above --
// because on well-scaled data the exact Newton solve drives the gradient to
// about 1e-15 in a handful of steps, which satisfies BOTH tests at the same
// iteration. [K72]'s pattern a fifth time.
//
// The fixture that tells them apart is ILL-CONDITIONED rather than merely
// large: columns at 1e-6, 1 and 1e6. The gradient's scale then follows the
// data's, so the smallest value floating point can represent for it is nowhere
// near 1e-9 -- it PLATEAUS far above an absolute tolerance while being at
// machine precision relative to the problem.
np.seed(17);
$iBase = np.randn([600, 3], 0.0, 1.0);
$iX = np.multiply($iBase, nd([0.000001, 1.0, 1000000.0], "f64"), null);
$iy = np.astype(np.greater(np.sum($iBase, 1, false), 0.0, null), "f64");
$iys = pm1($iy, 0.0);
$iC = 1000000.0;
$im = nb.LinearSVC({"C": $iC, "max_iter": 200});
$im.fit($iX, $iy);
$ig  = gnorm(svmGrad($iX, $iys, np.to_list($im.coef()), $im.intercept(), $iC));
$ig0 = gnorm(svmGrad($iX, $iys, [0.0, 0.0, 0.0], 0.0, $iC));
print("        ill-conditioned: ||g|| = " + str($ig) + "   ||g(0)|| = "
      + str($ig0) + "   relative = " + str($ig / $ig0));
// The fixture's own precondition, asserted -- this is the assertion whose
// absence let the mutation through.
ok($ig > 0.000000001,
   "the attained gradient is " + str($ig) + ", far ABOVE the 1e-9 tolerance, so "
   + "an absolute test could never be satisfied on this problem");
ok($ig / $ig0 < 0.000000001,
   "while relative to its value at the origin it is " + str($ig / $ig0)
   + " -- machine precision for this scaling");
ok($im.converged(),
   "so the fit converges, which is the whole of the relative criterion's job");
ok($im.n_iter() < 20,
   "and in " + str($im.n_iter()) + " steps rather than exhausting max_iter, "
   + "which is what an absolute test would do here");
// Accuracy here is about 0.80, NOT near 1, and that is the model being right
// rather than wrong: the planted boundary needs all three columns, but giving
// the 1e-6 column any influence costs a weight near 1e6, which ½‖w‖² cannot
// afford. So the fit correctly ignores it. This is the textbook reason to
// standardise features, visible as a number -- and the assertion is set where
// it says "a real solution, well above chance", which is what this section is
// actually about.
ok($im.score($iX, $iy) > 0.7,
   "with " + str($im.score($iX, $iy)) + " accuracy -- a real solution, well "
   + "above chance, though not near 1: the 1e-6 column would need a weight "
   + "near 1e6 to matter and the L2 penalty will not pay that, which is the "
   + "textbook reason to scale features, here as a number");
} catch ($e) { section_threw("LinearSVC: the relative tolerance", $e); }

print("");
print("== LinearSVC: C buys fit at the price of margin ==");
try {
// THIS GATE WAS WRITTEN BACKWARDS IN §11.8 and the measurement corrected it.
// The design said "raising C must not decrease the margin". It is the other way
// round: C is the PRICE of violating the margin, so raising it buys a closer
// fit with a larger ‖w‖, and the geometric margin 2/‖w‖ therefore SHRINKS. The
// assertable monotonicity is ||w|| non-decreasing in C, with the hinge loss
// non-increasing -- the standard regularisation-path statement.
$cs = [0.01, 0.1, 1.0, 10.0, 100.0];
$norms = [];
$losses = [];
$i = 0;
while ($i < len($cs)) {
    $m = nb.LinearSVC({"C": $cs[$i]});
    $m.fit($sX, $sy);
    append($norms, sc(np.norm($m.coef(), null)));
    // The hinge loss alone, at this solution -- not the objective, which has the
    // C in it and so cannot be compared across C.
    append($losses, svmObj($sX, $ys1, np.to_list($m.coef()), $m.intercept(), 1.0)
                    - 0.5 * sc(np.norm($m.coef(), null))
                          * sc(np.norm($m.coef(), null)));
    print("        C = " + str($cs[$i]) + "   ||w|| = " + str($norms[$i])
          + "   margin = " + str($m.margin()) + "   hinge = " + str($losses[$i]));
    $i = $i + 1;
}
$up = true;
$down = true;
$i = 1;
while ($i < len($cs)) {
    if ($norms[$i] < $norms[$i - 1] - 1.0e-9) { $up = false; }
    if ($losses[$i] > $losses[$i - 1] + 1.0e-9) { $down = false; }
    $i = $i + 1;
}
ok($up, "||w|| is non-decreasing in C across four orders of magnitude");
ok($down, "and the hinge loss is non-increasing -- C trades regularisation for "
          + "fit, in that direction and not the one the design first claimed");
ok($norms[4] > $norms[0] * 2.0,
   "and the range is real, not a rounding difference: " + str($norms[0])
   + " to " + str($norms[4]));
} catch ($e) { section_threw("LinearSVC: C and the margin", $e); }

print("");
print("== LinearSVC: one-vs-rest, the intercept, and agreement with logistic ==");
try {
$oX = nd([[0.0, 0.0], [0.1, 0.1], [0.0 - 0.1, 0.1],
          [5.0, 0.0], [5.1, 0.1], [4.9, 0.0 - 0.1],
          [0.0, 5.0], [0.1, 5.1], [0.0 - 0.1, 4.9]], "f64");
$oy = nd([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], "f64");
$ov = nb.LinearSVC({"C": 1.0});
$ov.fit($oX, $oy);
eq(np.shape($ov.coef()), [3, 2],
   "three classes give a [3, 2] coefficient matrix -- one hyperplane per class");
eq(np.size($ov.intercept()), 3, "and three intercepts");
eq(np.to_list($ov.predict($oX)), np.to_list($oy),
   "all nine rows classified correctly");
$D = $ov.decision_function($oX);
$pick = np.take($ov.classes(),
                np.astype(np.reshape(np.argmax($D, 1, false), [9]), "i64"), 0);
ok(bits($ov.predict($oX)) == bits($pick),
   "and predict IS classes_[argmax(decision_function)]");
// margin() is refused for one-vs-rest rather than returning a number nobody
// can interpret.
raises(def() { return $ov.margin(); },
       "margin() is refused for a one-vs-rest fit -- three hyperplanes have no "
       + "single margin");
// fit_intercept = false pins the separator through the origin, which on data
// that needs an offset must be measurably worse.
$shX = np.add($sX, nd([6.0, 6.0, 0.0], "f64"), null);   // both blobs shifted off 0
$wi = nb.LinearSVC({"C": 1.0, "fit_intercept": true});
$wi.fit($shX, $sy);
$ni = nb.LinearSVC({"C": 1.0, "fit_intercept": false});
$ni.fit($shX, $sy);
eq($ni.intercept(), 0, "fit_intercept = false leaves the intercept exactly 0");
ok($wi.score($shX, $sy) > $ni.score($shX, $sy),
   "and on data shifted away from the origin the fitted intercept scores "
   + "better (" + str($wi.score($shX, $sy)) + " against "
   + str($ni.score($shX, $sy)) + ") -- so the parameter is not decoration");
// An independent check that is not about the objective at all: on well-separated
// data the SVM and logistic regression must agree on every sign.
$lg = lin.LogisticRegression(1.0, true, 100, 0.000001);
$lg.fit($sX, $sy);
ok(bits($lg.predict($sX)) == bits($sv.predict($sX)),
   "and LinearSVC agrees with LogisticRegression on every row of a separable "
   + "problem -- weaker than the gates above, and independent of all of them");
} catch ($e) { section_threw("LinearSVC: one-vs-rest", $e); }

print("");
print("== LinearSVC: what it refuses, and clone ==");
try {
raises(def() { return nb.LinearSVC({"C": 0.0}); }, "C = 0 is refused");
raises(def() { return nb.LinearSVC({"C": 0.0 - 1.0}); }, "a negative C is refused");
raises(def() { return nb.LinearSVC({"tol": 0.0}); }, "tol = 0 is refused");
raises(def() { return nb.LinearSVC({"max_iter": 0}); }, "max_iter 0 is refused");
raises(def() { return nb.LinearSVC({"fit_intercept": 1.0}); },
       "a non-bool fit_intercept is refused");
raises(def() { return nb.LinearSVC({"c": 1.0}); }, "a mistyped key is refused");
raises(def() {
    $m = nb.LinearSVC(null);
    return $m.set_params({"C": 0.0 - 5.0});
}, "and set_params refuses the VALUE too (K68)");
raises(def() {
    $m = nb.LinearSVC(null);
    return $m.fit($sX, np.ones([80], "f64"));
}, "a single-class y is refused -- a separating hyperplane needs two sides");
raises(def() { return nb.LinearSVC(null).predict($sX); },
       "predict before fit is refused");
raises(def() { return nb.LinearSVC(null).decision_function($sX); },
       "and so is decision_function");
raises(def() {
    $m = nb.LinearSVC(null);
    $m.fit($sX, $sy);
    return $m.predict(np.random([4, 9], 0.0, 1.0));
}, "the wrong feature count is refused");
raises(def() {
    $m = nb.LinearSVC(null);
    $m.fit($sX, $sy);
    return $m.predict(np.divide(np.ones([1, 3], "f64"),
                                nd([[0.0, 1.0, 1.0]], "f64"), null));
}, "and a non-finite query is refused, through the same helper (K74)");
$sc1 = nb.LinearSVC({"C": 3.0});
$sclone = $sc1.clone();
ok(!$sclone.fitted(), "a clone is unfitted");
eq($sclone.get_params().C, 3, "and carries C");
$sc1.fit($sX, $sy);
ok(!$sc1.clone().fitted(), "a clone of a fitted model is unfitted (K2)");
} catch ($e) { section_threw("LinearSVC refusals", $e); }

print("");
print("== tier 4: a real-sized search, and the tree arithmetic ==");
try {
np.seed(29);
$bT = np.random([4000, 10], 0.0 - 5.0, 5.0);
$by = np.astype(np.greater(np.sum($bT, 1, false), 0.0, null), "f64");
$bQ = np.random([1000, 10], 0.0 - 5.0, 5.0);
$bm = nb.KNeighborsClassifier({"n_neighbors": 10, "chunk": 256});
$bm.fit($bT, $by);
$t0 = clock();
$bp = $bm.predict($bQ);
$el = clock() - $t0;
print("        4000x10 train, 1000 queries, k = 10, chunk 256: " + str($el)
      + " ms = " + str($el / 1000.0) + " ms per query");
eq(np.size($bp), 1000, "every query gets a prediction");
eq(np.size(np.unique($bp)), 2, "and both classes are used");
// The design's claim is that a chunked GEMM beats an interpreted tree by two
// orders of magnitude. The per-query number above is the measurement behind it;
// a KD-tree node visit is a handful of interpreter operations at roughly a
// microsecond, so the tree has hundreds of visits to spend before it draws
// level -- and that is before its O(n log n) INTERPRETED build.
ok($el / 1000.0 < 5.0,
   "a query costs well under 5 ms at n = 4000, which is the measurement the "
   + "no-tree decision rests on");
// Correctness at size, against the brute force, on a subset small enough to
// loop over: a fast wrong answer is still wrong.
$sub = np.slice($bQ, [[0, 6, 1], [0, 10, 1]]);
$sref = bfKNN($sub, $bT, 10);
$sgot = $bm.kneighbors($sub);
ok(maxAbsDiff($sgot[0], nd($sref[0], "f64")) < 1.0e-12,
   "and at 4000 rows the distances still match the explicit loop");
ok(bits(np.astype($sgot[1], "f64")) == bits(nd($sref[1], "f64")),
   "with identical indices");
// The chunk gate at size, where the blocks are real: 256 against 64 is 8 MB
// against 2 MB of peak block.
$bm64 = nb.KNeighborsClassifier({"n_neighbors": 10, "chunk": 64});
$bm64.fit($bT, $by);
ok(bits($bm64.predict($bQ)) == bits($bp),
   "a quarter of the block size gives byte-identical predictions at 4000 rows");
// The regressor at size, with distance weighting, which is the path that can
// produce inf.
$br = nb.KNeighborsRegressor({"n_neighbors": 10, "weights": "distance",
                              "chunk": 256});
$br.fit($bT, np.sum($bT, 1, false));
$brp = $br.predict($bQ);
ok(sc(np.sum(np.astype(np.isnan($brp, null), "f64"), null, false)) == 0.0
   && sc(np.sum(np.astype(np.isinf($brp, null), "f64"), null, false)) == 0.0,
   "and 1000 distance-weighted regressions produce no NaN and no inf");
} catch ($e) { section_threw("tier 4", $e); }

print("");
print("== tier 4: naive Bayes at size ==");
try {
// 4000 x 300 counts in six classes. The point is the SHAPE of the work: the
// whole [n, C] log-likelihood is one GEMM for Multinomial and Bernoulli, and C
// broadcasts for Gaussian, so none of it scales with n in interpreter passes.
np.seed(41);
$nX = np.astype(np.randint([4000, 300], 0.0, 6.0), "f64");
$nyc = np.astype(np.mod(np.arange(0.0, 4000.0, 1.0), 6.0, null), "f64");
// Make the classes separable by boosting a distinct band of tokens per class.
$j = 0;
while ($j < 6) {
    $mask = np.reshape(np.astype(np.equal($nyc, 1.0 * $j, null), "f64"), [4000, 1]);
    $band = np.concat([np.zeros([1, 50 * $j], "f64"),
                       np.full([1, 50], 40.0, "f64"),
                       np.zeros([1, 250 - 50 * $j], "f64")], 1);
    $nX = np.add($nX, np.multiply($mask, $band, null), null);
    $j = $j + 1;
}
$t0 = clock();
$mn = nb.MultinomialNB(null);
$mn.fit($nX, $nyc);
$tf = clock() - $t0;
$t0 = clock();
$mp = $mn.predict($nX);
$tp = clock() - $t0;
print("        MultinomialNB 4000x300, 6 classes: fit " + str($tf)
      + " ms, predict " + str($tp) + " ms");
eq(np.to_list($mn.predict($nX)), np.to_list($nyc),
   "all 4000 rows classified correctly at 300 features");
$mP = $mn.predict_proba($nX);
ok(sc(np.sum(np.astype(np.isnan($mP, null), "f64"), null, false)) == 0.0,
   "and no posterior is NaN, where a product of 300 probabilities would be 0/0");
ok(maxAbsDiff(np.sum($mP, 1, false), np.ones([4000], "f64")) < 1.0e-12,
   "with every row summing to 1");
$t0 = clock();
$gn = nb.GaussianNB(null);
$gn.fit($nX, $nyc);
$gp = $gn.predict($nX);
print("        GaussianNB   4000x300, 6 classes: " + str(clock() - $t0) + " ms");
ok(sc(np.mean(np.astype(np.equal($gp, $nyc, null), "f64"), null, false)) > 0.99,
   "GaussianNB scores over 99% on the same data");
$t0 = clock();
$bn = nb.BernoulliNB({"binarize": 5.0});
$bn.fit($nX, $nyc);
$bp2 = $bn.predict($nX);
print("        BernoulliNB  4000x300, 6 classes: " + str(clock() - $t0) + " ms");
ok(sc(np.mean(np.astype(np.equal($bp2, $nyc, null), "f64"), null, false)) > 0.99,
   "and so does BernoulliNB with a threshold above the noise floor");
} catch ($e) { section_threw("tier 4: naive Bayes at size", $e); }

print("");
print("== tier 4: LinearSVC at size ==");
try {
// 4000 x 20, separable with noise. The point is the SHAPE of the work: one
// lstsq per Newton iteration, so the iteration count is what matters and it
// does not grow with n.
np.seed(53);
$lX = np.concat([np.add(np.randn([2000, 20], 0.0, 1.0),
                        np.multiply(np.ones([20], "f64"), 0.6, null), null),
                 np.add(np.randn([2000, 20], 0.0, 1.0),
                        np.multiply(np.ones([20], "f64"), 0.0 - 0.6, null), null)], 0);
$ly2 = np.concat([np.ones([2000], "f64"), np.zeros([2000], "f64")], 0);
$t0 = clock();
$lv = nb.LinearSVC({"C": 1.0});
$lv.fit($lX, $ly2);
$el2 = clock() - $t0;
print("        4000x20: " + str($el2) + " ms in " + str($lv.n_iter())
      + " Newton steps, accuracy " + str($lv.score($lX, $ly2)));
ok($lv.converged(), "it converges at 4000 rows");
ok($lv.n_iter() <= 30,
   "in " + str($lv.n_iter()) + " Newton steps -- the iteration count is what "
   + "this method buys, and it does not grow with n");
ok($lv.score($lX, $ly2) > 0.97, "with better than 97% accuracy");
// Stationarity again, at size, with the independent gradient.
$lys = pm1($ly2, 0.0);
$gl  = svmGrad($lX, $lys, np.to_list($lv.coef()), $lv.intercept(), 1.0);
$gl0 = svmGrad($lX, $lys, np.to_list(np.zeros([20], "f64")), 0.0, 1.0);
print("        ||grad|| at the solution: " + str(gnorm($gl))
      + "   at w = 0: " + str(gnorm($gl0)));
ok(gnorm($gl) <= 0.000001 * gnorm($gl0),
   "and the independent gradient is still ~0 at 4000x20");
// Doubling n must not change the iteration count materially: the Newton step is
// a solve, not a pass over the data.
$half = np.concat([np.slice($lX, [[0, 1000, 1], [0, 20, 1]]),
                   np.slice($lX, [[2000, 3000, 1], [0, 20, 1]])], 0);
$halfy = np.concat([np.ones([1000], "f64"), np.zeros([1000], "f64")], 0);
$lh = nb.LinearSVC({"C": 1.0});
$lh.fit($half, $halfy);
ok(abs($lh.n_iter() - $lv.n_iter()) <= 6,
   "half the data converges in " + str($lh.n_iter()) + " steps against "
   + str($lv.n_iter()) + " -- within a few, because the iteration count is a "
   + "property of the CONDITIONING and not of n");
} catch ($e) { section_threw("tier 4: LinearSVC at size", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
