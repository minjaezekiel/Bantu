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
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
