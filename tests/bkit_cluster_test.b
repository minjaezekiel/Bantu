// ════════════════════════════════════════════════════════════════════════
//  bkit_cluster_test.b — KMeans, DBSCAN and GaussianMixture.
//
//  THE FIRST SECTION IS THE ONE THAT MATTERS, and it is first because of how
//  this file's first bug behaved. `_dist2` computes
//  ‖a−c‖² = ‖a‖² − 2a·c + ‖c‖² so that an assignment step is one matmul; the
//  first version SUBTRACTED ‖c‖². Every distance came out negative, the
//  defensive `maximum(d, 0)` clamp turned them all into zeros, and the fit
//  completed and returned plausible-looking centres. The only visible symptom
//  was an inertia of exactly 0.
//
//  So the identity is gated against a BRUTE-FORCE double loop -- the
//  definition, not a rearrangement of it -- and nothing about distances is
//  inferred from the behaviour of anything downstream. A defensive clamp makes
//  a wrong answer quiet ([K70]).
//
//  Run:  bantu run tests/bkit_cluster_test.b
// ════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "../bkit/base.b" as base;
include "../bkit/cluster.b" as cl;

$R = {"pass": 0, "fail": 0};
def ok($cond, $name) {
    if ($cond) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else { $R.fail = $R.fail + 1; print("  FAIL  " + $name); }
}
def eq($got, $want, $name) {
    if (str($got) == str($want)) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name);
        print("          got:  " + str($got));
        print("          want: " + str($want));
    }
}
def close($got, $want, $tol, $name) {
    if (abs($got - $want) <= $tol) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name + "  got " + str($got) + " want " + str($want));
    }
}
def raises($fn, $name) {
    try { $fn(); $R.fail = $R.fail + 1; print("  FAIL  " + $name + " (no error raised)"); }
    catch ($e) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    return null;
}
def section_threw($name, $e) {
    $R.fail = $R.fail + 1;
    print("  FAIL  [section aborted] " + $name);
    print("          threw: " + str($e));
    return null;
}
def sc($x) { return np.get(np.reshape($x, [1]), [0]); }
def maxAbsDiff($a, $b) {
    return sc(np.max(np.abs(np.subtract($a, $b, null), null), null, false));
}
def bits($a) { return nd_tobytes($a, "f64"); }

print("========================================");
print("  bkit/cluster.b — KMeans, DBSCAN, GaussianMixture");
print("========================================");

print("");
print("== the distance identity, against the DEFINITION ==");
try {
// Brute force: one Bantu loop over every (row, centre) pair, summing squared
// differences. Slow by design and small by design -- it is the definition, and
// the whole point is that it shares no arithmetic with the matmul form.
def bruteDist2($A, $C) {
    $n = np.shape($A)[0];
    $k = np.shape($C)[0];
    $f = np.shape($A)[1];
    $out = [];
    $i = 0;
    while ($i < $n) {
        $row = [];
        $j = 0;
        while ($j < $k) {
            $s = 0.0;
            $d = 0;
            while ($d < $f) {
                $delta = np.get($A, [$i, $d]) - np.get($C, [$j, $d]);
                $s = $s + $delta * $delta;
                $d = $d + 1;
            }
            append($row, $s);
            $j = $j + 1;
        }
        append($out, $row);
        $i = $i + 1;
    }
    return np.array($out, "f64");
}
np.seed(2);
$dA = np.random([9, 3], 0.0 - 2.0, 2.0);
$dC = np.random([4, 3], 0.0 - 2.0, 2.0);
$fast = cl._dist2($dA, $dC);
$slow = bruteDist2($dA, $dC);
eq(np.shape($fast), [9, 4], "the distance matrix is [n_rows, n_centres]");
print("        worst difference from brute force: " + str(maxAbsDiff($fast, $slow)));
ok(maxAbsDiff($fast, $slow) < 1.0e-12,
   "and every entry matches the brute-force definition to 1e-12 -- the matmul "
   + "form is an optimisation, so it is checked against the definition and not "
   + "against a rearrangement of itself");
// Properties the identity must satisfy, which catch a sign error even without
// a reference to compare against.
$selfD = cl._dist2($dA, $dA);
$diagMax = 0.0;
$i = 0;
while ($i < 9) {
    if (abs(np.get($selfD, [$i, $i])) > $diagMax) {
        $diagMax = abs(np.get($selfD, [$i, $i]));
    }
    $i = $i + 1;
}
ok($diagMax < 1.0e-12,
   "_dist2(A, A) has a ZERO diagonal -- a point is at no distance from itself");
ok(sc(np.min($fast, null, false)) >= 0.0,
   "and no squared distance is negative");
// THE CLAMP IS LOAD-BEARING, and the first fixture here was too benign to show
// it: at f = 3 and magnitude 1, the identity cancels exactly and removing the
// clamp changes nothing. Cancellation needs dimension AND magnitude --
// measured, at 1e7 across 50 features, 15 of 1600 entries go negative with a
// worst value of -1. Without the clamp those become NaN the moment transform
// takes a root.
np.seed(1);
$cl2 = np.multiply(np.random([40, 50], 0.0 - 1.0, 1.0), 1.0e7, null);
$selfBig = cl._dist2($cl2, $cl2);
print("        f=50 at 1e7, smallest squared distance: "
      + str(sc(np.min($selfBig, null, false))));
ok(sc(np.min($selfBig, null, false)) >= 0.0,
   "at f = 50 and magnitude 1e7 -- where the identity DOES cancel into the "
   + "negatives -- every squared distance is still >= 0");
$kBig = cl.KMeans({"n_clusters": 3, "n_init": 1, "max_iter": 5});
$kBig.fit($cl2, null);
eq(sc(np.sum(np.astype(np.isnan($kBig.transform($cl2), null), "f64"), null, false)), 0,
   "and transform yields no NaN there -- which is what the clamp is for");
// A hand-computable case, so the test does not rest entirely on one reference.
$hA = nd([[0.0, 0.0], [3.0, 4.0]], "f64");
$hC = nd([[0.0, 0.0]], "f64");
eq(np.to_list(cl._dist2($hA, $hC)), [[0], [25]],
   "and (3,4) is at squared distance 25 from the origin");
} catch ($e) { section_threw("the distance identity", $e); }

print("");
print("== three blobs, three clusters, sixty points each ==");
try {
// Centres known in advance, so "it clustered" is checkable rather than
// plausible.
np.seed(5);
$b1 = np.add(np.random([60, 2], 0.0 - 0.3, 0.3), nd([0.0, 0.0], "f64"), null);
$b2 = np.add(np.random([60, 2], 0.0 - 0.3, 0.3), nd([5.0, 0.0], "f64"), null);
$b3 = np.add(np.random([60, 2], 0.0 - 0.3, 0.3), nd([0.0, 5.0], "f64"), null);
$X  = np.concat([$b1, $b2, $b3], 0);
$km = cl.KMeans({"n_clusters": 3, "n_init": 5});
$km.fit($X, null);
eq(np.shape($km.cluster_centers()), [3, 2], "three centres in two dimensions");
eq(np.size(np.unique($km.labels())), 3, "and three distinct labels");
eq(np.to_list(np.bincount(np.astype($km.labels(), "i64"), 3)), [60, 60, 60],
   "with exactly sixty points each -- every blob is one cluster");
// Each true centre must be matched by some fitted centre.
$truth = nd([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]], "f64");
$pair  = cl._dist2($truth, $km.cluster_centers());
$worst = sc(np.max(np.min($pair, 1, false), null, false));
print("        worst squared distance from a true centre: " + str($worst));
ok($worst < 0.01, "every true centre is recovered to within 0.1");
// predict on the training data must agree with the stored labels, or the two
// are reporting different models.
ok(bits(np.astype($km.predict($X), "f64")) == bits(np.astype($km.labels(), "f64")),
   "predict reproduces the stored labels exactly");
// The inertia is the sum of minimum squared distances, recomputed here.
close($km.inertia(),
      sc(np.sum(np.min(cl._dist2($X, $km.cluster_centers()), 1, false), null, false)),
      1.0e-10, "the inertia is the sum of minimum squared distances");
close($km.score($X, null), 0.0 - $km.inertia(), 1.0e-12,
      "and score is its NEGATION, so higher is better and a grid search over "
      + "n_clusters is not inverted");
// transform is the distance to every centre, and its argmin is predict.
eq(np.shape($km.transform($X)), [180, 3], "transform gives a distance per centre");
ok(bits(np.astype(np.reshape(np.argmin($km.transform($X), 1, false), [180]), "f64"))
   == bits(np.astype($km.predict($X), "f64")),
   "whose argmin is predict -- the two cannot disagree about the same model");
ok(maxAbsDiff($km.transform($X),
              np.sqrt(cl._dist2($X, $km.cluster_centers()), null)) < 1.0e-12,
   "and it is the square ROOT of the squared distances, not the squares");
} catch ($e) { section_threw("three blobs", $e); }

print("");
print("== reproducible from the seed alone (C4) ==");
try {
def fitOnce($ni) {
    $m = cl.KMeans({"n_clusters": 3, "n_init": $ni});
    $m.fit($X, null);
    return $m;
}
np.seed(77);  $r1 = fitOnce(3);
np.seed(77);  $r2 = fitOnce(3);
ok(bits($r1.cluster_centers()) == bits($r2.cluster_centers()),
   "the same seed gives byte-identical centres");
// Without reseeding the k-means++ draws differ, which is what makes the
// assertion above mean something: an identical result here would prove only
// that nothing random was drawn.
$r3 = fitOnce(3);
ok(bits($r1.labels()) != bits($r3.labels())
   || bits($r1.cluster_centers()) != bits($r3.cluster_centers())
   || $r1.inertia() != $r3.inertia(),
   "and without reseeding the run differs, so k-means++ really is drawing");
// n_init keeps the LOWEST inertia, and this is exact rather than statistical:
// under one seed, an n_init = 5 run's first restart IS the n_init = 1 run, so
// its kept inertia cannot be worse.
np.seed(91);  $one  = fitOnce(1);
np.seed(91);  $five = fitOnce(5);
print("        n_init 1: " + str($one.inertia()) + "   n_init 5: "
      + str($five.inertia()));
ok($five.inertia() <= $one.inertia() + 1.0e-12,
   "n_init = 5 is never worse than n_init = 1 from the same seed -- its first "
   + "restart is that run");
// THAT INEQUALITY IS TRUE OF A RUN THAT KEEPS THE LAST RESTART TOO, and on
// well-separated blobs every restart finds the same optimum, so it cannot tell
// "keep the best" from "keep whichever finished last". The exact statement is
// available: Lloyd itself draws nothing, so five sequential n_init = 1 fits
// consume exactly the draws one n_init = 5 fit does, and the kept inertia must
// EQUAL the minimum over them.
//
// The fixture is deliberately awkward -- unequal sizes and spreads, so the
// restarts genuinely disagree -- because on easy data the minimum and the last
// are the same number and the assertion proves nothing again.
np.seed(44);
$hard = np.concat([np.add(np.random([80, 2], 0.0 - 1.4, 1.4), nd([0.0, 0.0], "f64"), null),
                   np.add(np.random([12, 2], 0.0 - 0.1, 0.1), nd([3.0, 0.2], "f64"), null),
                   np.add(np.random([12, 2], 0.0 - 0.1, 0.1), nd([3.4, 0.0], "f64"), null),
                   np.add(np.random([40, 2], 0.0 - 0.9, 0.9), nd([8.0, 6.0], "f64"), null)], 0);
def fitHard($ni) {
    $m = cl.KMeans({"n_clusters": 4, "n_init": $ni});
    $m.fit($hard, null);
    return $m.inertia();
}
np.seed(123);
$kept = fitHard(5);
np.seed(123);
$each = [];
$r = 0;
while ($r < 5) { append($each, fitHard(1)); $r = $r + 1; }
$lo = $each[0];
$hi = $each[0];
$r = 1;
while ($r < 5) {
    if ($each[$r] < $lo) { $lo = $each[$r]; }
    if ($each[$r] > $hi) { $hi = $each[$r]; }
    $r = $r + 1;
}
print("        restarts: " + str($each));
ok($hi - $lo > 1.0e-9,
   "the restarts genuinely disagree on this fixture (spread "
   + str($hi - $lo) + "), so the next assertion can distinguish best from last");
close($kept, $lo, 1.0e-9,
   "and the kept inertia IS the minimum over the restarts, not the last one");
} catch ($e) { section_threw("reproducible from the seed", $e); }

print("");
print("== an empty cluster is RELOCATED, not dropped ==");
try {
// Four clusters asked of three distinct points. One cluster must come up empty
// on some iteration, and the caller still asked for four: dropping it would
// return fewer centres than requested, which is a wrong answer that looks like
// a right one, and a later predict would index a centre that does not exist.
$few = nd([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
           [9.0, 9.0], [9.0, 9.0],
           [0.0, 9.0], [0.0, 9.0]], "f64");
np.seed(13);
$ke = cl.KMeans({"n_clusters": 4, "n_init": 3});
$ke.fit($few, null);
eq(np.shape($ke.cluster_centers()), [4, 2],
   "four centres come back for four requested, even with three distinct points");
ok(sc(np.sum(np.astype(np.isnan($ke.cluster_centers(), null), "f64"), null, false)) == 0.0,
   "and none of them is NaN -- an empty cluster's mean would be 0/0");
// Every label must index a real centre.
ok(sc(np.max(np.astype($ke.labels(), "f64"), null, false)) < 4.0,
   "every label indexes one of the four");
ok(sc(np.min(np.astype($ke.labels(), "f64"), null, false)) >= 0.0, "and none is negative");
// predict must still work, which is the practical consequence.
eq(np.size($ke.predict($few)), 7, "and predict works on all seven rows");
// WHAT THESE ASSERTIONS DO AND DO NOT SHOW, stated because the obvious reading
// is wrong. They pin the INVARIANT -- k centres come back, none is NaN, every
// label indexes a real centre, predict works -- which is what the relocation
// branch exists to protect. They do NOT distinguish relocating the stranded
// centre from leaving it where it was, and no fixture here does:
//
//   * k-means++ places every initial centre ON a data row and spreads them by
//     D-squared, so a stranded centre is already on a row either way;
//   * measured, over 30 seeds with k = 3 across four separated blobs -- more
//     groups than clusters, so an empty cluster is never forced -- NO cluster
//     ends empty, with or without relocation. k-means++ simply does not strand
//     one when there is somewhere better to be;
//   * the only fixture that reliably empties a cluster is this one, where
//     k exceeds the number of distinct points -- and there the farthest point
//     is at distance zero from an existing centre, so relocation moves the
//     centre (traced: it does fire) to another row that is just as good.
//
// So the branch is reachable, correct, and unobservable in its effect -- the
// same shape as K7's empty-child assertion. It is kept because it protects k as
// an invariant and prevents a 0/0 mean, and this comment is here so nobody
// later reads the assertions below as evidence that it was tested ([K70]).
$keLab = $ke.labels();
$keCnt = np.bincount(np.astype($keLab, "i64"), 4);
$toRows = cl._dist2($ke.cluster_centers(), $few);
$strayOk = true;
$strays  = 0;
$j = 0;
while ($j < 4) {
    if (np.get($keCnt, [$j]) == 0) {
        $strays = $strays + 1;
        if (sc(np.min(np.reshape(np.take($toRows,
                np.astype(nd([1.0 * $j], "f64"), "i64"), 0), [7]), null, false)) > 1.0e-18) {
            $strayOk = false;
        }
    }
    $j = $j + 1;
}
print("        clusters with no points: " + str($strays));
ok($strays > 0,
   "four clusters over three distinct points really does strand one, so the "
   + "next assertion is not vacuous");
ok($strayOk,
   "and every stranded centre sits exactly on a data row -- true whether it "
   + "was relocated or left there, which is why this is an invariant and not a "
   + "test of the relocation itself");
} catch ($e) { section_threw("an empty cluster is relocated", $e); }

print("");
print("== convergence is on CENTRE movement, and it converges ==");
try {
// Label churn can be zero while centres still move on a tie, so the stopping
// test is on the centres. On well-separated blobs it must stop early rather
// than running max_iter.
np.seed(5);
$kc = cl.KMeans({"n_clusters": 3, "n_init": 1, "max_iter": 300});
$kc.fit($X, null);
print("        iterations to converge: " + str($kc.n_iter()));
ok($kc.n_iter() < 300, "three separated blobs converge well before max_iter");
ok($kc.n_iter() >= 1, "and at least one iteration ran");
// A max_iter of 1 must stop after one, which is what says the cap is a cap.
$k1 = cl.KMeans({"n_clusters": 3, "n_init": 1, "max_iter": 1});
$k1.fit($X, null);
eq($k1.n_iter(), 1, "max_iter = 1 stops after exactly one iteration");
// A tol large enough to accept anything stops immediately.
$kt = cl.KMeans({"n_clusters": 3, "n_init": 1, "tol": 1000.0});
$kt.fit($X, null);
eq($kt.n_iter(), 1, "and an enormous tol stops after one too");
// "FEWER THAN max_iter" IS TRUE OF A LOOP THAT ALWAYS STOPS AFTER ONE, which is
// exactly what a broken convergence test does -- and `n_iter >= 1` cannot tell
// them apart. The real claim is that the result is a FIXED POINT: giving the
// same seeded run more iterations must not move the centres.
np.seed(5);
$fa = cl.KMeans({"n_clusters": 3, "n_init": 1});
$fa.fit($X, null);
np.seed(5);
$fb = cl.KMeans({"n_clusters": 3, "n_init": 1, "max_iter": 300});
$fb.fit($X, null);
ok(bits($fa.cluster_centers()) == bits($fb.cluster_centers()),
   "the converged centres are a FIXED POINT -- more iterations move nothing");
// And it takes TWO passes to get there, which is what catches a convergence
// test that always reports success. On separated blobs the first pass already
// finds the final assignment, so the second moves nothing -- but the loop
// cannot know that until it has run and measured a zero shift, and a broken
// test would stop at one without ever measuring.
//
// So the claim is about the ITERATION COUNT, not about the centres: a
// one-iteration fit lands on the same centres here (measured -- the first pass
// is already correct), and only n_iter distinguishes a loop that proved
// convergence from one that assumed it.
ok($fa.n_iter() > 1,
   "reaching it took " + str($fa.n_iter()) + " passes -- the second measures a "
   + "zero shift, which is how the loop learns it is done");
np.seed(5);
$fc = cl.KMeans({"n_clusters": 3, "n_init": 1, "max_iter": 1});
$fc.fit($X, null);
ok(bits($fc.cluster_centers()) == bits($fa.cluster_centers()),
   "and a one-pass fit reaches the same centres, which is exactly why the "
   + "count rather than the centres is the thing to assert here");
} catch ($e) { section_threw("convergence", $e); }

print("");
print("== what KMeans refuses ==");
try {
raises(def() { return cl.KMeans({"n_clusters": 0}); },  "n_clusters 0 is refused");
raises(def() { return cl.KMeans({"n_clusters": 2.5}); },"a fractional n_clusters is refused");
raises(def() { return cl.KMeans({"n_init": 0}); },      "n_init 0 is refused");
raises(def() { return cl.KMeans({"max_iter": 0}); },    "max_iter 0 is refused");
raises(def() { return cl.KMeans({"tol": 0.0 - 1.0}); }, "a negative tol is refused");
raises(def() { return cl.KMeans({"n_clustrs": 3}); },   "a mistyped key is refused (K24)");
raises(def() {
    $m = cl.KMeans({"n_clusters": 3});
    return $m.set_params({"n_clusters": 0});
}, "and set_params refuses the value too, not just the key (K68)");
raises(def() {
    $m = cl.KMeans({"n_clusters": 5});
    return $m.fit(nd([[1.0, 2.0], [3.0, 4.0]], "f64"), null);
}, "more clusters than rows is refused");
raises(def() {
    $m = cl.KMeans({"n_clusters": 2});
    return $m.fit(np.reshape($X, [360]), null);
}, "a 1-d X is refused");
raises(def() { return cl.KMeans({"n_clusters": 3}).predict($X); },
       "predict before fit is refused");
raises(def() {
    $m = cl.KMeans({"n_clusters": 3});
    $m.fit($X, null);
    return $m.predict(np.random([4, 7], 0.0, 1.0));
}, "predict with the wrong feature count is refused");
} catch ($e) { section_threw("what KMeans refuses", $e); }

print("");
print("== clone is independent ==");
try {
$orig = cl.KMeans({"n_clusters": 3, "n_init": 2});
$orig.fit($X, null);
$cl2 = $orig.clone();
ok(!$cl2.fitted(), "a clone is unfitted");
eq($cl2.get_params().n_clusters, 3, "and carries the parameters");
$cl2.set_params({"n_clusters": 5});
eq($orig.get_params().n_clusters, 3,
   "changing the clone does not change the original");
$orig.set_params({"n_init": 4});
ok(!$orig.fitted(), "set_params invalidates the fit");
} catch ($e) { section_threw("clone is independent", $e); }

print("");
print("== DBSCAN: dense regions, and everything else is noise ==");
try {
np.seed(5);
$dbX = np.concat([np.add(np.random([40, 2], 0.0 - 0.2, 0.2), nd([0.0, 0.0], "f64"), null),
                  np.add(np.random([40, 2], 0.0 - 0.2, 0.2), nd([3.0, 0.0], "f64"), null),
                  nd([[9.0, 9.0], [0.0 - 9.0, 9.0], [9.0, 0.0 - 9.0]], "f64")], 0);
$db = cl.DBSCAN({"eps": 0.3, "min_samples": 4});
$db.fit($dbX, null);
eq($db.n_clusters(), 2, "two dense regions become two clusters");
eq($db.n_noise(), 3, "and the three scattered points are noise");
eq(np.get($db.labels(), [80]), 0 - 1, "noise is labelled -1, not 0");
// The two blobs must be ONE cluster each, which the cluster count alone does
// not say -- it would also hold if the labels were scrambled within a blob.
$l0 = np.get($db.labels(), [0]);
$l1 = np.get($db.labels(), [40]);
ok($l0 != $l1, "the two blobs get different labels");
$blockA = np.reshape(np.take(np.astype($db.labels(), "f64"),
                             np.astype(np.arange(0.0, 40.0, 1.0), "i64"), 0), [40]);
$blockB = np.reshape(np.take(np.astype($db.labels(), "f64"),
                             np.astype(np.arange(40.0, 80.0, 1.0), "i64"), 0), [40]);
eq(np.size(np.unique($blockA)), 1, "every point of the first blob shares one label");
eq(np.size(np.unique($blockB)), 1, "and every point of the second");
eq(sc(np.sum(np.astype($db.core_mask(), "f64"), null, false)), 80,
   "all eighty blob points are core, and neither outlier is");
// min_samples counts the point ITSELF, which is scikit-learn's convention and
// is why 1 makes everything core.
$db1 = cl.DBSCAN({"eps": 0.0001, "min_samples": 1});
$db1.fit($dbX, null);
eq(sc(np.sum(np.astype($db1.core_mask(), "f64"), null, false)), 83,
   "min_samples = 1 makes every point core -- the count includes itself");
eq($db1.n_noise(), 0, "so nothing is noise");
eq($db1.n_clusters(), 83, "and each isolated point is its own cluster");
} catch ($e) { section_threw("DBSCAN: dense regions", $e); }

print("");
print("== DBSCAN: the CHUNK SIZE must not change the answer ==");
try {
// The whole implementation is chunked because a full pairwise matrix is 800 MB
// at n = 10,000. The chunk is therefore a memory knob and must be invisible in
// the result -- which is exactly the kind of claim an implementation detail
// quietly breaks. Three sizes, including one row at a time and one larger than
// the data.
$chunks = [1, 7, 33, 512, 5000];
$ref = null;
$ci = 0;
while ($ci < len($chunks)) {
    $m = cl.DBSCAN({"eps": 0.3, "min_samples": 4, "chunk": $chunks[$ci]});
    $m.fit($dbX, null);
    if ($ref == null) { $ref = nd_tobytes(np.astype($m.labels(), "f64"), "f64"); }
    else {
        ok(nd_tobytes(np.astype($m.labels(), "f64"), "f64") == $ref,
           "chunk = " + str($chunks[$ci]) + " gives byte-identical labels");
    }
    $ci = $ci + 1;
}
// DBSCAN draws no randomness at all, so two fits must agree with no seeding.
$d1 = cl.DBSCAN({"eps": 0.3, "min_samples": 4});  $d1.fit($dbX, null);
$d2 = cl.DBSCAN({"eps": 0.3, "min_samples": 4});  $d2.fit($dbX, null);
ok(nd_tobytes(np.astype($d1.labels(), "f64"), "f64")
   == nd_tobytes(np.astype($d2.labels(), "f64"), "f64"),
   "and two fits agree without any seeding -- DBSCAN draws nothing");
} catch ($e) { section_threw("DBSCAN: the chunk size", $e); }

print("");
print("== DBSCAN: eps at both extremes, and a border point ==");
try {
$dbTiny = cl.DBSCAN({"eps": 0.00001, "min_samples": 4});
$dbTiny.fit($dbX, null);
eq($dbTiny.n_clusters(), 0, "an eps near zero finds no cluster at all");
eq($dbTiny.n_noise(), 83, "and calls every point noise");
$dbHuge = cl.DBSCAN({"eps": 100.0, "min_samples": 4});
$dbHuge.fit($dbX, null);
eq($dbHuge.n_clusters(), 1, "an enormous eps finds one cluster");
eq($dbHuge.n_noise(), 0, "with no noise");
// A BORDER POINT: within eps of a core point, but with too few neighbours of
// its own to be core. It must take the cluster's label and must NOT expand it.
// Built by hand so the roles are not in doubt: four points at the origin make
// a core region, one at distance 0.9 is a border point, and one at 1.8 is
// reachable from the border point but NOT from any core point -- so it must
// stay noise, which is what "a border point does not expand" means.
// Arithmetic first, because the first version of this fixture got it wrong:
// with eps = 1 and min_samples = 4, the point at 0.9 had six neighbours and was
// itself CORE, so it expanded and nothing stayed noise. Counted properly here.
//
//   five core points at 0.0, 0.1, 0.2, 0.3, 0.4 -- each within 0.4 of all the
//   others, so each has 5 neighbours (itself included) and all are core;
//   the border point at 1.3 reaches only 0.4 (0.9 away) and 0.3 (exactly 1.0),
//   so 3 neighbours < 5: claimed, but not core;
//   the point at 2.2 reaches only 1.3 (0.9 away), so 2 neighbours and no CORE
//   point within eps -- it must stay noise.
$bX = nd([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0],
          [1.3, 0.0], [2.2, 0.0]], "f64");
$bd = cl.DBSCAN({"eps": 1.0, "min_samples": 5});
$bd.fit($bX, null);
eq($bd.n_clusters(), 1, "the dense corner is one cluster");
ok(np.get($bd.labels(), [5]) == 0,
   "the border point at 1.3 joins it");
eq(np.get(np.astype($bd.core_mask(), "f64"), [5]), 0,
   "but is NOT core -- three neighbours against a min_samples of five");
eq(np.get($bd.labels(), [6]), 0 - 1,
   "and the point beyond it stays NOISE: reachable from a border point is not "
   + "reachable, which is what stops a chain of border points from merging "
   + "everything");
} catch ($e) { section_threw("DBSCAN: eps extremes and a border point", $e); }

print("");
print("== DBSCAN: eps is INCLUSIVE, at both comparisons ==");
try {
// THE FIRST BATTERY'S SURVIVOR. Turning `_reach`'s `<= eps^2` into `< eps^2`
// changed no assertion in this file: the border fixture above has a point at
// exactly eps from one core point AND at 0.9 eps from another, so excluding the
// boundary still left it claimed. A fixture only pins a boundary when the
// boundary is the ONLY thing holding the answer up.
//
// So: eps = 2, a core block at x = 0, 0.5, 1, 1.5, 2 -- each within 2 of all
// five, so all five are core at min_samples = 5 -- and a probe at x = 4 whose
// nearest core point is at EXACTLY 2.0 and whose next-nearest is at 2.5. Every
// coordinate is a dyadic rational and the identity evaluates
// 16 - 2*8 + 4 = 4 in exact binary, so "exactly eps^2" means exactly, not
// to-within-rounding (measured: the row is [16, 12.25, 9, 6.25, 4, 0]).
$eX = nd([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0],
          [4.0, 0.0]], "f64");
eq(sc(np.take(cl._dist2(nd([[4.0, 0.0]], "f64"), $eX),
              np.astype(nd([4.0], "f64"), "i64"), 1)), 4,
   "the probe is at squared distance EXACTLY eps^2 from the nearest core point");
$e5 = cl.DBSCAN({"eps": 2.0, "min_samples": 5});
$e5.fit($eX, null);
eq($e5.n_clusters(), 1, "the block is one cluster");
eq(np.get($e5.labels(), [5]), 0,
   "and a point at exactly eps is REACHED -- the comparison in _reach is <=, "
   + "and a strict < would leave this point noise with nothing else to save it");
eq(np.get(np.astype($e5.core_mask(), "f64"), [5]), 0,
   "while the probe itself is not core: two neighbours against five");
eq($e5.n_noise(), 0, "so nothing is noise");
// The SAME boundary in the other comparison. _nbrCounts has its own `<=`, and
// at min_samples = 2 the probe's core status rests entirely on counting the
// neighbour that sits exactly at eps.
$e2 = cl.DBSCAN({"eps": 2.0, "min_samples": 2});
$e2.fit($eX, null);
eq(sc(np.sum(np.astype($e2.core_mask(), "f64"), null, false)), 6,
   "all six points are core at min_samples = 2 -- the probe's second neighbour "
   + "is the one at exactly eps, so _nbrCounts' comparison is <= as well");
} catch ($e) { section_threw("DBSCAN: eps is inclusive", $e); }

print("");
print("== DBSCAN: what it refuses ==");
try {
raises(def() { return cl.DBSCAN({"eps": 0.0}); },        "eps = 0 is refused");
raises(def() { return cl.DBSCAN({"eps": 0.0 - 1.0}); },  "a negative eps is refused");
raises(def() { return cl.DBSCAN({"min_samples": 0}); },  "min_samples 0 is refused");
raises(def() { return cl.DBSCAN({"chunk": 0}); },        "a chunk of 0 is refused");
raises(def() { return cl.DBSCAN({"epsilon": 0.5}); },    "a mistyped key is refused");
raises(def() {
    $m = cl.DBSCAN(null);
    return $m.set_params({"eps": 0.0});
}, "and set_params refuses the value too (K68)");
raises(def() {
    $m = cl.DBSCAN(null);
    $m.fit($dbX, null);
    return $m.predict($dbX);
}, "predict is refused BY NAME -- DBSCAN labels the rows it saw and builds no "
   + "model to apply to new ones");
raises(def() { return cl.DBSCAN(null).labels(); }, "labels before fit is refused");
} catch ($e) { section_threw("DBSCAN: what it refuses", $e); }

print("");
print("== GaussianMixture: three Gaussians, recovered ==");
try {
np.seed(11);
$gX = np.concat([np.add(np.randn([120, 2], 0.0, 0.4), nd([0.0, 0.0], "f64"), null),
                 np.add(np.randn([120, 2], 0.0, 0.4), nd([4.0, 0.0], "f64"), null),
                 np.add(np.randn([120, 2], 0.0, 0.4), nd([0.0, 4.0], "f64"), null)], 0);
$gm = cl.GaussianMixture({"n_components": 3, "max_iter": 200});
$gm.fit($gX, null);
ok($gm.converged(), "it converges (" + str($gm.n_iter()) + " iterations)");
close(sc(np.sum($gm.weights(), null, false)), 1.0, 1.0e-12, "the weights sum to 1");
$truth = nd([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]], "f64");
$pairG = cl._dist2($truth, $gm.means());
print("        worst squared distance from a true mean: "
      + str(sc(np.max(np.min($pairG, 1, false), null, false))));
ok(sc(np.max(np.min($pairG, 1, false), null, false)) < 0.02,
   "every planted mean is recovered");
eq(np.to_list(np.bincount(np.astype($gm.predict($gX), "i64"), 3)), [120, 120, 120],
   "and each component claims exactly its own 120 rows");
$gP = $gm.predict_proba($gX);
ok(maxAbsDiff(np.sum($gP, 1, false), np.ones([360], "f64")) < 1.0e-12,
   "the responsibilities sum to 1 per row");
ok(sc(np.min($gP, null, false)) >= 0.0, "and none is negative");
// predict must be the argmax of predict_proba, or the two describe different
// models.
ok(bits(np.astype($gm.predict($gX), "f64"))
   == bits(np.astype(np.reshape(np.argmax($gP, 1, false), [360]), "f64")),
   "predict IS the argmax of the responsibilities");
// score is the mean per-row log likelihood, which is what the lower bound
// averages -- so on the training data they must agree.
close($gm.score($gX, null), $gm.lower_bound(), 1.0e-9,
      "score on the training data IS the lower bound");
close($gm.score($gX, null), sc(np.mean($gm.score_samples($gX), null, false)),
      1.0e-12, "and score is the mean of score_samples");
} catch ($e) { section_threw("GaussianMixture: three Gaussians", $e); }

print("");
print("== GaussianMixture: a component starts from ITS OWN cluster ([K87]) ==");
try {
// Every component used to be initialised with the GLOBAL covariance of the
// data. For blobs of sigma 0.6 standing 8 apart that is ~20 times too wide, so
// the first E step hands out nearly uniform responsibilities and EM can
// converge onto a merged partition. The initial covariance now comes from each
// k-means cluster plus reg_covar*I, which is what scikit-learn's _initialize
// does -- and the assertion that separates the two is what ONE iteration
// achieves, before EM has had a chance to recover.
np.seed(23);
$sepX = np.concat([np.add(np.randn([200, 2], 0.0, 0.6), nd([0.0, 0.0], "f64"), null),
                   np.add(np.randn([200, 2], 0.0, 0.6), nd([8.0, 0.0], "f64"), null),
                   np.add(np.randn([200, 2], 0.0, 0.6), nd([4.0, 7.0], "f64"), null)], 0);
np.seed(1);
$one = cl.GaussianMixture({"n_components": 3, "max_iter": 1});
$one.fit($sepX, null);
$oneP = $one.predict_proba($sepX);
$meanResp = sc(np.mean(np.max($oneP, 1, false), null, false));
print("        mean responsibility after ONE iteration: " + str($meanResp));
ok($meanResp >= 0.9999,
   "one EM step on separated blobs is already certain (global covariance: 0.9984)");
eq(np.to_list(np.bincount(np.astype($one.predict($sepX), "i64"), 3)),
   [200, 200, 200], "and it claims exactly the planted blobs after one step");
close(sc(np.max(np.abs(np.subtract($one.weights(), 1.0 / 3.0, null), null), null,
                false)), 0.0, 1.0e-12, "with the weights exactly a third each");

// n_init is not decoration: EM climbs to a LOCAL optimum from one k-means run,
// which has local optima of its own. From this seed a single restart converges
// -- in FEWER iterations -- onto a fit that merges two blobs, and the lower
// bound is the only thing that says so from inside the algorithm.
np.seed(41);
$g1 = cl.GaussianMixture({"n_components": 3, "max_iter": 200, "n_init": 1});
$g1.fit($sepX, null);
np.seed(41);
$g10 = cl.GaussianMixture({"n_components": 3, "max_iter": 200, "n_init": 10});
$g10.fit($sepX, null);
print("        n_init 1: lower bound " + str($g1.lower_bound())
      + "   n_init 10: " + str($g10.lower_bound()));
ok($g10.lower_bound() > $g1.lower_bound(),
   "n_init = 10 finds a strictly better optimum than n_init = 1 here");
ok($g1.converged() && $g10.converged(), "and BOTH report convergence");
eq(np.to_list(np.bincount(np.astype($g10.predict($sepX), "i64"), 3)),
   [200, 200, 200], "the better optimum is the planted partition");
} catch ($e) { section_threw("GaussianMixture: a component starts from its own cluster", $e); }

print("");
print("== GaussianMixture: the Cholesky route EQUALS the forbidden one ==");
try {
// The design says the quadratic form and the log-determinant go through the
// Cholesky and never through Σ⁻¹. That is a claim about EQUALITY, so it is
// checked against the route it refuses -- computed here with inv() and det(),
// which is the one place in this package where forming an inverse is correct.
$gmu  = np.reshape(np.take($gm.means(), np.astype(nd([0.0], "f64"), "i64"), 0), [2]);
$gcov = $gm.covariances()[0];
$gd   = np.subtract($gX, $gmu, null);
$quadRef = np.sum(np.multiply(np.matmul($gd, np.inv($gcov)), $gd, null), 1, false);
// np.slogdet, NOT log(np.det(...)). np.det returns a 0-D HANDLE, and a handle
// passed to the SCALAR builtin log() silently coerces to 0, so log(det) came
// back as -inf from a perfectly well-conditioned covariance. The ndarray
// operators handle handles correctly -- h + 1 is 8 -- but log, sqrt, abs and
// floor all read one as zero, which is the N41 trap in a form that returns a
// plausible number instead of a truthy one (language trap 37).
$logdetRef = np.get(np.slogdet($gcov), [1]);
$ref = np.multiply(np.add(np.add($quadRef, $logdetRef, null),
                          2.0 * log(2.0 * 3.14159265358979323846), null),
                   0.0 - 0.5, null);
// The same quantity from the estimator: log N without the mixture weight.
$lpOwn = np.reshape(np.take($gm._logProb($gX, $gm.means(), $gm.covariances()),
                            np.astype(nd([0.0], "f64"), "i64"), 1), [360]);
print("        worst difference, Cholesky vs explicit inverse: "
      + str(maxAbsDiff($lpOwn, $ref)));
ok(maxAbsDiff($lpOwn, $ref) < 1.0e-9,
   "log N through the Cholesky matches the explicit-inverse formula to 1e-9 -- "
   + "the identity is an accuracy decision, so it is checked against the route "
   + "it replaces rather than against itself");
} catch ($e) { section_threw("GaussianMixture: the Cholesky route", $e); }

print("");
print("== GaussianMixture: reg_covar and log-sum-exp are load-bearing ==");
try {
// A COLLAPSED COMPONENT. Three identical points and three components: without
// reg_covar a component sits on a single point with a singular covariance and
// a likelihood diverging to +inf, which EM walks straight towards -- the
// mixture form of K45's +inf gain.
$col = nd([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0],
           [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]], "f64");
$gc = cl.GaussianMixture({"n_components": 3, "max_iter": 50});
$gc.fit($col, null);
ok(sc(np.sum(np.astype(np.isnan($gc.means(), null), "f64"), null, false)) == 0.0,
   "three components over duplicated points give no NaN mean");
$gcP = $gc.predict_proba($col);
ok(sc(np.sum(np.astype(np.isnan($gcP, null), "f64"), null, false)) == 0.0,
   "and no NaN responsibility");
ok($gc.lower_bound() < 1.0e9,
   "and the lower bound stays finite (" + str($gc.lower_bound())
   + ") rather than diverging on a collapsed component");
// LOG-SUM-EXP. Components placed far enough apart that the raw densities
// underflow: exp(-800) is zero, so a ratio of exponentials would be 0/0.
$fx = np.concat([np.randn([40, 6], 0.0, 0.1),
                 np.add(np.randn([40, 6], 0.0, 0.1), 60.0, null)], 0);
$gf = cl.GaussianMixture({"n_components": 2, "max_iter": 60});
$gf.fit($fx, null);
$fP = $gf.predict_proba($fx);
ok(sc(np.sum(np.astype(np.isnan($fP, null), "f64"), null, false)) == 0.0,
   "components 60 sigma apart -- where raw densities underflow to zero -- give "
   + "no NaN responsibility");
ok(maxAbsDiff(np.sum($fP, 1, false), np.ones([80], "f64")) < 1.0e-12,
   "and the rows still sum to 1");
eq(np.size(np.unique($gf.predict($fx))), 2, "with both components used");
// THE SECOND SURVIVOR, and the fixture above is why. Removing the row-maximum
// subtraction from _logSumExpRows changed nothing here: 60 sigma apart in six
// dimensions, the FAR component's density underflows but each row's OWN
// component has a log density of about +8, so sum(exp(.)) is around 4000 and
// never underflows. log-sum-exp protects the SUM, so the fixture that needs it
// is one where EVERY term underflows -- a row far from every component, not a
// component far from every row.
//
// A point 10,000 units away from a mixture of sigma = 0.4 has a log density of
// about -5.3e8 in both components. With the maximum subtracted the sum is
// log(1 + tiny) and the answer is finite; without it, sum(exp(.)) is exactly 0,
// log gives -inf, and exp(lp - (-inf)) is +inf -- responsibilities of infinity
// from a query the model should simply call unlikely.
$far = nd([[0.0, 0.0], [10000.0, 10000.0]], "f64");
$fS = $gm.score_samples($far);
print("        log likelihood 10,000 units out: " + str(np.get($fS, [1])));
ok(sc(np.sum(np.astype(np.isinf($fS, null), "f64"), null, false)) == 0.0,
   "a row 10,000 units from every component has a FINITE log likelihood -- "
   + "without the row maximum subtracted, every term underflows and the sum is "
   + "log(0)");
ok(np.get($fS, [1]) < 0.0 - 1.0e6,
   "and it is enormously negative, as it should be (" + str(np.get($fS, [1]))
   + ")");
$fQ = $gm.predict_proba($far);
ok(sc(np.sum(np.astype(np.isnan($fQ, null), "f64"), null, false)) == 0.0
   && sc(np.sum(np.astype(np.isinf($fQ, null), "f64"), null, false)) == 0.0,
   "its responsibilities are neither NaN nor infinite");
ok(maxAbsDiff(np.sum($fQ, 1, false), np.ones([2], "f64")) < 1.0e-12,
   "and they still sum to 1");
} catch ($e) { section_threw("GaussianMixture: reg_covar and log-sum-exp", $e); }

print("");
print("== GaussianMixture: more iterations never lower the bound ==");
try {
// EM ascends its lower bound, so a longer run cannot end lower. Checked from
// the same seed so the two runs start identically.
np.seed(31);  $gs = cl.GaussianMixture({"n_components": 3, "max_iter": 2});
$gs.fit($gX, null);
np.seed(31);  $gl = cl.GaussianMixture({"n_components": 3, "max_iter": 60});
$gl.fit($gX, null);
print("        max_iter 2: " + str($gs.lower_bound()) + "   max_iter 60: "
      + str($gl.lower_bound()));
ok($gl.lower_bound() >= $gs.lower_bound() - 1.0e-12,
   "sixty iterations end no lower than two -- EM ascends");
eq($gs.n_iter(), 2, "and stop at exactly two");
// A RUN CUT SHORT MUST NOT CLAIM CONVERGENCE, and the fixture that shows it
// has to be one where two iterations really are too few. On these three
// separated blobs they no longer are: since a component is initialised from
// its own k-means cluster ([K87]) the fit is already at its optimum after two
// steps -- max_iter 2 and max_iter 60 agree to every digit above -- so
// `converged()` being TRUE there is the correct answer and the old assertion
// was reading the old initialisation. The claim is therefore made where it
// still means something: 200 uniform points asked for four components, which
// EM works at for many iterations.
np.seed(3);
$slowX = np.random([200, 2], 0.0, 1.0);
np.seed(17);  $cut = cl.GaussianMixture({"n_components": 4, "max_iter": 2});
$cut.fit($slowX, null);
np.seed(17);  $run = cl.GaussianMixture({"n_components": 4, "max_iter": 200});
$run.fit($slowX, null);
print("        cut at 2: " + str($cut.lower_bound()) + " (converged "
      + str($cut.converged()) + ")   run to " + str($run.n_iter()) + ": "
      + str($run.lower_bound()) + " (converged " + str($run.converged()) + ")");
ok(!$cut.converged(), "a run stopped by max_iter does not claim convergence");
ok($run.converged(), "and the one that was allowed to finish does");
ok($run.lower_bound() > $cut.lower_bound(),
   "the finished run really did have somewhere left to climb");
ok($gs.converged(),
   "while two iterations on separated blobs ARE convergence, and say so");
// n_init keeps the HIGHEST lower bound, the quantity EM ascends. Exact, for
// the same reason KMeans' is: four sequential n_init = 1 runs consume the same
// stream as one n_init = 4 run, since nothing carries RNG state.
//
// THE THIRD SURVIVOR, and it is [K70]'s own failure mode arriving again. This
// gate first used three components on the three separated blobs above, where
// all four restarts return -2.14426 to every digit -- so "keeps the highest"
// and "keeps the LOWEST" are the same number and the assertion proved nothing.
// The fixture has to be awkward on purpose: 200 UNIFORM points, which have no
// cluster structure at all, asked for four components. EM then genuinely lands
// in different local optima, and the best one is neither the first restart nor
// the last, so the assertion also distinguishes "keeps the max" from "keeps the
// first" and "keeps the last".
np.seed(3);
$uX = np.random([200, 2], 0.0, 1.0);
np.seed(9);
$kept = cl.GaussianMixture({"n_components": 4, "n_init": 4, "max_iter": 40});
$kept.fit($uX, null);
np.seed(9);
$each = [];
$r = 0;
while ($r < 4) {
    $o = cl.GaussianMixture({"n_components": 4, "n_init": 1, "max_iter": 40});
    $o.fit($uX, null);
    append($each, $o.lower_bound());
    $r = $r + 1;
}
$hi = $each[0];
$lo = $each[0];
$r = 1;
while ($r < 4) {
    if ($each[$r] > $hi) { $hi = $each[$r]; }
    if ($each[$r] < $lo) { $lo = $each[$r]; }
    $r = $r + 1;
}
print("        four restarts: " + str($each));
// The fixture's own precondition, asserted rather than assumed -- this is the
// assertion whose absence let the mutation through.
ok($hi - $lo > 1.0e-6,
   "the four restarts genuinely DIFFER (spread " + str($hi - $lo)
   + "), so best, worst, first and last are four different numbers");
ok($hi != $each[0] && $hi != $each[3],
   "and the best restart is neither the first nor the last");
close($kept.lower_bound(), $hi, 1.0e-9,
      "and the kept bound IS the maximum over the restarts");
ok(abs($kept.lower_bound() - $lo) > 1.0e-6,
      "and is NOT the minimum -- which is what the separated-blob fixture could "
      + "not tell apart");
} catch ($e) { section_threw("GaussianMixture: EM ascends", $e); }

print("");
print("== GaussianMixture: what it refuses ==");
try {
raises(def() { return cl.GaussianMixture({"n_components": 0}); },
       "n_components 0 is refused");
raises(def() { return cl.GaussianMixture({"max_iter": 0}); }, "max_iter 0 is refused");
raises(def() { return cl.GaussianMixture({"n_init": 0}); },   "n_init 0 is refused");
raises(def() { return cl.GaussianMixture({"tol": 0.0 - 1.0}); },
       "a negative tol is refused");
raises(def() { return cl.GaussianMixture({"reg_covar": 0.0 - 1.0}); },
       "a negative reg_covar is refused");
raises(def() { return cl.GaussianMixture({"n_compnents": 2}); },
       "a mistyped key is refused");
raises(def() {
    $m = cl.GaussianMixture({"n_components": 9});
    return $m.fit(nd([[1.0, 2.0], [3.0, 4.0]], "f64"), null);
}, "more components than rows is refused");
raises(def() { return cl.GaussianMixture({"n_components": 2}).predict($gX); },
       "predict before fit is refused");
raises(def() {
    $m = cl.GaussianMixture({"n_components": 2});
    $m.fit($gX, null);
    return $m.predict(np.random([4, 7], 0.0, 1.0));
}, "predict with the wrong feature count is refused");
} catch ($e) { section_threw("GaussianMixture: what it refuses", $e); }


print("");
print("== tier 4: a real-sized clustering ==");
try {
np.seed(23);
$cen = np.multiply(np.random([8, 6], 0.0, 1.0), 10.0, null);
$parts = [];
$i = 0;
while ($i < 8) {
    append($parts, np.add(np.random([500, 6], 0.0 - 0.5, 0.5),
                          np.reshape(np.take($cen,
                              np.astype(nd([1.0 * $i], "f64"), "i64"), 0), [6]),
                          null));
    $i = $i + 1;
}
$big = np.concat($parts, 0);
$t0 = clock();
$kb = cl.KMeans({"n_clusters": 8, "n_init": 3});
$kb.fit($big, null);
print("        4000x6 into 8 clusters, 3 restarts: " + str(clock() - $t0)
      + " ms, " + str($kb.n_iter()) + " iterations");
eq(np.size(np.unique($kb.labels())), 8, "all eight clusters are populated");
$pairB = cl._dist2($cen, $kb.cluster_centers());
ok(sc(np.max(np.min($pairB, 1, false), null, false)) < 0.05,
   "and every planted centre is recovered");
} catch ($e) { section_threw("tier 4", $e); }

print("");
print("== tier 4: DBSCAN at size, where the memory claim lives ==");
try {
// §10.6's claim is about MEMORY, not speed: a full pairwise matrix at n = 4000
// is 4000^2 x 8 B = 128 MB, and at the n = 10,000 the design names it is
// 800 MB. With chunk = 256 the largest block ever allocated is 256 x 4000 x 8 B
// = 8 MB, and with chunk = 64 it is 2 MB. So the gate is that the knob changes
// the PEAK and nothing else: a quarter of the block size must give
// byte-identical labels on the same 4000 points.
$t0 = clock();
$dBig = cl.DBSCAN({"eps": 0.6, "min_samples": 5, "chunk": 256});
$dBig.fit($big, null);
print("        4000x6, chunk 256 (8 MB peak block vs 128 MB for the matrix): "
      + str(clock() - $t0) + " ms");
eq($dBig.n_clusters(), 8, "the eight planted blobs come back as eight clusters");
eq($dBig.n_noise(), 0, "with nothing called noise");
// Not just eight labels -- the RIGHT eight. Each planted 500-row block must
// carry exactly one label, which a scrambled labelling with the right count
// would fail.
$bi = 0;
$blocksOK = true;
while ($bi < 8) {
    $blk = np.reshape(np.take(np.astype($dBig.labels(), "f64"),
               np.astype(np.arange(500.0 * $bi, 500.0 * $bi + 500.0, 1.0), "i64"), 0),
               [500]);
    if (np.size(np.unique($blk)) != 1) { $blocksOK = false; }
    $bi = $bi + 1;
}
ok($blocksOK, "and every 500-row planted block carries exactly one label");
$dSmall = cl.DBSCAN({"eps": 0.6, "min_samples": 5, "chunk": 64});
$dSmall.fit($big, null);
ok(bits(np.astype($dSmall.labels(), "f64")) == bits(np.astype($dBig.labels(), "f64")),
   "a quarter of the block size gives BYTE-IDENTICAL labels -- the chunk is a "
   + "memory knob and nothing else");
} catch ($e) { section_threw("tier 4: DBSCAN at size", $e); }

print("");
print("== tier 4: a cluster LONGER than the call-depth cap ==");
try {
// This is the input §10.6 names as the reason expansion is iterative: Bantu
// caps call depth at 1000, so a recursive flood fill would fail on exactly the
// clusters DBSCAN exists for. 1500 points on a line, each 0.5 from its
// neighbours with eps = 0.6, form ONE cluster whose hop diameter is 1499 --
// half again the cap.
//
// It is also the gate on the bug this loop actually had. The level-synchronous
// expansion claimed newly-reached points as "reached AND still unlabelled",
// and the implementation dropped the second half. _reach reports the frontier's
// own rows as reached, at a distance of exactly zero, so an unfiltered frontier
// of core points regenerates itself identically every pass and the fit never
// returns -- not a wrong answer, a hang, on any input with a single core point.
// A fixture whose cluster takes 750 passes to cross is the one that notices.
$chain = np.concat([np.reshape(np.multiply(np.arange(0.0, 1500.0, 1.0), 0.5, null),
                               [1500, 1]),
                    np.zeros([1500, 1], "f64")], 1);
$t1 = clock();
$cd = cl.DBSCAN({"eps": 0.6, "min_samples": 2, "chunk": 512});
$cd.fit($chain, null);
print("        1500-point chain, 1499 hops end to end: " + str(clock() - $t1) + " ms");
eq($cd.n_clusters(), 1, "a 1500-hop chain is ONE cluster, and the fit RETURNS");
eq($cd.n_noise(), 0, "with no point left behind");
eq(np.size(np.unique($cd.labels())), 1, "and one label over all 1500 rows");
eq(sc(np.sum(np.astype($cd.core_mask(), "f64"), null, false)), 1500,
   "every point on the chain is core -- two neighbours meets min_samples = 2");
// The two ends have one neighbour each besides themselves, so min_samples = 3
// makes them BORDER points: claimed by the chain, not core, and still in it.
$cd3 = cl.DBSCAN({"eps": 0.6, "min_samples": 3, "chunk": 512});
$cd3.fit($chain, null);
eq($cd3.n_clusters(), 1, "min_samples = 3 still finds one cluster");
eq(sc(np.sum(np.astype($cd3.core_mask(), "f64"), null, false)), 1498,
   "with the two END points no longer core -- two neighbours against three");
eq($cd3.n_noise(), 0, "but still claimed, because a core point reaches them");
} catch ($e) { section_threw("tier 4: a cluster longer than the call stack", $e); }

print("");
print("== tier 4: GaussianMixture at size, and k = 1 ==");
try {
$t2 = clock();
$gBig = cl.GaussianMixture({"n_components": 8, "max_iter": 50});
$gBig.fit($big, null);
print("        4000x6 into 8 components: " + str(clock() - $t2) + " ms, "
      + str($gBig.n_iter()) + " iterations");
ok($gBig.converged(), "it converges");
$pairG2 = cl._dist2($cen, $gBig.means());
ok(sc(np.max(np.min($pairG2, 1, false), null, false)) < 0.05,
   "and every planted centre is recovered");
eq(np.to_list(np.bincount(np.astype($gBig.predict($big), "i64"), 8)),
   [500, 500, 500, 500, 500, 500, 500, 500],
   "each component claims exactly its own 500 rows");
// k = 1 is the degenerate case, and it has a CLOSED FORM: one component is the
// data's own mean and covariance, so EM must land on them in a single step.
$g1 = cl.GaussianMixture({"n_components": 1, "max_iter": 20});
$g1.fit($big, null);
close(sc($g1.weights()), 1.0, 1.0e-12, "k = 1 puts all the weight on one component");
ok(maxAbsDiff(np.reshape($g1.means(), [6]), np.mean($big, 0, false)) < 1.0e-12,
   "and its mean IS the data mean -- the closed form, to 1e-12");
$ctrB = np.subtract($big, np.reshape(np.mean($big, 0, false), [6]), null);
$covB = np.add(np.divide(np.matmul(np.transpose($ctrB, null), $ctrB), 4000.0, null),
               np.multiply(np.identity(6), 0.000001, null), null);
ok(maxAbsDiff($g1.covariances()[0], $covB) < 1.0e-12,
   "and its covariance IS the data covariance, reg_covar included");
} catch ($e) { section_threw("tier 4: GaussianMixture at size", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
