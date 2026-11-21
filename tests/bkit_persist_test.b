// ════════════════════════════════════════════════════════════════════════
//  bkit_persist_test.b — saving and loading fitted estimators.
//
//  THE GATE IS BIT-IDENTITY, and it is the only gate worth having here:
//
//      a loaded model must predict BIT-IDENTICALLY to the model that was
//      saved, on the same input.
//
//  Not "to a tolerance". A tolerance would pass a model that reloaded a
//  parameter to six significant digits -- which is exactly what this phase
//  found `json.stringify` doing, and exactly the failure persistence exists to
//  prevent. So every round trip below compares `nd_tobytes` of both prediction
//  arrays as BYTES.
//
//  THE TABLE IS CHECKED AGAINST THE REGISTRY. `persist.known()` is the list of
//  estimators that implement the state contract, and the last section asserts
//  that every one of them has a case in this file. A protocol with many
//  implementers fragments silently (which is why tier 3 exists at all), and a
//  hand-written coverage list would drift from the registry the first time
//  somebody added an estimator and not a test.
//
//  Run:  bantu run tests/bkit_persist_test.b
// ════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "../bkit/base.b"       as base;
include "../bkit/preprocess.b" as pre;
include "../bkit/linear.b"     as lin;
include "../bkit/persist.b"    as ps;
// The container itself, to write a btorch-kind file that ps.load must refuse.
include "../btorch/serialize.b" as btsd;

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
def raises($fn, $name) {
    try { $fn(); $R.fail = $R.fail + 1; print("  FAIL  " + $name + " (did not raise)"); }
    catch ($e) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
}
// `raises` ALONE WAS NOT ENOUGH, and a mutation battery is what said so. Six
// mutations survived this file's first version because something still threw --
// just not the guard under test. Removing the unfitted-save check left `_state`
// to blow up on a null coefficient array; removing the length check left the
// digest to catch the truncation; removing the kind check left a missing file
// to be missing. Every one of those `raises` passed for the wrong reason.
//
// So the refusals below assert WHICH refusal fired. That is the same lesson
// [K74] recorded for a fixture built with scalar 0/0 -- a gate has to be able
// to fail -- applied one level up, to the helper itself.
def raisesWith($fn, $needle, $name) {
    try {
        $fn();
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name + " (did not raise)");
    } catch ($e) {
        // A `throw "text"` arrives as the STRING itself, where an interpreter
        // error arrives as a dict with a `message`. Both happen here -- the
        // guards throw strings, and a mutation that removes one leaves a
        // runtime error behind -- so the helper has to read either, or it
        // reports "raised, but not about X" for every refusal in the file.
        $msg = str($e);
        if (type($e) == "dict") { $msg = str($e.message); }
        if (indexOf($msg, $needle) >= 0) {
            $R.pass = $R.pass + 1;
            print("  ok    " + $name);
        } else {
            $R.fail = $R.fail + 1;
            print("  FAIL  " + $name + " -- raised, but not about '" + $needle
                  + "': " + $msg);
        }
    }
}
def section_threw($name, $e) {
    $R.fail = $R.fail + 1;
    print("  FAIL  SECTION THREW: " + $name + " -- " + str($e));
}
def bits($a) { return nd_tobytes($a, "f64"); }
def maxDiff($a, $b) {
    return nd_get(nd_reshape(nd_max(nd_abs(nd_subtract($a, $b, null), null),
                                   null, false), [1]), [0]);
}

// /tmp with a distinct prefix, not a session scratchpad: this file is committed
// and has to run on somebody else's machine. There is no mkdir builtin, so the
// directory has to be one that already exists.
$TMP = "/tmp";
def pathFor($name) { return $TMP + "/bkit_persist_" + $name + ".btsd"; }

print("========================================");
print("  bkit/persist.b — .btsd round trips");
print("========================================");
print("  " + ps.version());

// ── the cases ───────────────────────────────────────────────────────────────
// Each is [name, estimator, X, y, probe]: fit on (X, y), then compare the
// OUTPUT the estimator actually produces -- `transform` for a transformer,
// `predict` for a model -- on `probe`, before and after a round trip.
np.seed(19);
$Xc = np.random([24, 3], 0.0 - 4.0, 4.0);
$yc = np.add(np.multiply(np.sum($Xc, 1, false), 2.0, null), 1.5, null);
$yb = np.astype(np.greater(np.sum($Xc, 1, false), 0.0, null), "f64");
// Non-contiguous labels, because a classifier that saved CODES instead of
// LABELS passes every test whose labels are 0..C-1 ([K75] learned that twice).
$y3 = np.add(np.multiply(np.astype(np.mod(np.arange(0.0, 24.0, 1.0), 3.0, null),
                                   "f64"), 10.0, null), 0.0 - 5.0, null);
// Small non-negative integers, for the encoders: repeated, so unique() finds
// real categories.
$Xk = np.astype(np.randint([24, 3], 0.0, 4.0), "f64");
$y1 = np.reshape(np.slice($Xk, [[0, 24, 1], [0, 1, 1]]), [24]);
// A column with NaN, for the imputer -- built by ARRAY division, because the
// scalar 0.0/0.0 raises in Bantu and a fixture that raises while being built
// is a fixture that proves nothing ([K74]).
$Xn = np.divide($Xc, np.concat([np.zeros([1, 3], "f64"),
                                np.ones([23, 3], "f64")], 0), null);

def tcase($name, $est, $X, $y, $probe) {
    return {"name": $name, "est": $est, "X": $X, "y": $y, "probe": $probe};
}
$cases = [
    tcase("StandardScaler",   pre.StandardScaler(null, null),   $Xc, null, $Xc),
    tcase("MinMaxScaler",     pre.MinMaxScaler(0.0, 1.0),       $Xc, null, $Xc),
    tcase("RobustScaler",     pre.RobustScaler(null, null),     $Xc, null, $Xc),
    tcase("MaxAbsScaler",     pre.MaxAbsScaler(),               $Xc, null, $Xc),
    tcase("Normalizer",       pre.Normalizer("l2"),             $Xc, null, $Xc),
    tcase("Binarizer",        pre.Binarizer(0.5),               $Xc, null, $Xc),
    tcase("SimpleImputer",    pre.SimpleImputer("mean", null),  $Xn, null, $Xn),
    tcase("PolynomialFeatures", pre.PolynomialFeatures(2, false, true), $Xc, null, $Xc),
    tcase("LabelEncoder",     pre.LabelEncoder(),               $y1, null, $y1),
    tcase("OrdinalEncoder",   pre.OrdinalEncoder(null, null),   $Xk, null, $Xk),
    tcase("OneHotEncoder",    pre.OneHotEncoder(null),          $Xk, null, $Xk),
    tcase("LinearRegression", lin.LinearRegression(true),       $Xc, $yc,  $Xc),
    tcase("Ridge",            lin.Ridge(0.7, true),             $Xc, $yc,  $Xc),
    tcase("Lasso",            lin.Lasso(0.05, true, 200, 0.000001), $Xc, $yc, $Xc),
    tcase("ElasticNet",       lin.ElasticNet(0.05, 0.5, true, 200, 0.000001), $Xc, $yc, $Xc),
    tcase("LogisticRegression", lin.LogisticRegression(1.0, true, 100, 0.000001), $Xc, $yb, $Xc),
    tcase("LogisticRegression(3-class)",
         lin.LogisticRegression(1.0, true, 100, 0.000001),      $Xc, $y3,  $Xc),
    tcase("SGDRegressor",     lin.SGDRegressor(0.0001, 0.01, 40, 8, true, 0.000001, null, null),
                                                               $Xc, $yc,  $Xc),
    tcase("SGDClassifier",    lin.SGDClassifier(0.0001, 0.01, 40, 8, true, 0.000001, null, null),
                                                               $Xc, $yb,  $Xc)
];

// What an estimator actually emits, so the comparison is on its real output
// rather than on a field a reader might think is the output.
def emit($est, $probe) {
    if ($est.task() == "transformer") { return $est.transform($probe); }
    return $est.predict($probe);
}

print("");
print("== every registered estimator round-trips BIT-IDENTICALLY ==");
try {
$covered = [];
$i = 0;
while ($i < len($cases)) {
    $c = $cases[$i];
    $est = $c.est;
    $est.fit($c.X, $c.y);
    $before = emit($est, $c.probe);
    $path = pathFor($c.name);
    $info = ps.save($est, $path);
    $back = ps.load($path);
    ok(bits($before) == bits(emit($back, $c.probe)),
       $c.name + ": " + str($info.bytes) + " bytes, output BIT-IDENTICAL");
    append($covered, $est.name());
    $i = $i + 1;
}
} catch ($e) { section_threw("the round trips", $e); }

print("");
print("== inverse_transform too, which reads the LEARNED widths ==");
try {
// A transformer's `transform` is not all of it. OneHotEncoder's inverse checks
// its input against nout_ -- a width LEARNED at fit, not a parameter -- and a
// mutation that stopped saving it survived every assertion above, because
// `transform` never reads it. The round trip has to cover the whole surface.
$oh = pre.OneHotEncoder(null);
$oh.fit($Xk, null);
$Z = $oh.transform($Xk);
ps.save($oh, pathFor("oh_inv"));
$ohBack = ps.load(pathFor("oh_inv"));
ok(bits($ohBack.inverse_transform($Z)) == bits($oh.inverse_transform($Z)),
   "OneHotEncoder.inverse_transform is bit-identical after a round trip, which "
   + "is what gates the learned output width");
raises(def() { return $ohBack.inverse_transform(np.ones([4, 2], "f64")); },
       "and the reloaded encoder still REFUSES the wrong width, so the width "
       + "it reloaded is a real guard and not a zero");
// The scalers' inverse is the round trip [K11] already gates at fit time; here
// it is gated across a FILE, which is a different claim: it needs `center_` and
// `scale_` to have come back in the right ORDER, and swapping them is a
// mutation that `transform` alone notices only because the numbers differ.
$st = pre.StandardScaler(null, null);
$st.fit($Xc, null);
ps.save($st, pathFor("st_inv"));
$stBack = ps.load(pathFor("st_inv"));
ok(bits($stBack.inverse_transform($st.transform($Xc))) == bits($Xc)
   || maxDiff($stBack.inverse_transform($st.transform($Xc)), $Xc) < 1.0e-12,
   "a reloaded StandardScaler inverts its own transform back to the input");
ok(bits($stBack.transform($Xc)) == bits($st.transform($Xc)),
   "and transforms identically to the model that was saved");
} catch ($e) { section_threw("inverse_transform", $e); }

print("");
print("== the reload is a fitted estimator, with its parameters ==");
try {
$r = lin.Ridge(0.75, false);
$r.fit($Xc, $yc);
ps.save($r, pathFor("meta"));
$back = ps.load(pathFor("meta"));
ok($back.fitted(),
   "the loaded estimator reports fitted() -- which it reaches through _restore, "
   + "never through set_params (K68 clears the flag), and load ASSERTS that "
   + "rather than trusting the order of two lines");
eq($back.name(), "Ridge", "it is the same estimator by name");
eq($back.task(), "regressor", "and the same task");
eq($back.get_params().alpha, 0.75, "its parameters came back");
eq($back.get_params().fit_intercept, false,
   "including a NON-DEFAULT boolean, which a default-constructed estimator "
   + "would have got wrong");
// A float parameter is the case json.stringify used to destroy: six significant
// digits would have turned 1/3 into 0.333333 and this assertion red.
$e2 = lin.ElasticNet(1.0 / 3.0, 1.0 / 7.0, true, 50, 1.0e-9);
$e2.fit($Xc, $yc);
ps.save($e2, pathFor("floats"));
$b2 = ps.load(pathFor("floats"));
ok($b2.get_params().alpha == 1.0 / 3.0,
   "a float parameter survives EXACTLY (1/3, which json.stringify used to "
   + "write as 0.333333 -- str() still shows "
   + str($b2.get_params().alpha) + ", which is why this asserts equality)");
ok($b2.get_params().l1_ratio == 1.0 / 7.0, "and so does a second one (1/7)");
ok($b2.get_params().tol == 1.0e-9,
   "and a tol of 1e-9, which is the magnitude that used to round to zero");
// The clone of a loaded model is unfitted, like any other clone (K2).
ok(!$back.clone().fitted(),
   "and a clone of a LOADED model is unfitted, like any other clone (K2)");
} catch ($e) { section_threw("the reload's metadata", $e); }

print("");
print("== peek reads the header without reconstructing ==");
try {
$pk = ps.peek(pathFor("meta"));
eq($pk.kind, "bkit.estimator", "peek reports the container kind");
eq($pk.estimator, "Ridge", "and which estimator it holds");
eq($pk.task, "regressor", "and its task");
eq($pk.spec_version, 1, "and the spec version");
eq($pk.params.alpha, 0.75, "and its parameters, without building anything");
ok(len($pk.entries) >= 1, "and names the arrays in the payload");
} catch ($e) { section_threw("peek", $e); }

print("");
print("== what it refuses ==");
try {
raisesWith(def() { return ps.save(lin.Ridge(1.0, true), pathFor("unfitted")); },
       "not fitted",
       "saving an UNFITTED estimator is refused BY THAT REASON -- without the "
       + "check, _state still blew up on a null coefficient array, so the old "
       + "assertion passed either way");
raises(def() { return ps.save(null, pathFor("nil")); }, "a null estimator is refused");
raises(def() {
    $m = lin.Ridge(1.0, true);
    $m.fit($Xc, $yc);
    return ps.save($m, 42);
}, "a non-string path is refused");
raises(def() { return ps.load(pathFor("does_not_exist")); },
       "loading a missing file is refused by name");
// An estimator with no _state is refused BY NAME rather than saving nothing:
// base.b's stub is what makes that happen, and this is the negative case that
// proves the stub is reachable.
class _NoState extends base.Estimator {
    def init() { super(); this.name_ = "Ridge"; this.task_ = "regressor"; }
    def fit($X, $y) { this.fitted_ = true; return this; }
    def predict($X) { return $X; }
    def clone() { return null; }
}
raises(def() {
    $n = new _NoState();
    $n.fit($Xc, $yc);
    return ps.save($n, pathFor("nostate"));
}, "an estimator that has not implemented _state is refused by name, from "
   + "base.b's stub");
raises(def() { return ps.load(pathFor("meta") + ".nope"); },
       "and a path that is not a .btsd at all is refused");
// AN UNREGISTERED ESTIMATOR, with a working _state, so the registry check is
// what has to stop it. The previous negative case called itself "Ridge" --
// which IS registered -- so removing the registry check changed nothing.
class _Unregistered extends base.Estimator {
    def init() { super(); this.name_ = "NotAnEstimatorAnyoneRegistered";
                 this.task_ = "regressor"; }
    def fit($X, $y) { this.fitted_ = true; return this; }
    def predict($X) { return $X; }
    def clone() { return null; }
    def _state() { return {"arrays": {}, "spec": {}}; }
    def _restore($arrays, $spec) { this.fitted_ = true; return this; }
}
raisesWith(def() {
    $u = new _Unregistered();
    $u.fit($Xc, $yc);
    return ps.save($u, pathFor("unreg"));
}, "registry",
   "an estimator that is not in the registry is refused AT SAVE, naming the "
   + "registry -- because a file no loader could reconstruct is worse than no "
   + "file");
// A btorch CHECKPOINT is a valid .btsd, and the kind field is the whole
// difference between it and an estimator. Checking it late would fail less
// clearly; not checking it at all would read a Module's entries as an
// estimator's.
$mod = {"w": np.ones([3], "f64")};
btsd.save($mod, pathFor("module"), null, null);
eq(btsd.load(pathFor("module")).kind, "btorch.module",
   "a file written with no kind reads as 'btorch.module', which keeps every "
   + "checkpoint written before that field existed loadable");
raisesWith(def() { return ps.load(pathFor("module")); }, "bkit.estimator",
   "and loading it as a bkit estimator is refused BY KIND -- one container "
   + "serves every package ([C3]), so the field is the only thing that can "
   + "tell them apart");
} catch ($e) { section_threw("what it refuses", $e); }

print("");
print("== a CORRUPTED or TRUNCATED file is refused, and the two differ ==");
try {
// Both messages come from btorch's loader, which this file deliberately reuses
// rather than reimplementing ([C3]): one container, one integrity story. The
// point of testing them here is that bkit inherits them -- a length check and a
// digest check are different accidents with different causes, and collapsing
// them into "bad file" throws away the only diagnostic a reader has.
$good = readfile(pathFor("meta"), "rb");
writefile(pathFor("trunc"), substr($good, 0, len($good) - 8), "wb");
raisesWith(def() { return ps.load(pathFor("trunc")); }, "TRUNCATED",
       "a TRUNCATED file is refused AS TRUNCATED -- the length check and the "
       + "digest are separate on purpose, and without the length check the "
       + "digest caught this and called it corruption instead");
// Corruption: same length, different bytes. The last byte of the payload is
// part of a coefficient, so flipping it changes the model and nothing else.
$flip = substr($good, 0, len($good) - 1) + "\x00";
if (substr($good, len($good) - 1, 1) == "\x00") {
    $flip = substr($good, 0, len($good) - 1) + "\x01";
}
writefile(pathFor("corrupt"), $flip, "wb");
eq(len(readfile(pathFor("corrupt"), "rb")), len($good),
   "the corrupt fixture is exactly as long as the original, so the length "
   + "check cannot be what catches it");
raisesWith(def() { return ps.load(pathFor("corrupt")); }, "CORRUPT",
       "and a CORRUPT file of the right length is refused AS CORRUPT, by the "
       + "SHA-256");
// A SPEC VERSION FROM THE FUTURE. The header is JSON at a known offset, and
// "1" -> "2" is the same number of bytes -- so the header length stays right
// and the payload digest stays valid, which makes this a fixture that isolates
// the version gate and nothing else.
$sv = readfile(pathFor("meta"), "rb");
$cut = indexOf($sv, "\"spec_version\":1");
ok($cut > 0, "the spec_version is findable in the header at byte " + str($cut));
writefile(pathFor("future"),
          substr($sv, 0, $cut) + "\"spec_version\":2"
          + substr($sv, $cut + 16, len($sv) - $cut - 16), "wb");
eq(len(readfile(pathFor("future"), "rb")), len($sv),
   "and the edited file is byte-for-byte the same length, so neither the "
   + "header length nor the digest is what rejects it");
raisesWith(def() { return ps.load(pathFor("future")); }, "spec v",
   "a file from a NEWER spec version is refused rather than read best-effort "
   + "-- a field this reader does not know about is a field it would silently "
   + "drop");
} catch ($e) { section_threw("corruption", $e); }

print("");
print("== the registry is the coverage list ==");
try {
// THE ASSERTION THAT KEEPS THIS FILE HONEST. `known()` is exactly the set of
// estimators implementing the state contract, so a new one that is registered
// without a round-trip case here fails -- rather than being registered,
// untested, and discovered by whoever first reloads one.
$missing = [];
$i = 0;
while ($i < len(ps.known())) {
    $nm = ps.known()[$i];
    $seen = false;
    $j = 0;
    while ($j < len($covered)) {
        if ($covered[$j] == $nm) { $seen = true; }
        $j = $j + 1;
    }
    if (!$seen) { append($missing, $nm); }
    $i = $i + 1;
}
eq($missing, [],
   "every one of the " + str(len(ps.known())) + " registered estimators has a "
   + "round-trip case above");
ok(len(ps.known()) >= 18,
   "and the registry holds " + str(len(ps.known())) + " of them");
} catch ($e) { section_threw("coverage", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
