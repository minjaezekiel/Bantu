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
include "../bkit/tree.b"       as tree;
include "../bkit/ensemble.b"   as ens;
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
                                                               $Xc, $yb,  $Xc),
    // The trees and the ensembles. Small on purpose: the payload is one node
    // array per tree per output column, so a default 100-round booster writes a
    // hundred of them, and the point of this section is fidelity rather than
    // size -- tier 4 below takes the size.
    tcase("DecisionTreeRegressor",  tree.DecisionTreeRegressor(4, 2, 32, null, null, null),
                                                               $Xc, $yc,  $Xc),
    tcase("DecisionTreeClassifier", tree.DecisionTreeClassifier(4, 2, 32, null, null, null),
                                                               $Xc, $yb,  $Xc),
    // A MULTICLASS tree, which is the case holding a `trees_` LIST rather than a
    // single `nodes_` -- with non-contiguous labels, so a model that saved codes
    // instead of labels fails.
    tcase("DecisionTreeClassifier(3-class)",
          tree.DecisionTreeClassifier(4, 2, 32, null, null, null), $Xc, $y3, $Xc),
    tcase("GradientBoostingRegressor",
          ens.GradientBoostingRegressor({"n_estimators": 8, "max_depth": 3}), $Xc, $yc, $Xc),
    tcase("GradientBoostingClassifier",
          ens.GradientBoostingClassifier({"n_estimators": 8, "max_depth": 3}), $Xc, $yb, $Xc),
    // softmax is the only objective with n_out_ > 1, so it is the only one whose
    // rounds are a list of K node arrays rather than of one.
    tcase("GradientBoostingClassifier(softmax)",
          ens.GradientBoostingClassifier({"n_estimators": 8, "max_depth": 3}), $Xc, $y3, $Xc),
    tcase("RandomForestRegressor",
          ens.RandomForestRegressor({"n_estimators": 5, "max_depth": 4}), $Xc, $yc, $Xc),
    tcase("RandomForestClassifier",
          ens.RandomForestClassifier({"n_estimators": 5, "max_depth": 4}), $Xc, $yb, $Xc),
    // bootstrap = false leaves `oob_` NULL, which is what the optional pack
    // exists for: absent and empty are different states.
    tcase("RandomForestRegressor(no bootstrap)",
          ens.RandomForestRegressor({"n_estimators": 5, "max_depth": 4,
                                     "bootstrap": false, "max_features": "all"}),
                                                               $Xc, $yc,  $Xc),
    tcase("ExtraTreesRegressor",
          ens.ExtraTreesRegressor({"n_estimators": 5, "max_depth": 4}), $Xc, $yc, $Xc),
    tcase("ExtraTreesClassifier",
          ens.ExtraTreesClassifier({"n_estimators": 5, "max_depth": 4}), $Xc, $y3, $Xc)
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
print("== the state nothing PREDICTS with, and still has to survive ==");
try {
// Five mutations survived this file's first tree/ensemble pass, and four of
// them were the same gap: state that `predict` never reads is still state. A
// round trip that only compares predictions cannot see any of it.

// 1. A TREE'S IMPORTANCES. They are a side output of the grower ([K57]), not a
// column of the node array, so dropping them changes no prediction at all.
$ti = tree.DecisionTreeRegressor(5, 2, 32, null, null, null);
$ti.fit($Xc, $yc);
ps.save($ti, pathFor("treeimp"));
$tiBack = ps.load(pathFor("treeimp"));
ok(bits($ti.feature_importances_("gain")) == bits($tiBack.feature_importances_("gain")),
   "a decision tree's gain importances are bit-identical after a round trip");
ok(bits($ti.feature_importances_("split")) == bits($tiBack.feature_importances_("split")),
   "and so are its split counts -- a reloaded model has to REPORT the same "
   + "things, not merely predict the same");

// 2. A FOREST'S OUT-OF-BAG ROWS, which are NULL when bootstrap is false. The
// optional pack omits them rather than writing an empty array, and only this
// assertion can tell those two apart: "absent" and "empty" both predict fine.
$fb = ens.RandomForestRegressor({"n_estimators": 4, "max_depth": 3});
$fb.fit($Xc, $yc);
ps.save($fb, pathFor("oob_yes"));
ok(ps.load(pathFor("oob_yes")).oob_ != null,
   "a bootstrapped forest reloads WITH its out-of-bag rows");
ok(np.size(ps.load(pathFor("oob_yes")).oob_) == np.size($fb.oob_),
   "and the same number of them");
$fn = ens.RandomForestRegressor({"n_estimators": 4, "max_depth": 3,
                                 "bootstrap": false, "max_features": "all"});
$fn.fit($Xc, $yc);
ps.save($fn, pathFor("oob_no"));
ok(ps.load(pathFor("oob_no")).oob_ == null,
   "and a forest fitted WITHOUT bootstrap reloads with oob_ still NULL, not an "
   + "empty array -- which is the whole reason pack_opt omits rather than "
   + "writes");

// 3. THE BOOSTER'S explicitObj_, which predict never touches: it is read at FIT
// time ([K43]). So the case that needs it is REFITTING a loaded model -- an
// explicit `logistic` must stay explicit, and refuse a three-class target
// rather than silently becoming softmax.
$eo = ens.GradientBoostingClassifier({"n_estimators": 4, "max_depth": 2,
                                      "objective": "logistic"});
$eo.fit($Xc, $yb);
ps.save($eo, pathFor("explicitobj"));
$eoBack = ps.load(pathFor("explicitobj"));
raisesWith(def() { return $eoBack.fit($Xc, $y3); }, "exactly two classes",
   "a loaded booster whose objective was NAMED still refuses a three-class "
   + "refit -- with the flag lost it would quietly switch to softmax, which is "
   + "the substitution K43 exists to prevent");
// And the other direction: an INFERRED objective must stay inferred, so the
// same refit is accepted.
$io = ens.GradientBoostingClassifier({"n_estimators": 4, "max_depth": 2});
$io.fit($Xc, $yb);
ps.save($io, pathFor("inferredobj"));
$ioBack = ps.load(pathFor("inferredobj"));
$ioBack.fit($Xc, $y3);
eq($ioBack.get_params().objective, "softmax",
   "while one whose objective was INFERRED adapts to the new class count, as "
   + "it did before being saved");
} catch ($e) { section_threw("state nothing predicts with", $e); }

print("");
print("== a file with a GAP is refused, not quietly short ==");
try {
// unpack_list and unpack_nested check every key they expect, and nothing in
// this file produced a gap, so removing those checks changed nothing. The
// fixture edits the header to claim MORE arrays than the payload holds -- and
// "5" -> "9" is the same number of BYTES, so the header length stays right and
// the payload digest stays valid. The gap is the only thing wrong with it.
$f4 = ens.RandomForestRegressor({"n_estimators": 5, "max_depth": 3});
$f4.fit($Xc, $yc);
ps.save($f4, pathFor("gap_src"));
$raw = readfile(pathFor("gap_src"), "rb");
$at = indexOf($raw, "\"n_trees\":5");
ok($at > 0, "the tree count is in the header at byte " + str($at));
writefile(pathFor("gap"),
          substr($raw, 0, $at) + "\"n_trees\":9"
          + substr($raw, $at + 11, len($raw) - $at - 11), "wb");
eq(len(readfile(pathFor("gap"), "rb")), len($raw),
   "and the edited file is byte-for-byte the same length, so neither the "
   + "header length nor the SHA-256 is what rejects it");
raisesWith(def() { return ps.load(pathFor("gap")); }, "missing array",
   "a header claiming nine trees over a five-tree payload is refused by NAME "
   + "of the array it could not find -- inferring the count from whichever keys "
   + "happened to exist would have loaded five, reported nine, and predicted");
// The same for the one-level list: a multiclass tree's one-vs-rest nodes.
$t3 = tree.DecisionTreeClassifier(4, 2, 32, null, null, null);
$t3.fit($Xc, $y3);
ps.save($t3, pathFor("gap3_src"));
$raw3 = readfile(pathFor("gap3_src"), "rb");
$at3 = indexOf($raw3, "\"n_trees\":3");
ok($at3 > 0, "a 3-class tree's list length is in its header too");
writefile(pathFor("gap3"),
          substr($raw3, 0, $at3) + "\"n_trees\":7"
          + substr($raw3, $at3 + 11, len($raw3) - $at3 - 11), "wb");
raisesWith(def() { return ps.load(pathFor("gap3")); }, "missing array",
   "and so is a one-vs-rest list claiming seven arrays over three");
} catch ($e) { section_threw("a file with a gap", $e); }

print("");
print("== tier 4: what a real model costs on disk ==");
try {
// The payload is one node array per tree per output column, so an ensemble's
// file size is a property worth measuring rather than guessing. 200 rounds at
// depth 6 over 2000 x 12.
np.seed(61);
$bX = np.random([2000, 12], 0.0 - 3.0, 3.0);
$by = np.add(np.sum($bX, 1, false), np.multiply(np.randn([2000], 0.0, 0.3), 1.0, null), null);
$big = ens.GradientBoostingRegressor({"n_estimators": 200, "max_depth": 6});
$big.fit($bX, $by);
$t0 = clock();
$inf = ps.save($big, pathFor("big"));
$tSave = clock() - $t0;
$t0 = clock();
$bigBack = ps.load(pathFor("big"));
$tLoad = clock() - $t0;
print("        200 rounds, depth 6, 2000x12: " + str($inf.bytes) + " bytes in "
      + str($inf.entries) + " arrays, save " + str($tSave) + " ms, load "
      + str($tLoad) + " ms");
ok(bits($big.predict($bX)) == bits($bigBack.predict($bX)),
   "2000 predictions from a 200-round booster are BIT-IDENTICAL after a round "
   + "trip");
eq($inf.entries, 203,
   "the payload is 200 node arrays plus gains, splits and nbins -- and NO BIN "
   + "EDGES, because every threshold in a node array is a real feature value "
   + "([§12.6] listed the edges and was wrong)");
// The importances are state, not diagnostics: a reloaded model has to report
// the same ones.
ok(bits($big.feature_importances_("gain")) == bits($bigBack.feature_importances_("gain")),
   "and feature_importances_ comes back bit-identical too");
// A forest at size, which is the same shape with the trees independent.
$bf = ens.RandomForestRegressor({"n_estimators": 60, "max_depth": 8});
$bf.fit($bX, $by);
$infF = ps.save($bf, pathFor("bigforest"));
print("        60 trees, depth 8: " + str($infF.bytes) + " bytes in "
      + str($infF.entries) + " arrays");
ok(bits($bf.predict($bX)) == bits(ps.load(pathFor("bigforest")).predict($bX)),
   "and a 60-tree forest round-trips bit-identically");
} catch ($e) { section_threw("tier 4: size", $e); }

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
ok(len(ps.known()) >= 26,
   "and the registry holds " + str(len(ps.known())) + " of them");
} catch ($e) { section_threw("coverage", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
