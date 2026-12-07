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
include "../bkit/decompose.b"  as dec;
include "../bkit/cluster.b"    as cl;
include "../bkit/neighbors.b"  as nbr;
include "../bkit/compose.b"    as comp;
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
          ens.ExtraTreesClassifier({"n_estimators": 5, "max_depth": 4}), $Xc, $y3, $Xc),
    // decompose.b. PCA(0.9) is the case §10.3 is about: the request is a
    // FRACTION and the resolved count is a fit-time quantity, so both have to
    // survive separately.
    tcase("PCA",              dec.PCA(2),        $Xc, null, $Xc),
    tcase("PCA(variance target)", dec.PCA(0.9),  $Xc, null, $Xc),
    tcase("PCA(all)",         dec.PCA(null),     $Xc, null, $Xc),
    tcase("TruncatedSVD",     dec.TruncatedSVD(2), $Xc, null, $Xc),
    // cluster.b. KMeans predicts; GaussianMixture predicts; DBSCAN does NOT --
    // it is handled in its own section below, because `predict` refuses by name
    // and the generic case here would be asserting on a refusal.
    tcase("KMeans",           cl.KMeans({"n_clusters": 3, "n_init": 2}), $Xc, null, $Xc),
    tcase("GaussianMixture",  cl.GaussianMixture({"n_components": 2, "max_iter": 20}),
                                                               $Xc, null, $Xc),
    tcase("GaussianMixture(3)", cl.GaussianMixture({"n_components": 3, "max_iter": 20}),
                                                               $Xc, null, $Xc),
    // neighbors.b. kNN's payload is the TRAINING DATA, which tier 4 measures.
    tcase("KNeighborsClassifier",
          nbr.KNeighborsClassifier({"n_neighbors": 3}),         $Xc, $yb,  $Xc),
    tcase("KNeighborsClassifier(3-class, distance)",
          nbr.KNeighborsClassifier({"n_neighbors": 3, "weights": "distance"}),
                                                               $Xc, $y3,  $Xc),
    tcase("KNeighborsRegressor",
          nbr.KNeighborsRegressor({"n_neighbors": 4}),          $Xc, $yc,  $Xc),
    tcase("GaussianNB",       nbr.GaussianNB(null),             $Xc, $y3,  $Xc),
    tcase("MultinomialNB",    nbr.MultinomialNB(null),          $Xk, $y3,  $Xk),
    tcase("BernoulliNB",      nbr.BernoulliNB({"binarize": 1.5}), $Xk, $y3, $Xk),
    tcase("LinearSVC",        nbr.LinearSVC({"C": 1.0}),        $Xc, $yb,  $Xc),
    // One-vs-rest, which is the mode where `intercept_` is an ARRAY rather than
    // a scalar -- a reloaded model whose accessor changed type is not the same
    // model.
    tcase("LinearSVC(3-class)", nbr.LinearSVC({"C": 0.5}),      $Xc, $y3,  $Xc),
    // The COMPOSITES. They go in the same table because `emit` dispatches on
    // task, and a Pipeline's task is its last step's -- so a pipeline ending in
    // a regressor is compared through `predict` and a ColumnTransformer through
    // `transform`, with no special case here.
    tcase("Pipeline",         base.Pipeline([["sc", pre.StandardScaler(null, null)],
                                             ["ridge", lin.Ridge(0.5, true)]]),
                                                               $Xc, $yc,  $Xc),
    tcase("Pipeline(classifier)",
          base.Pipeline([["sc", pre.StandardScaler(null, null)],
                         ["lr", lin.LogisticRegression(1.0, true, 100, 0.000001)]]),
                                                               $Xc, $yb,  $Xc),
    tcase("ColumnTransformer",
          comp.ColumnTransformer([["a", pre.StandardScaler(null, null), [0, 1]],
                                  ["b", pre.Binarizer(0.0), [2]]], "drop"),
                                                               $Xc, null, $Xc),
    tcase("ColumnTransformer(passthrough)",
          comp.ColumnTransformer([["a", pre.StandardScaler(null, null), [0]]],
                                 "passthrough"),               $Xc, null, $Xc)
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
print("== the composites: nesting, and every accessor ==");
try {
// A composite's state IS its children's ([§12.7]), so the recursion is the
// thing under test -- and a composite has far more surface than `transform`
// touches, which is [K80]'s standing rule arriving where it matters most.

// 1. NESTING, two levels: a Pipeline whose first step is a ColumnTransformer.
// This is the shape that broke the first implementation, because the column
// selectors were written at the top level only and a CHILD had none.
$nest = base.Pipeline([["ct", comp.ColumnTransformer(
                                [["a", pre.StandardScaler(null, null), [0, 1]],
                                 ["b", pre.Binarizer(0.0), [2]]], "passthrough")],
                       ["lr", lin.LinearRegression(true)]]);
$nest.fit($Xc, $yc);
ps.save($nest, pathFor("nest"));
$nb = ps.load(pathFor("nest"));
ok(bits($nest.predict($Xc)) == bits($nb.predict($Xc)),
   "a Pipeline over a ColumnTransformer predicts bit-identically");
eq($nb.get_step("ct").output_ranges(), $nest.get_step("ct").output_ranges(),
   "and the INNER transformer's output ranges survive -- learned widths, two "
   + "levels down");
eq($nb.get_step("ct").n_features_out(), $nest.get_step("ct").n_features_out(),
   "with its output width");

// 2. A PIPELINE OF PIPELINES, which works by construction rather than by a
// special case -- the collector recurses through the same function.
$deep = base.Pipeline([["inner", base.Pipeline([["sc", pre.StandardScaler(null, null)]])],
                       ["r", lin.Ridge(0.2, true)]]);
$deep.fit($Xc, $yc);
ps.save($deep, pathFor("deep"));
$db2 = ps.load(pathFor("deep"));
ok(bits($deep.predict($Xc)) == bits($db2.predict($Xc)),
   "a Pipeline of Pipelines predicts bit-identically -- nesting is depth, not "
   + "a case");
eq($db2.get_step("inner")._step_names(), ["sc"],
   "and the inner pipeline's own step list came back");

// 3. EVERY ACCESSOR of a reloaded Pipeline.
$pl = base.Pipeline([["sc", pre.StandardScaler(null, null)],
                     ["ridge", lin.Ridge(0.75, true)]]);
$pl.fit($Xc, $yc);
ps.save($pl, pathFor("pl_acc"));
$plBack = ps.load(pathFor("pl_acc"));
eq($plBack._step_names(), ["sc", "ridge"],
   "the step names come back, in order");
eq($plBack.task(), "regressor",
   "and the task follows the LAST step, as it does at construction -- so "
   + "score() keeps doing the right thing");
eq($plBack.get_params().n_steps, 2, "n_steps reports 2");
// THE ONE A GRID SEARCH DEPENDS ON: step__param addressing still reaches the
// reloaded children ([§2]).
eq($plBack.get_params()["ridge__alpha"], 0.75,
   "and step__param addressing still reaches into the reloaded children, which "
   + "is what makes a GridSearchCV over a loaded pipeline possible");
ok($plBack.get_step("ridge").fitted(),
   "each reloaded child reports fitted() -- the children's parameters are "
   + "replayed during their OWN rebuild, which is why a composite's addressed "
   + "keys are not replayed again: doing so calls set_params on the child and "
   + "K68 clears exactly the flag that was just set");
// A classifier-ending pipeline scores, which exercises task dispatch after a
// reload rather than at construction.
$pc = base.Pipeline([["sc", pre.StandardScaler(null, null)],
                     ["lr", lin.LogisticRegression(1.0, true, 100, 0.000001)]]);
$pc.fit($Xc, $yb);
ps.save($pc, pathFor("pl_clf"));
$pcBack = ps.load(pathFor("pl_clf"));
eq($pcBack.task(), "classifier", "a classifier-ending pipeline reloads as one");
close($pcBack.score($Xc, $yb), $pc.score($Xc, $yb), 1.0e-15,
      "and scores identically, through the protocol's own accuracy path");

// 4. EVERY ACCESSOR of a reloaded ColumnTransformer, whose state is all
// learned: resolved indices, widths, passthrough indices, input width.
$ctf = comp.ColumnTransformer([["a", pre.StandardScaler(null, null), [0, 2]],
                               ["b", pre.Binarizer(0.5), [1]]], "passthrough");
$ctf.fit($Xc, null);
ps.save($ctf, pathFor("ct_acc"));
$ctBack = ps.load(pathFor("ct_acc"));
ok(bits($ctBack.transform($Xc)) == bits($ctf.transform($Xc)),
   "a reloaded ColumnTransformer transforms bit-identically");
eq($ctBack.output_ranges(), $ctf.output_ranges(),
   "its output_ranges -- a published API over LEARNED widths ([§7.2]) -- comes "
   + "back unchanged");
eq($ctBack.n_features_out(), $ctf.n_features_out(), "and its output width");
eq($ctBack.get_params().remainder, "passthrough",
   "and `remainder`, which is its own parameter rather than a child's");
raises(def() { return $ctBack.transform(np.random([4, 9], 0.0, 1.0)); },
       "and it still refuses the wrong input width, so the input column count "
       + "it reloaded is a real guard and not a zero");
} catch ($e) { section_threw("the composites", $e); }

print("");
print("== composites: what they refuse ==");
try {
raises(def() {
    return ps.save(base.Pipeline([["sc", pre.StandardScaler(null, null)]]),
                   pathFor("pl_unfit"));
}, "an unfitted Pipeline is refused");
// A composite whose CHILD is not in the registry cannot be reconstructed, and
// the refusal has to name the child rather than the pipeline -- the collector
// recurses, so its error message carries the path.
class _Alien extends base.Estimator {
    def init() { super(); this.name_ = "AlienTransformer"; this.task_ = "transformer"; }
    def fit($X, $y) { this.fitted_ = true; return this; }
    def transform($X) { return $X; }
    def clone() { return null; }
    def _state() { return {"arrays": {}, "spec": {}}; }
    def _restore($arrays, $spec) { this.fitted_ = true; return this; }
}
// A HALF-FITTED PIPELINE, which is reachable through the public API and was
// not gated: `set_params` on one step clears THAT STEP's fitted_ ([K68]) and
// nothing propagates to the pipeline, so the composite still reports fitted
// while one of its children does not. Saving it would write a file with a hole.
$half = base.Pipeline([["sc", pre.StandardScaler(null, null)],
                       ["r", lin.Ridge(1.0, true)]]);
$half.fit($Xc, $yc);
$half.get_step("sc").set_params({"with_mean": false});
ok($half.fitted() && !$half.get_step("sc").fitted(),
   "a pipeline can report fitted() while one of its steps does not -- "
   + "set_params on a step clears only that step");
raisesWith(def() { return ps.save($half, pathFor("pl_half")); }, "not fitted",
   "and saving it is refused, by the recursive check rather than the top-level "
   + "one -- which is what made the duplicate copy of that check dead code");
raisesWith(def() {
    $bad = base.Pipeline([["x", new _Alien()], ["r", lin.Ridge(1.0, true)]]);
    $bad.fit($Xc, $yc);
    return ps.save($bad, pathFor("pl_alien"));
}, "AlienTransformer",
   "a Pipeline whose CHILD is not registered is refused by the child's name -- "
   + "the collector recurses, so the message carries the path to it rather "
   + "than blaming the composite");
} catch ($e) { section_threw("composites: refusals", $e); }

print("");
print("== DBSCAN, which has no prediction to compare ==");
try {
// DBSCAN builds NO MODEL to apply to new data -- `predict` refuses by name
// ([§11.5]) -- so it is the one estimator whose round trip cannot be gated on a
// prediction. Its entire state is what it reported, which makes every accessor
// the gate.
$dX = np.concat([np.add(np.random([20, 2], 0.0 - 0.2, 0.2), nd([0.0, 0.0], "f64"), null),
                 np.add(np.random([20, 2], 0.0 - 0.2, 0.2), nd([4.0, 0.0], "f64"), null),
                 nd([[9.0, 9.0]], "f64")], 0);
$db = cl.DBSCAN({"eps": 0.35, "min_samples": 4});
$db.fit($dX, null);
ok($db.n_clusters() == 2 && $db.n_noise() == 1,
   "the fixture really has two clusters and one noise point, so the assertions "
   + "below are about values that vary");
ps.save($db, pathFor("dbscan"));
$dbBack = ps.load(pathFor("dbscan"));
ok(bits(np.astype($dbBack.labels(), "f64")) == bits(np.astype($db.labels(), "f64")),
   "the labelling is bit-identical after a round trip");
ok(bits(np.astype($dbBack.core_mask(), "f64"))
   == bits(np.astype($db.core_mask(), "f64")),
   "and so is the core mask -- a BOOLEAN array, which the payload codec writes "
   + "as u8, so it is stored as f64 and compared back rather than trusted "
   + "through a dtype the codec treats specially");
eq($dbBack.n_clusters(), $db.n_clusters(), "the cluster count comes back");
eq($dbBack.n_noise(), $db.n_noise(), "and the noise count");
raises(def() { return $dbBack.predict($dX); },
       "and the reloaded DBSCAN still REFUSES predict, as the original does -- "
       + "persistence does not quietly give it a capability it never had");
// Counted toward the coverage assertion from here, because the generic table
// above cannot hold an estimator with no prediction to compare.
append($covered, "DBSCAN");
} catch ($e) { section_threw("DBSCAN", $e); }

print("");
print("== PCA: the REQUEST and the RESOLUTION are different numbers ==");
try {
// §10.3: `n_components` may be a fraction meaning "enough for this much
// variance", which cannot be resolved before seeing the data. So the request
// lives in the parameter dict and the resolution in the spec, and a reloaded
// model must report BOTH as it did -- re-deriving the resolution is impossible,
// since the data is gone.
// The fixture needs LOW-RANK structure, or there is nothing for a variance
// target to economise on: PCA(0.9) over uniform random columns resolves to all
// three of them, and the assertion below would be asserting 3 < 3. The third
// column here is the first plus a whisker, so two components carry almost
// everything.
$Xp = np.concat([np.slice($Xc, [[0, 24, 1], [0, 2, 1]]),
                 np.add(np.slice($Xc, [[0, 24, 1], [0, 1, 1]]),
                        np.multiply(np.slice($Xc, [[0, 24, 1], [2, 3, 1]]),
                                    0.01, null), null)], 1);
$pv = dec.PCA(0.9);
$pv.fit($Xp, null);
ok($pv.n_components() < 3,
   "PCA(0.9) resolved to " + str($pv.n_components()) + " of 3 components, so "
   + "the request and the resolution really do differ here");
ps.save($pv, pathFor("pca09"));
$pvBack = ps.load(pathFor("pca09"));
eq($pvBack.get_params().n_components, 0.9,
   "the REQUEST comes back as the fraction that was asked for");
eq($pvBack.n_components(), $pv.n_components(),
   "and the RESOLVED count comes back as what the fit decided");
ok(bits($pvBack.transform($Xp)) == bits($pv.transform($Xp)),
   "with a bit-identical transform");
ok(bits($pvBack.explained_variance_ratio()) == bits($pv.explained_variance_ratio()),
   "and bit-identical explained-variance ratios, which transform never reads "
   + "([K79])");
} catch ($e) { section_threw("PCA's resolved count", $e); }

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
print("== part 3's reported state, which predictions cannot see ==");
try {
// Seven mutations survived part 3's first pass and every one was [K79] again:
// state that `predict` never reads. The batteries keep finding the same gap
// because a round trip that compares predictions is cheap to write and blind to
// most of an estimator.

// 1. THE WORST OF THEM. PCA's `mean_` is what makes it centre, and
// `_DecompBase.transform` skips centring when it is null -- because that is how
// TruncatedSVD works ([§10.4]). So a reloaded PCA that lost its mean SILENTLY
// BECOMES A TruncatedSVD: no error, no NaN, a plausible transform of the wrong
// thing. The generic table above could not see it, because both PCA cases there
// compare a reloaded PCA against... itself.
$pc = dec.PCA(2);
$pc.fit($Xc, null);
ps.save($pc, pathFor("pca_mean"));
$pcBack = ps.load(pathFor("pca_mean"));
ok($pcBack.mean() != null,
   "a reloaded PCA still HAS a centring mean -- without it `transform` quietly "
   + "stops centring and the model is a TruncatedSVD wearing PCA's name");
ok(bits($pcBack.mean()) == bits($pc.mean()), "and it is bit-identical");
// The §10.4 gate, across a file: on UNCENTRED data the two must disagree, so a
// reloaded PCA agreeing with a TruncatedSVD is the symptom.
$tsv = dec.TruncatedSVD(2);
$tsv.fit($Xc, null);
$off = np.add($Xc, nd([20.0, 20.0, 20.0], "f64"), null);
ok(maxDiff($pcBack.transform($off), $tsv.transform($off)) > 1.0,
   "and on uncentred data it still disagrees with a TruncatedSVD by "
   + str(maxDiff($pcBack.transform($off), $tsv.transform($off)))
   + " -- which is what says the centring survived, rather than that the "
   + "transform merely ran");
// TruncatedSVD's mean stays null, which is the other half of the same claim.
ok(ps.load(pathFor("TruncatedSVD")).mean() == null,
   "while a reloaded TruncatedSVD's mean is still NULL, not a zero vector");

// 2. KMeans' inertia and labelling are the fit's report, not the model --
// `predict` needs only the centres.
$km = cl.KMeans({"n_clusters": 3, "n_init": 2});
$km.fit($Xc, null);
ps.save($km, pathFor("km_report"));
$kmBack = ps.load(pathFor("km_report"));
ok($km.inertia() > 0.0, "the fixture's inertia is " + str($km.inertia())
                        + ", so the assertion below is about a real number");
eq($kmBack.inertia(), $km.inertia(), "a reloaded KMeans reports the same inertia");
eq($kmBack.n_iter(), $km.n_iter(), "and the same iteration count");
ok(bits(np.astype($kmBack.labels(), "f64")) == bits(np.astype($km.labels(), "f64")),
   "and the same labelling, bit for bit");

// 3. GaussianMixture's lower bound, iteration count and convergence flag.
$gm = cl.GaussianMixture({"n_components": 2, "max_iter": 30});
$gm.fit($Xc, null);
ps.save($gm, pathFor("gm_report"));
$gmBack = ps.load(pathFor("gm_report"));
eq($gmBack.lower_bound(), $gm.lower_bound(),
   "a reloaded GaussianMixture reports the same lower bound ("
   + str($gm.lower_bound()) + ")");
eq($gmBack.n_iter(), $gm.n_iter(), "the same iteration count");
eq($gmBack.converged(), $gm.converged(), "and the same convergence flag");

// 4. NAIVE BAYES' PRIOR, which `predict` cannot see because an equal prior
// shifts every class by the same amount and the argmax does not move. The gate
// has to be the POSTERIOR, and the fixture has to have UNEQUAL priors.
$uy = np.concat([np.zeros([16], "f64"), np.ones([6], "f64"),
                 np.full([2], 2.0, "f64")], 0);
$nb = nbr.GaussianNB(null);
$nb.fit($Xc, $uy);
ok(maxDiff($nb.class_prior(), np.full([3], 1.0 / 3.0, "f64")) > 0.1,
   "the fixture's priors are " + str(np.to_list($nb.class_prior()))
   + " -- unequal, so losing them can change an answer");
ps.save($nb, pathFor("nb_prior"));
$nbBack = ps.load(pathFor("nb_prior"));
ok(bits($nbBack.joint_log_likelihood($Xc)) == bits($nb.joint_log_likelihood($Xc)),
   "the joint log likelihood is bit-identical after a round trip -- which is "
   + "the quantity the prior enters, where `predict` only sees its argmax");
ok(bits($nbBack.predict_proba($Xc)) == bits($nb.predict_proba($Xc)),
   "and so are the posteriors");
ok(bits($nbBack.class_prior()) == bits($nb.class_prior()), "and the prior itself");
// GaussianNB's epsilon is var_smoothing x the largest feature variance,
// computed at fit and folded into `vars_` -- so it is reported and never read
// again, which is exactly the shape that keeps surviving.
eq($nbBack.epsilon(), $nb.epsilon(),
   "and the smoothing epsilon it reports (" + str($nb.epsilon()) + ")");

// 5. The kNN classifier's codes are i64 when fitted, and a reload must not
// quietly hand back f64: every reader casts, so the values agree -- but a
// reloaded model whose fields have different TYPES is not the same model.
$knc = nbr.KNeighborsClassifier({"n_neighbors": 3});
$knc.fit($Xc, $y3);
ps.save($knc, pathFor("knn_dtype"));
eq(np.dtype(ps.load(pathFor("knn_dtype")).ycode_), np.dtype($knc.ycode_),
   "a reloaded kNN classifier's label codes come back as "
   + np.dtype($knc.ycode_) + ", the dtype the fit produced");
} catch ($e) { section_threw("part 3's reported state", $e); }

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
// kNN IS THE ONE PAYLOAD WHOSE SIZE IS THE DATASET'S. `fit` keeps the matrix,
// because the search is a chunked GEMM rather than a tree ([§11.1]) -- so the
// file is the training data plus a header, and that is worth a number rather
// than a surprise.
$kn = nbr.KNeighborsClassifier({"n_neighbors": 5});
$kn.fit($bX, np.astype(np.greater($by, 0.0, null), "f64"));
$infK = ps.save($kn, pathFor("bigknn"));
$rawBytes = 2000.0 * 12.0 * 8.0;
print("        kNN over 2000x12: " + str($infK.bytes) + " bytes, against "
      + str($rawBytes) + " for the raw f64 matrix alone");
ok($infK.bytes > $rawBytes,
   "the file is LARGER than the design matrix it holds, because it holds that "
   + "matrix -- the only estimator here for which the payload scales with the "
   + "data rather than the model");
ok(1.0 * $infK.bytes < 1.3 * ($rawBytes + 2000.0 * 8.0 * 2.0),
   "and not much larger: the matrix, the targets, the codes and a header");
ok(bits($kn.predict(np.slice($bX, [[0, 50, 1], [0, 12, 1]])))
   == bits(ps.load(pathFor("bigknn")).predict(np.slice($bX, [[0, 50, 1], [0, 12, 1]]))),
   "and it predicts bit-identically after the round trip");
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
ok(len(ps.known()) >= 39,
   "and the registry holds " + str(len(ps.known())) + " of them");
} catch ($e) { section_threw("coverage", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
