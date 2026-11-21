// ════════════════════════════════════════════════════════════════════════════
//  bkit_protocol_test.b — TIER 3 for the whole package.
//
//  One table, every estimator in bkit, one call to `base.protocol_check` each.
//  A protocol with eleven implementers fragments silently (DECISIONS K9): an
//  estimator that forgets `clone()`, or whose `get_params()` omits a parameter
//  that `set_params()` accepts, breaks `GridSearchCV` in a way that surfaces as
//  a confusing SCORE rather than an error -- and a plausible wrong number is
//  the only kind worth building machinery against.
//
//  WHY THIS IS ITS OWN FILE, and not a section of `bkit_base_test.b` as K1's
//  roadmap first planned (DECISIONS K17). The registry has to name estimators
//  from every module, so wherever it lives, that file includes all of bkit.
//  `base.b` is deliberately tiny because `btext` depends on it alone ([K7]);
//  making its test include eleven modules would mean a bug in `ensemble.b`
//  fails `base.b`'s test, which is exactly the coupling `base.b` exists to
//  avoid. `bkit_base_test.b` keeps its three deliberate doubles -- including
//  the one that forgets `clone()`, which proves the check can FAIL -- and this
//  file carries the real estimators.
//
//  EACH ENTRY BRINGS ITS OWN DATA. A single shared X cannot serve the whole
//  package: `LabelEncoder` works on one label column, the encoders want
//  repeated categorical values rather than 40 distinct floats, and a regressor
//  wants a y. Sharing one matrix would have meant either skipping the
//  estimators it did not suit or giving them a fit they do not represent.
//
//  Run:  bantu run tests/bkit_protocol_test.b
// ════════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "../bkit/base.b"       as base;
include "../bkit/preprocess.b" as pre;
include "../bkit/selection.b"  as sel;
include "../bkit/linear.b"     as lin;
include "../bkit/compose.b"    as compose;
include "../bkit/tree.b"       as tree;
include "../bkit/ensemble.b"   as ens;
include "../bkit/decompose.b"  as dec;
include "../bkit/cluster.b"    as cl;
include "../bkit/neighbors.b"  as nbr;

$R = {"pass": 0, "fail": 0};
def ok($c, $n) {
    if ($c) { $R.pass = $R.pass + 1; print("  ok    " + $n); }
    else    { $R.fail = $R.fail + 1; print("  FAIL  " + $n); }
}
def eqs($got, $want, $n) {
    if ($got == $want) { $R.pass = $R.pass + 1; print("  ok    " + $n); }
    else { $R.fail = $R.fail + 1;
           print("  FAIL  " + $n + "   got " + str($got) + ", want " + str($want)); }
}

print("");
print("  bkit protocol conformance — every estimator in the package");
print("  ════════════════════════════════════════");

// K5 brought real regressors and classifiers, so the searches below are
// exercised over `lin.Ridge` rather than over a double. This one is kept for a
// different job: it is the simplest possible conforming estimator, so if it
// ever fails the protocol check the fault is in the check or in `base.b` and
// not in a model's arithmetic. A suite of only complex subjects cannot tell
// those apart.
class _ConstRegressor extends Estimator {
    def init($bias) {
        super();
        this.name_ = "ConstRegressor";
        this.task_ = "regressor";
        $b = $bias;  if ($b == null) { $b = 0.0; }
        this.params_ = {"bias": $b};
        this.mu_ = 0.0;
    }
    def fit($X, $y) {
        $ya = [0.0];
        if ($y != null) { $ya = nd_to_list($y); }
        this.mu_ = nd_get(nd_mean(nd($ya, "f64"), null, null), 0);
        this.fitted_ = true;
        return this;
    }
    def predict($X) {
        this._check_fitted("ConstRegressor.predict");
        $A = $X;
        if (type($A) == "list") { $A = nd($A, "f64"); }
        return nd_full([nd_shape($A)[0]], this.mu_ + this.params_.bias, "f64");
    }
    def clone() { return ConstRegressor(this.params_.bias); }
}
def ConstRegressor($bias) { return new _ConstRegressor($bias); }

nd_seed(11);
// Continuous: for the scalers and PolynomialFeatures.
$Xc = nd_random_uniform([20, 3], 0.0 - 5.0, 5.0);
$yc = nd_random_uniform([20], 0.0, 1.0);
// Distinct by construction, so no cross-validation fold can have a constant
// target -- base.b's score() rightly refuses an R2 of 0/0 for one.
$yd = nd_astype(nd_arange(0, 20, null), "f64");
// A binary and a 3-class label vector, built rather than drawn so every class
// has enough members for the classifiers and for a 4-fold split.
$yb = nd_astype(nd_mod(nd_arange(0, 20, null), 2, null), "f64");
$y3 = nd_astype(nd_mod(nd_arange(0, 20, null), 3, null), "f64");
// Non-negative counts, for the poisson objective. Built, not drawn: the
// objective needs a POSITIVE mean, and log of a zero mean is undefined.
$yp = nd_add(nd_astype(nd_mod(nd_arange(0, 20, null), 4, null), "f64"), 1.0, null);
// Categorical: small integers, repeated, so nd_unique finds real categories.
$Xk = nd_astype(nd_random_int([20, 3], 0, 4), "f64");
// One label column, for LabelEncoder.
$Xl = nd_astype(nd_random_int([20], 0, 3), "f64");

// ── the registry ────────────────────────────────────────────────────────────
// Every phase from here appends to this list. An estimator missing from it is
// an estimator whose contract nobody checked.
$registry = [
    ["StandardScaler",     pre.StandardScaler(null, null),              $Xc, $yc],
    ["StandardScaler(F,T)", pre.StandardScaler(false, true),            $Xc, $yc],
    ["MinMaxScaler",       pre.MinMaxScaler(null, null),                $Xc, $yc],
    ["MinMaxScaler(-1,1)", pre.MinMaxScaler(0.0 - 1.0, 1.0),            $Xc, $yc],
    ["RobustScaler",       pre.RobustScaler(null, null),                $Xc, $yc],
    ["RobustScaler(10,90)", pre.RobustScaler(10.0, 90.0),               $Xc, $yc],
    ["MaxAbsScaler",       pre.MaxAbsScaler(),                          $Xc, $yc],
    ["Normalizer(l2)",     pre.Normalizer(null),                        $Xc, $yc],
    ["Normalizer(l1)",     pre.Normalizer("l1"),                        $Xc, $yc],
    ["Normalizer(max)",    pre.Normalizer("max"),                       $Xc, $yc],
    ["Binarizer",          pre.Binarizer(null),                         $Xc, $yc],
    ["Binarizer(0.5)",     pre.Binarizer(0.5),                          $Xc, $yc],
    ["OrdinalEncoder",     pre.OrdinalEncoder(null, null),              $Xk, $yc],
    ["OrdinalEncoder(use)", pre.OrdinalEncoder("use_encoded_value", 0.0 - 1.0), $Xk, $yc],
    ["OneHotEncoder",      pre.OneHotEncoder(null),                     $Xk, $yc],
    ["OneHotEncoder(ign)", pre.OneHotEncoder("ignore"),                 $Xk, $yc],
    ["LabelEncoder",       pre.LabelEncoder(),                          $Xl, null],
    ["SimpleImputer(mean)", pre.SimpleImputer(null, null),              $Xc, $yc],
    ["SimpleImputer(med)", pre.SimpleImputer("median", null),           $Xc, $yc],
    ["SimpleImputer(mode)", pre.SimpleImputer("most_frequent", null),   $Xk, $yc],
    ["SimpleImputer(const)", pre.SimpleImputer("constant", 0.0),        $Xc, $yc],
    ["PolynomialFeatures", pre.PolynomialFeatures(null, null, null),    $Xc, $yc],
    ["PolynomialFeatures(int)", pre.PolynomialFeatures(2, true, false), $Xc, $yc],
    // K3's two: they are Estimators, so the estimator contract applies to them
    // exactly as to a scaler -- clone() isolation included, which for a search
    // means a cloned search does not carry the winner it found.
    ["GridSearchCV",       sel.GridSearchCV(ConstRegressor(0.0),
                               {"bias": [0.0, 1.0]}, sel.KFold(4, false)), $Xc, $yd],
    ["RandomizedSearchCV", sel.RandomizedSearchCV(ConstRegressor(0.0),
                               {"bias": [0.0, 1.0, 2.0]}, 2, sel.KFold(4, false)), $Xc, $yd],
    // K5's models -- the first entries with a right answer of their own
    ["LinearRegression",   lin.LinearRegression(null),                $Xc, $yd],
    ["LinearRegression(0)", lin.LinearRegression(false),              $Xc, $yd],
    ["Ridge",              lin.Ridge(1.0, null),                      $Xc, $yd],
    ["ElasticNet",         lin.ElasticNet(0.1, 0.5, null, null, null), $Xc, $yd],
    ["Lasso",              lin.Lasso(0.1, null, null, null),           $Xc, $yd],
    ["SGDRegressor",       lin.SGDRegressor(null, null, 30, null, null, null), $Xc, $yd],
    ["LogisticRegression", lin.LogisticRegression(null, null, 30, null), $Xc, $yb],
    ["LogisticRegression(3)", lin.LogisticRegression(null, null, 30, null), $Xc, $y3],
    ["SGDClassifier",      lin.SGDClassifier(null, null, 30, null, null, null), $Xc, $yb],
    // and a search over a REAL model, where the winner is knowable
    ["GridSearchCV(Ridge)", sel.GridSearchCV(lin.Ridge(1.0, null),
                               {"alpha": [0.01, 1.0]}, sel.KFold(4, false)), $Xc, $yd],
    // K6. A ColumnTransformer is an estimator like any other, and the whole
    // point of putting it here is that the protocol does not know it composes.
    ["ColumnTransformer",  compose.ColumnTransformer(
                               [["sc", pre.StandardScaler(null, null), [0, 1]]],
                               null),                                $Xc, $yc],
    ["ColumnTransformer(pass)", compose.ColumnTransformer(
                               [["mx", pre.MaxAbsScaler(), [0]]],
                               "passthrough"),                       $Xc, $yc],
    ["ColumnTransformer(2 specs)", compose.ColumnTransformer(
                               [["sc", pre.StandardScaler(null, null), [0]],
                                ["bn", pre.Binarizer(0.0),            [1]]],
                               null),                                $Xc, $yc],
    // K7. The first estimators backed by native kernels, so the protocol is
    // also checking that a `tree_*` handle survives clone/get_params/set_params
    // without the contract knowing a handle exists.
    ["DecisionTreeRegressor",  tree.DecisionTreeRegressor(3, 1, null, null, null, null),
                                                                     $Xc, $yc],
    ["DecisionTreeRegressor(lam)", tree.DecisionTreeRegressor(2, 2, 16, 1.0, 0.0, 0.0),
                                                                     $Xc, $yc],
    ["DecisionTreeClassifier", tree.DecisionTreeClassifier(3, 1, null, null, null, null),
                                                                     $Xc, $yd],
    ["DecisionTreeClassifier(shallow)", tree.DecisionTreeClassifier(1, 1, 8, null, null, null),
                                                                     $Xc, $yd],
    // K8. The first estimators whose parameters arrive as a DICT rather than
    // positionally, so the protocol is also checking that construction style
    // against the same contract: protocol_check feeds the FIRST key get_params
    // returns straight back into set_params, which is the invariant
    // GridSearchCV rests on.
    ["GradientBoostingRegressor", ens.GradientBoostingRegressor({"n_estimators": 6,
                                                                 "max_depth": 2}),
                                                                     $Xc, $yc],
    ["GradientBoostingRegressor(poisson)", ens.GradientBoostingRegressor(
        {"n_estimators": 6, "max_depth": 2, "objective": "poisson"}), $Xc, $yp],
    ["GradientBoostingClassifier", ens.GradientBoostingClassifier({"n_estimators": 6,
                                                                   "max_depth": 2}),
                                                                     $Xc, $yb],
    ["GradientBoostingClassifier(3-class)", ens.GradientBoostingClassifier(
        {"n_estimators": 6, "max_depth": 2}),                        $Xc, $y3],
    ["GradientBoostingRegressor(subsampled)", ens.GradientBoostingRegressor(
        {"n_estimators": 6, "max_depth": 2, "subsample": 0.7,
         "colsample": 0.7}),                                         $Xc, $yc],
    // The forests. Their max_features default is set by the SUBCLASS rather
    // than by the shared defaults table ([K63]), so clone/get_params/set_params
    // are checked against a parameter whose value the constructor supplied.
    ["RandomForestRegressor", ens.RandomForestRegressor({"n_estimators": 5,
                                                         "max_depth": 3}),
                                                                     $Xc, $yc],
    ["RandomForestClassifier", ens.RandomForestClassifier({"n_estimators": 5,
                                                           "max_depth": 3}),
                                                                     $Xc, $yb],
    ["RandomForestClassifier(3-class)", ens.RandomForestClassifier(
        {"n_estimators": 5, "max_depth": 3}),                        $Xc, $y3],
    ["RandomForestRegressor(no bootstrap)", ens.RandomForestRegressor(
        {"n_estimators": 5, "max_depth": 3, "bootstrap": false,
         "max_features": "all"}),                                    $Xc, $yc],
    ["ExtraTreesRegressor", ens.ExtraTreesRegressor({"n_estimators": 5,
                                                     "max_depth": 3}),
                                                                     $Xc, $yc],
    ["ExtraTreesClassifier", ens.ExtraTreesClassifier({"n_estimators": 5,
                                                       "max_depth": 3}),
                                                                     $Xc, $yb],
    ["ExtraTreesClassifier(3-class)", ens.ExtraTreesClassifier(
        {"n_estimators": 5, "max_depth": 3}),                        $Xc, $y3],
    ["ExtraTreesRegressor(bootstrapped)", ens.ExtraTreesRegressor(
        {"n_estimators": 5, "max_depth": 3, "bootstrap": true}),     $Xc, $yc],
    // K9. Transformers whose n_components may be a COUNT or a FRACTION, so the
    // protocol also checks that get_params reports what was asked for rather
    // than what was resolved ([K69]).
    ["PCA(2)",            dec.PCA(2),                                $Xc, null],
    ["PCA(all)",          dec.PCA(null),                             $Xc, null],
    ["PCA(0.9)",          dec.PCA(0.9),                              $Xc, null],
    ["TruncatedSVD(2)",   dec.TruncatedSVD(2),                       $Xc, null],
    // A CLUSTERER, which is a task base.b's score() does not dispatch on -- so
    // KMeans provides its own (negated inertia, higher-is-better) and the
    // protocol checks that an estimator with no y still satisfies the contract.
    ["KMeans(3)",         cl.KMeans({"n_clusters": 3, "n_init": 2}),  $Xc, null],
    ["KMeans(2)",         cl.KMeans({"n_clusters": 2, "n_init": 1}),  $Xc, null],
    // DBSCAN is the one estimator in the package whose `predict` raises AFTER a
    // fit as well as before it -- it labels the rows it saw and builds no model
    // to apply to new ones. The contract asks that `predict` before `fit`
    // raises, and DBSCAN satisfies that for a reason the check cannot see, so
    // it is listed here deliberately: a conformance suite that silently accepts
    // an estimator for the wrong reason is worth knowing about.
    ["DBSCAN",            cl.DBSCAN({"eps": 2.0, "min_samples": 3}),  $Xc, null],
    // A clusterer that DOES predict, and whose score() is a mean log
    // likelihood rather than a negated loss -- so the higher-is-better rule is
    // satisfied by the quantity itself rather than by a sign flip.
    ["GaussianMixture(2)", cl.GaussianMixture({"n_components": 2,
                                               "max_iter": 20}),      $Xc, null],
    ["GaussianMixture(3)", cl.GaussianMixture({"n_components": 3,
                                               "max_iter": 20,
                                               "n_init": 2}),         $Xc, null],
    // K10. kNN is the first estimator whose `fit` stores the TRAINING DATA
    // rather than a summary of it, so `clone()` isolation matters here in a way
    // it does not for a model that keeps only coefficients: a shared X_ would
    // make a cloned estimator predict from the other fold's rows ([K2]).
    ["KNeighborsClassifier",  nbr.KNeighborsClassifier({"n_neighbors": 3}),
                                                                     $Xc, $yb],
    ["KNeighborsClassifier(3-class, distance)",
        nbr.KNeighborsClassifier({"n_neighbors": 3,
                                  "weights": "distance"}),           $Xc, $y3],
    ["KNeighborsRegressor",   nbr.KNeighborsRegressor({"n_neighbors": 3}),
                                                                     $Xc, $yc],
    ["KNeighborsRegressor(distance)",
        nbr.KNeighborsRegressor({"n_neighbors": 4,
                                 "weights": "distance"}),            $Xc, $yc],
    // The naive Bayes trio. GaussianNB takes the continuous fixture; the other
    // two take $Xk, the small non-negative integers, because MultinomialNB's
    // likelihood is a count distribution and refuses a negative feature -- so
    // handing it $Xc would be testing the refusal, not the contract.
    ["GaussianNB",        nbr.GaussianNB(null),                      $Xc, $yb],
    ["GaussianNB(3-class)", nbr.GaussianNB(null),                    $Xc, $y3],
    ["GaussianNB(priors)", nbr.GaussianNB({"priors": [0.3, 0.7]}),   $Xc, $yb],
    ["MultinomialNB",     nbr.MultinomialNB(null),                   $Xk, $yb],
    ["MultinomialNB(3-class)", nbr.MultinomialNB({"alpha": 0.5}),    $Xk, $y3],
    ["BernoulliNB",       nbr.BernoulliNB(null),                     $Xk, $yb],
    ["BernoulliNB(3-class)", nbr.BernoulliNB({"binarize": 1.5}),     $Xk, $y3],
    // LinearSVC. Its `fit` runs a Newton iteration to convergence, so this is
    // also the registry's check that an iterative estimator reports `fitted()`
    // only after it has actually finished -- and the one-vs-rest entry fits
    // THREE of them behind one call.
    ["LinearSVC",         nbr.LinearSVC(null),                       $Xc, $yb],
    ["LinearSVC(3-class, one-vs-rest)", nbr.LinearSVC({"C": 0.5}),   $Xc, $y3],
    ["LinearSVC(no intercept)", nbr.LinearSVC({"fit_intercept": false}),
                                                                     $Xc, $yb]
];

print("");
print("-- the contract, estimator by estimator --");
// EXPECTED on stderr: the two SGD entries are given 30 epochs deliberately, to
// keep this file fast, and they warn that the coefficients had not settled.
// That is the K33 mechanism working, not a failure -- and it goes to stderr
// precisely so it cannot be mistaken for this test's own output.
$i = 0;
while ($i < len($registry)) {
    $nm  = $registry[$i][0];
    $bad = base.protocol_check($registry[$i][1], $registry[$i][2], $registry[$i][3]);
    if (len($bad) == 0) { ok(true, $nm); }
    else { ok(false, $nm + " violates the protocol: " + str($bad)); }
    $i = $i + 1;
}
eqs(len($registry), 78,
    "the registry names every estimator K2-K10 added, in every mode");

// ── the check can still fail ────────────────────────────────────────────────
// A conformance suite that cannot fail proves nothing. `bkit_base_test.b` has
// the full negative case; this is the one-line reminder that the mechanism
// being run above is the same one that catches a real violation.
class _NoClone extends Estimator {
    def init() { super(); this.name_ = "NoClone"; this.task_ = "transformer"; }
    def fit($X, $y) { this.fitted_ = true; return this; }
    def transform($X) { return $X; }
}
def NoClone() { return new _NoClone(); }
$neg = base.protocol_check(NoClone(), $Xc, $yc);
ok(len($neg) > 0, "the same check still fails an estimator that forgot clone()");

// ── the second protocol: splitters ──────────────────────────────────────────
// `selection.b` adds a contract of its own, because a splitter has nothing to
// fit and nothing to predict ([K20]). It is checked here as well as in
// `bkit_selection_test.b` so that the package-wide tier 3 covers BOTH
// protocols -- a reader asking "what conforms to what" has one file to open.
print("");
print("-- the splitter contract --");
// Labels and groups built by construction rather than drawn: StratifiedKFold
// needs every class to have at least as many members as there are folds, and
// GroupKFold needs at least as many groups as folds. A random draw satisfies
// both USUALLY, which is the kind of test that fails on somebody else's
// machine. A repeating pattern satisfies them always.
$yk = nd_astype(nd_mod(nd_arange(0, 20, null), 3, null), "f64");   // 7/7/6
$gk = nd_astype(nd_floor_divide(nd_arange(0, 20, null), 4, null), "f64");  // 5 groups of 4
$splitters = [["KFold",           sel.KFold(4, false)],
              ["KFold(shuffle)",  sel.KFold(4, true)],
              ["StratifiedKFold", sel.StratifiedKFold(3, true)],
              ["GroupKFold",      sel.GroupKFold(3)],
              ["TimeSeriesSplit", sel.TimeSeriesSplit(4)]];
$i = 0;
while ($i < len($splitters)) {
    $bad = sel.splitter_check($splitters[$i][1], $Xc, $yk, $gk);
    if (len($bad) == 0) { ok(true, $splitters[$i][0]); }
    else { ok(false, $splitters[$i][0] + " violates the splitter contract: " + str($bad)); }
    $i = $i + 1;
}

// ── every transformer composes in a Pipeline ────────────────────────────────
// The protocol's purpose, not a separate feature: an estimator that satisfies
// the contract must drop into a Pipeline without the Pipeline knowing anything
// about it. A three-stage chain is compared against the hand-written
// composition, EXACTLY -- the same kernels in the same order, so there is no
// tolerance to hide behind.
print("");
print("-- the point of the contract: they compose --");
$pipe = base.Pipeline([["imp",  pre.SimpleImputer(null, null)],
                       ["sc",   pre.StandardScaler(null, null)],
                       ["bin",  pre.Binarizer(0.0)]]);
$Zp = $pipe.fit_transform($Xc, null);
$h1 = pre.SimpleImputer(null, null);
$h2 = pre.StandardScaler(null, null);
$h3 = pre.Binarizer(0.0);
$Zh = $h3.fit_transform($h2.fit_transform($h1.fit_transform($Xc, null), null), null);
ok(nd_array_equal($Zp, $Zh), "a 3-stage pipeline equals the hand-written composition, bit for bit");

// and "step__param" reaches into a step, which is what makes a grid search
// over a pipeline possible at all
$pipe.set_params({"bin__threshold": 10.0});
eqs($pipe.get_step("bin").get_params().threshold, 10.0,
    "step__param addresses a step's parameter");
ok(!$pipe.fitted(), "and invalidates the pipeline's fit");
$Z2 = $pipe.fit_transform($Xc, null);
eqs(nd_get(nd_sum($Z2, null, null), 0), 0.0,
    "with the threshold at 10 nothing survives binarisation, so the new value took effect");

// a pipeline of encoders, where the widths change between stages
$pipe2 = base.Pipeline([["ord", pre.OrdinalEncoder(null, null)],
                        ["oh",  pre.OneHotEncoder(null)]]);
$Zo = $pipe2.fit_transform($Xk, null);
eqs(nd_shape($Zo)[0], 20, "an encoder pipeline keeps the row count");
ok(nd_shape($Zo)[1] >= 3, "and widens the matrix, with each stage re-fitted on the last's output");

// a transformer-only pipeline has a transformer's task, so score() refuses
// rather than inventing a metric
eqs($pipe2.task(), "transformer", "a pipeline's task is its final step's");

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
