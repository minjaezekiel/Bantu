// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/gate_covertype.b — the K12 forest gate: a random forest over a
//  covertype subset, >= 85% accuracy on seven classes.
//
//  Usage:  bash samples/bkit/get_datasets.sh
//          bantu run samples/bkit/gate_covertype.b
//          BKIT_COV_ROWS=20000 BKIT_COV_TREES=10 bantu run samples/bkit/gate_covertype.b
//
//  This is the slowest gate in the package -- 25 trees per class over 40,000
//  rows and 54 features, about four minutes -- so the size and the tree count
//  come from the environment for a quicker look. The defaults are what the
//  published number is measured at.
//
//  WHY max_features IS 0.6 AND NOT "sqrt". sqrt(54) = 7, which is the default
//  for a classifier and the usual recommendation. 44 of covertype's 54 columns
//  are binary indicators (4 wilderness areas, 40 soil types) and most of them
//  are constant within any deep node, so a draw of 7 often contained nothing
//  that could split: 83.59% against 88.57% at 0.6, a five-point rout, with the
//  gap to scikit-learn's matched forest closing from 2.9 points at sqrt to 0.1
//  at 0.6 -- the same observation from the other side ([K88]).
//
//  [K91] then fixed the cause instead of working around it: a constant feature
//  no longer consumes a draw slot (architecture §17), and "sqrt" now scores
//  87.67% against 0.6's 88.44% -- 0.8 points, for a third fewer nodes. 0.6 is
//  still the better number and this gate keeps it, so it is a preference now
//  rather than a rout. The two environment switches below reproduce all four
//  rows of that measurement.
//
//  The subset is a SEEDED RANDOM SAMPLE, not a prefix: covtype.data is ordered
//  by cover type in long runs, so the first 50,000 rows hold three of the seven
//  classes.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/ensemble.b" as ens;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/selection.b" as sel;
include "../../bkit/persist.b" as persist;
include "./datasets.b" as ds;

$GATE = 0.85;
$CKPT = env("HOME") + "/.bantu/datasets/bkit_covertype.btsd";
$ROWS  = 50000;
$TREES = 25;
if (env("BKIT_COV_ROWS")  != "") { $ROWS  = num(env("BKIT_COV_ROWS")); }
if (env("BKIT_COV_TREES") != "") { $TREES = num(env("BKIT_COV_TREES")); }
$MF = 0.6;
if (env("BKIT_COV_MF") != "") {
    $MF = env("BKIT_COV_MF");
    if ($MF != "sqrt" && $MF != "log2" && $MF != "all") { $MF = num($MF); }
}
$PARAMS = {"n_estimators": $TREES, "max_depth": 30, "max_features": $MF,
           "bootstrap": true};
// The §17 draw, on by default. These two switches are what makes the
// measurement in §17.6 re-runnable rather than a number in a document:
//   BKIT_COV_MF=sqrt BKIT_CONST_RETRY=0  is the §16.3 row that was 2.9 points
//   behind scikit-learn, and dropping CONST_RETRY is the same row with the
//   constant-feature rule in place.
if (env("BKIT_CONST_RETRY") == "0") { $PARAMS.constant_retry = false; }

print("");
print("  Covertype — RandomForestClassifier (gate: >= " + str($GATE * 100.0) + "% accuracy)");
print("  ─────────────────────────────────────────────────────────────────");

$t0 = clock();
nd_seed(11);
$d = ds.covertype($ROWS);
print("  data:      " + str(nd_shape($d.X)[0]) + " of " + str($d.n_total)
      + " rows x " + str(nd_shape($d.X)[1]) + " features, "
      + str(nd_size(nd_unique($d.y))) + " classes   (" + str(clock() - $t0) + " ms)");
$sp = sel.train_test_split($d.X, $d.y, 0.2, true, $d.y);
print("  split:     " + str(nd_shape($sp.X_train)[0]) + " train / "
      + str(nd_shape($sp.X_test)[0]) + " test, stratified");
// The majority class is what any gate on a multiclass problem has to beat
// before it means anything.
$counts = nd_bincount(nd_astype($sp.y_test, "i64"), 8);
$major = nd_get(nd_max($counts, null, null), 0) / (1.0 * nd_shape($sp.y_test)[0]);
print("  baseline:  predicting the majority class scores " + str($major * 100.0) + "%");

nd_seed(7);
$m = ens.RandomForestClassifier($PARAMS);
$t1 = clock();
$m.fit($sp.X_train, $sp.y_train);
$fitMs = clock() - $t1;
// One tree PER CLASS per estimator: the forest is one-vs-rest within each
// estimator, so this is 7 x n_estimators trees ([K43]).
print("  fit:       " + str($TREES) + " estimators x " + str($m.n_outputs())
      + " classes = " + str($m.n_trees() * $m.n_outputs()) + " trees, "
      + str($m.n_nodes()) + " nodes   (" + str($fitMs) + " ms)");
print("  out of bag: " + str($m.n_in_bag()) + " of "
      + str(nd_shape($sp.X_train)[0]) + " rows were left out of some bootstrap");

persist.save($m, $CKPT);
$back = persist.load($CKPT);
$pa = $m.predict_proba($sp.X_test);
$pb = $back.predict_proba($sp.X_test);
$identical = (nd_tobytes($pa) == nd_tobytes($pb));
print("  reload:    " + str(filesize($CKPT) / 1048576.0) + " MiB   bit-identical: "
      + str($identical));

$pred = $back.predict($sp.X_test);
$acc  = metrics.accuracy_score($sp.y_test, $pred);
print("");
print("  accuracy:  " + str($acc * 100.0) + "%");
print(metrics.classification_report_text(
          metrics.classification_report($sp.y_test, $pred, null)));
$imp = $back.feature_importances_(null);
$ord = nd_argsort(nd_multiply($imp, 0.0 - 1.0, null), null);
print("  the five features that carried it (0-9 are the continuous ones):");
$i = 0;
while ($i < 5) {
    print("    column " + str(nd_get($ord, $i)) + "   " + str(nd_get($imp, nd_get($ord, $i))));
    $i = $i + 1;
}
print("");
print("  total: " + str(clock() - $t0) + " ms");
print("");
if ($acc >= $GATE && $identical) {
    print("  RESULT: ALL GREEN  (gate " + str($GATE * 100.0) + "%, got "
          + str($acc * 100.0) + "%, from a reloaded model)");
} else {
    print("  RESULT: FAILURES PRESENT  (gate " + str($GATE * 100.0) + "%, got "
          + str($acc * 100.0) + "%, bit-identical " + str($identical) + ")");
}
