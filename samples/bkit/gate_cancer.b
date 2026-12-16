// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/gate_cancer.b — the K12 gate: logistic regression >= 97% on
//  the Wisconsin diagnostic breast cancer data.
//
//  Usage:  bash samples/bkit/get_datasets.sh
//          bantu run samples/bkit/gate_cancer.b
//
//  WHAT THIS GATE IS ACTUALLY FOR. 569 rows and 30 features is small enough
//  that the number is not the interesting part -- what it proves is that the
//  WHOLE PATH works end to end on data nobody in this repository chose: a
//  Pipeline that scales and then fits, a stratified split, a saved model, and
//  every number below read back out of the FILE rather than out of memory.
//
//  Scaling is not cosmetic here. The features range from 0.05 (smoothness) to
//  4,254 (area), and IRLS on raw columns of those magnitudes is a solve on a
//  design matrix whose condition number is the ratio of the two.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/base.b" as base;
include "../../bkit/linear.b" as lin;
include "../../bkit/preprocess.b" as pre;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/selection.b" as sel;
include "../../bkit/persist.b" as persist;
include "./datasets.b" as ds;

$GATE = 0.97;
$CKPT = env("HOME") + "/.bantu/datasets/bkit_cancer.btsd";

print("");
print("  breast cancer — logistic regression (gate: >= " + str($GATE * 100.0) + "% accuracy)");
print("  ─────────────────────────────────────────────────────────────────");

$t0 = clock();
$d  = ds.wdbc();
$n  = nd_shape($d.X)[0];
print("  data:      " + str($n) + " x " + str(nd_shape($d.X)[1]) + ", "
      + str(nd_get(nd_sum($d.y, null, null), 0)) + " malignant   ("
      + str(clock() - $t0) + " ms)");

// Seeded before the split, and nothing else draws: the whole run is
// reproducible from nd_seed alone ([C4]).
nd_seed(20261216);
$sp = sel.train_test_split($d.X, $d.y, 0.2, true, $d.y);
print("  split:     " + str(nd_shape($sp.X_train)[0]) + " train / "
      + str(nd_shape($sp.X_test)[0]) + " test, stratified");

$pipe = base.Pipeline([
    ["scale", pre.StandardScaler(true, true)],
    ["clf",   lin.LogisticRegression(1.0, true, 100, 1.0e-8)]
]);
$t1 = clock();
$pipe.fit($sp.X_train, $sp.y_train);
print("  fit:       StandardScaler -> LogisticRegression(C=1), "
      + str(clock() - $t1) + " ms, "
      + str($pipe.get_step("clf").n_iter()) + " IRLS iterations");

// ── the model is MEASURED FROM THE FILE ─────────────────────────────────────
// Saved, reloaded, and asserted bit-identical before a single metric is read
// off it. A tolerance would pass a model whose coefficients reloaded to six
// significant digits, which is why the comparison is on BYTES ([K75]).
persist.save($pipe, $CKPT);
$back = persist.load($CKPT);
$pa = $pipe.predict_proba($sp.X_test);
$pb = $back.predict_proba($sp.X_test);
$identical = (nd_tobytes($pa) == nd_tobytes($pb));
print("  reload:    " + $CKPT);
print("             predictions bit-identical: " + str($identical));

$pred = $back.predict($sp.X_test);
$prob = nd_ravel(nd_slice($pb, [null, [1, 2, 1]]));
$acc  = metrics.accuracy_score($sp.y_test, $pred);
$auc  = metrics.roc_auc_score($sp.y_test, $prob);
$f1   = metrics.f1_score($sp.y_test, $pred, "macro");
$ll   = metrics.log_loss($sp.y_test, $pb, null);
print("");
print("  accuracy:  " + str($acc * 100.0) + "%");
print("  ROC-AUC:   " + str($auc));
print("  F1 (macro):" + str($f1));
print("  log loss:  " + str($ll));
print(metrics.classification_report_text(
          metrics.classification_report($sp.y_test, $pred, null)));
print("  total: " + str(clock() - $t0) + " ms");
print("");
if ($acc >= $GATE && $identical) {
    print("  RESULT: ALL GREEN  (gate " + str($GATE * 100.0) + "%, got "
          + str($acc * 100.0) + "%, from a reloaded model)");
} else {
    print("  RESULT: FAILURES PRESENT  (gate " + str($GATE * 100.0) + "%, got "
          + str($acc * 100.0) + "%, bit-identical " + str($identical) + ")");
}
