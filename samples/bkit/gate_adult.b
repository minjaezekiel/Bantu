// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/gate_adult.b — the K12 headline gate: gradient-boosted binary
//  classification on UCI Adult (census income), >= 87% accuracy and
//  >= 0.92 ROC-AUC on the canonical 16,281-row test file.
//
//  Usage:  bash samples/bkit/get_datasets.sh
//          bantu run samples/bkit/gate_adult.b
//
//  THE SPLIT IS NOT OURS TO CHOOSE. adult.data and adult.test are a published
//  train/test split, and every number quoted for this dataset is measured on
//  it -- a random 80/20 of the two files concatenated would score higher and
//  would not be comparable with anything.
//
//  The missing values (" ?" in workclass, occupation and native-country, 6,465
//  cells across both files) are loaded as NaN and are NOT imputed. The booster
//  sends NaN to a bin of its own and LEARNS which way it should go at every
//  split (§9.1): imputing to a column mean first is both lossy and a different
//  model, and it is the thing this gate exists to not do quietly.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/ensemble.b" as ens;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/persist.b" as persist;
include "./datasets.b" as ds;

$GATE_ACC = 0.87;
$GATE_AUC = 0.92;
$CKPT = env("HOME") + "/.bantu/datasets/bkit_adult.btsd";
$PARAMS = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6,
           "min_samples_leaf": 20, "reg_lambda": 1.0};

print("");
print("  Adult / census income — GradientBoostingClassifier");
print("  (gate: >= " + str($GATE_ACC * 100.0) + "% accuracy and >= "
      + str($GATE_AUC) + " ROC-AUC)");
print("  ─────────────────────────────────────────────────────────────────");

$t0 = clock();
$d  = ds.adult();
$nanCells = nd_get(nd_sum(nd_astype(nd_isnan($d.X_train, null), "f64"), null, null), 0)
          + nd_get(nd_sum(nd_astype(nd_isnan($d.X_test, null), "f64"), null, null), 0);
print("  data:      " + str(nd_shape($d.X_train)[0]) + " train / "
      + str(nd_shape($d.X_test)[0]) + " test x " + str(nd_shape($d.X_train)[1])
      + " features, " + str($nanCells) + " missing cells   ("
      + str(clock() - $t0) + " ms)");
print("  base rate: " + str(nd_get(nd_mean($d.y_test, null, null), 0) * 100.0)
      + "% earn > $50K, so predicting \"no\" scores "
      + str((1.0 - nd_get(nd_mean($d.y_test, null, null), 0)) * 100.0) + "%");

nd_seed(20261216);
$m  = ens.GradientBoostingClassifier($PARAMS);
$t1 = clock();
$m.fit($d.X_train, $d.y_train);
$fitMs = clock() - $t1;
print("  fit:       " + str($PARAMS.n_estimators) + " rounds, depth "
      + str($PARAMS.max_depth) + ", lr " + str($PARAMS.learning_rate)
      + "   (" + str($fitMs) + " ms, "
      + str($fitMs / (1.0 * $PARAMS.n_estimators)) + " ms/round)");

persist.save($m, $CKPT);
$back = persist.load($CKPT);
$pa = $m.predict_proba($d.X_test);
$pb = $back.predict_proba($d.X_test);
$identical = (nd_tobytes($pa) == nd_tobytes($pb));
print("  reload:    " + $CKPT + "   bit-identical: " + str($identical));

$pred = $back.predict($d.X_test);
$prob = nd_ravel(nd_slice($pb, [null, [1, 2, 1]]));
$acc  = metrics.accuracy_score($d.y_test, $pred);
$auc  = metrics.roc_auc_score($d.y_test, $prob);
$ap   = metrics.average_precision_score($d.y_test, $prob);
$ll   = metrics.log_loss($d.y_test, $pb, null);
print("");
print("  accuracy:  " + str($acc * 100.0) + "%");
print("  ROC-AUC:   " + str($auc));
print("  avg prec:  " + str($ap));
print("  log loss:  " + str($ll));
print(metrics.classification_report_text(
          metrics.classification_report($d.y_test, $pred, null)));

$imp = $back.feature_importances_(null);
$ord = nd_argsort(nd_multiply($imp, 0.0 - 1.0, null), null);
print("  gain importance, in order:");
$i = 0;
while ($i < 5) {
    $f = nd_get($ord, $i);
    print("    " + $d.features[$f] + "   " + str(nd_get($imp, $f)));
    $i = $i + 1;
}
print("");
print("  total: " + str(clock() - $t0) + " ms");
print("");
if ($acc >= $GATE_ACC && $auc >= $GATE_AUC && $identical) {
    print("  RESULT: ALL GREEN  (" + str($acc * 100.0) + "% accuracy, "
          + str($auc) + " ROC-AUC, from a reloaded model)");
} else {
    print("  RESULT: FAILURES PRESENT  (" + str($acc * 100.0) + "% accuracy vs "
          + str($GATE_ACC * 100.0) + "%, " + str($auc) + " ROC-AUC vs "
          + str($GATE_AUC) + ", bit-identical " + str($identical) + ")");
}
