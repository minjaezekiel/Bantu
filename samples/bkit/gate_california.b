// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/gate_california.b — the K12 gate: gradient-boosted regression
//  on California housing, RMSE <= 0.50 (the target is in $100,000s, so this is
//  "within $50,000 of the median house value", which is the number everybody
//  publishes against).
//
//  Usage:  bash samples/bkit/get_datasets.sh
//          bantu run samples/bkit/gate_california.b
//
//  Measured from a RELOADED .btsd model, as every gate in this phase is.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/ensemble.b" as ens;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/selection.b" as sel;
include "../../bkit/persist.b" as persist;
include "./datasets.b" as ds;

$GATE = 0.50;
$CKPT = env("HOME") + "/.bantu/datasets/bkit_california.btsd";
$PARAMS = {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 6,
           "min_samples_leaf": 20, "reg_lambda": 1.0};

print("");
print("  California housing — GradientBoostingRegressor (gate: RMSE <= "
      + str($GATE) + ")");
print("  ─────────────────────────────────────────────────────────────────");

$t0 = clock();
$d  = ds.california();
print("  data:      " + str(nd_shape($d.X)[0]) + " block groups x "
      + str(nd_shape($d.X)[1]) + " features, target in $100k   ("
      + str(clock() - $t0) + " ms)");

nd_seed(20261216);
$sp = sel.train_test_split($d.X, $d.y, 0.2, true, null);
print("  split:     " + str(nd_shape($sp.X_train)[0]) + " train / "
      + str(nd_shape($sp.X_test)[0]) + " test");

$m  = ens.GradientBoostingRegressor($PARAMS);
$t1 = clock();
$m.fit($sp.X_train, $sp.y_train);
$fitMs = clock() - $t1;
print("  fit:       " + str($PARAMS.n_estimators) + " rounds, depth "
      + str($PARAMS.max_depth) + ", lr " + str($PARAMS.learning_rate)
      + "   (" + str($fitMs) + " ms, " + str($fitMs / (1.0 * $PARAMS.n_estimators))
      + " ms/round)");

persist.save($m, $CKPT);
$back = persist.load($CKPT);
$pa = $m.predict($sp.X_test);
$pb = $back.predict($sp.X_test);
$identical = (nd_tobytes($pa) == nd_tobytes($pb));
print("  reload:    " + $CKPT + "   bit-identical: " + str($identical));

$rmse = metrics.root_mean_squared_error($sp.y_test, $pb);
$mae  = metrics.mean_absolute_error($sp.y_test, $pb);
$r2   = metrics.r2_score($sp.y_test, $pb);
print("");
print("  RMSE:      " + str($rmse) + "   ($" + str($rmse * 100000.0) + ")");
print("  MAE:       " + str($mae));
print("  R^2:       " + str($r2));

// Feature importances, from the reloaded model: a gate on the headline number
// alone would pass a model whose accessors were broken ([K80]).
$imp = $back.feature_importances_(null);
$ord = nd_argsort(nd_multiply($imp, 0.0 - 1.0, null), null);
print("");
print("  gain importance, in order:");
$i = 0;
while ($i < 4) {
    $f = nd_get($ord, $i);
    print("    " + $d.features[$f] + "   " + str(nd_get($imp, $f)));
    $i = $i + 1;
}
print("");
print("  total: " + str(clock() - $t0) + " ms");
print("");
if ($rmse <= $GATE && $identical) {
    print("  RESULT: ALL GREEN  (gate RMSE <= " + str($GATE) + ", got "
          + str($rmse) + ", from a reloaded model)");
} else {
    print("  RESULT: FAILURES PRESENT  (gate RMSE <= " + str($GATE) + ", got "
          + str($rmse) + ", bit-identical " + str($identical) + ")");
}
