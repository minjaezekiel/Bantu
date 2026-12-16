// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/04_boosting.b — gradient boosting: rounds, shrinkage, early
//  stopping, missing values and importances.
//
//      bantu run samples/bkit/04_boosting.b
//
//  Synthetic data on purpose: the relationship is known, so every number below
//  can be checked against something rather than admired.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/ensemble.b" as ens;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/selection.b" as sel;

// y = sin(3*x0) + x1^2 - 0.5*x2, plus noise. Columns 3 and 4 are noise.
nd_seed(21);
$n = 4000;
$X = nd_random_uniform([$n, 5], 0.0 - 1.0, 1.0);
def col($A, $j) { return nd_ravel(nd_slice($A, [null, [$j, $j + 1, 1]])); }
$y = nd_add(nd_add(nd_sin(nd_multiply(col($X, 0), 3.0, null), null),
                   nd_square(col($X, 1), null), null),
            nd_multiply(col($X, 2), 0.0 - 0.5, null), null);
$y = nd_add($y, nd_multiply(nd_random_normal([$n], 0.0, 1.0, null), 0.1, null), null);
$sp = sel.train_test_split($X, $y, 0.25, true, null);

print("");
print("  1. more rounds, smaller steps");
print("  ────────────────────────────");
each ($cfg in [[10, 0.1], [50, 0.1], [200, 0.1], [200, 0.03], [600, 0.03]]) {
    nd_seed(5);
    $m = ens.GradientBoostingRegressor({"n_estimators": $cfg[0],
                                        "learning_rate": $cfg[1],
                                        "max_depth": 4, "min_samples_leaf": 10});
    $t = clock();
    $m.fit($sp.X_train, $sp.y_train);
    $ms = clock() - $t;
    $tr = metrics.root_mean_squared_error($sp.y_train, $m.predict($sp.X_train));
    $te = metrics.root_mean_squared_error($sp.y_test,  $m.predict($sp.X_test));
    print("  " + str($cfg[0]) + " rounds, lr " + str($cfg[1])
          + "   train RMSE " + str($tr) + "   test RMSE " + str($te)
          + "   (" + str($ms) + " ms)");
}
print("  the noise floor is 0.1, so a test RMSE near it is as good as this");
print("  problem allows -- anything below it on TRAIN is memorisation.");

print("");
print("  2. early stopping finds the round for you");
print("  ────────────────────────────────────────");
nd_seed(5);
$es = ens.GradientBoostingRegressor({"n_estimators": 2000, "learning_rate": 0.05,
                                     "max_depth": 4, "min_samples_leaf": 10,
                                     "n_iter_no_change": 20, "tol": 1.0e-5,
                                     "validation_fraction": 0.15});
$t = clock();
$es.fit($sp.X_train, $sp.y_train);
print("  asked for 2000 rounds, stopped after " + str($es.n_rounds())
      + " (best " + str($es.best_round()) + ")   (" + str(clock() - $t) + " ms)");
print("  test RMSE " + str(metrics.root_mean_squared_error($sp.y_test, $es.predict($sp.X_test))));
// val_scores() is a Bantu LIST, one entry per round, not an array.
$vs = $es.val_scores();
print("  held-out loss over " + str(len($vs)) + " rounds: " + str($vs[0])
      + " -> " + str($vs[len($vs) - 1]));
print("  the held-out score is the LOSS, not accuracy: accuracy is a step");
print("  function of the scores and plateaus while the model still improves.");

print("");
print("  3. staged_predict: the model at every round");
print("  ──────────────────────────────────────────");
nd_seed(5);
$sm = ens.GradientBoostingRegressor({"n_estimators": 60, "learning_rate": 0.1,
                                     "max_depth": 4, "min_samples_leaf": 10});
$sm.fit($sp.X_train, $sp.y_train);
$stages = $sm.staged_predict($sp.X_test);
each ($r in [0, 9, 29, 59]) {
    print("  after " + str($r + 1) + " rounds: test RMSE "
          + str(metrics.root_mean_squared_error($sp.y_test, $stages[$r])));
}

print("");
print("  4. importances find the three real columns");
print("  ─────────────────────────────────────────");
print("  gain   " + str(nd_to_list($sm.feature_importances_(null))));
print("  splits " + str(nd_to_list($sm.feature_importances_("split"))));
print("  (columns 3 and 4 are noise, and a gain importance of ~0 is the answer)");

print("");
print("  5. NaN is a value, not an error");
print("  ──────────────────────────────");
// Knock out a fifth of column 0 and let the booster learn a direction for it.
$NAN = nd_get(nd_sqrt(nd([0.0 - 1.0], "f64"), null), 0);
nd_seed(9);
$mask = nd_less(nd_random_uniform([$n], 0.0, 1.0), 0.2, null);
$holes = nd_where(nd_reshape($mask, [$n, 1]),
                  nd_concat([nd_full([$n, 1], $NAN, "f64"),
                             nd_zeros([$n, 4], "f64")], 1), 0.0);
$Xh = nd_add($X, $holes, null);
$sph = sel.train_test_split($Xh, $y, 0.25, true, null);
nd_seed(5);
$mh = ens.GradientBoostingRegressor({"n_estimators": 200, "learning_rate": 0.1,
                                     "max_depth": 4, "min_samples_leaf": 10});
$mh.fit($sph.X_train, $sph.y_train);
print("  " + str(nd_get(nd_sum(nd_astype(nd_isnan($Xh, null), "f64"), null, null), 0))
      + " cells of column 0 are NaN");
print("  test RMSE with the holes: "
      + str(metrics.root_mean_squared_error($sph.y_test, $mh.predict($sph.X_test))));
print("  no imputation anywhere: the NaN rows went to their own bin and each");
print("  split learned which way they should go.");
print("");
