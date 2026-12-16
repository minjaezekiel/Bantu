// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/02_pipeline.b — preprocessing that cannot leak, and a pipeline
//  you can search.
//
//      bantu run samples/bkit/02_pipeline.b
//
//  The leak this sample is really about: scaling the WHOLE dataset before
//  splitting it lets the test rows contribute to the mean and the standard
//  deviation the training rows are scaled by. It never looks like a bug -- the
//  score just comes out a little too good, and stays too good on new data for
//  as long as nobody checks.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/base.b" as base;
include "../../bkit/preprocess.b" as pre;
include "../../bkit/linear.b" as lin;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/selection.b" as sel;

// Two features on wildly different scales, and a label that depends on both.
nd_seed(11);
$n = 600;
$a = nd_random_normal([$n], 0.0, 1.0, null);              // ~ +-3
$b = nd_random_normal([$n], 5000.0, 2000.0, null);        // ~ thousands
$X = nd_concat([nd_reshape($a, [$n, 1]), nd_reshape($b, [$n, 1])], 1);
$z = nd_add(nd_multiply($a, 2.0, null),
            nd_multiply(nd_subtract($b, 5000.0, null), 0.0005, null), null);
$y = nd_astype(nd_greater($z, 0.0, null), "f64");

print("");
print("  1. the transformer sees the TRAINING rows only");
print("  ─────────────────────────────────────────────");
$sp = sel.train_test_split($X, $y, 0.3, true, $y);
$sc = pre.StandardScaler(true, true);
$sc.fit($sp.X_train, null);
print("  training mean   " + str(nd_to_list($sc.center())));
$scAll = pre.StandardScaler(true, true);
$scAll.fit($X, null);
print("  whole-set mean  " + str(nd_to_list($scAll.center())));
print("  they differ, and the second one is the leak: the test rows helped");
print("  choose the numbers the training rows are scaled by.");

print("");
print("  2. a Pipeline makes that the default, not a discipline");
print("  ─────────────────────────────────────────────────────");
$pipe = base.Pipeline([
    ["scale", pre.StandardScaler(true, true)],
    ["clf",   lin.LogisticRegression(1.0, true, 200, 1.0e-8)]
]);
$pipe.fit($sp.X_train, $sp.y_train);
// fit() walked the steps in order: the scaler was fitted on X_train and nothing
// else ever saw the test rows.
$pred = $pipe.predict($sp.X_test);
$prob = nd_ravel(nd_slice($pipe.predict_proba($sp.X_test), [null, [1, 2, 1]]));
print("  accuracy  " + str(metrics.accuracy_score($sp.y_test, $pred)));
print("  ROC-AUC   " + str(metrics.roc_auc_score($sp.y_test, $prob)));
print("  log loss  " + str(metrics.log_loss($sp.y_test,
                                            $pipe.predict_proba($sp.X_test), null)));

print("");
print("  3. without the scaler, on these columns");
print("  ───────────────────────────────────────");
$bare = lin.LogisticRegression(1.0, true, 200, 1.0e-8);
$bare.fit($sp.X_train, $sp.y_train);
print("  accuracy  " + str(metrics.accuracy_score($sp.y_test, $bare.predict($sp.X_test)))
      + "   (" + str($bare.n_iter()) + " IRLS iterations, converged "
      + str($bare.converged()) + ")");
print("  the scaled pipeline took " + str($pipe.get_step("clf").n_iter())
      + " iterations, and the unscaled fit is solving a design matrix whose two");
print("  columns differ by three orders of magnitude.");

print("");
print("  4. the pipeline is one estimator, so it searches");
print("  ───────────────────────────────────────────────");
$gs = sel.GridSearchCV($pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0],
                               "scale__with_mean": [true, false]}, 5);
$gs.fit($sp.X_train, $sp.y_train);
print("  best params  " + str($gs.best_params()));
print("  best CV score " + str($gs.best_score()));
print("  held-out      " + str($gs.score($sp.X_test, $sp.y_test)));
// Every candidate was a CLONE: the pipeline handed in was never fitted by the
// search, which is what makes it safe to keep using afterwards.
print("  the pipeline passed in is still fitted from step 2: "
      + str($pipe.fitted()));

print("");
print("  5. a step that cannot answer says so");
print("  ───────────────────────────────────");
$rpipe = base.Pipeline([["scale", pre.StandardScaler(true, true)],
                        ["reg",   lin.Ridge(1.0, true)]]);
$rpipe.fit($sp.X_train, $sp.y_train);
try {
    $rpipe.predict_proba($sp.X_test);
    print("  FAIL: a regressor produced probabilities");
} catch ($e) { print("  " + str($e)); }
print("");
