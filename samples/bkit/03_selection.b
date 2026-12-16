// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/03_selection.b — splitting, cross-validation and search.
//
//      bantu run samples/bkit/03_selection.b
//
//  Four splitters that answer four different questions, and the two in the
//  middle are the ones people reach for too late: StratifiedKFold when a class
//  is rare, GroupKFold when rows are not independent.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/base.b" as base;
include "../../bkit/preprocess.b" as pre;
include "../../bkit/linear.b" as lin;
include "../../bkit/tree.b" as tree;
include "../../bkit/metrics.b" as metrics;
include "../../bkit/selection.b" as sel;

nd_seed(3);
$n = 400;
$X = nd_random_uniform([$n, 4], 0.0 - 1.0, 1.0);
$w = nd([1.5, 0.0 - 2.0, 0.5, 0.0], "f64");
$y = nd_add(nd_matmul($X, $w), nd_multiply(nd_random_normal([$n], 0.0, 1.0, null), 0.2, null), null);
// A rare class: 8% positives, which is where a plain KFold starts producing
// folds with none of them.
$rare = nd_astype(nd_greater($y, nd_get(nd_quantile($y, 0.92), 0), null), "f64");

print("");
print("  1. a plain split, and a stratified one");
print("  ─────────────────────────────────────");
$plain = sel.train_test_split($X, $rare, 0.25, true, null);
$strat = sel.train_test_split($X, $rare, 0.25, true, $rare);
print("  positives in the test fold: plain "
      + str(nd_get(nd_sum($plain.y_test, null, null), 0)) + ", stratified "
      + str(nd_get(nd_sum($strat.y_test, null, null), 0))
      + "   (8% of " + str(nd_shape($strat.y_test)[0]) + " is "
      + str(0.08 * nd_shape($strat.y_test)[0]) + ")");

print("");
print("  2. the four splitters");
print("  ────────────────────");
def foldSizes($sp, $Xa, $ya, $groups) {
    $out = [];
    each ($f in $sp.split($Xa, $ya, $groups)) { append($out, nd_size($f[1])); }
    return $out;
}
print("  KFold(5)            test sizes " + str(foldSizes(sel.KFold(5, true), $X, $rare, null)));
print("  StratifiedKFold(5)  test sizes " + str(foldSizes(sel.StratifiedKFold(5, true), $X, $rare, null)));
// Groups: 80 subjects, five rows each. Rows from one subject must not be split
// across the fold boundary, or the model is scored on a subject it has seen.
$groups = nd_astype(nd_floor(nd_divide(nd_arange(0.0, 1.0 * $n, 1.0), 5.0, null), null), "f64");
print("  GroupKFold(4)       test sizes " + str(foldSizes(sel.GroupKFold(4), $X, $rare, $groups)));
print("  TimeSeriesSplit(4)  test sizes " + str(foldSizes(sel.TimeSeriesSplit(4), $X, $rare, null)));

// The guarantee, asserted rather than described: no group appears in both halves.
$gk = sel.GroupKFold(4);
$leak = 0;
each ($f in $gk.split($X, $rare, $groups)) {
    $trg = nd_unique(nd_take($groups, nd_astype($f[0], "i64"), 0));
    $teg = nd_unique(nd_take($groups, nd_astype($f[1], "i64"), 0));
    each ($g in nd_to_list($teg)) {
        if (nd_get(nd_sum(nd_astype(nd_equal($trg, $g, null), "f64"), null, null), 0) > 0.0) {
            $leak = $leak + 1;
        }
    }
}
print("  groups appearing in both halves of a GroupKFold fold: " + str($leak));

print("");
print("  3. cross-validation gives a spread, not a number");
print("  ───────────────────────────────────────────────");
$ridge = lin.Ridge(1.0, true);
$scores = sel.cross_val_score($ridge, $X, $y, 5);
print("  Ridge R^2 per fold  " + str(nd_to_list($scores)));
print("  mean " + str(nd_get(nd_mean($scores, null, null), 0))
      + "   std " + str(nd_get(nd_std($scores, null, null), 0)));
$full = sel.cross_validate($ridge, $X, $y, 5);
print("  fit times (ms)      " + str(nd_to_list($full.fit_time_ms)));

print("");
print("  4. searching a grid, and what it costs");
print("  ─────────────────────────────────────");
$pipe = base.Pipeline([["scale", pre.StandardScaler(true, true)],
                       ["reg",   lin.Ridge(1.0, true)]]);
$grid = {"reg__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]};
$t = clock();
$gs = sel.GridSearchCV($pipe, $grid, 5);
$gs.fit($X, $y);
print("  " + str(len(sel.param_grid($grid))) + " candidates x 5 folds in "
      + str(clock() - $t) + " ms");
print("  best alpha " + str($gs.best_params().reg__alpha)
      + "   CV R^2 " + str($gs.best_score()));
// cv_results() is a LIST of {params, mean_test_score, fold_scores} -- one row
// per candidate, in the determined candidate order.
each ($row in $gs.cv_results()) {
    print("    alpha " + str($row.params.reg__alpha) + "   CV R^2 "
          + str($row.mean_test_score));
}

print("");
print("  5. permutation importance: model-agnostic, and no refit");
print("  ──────────────────────────────────────────────────────");
// w = [1.5, -2, 0.5, 0] -- feature 3 is noise and should come out at zero.
$t4 = tree.DecisionTreeRegressor(6, 5, null, null, null, null);
$t4.fit($X, $y);
$imp = sel.permutation_importance($t4, $X, $y, 10, null);
print("  drop in R^2 per feature " + str(nd_to_list($imp.importances_mean)));
print("  std over 10 repeats     " + str(nd_to_list($imp.importances_std)));
print("  (the true weights are [1.5, -2, 0.5, 0], so column 3 should be ~0)");
print("");
