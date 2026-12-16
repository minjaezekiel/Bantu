# bkit

Classical machine learning for Bantu: scikit-learn's shape, with a
histogram-based gradient booster inside it rather than beside it. Thirty-seven
estimators behind one protocol — preprocessing, model selection, metrics,
linear models, trees, boosting, forests, decomposition, clustering, neighbours,
naive Bayes and a linear SVM — all pure Bantu over numba's `nd_*` kernels and a
small native `tree_*` family.

```bantu
include "bkit/ensemble.b" as ens;
include "bkit/metrics.b" as metrics;
include "bkit/selection.b" as sel;

nd_seed(7);
$sp = sel.train_test_split($X, $labels, 0.2, true, $labels);
$m  = ens.GradientBoostingClassifier({"n_estimators": 100, "max_depth": 6});
$m.fit($sp.X_train, $sp.y_train);
print(str(metrics.accuracy_score($sp.y_test, $m.predict($sp.X_test))));
```

- [Install](#install)
- [The estimator protocol](#the-estimator-protocol)
- [preprocess — scalers, encoders, imputation](#preprocess--scalers-encoders-imputation)
- [compose — Pipeline and ColumnTransformer](#compose--pipeline-and-columntransformer)
- [selection — splitting, cross-validation, search](#selection--splitting-cross-validation-search)
- [metrics](#metrics)
- [linear — regression and classification](#linear--regression-and-classification)
- [tree — decision trees](#tree--decision-trees)
- [ensemble — boosting and forests](#ensemble--boosting-and-forests)
- [decompose — PCA and TruncatedSVD](#decompose--pca-and-truncatedsvd)
- [cluster — KMeans, DBSCAN, GaussianMixture](#cluster--kmeans-dbscan-gaussianmixture)
- [neighbors — kNN, naive Bayes, LinearSVC](#neighbors--knn-naive-bayes-linearsvc)
- [persist — saving a fitted model](#persist--saving-a-fitted-model)
- [Data input](#data-input)
- [Things that will bite you](#things-that-will-bite-you)
- [Measured](#measured)

---

## Install

bkit is twelve Bantu files plus a manifest. Copy `bkit/` next to your code, or
install it from the local registry:

```sh
bantu add bkit
```

It needs a `bantu` binary with numba's `nd_*` builtins **and** the `tree_*`
family (`tree_bin`, `tree_hist`, `tree_best_split`, `tree_partition`,
`tree_predict`). Check with:

```bantu
print(str(has_native("ndarray")) + " " + str(has_native("tree")));
```

```sh
bantu engine bkit        # the interpreter floor bkit's own sources imply
```

Every file includes only what it uses, so a program that wants a `Ridge` pays
for `base.b`, `linear.b` and numba, and nothing else:

| file | lines | what it brings |
|---|---|---|
| `base.b` | 726 | the `Estimator` protocol, `Pipeline`, array helpers |
| `preprocess.b` | 1,125 | eleven transformers |
| `selection.b` | 1,051 | splitters, cross-validation, grid search, permutation importance |
| `metrics.b` | 695 | 24 metrics and a classification report |
| `linear.b` | 918 | eight linear models |
| `compose.b` | 605 | `ColumnTransformer` |
| `tree.b` | 1,075 | decision trees and the shared grower |
| `ensemble.b` | 1,430 | gradient boosting, random forests, extra trees |
| `decompose.b` | 308 | `PCA`, `TruncatedSVD` |
| `cluster.b` | 850 | `KMeans`, `DBSCAN`, `GaussianMixture` |
| `neighbors.b` | 1,299 | kNN, three naive Bayes models, `LinearSVC` |
| `persist.b` | 399 | `.btsd` save and load |

`arctic` and `btorch` are **optional** dependencies: `compose.b` uses arctic
when you hand it a DataFrame, and `persist.b` uses btorch's `.btsd` container.
Nothing else in the package knows either exists.

---

## The estimator protocol

Every estimator in bkit satisfies the same contract, and
`base.protocol_check(est, X, y)` asserts it:

```bantu
$p = lin.Ridge(1.0, true);              // a predictor
$t = pre.StandardScaler(true, true);    // a transformer

$p.fit($X, $y);               // returns the estimator, sets fitted_
$p.predict($X);               // predictors
$t.fit($X, null).transform($X);   // transformers
$t.fit_transform($X, null);
$p.score($X, $y);             // accuracy for a classifier, R^2 for a regressor
$p.get_params();              // a dict, a copy
$p.set_params({"alpha": 0.5});    // re-validates VALUES, not just keys
$p.clone();                   // unfitted, same parameters, shares nothing
$p.name(); $p.task(); $p.fitted();
```

Four rules that fall out of it, and that the whole package depends on:

1. **`clone()` shares nothing.** A cloned estimator fitted on different data
   cannot touch the original's state. `GridSearchCV` clones per candidate and
   per fold, so a leak here would be a silently wrong best score.
2. **`set_params` re-validates.** It used to check only that the key existed;
   `GridSearchCV` never calls a constructor, so a grid with `max_depth: 0`
   reached the grower and came back as a legitimate-looking score.
3. **Using an unfitted estimator raises**, naming the method.
4. **Reproducibility is `nd_seed` alone.** No estimator carries RNG state, so
   the same seed and the same calls give the same model, bit for bit.

Each estimator is a factory function, not a class you instantiate:

```bantu
$m = lin.Ridge(1.0, true);        // not `new Ridge(...)`
```

The class behind it is `_Ridge`; a `def Ridge()` would shadow a `class Ridge`
and `new Ridge(...)` inside the factory would re-enter the factory until the
call-depth guard fired.

---

## preprocess — scalers, encoders, imputation

```bantu
include "bkit/preprocess.b" as pre;
```

| estimator | arguments | learns |
|---|---|---|
| `StandardScaler(with_mean, with_std)` | both default true | mean, std |
| `MinMaxScaler(lo, hi)` | default 0, 1 | per-column min and max |
| `RobustScaler(q_low, q_high)` | default 0.25, 0.75 | median and IQR |
| `MaxAbsScaler()` | — | per-column max absolute value |
| `Normalizer(norm)` | `"l2"` (default), `"l1"`, `"max"` | nothing; it is per-row |
| `Binarizer(threshold)` | default 0 | nothing |
| `OrdinalEncoder(handle_unknown, unknown_value)` | `"error"` (default) or `"use_encoded_value"` | categories per column |
| `OneHotEncoder(handle_unknown)` | `"error"` (default) or `"ignore"` | categories per column |
| `LabelEncoder()` | — | the classes of `y` |
| `SimpleImputer(strategy, fill_value)` | `"mean"`, `"median"`, `"most_frequent"`, `"constant"` | the statistic per column |
| `PolynomialFeatures(degree, interaction_only, include_bias)` | default 2, false, true | the exponent table |

Statistics are kept as `(1, d)` arrays so `transform` is one broadcast, and the
scalers share `transform`, `inverse_transform`, `center()` and `scale()` from
one base class: a scaler is a centre and a scale, and the only thing that
differs between four of them is how those two are computed.

```bantu
$s = pre.StandardScaler(true, true);
$Z = $s.fit_transform($X, null);
print(str(nd_to_list($s.center())));       // the mean it learned
$back = $s.inverse_transform($Z);          // exact to floating point
```

**A zero scale is replaced by one, not by zero.** A constant column has no
spread; dividing by it gives infinity, and mapping it to zero is what every
implementation does — but it is a decision, so `_safe_scale` makes it in one
place.

**`NaN` is refused by the transformers that cannot represent it**, and the
error names the first offending column rather than saying "X contains NaN":

```
StandardScaler.fit: column 3 contains NaN. Impute it (SimpleImputer) or use
an estimator that handles missing values -- the boosters do.
```

---

## compose — Pipeline and ColumnTransformer

`Pipeline` lives in `base.b`, because every estimator needs it and it needs
nothing. `ColumnTransformer` lives in `compose.b`, because it is the one part
of bkit that touches arctic.

```bantu
$pipe = base.Pipeline([
    ["scale", pre.StandardScaler(true, true)],
    ["clf",   lin.LogisticRegression(1.0, true, 100, 1.0e-8)]
]);
$pipe.fit($X_train, $y_train);
$p = $pipe.predict_proba($X_test);         // forwarded to the last step
$clf = $pipe.get_step("clf");
```

A pipeline forwards `predict`, `predict_proba`, `predict_log_proba`,
`decision_function`, `transform` and `score` to its final step, and says so by
name when the final step does not implement one:

```
Pipeline.predict_proba: the final step "reg" is a Ridge, which has no
predict_proba(). A pipeline forwards only what its last step implements.
```

Parameters are addressed with `step__param`, which is what makes a pipeline
searchable:

```bantu
$gs = sel.GridSearchCV($pipe, {"clf__C": [0.1, 1.0, 10.0]}, 5);
$gs.fit($X, $y);
print(str($gs.best_params()));
```

`ColumnTransformer` applies a different transformer to different columns, by
index or — when `X` is an arctic DataFrame — by name:

```bantu
$ct = comp.ColumnTransformer([
    ["num", pre.StandardScaler(true, true), [0, 1, 2]],
    ["cat", pre.OneHotEncoder("ignore"),    [3, 4]]
], "drop");                                  // or "passthrough"
$Z = $ct.fit_transform($X, null);
print(str($ct.output_ranges()));             // which output columns came from which spec
```

---

## selection — splitting, cross-validation, search

```bantu
$sp = sel.train_test_split($X, $labels, 0.2, true, $labels);
//   -> { train_index, test_index, X_train, X_test, y_train, y_test }
//   the fifth argument STRATIFIES, so it takes labels, never a continuous y
```

The fifth argument is `stratify`: pass `y` to keep the class proportions in
both halves. Four splitters, all with the same `split(X, y, groups)` shape that
yields `[train_index, test_index]` pairs:

| splitter | what it guarantees |
|---|---|
| `KFold(n_splits, shuffle)` | every row is in exactly one test fold |
| `StratifiedKFold(n_splits, shuffle)` | plus: class proportions per fold |
| `GroupKFold(n_splits)` | no group is split across folds |
| `TimeSeriesSplit(n_splits)` | the test fold is always *after* the train fold |

```bantu
$scores = sel.cross_val_score($est, $X, $y, 5);     // or a splitter
$full   = sel.cross_validate($est, $X, $y, 5);
//   -> { test_score, fit_time_ms, estimators, n_splits }

$gs = sel.GridSearchCV($est, {"alpha": [0.01, 0.1, 1.0]}, 5);
$gs.fit($X, $y);
$gs.best_estimator(); $gs.best_params(); $gs.best_score();
//   cv_results() is a LIST of { params, mean_test_score, fold_scores }

$rs = sel.RandomizedSearchCV($est, {"alpha": [0.01, 0.1, 1.0, 10.0]}, 20, 5);
//   20 draws from the grid, without replacement
```

**Every estimator a search touches is a clone.** The estimator you passed in is
never fitted, which is what makes `GridSearchCV($pipe, ...)` safe to run twice.

`permutation_importance(est, X, y, n_repeats, scorer)` is model-agnostic and
**does not refit** — that is the definition of permutation importance, not an
optimisation:

```bantu
$imp = sel.permutation_importance($m, $X_test, $y_test, 10, null);
print(str(nd_to_list($imp.importances_mean)));   // drop in score per feature
print(str(nd_to_list($imp.importances_std)));
//   also: importances (per repeat), baseline, n_repeats
```

---

## metrics

```bantu
include "bkit/metrics.b" as metrics;
```

**Classification.** `accuracy_score`, `precision_score`, `recall_score`,
`f1_score` (`average`: `null` for per-class, `"micro"`, `"macro"`,
`"weighted"`), `confusion_matrix`, `precision_recall_fscore_support`,
`classification_report` and `classification_report_text`.

**Scores and probabilities.** `roc_curve`, `roc_auc_score`,
`precision_recall_curve`, `average_precision_score`, `log_loss`,
`brier_score_loss`.

**Regression.** `mean_squared_error`, `root_mean_squared_error`,
`mean_absolute_error`, `mean_absolute_percentage_error`, `r2_score`,
`explained_variance_score`.

**Ranking.** `ndcg_score(y_true, y_score, k)`, `mrr_score`.

```bantu
print(metrics.classification_report_text(
          metrics.classification_report($y_true, $y_pred, null)));
```

```
       class  precision   recall       f1  support
           0      0.894    0.946    0.919    12435
           1      0.784    0.635    0.702     3846

    accuracy                        0.873    16281
   macro avg      0.839    0.791    0.811    16281
weighted avg      0.868    0.873    0.868    16281
```

One confusion matrix computes every per-class count, and the averages are
derived from it rather than from three passes over the labels. A label that
appears in `y_true` but not in the `labels` list is an **error**, not a dropped
row: silently dropping it changes the denominator of every average.

---

## linear — regression and classification

```bantu
include "bkit/linear.b" as lin;
```

| estimator | solver |
|---|---|
| `LinearRegression(fit_intercept)` | `nd_lstsq` on the design matrix |
| `Ridge(alpha, fit_intercept)` | `nd_lstsq` on the augmented matrix |
| `Lasso(alpha, fit_intercept, max_iter, tol)` | coordinate descent with soft thresholding |
| `ElasticNet(alpha, l1_ratio, fit_intercept, max_iter, tol)` | the same loop |
| `LogisticRegression(C, fit_intercept, max_iter, tol)` | IRLS (binary), one-vs-rest (multiclass) |
| `SGDRegressor(...)`, `SGDClassifier(...)` | mini-batch SGD |

Accessors: `coef()`, `intercept()`, `n_features()`, `n_iter()`, `converged()`,
and for the classifiers `classes()`, `decision_function()`, `predict_proba()`.

**No model forms `X'X`.** The normal equations square the condition number: on
a design matrix with condition number 10^8 — which a column of years and a
column of fractions reaches without being pathological — `X'X` has 10^16, and
f64 has about 10^16 of room. Every fit goes through `nd_lstsq` on the design
matrix instead. The suite measures the difference: 1.2e-9 maximum coefficient
error through `lstsq` against 2.8e-3 through `X'X`, on the same problem.

The intercept is a column of ones, **excluded from the penalty**: shrinking it
moves the whole fit towards zero rather than regularising anything.

---

## tree — decision trees

```bantu
include "bkit/tree.b" as tree;

// max_depth, min_samples_leaf, max_bins, reg_lambda, gamma, min_child_weight
// -- any of the last four may be null, which takes its default
$t = tree.DecisionTreeRegressor(6, 5, 256, 1.0, 0.0, 1.0);
$c = tree.DecisionTreeClassifier(6, 5, null, null, null, null);
```

Defaults are `max_depth` 6, `min_samples_leaf` 1, `max_bins` 256,
`reg_lambda` 0, `gamma` 0, `min_child_weight` 0 — pass `null` for any of them.

Both trees are **histogram-based**: `tree_bin` quantises each feature to at
most 256 bins (one byte per cell), and every split is chosen by scanning a
`[features, bins, 3]` histogram of (sum g, sum h, count). The criterion is the
regularised gain the gradient booster uses, and that is not a compromise: with
`g = -y` and `h = 1` it **is** variance reduction for regression, and for
binary classification it is proportional to Gini decrease. One criterion, two
estimators, and the suite checks the proportionality on a hand-computed case.

Accessors: `depth()`, `n_leaves()`, `n_nodes()`, `nodes(which)`,
`feature_importances_(kind)` with `kind` in `"gain"` (default) or `"split"`.

**Missing values go to a bin of their own and the direction is learned** — the
side with the higher gain, used again for unseen `NaN` at predict time. This is
XGBoost's sparsity-aware behaviour, and it is why the boosters accept `NaN`
where the scalers refuse it.

**Multiclass is one-vs-rest** — one tree per class, argmax to predict — which
is a real difference from scikit-learn's single multiclass tree, stated rather
than papered over. True multiclass Gini needs `tree_best_split` to take a list
of histograms and sum the gain over K before the argmax.

A fitted tree's node array holds **real feature values** in its threshold
column, not bin indices, so a saved tree scores raw data and the bin edges are
not part of its state.

---

## ensemble — boosting and forests

```bantu
include "bkit/ensemble.b" as ens;
```

### Gradient boosting

```bantu
$m = ens.GradientBoostingClassifier({
    "n_estimators":     100,       // rounds
    "learning_rate":    0.1,       // shrinkage, in (0, 1]
    "max_depth":        6,
    "min_samples_leaf": 20,
    "max_bins":         256,
    "reg_lambda":       1.0,       // L2 on leaf values
    "gamma":            0.0,       // minimum gain to split
    "min_child_weight": 1.0,       // minimum hessian in a child
    "subsample":        1.0,       // rows per round
    "colsample":        1.0,       // features per TREE
    "objective":        "logistic" // or softmax; regressor: squared_error, poisson
});
```

Fourteen parameters arrive as a dict because a booster has fourteen of them and
a positional constructor with fourteen slots is unreadable. Every key is
validated against one table, which is also where the defaults and the error
message that lists what is accepted come from.

Accessors: `n_rounds()`, `best_round()`, `val_scores()`, `staged_predict()`,
`feature_importances_(kind)`, `n_nodes()`, `nodes(round, which)`.

**Early stopping** holds out `validation_fraction` of the rows and scores them
every round, stopping after `n_iter_no_change` rounds without a `tol`-sized
improvement:

```bantu
$m = ens.GradientBoostingRegressor({"n_estimators": 1000,
                                    "n_iter_no_change": 20,
                                    "validation_fraction": 0.1});
$m.fit($X, $y);
print("stopped at round " + str($m.best_round()) + " of " + str($m.n_rounds()));
```

**The validation fold is split before binning.** Choosing bin edges with data
the model is then scored on is a quieter leak than training on it: it inflates
the stopping round rather than the score, so it would never look implausible.

The held-out score is the **log loss**, not accuracy. Accuracy is a step
function of the scores: it plateaus while the model is still improving, and it
would stop a run that had not finished.

### Forests

```bantu
$f = ens.RandomForestClassifier({"n_estimators": 100, "max_depth": 12,
                                 "max_features": "sqrt", "bootstrap": true});
$f = ens.ExtraTreesRegressor({"n_estimators": 100});   // bootstrap false, random cuts
```

`max_features` takes `"sqrt"` (the classifiers' default), `"log2"`, `"all"`
(the regressors' default), a fraction in (0, 1] or a whole count.

Three things a forest here does on purpose:

- **Features are redrawn at every NODE**, not once per tree. Per-tree sampling
  is a random *subspace* ensemble, which is a different and measurably weaker
  estimator: with 6 features and 2 drawn, two thirds of the trees never see an
  informative feature at all. A booster's `colsample` is per tree, as XGBoost's
  is, so the two use different hooks rather than one switch pretending to serve
  both.
- **Averaging happens in probability space.** A forest of classifiers averages
  `predict_proba` and then takes the argmax; a majority vote over hard labels
  throws away every tree's confidence.
- **Each tree draws from one seeded stream in tree order**, so fitting 10 trees
  and then 20 gives the same first 10. A per-tree seed derived from
  `n_estimators` would look reproducible until `n_estimators` changed.
- **A constant feature does not consume a draw slot** (`constant_retry`, default
  `true`). A feature that cannot split — every row of this node in one bin —
  wastes one of the `max_features` candidates, and a node whose whole draw is
  constant becomes a leaf with nothing learned. scikit-learn's splitter avoids
  both: a feature found constant at an ancestor leaves the draw for good, and a
  draw of nothing but constants is extended until one splittable feature appears
  (just one — the shortfall below `max_features` is deliberate, and removing it
  entirely measures *worse*). It costs about 86 us a node and it is worth far
  more than that where the draw is narrow:

  | covertype, 50,000 rows, 25 estimators, depth 30 | `constant_retry` false | true |
  |---|---|---|
  | `max_features` `"sqrt"` (7 of 54) | 83.5884% | **87.6688%** |
  | `max_features` 0.6 (32 of 54) | **88.5689%** | 88.4388% |

  Where the draw is wide the rule has nothing to correct and costs 1.6x the fit
  for it, so set it `false` if you have tuned `max_features` up. Nothing else in
  the package reads it: only a forest draws per node.

`n_in_bag()` reports how many rows were left out of at least one bootstrap: a
row that no tree left out cannot be scored out of bag, and a caller who asks
for an out-of-bag estimate deserves the coverage rather than an average over an
unstated subset.

### `max_leaves`: leaf-wise growth, and what it is worth

`max_leaves` switches the shared grower from depth-wise (XGBoost's default) to
leaf-wise (LightGBM's). With no cap the two choose the same splits in a
different order and predict bit-identically, which is what makes the policy a
safe switch rather than a second grower.

Measured on the adult gate, 100 rounds each: depth-wise at depth 6 scores
87.26% in 2.84 s; leaf-wise with 31 leaves scores 87.23% in 3.36 s. **The
design doc expected leaf-wise to win and it does not** — on this dataset it is
a fraction of a point worse and 18% slower, so depth-wise stays the default.

---

## decompose — PCA and TruncatedSVD

```bantu
$p = decompose.PCA(3);              // or 0.95 for "enough for 95% of the variance"
$Z = $p.fit_transform($X, null);
$p.components(); $p.explained_variance(); $p.explained_variance_ratio();
$p.singular_values(); $p.mean(); $p.n_components();
$X2 = $p.inverse_transform($Z);
```

Both go through the **SVD of the centred matrix**, not the eigendecomposition
of the covariance: forming `X'X` squares the condition number for no gain, and
the SVD of the data is the same answer from a better-conditioned problem.
`TruncatedSVD` is `PCA` without the centring, which is what makes it usable on
a sparse term-document matrix where centring would destroy the sparsity.

**Singular-vector signs are pinned** (the largest-magnitude entry of each left
vector is made positive), so two runs on the same data give the same
components rather than the same subspace.

`n_components` may be a count or a fraction; the **resolved** count is what
`n_components()` reports and what is saved, so a reloaded `PCA(0.9)` agrees
with the one that was saved instead of re-deriving the count from data it no
longer has.

---

## cluster — KMeans, DBSCAN, GaussianMixture

```bantu
$km = cluster.KMeans({"n_clusters": 8, "n_init": 10, "max_iter": 300, "tol": 1.0e-4});
$km.fit($X, null);
$km.cluster_centers(); $km.labels(); $km.inertia(); $km.n_iter();
$km.predict($X); $km.transform($X);         // distances to each centre
```

One GEMM per assignment step, `k-means++` seeded from `nd_seed` alone, and an
**empty cluster is relocated rather than dropped** — a run asked for k clusters
and returning k-1 is a silent change of the problem.

```bantu
$db = cluster.DBSCAN({"eps": 0.5, "min_samples": 5, "chunk": 1024});
$db.fit($X, null);
$db.labels(); $db.core_mask(); $db.n_clusters(); $db.n_noise();
```

Neighbours are searched in **chunks**, because DBSCAN's constraint is memory
and not speed: a full pairwise matrix at n = 10,000 is 800 MB. Clusters are
expanded level by level rather than recursively, so a cluster longer than
Bantu's 1,000-deep call cap still fits. **DBSCAN has no `predict`**: it labels
the rows it saw and builds no model to apply to new ones.

```bantu
$gm = cluster.GaussianMixture({"n_components": 3, "reg_covar": 1.0e-6});
$gm.fit($X, null);
$gm.weights(); $gm.means(); $gm.covariances(); $gm.lower_bound();
$gm.predict_proba($X); $gm.score_samples($X);
```

EM through the **Cholesky factor**, never forming the inverse covariance, with
responsibilities taken through log-sum-exp with the row maximum subtracted.
`reg_covar` is mandatory rather than cosmetic: a component that collapses onto
one point has a singular covariance and an unbounded likelihood, and EM will
walk straight towards it.

---

## neighbors — kNN, naive Bayes, LinearSVC

```bantu
$knn = nbr.KNeighborsClassifier({"n_neighbors": 5, "weights": "uniform",
                                 "chunk": 1024});
$knn.fit($X, $labels);
$knn.predict($X); $knn.predict_proba($X); $knn.kneighbors($X);
```

Brute force over a **chunked GEMM**, not a KD-tree: a tree's per-node work is
interpreted where a GEMM's per-element work is native, and brute force's `fit`
is O(1) where a tree build is O(n log n) interpreted operations. At n = 4,000
the *selection* — `nd_argsort` — is 87% of a query, not the distance.

`weights: "distance"` gives all the weight to a coincident training point,
because dividing by a zero distance returns infinity silently and inf/inf is
`NaN`. `n_neighbors` above the row count is an error, not a clamp.

```bantu
$nb = nbr.GaussianNB({"var_smoothing": 1.0e-9});
$nb = nbr.MultinomialNB({"alpha": 1.0});
$nb = nbr.BernoulliNB({"alpha": 1.0, "binarize": 0.0});
```

All three share one log-posterior and **never form a product of
probabilities**: a product of a few hundred probabilities underflows to exactly
zero, and an argmax over zeros returns class 0 for every row.
`var_smoothing` and `alpha` are not optional — a feature constant within a
class has zero variance and an unbounded density, and with `alpha = 0` one
unseen token makes a whole class impossible for every row containing it.

```bantu
$svc = nbr.LinearSVC({"C": 1.0, "max_iter": 100, "tol": 1.0e-6});
$svc.fit($X, $labels);      // two classes: margin() is defined for two only
$svc.decision_function($X); $svc.margin(); $svc.objective_history();
```

The L2-regularised **squared hinge by Newton over the active set**. Because the
labels are ±1, a Newton step *is* the weighted ridge solve IRLS already uses:
one `lstsq` per iteration, no Gram matrix, 4,000 × 20 in 10 steps. The Armijo
line search is not optional — an iterate whose margin is cleared by every point
has an empty active set, so the solve returns zero and everything becomes
active again.

---

## persist — saving a fitted model

```bantu
include "bkit/persist.b" as persist;

persist.save($m, "model.btsd");
$back = persist.load("model.btsd");
print(str(persist.peek("model.btsd")));      // without rebuilding anything
print(str(persist.known()));                 // the 39 registered estimators
```

The container is btorch's `.btsd` with `kind: bkit.estimator`, reused rather
than reinvented, so one integrity story and one set of load-failure messages
serve every package in the ecosystem. Loading a btorch checkpoint as an
estimator fails on the `kind` field, before anything is read out of the spec.

**The gate is bit-identity**, not a tolerance:

```bantu
$identical = (nd_tobytes($m.predict($X)) == nd_tobytes($back.predict($X)));
```

A tolerance would pass a model whose parameters reloaded to six significant
digits. All 37 leaf estimators and both composites round-trip bit-identically,
including DBSCAN — which has no `predict` at all, so its round trip is gated on
labels and the core mask — and kNN, whose payload is the training data itself.

`Pipeline` and `ColumnTransformer` persist **recursively**: a child's arrays
are namespaced under its step key, and the recursion lives in `persist.b`
rather than in the composite, because rebuilding a child means constructing an
estimator by name and the registry is there. A composite's `step__param`
parameters are deliberately not replayed on load — each child's own parameters
are replayed during its own rebuild, and replaying the addressed ones would
call `set_params` on the child and clear the `fitted_` flag just set.

---

## Data input

Core bkit works on **numba arrays**: dense, `f64`, `NaN` as the missing marker.
That is the path every algorithm uses internally, and making the whole package
DataFrame-native was rejected — a user who already has arrays would pay for a
column store they do not use, and every algorithm would carry two code paths.

`arctic` is used by exactly two things: `ColumnTransformer`, which can select
columns by name, and loading. `samples/bkit/datasets.b` shows the shape of a
loader:

```bantu
$df = arctic.read_csv($path, {"header": false});
//   with no header the columns are col0, col1, ... -- zero-based
$X  = $df.to_ndarray(["col1", "col2"]);                     // numeric columns
$c  = $df.get("col0").strip().to_categorical().codes();     // a categorical one
```

Two rules worth stating because getting them wrong is quiet:

- **Code the train and test frames together.** Categorical codes come from the
  dictionary of the column they are built over, so coding two files separately
  gives the same string different codes. Concatenate, code, then split.
- **One ragged line types a whole column as text.** `adult.test` opens with
  `|1x3 Cross validator`, and the UCI files are delimited by `", "` while
  arctic splits on one character — so a numeric column arrives as `" 39"`.
  `strip()` then `cast("f64")` is the fix, and it is idempotent on a column
  that was already numeric.

---

## Things that will bite you

**`append` returns a length, not a list.** `$l = append($l, $v)` replaces your
list with a number. Call it for its effect.

**A field and a method cannot share a name.** One namespace, hence `fitted_`,
`params_`, `name_`, `task_` beside `fitted()`, `get_params()`, `name()`,
`task()`.

**`feature_importances_()` is the one accessor with a trailing underscore.**
It mirrors the scikit-learn attribute name people search for; every other
accessor drops it (`components()`, `labels()`, `coef()`).

**A full reduction returns a 0-d array handle, and every handle is truthy.**
`if (nd_sum($a, null, null))` is always true. Read it out:
`nd_get(nd_sum($a, null, null), 0)`.

**`str()` gives six significant digits.** Never assert on a stringified number;
use `nd_allclose` or a tolerance.

**numba's `nd_svd` returns `[U, S, V]`, not `[U, S, Vt]`.** NumPy returns `Vh`.
Getting it wrong is not loud: the shapes work and the components are merely
wrong.

**`nd_eigh` returns eigenvalues ascending**; PCA's components are descending.

**A scalar `0.0/0.0` raises in Bantu**, so a `NaN` has to come out of the array
layer — `nd_get(nd_sqrt(nd([-1.0], "f64"), null), 0)`.

**Seeding before generating data is not seeding before fitting.** An estimator
that draws (k-means++, bootstraps, SGD shuffles) reads the stream wherever it
has got to. To compare two fits, seed immediately before each.

---

## Measured

Every number here is from `samples/bkit/`, on one core of an Apple M-series
laptop, and **measured from a reloaded `.btsd` model** rather than from the one
that was just fitted.

| gate | dataset | target | measured |
|---|---|---|---|
| GBDT binary | adult, canonical test file | ≥ 87% accuracy, ≥ 0.92 AUC | **87.26%**, **0.9269** |
| GBDT regression | california housing | RMSE ≤ 0.50 | **0.4537** (R² 0.846) |
| Logistic regression | breast cancer (wdbc) | ≥ 97% accuracy | **97.37%** (AUC 0.9974) |
| k-means | synthetic blobs | centroids within 1e-6 | **8.7e-19** |
| PCA | synthetic, vs `eigh` of the covariance | 1e-10 | **8.3e-16** |
| Random forest | covertype, 50,000-row subset | ≥ 85% accuracy | **88.57%** (`max_features` 0.6) |

Timings, same machine:

| operation | size | time |
|---|---|---|
| load + encode adult | 48,842 × 14, from CSV | 157 ms |
| GBDT fit | 32,561 × 14, 100 rounds, depth 6 | 2.68 s (27 ms/round) |
| GBDT fit | 16,512 × 8, 200 rounds, depth 6 | 4.50 s (22 ms/round) |
| save + load | 100 rounds at depth 6 | 25 ms |
| logistic pipeline | 455 × 30, 10 IRLS iterations | 10 ms |
| k-means | 1,000 × 2, k = 4, `n_init` 10 | 24 ms |
| forest fit | 40,001 × 54, 25 × 7 = 175 trees, depth 30 | 209 s (429,441 nodes) |

---

Design: [`bkit-architecture.md`](bkit-architecture.md). Tutorial:
[`bkit-tutorial.md`](bkit-tutorial.md). Phase history:
[`../bkit-suite/ROADMAP.md`](../bkit-suite/ROADMAP.md).
