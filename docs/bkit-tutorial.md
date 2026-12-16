# bkit, from the beginning

A tutorial for bkit, Bantu's classical machine-learning library. It assumes you
can read Bantu and know what a mean is. It does not assume you have used
scikit-learn, though if you have, everything here will look familiar on purpose.

Every code block runs. The longer ones are in `samples/bkit/`, and the section
headings say which.

- [1. One estimator, end to end](#1-one-estimator-end-to-end)
- [2. The protocol](#2-the-protocol)
- [3. Splitting data honestly](#3-splitting-data-honestly)
- [4. Preprocessing, and the leak it prevents](#4-preprocessing-and-the-leak-it-prevents)
- [5. Pipelines](#5-pipelines)
- [6. Measuring: which number, and why](#6-measuring-which-number-and-why)
- [7. Cross-validation and search](#7-cross-validation-and-search)
- [8. Linear models](#8-linear-models)
- [9. Trees](#9-trees)
- [10. Gradient boosting](#10-gradient-boosting)
- [11. Forests](#11-forests)
- [12. Missing values](#12-missing-values)
- [13. Unsupervised: PCA, k-means, DBSCAN, mixtures](#13-unsupervised-pca-k-means-dbscan-mixtures)
- [14. Neighbours, naive Bayes and a linear SVM](#14-neighbours-naive-bayes-and-a-linear-svm)
- [15. Saving a model](#15-saving-a-model)
- [16. A real dataset, start to finish](#16-a-real-dataset-start-to-finish)
- [17. When it goes wrong](#17-when-it-goes-wrong)

---

## 1. One estimator, end to end

```bantu
include "bkit/linear.b" as lin;
include "bkit/metrics.b" as metrics;

nd_seed(1);
$X = nd_random_uniform([200, 2], 0.0 - 1.0, 1.0);
// y = 3*x0 - 2*x1 + 5, exactly
$y = nd_add(nd_subtract(
        nd_multiply(nd_ravel(nd_slice($X, [null, [0, 1, 1]])), 3.0, null),
        nd_multiply(nd_ravel(nd_slice($X, [null, [1, 2, 1]])), 2.0, null), null),
        5.0, null);

$m = lin.LinearRegression(true);
$m.fit($X, $y);
print(str(nd_to_list($m.coef())));     // [3, -2]
print(str($m.intercept()));            // 5
print(str($m.score($X, $y)));          // 1
```

Three things to notice, because they are true of all 37 estimators:

- **`lin.LinearRegression(true)`, not `new LinearRegression(true)`.** Every
  estimator is a factory function. (A `def Name()` shadows a `class Name` in
  Bantu, so the class is `_LinearRegression` and you never touch it.)
- **`fit` returns the estimator**, so `$m.fit($X, $y).predict($X)` chains.
- **`score` means something per task**: R² for a regressor, accuracy for a
  classifier. It exists so that cross-validation and grid search have a default.

Run `bantu run samples/bkit/01_estimators.b` for this with its edges.

---

## 2. The protocol

```bantu
$e = lin.Ridge(1.0, true);

$e.fit($X, $y);
$e.predict($X);          // or transform($X) for a transformer
$e.score($X, $y);
$e.get_params();         // a dict — a COPY
$e.set_params({"alpha": 0.5});
$e.clone();              // unfitted, same parameters, shares nothing
$e.name(); $e.task(); $e.fitted();
```

`base.protocol_check($est, $X, $y)` returns a list of violations, empty when
there are none. It is worth running on anything you write yourself.

Four promises that the rest of the library leans on:

**An unfitted estimator raises, by name.**

```bantu
// EXPECT-RAISES
lin.Ridge(1.0, true).predict($X);
// Ridge.predict: call fit first
```

**`set_params` checks the value, not just the key.** This matters because
`GridSearchCV` drives estimators entirely through `set_params` and never calls a
constructor — a grid containing `{"max_depth": 0}` would otherwise score a
one-node tree and report it as a candidate:

```bantu
// EXPECT-RAISES
lin.Ridge(1.0, true).set_params({"alpha": 0.0 - 1.0});
// Ridge: alpha must be >= 0, got -1
```

```bantu
// EXPECT-RAISES
lin.Ridge(1.0, true).set_params({"alfa": 0.5});
// Ridge.set_params: there is no parameter 'alfa'. It takes [alpha, fit_intercept].
```

A refused call changes nothing: the dict rolls back, so an estimator you catch
an error from is still the estimator you had.

**`clone()` shares nothing.** Fitting a clone cannot touch the original. Every
fold of every search is a clone, which is why the estimator you hand to
`GridSearchCV` is still usable afterwards.

**`nd_seed` is the whole of reproducibility.** No estimator carries RNG state.
Note what that means in practice: seeding before you *generate* data is not
seeding before you *fit*. An estimator that draws — k-means++, bootstraps, SGD
shuffles — reads the stream wherever it has got to.

```bantu
nd_seed(7);  $km1 = cluster.KMeans({"n_clusters": 4}); $km1.fit($X, null);
nd_seed(7);  $km2 = cluster.KMeans({"n_clusters": 4}); $km2.fit($X, null);
// identical, bit for bit
```

---

## 3. Splitting data honestly

```bantu
include "bkit/selection.b" as sel;

$sp = sel.train_test_split($X, $labels, 0.2, true, $labels);
//                                      ^     ^      ^
//                               test fraction |   stratify on
//                                          shuffle
print(str(nd_shape($sp.X_train)) + " " + str(nd_shape($sp.X_test)));
```

The fifth argument is the one people skip. With a rare class, an unstratified
split gives you test folds with 6 positives where the proportion says 8 — and
sometimes with none, at which point the metrics are undefined rather than bad.

Four splitters, all with the same `split(X, y, groups)` shape:

| use | when |
|---|---|
| `KFold(k, shuffle)` | nothing special about the rows |
| `StratifiedKFold(k, shuffle)` | classification, especially an imbalanced one |
| `GroupKFold(k)` | rows come in groups — patients, sessions, documents — and a group must not straddle the split |
| `TimeSeriesSplit(k)` | the rows are ordered in time and the test fold must come after the training fold |

`GroupKFold` is the one that silently inflates a score when it is missing: five
measurements from the same subject in the training fold and one in the test fold
means the model has already seen that subject.

```bantu
each ($fold in sel.GroupKFold(4).split($X, $y, $groups)) {
    $tr = $fold[0];  $te = $fold[1];       // index arrays
}
```

`samples/bkit/03_selection.b` asserts the guarantee rather than describing it:
zero groups appear in both halves of any fold.

---

## 4. Preprocessing, and the leak it prevents

The leak is this:

```bantu
// WRONG
$scaler = pre.StandardScaler(true, true);
$Z = $scaler.fit_transform($X, null);         // the whole dataset
$sp = sel.train_test_split($Z, $y, 0.3, true, null);
```

The mean and standard deviation the training rows were scaled by were computed
with the test rows contributing. Nothing errors; the score just comes out a
little too good, for as long as nobody checks it against new data.

```bantu
// RIGHT
$sp = sel.train_test_split($X, $y, 0.3, true, null);
$scaler = pre.StandardScaler(true, true);
$Ztr = $scaler.fit_transform($sp.X_train, null);
$Zte = $scaler.transform($sp.X_test);         // transform, NOT fit_transform
```

The transformers:

| | |
|---|---|
| `StandardScaler` | subtract the mean, divide by the standard deviation |
| `MinMaxScaler(lo, hi)` | squash to a range |
| `RobustScaler(ql, qh)` | median and IQR — use it when outliers would set the range |
| `MaxAbsScaler` | divide by the largest absolute value; keeps zeros at zero |
| `Normalizer(norm)` | per ROW, not per column: make each row a unit vector |
| `Binarizer(t)` | above the threshold is 1 |
| `OrdinalEncoder` | categories → 0..k-1 |
| `OneHotEncoder` | categories → one column each |
| `LabelEncoder` | the same, for `y` |
| `SimpleImputer(strategy, fill)` | fill missing values with a statistic |
| `PolynomialFeatures(d, inter, bias)` | products of features up to degree d |

A constant column has no spread, so its scale would be zero; bkit replaces a
zero scale with one rather than dividing by it. And `NaN` is **refused** by the
transformers that cannot represent it, with the offending column named — because
the next question is always which one.

---

## 5. Pipelines

A pipeline makes "fit the transformer on the training rows only" the default
rather than a discipline:

```bantu
include "bkit/base.b" as base;

$pipe = base.Pipeline([
    ["scale", pre.StandardScaler(true, true)],
    ["clf",   lin.LogisticRegression(1.0, true, 200, 1.0e-8)]
]);
$pipe.fit($sp.X_train, $sp.y_train);
$p = $pipe.predict_proba($sp.X_test);
```

`fit` walks the steps in order, calling `fit_transform` on all but the last and
`fit` on the last. `predict` and friends call `transform` on all but the last.
The test rows never reach a `fit`.

The pipeline forwards `predict`, `predict_proba`, `predict_log_proba`,
`decision_function`, `transform` and `score`, and tells you when the last step
cannot answer:

```
Pipeline.predict_proba: the final step "reg" is a Ridge, which has no
predict_proba(). A pipeline forwards only what its last step implements.
```

Parameters are addressed `step__param`, which is what makes a whole pipeline
searchable as one estimator:

```bantu
$gs = sel.GridSearchCV($pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0],
                               "scale__with_mean": [true, false]}, 5);
$gs.fit($sp.X_train, $sp.y_train);
print(str($gs.best_params()));    // {clf__C: 10, scale__with_mean: true}
```

`$pipe.get_step("clf")` reaches a fitted step when you want its coefficients or
its iteration count. For different preprocessing on different columns, use
`compose.ColumnTransformer`, which takes `[name, estimator, columns]` triples
and a `remainder` of `"drop"` or `"passthrough"`.

---

## 6. Measuring: which number, and why

```bantu
include "bkit/metrics.b" as metrics;

metrics.accuracy_score($y_true, $y_pred);
metrics.f1_score($y_true, $y_pred, "macro");     // null, micro, macro, weighted
metrics.roc_auc_score($y_true, $y_score);        // a SCORE, not a label
metrics.log_loss($y_true, $y_prob, null);        // the full [n, k] probabilities
metrics.root_mean_squared_error($y_true, $y_pred);
metrics.r2_score($y_true, $y_pred);
print(metrics.classification_report_text(
          metrics.classification_report($y_true, $y_pred, null)));
```

Three rules worth internalising:

**Accuracy is meaningless without the base rate.** On adult, 76.4% of people
earn ≤ $50K, so a model that always says "no" scores 76.4%. The gate is 87%
because 76% is the floor, not zero.

**A threshold metric and a ranking metric answer different questions.**
`accuracy_score` and `f1_score` take labels — they measure the model *and* the
0.5 threshold together. `roc_auc_score` and `average_precision_score` take
scores, and measure only the ranking. A model with a bad threshold and a good
ranking is one line of code from being useful; the reverse is not.

**`log_loss` is what the booster actually minimises**, which is why early
stopping scores it rather than accuracy: accuracy is a step function of the
scores, so it plateaus while the model is still improving and would stop a run
that had not finished.

---

## 7. Cross-validation and search

One split gives you one number with no error bar:

```bantu
$scores = sel.cross_val_score($est, $X, $y, 5);
print(str(nd_to_list($scores)));
//  [0.979, 0.973, 0.985, 0.987, 0.983]
print(str(nd_get(nd_mean($scores, null, null), 0)) + " +- "
    + str(nd_get(nd_std($scores, null, null), 0)));
```

`cross_validate` returns `{test_score, fit_time_ms, estimators, n_splits}` when
you want the models or the timings too. Both take an integer, which means
`KFold`, or a splitter you built yourself.

```bantu
$gs = sel.GridSearchCV($est, {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0]}, 5);
$gs.fit($X, $y);
$gs.best_params(); $gs.best_score(); $gs.best_estimator();
each ($row in $gs.cv_results()) {
    print(str($row.params) + "  " + str($row.mean_test_score));
}
```

The search refits the best candidate on **all** the data at the end — the fold
models each saw only k-1/k of the rows, and the model you want is the one
trained on everything. `RandomizedSearchCV($est, $grid, $n_iter, $cv)` samples
the grid instead of enumerating it, without replacement, so `n_iter` at or above
the grid size is exhaustive rather than full of repeats.

For importance that does not depend on the model's internals:

```bantu
$imp = sel.permutation_importance($m, $X_test, $y_test, 10, null);
print(str(nd_to_list($imp.importances_mean)));
```

It shuffles one column at a time and measures the drop in score. It does **not**
refit — that is the definition, not a shortcut — so it answers "what does this
fitted model use", not "what would a model trained without this column lose".

---

## 8. Linear models

```bantu
lin.LinearRegression(true);                      // fit_intercept
lin.Ridge(1.0, true);                            // alpha, fit_intercept  (L2)
lin.Lasso(0.1, true, 1000, 1.0e-6);              // + max_iter, tol       (L1)
lin.ElasticNet(0.1, 0.5, true, 1000, 1.0e-6);    // alpha, l1_ratio, ...
lin.LogisticRegression(1.0, true, 200, 1.0e-8);  // C, fit_intercept, ...
// alpha, eta0, max_epochs, batch_size, fit_intercept, tol, schedule, power_t
lin.SGDRegressor(1.0e-4, 0.01, 50, 32, true, 1.0e-6, "invscaling", 0.25);
lin.SGDClassifier(1.0e-4, 0.01, 50, 32, true, 1.0e-6, "invscaling", 0.25);
```

`alpha` is a penalty: bigger means more shrinkage. `C` is an **inverse** penalty,
as in scikit-learn: bigger means less. They go in opposite directions and that is
nobody's fault but history's.

Ridge shrinks every coefficient; Lasso drives some to exactly zero, which is a
feature-selection story as much as a regularisation one. ElasticNet interpolates
(`l1_ratio` 1 is Lasso, 0 is Ridge).

Every fit goes through `nd_lstsq` on the design matrix. bkit never forms `X'X`,
and the suite measures why: on one conditioned problem the maximum coefficient
error is **1.2e-9 through lstsq and 2.8e-3 through `X'X`**. The intercept is a
column of ones and is excluded from the penalty — shrinking it moves the whole
fit towards zero rather than regularising anything.

`n_iter()` and `converged()` exist on the iterative ones, and they are worth
reading. A Lasso that stopped at `max_iter` without converging has coefficients
that are *wrong*, not approximate.

---

## 9. Trees

```bantu
include "bkit/tree.b" as tree;
$t = tree.DecisionTreeRegressor(6, 5, null, null, null, null);
//   max_depth ^  ^ min_samples_leaf  ^ max_bins, reg_lambda, gamma, min_child_weight
$t.fit($X, $y);
print(str($t.depth()) + " deep, " + str($t.n_leaves()) + " leaves");
print(str(nd_to_list($t.feature_importances_(null))));   // "gain" or "split"
```

bkit's trees are **histogram-based**: each feature is quantised to at most 256
bins once, and every split is chosen by scanning a histogram rather than by
sorting values. That is what makes a tree over a million rows tractable in an
interpreted language, and it is also the one thing that differs from a textbook
tree — a split lands on a bin edge.

Two differences from scikit-learn worth knowing:

- **Multiclass is one-vs-rest** — one tree per class, argmax to predict — rather
  than a single tree with a multiclass criterion.
- **The criterion is a regularised gain**, which for regression *is* variance
  reduction and for binary classification is proportional to Gini decrease. One
  criterion serves both, and it is the same one the booster uses.

A single deep tree memorises: 20 levels over 16,000 rows is 1,478 leaves, and
its test error is worse than an 8-level tree's. That is not a flaw to fix, it is
what ensembles are for.

---

## 10. Gradient boosting

This is the part of bkit that is not a port of anything — a histogram booster in
the xgboost/lightgbm family.

```bantu
include "bkit/ensemble.b" as ens;

$m = ens.GradientBoostingRegressor({
    "n_estimators":  200,     // rounds
    "learning_rate": 0.1,     // shrinkage
    "max_depth":     6,
    "min_samples_leaf": 20,
    "reg_lambda":    1.0
});
$m.fit($sp.X_train, $sp.y_train);
```

The parameters arrive as a dict because there are fourteen of them. The three
that matter most, in order: `n_estimators`, `learning_rate`, `max_depth`.

**Rounds and learning rate trade against each other.** Measured on the synthetic
problem in `samples/bkit/04_boosting.b`, whose noise floor is 0.1:

| rounds | lr | train RMSE | test RMSE | time |
|---|---|---|---|---|
| 10 | 0.1 | 0.403 | 0.395 | 112 ms |
| 50 | 0.1 | 0.110 | 0.126 | 533 ms |
| 200 | 0.1 | 0.084 | 0.111 | 1.13 s |
| 600 | 0.03 | 0.083 | 0.110 | 3.79 s |

More rounds with a smaller step is the same model for more money, up to a point;
what you are buying past round 200 here is 0.001 of RMSE. Note the train column
dropping below the noise floor: that is memorisation, and the test column is
where you see it stop paying.

**Let it find the round for you:**

```bantu
$m = ens.GradientBoostingRegressor({"n_estimators": 2000, "learning_rate": 0.05,
                                    "n_iter_no_change": 20, "tol": 1.0e-5,
                                    "validation_fraction": 0.15});
$m.fit($X, $y);
print("stopped at " + str($m.n_rounds()) + ", best " + str($m.best_round()));
// stopped at 330, best 310
```

The validation fold is split **before** binning: choosing bin edges with rows the
model is then scored on is a quieter leak than training on them, because it
inflates the stopping round rather than the score.

`staged_predict($X)` gives the prediction after every round, which is how the
table above was built. `feature_importances_("gain")` and `("split")` differ,
and the difference is informative: on a problem with three real and two noise
columns, gain gives the noise columns 4e-5 while split count gives them 1.2% —
a noise feature gets chosen occasionally and contributes nothing when it is.

---

## 11. Forests

```bantu
$f = ens.RandomForestClassifier({"n_estimators": 100, "max_depth": 12,
                                 "max_features": "sqrt"});
$f = ens.ExtraTreesClassifier({"n_estimators": 100});
```

A forest is `n_estimators` independent trees on bootstrap samples, averaged. In
bkit the averaging happens in **probability space** — `predict_proba` averaged,
then argmax — because a majority vote over hard labels throws away every tree's
confidence.

`max_features` is drawn **per node**, not per tree. Per-tree sampling is a
random *subspace* ensemble and measurably worse: with 6 features and 2 drawn,
two thirds of the trees never see an informative feature at all.

**`max_features` is also the forest parameter most worth tuning, and the default
is not always right.** On covertype, where 44 of 54 columns are binary
indicators, `"sqrt"` (7 features) scores 83.6% and 0.6 (32 features) scores
88.6% — the same forest, the same trees, the same split.

`ExtraTrees` draws one random threshold per candidate feature instead of
scanning every bin: faster, more variance reduction, a little less fit. Its
`bootstrap` default is **false**, which is Geurts et al.'s choice and not an
oversight: the randomness is already in the thresholds, so resampling the rows
as well mostly removes training data.

---

## 12. Missing values

Two strategies, and they are not equivalent.

```bantu
// 1. impute, for the estimators that need complete data
$imp = pre.SimpleImputer("median", null);
$pipe = base.Pipeline([["impute", $imp],
                       ["scale",  pre.StandardScaler(true, true)],
                       ["clf",    lin.LogisticRegression(1.0, true, 200, 1.0e-8)]]);

// 2. hand the NaN to a booster or a tree, which learns a direction for it
$m = ens.GradientBoostingClassifier({"n_estimators": 100, "max_depth": 6});
$m.fit($X_with_nan, $y);
```

The second is strictly more informative: `NaN` goes to a bin of its own, and
every split learns which side missing rows belong on — which is XGBoost's
sparsity-aware behaviour. Imputing first throws that away, and "missing" is
often a fact about the world rather than an absence of data.

In Bantu a scalar `0.0/0.0` raises, so a `NaN` has to come out of the array
layer:

```bantu
$NAN = nd_get(nd_sqrt(nd([0.0 - 1.0], "f64"), null), 0);
```

---

## 13. Unsupervised: PCA, k-means, DBSCAN, mixtures

```bantu
include "bkit/decompose.b" as decompose;
$p = decompose.PCA(3);              // or 0.95: "enough for 95% of the variance"
$Z = $p.fit_transform($X, null);
print(str(nd_to_list($p.explained_variance_ratio())));
```

PCA goes through the SVD of the centred matrix. `TruncatedSVD` is the same
without the centring, which is what makes it usable on sparse data where
centring would destroy the sparsity.

```bantu
include "bkit/cluster.b" as cluster;
$km = cluster.KMeans({"n_clusters": 3, "n_init": 10});
$km.fit($X, null);
$km.cluster_centers(); $km.labels(); $km.inertia();
```

**Inertia always falls as k rises** — it is not a model-selection score. On
three blobs: k=2 gives 6,884, k=3 gives 468, k=4 gives 416, k=5 gives 367. The
elbow is where the drop stops being large, and that is a judgement, not a
minimum.

k-means assumes round, comparable clusters. On two concentric rings it scores
53% purity, where DBSCAN scores 100%:

```bantu
$db = cluster.DBSCAN({"eps": 0.35, "min_samples": 5});
$db.fit($X, null);
$db.labels(); $db.n_clusters(); $db.n_noise();
```

DBSCAN finds the number of clusters itself, labels outliers as noise, and has
**no `predict`** — it labels the rows it saw and builds no model to apply to new
ones.

```bantu
$gm = cluster.GaussianMixture({"n_components": 3, "n_init": 10});
$gm.fit($X, null);
$gm.predict_proba($X);       // responsibilities, not labels
$gm.lower_bound();
```

**`n_init` is not decoration.** EM climbs to a *local* optimum from a starting
point that is one k-means run, which has local optima of its own. From one seed,
`n_init: 1` on three separated blobs converges — confidently, in fewer
iterations — on weights (0.667, 0.169, 0.165) with a lower bound of −3.78, where
`n_init: 10` finds (1/3, 1/3, 1/3) at −2.99. Both report `converged() == true`.
The lower bound is the only thing that distinguishes them from inside the
algorithm.

---

## 14. Neighbours, naive Bayes and a linear SVM

```bantu
include "bkit/neighbors.b" as nbr;
$knn = nbr.KNeighborsClassifier({"n_neighbors": 5, "weights": "distance"});
$nb  = nbr.GaussianNB({"var_smoothing": 1.0e-9});
$svc = nbr.LinearSVC({"C": 1.0});
```

kNN has no model: `fit` stores the data and `predict` searches it, so the cost
is in the query and the payload is the training set. Scale the features first —
a distance over unscaled columns is a distance over whichever column has the
biggest units.

The naive Bayes models work in log space and never form a product of
probabilities: a product of a few hundred probabilities underflows to exactly
zero, and an argmax over zeros returns class 0 for every row. `alpha` and
`var_smoothing` are mandatory, not decorative — with `alpha = 0`, one unseen
token makes a whole class impossible for every row containing it.

`LinearSVC` solves the L2-regularised squared hinge by Newton over the active
set. It has `decision_function` and `margin()` but no `predict_proba`: an SVM's
answer is a margin, and turning it into a probability needs a calibration step
that bkit does not pretend to have done.

---

## 15. Saving a model

```bantu
include "bkit/persist.b" as persist;
persist.save($m, "model.btsd");
$back = persist.load("model.btsd");
print(str(persist.peek("model.btsd")));
```

A loaded model is **fitted on arrival** and predicts bit-identically to the one
that was saved. Check it that way, as bytes:

```bantu
$same = (nd_tobytes($m.predict($X)) == nd_tobytes($back.predict($X)));
```

A tolerance would pass a model whose parameters came back to six significant
digits, which is the failure mode worth catching: it looks right for months and
then disagrees with the numbers you published.

Pipelines and ColumnTransformers save recursively — a child's arrays are
namespaced under its step key:

```
arrays in the file: [scale/center, scale/scale, clf/W, clf/classes]
```

A 200-round booster at depth 6 is 203 arrays and 0.78 MiB, saved in 22 ms.

---

## 16. A real dataset, start to finish

`samples/bkit/gate_adult.b`, in outline: the UCI adult census, its canonical
train/test split, and the question "does this person earn more than $50,000".

```bantu
// NEEDS-DATASETS: bash samples/bkit/get_datasets.sh
$d = ds.adult();              // 32,561 train / 16,281 test, 14 features
nd_seed(20261216);
$m = ens.GradientBoostingClassifier({"n_estimators": 100, "learning_rate": 0.1,
                                     "max_depth": 6, "min_samples_leaf": 20,
                                     "reg_lambda": 1.0});
$m.fit($d.X_train, $d.y_train);
persist.save($m, $CKPT);
$back = persist.load($CKPT);       // every number below comes from the FILE
$pred = $back.predict($d.X_test);
$prob = nd_ravel(nd_slice($back.predict_proba($d.X_test), [null, [1, 2, 1]]));
```

```
base rate: 23.6% earn > $50K, so predicting "no" scores 76.4%
fit:       100 rounds, depth 6, lr 0.1   (2678 ms, 26.8 ms/round)
accuracy:  87.26%
ROC-AUC:   0.9269
log loss:  0.2780

       class  precision   recall       f1  support
           0      0.894    0.946    0.919    12435
           1      0.784    0.635    0.702     3846

gain importance: capital_gain 0.216, marital_status 0.182,
                 relationship 0.168, education_num 0.152, age 0.094
```

Read the report, not the accuracy. Recall on the positive class is 0.635: the
model misses a third of the people who do earn more than $50K, which at a
23.6% base rate is what 87% accuracy actually buys. If those misses are what
your application cares about, the threshold — or the metric you tuned — is the
next thing to change, not the model.

The six features the booster leans on are the ones a person would pick, which
is the cheapest sanity check there is: a model whose top feature is a row id has
told you something about your loader, not about income.

---

## 17. When it goes wrong

**The score is suspiciously good.** In order of likelihood: a leak from fitting
a transformer before splitting (§4); a group straddling the split (§3); a column
that encodes the answer — a record id that correlates with the label, a
"processed_date" that only exists for closed cases.

**`append` returns a length.** `$l = append($l, $v)` replaces your list with a
number. Call it for its effect.

**A full reduction is a 0-d array handle, and every handle is truthy.**
`if (nd_sum($a, null, null))` is always true. Read it out with `nd_get(...)`.

**`str()` gives six significant digits.** Never compare stringified numbers; use
`nd_allclose` or a tolerance.

**numba's `nd_svd` returns `[U, S, V]`, not `[U, S, Vt]`** — NumPy returns `Vh`.
The shapes work either way, which is what makes it expensive to get wrong.

**An iterative fit that hit `max_iter` is wrong, not approximate.** Check
`converged()`.

**A clustering always returns labels.** They always look like a result. Ask what
would have had to be true for them to be wrong, and then check that.

---

Reference: [`bkit.md`](bkit.md). Design:
[`bkit-architecture.md`](bkit-architecture.md). Runnable versions of everything
here: `samples/bkit/`.
