# Stage 3 — `bkit`: classical machine learning

A scikit-learn-shaped package with an xgboost/lightgbm-class gradient-boosting
implementation inside it. Phases **K0–K12** in
[`../bkit-suite/ROADMAP.md`](../bkit-suite/ROADMAP.md); decisions in
[`../bkit-suite/DECISIONS.md`](../bkit-suite/DECISIONS.md). Context:
[`ecosystem-architecture.md`](ecosystem-architecture.md).

**Why this package matters more than its position suggests.** Most production
tabular machine learning is gradient-boosted trees, not deep learning, and
`btorch` cannot do it at all. `bkit` is where the commercially valuable work
is, and it is also the package that defines the estimator protocol every later
package conforms to ([C1]).

---

## 1. Module layout

One package, twelve files. The split is by what a user imports together, and
`base.b` is deliberately tiny so `btext` can depend on it without pulling in
GBDT ([E12]) — or, as `compose.b` shows, without pulling in `arctic` ([K37]).

| file | contains |
|---|---|
| `base.b` | the estimator protocol and nothing else |
| `preprocess.b` | scalers, encoders, imputers, polynomial features |
| `selection.b` | splits, K-fold, cross-validation, grid/randomised search |
| `metrics.b` | classification, regression and ranking metrics |
| `linear.b` | linear/ridge/lasso/elastic-net, logistic regression |
| `compose.b` | `ColumnTransformer` — the only file that knows `arctic` exists |
| `tree.b` | decision trees over the `tree_` family |
| `ensemble.b` | random forest, extra trees, **gradient boosting** |
| `cluster.b` | k-means, DBSCAN, Gaussian mixture |
| `decompose.b` | PCA, truncated SVD |
| `neighbors.b` | kNN classifier/regressor; naive Bayes; SVM |
| `persist.b` | `.btsd` save/load with `kind: "bkit.estimator"` |

---

## 2. The estimator protocol

Defined in `base.b`, implemented by everything in `bkit`, and by `btext`'s
vectorizers so they drop into a `Pipeline`.

```bantu
class Estimator {
    def init()                    { this.fitted_ = false; this.params_ = {}; }
    def fit($X, $y)               { throw "bkit: fit not implemented"; }
    def predict($X)               { throw "bkit: predict not implemented"; }
    def get_params()              { return this.params_; }
    def set_params($d)            { /* merge, invalidate fitted_ */ return this; }
    def clone()                   { throw "bkit: clone not implemented"; }

    // provided in terms of `this`, so subclasses inherit them for free
    def fit_transform($X, $y)     { this.fit($X, $y); return this.transform($X); }
    def score($X, $y)             { /* per task type */ }
    def _check_fitted($who)       { if (!this.fitted_) { throw $who + ": call fit first"; } }
}
```

### 2.1 Two Bantu constraints that shaped this

**`super.method()` does not work** — it lexes and parses, then fails with
`Undefined variable: super` (btorch A4, still deferred). Only `super($args)`
for the constructor works. So the base class shares code through `this`, never
through children calling up. `fit_transform` above is written in terms of
`this.fit`/`this.transform` and inherits cleanly; a design where
`StandardScaler.fit` called `super.fit()` would not have worked at all.

**`clone()` must be implemented per estimator.** A base-class `clone` would
need to construct a fresh instance of the *subclass*, and Bantu has no
reflective constructor. So each estimator writes
`def clone() { return new Ridge(this.params_.alpha, ...); }`. Three lines of
boilerplate, and it cannot silently share fitted state.

### 2.2 Why `clone()` is not optional

Cross-validation must refit from scratch on every fold. Reusing a fitted
estimator across folds leaks the test fold into training and still produces a
plausible — just inflated — score. That is the same class of failure as btorch's
B10 ("a falling loss is not evidence"): a wrong answer that looks right.

So `cross_val_score` clones before every fit, and a test asserts that
**a fitted estimator's coefficients are unchanged after being passed through
cross-validation**, which is the observable signature of the bug.

---

## 3. Preprocessing — the shape of every transformer

Eleven estimators over two shared base classes, and they are the first
implementers of the protocol, so
the decisions here set the pattern the other nine files follow.

### 3.1 Statistics are `(1, d)` arrays, and `transform` is one broadcast

Every column-wise transformer stores its fitted statistics as arrays of shape
`(1, d)` — `keepdims` true on the reduction that produced them — so `transform`
is two whole-array kernel calls:

```bantu
nd_divide(nd_subtract($X, this.center_, null), this.scale_, null)
```

No Bantu-level loop over columns and none over rows. This is not a
micro-optimisation: the interpreter is a tree-walker, so a per-element loop in
Bantu is three orders of magnitude off a kernel, and a scaler is on the hot
path of every fit in the package.

### 3.2 Four scalers, one `transform` [K11]

`StandardScaler`, `MinMaxScaler`, `RobustScaler` and `MaxAbsScaler` differ
**only in the two numbers they compute**:

| estimator | `center_` | `scale_` |
|---|---|---|
| `StandardScaler` | mean | standard deviation (population, `ddof=0`) |
| `MinMaxScaler` | `min − lo·scale` | `(max − min) / (hi − lo)` |
| `RobustScaler` | median | IQR (`q75 − q25`) |
| `MaxAbsScaler` | 0 | max(\|x\|) |

So `_ScalerBase` holds `transform`, `inverse_transform`, the feature-count
guard and the `NaN` refusal, and each subclass overrides `fit` alone. The
round-trip gate — `inverse_transform(transform(x)) == x` to 1e-12 — therefore
tests one implementation four times instead of four implementations once.

This works **because of** the constraint in §2.1: a child's method body refers
to `this.center_`, never to `super.transform()`, so inheritance in the one
direction Bantu supports is enough.

### 3.3 A zero-variance column gets scale 1 [K15]

A constant column has standard deviation, range, IQR and max-abs all zero, and
dividing by it yields `NaN` for every row — silently, because `NaN` is a
perfectly good `f64`. Every scaler therefore passes its scale through

```bantu
this.scale_ = nd_where(nd_equal($s, 0.0, null), 1.0, $s);
```

which is scikit-learn's handling and has a property worth stating: the column
transforms to `x − center` = exactly 0, and `inverse_transform` adds `center`
back, so **the round-trip is exact on a constant column too**. An error here
would have been defensible; a `NaN` would not.

### 3.4 The feature-count guard is load-bearing, not decorative [K12]

`transform` on a matrix with a different number of columns than `fit` saw must
raise. In NumPy this is caught for you often enough by accident; here it is
caught **never**, because `(n, 1)` against a stored `(1, d)` statistic
**broadcasts** and returns a perfectly well-formed `(n, d)` matrix of nonsense.
Every transformer records `n_features_` at fit and checks it, and the check is
in `_ScalerBase` so it cannot be forgotten by one of four.

### 3.5 Encoders map through `searchsorted`, not a dict [K13]

The obvious encoder keeps a Bantu dict from category to code and loops over
every row. That is O(n) interpreter steps per column and it cannot see a
missing dtype.

Instead: `nd_unique` gives the sorted categories, and `nd_searchsorted` maps a
whole column of values to codes in one native O(n log k) call. The
unseen-category check falls out of the same call rather than needing a second
pass — clamp the returned positions into range, `nd_take` the category each one
landed on, and compare it to the input. A mismatch *is* an unseen value:

```bantu
$pos  = nd_searchsorted($cats, $col, null);
$safe = nd_clip($pos, 0, len($cats) - 1, null);
$hit  = nd_equal(nd_take($cats, $safe, 0), $col, null);   // false => unseen
```

`handle_unknown` then chooses between raising (naming the column and the value)
and mapping to a documented slot, and both branches are the same two kernels.

### 3.6 The mode is a run-length on a sorted column [K16]

`SimpleImputer(strategy="most_frequent")` needs the most common value per
column. Counting each unique value costs O(k·n) with a Bantu loop per unique.
Sorting instead makes it native end to end: the run boundaries are
`nd_nonzero(nd_diff(sorted) != 0)`, the run lengths are `nd_diff` of those
boundaries, and `nd_argmax` picks the longest. O(n log n) in kernels, with the
only Bantu loop being over columns.

Ties go to the smaller value, because the column is sorted ascending and
`nd_argmax` returns the first maximum — the same rule scikit-learn gets from
`scipy.stats.mode`.

### 3.7 `NaN` statistics are an error, not a smaller sample [K14]

The four scalers **refuse** a `NaN` anywhere in `X`, naming the column and
pointing at `SimpleImputer`. scikit-learn instead computes its statistics
`NaN`-aware and leaves the `NaN` in place.

The reason for the difference is concrete rather than philosophical: numba has
`nd_nanmean`, `nd_nansum`, `nd_nanmin` and `nd_nanmax`, and **no** `nanvar`,
`nanstd`, `nanmedian` or `nanquantile`. Three of the four scalers need exactly
those. Supporting `NaN` in `StandardScaler` and `MinMaxScaler` while
`RobustScaler` quietly produced `NaN` would be the worst of the three options —
a surface that looks uniform and is not.

`SimpleImputer` of course accepts `NaN`; it is the one transformer whose job it
is. An **all**-`NaN` column raises there too, because the alternative is a
statistic computed from no data at all.

**Forward path:** `nd_nanvar`, `nd_nanstd` and `nd_nanquantile` are a small
addition to numba's reduction surface — the Welford and selection kernels are
already written and already thread. When they land, the scalers can follow
scikit-learn and this decision becomes a one-line change in `_ScalerBase`.

### 3.8 `PolynomialFeatures` enumerates in scikit-learn's order

The column order is not free: a model trained on one ordering and scored
against another is wrong in a way no test of column *counts* detects. The
enumeration is combinations-with-replacement of feature indices, degree by
ascending degree, which for `d=2, degree=2, include_bias=true` gives

```
[1, x0, x1, x0², x0·x1, x1²]
```

and the test asserts that list, not its length.

The enumerator is CPython's `itertools` algorithm — hold one index vector, emit
a snapshot, advance the rightmost index that can still move — with one addition:
**the emit loop is bounded by the exact combination count** and raises when it
is passed. The advance rule and the index cap must agree for the loop to
terminate, and they are written in two places; mutation-testing this file turned
one mutant of the advance rule into a four-minute hang with no output. A hang is
a worse failure than a wrong answer, and the bound doubles as a statement of
what the enumeration is supposed to produce.

The snapshot is not optional either. Bantu lists are references, so appending
the working vector itself gives a result in which every entry is the same list,
holding whatever the vector ended up as.

---

## 4. Model selection — splitting, and the one thing that must not leak

### 4.1 A splitter is not an estimator [K20]

`KFold` has nothing to fit and nothing to predict. Forcing it through the
estimator protocol would mean `fit`, `predict`, `transform`, `score` and
`clone` all raising on every splitter in the file, and a `protocol_check` that
has to be told to skip five of its seven assertions.

So splitters get their own three-method protocol, and their own check:

```bantu
def get_n_splits()                 // how many folds
def split($X, $y, $groups)         // a list of [train_idx, test_idx]
def partitions()                   // do the test folds cover 0..n-1 exactly?
```

`partitions()` exists because the invariant is not the same for all of them.
`KFold`, `StratifiedKFold` and `GroupKFold` partition the data exactly — every
index in exactly one test fold. `TimeSeriesSplit` does **not**: the earliest
rows are never tested, which is the point of it. A single check that asserted
exhaustiveness for everything would have to exempt `TimeSeriesSplit` by name,
and the next splitter added would be exempted by whoever adds it.

`splitter_check` lives in `selection.b` for the same reason `protocol_check`
lives in `base.b` ([K17]): one definition of the contract, inherited by
everything that comes later.

### 4.2 Splitters return index arrays, not data [K19]

`split` yields `[train_idx, test_idx]` as `i64` arrays, never `X_train`/`X_test`.

Three things follow, and the third is the one that mattered:
* a 5-fold split of a 1M × 100 matrix copies the data **zero** times instead of
  five;
* `cross_val_score` can hand the same indices to `nd_take` once per fold;
* **the invariants become checkable.** "No group appears in two folds" and
  "every index is tested exactly once" are statements about indices. Given only
  `X_train` matrices you would have to search for rows.

### 4.3 A permutation is `argsort` of random keys [K18]

```bantu
nd_argsort(nd_random_uniform([$n], 0.0, 1.0), null)
```

Two kernel calls. The alternative — Fisher–Yates in Bantu — is `n` interpreter
iterations and `n` separate RNG draws, which for a 1M-row shuffle is the
difference between milliseconds and minutes, and the interpreter's C-style
`for` silently stops at 100,000 iterations anyway.

It also delegates to the one RNG ([C4]) without touching it: `nd_random_uniform`
draws from `nd_seed`'s stream, so the same seed gives the same permutation and
nothing in `bkit` carries RNG state of its own.

*The honest caveat:* `argsort` of **distinct** keys is a uniform permutation.
Two equal f64 keys are broken by index, which is a negligible bias — at n = 1M
the chance of any collision is about 1 in 10,000, and a collision perturbs one
adjacent pair.

### 4.4 No `random_state` on a splitter, and what that forces [K21]

scikit-learn's splitters take a `random_state`. `bkit`'s do not: reproducibility
comes from seeding **once**, at the top of the program, which is already how
`numba` and `btorch` work ([C4]). A per-splitter seed would have to call
`nd_seed` to take effect, and that clobbers the global stream for everything
downstream — a model drawing its initial weights after a grid search would get a
stream determined by the splitter's seed. That is precisely the
"each package seeds separately" failure C4 exists to prevent.

The consequence is not a limitation, it is a requirement that was needed anyway:
**`cross_val_score` and `GridSearchCV` materialise their splits once and reuse
them for every candidate.** Re-splitting per candidate with a shuffled splitter
would compare candidates on *different folds*, so the winner would be partly a
draw of the RNG. With the splits fixed, a difference in score is a difference in
the parameters.

### 4.5 The fold-size rule is stated, not implied [K22]

With `n` rows and `k` folds, the first `n mod k` folds get `floor(n/k) + 1` rows
and the rest get `floor(n/k)`. This is scikit-learn's rule and it is written
down because "balanced folds" has several reasonable definitions and a different
one silently changes every cross-validated score a user compares against a
Python baseline.

`StratifiedKFold` applies the same rule **per class**, and rotates the starting
fold from one class to the next. Without the rotation every class puts its extra
sample in fold 0, so with three classes each having one extra, fold 0 is three
rows larger than the last — each class is still balanced to ±1, but the folds
are not. The rotation is a one-line accumulator and it is the difference between
"stratified" and "stratified and balanced".

### 4.6 `train_test_split` returns a named dict, not four positionals

```bantu
$s = sel.train_test_split($X, $y, 0.25, true, null);
$s.X_train    $s.X_test    $s.y_train    $s.y_test
```

scikit-learn's `X_train, X_test, y_train, y_test = train_test_split(...)` is
famously easy to get wrong — the order interleaves the two variables rather than
grouping them, and swapping two of them produces a working program that trains
on the test set. In Bantu the call would have to be indexed as `$r[2]` and
`$r[3]`, which is worse still. Named fields cost nothing and cannot be
transposed.

### 4.7 A mistyped parameter is an error [K24]

Found while designing this phase, fixed in `base.b`: `set_params` accepted any
key and added it to `params_`. So `GridSearchCV` over a grid with a mistyped
key — `with_men` for `with_mean` — ran every candidate with identical settings,
scored them identically, and reported a best configuration it had never tried.

`set_params` now refuses a key `get_params()` does not already hold, and names
the ones it takes. Presence is tested with `keys()` rather than `== null`,
because a parameter may legitimately *hold* null: `OrdinalEncoder`'s
`unknown_value` does, so a null read cannot tell "absent" from "set to null".

`GridSearchCV` validates the whole grid against the estimator **before** the
first fit, so a typo costs a message instead of a few minutes of fitting.

---

## 5. Metrics — one confusion matrix, and where the zeros are

### 5.1 `metrics.b` depends on nothing but numba

Not even on `base.b`. Nothing in the file is an estimator: they are pure
functions of two arrays, so the estimator protocol has nothing to say about
them and tier 3 does not apply.

Keeping it dependency-free is the same decision as [K7] for `base.b` and for the
same reason: a user who wants `f1_score` should not import scalers, splitters
and a gradient booster to get it. It also means `base.b`'s `score()` does **not**
delegate here — it keeps its two inlined formulas, because the dependency would
have to run the other way and `base.b` is the file everything else depends on.

### 5.2 Every classification metric is a view of one confusion matrix [K26]

`precision_recall_fscore_support` computes the matrix once and reads everything
off it:

```
tp = diag(cm)        fp = colsum(cm) − diag       fn = rowsum(cm) − diag
support = rowsum(cm)
```

`precision_score`, `recall_score`, `f1_score` and `classification_report` all
call it rather than recomputing. So the **zero-division rule lives in one
place**, and a class that never appears cannot be handled one way by `precision`
and another way by `f1`.

The matrix itself is built without a loop over samples: encode both label
arrays to codes `0..k−1`, form `true_code · k + pred_code`, and
`nd_bincount(..., k·k)` reshaped to `(k, k)`. Three kernel calls for any number
of rows.

### 5.3 A zero-support class scores 0, and the test proves it [K27]

A class present in `y_true` but never predicted has `tp + fp = 0`, so precision
is `0/0`. A class never present but sometimes predicted has `tp + fn = 0`, so
recall is. `f1` is `0/0` whenever `precision + recall = 0`.

All three yield **0**, which is scikit-learn's `zero_division=0` default. The
alternative — `NaN` — propagates into the macro average and turns one absent
class into a `NaN` for the whole model, which is the silent-wrong-answer shape
this package exists to avoid. An error was the other option and is too strict:
a class missing from one cross-validation fold is normal.

The test includes a 3-class case with a class that is in `y_true` and never
predicted, **and** a class predicted but never true, and asserts the macro
average is a finite number computed from the zeros rather than around them.

### 5.4 The curves emit one point per *distinct* threshold [K28]

This is what "handling ties" means, and it is not a detail. With scores
`[0.8, 0.8, 0.8]` and labels `[1, 0, 1]`, a curve that advanced one sample at a
time would trace a staircase through points that no threshold can actually
produce — and the area under that staircase depends on the order the equal
scores happened to arrive in. The AUC would change when the input was shuffled.

So after sorting by score descending and taking cumulative true and false
positives, a point is emitted only at the **end of each run of equal scores**:
the run boundaries are `nd_nonzero(nd_diff(sorted_scores) != 0)` plus the last
index — the same construction the mode uses in [K16].

`roc_auc_score` is then the **trapezoid** over `(fpr, tpr)`.
`average_precision_score` is deliberately **not**: it is the step sum
`Σ (R_n − R_{n−1}) · P_n`. Those two give different numbers on the same curve,
scikit-learn uses exactly this pair, and a test asserts both against a hand case
so neither drifts into the other's rule.

### 5.5 `log_loss` is clipped, so a confident mistake is finite

`log(0)` is `−∞`. One prediction of `0.0` for a sample whose label is 1 would
make the loss of an entire 10,000-row evaluation `inf`, which says nothing about
the model beyond "at least one prediction was certain and wrong". Probabilities
are clipped to `[eps, 1 − eps]` with `eps = 1e-15` by default, so that sample
contributes about 34.5 and the rest of the number survives.

### 5.6 `r2_score` raises on a constant target [K30]

`R² = 1 − SSE/SST`, and a constant target has `SST = 0`. scikit-learn returns
`0.0` with a warning (or `1.0` if the predictions are exactly right).

`bkit` raises, for consistency with `base.b`'s `score()`, which already did so
before this file existed ([K1]'s test asserts it). A model cannot be scored on a
constant target by R² — the metric's denominator is the thing it normalises
against — and returning `0.0` makes a meaningless comparison look like a bad
one. `mean_squared_error` is the metric for that case and the error message
says so.

`mean_absolute_percentage_error` is the mirror image and is handled the other
way: a zero in `y_true` makes one term infinite, and the denominator is clamped
to `eps` rather than raising, because a single zero among thousands of nonzero
targets is a data point and not a reason to refuse the whole metric. The
clamping is documented at the function, since it means the result is bounded
rather than exact there.

### 5.7 `classification_report` returns a dict; the text is a separate function [K29]

A metric whose only output is a formatted string can only be tested by matching
that string, and then every change to the column widths breaks the test. So
`classification_report` returns the numbers — one entry per class plus
`accuracy`, `macro avg` and `weighted avg`, which is scikit-learn's
`output_dict=True` shape — and `classification_report_text` formats them.

The numbers are asserted numerically; the formatter is asserted only to mention
every class and to produce the right number of lines.

### 5.8 `ds.accuracy` moves, but btorch keeps its implementation [K25]

[C5] and [E14] say the metric moves to `bkit.metrics` with a **delegating**
alias left in `btorch`. The move happens; the delegation does not, and the
reason is [E2]'s own argument.

`btorch` is **1.0.0 and gated on MNIST accuracy**. `bkit` is `0.3.0` and changes
every phase. Delegating would make the stable package depend on the churning
one, so a `bkit` release could break a `btorch` install — "blast radius becomes
release cadence", which is why these are separate packages at all.

So `bkit.metrics.accuracy_score($y_true, $y_pred)` is the home, and
`btorch.datasets.accuracy($logits, $labels)` keeps its eight lines, marked
deprecated in the docstring and the CHANGELOG. The two are *not* the same
function — btorch's takes logits and argmaxes them — so a **differential test**
asserts they agree on the same inputs. That test, not the delegation, is what
stops them drifting.

---

## 6. Linear models — and the Gram matrix we do not form

### 6.1 Never form `XᵀX`, measured rather than argued [K31]

The roadmap said *"normal equations via numba's `lstsq`; `solve` for
well-conditioned"*. The second half is wrong, and the measurement is the
argument.

A degree-9 polynomial design on 60 points — an ordinary, unremarkable fit:

| | value |
|---|---|
| condition number of `X` | 3.6 × 10⁶ |
| condition number of `XᵀX` | **1.3 × 10¹³** |
| max coefficient error, `lstsq` | 1.2 × 10⁻⁹ |
| max coefficient error, normal equations | **2.8 × 10⁻³** |

Forming the Gram matrix **squares the condition number**, so the normal
equations came out **2.4 million times less accurate** — a 0.3% error in
coefficients the caller has no way to notice. Their cost: `lstsq` took 41 ms on
a 5000 × 60 problem against 7 ms for the Gram route, and on a *well*-conditioned
problem the two agree to 2.4 × 10⁻¹⁶.

So: 34 ms, on a fit that happens once, against a silent three-digit error. Every
fit in this file goes through `nd_lstsq` on the design matrix.

The deeper reason not to make it conditional is that **the caller cannot know
which regime they are in**. "Use `solve` when well-conditioned" requires
computing the condition number to decide — which costs an SVD, more than the
`lstsq` it was trying to avoid.

### 6.2 `Ridge` is least squares on an augmented system [K32]

Ridge has a closed form, `(XᵀX + αI)b = Xᵀy`, and that form requires the Gram
matrix §6.1 just rejected. It is not needed:

```
minimise ‖Xb − y‖² + α‖b‖²   ==   minimise ‖ [  X        ] b − [ y ] ‖²
                                            [ √α · P     ]     [ 0 ]
```

Stack `√α` rows under the design matrix and zeros under the target, and `lstsq`
solves the penalised problem directly. Two things fall out for free:

* the Gram matrix is never formed, so Ridge inherits §6.1's accuracy;
* `P` selects the penalised columns, so **the intercept is excluded by
  construction** rather than by remembering to exclude it (§6.3).

It also explains what the penalty does numerically: the added rows raise the
smallest singular value to at least `√α`, so a rank-deficient design becomes
full rank. Ridge is better conditioned than the fit it regularises, which is
why the closed form is *safe* here and not elsewhere.

### 6.3 The intercept is a column of ones, and is never penalised

Every model fits `[1 | X]` and reports `coef_` and `intercept_` separately.

Penalising the intercept is the classic silent error: it shrinks predictions
toward **zero** instead of toward the **mean**, so a model of a quantity
centred on 1000 is dragged to 0 and reports a terrible fit that looks like
underfitting rather than a bug. `Ridge` excludes it through `P` above;
`ElasticNet` excludes it by centring `X` and `y`, fitting without an intercept,
and recovering `intercept_ = ȳ − x̄ · b`; `LogisticRegression` excludes it in the
same `P`.

### 6.4 Coordinate descent, and a cap that is *heard* [K33]

`Lasso` and `ElasticNet` have no closed form — the L1 term is not
differentiable at zero — so they use cyclic coordinate descent with soft
thresholding, minimising

```
(1/2n)‖y − Xb‖² + α·ρ·‖b‖₁ + ½·α·(1−ρ)·‖b‖²
```

(`ρ` is `l1_ratio`; `ρ = 1` is Lasso.) Each coordinate has a closed-form
update, and the residual is maintained incrementally so a sweep is `p` kernel
calls rather than `p` matrix products.

**The iteration cap must be audible.** A coordinate descent that stops at
`max_iter` without converging returns coefficients that are simply *wrong* — not
approximate, wrong — and every downstream number computed from them is wrong
too, with nothing in the output to say so. So:

* `converged_` and `n_iter_` are on the estimator and a test asserts them;
* hitting the cap prints a warning **to stderr** (`eprint`), once per fit, so it
  cannot be lost in a pipeline's stdout;
* the warning names the tolerance reached and what to change.

It does **not** raise. Hitting `max_iter` on hard data is normal and a user who
wants more iterations should get a warning and a number, not an exception in the
middle of a cross-validation.

### 6.5 `LogisticRegression`: binary IRLS, multiclass one-vs-rest [K34]

Binary uses **IRLS** — Newton's method on the log-likelihood — where each step
is a weighted ridge solved by §6.2's augmented `lstsq`. It converges in five to
ten iterations on ordinary data, quadratically, with no learning rate to tune.

Multiclass is **one-vs-rest**: `k` binary fits, prediction by the largest
decision value. The alternative, multinomial softmax, needs a general optimiser
(L-BFGS) because its Hessian is a `k·p × k·p` block matrix — and writing one is
a phase of its own, not a line of this file.

What that costs is worth stating precisely, because "one-vs-rest is worse" is
usually said without saying how: for **prediction** it is not worse — `argmax`
of `k` independent fits and `argmax` of a softmax fit agree on the great
majority of points. What it costs is **calibration**: the `k` sigmoids do not
sum to 1, so `predict_proba` normalises them, and that normalisation is an
approximation rather than a model. scikit-learn's `liblinear` solver does
exactly this and documents it the same way.

The L2 penalty is not optional here. On separable data the unpenalised
likelihood is maximised by coefficients of infinite magnitude, so IRLS diverges
with weights going to zero. `C` (inverse regularisation strength, as in
scikit-learn) keeps `b` bounded, and probabilities are clipped away from 0 and 1
so the IRLS weights `p(1−p)` cannot underflow to exactly zero.

### 6.6 `SGD*` is mini-batch, and that is a different optimiser [K35]

"One pass per epoch, `nd_*`-vectorised" and "stochastic gradient descent" are in
tension: true per-sample SGD is `n` interpreter iterations per epoch, and the
interpreter costs about a microsecond a step — so a 100,000-row epoch is a tenth
of a second of pure interpreter overhead before any arithmetic.

So these are **mini-batch** gradient descent, default batch 256, where each step
is one `matmul`. The batch is a declared parameter and not a hidden one.

This is an honest difference from scikit-learn's `SGDClassifier`, which really
does take one sample at a time: **the optimisation path differs, so the
coefficients differ**, even though both minimise the same objective. What is
asserted instead is the property that matters — on a well-conditioned problem,
`SGDRegressor` must approach `LinearRegression`'s closed-form coefficients. An
optimiser is correct when it finds the answer the closed form already knows, and
that is a far stronger test than reproducing another library's trajectory.

### 6.7 The step size is not coupled to the penalty [K36]

The first schedule was `η₀ / (1 + η₀·α·t)`, and it is broken at **both** ends:

* with a strong penalty the denominator grows fast and the step collapses. At
  `α = 2` on a 90/10 classification the intercept read **−0.754** after 400
  epochs, **−0.938** after 4,000 and **−1.046** after 20,000 — still moving,
  never reporting convergence — against the **−2.069** that IRLS gives for the
  same objective. The optimiser was not converging slowly; it was being
  governed by the one parameter that has nothing to do with step length.
* with `α = 0` it never decays at all, so there is no annealing exactly where
  gradient noise most needs it.

Centring `X` and `y` (§6.6) hid this for the regressor's *intercept*, by
computing it in closed form instead of descending to it. The coefficients, and
the whole of `SGDClassifier`, were still throttled.

`learning_rate` is now an explicit choice and the default depends only on `t`:

| | |
|---|---|
| `"invscaling"` (default) | `η₀ / (1 + t)^power_t`, `power_t = 0.25` |
| `"constant"` | `η₀` |
| `"optimal"` | `1 / (α·(t + t₀))`, `t₀ = 1/(α·η₀)` |

Under the default, the same `α = 2` fit reaches **−2.031** in 400 epochs.

`"optimal"` is the old rule, kept rather than deleted because it is the right
schedule for a strongly convex objective — the strong convexity constant *is*
`α` — and it is scikit-learn's name for it. It now has to be asked for, and
requires `α > 0`, since with `α = 0` there is no constant for it to use.

**Why `invscaling` and not `constant`** — the choice measurement had to settle
rather than taste:

| | noiseless target | noisy target (σ = 0.5) |
|---|---|---|
| `constant` | 8.4 × 10⁻⁹ at 175 epochs | 7.8 × 10⁻³ |
| `invscaling` | 6.1 × 10⁻⁴ at 400 epochs, **9.7 × 10⁻¹¹** at 2,000 | **2.1 × 10⁻³** |

A decaying step is *slower early* on a clean problem and **not capped** — given
the epochs it converges further than a constant one. On a noisy problem it is
nearly four times closer, because the decay is what lets the iterate settle
instead of bouncing around the optimum. Real targets are noisy, so that is the
default. Neither schedule diverged at `η₀ = 5`, so the usual robustness
argument for decay was tested, did not hold here, and is not claimed.

### 6.8 These are the first real estimators, so the protocol test drops its doubles

K1 through K4 had no classifier or regressor, so `bkit_protocol_test.b` wrapped
`GridSearchCV` around a hand-written `ConstRegressor` to have something
scorable. From K5 the registry carries `LinearRegression`, `Ridge`,
`ElasticNet`, `Lasso`, `LogisticRegression` and both `SGD*` estimators, and the
searches are exercised over a real model whose right answer is known in closed
form.

---

## 7. Composition — `ColumnTransformer`, and why it is not in `base.b`

`Pipeline` lives in `base.b`: the protocol harness needs it, and it depends on
nothing but the contract. `ColumnTransformer` lives in `compose.b`, because it
is the **only** part of bkit that knows `arctic` exists (§9) and `base.b` is
what `btext` imports for the contract alone. Importing the estimator protocol
must not drag a dataframe package behind it ([K37]).

`compose.b` does not `include` arctic either. It duck-types — a frame is an
instance carrying `names`, `cols` and `ncols`, and reading an undefined field
on an instance yields null rather than raising. So `arctic` is an **optional**
dependency: bkit works fully without it, and only the by-name column path needs
it.

### 7.1 The spec

```bantu
$ct = compose.ColumnTransformer([
    ["num", pre.StandardScaler(null, null), [0, 1, 2]],
    ["cat", pre.OneHotEncoder(null),        ["colour"]]
], "passthrough");
```

Each spec is `[name, estimator, columns]`. Columns are integer indices, arctic
column names, or a mix. **Both resolve to integer positions against one
materialised matrix before any transformer runs**, so there is exactly one code
path after resolution and the frame case cannot drift from the array case. A
frame is converted once, not once per spec.

### 7.2 Output order is spec order

Blocks are concatenated in the order the specs were given — **not** in column
order ([K38]). A caller can predict spec order; they cannot predict column
order, because a `OneHotEncoder` on one input column emits an arbitrary number
of outputs.

Hence `output_ranges()`, returning `[name, start, stop)` per spec plus the
remainder. A 40-column one-hot block is otherwise unattributable, and *"which
input produced feature 37"* is the first question anyone asks of a fitted
composition. The widths are **learned**, not declared, so this and
`n_features_out()` both require a fit ([K41]).

### 7.3 The two failures this is built against

Both produce a wrong answer that looks like a right one, which is the criterion
the whole K series uses.

**A reordered frame.** Names resolve to positions *at fit time*. A frame whose
columns were reordered between `fit` and `transform` would resolve the same
names to different positions and transform the wrong data, at the right shape,
with plausible numbers. So `transform` compares the fitted column **names**, not
just the count ([K40]).

**A block that changes width.** A transformer emitting a different number of
columns at transform time would shift every later block's meaning. Caught with
both widths and the offending spec's name.

### 7.4 Duplicates

A column may feed two *different* specs — scaled and binarised, say, which
sklearn also allows. The same column twice **within one spec** is refused: it
would transform the column twice and silently widen that block ([K39]).
`remainder` is the complement of the union, emitted in ascending index order, so
the passthrough block is X's own order rather than a dict's.

### 7.5 `fit` delegates to `fit_transform`, not the reverse

Fitting a composition already computes every block, so the base class's default
— `fit` then `transform` — would do all the work twice and let a stateful
transformer see the data twice per fit. `fit_transform` is the implementation
and `fit` calls it, discarding the result ([K41]).

---

## 8. Gradient boosting — the headline

Histogram-based, LightGBM-shaped. The design choices and why.

### 8.1 The algorithm

1. **Bin once, up front.** Each feature is quantile-binned into at most 256
   bins. All later work reads bin indices, never raw values. This is what makes
   split finding O(bins) instead of O(sorted samples).
2. **Per node, build histograms** of `(Σgradient, Σhessian, count)` per bin per
   feature over that node's samples.
3. **Scan bins for the best split**, gain being the standard regularised form
   `½[G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)] − γ`.

   **This same expression is also a decision tree's criterion**, which is why
   `tree.b` and the booster share one code path ([K42]). With `g = −y`, `h = 1`
   it IS variance reduction for regression, and for binary classification it is
   **proportional to Gini decrease** — `Σ n_m·Gini_m decrease = 4 × gain`, a
   positive constant, so the argmax is identical to `criterion="gini"`.
4. **Histogram subtraction:** a child's histogram is its parent's minus its
   sibling's. Compute the smaller child, subtract for the larger. This roughly
   halves the work per level and is the single largest optimisation in the
   algorithm.
5. **Leaf-wise growth** with a `max_leaves` cap (LightGBM's choice), plus
   `max_depth` as a separate guard.
6. **Predict** by traversing the node array.

### 8.2 The `tree_` native family

Five kernels. The Bantu side runs the boosting loop, computes gradients and
hessians (vectorised over `nd_*`), handles early stopping and feature
importance — all of which are one call per *iteration*, not per element.

| kernel | signature | why native |
|---|---|---|
| `tree_bin` | `(X, max_bins?) -> handle` | binning over `n×f` values; bins come from the **sorted distinct** values, so a low-cardinality column gets its own cardinality rather than 256 mostly-empty bins |
| `tree_hist` | `(binned, grad, hess, idx?) -> [f, bins, 3]` | **the hot loop**: one byte load and three float adds per (sample, feature) per node |
| `tree_best_split` | `(hist, binned, λ?, γ?, min_child_weight?, min_data?) -> [feat, bin, gain, G_L, H_L, n_L, G_R, H_R, n_R, nan_left]` | O(features × bins) scan with a running prefix, run **twice per feature** so the `NaN` direction is learned ([K44]) |
| `tree_partition` | `(binned, idx, feat, bin, nan_left?) -> [left, right]` | stable partition of an index array; `bin = -1` is the missing-vs-present split |
| `tree_predict` | `(nodes, X) -> y` | per-sample traversal, branch-heavy. **No edge table**: thresholds are raw values, so a fitted tree is one `[n_nodes, 7]` matrix ([K46]) |

Plus five accessors — `tree_bin_shape`, `tree_bin_nbins`, `tree_bin_edges`,
`tree_bin_at`, `tree_bin_bytes` — which exist **for the tests, not for
callers** ([K47]). An opaque structure with no window is a structure whose
contents are asserted by hope: `tree_bin_at` is what lets the reference
histogram be computed in Bantu from the same bins the kernel used, so
`tree_hist` is checked against something that is not itself.

**Where they are compiled.** Their own file (`tree_native.hpp`), their own
prefix, their own registration function — but **numba's translation unit**.
Every kernel reads an `NdArray`'s raw storage, and crossing the deliberately
narrow `ndarray_api.hpp` wall would mean exporting X as a flat
`std::vector<double>`: 800 MB of copy for 1M × 100, to feed kernels whose entire
purpose is to replace those doubles with one byte per cell. Sharing the TU also
gets them the `-O3 -ftree-vectorize` that `ndarray_native.cpp` alone is built
with, which the histogram loop is the reason for. The family is separate; the
compilation unit is shared, for a measured reason.

A Bantu function call costs **1.78 µs** (btorch B1). `tree_hist` on a
1M × 100 dataset touches 10⁸ cells per level — four orders of magnitude outside
what Bantu can do per element. These five are not an optimisation; without them
there is no GBDT.

### 8.3 The binned matrix is an opaque handle, not an `NdArray`

**A real blocker, found while writing this.** The binned matrix wants to be
`u8` — one byte per cell. numba's `DType` is `{F64, I64, BOOL}`: there is no
`u8`, and `BOOL` is the only one-byte variant. Holding bins as `I64` costs
**8 bytes a cell — 800 MB for 1M × 100**, which defeats the entire point of
binning.

Three options:

| option | verdict |
|---|---|
| add `U8` to numba in stage 1 | **rejected** — stage 1 is already scoped (f32, threading, GEMM); widening it to serve a package three stages later is scope creep, and `U8` would need the full ufunc/reduce/linalg surface for a dtype nobody does arithmetic in |
| hold bins as `I64` | **rejected** — 8× the memory, on the one data structure that must stay small |
| **an opaque native handle owning a `uint8_t` buffer** | **chosen** |

The binned matrix is an internal structure: users never index it, slice it or
do arithmetic on it. It needs exactly `get(row, feature)` from four kernels.
An opaque handle — the same shape as the existing `col_*` and `bp_*` handles —
gives one byte per cell with no dtype work at all, and decouples `bkit`
entirely from the dtype roadmap.

**Forward path:** if stage 6's `q8_` work adds a real `I8`/`U8` dtype for
quantization, the handle can migrate to an `NdArray` behind the same API. It is
not a dead end, just not a dependency.

### 8.4 Objectives

Gradients and hessians are pure Bantu over `nd_*` — one vectorised call per
boosting iteration.

| objective | gradient | hessian |
|---|---|---|
| `squared_error` | `p − y` | `1` |
| `logistic` | `σ(p) − y` | `σ(p)(1−σ(p))` |
| `softmax` (K-class) | `p_k − y_k` | `p_k(1−p_k)`, one tree per class per round |
| `poisson` | `e^p − y` | `e^p` |

A saturated logistic gives `h → 0`, and `G²/(H+λ)` with `λ=0` then divides by
zero. **This paragraph used to say the result is a `NaN` gain that wins every
comparison, and that is backwards** — [K45] is the correction. A `NaN` *loses*
every `>` comparison and is therefore harmless; the danger is the other branch,
`G²/0` with `G ≠ 0`, which is `+inf` and **wins** every comparison, picking a
split on a child with no weight in it with maximum confidence. A test drives the
model to saturation deliberately.

The same paragraph also prescribed a **hessian clamp**, `max(h, 1e-16)`, and
called it "not cosmetic". It is worse than cosmetic, which [K58] measured: it
was implemented, then removed, because the number it protects against is not the
one it creates:

| h | λ | min_child_weight | result |
|---|---|---|---|
| **1e-16** | 0 | 0 | **splits; leaves of ±5e15** |
| 0 | 0 | 0 | one leaf, value 0 |
| 1e-16 | 1 (the default) | 1 | one leaf, value 0 |

The middle row is correct and two guards already produce it. Lifting `h` to
`1e-16` makes `H + λ` clear **both** of them by a hair and turns a refused split
into a step of five quadrillion — the `+inf` failure mode above, scaled down
just far enough to survive a finiteness check. It was invisible at the defaults,
which is the worst place for a hazard to hide. So the objective corrects only
what is **invalid** — a negative hessian or a `NaN`, both to 0 — and a genuine
zero is passed through to the guards that handle it:

1. `tree_best_split`'s `!(Hs + λ > 0.0)` on the **parent total**, which skips
   the whole *feature* ([K45]);
2. the same test per **candidate cut**, on `H_L` and `H_R`, which skips that
   *split*;
3. `_leafValue`'s identical guard, which bounds the *leaf* ([K55]).

Layers 1 and 2 look redundant and are not, which [K62] found the hard way:
removing layer 2 left all 156 assertions green, because the only fixture that
drove hessians to zero drove **all** of them to zero — so layer 1 skipped the
feature and layer 2 was never reached. **A fixture that trips the outer guard
cannot exercise the inner one.** Reaching layer 2 needs a healthy parent and a
starved child: `h = 1` on three rows and `h = 0` on four, so the parent total is
3 and the feature is scanned, while one cut leaves `H_R = 0` with `G_R ≠ 0` —
a `+inf` gain that wins every comparison.

Layer 3 was missing, and that was [K55]: the kernel refused the split while the
caller, computing `−G/(H+λ)` from the same two quantities, raised
`Division by zero` out of the middle of `_grow`. K7's estimators cannot reach it
(`h = 1`, so `H = n ≥ 1`); K8's logistic objective is exactly what reaches it.
The guard returns `0.0`, which is what XGBoost's `CalcWeight` and LightGBM both
do: at `H + λ = 0` the second-order approximation has no curvature and its
minimiser is unbounded, which is an artefact of the approximation and not a step
worth taking. **A guard in the kernel is not protection for the caller**, and a
clamp upstream of a guard can disarm it.

### 8.9 The forests, and the one argument ExtraTrees needs

**Status: both are built and gated.** The section is kept as written, including
the rows this work corrected, because what it got wrong is the useful part —
and in this section it got two things wrong: the feature-sampling row ([K63])
and the choice between the three ExtraTrees options ([K65]).

`RandomForest*` and `ExtraTrees*` are [§8.8](#88-forests-bootstrap-and-random-thresholds)'s
two switches over `n_estimators` independent trees, grown by the same
`tree.TreeGrower` the booster uses. Three of the four pieces need nothing new:

| piece | how |
|---|---|
| **bootstrap** | an index array **with repeats**, which `tree_hist` counts once per occurrence — that *is* bootstrap semantics, and `TreeGrower.grow` already takes a root index |
| **feature subsampling** (`max_features`) | `set_features_per_split(k)`, the `[f,1,1]` histogram mask **redrawn at every node**. This paragraph first said "`set_features(cols)` per tree", reusing the booster's hook, and [K63] is the record of why that is wrong: drawing once per tree is a random *subspace* ensemble, and with `f = 6`, `k = 2` a tree never sees the one informative feature with probability 2/3 — measured R² 0.66 against 0.995 |
| **averaging** | in **probability space**: average `predict_proba`, then `argmax`. A majority vote over hard labels throws away every tree's confidence and is a different, worse estimator |

**ExtraTrees is the one that does not fit, and the design doc should say so
before the code does.** §8.5 claimed it reduces to "pick a bin per candidate
feature and evaluate that one cut's gain in Bantu from the histogram". That is
true of the *arithmetic* and false of the *control flow*: the grower calls
`tree_best_split` itself, deep inside `_grow`, and there is no way to hand it a
cut. Nothing in §8.5 noticed, because the claim was checked against the kernels
and not against the caller.

Three ways out, and this section first recorded the middle one. Implementing it
found the third, which is better than both:

| option | verdict |
|---|---|
| a new kernel, `tree_eval_split(hist, binned, λ, γ, …, chosen_bins)` | **rejected**, and the first stated reason was *wrong*. It said the gain formula would exist in two places — but two functions in one file can share one inline helper, so that was a confusion between "two call sites" and "two copies". The real objection is smaller and still sufficient: a second entry point duplicates the *validation* — the shape checks, the `nbins` agreement, the `NaN`-bin bookkeeping — which is where [K44] and [K48] both lived |
| one virtual method on the grower | **superseded.** `_chooseSplit($hist, $B)` overridden by an extra-trees grower, evaluating the cut **in Bantu**. Workable, and it puts the regularised gain in a second *language*, where it can drift from the C++ one silently and no test would see it until the two disagreed. It also pays `O(max_features)` native calls **per node** instead of none |
| **one optional argument to `tree_best_split`** | **chosen.** `cuts`, a per-feature vector of bin indices: when present, feature `f` considers **only** bin `cuts[f]`. Five lines inside the existing loop — `if (haveCuts && b != cuts[f]) continue;` — and everything else is untouched |

The third option is better on every axis the first two were argued over. The
gain formula stays in **one** place because there is only one loop. The
validation stays in one place because there is only one entry point. The scan
stays **native**, so ExtraTrees pays nothing per node where the virtual method
would have paid `O(max_features)` dispatches. And the `NaN` double pass, the
guards, the tie-break and the 10-slot return are all inherited rather than
reimplemented — which matters more here than anywhere, because a randomly
chosen cut is *more* likely to produce an empty or zero-hessian child than a
scanned one, so [K45]'s and [K55]'s guards are on the hot path rather than the
cold one.

**The random draw stays in Bantu**, not in the kernel. `cuts` is drawn per node
from `nd_random_*`, so the forest remains reproducible from `nd_seed` alone
([C4]) with no RNG state inside a kernel — and, more importantly for the gate,
**the kernel becomes fully deterministic given `cuts`**. A test can hand it a
known vector and assert the exact split it must return, which is not possible
if the kernel draws its own.

Drawing it is one vectorised expression, because `tree_bin_nbins` already
reports each feature's admissible range:

```
cuts = floor(random(f) * (nbins - 1))      # bin b means "values <= edges[b]"
```

so the per-node cost on the Bantu side is three native calls, not
`O(max_features)`.

Two details this gets **for free** by staying inside the one loop, and both are
things a separate implementation would have had to rediscover:

- **the chosen cut is evaluated BOTH ways for `NaN`**, exactly as [K44]
  requires. The `NaN` bin is the highest index, so a prefix sum always leaves it
  right; a random cut inherits that bias unless the direction is chosen on
  merit. The existing two-pass loop already does this, and `cuts` restricts the
  bin, not the pass.
- **the same guards still apply**, and they matter *more* here. A randomly
  chosen cut is far likelier than a scanned one to leave a child empty or
  weightless, so `n_L < min_data`, `H_L < min_child_weight` and
  `!(H_L + λ > 0)` are on the hot path rather than the cold one. `feature = −1`
  comes back when every candidate fails, which the grower already treats as "no
  split" ([K55]).

One thing `cuts` must **not** do is silently clamp. A bin index outside
`0 .. nbins_f − 2` is a caller error, not a value to round into range: clamping
would make an off-by-one in the drawing expression look like a working forest
with a biased cut distribution, which is precisely [K48]'s failure mode — a
wrong answer that still produces plausible trees. It raises.

**Reproducibility** is [C4] and has a sharper test here than elsewhere: each
tree draws its index sample and its column sample from one seeded stream, so
**fitting 10 trees and then fitting 20 must give the same first 10**. That rules
out a per-tree seed derived from the tree count, which is the natural wrong
implementation and which looks reproducible until `n_estimators` changes.

---

## 9. Data input: arrays, with arctic as an adapter

Resolves open question 4 in the ecosystem doc.

**Core `bkit` works on numba arrays.** Dense, `f64`, `NaN` as the missing
marker. This is the path every algorithm uses internally.

**`arctic` is a declared dependency, used by two things only:**
`ColumnTransformer` (which selects columns by name and type) and a
`from_frame` adapter (categorical → ordinal codes, column ordering, dtype
coercion). Everything else never sees a DataFrame.

**Rejected:** making the whole package DataFrame-native. A user who already has
arrays would pay for a column store they do not use, and every algorithm would
carry two code paths — the condition that B18 avoided in btorch by composing
convolution out of im2col and matmul rather than writing a second path.

### 8.5 K8 needs no new kernels, and that is the finding

The five `tree_` kernels K7 shipped are sufficient for the whole of `ensemble.b`.
Worth stating explicitly, because the instinct is to add a kernel per feature:

| K8 feature | how, over the existing kernels |
|---|---|
| **histogram subtraction** | `nd_subtract(parent_hist, sibling_hist)` — **one vectorised call per node**, on a `[features, bins, 3]` array. There is nothing per-element here for Bantu to be slow at |
| **bootstrap sampling** (random forest) | `tree_hist` takes an index array, and a duplicated index is counted twice — which *is* bootstrap semantics. No kernel change |
| **feature subsampling** | zero the unselected features' rows in the histogram before `tree_best_split`. A zeroed feature has `G = H = n = 0`, so every cut has `n_L = 0 < min_data` and is skipped |
| **random split thresholds** (extra trees) | pick a bin per candidate feature and evaluate that one cut's gain in Bantu from the histogram. One cut is arithmetic on six numbers |
| **leaf-wise growth** | a frontier keyed by gain, maintained in Bantu. One `tree_best_split` call per node either way |
| **early stopping** | a validation fold scored per round; one `tree_predict` per round |

So K8 is a boosting *loop*, not a kernel project. The expensive inner work —
binning once up front, one histogram per node, one scan per node — is already
native, and everything K8 adds is one call per node or per round.

### 8.6 Growth: depth-wise now, leaf-wise later, with histogram subtraction

K7's grower is **depth-wise** breadth-first, bounded by `max_depth`. The
booster uses **the same grower**, and that is a deliberate scope decision, not
an omission: depth-wise is XGBoost's default `grow_policy`, and leaf-wise with a
`max_leaves` cap is LightGBM's. Both are standard; neither is the correct one.

**Shipping with the shared depth-wise grower first** means K8's new code is the
boosting *loop* — gradients, hessians, shrinkage, early stopping, importances —
over a grower whose `NaN` direction, empty-child assertion and threshold lookup
are already tested. A second grower inside `ensemble.b` would mean two places
that have to get [K44]'s `NaN` direction right, and one place already got it
subtly wrong.

`max_leaves` and leaf-wise growth are then a follow-up *inside that same
grower*: pick the highest-gain frontier node instead of draining a queue. Note
that when `max_leaves` is unset the two policies produce the same set of splits
— every node that can split, does — so adding it changes node *ordering* and
not the model, which is what makes it a safe later change rather than a rewrite.

This is the opposite call from [B34] in btorch, where sharing one normalisation
implementation cost four full tensor copies and was split apart. The difference
is what sharing costs: there, four copies of the data; here, one `if` on a
parameter. Worth noting the two side by side so "share the implementation" is
not read as a rule in either direction.

**Histogram subtraction** is the single largest optimisation in the algorithm: a
child's histogram is its parent's minus its sibling's, so computing the
**smaller** child directly and subtracting for the larger roughly halves the
work per level.

**Its gate cannot be bit-identity, and this paragraph said it could.** The
first draft of this section asserted that a subtracted histogram must be
*bit-identical* to one built directly from the child's index set. That is false
and the arithmetic says so: `tree_hist` accumulates in index order, so the
parent sums rows `0..n-1` while the sibling sums a subsequence, and
`sum(A ∪ B) − sum(A) = sum(B)` does **not** hold exactly for floating point.
Writing the gate down before writing the code is what exposed it.

So the gate splits by channel, which is more informative than one tolerance
would be:

- the **count** channel must be bit-identical — counts are integers held in
  doubles, and every one of them is exactly representable, so any difference
  there is a real bug and not rounding;
- the **gradient and hessian** channels are compared with a tight relative
  tolerance, and the test also asserts the *maximum* observed difference so a
  drift from 1e-16 to 1e-9 shows up as a number rather than as a still-passing
  assertion.

This is what LightGBM and XGBoost both accept, and the error does not
accumulate across levels, because each child's histogram is derived from its
parent's rather than from a running total.

### 8.7 Early stopping, and what it must not see

A validation fold held out of training, scored every round, stopping after
`n_iter_no_change` rounds without a `tol`-sized improvement.

The failure to design against is the obvious one: **the validation fold must be
split before binning**, or the bin edges are chosen using data the model is
then scored on. That is a quieter leak than training on it, and it inflates the
stopping round rather than the score, so it would not show up as an implausible
accuracy. `train_test_split` from `selection.b` does the split; `tree_bin` sees
only the training part.

Reproducibility is [C4]: the split comes from `nd_seed` alone, and no estimator
carries RNG state.

### 8.8 Forests: bootstrap and random thresholds

`RandomForest*` and `ExtraTrees*` are the same loop with two switches —
bootstrap sampling on or off, best split or random split — over `n_estimators`
independent trees. Both reduce to [§8.5](#85-k8-needs-no-new-kernels-and-that-is-the-finding).

Two things to get right:

- **Averaging happens in probability space**, not in label space. A forest of
  classifiers averages `predict_proba` and then takes the argmax; a majority
  vote over hard labels throws away every tree's confidence and is a different
  (worse) estimator.
- **Each tree needs its own index sample from one seeded stream**, so the forest
  is reproducible from `nd_seed` alone and *not* dependent on how many trees
  were fitted before it. The test for this is that fitting 10 trees and then
  fitting 20 gives the same first 10.

---

### 9.1 Missing values in the GBDT

`NaN` goes to a dedicated bin, and each split learns a default direction (the
side with the higher gain) which is also used for unseen `NaN` at predict time.
This is XGBoost's sparsity-aware behaviour and it matters: imputing to the mean
first is both lossy and a different model.

---

## 10. K9 — `decompose.b` and `cluster.b`

Written before the code, as every section here is. What this phase mostly needs
is **decisions about numerical conditioning and determinism**, not kernels:
numba already exposes `svd`, `eigh`, `qr`, `solve`, `pinv` and `cholesky`.

### 10.1 PCA goes through the SVD of the centred matrix, never the covariance

The textbook route is to form `Xᵀ X / (n−1)` and take its eigendecomposition.
This package refuses that for the same reason §6 refuses it for linear models:
**the Gram matrix squares the condition number.** A design matrix with
condition number 10⁸ — ordinary for unscaled real data — yields a covariance
with 10¹⁶, which is the whole of double precision. The singular values of `X`
are the square roots of the eigenvalues of `XᵀX`, so SVD gets the same answer at
half the condition number, and the two agree to machine precision only when the
problem was easy to begin with.

The cost is that SVD on `[n, f]` is more expensive than `eigh` on `[f, f]` when
`n ≫ f`. That is accepted and stated rather than quietly traded: a wrong
component at 10⁻³ is worse than a slow one.

### 10.2 Singular vectors have arbitrary signs, and that must be pinned

`U S Vᵀ` is unchanged if a column of `U` and the matching row of `Vᵀ` are both
negated, so a bare SVD gives components whose **sign is an artefact of the
LAPACK driver**. Two runs on the same data can disagree; so can one run on data
differing in the last bit. That is not acceptable from an estimator whose
output is read by eye and compared across runs.

So each component's sign is fixed deterministically, by scikit-learn's rule:
make the entry of **largest absolute value** in each left singular vector
positive, and flip the matching component with it. A tie is broken by the lowest
index, as [K62] does for splits, so the rule is total.

**The gate is that it survives a sign flip injected on purpose**: negate a
column of `U` and the matching row of `Vᵀ`, reconstruct, and the fitted
components must come back identical. Without `svd_flip` the test is red; without
a tie-break the test is flaky, which is worse.

### 10.3 `n_components` as a float means "enough variance", and that is a fit-time quantity

`n_components = 0.95` is the useful form, and it cannot be resolved before
seeing the data. So the *requested* value and the *resolved* count are different
fields, and `n_components_` is only available after a fit — the same split
[K6] makes for `ColumnTransformer`'s learned output widths.

### 10.4 `TruncatedSVD` does not centre, and that is its entire reason to exist

Centring a sparse matrix destroys its sparsity. `TruncatedSVD` therefore
factorises `X` itself rather than `X − x̄`, which makes it a different estimator
from PCA rather than a faster one: on centred data they agree exactly, and on
uncentred data the first component of `TruncatedSVD` points at the mean. The
test asserts **both** — agreement after centring, and disagreement before —
because only the second says the centring step is really absent.

### 10.5 k-means: one GEMM per iteration, k-means++ seeded, and empty clusters relocated

`‖x − c‖² = ‖x‖² − 2 x·c + ‖c‖²`, so a whole assignment step is **one matmul**
plus two broadcasts. That is what makes k-means viable in Bantu at all: the
per-element work is native, and the loop body is a handful of `nd_*` calls per
iteration rather than per point.

The `‖x‖²` term is constant across iterations and is computed once. It can be
dropped entirely from the `argmin` — it does not depend on `c` — and it is kept
only when the inertia itself is wanted, which is once per run rather than once
per iteration.

**k-means++ init, from `nd_seed` alone** ([C4]): the first centre uniformly at
random, each subsequent one with probability proportional to `D(x)²`. Written
with the same cumulative-sum-and-search construction the rest of the package
uses for weighted draws, so nothing carries RNG state.

**An empty cluster is relocated to the farthest point**, not dropped. Dropping
it silently returns fewer clusters than asked for, which is a wrong answer that
looks like a right one — the caller asked for `k` and a later `predict` would
index a centre that does not exist. Relocation is what scikit-learn does and it
keeps `k` an invariant rather than a request.

`n_init` restarts and keeps the lowest **inertia**, which is the objective
Lloyd's algorithm actually descends; keeping the best by anything else would be
choosing a run by a criterion it was not optimising.

### 10.6 DBSCAN's constraint is memory, not speed

A full pairwise distance matrix for `n = 10,000` is 800 MB, so the neighbour
search is **chunked**: one GEMM per chunk of rows, thresholded to a boolean, and
the neighbour lists accumulated. The per-element work stays native and the peak
memory is the chunk, not the matrix. The chunk size is a parameter with a
documented default rather than a constant, because the right value depends on
`f` as well as `n`.

Expansion is **iterative**, for the reason [§8] grows trees over a queue:
Bantu's call depth is capped at 1000 and a cluster can easily be longer than
that, so a recursive flood fill would fail on exactly the inputs DBSCAN is for.

It is iterative **level-synchronously over a frontier**, not over a
point-at-a-time stack, and that is a change from this section's first draft.
A stack visits one point per iteration, so its cost is one interpreter loop pass
per *edge* — which is the one thing §10.6 is trying to avoid, since the whole
reason the neighbour search is a GEMM is that the per-element work must stay
native. A frontier's reach is a single chunked distance pass:

> `reach = (min over the frontier of d²(·, ·)) ≤ eps²`

so the loop body runs once per BFS **level** — a cluster's hop diameter — rather
than once per point or once per edge. A 4,000-point, eight-blob fit is 1.7 s
this way; the same fit over a stack would be 4,000 passes through the
interpreter instead of a handful.

**The newly-claimed set is `reached AND still unlabelled`, and the second half
is not an optimisation.** `reach` reports the frontier's own rows as reached, at
a distance of exactly zero. A frontier of core points that is not filtered by
"still unlabelled" therefore regenerates itself *identically* on every pass, and
the fit never returns. That is not a wrong answer; it is a hang, on any input
with a single core point ([K71]). The same conjunct is what makes a border point
belong to the first cluster that reaches it, so one term carries both the
termination argument and the documented tie-break — which is exactly why it was
easy to drop and worth stating here.

Border points are assigned to the **first** core point that reaches them, which
is order-dependent and is documented as such. scikit-learn has the same
property; stating it is the difference between a documented behaviour and a
surprise.

`predict` is **refused by name**. DBSCAN labels the rows it was fitted on and
builds no model to apply to new data; scikit-learn makes the same choice. The
alternative — assigning an unseen point to the nearest core point's cluster — is
a different algorithm that nobody asked for, and inventing it quietly would make
`DBSCAN` the one estimator in the package whose output does not mean what its
name says. The protocol's requirement is that `predict` before `fit` raises
([§C1]), which DBSCAN satisfies for a reason the conformance check cannot see,
so it is listed in the tier-3 registry deliberately rather than left out.

### 10.7 Gaussian mixtures need the Cholesky, not the inverse

EM wants `(x − μ)ᵀ Σ⁻¹ (x − μ)` and `log det Σ`. Both come from the Cholesky
factor without ever forming `Σ⁻¹`: the quadratic form is the squared norm of a
triangular solve, and the log-determinant is twice the sum of the log diagonal.
Forming the inverse costs accuracy for no gain, and is the same mistake as
forming the Gram matrix one section up.

`reg_covar` is added to the diagonal before factorising, and is **not** optional:
a component that collapses onto a single point has a singular covariance and a
likelihood that diverges to `+∞`, which EM will happily walk towards. That is
the mixture-model equivalent of [K45]'s `+inf` gain — an unbounded objective
reached by a degenerate solution — and the guard is the same shape.

The responsibilities go through **log-sum-exp with the row maximum subtracted**,
not through a ratio of exponentials. `exp(−800)` is zero and `exp(800)` is
infinity, and both occur on ordinary data once the dimension is more than a
handful.

**The identity is an accuracy claim, so it is gated against the route it
refuses.** "Cholesky instead of `Σ⁻¹`" is only worth writing down if the two
agree where both are well conditioned, so the test computes `log N` the
forbidden way — with an explicit `inv` and `slogdet` — and requires agreement to
`1e-9`. Observed worst difference: **5.7 × 10⁻¹⁴**. The one place in this
package where forming an inverse is correct is the test that proves the
implementation does not.

**numba has no triangular solve.** Its architecture doc listed one; it does not
exist (numba N43). So the quadratic form goes through `nd_solve` on the
triangular factor rather than through back-substitution: more flops than a
triangular solver would need, exact to the same precision, and — the property
that actually matters — still never forming the inverse. A triangular-solve
kernel would make this cheaper and would change no answer, which is what makes
it an optimisation rather than a correction.

**Initialisation is a KMeans fit, not a random draw**, which is what
scikit-learn does. A random start spends its first iterations rediscovering
structure k-means++ finds in one pass, and is prone to settling with two
components on one cluster. The covariances all start from the *data's* own
covariance rather than from per-cluster ones: a per-cluster covariance is
singular whenever a cluster holds fewer rows than there are features, which is
ordinary at initialisation and is the one moment `reg_covar` cannot be relied on
to rescue.

**`N_k` is floored, not guarded.** A component can lose all its responsibility;
dividing by it gives `NaN` means and `NaN` covariances, and from then on the fit
is over. Flooring at `1e-300` leaves that component with the parameters it
already had, so the next E step gets to offer it rows again. `max_iter` restarts
keep the **highest lower bound** — the quantity EM ascends — for the same reason
`n_init` in [§10.5] keeps the lowest inertia ([K70]).

**The stopping test is on the lower bound's *increase*, not on a parameter
shift.** EM's bound is non-decreasing by construction, so its increase is a
quantity with a known sign and a meaning; a change in the means is neither. The
gate on that is a monotonicity assertion rather than a convergence one: sixty
iterations must end no lower than two, from the same seed.

---

## 11. K10 — `neighbors.b`

Written before the code, as every section here is. Three families in one file,
because they are what a user reaches for *after* a linear model and *before* a
GBDT, and because all three are small once the shared pieces are decided.

### 11.1 The neighbour search is a chunked GEMM, not a tree

The textbook route is a KD-tree or a ball tree. This package refuses both, and
the reason is the one [§10.6] already settled for DBSCAN: **a tree's per-node
work is interpreted, while a chunked GEMM's per-element work is native.**

**That argument is right and the arithmetic I first wrote for it was wrong, so
here is the measurement instead** ([K73]). At `n = 4,000`, `f = 10`, in blocks of
256 queries:

| stage | per query | share |
|---|---|---|
| `base.sqdist` — the GEMM and two broadcasts | **129 µs** | 13% |
| `nd_argsort` — selecting the `k` smallest | **848 µs** | 87% |
| whole `predict`, measured end to end | 961 µs | |

The first draft of this section estimated the distances at 17 µs from GEMM peak
(5.94 GFLOP/s on 80 kFLOP). The real figure is 7× that, because this GEMM is
`[256, 10] × [10, 4000]`: `K = 10` is thin, so it is **memory-bound rather than
compute-bound** — the output block alone is 8.2 MB, and the `‖a‖²`/`‖b‖²`
broadcasts walk it twice more at the 7.9 GB/s elementwise rate measured in
[generative-architecture.md §3]. Quoting a peak-FLOP number for a
bandwidth-bound kernel is how an estimate ends up 7× optimistic.

**And the conclusion it was used to support was overstated.** The selection, not
the distance, is 87% of a kNN query, so "a tree has to be wrong by two orders of
magnitude" is not what the numbers say. What they say is:

- the **distance** half is unambiguously better as a GEMM — no interpreted
  alternative comes near 129 µs for 4,000 × 10 distances;
- the **selection** half is where a tree would genuinely win, because a tree
  never materialises all `n` distances. A Bantu KD-tree visiting a few hundred
  leaves at a handful of interpreter operations each lands in the same
  hundreds-of-µs range. Brute force still wins at these sizes, but by a small
  factor, not a decisive one;
- the fit side is what keeps the decision easy. Brute force's `fit` is `O(1)` —
  keep the matrix — where building a tree is `O(n log n)` **interpreted**
  operations: for `n = 100,000`, over a million interpreter passes before one
  query is answered. And above `f ≈ 20` the tree degenerates to brute force
  anyway, so the build is paid for nothing.

**So the right fix is not a tree, it is `nd_argpartition`**, and the measurement
sizes it: ten passes of `nd_argmin` over the same block — a crude stand-in for a
partial selection — cost **145 µs** per query against `argsort`'s 848 µs, a
5.8× saving on 87% of the work, and a real `O(n + k log k)` partition would beat
that. That is a numba ask with a number attached, not a preference.

So: no new kernel, no tree, and the search is

> `‖q − x‖² = ‖q‖² − 2 q·x + ‖x‖²` → one matmul per chunk of **query** rows,

reusing the squared-distance identity that `cluster.b` first needed, already
gated against a brute-force double loop ([K70]). **It moves to `base.b` as
`sqdist` when this file starts calling it**, with `rowsq` and `logsumexp_rows`
beside it: a numerically delicate function with two implementations diverges
silently, and `cluster.b` now delegates so the existing gate covers both
callers. `base.b` stays cheap for `btext` ([E12]) because all three are pure
numba with no estimator and no solver in them.

Chunking is over queries for the same reason DBSCAN chunks over rows: an
`[m, n]` distance block at `m = n = 10,000` is 800 MB, and the peak must be the
chunk rather than the matrix.

**The honest cost, stated rather than hidden:** selecting the `k` smallest of
`n` distances is done with `nd_argsort`, which is `O(n log n)` per row where a
partial selection is `O(n + k log k)`. There is no partition kernel in numba and
a selection loop written in Bantu would be interpreted, so the full sort is the
*native* option and therefore the fast one available — and, per the table above,
**87% of the cost of a query**. This is the call site that wants
`nd_argpartition`, and it is the only one in this package that would notice.

### 11.2 `kneighbors` returns distances, so [K70]'s clamp is load-bearing again

`_dist2` clamps negatives to zero because the identity cancels: a query and a
training row that coincide can give a slightly negative "squared distance". For
k-means that clamp only had to keep an `argmin` sane. Here the distance is
**returned to the caller and divided by**, and `sqrt` of a negative is `NaN`, so
the clamp is now on the critical path.

[K70]'s rule applies unchanged: **the gate must not go through the clamp.** So
`kneighbors()` distances are checked against a brute-force double loop in Bantu
and against one hand-computable case, not against a rearrangement of the same
expression.

**The square root is taken on the `k` selected columns, not on the whole
block.** `sqrt` is monotone, so the selection can run on squared distances; only
the returned values need the root. That is `m × k` roots instead of `m × n`.

### 11.3 `weights = "distance"` has to special-case a zero distance

`nd_divide` by zero returns `inf` **silently** — measured; it is only *scalar*
division that raises in Bantu. So `1/d` with `d = 0` gives `inf`, and
normalising a row that contains one gives `inf/inf = NaN`: a query that happens
to coincide with a training point would return `NaN` probabilities, from the
easiest input there is.

The rule is scikit-learn's and is also the only sensible limit of `1/d` as
`d → 0`: **a row containing any zero distance gives weight 1 to the zeros and 0
to everything else.** The gate is a closed form rather than a tolerance —
`predict` on the training data with `weights = "distance"` must return each
row's **own** label exactly, whatever `k` is, because the point itself is at
distance zero and takes all the weight.

### 11.4 The vote is one `index_add`, and `index_add` writes through its argument

A weighted vote over `C` classes is an accumulation, not a reduction: for each
query row, add each neighbour's weight to its class's slot. With a `[m, C]`
accumulator and a flat index `row·C + class` that is **one** `nd_index_add`
call, where the loop-over-classes alternative is `C` passes and the one-hot
alternative materialises `[m, k, C]`.

**`nd_index_add` mutates its first argument in place and also returns it** —
measured, and not what the name suggests. So the accumulator must be freshly
allocated at the call site. Binding it from anything a caller can still see
would corrupt that array, which is the same by-reference hazard the language
notes record for `append` and for a dict's lists.

### 11.5 Both tie-breaks are total, and both are measured rather than assumed

`nd_argsort` is **stable** — measured: four tied values come back in index
order. So the `k`-th neighbour under a tie is the **lowest training index**,
which makes the neighbour set reproducible and matches the lowest-index rule
[K62] already uses for splits.

A tie in the vote goes to `nd_argmax`, which also takes the lowest index, so it
resolves to the **lowest class label**. scikit-learn behaves the same way. Both
are documented because a tie-break nobody wrote down is a difference between
runs waiting to happen.

### 11.6 `n_neighbors > n_samples` is an error, not a clamp

Clamping `k` to `n` answers a question the caller did not ask and returns an
answer that looks right — the [K70] shape. scikit-learn raises; so does this.

### 11.7 Naive Bayes: three models, one log-posterior, and never a product

All three predict `argmax_c (log P(c) + log P(x | c))`, computed **in log space
throughout**. A product of a few hundred probabilities underflows to exactly
zero, and an `argmax` over zeros returns class 0 for every row — a wrong answer
that looks like a working model.

`predict_proba` goes through **log-sum-exp with the row maximum subtracted**,
which is the function [§10.7] already needed for Gaussian mixtures. **It moves
to `base.b` and both callers use it**: two implementations of a numerically
delicate three-line function diverge silently, and the one in `cluster.b` is
already gated, so sharing it means the gate covers both.

| model | likelihood | the term implementations drop |
|---|---|---|
| `GaussianNB` | `−½ Σ_f [ (x−μ)²/σ² + log(2πσ²) ]`, per class | — |
| `MultinomialNB` | `x · log θ_c`, one GEMM for the whole `[n, C]` matrix | — |
| `BernoulliNB` | `x · log θ_c + (1−x) · log(1−θ_c)` | **the absent-feature term** |

**`var_smoothing` is not optional, for [§10.7]'s reason in a smaller costume.** A
feature that is constant within a class has zero variance, and a Gaussian with
zero variance is a division by zero and an unbounded density. scikit-learn adds
`1e-9 × max_f Var(x_f)` to every variance; so does this, and the fixture is a
class with a constant column.

**`alpha` smoothing is not optional either.** With `alpha = 0`, a token never
seen in class `c` makes `log θ = log 0 = −inf`, and that one `−inf` makes the
entire class impossible for every document containing the token — including
documents that are otherwise overwhelmingly that class. `alpha = 1` (Laplace) is
the default; `alpha = 0` is permitted and documented as what it is.

**`MultinomialNB` requires non-negative features**, and negative input is an
error rather than a silent `log` of a negative count.

**`BernoulliNB`'s gate is a disagreement.** On binary data its likelihood
differs from `MultinomialNB`'s by exactly the absent-feature term, so the test
asserts **both** that the two estimators disagree and that the difference *is*
that term, computed independently. Only the second says the term is really
there — the same shape as [§10.4]'s `TruncatedSVD` gate, which asserts agreement
after centring *and* disagreement before.

### 11.8 Linear SVM: the squared hinge, where a Newton step **is** a weighted ridge solve

Open item [§15.4] asked "SMO, or a linear-only approximation?". Both options as
posed are rejected, and the third is better than either.

**Reject full SMO.** It updates two dual coefficients per step, so one pass is
`O(n)` *interpreter* iterations and a solve is many passes — [K35]'s objection to
per-sample SGD, at a larger constant. The only thing SMO buys that the primal
does not is **kernels**, and `bkit` has no kernel machinery to spend that on.
Revisit if a kernel SVM is actually asked for; do not pay a week for it now.

**Reject hinge-via-SGD**, which is what "the existing solver may be enough"
meant. It has no stopping criterion beyond an epoch budget, and [§6.6] already
documents that the SGD path differs from the closed form. An SVM's answer is a
*margin*; "approximately the max margin after 200 epochs" cannot be checked
against anything.

**Choose the L2-regularised squared hinge, minimised by Newton's method over the
active set** — `LinearSVC`'s default loss and liblinear's `-s 2`, so the answer
is comparable to a reference rather than invented:

> minimise `½‖w‖² + C Σᵢ max(0, 1 − yᵢ xᵢᵀw)²`

Squared hinge is `C¹` where plain hinge is not, so Newton applies. And the
Newton step has a form this package already owns. On the active set
`A = { i : yᵢ zᵢ < 1 }`, the local quadratic model is

> `½‖w‖² + C Σ_{i∈A} (1 − yᵢ xᵢᵀw)²`,

and because `yᵢ ∈ {−1, +1}` makes `(1 − yᵢ z)² = (yᵢ − z)²`, that is

> `C [ Σᵢ aᵢ (yᵢ − xᵢᵀw)² + (1/2C)‖w‖² ]`, with `aᵢ = 1` on the active set,

which is **exactly `_weighted_ridge_solve(Xd, y, a, 1/(2C), skip)`** — the inner
solve of IRLS, written for [§6.5], already gated by [K32], and going through
`lstsq` so no Gram matrix is formed ([K31]). One `lstsq` per Newton iteration,
everything native, and the intercept stays unpenalised by the construction
[§6.3] already established rather than by a step somebody has to remember.

**The line search is not optional, and the reason is a specific iterate.** If an
iterate's `w` is large enough that every point clears its margin, the active set
is **empty**, the model minimises `‖w‖²` alone, and the solve returns `w = 0` —
whereupon every point is active again and the iteration can cycle. `w = 0` has a
worse objective than what came before, so **Armijo backtracking on the full
Newton step rules it out**, and monotone descent is then a property the test can
assert per iteration rather than a hope.

Convergence is on the **relative gradient norm**, `‖∇f(w)‖ ≤ tol·‖∇f(w₀)‖`,
which is a real criterion; the active set no longer changing is reported
alongside it but is not the test, because it can stall one iteration early.

The gates, in order of how much they prove:

1. **Stationarity.** `‖∇f‖` at the returned `w` must be ~0. That is the
   *definition* of the optimum and needs no reference value at all.
2. **A closed form.** Two points at `±1` with a large `C`: the max-margin
   separator is their perpendicular bisector, so `w` and `b` are known exactly.
3. **Monotone descent**, asserted at every iteration — the line search's job.
4. **`C` and the margin — and this gate as first written had the direction
   backwards.** It said "raising `C` must not *decrease* the margin". It is the
   other way round: `C` is the price of violating the margin, so raising it buys
   a better fit with a larger `‖w‖`, and the geometric margin `2/‖w‖` therefore
   **shrinks**. Measured on a separable fixture:

   | `C` | `‖w‖` | margin | Newton iterations |
   |---|---|---|---|
   | 0.01 | 0.358 | 5.59 | 4 |
   | 0.1 | 0.562 | 3.56 | 5 |
   | 1 | 0.792 | 2.52 | 7 |
   | 10 | 0.863 | 2.32 | 8 |
   | 100 | 0.872 | 2.29 | 9 |

   So the assertable monotonicity is **`‖w‖` non-decreasing in `C`** (and the
   hinge loss non-increasing), which is the standard regularisation-path
   statement and the one the test makes. The table also shows the iteration
   count creeping up with `C`, as the problem stiffens — 4 to 9 Newton steps
   across four orders of magnitude, which is the point of using Newton at all.
5. **Agreement in sign with `LogisticRegression`** on a well-separated problem:
   weaker, but independent of everything above.

`neighbors.b` therefore includes `linear.b`, which is a new intra-package
dependency and a deliberate one — `ensemble.b` already includes `tree.b` and
`selection.b` for the same reason. The alternative, moving the ridge solve into
`base.b`, is rejected: [§1] keeps `base.b` to the protocol alone so `btext` can
depend on it ([E12]) without pulling in a solver.

---

## 12. K11 — `persist.b`

Written before the code. `.btsd` with `kind: "bkit.estimator"` ([C3]).

### 12.1 The container is btorch's, extended — not a second one

[C3] is explicit: "twelve distinct load-failure messages already exist; they
should not be written thrice." `btorch/serialize.b` has them, plus the magic,
the version gate, the length check and the SHA-256 — and it already accepts **a
dict of arrays**, not only a `Module`, which is exactly the shape an estimator's
state reduces to.

What it does **not** have is `kind`. Its header is
`{version, entries, payload_bytes, payload_sha256}`, so saving through it as-is
would produce a file that violates the contract it is supposed to satisfy. So
`btorch/serialize.b` gains an optional `kind` and an optional `spec` object
merged into the header, and its loader returns both. **A file written without
`kind` reads as `"btorch.module"`**, which keeps every existing checkpoint
loadable — the format version does not move, because adding a header field that
old readers ignore and new readers default is not a breaking change.

**`persist.b` is the only file in `bkit` that knows `btorch` exists**, and
`btorch` therefore goes in `optionalDependencies`. That is not a new idea here:
[§7] already makes `compose.b` the only file that knows `arctic` exists, for the
same reason and with the same manifest treatment ([K37]). Includes are per-file,
so a user who never imports `persist.b` never loads an autograd engine — the
argument [§1] makes for keeping `base.b` tiny, applied one level out.

Rejected: a `bkit`-local copy of the codec. It is ~270 lines of careful,
already-gated byte handling, and two implementations of a container format is
one more than can stay in agreement — the same call [§11.1] makes for `sqdist`
and [§11.7] for `logsumexp_rows`.

### 12.2 There is no reflection, so each estimator declares its own state

A generic dump — walk the instance's fields, write them all — is not merely
unwise here, it is **impossible**, and that is measured rather than assumed:
`keys(obj)` on a class instance returns `[]`, and `str(obj)` is `<instance>`.
Bantu exposes no field enumeration.

That is the better outcome anyway. A reflective dump persists internal scratch
along with real state, and breaks silently on a refactor that renames a field.
So the contract is explicit:

> `_state()` returns `{"arrays": {name → ndarray}, "spec": {JSON-able}}`
> `_restore($arrays, $spec)` puts a freshly constructed estimator back into that
> state and marks it fitted.

**Parameters are not part of it.** Every estimator already exposes
`get_params()` and accepts `set_params()` ([§2]), so the parameter dict comes
free and uniformly; `_state()` carries only *fitted* state. That is what keeps
each implementation to a few lines, and it is why the per-estimator cost of this
phase is small even at thirty-eight classes.

**The reconstruction goes through a registry of factories**, name → `def`,
because `load` has only a string from the header. A name the registry does not
know is refused with the name it read and the list it knows, not with a null
dereference three frames later.

### 12.3 The header holds the spec, the payload holds the arrays — and the header was lossy

Arrays go through `nd_tobytes`/`nd_frombytes`, which is exact by construction.
Everything else — the estimator's name, its parameters, resolved counts, an
objective string, a boolean — goes in the JSON header.

**Which turned out not to be exact, and the first act of this phase was fixing
it.** `json.stringify` serialized non-integral doubles through `ostringstream`
at its default **six significant digits**, so `1/3` became `0.333333`; integral
doubles above 2^63 took a `(long long)` cast that is undefined behaviour, so
`DBL_MAX` became `-9223372036854775808`; `NaN` and `inf` were emitted as the
platform's `nan`/`inf`, which is not JSON at all and made the whole document
unparseable; and on the way back, `std::stod` throws `out_of_range` whenever
`strtod` sets `ERANGE` — which it does for a **subnormal** result — so
`2.2250738585072014e-308` parsed as `null`.

A `var_smoothing` of `1e-9`, a `tol` of `1e-9`, an `alpha` of `1/3`: all of them
would have come back as different numbers, and `predict` would then have been
bit-identical to nothing. Serialization now uses the shortest-round-trip search
and parsing uses `strtod` directly; the regression gate is
`tests/lang_json_test.b`. **The lesson for this section is that "the header is
JSON" was an assumption about exactness, and it was false** — so the round-trip
gate below is on the *values*, never on the text.

### 12.4 The gate is bit-identity, and it is the only gate worth having

> **A loaded model must predict bit-identically to the model that was saved**,
> on the same input.

Not "to a tolerance". A tolerance would pass a model that reloaded a parameter
to six digits, which is exactly the failure [§12.3] describes. `nd_tobytes` of
both prediction arrays, compared as bytes — the same gate btorch's checkpoint
already meets, and the reason its MNIST numbers are quoted from a **reloaded**
checkpoint rather than from memory ([B25]).

**The round-trip test is table-driven over `bkit_protocol_test.b`'s registry**,
not over a hand-written list. The protocol has thirty-eight implementing classes
and seventy-eight registry entries counting modes; a second list would drift
from the first, and the whole reason tier 3 exists is that a protocol with many
implementers fragments silently. An estimator that forgets `_state()` therefore
fails the moment it is added to the registry, which is where it has to be
anyway.

### 12.5 A loaded model is fitted, and the order that makes it so is asserted

`set_params` **invalidates the fit** ([K68], and [§2] before it). This section
first concluded from that "so do not use `set_params`: have the factory take the
parameter dict directly". **That was the wrong call, and the registry is why.**

The thirty-seven constructors in this package disagree about their shape — some
take a dict, some take eight positional arguments, some take none. A registry
that matched each signature would be thirty-seven chances to transpose two
parameters, silently, in the one code path whose entire job is fidelity. It does
not need to: missing arguments arrive as `null` in Bantu, so a bare call gives
defaults, and **the protocol already guarantees that every key `set_params`
accepts comes back from `get_params`** ([§2], asserted by `protocol_check`). So
`load` builds a default estimator and replays the saved dict through
`set_params` — one uniform path, resting on a property that is already gated.

It also **re-validates**: a value a constructor would refuse is refused here
too, so a hand-edited or corrupted header cannot produce an estimator no
constructor could have made.

What remains true is that `_restore` must run **after** `set_params`, because
`set_params` clears `fitted_` and `_restore` sets it. So the order *is*
load-bearing — and a correctness that depends on statement order needs an
assertion, not a comment. `load` asserts it: if an edit reorders those two lines,
or an estimator's `_restore` forgets the flag, the load **fails there** instead
of returning a model that silently refuses to predict.

The general lesson, which this phase keeps re-learning in other forms: the fix
for order-dependence is rarely to design it away at the cost of thirty-seven
hand-written signatures. It is to make the dependence *checked*.

### 12.6 What the payloads actually differ in

| estimator | payload | the awkward part |
|---|---|---|
| a scaler | two vectors | — |
| `PCA` | components, mean, explained variance | `n_components_` is **resolved**, not requested ([§10.3]), so both go in the spec |
| a GBDT / forest | the node arrays — **and not the bin edges** | many trees: a list of **lists** of arrays, so the spec carries both counts |
| `GaussianMixture` | weights, means, and a **list** of covariance matrices | same shape as the forests — a list, not an array |
| `kNN` | **the training data itself** | the first payload whose size is the dataset's rather than the model's, which is a property worth stating rather than discovering |
| `LinearSVC` | coefficients and intercept | one-vs-rest makes `coef_` 2-D and `intercept_` a vector; binary makes them 1-D and a scalar |
| `Pipeline` / `ColumnTransformer` | its steps' states, recursively | the only **composite**: its spec holds its children's specs, and its arrays are namespaced by step |

### 12.7 The composites: the recursion lives in `persist.b`, not in the composite

A `Pipeline`'s fitted state **is its children's**. So does a
`ColumnTransformer`'s, plus a little bookkeeping of its own. That makes
persistence recursive, and the question is where the recursion goes.

**The structure is not in the parameter dict.** `Pipeline.get_params()` reports
`n_steps`, and `step__param` addressing reaches into the children ([§2]) — but
the step **names**, each child's **class**, and each child's own parameters are
not parameters of the pipeline. A two-step and a three-step `Pipeline` take the
same constructor. So the spec has to carry the structure, and rebuilding a
composite means **constructing estimators by name** — which needs the factory
registry, and the registry lives in `persist.b`.

**The obvious design is to pass a builder into `_restore`, and Bantu forbids
it.** Extra arguments **raise** — measured: `Too many arguments for function`.
So a third `$build` parameter would mean editing all **37** leaf `_restore`
methods to accept an argument 36 of them ignore. (Missing arguments arrive as
`null`, which is why the *opposite* widening would have been free; the asymmetry
is worth knowing.)

So the division is:

> the **composite** describes its children and accepts them back;
> **`persist.b`** owns the registry and drives the recursion.

Two protocol additions, each with a leaf default in `base.b`, so nothing else
changes:

| method | a leaf returns | a composite returns |
|---|---|---|
| `_children()` | `[]` | `[[key, estimator], …]` in its own order |
| `_restoreChildren($pairs, $spec)` | refuses by name | puts the rebuilt children back |

`save` walks `_children()`, recording each child's **estimator name**, its
`get_params()` and its `_state().spec` under that key, and **prefixing its
arrays** with the key — the child's `_state` never knows a prefix exists. `load`
rebuilds each child through the registry, restores it from its own slice, hands
the list to `_restoreChildren`, and only then restores the composite's own
state. Which is the same ordering constraint [§12.5] already asserts, one level
up: a composite is not fitted until its children are.

**`ColumnTransformer`'s learned quantities are saved, not recomputed** — the
resolved integer column indices, the per-spec output **widths**, the passthrough
indices, the input column count, and `names_in_` (a frame's column names, which
are resolved at fit, [K37]). [K6] already made that call for the widths, and
[K78] generalised it: recomputing is a second implementation of the rule that
produced them, and the two diverge the first time the rule changes. Here it is
also simply impossible — the widths come from the children's fitted output
shapes, and `output_ranges()` is a published API ([§7.2]).

**The gate is bit-identity *plus* every accessor**, which is [K80]'s standing
rule and matters more here than anywhere: a composite has a lot of surface that
`transform` does not touch. `output_ranges()`, `n_features_out()`,
`get_step(name)`, and — the one a `GridSearchCV` depends on —
`get_params()`/`set_params()` with `step__param` addressing still reaching the
reloaded children.

**The bin edges are not part of the state, and this table said they were.**
`predict` is `tree_predict(nodes_, X)` and the booster's is `_rawCols`, which is
the same call per round — and a node array's threshold column holds **real
feature values**, not bin indices. So a saved tree scores raw data without the
binning it was grown from, and the edges are a fit-time structure only.

Which is just as well, because the binned matrix is deliberately **not an
`NdArray`** ([§8.3]): it is an opaque native handle owning a `uint8_t` buffer,
so it could not have gone through an array container even if prediction had
wanted it. Measured: a 200-round booster at depth 6 writes **203 arrays** — 200
node arrays plus `gains`, `splits` and `nbins` — for **1.19 MB**, saving in
25 ms and loading in 36 ms; a 60-tree forest at depth 8 is 63 arrays and
1.51 MB.

**Three shapes recur, so they are one implementation in `base.b`**, beside
`sqdist` and `logsumexp_rows` and for the same reason:

- `pack_list` / `unpack_list` — a list of arrays (an encoder's per-column
  categories, a multiclass tree's one-vs-rest nodes);
- `pack_nested` / `unpack_nested` — a list of lists (a booster's rounds, a
  forest's trees: each is `n_out_` node arrays);
- `pack_opt` — an array that may legitimately be null (a forest's out-of-bag
  rows when `bootstrap` is false), **omitted** rather than written empty,
  because "absent" and "empty" are different states and a zero-length array
  would reload as the wrong one.

**Every length is in the spec, never inferred from which keys exist.** Inferring
would silently accept a file with a gap in the middle: it would load the first
`n` entries it found and report a model with fewer trees than it was saved with
— which predicts, scores and is wrong.

---

## 13. Gates

Six tiers, as every phase in this project. Gradcheck does not apply (no
autograd here); its slot is taken by **differential testing against published
reference values**, which is the only way to know a GBDT is right.

| tier | proves | form |
|---|---|---|
| 1. feature | every estimator does what it claims, including failure modes | `tests/bkit_*_test.b` |
| 2. **differential** | the answers are right — scikit-learn/LightGBM reference values embedded in the test | hand-computed small cases; closed forms where they exist |
| 3. **protocol** | every estimator satisfies [C1], including `clone()` isolation | one table-driven test over every estimator in the package |
| 4. stress | survives size, repetition, abuse | 1M × 100 fit, 10,000 trees, degenerate columns, all-`NaN` features |
| 5. regression | nothing else broke | the whole existing suite |
| 6. sanitizers | no latent memory defect | ASan + UBSan over the full bkit suite |

Tier 3 is new to this project and exists because a protocol with eleven
implementers fragments silently. It enumerates the estimators and asserts the
contract on each, so a new estimator that forgets `clone()` fails immediately.

### 13.1 The accuracy gates

Public datasets, fetched and SHA-256 verified, never committed — the method
btorch's `get_mnist.sh` established (B25).

| gate | dataset | target |
|---|---|---|
| GBDT binary classification | adult / census income | **≥ 87% accuracy**, ≥ 0.92 ROC-AUC |
| GBDT regression | california housing | **RMSE ≤ 0.50** |
| Random forest | covertype subset | ≥ 85% accuracy |
| Logistic regression | breast cancer | ≥ 97% accuracy |
| k-means | synthetic, known centroids | centroids within 1e-6 |
| PCA | synthetic, known components | agreement with `numba`'s SVD to 1e-10 |

These are the numbers the implementation is published against, and they are
measured from a reloaded `.btsd` model, not from memory.

---

## 14. What is deliberately out

| item | why |
|---|---|
| neural networks (`MLPClassifier`) | `btorch` does this better; a second implementation would diverge |
| `t-SNE`, `UMAP` | visualisation, not modelling; `bplot`'s territory if ever |
| text vectorizers | `btext` owns them ([E12]), conforming to this protocol |
| GPU / distributed | out of scope for the whole ecosystem |
| `partial_fit` / online learning | a different protocol; revisit only on demand |
| calibration, isotonic regression | small and useful; after K12 if asked for |

---

## 15. Open items

| # | item | settled by |
|---|---|---|
| 1 | ~~leaf-wise vs depth-wise as the default~~ | **Settled in K12, and the expectation was wrong.** Measured on the adult gate at 100 rounds: depth-wise at depth 6 scores 87.26% in 2.84 s, leaf-wise with `max_leaves` 31 scores 87.23% in 3.36 s. Leaf-wise is a fraction of a point worse and 18% slower here, so depth-wise stays the default and `max_leaves` stays a switch |
| 2 | is binning reusable outside trees (own `hist_` family)? | if `bsci.stats` histograms want it in stage 6 |
| 3 | does `tree_hist` want stage 1's threading? | yes in principle; depends on D3 landing first, and the partition is over samples so it is race-free by construction |
| 4 | ~~SVM: SMO or a linear-only approximation?~~ | **Settled in [§11.8], and neither option as posed.** Full SMO is rejected (two dual coefficients per step is [K35]'s objection at a larger constant, and kernels are the only thing it buys), hinge-via-SGD is rejected (no stopping criterion, and an SVM's answer is a margin), and the choice is the **L2-regularised squared hinge by Newton over the active set** — where a Newton step *is* a weighted ridge solve, so [K32]'s gated machinery does the work |
| 5 | `nd_argpartition` | **Asked for with a number** ([K73]): `nd_argsort` is 87% of a kNN query (848 µs of 961 at `n = 4,000`), and ten `nd_argmin` passes — a crude partial selection — cost 145 µs. The only call site in this package that would notice is `neighbors.b`'s |

---

## 16. K12 — the package, the gates, and what they found

K12 is `package.json`, `docs/bkit.md`, `docs/bkit-tutorial.md`, `samples/bkit/`
and the accuracy gates of [§13.1]. Writing the gates is what found five
defects, which is the reason this phase exists at all: 1,749 unit assertions
can all pass while the library is unable to finish a job on real data.

### 16.1 The loader, and where interpretation lives ([K83])

`samples/bkit/get_datasets.sh` fetches four public datasets and verifies them by
SHA-256 — the method `get_mnist.sh` established ([B25]) — and
`samples/bkit/datasets.b` turns them into arrays. The boundary between the two
is deliberate: **the script fetches and verifies, and every interpretation of
the bytes happens in Bantu.** No `sed`, no normalised copy whose digest nobody
published. The digest checked is the digest of the file the gate READS, so for
the two archives it is the digest after decompression.

CSV parsing goes through `arctic`, which is an optional dependency of bkit and a
hard one of the samples. A pure-Bantu CSV reader would be a second
implementation of something the ecosystem already has natively, and the
difference is not small: arctic reads adult's 48,842 × 15 in **76 ms**, where a
per-field Bantu loop is minutes ([K83]).

Two loader rules that are quiet when wrong:

- **Code the train and test frames together.** Categorical codes come from the
  dictionary of the column they are built over, so coding two files separately
  gives the same string different codes — and nothing complains. Every loader
  concatenates, codes, and splits afterwards.
- **One ragged line types a whole column as text.** `adult.test` opens with
  `|1x3 Cross validator`; the UCI files are delimited by `", "` while arctic
  splits on one character, so a numeric column arrives as `" 39"`. `strip()`
  then `cast("f64")` handles both, and is idempotent on a column that was
  already numeric.

### 16.2 What the gates measure

Every number is read from a **reloaded `.btsd` model**, never from the one just
fitted, because that is what [B25] established and what `persist.b` was built
for.

| gate | configuration | target | measured |
|---|---|---|---|
| GBDT binary | adult, canonical test file, 100 rounds, depth 6 | ≥ 87%, ≥ 0.92 AUC | **87.26%**, **0.9269** |
| GBDT regression | california housing, 200 rounds, depth 6 | RMSE ≤ 0.50 | **0.4537** (R² 0.846) |
| Random forest | covertype 50,000 rows, 25 estimators, depth 30 | ≥ 85% | **88.57%** |
| Logistic regression | breast cancer, scaled pipeline | ≥ 97% | **97.37%** (AUC 0.9974) |
| k-means | synthetic blobs | centroids within 1e-6 | **8.7e-19** |
| PCA | synthetic, against `eigh` of the covariance | 1e-10 | **8.3e-16** |

**The PCA gate as written was a tautology, and the sample says so** ([K89]). `PCA.fit`
IS the SVD of the centred matrix, so comparing it with that SVD passes at
exactly 0.0 and would keep passing if the centring were dropped. The gate that
can fail is the one against the other route to the same answer — the
eigenvectors of `X'X/(n-1)`, which §10 rejected as the implementation precisely
because it squares the condition number. Both are computed; the tautological one
is reported as what it is.

### 16.3 `max_features` on covertype, and the gap that closes with it ([K88])

The forest gate is the one that did not pass on the first attempt, and chasing
it produced the most useful measurement in the phase. Against scikit-learn's
matched one-vs-rest forest on the **identical** 40,001/9,999 split (25
estimators, depth 30):

| `max_features` | bkit | scikit-learn | gap |
|---|---|---|---|
| `"sqrt"` (7 of 54) | 83.59% | 86.47% | −2.9 points |
| 0.33 (17 of 54) | 87.84% | 88.37% | −0.5 points |
| 0.6 (32 of 54) | **88.57%** | 88.69% | **−0.1 points** |

**This table is the BEFORE.** §17 closes it: with the constant-feature rule in
place bkit scores **87.6688%** at `"sqrt"`, 1.2 points *ahead* of scikit-learn
rather than 2.9 behind. What the two paragraphs below conclude is what these
numbers supported at the time, and the first of them no longer holds.

Two things follow. The gate uses 0.6, because on this dataset `"sqrt"` is
simply worse for both implementations — 44 of covertype's 54 columns are binary
indicators, and most are constant inside any deep node. And **the discrepancy
with scikit-learn is a function of the draw size**: it is concentrated where the
draw is small and vanishes where it is large, which is the signature of the one
hypothesis still standing (§16.6).

What was measured and **ruled out** along the way, each on identical data:

| hypothesis | test | verdict |
|---|---|---|
| the trees themselves differ | one tree, depth 8/12/20, same rows | **no**: 154/507/1,478 leaves against scikit-learn's 150/500/1,478, MSE within 0.01 |
| one-vs-rest costs accuracy | scikit-learn's own OvR forest of regression trees vs its native multiclass | **no**, and the opposite: OvR scored 0.8519 against 0.8437 at depth 20 |
| 256-bin quantisation | scikit-learn on quantile-binned features | **no**: 0.8559 binned against 0.8519 raw |
| refusing zero-gain splits | allowed them, remeasured | **no effect at all**: 0.5905 both ways |
| the bootstrap RNG | 40,000 draws: distinct fraction and range | **no**: 0.6312 against the theoretical 0.6321 |
| one bootstrap shared by the K class-trees | drew one per class-tree | **no measurable effect**: +0.07 and −0.44 points on two configurations, so it was reverted |

### 16.4 Five defects the gates found

1. **A `Pipeline` could not produce probabilities** ([K82]). It forwarded
   `predict` and `transform` and nothing else, so `roc_auc_score`, `log_loss`,
   `average_precision_score` and `brier_score_loss` were all unreachable from a
   pipeline — which is exactly where a classifier's scaling belongs. It now
   forwards `predict_proba`, `predict_log_proba` and `decision_function`, and
   names the final step and the method when it cannot.
2. **The grower kept every node's histogram for the whole grow** ([K84]). A
   frontier entry carries the node's `[features, bins, 3]` histogram — 331 KB at
   54 features — and the queue is drained by a moving index rather than
   shortened, so nothing was ever released. One tree at depth 30 over 16,000 × 54
   peaked at **1,239 MiB of live arrays for a 7 MiB dataset**, and the first
   depth-30 forest over 40,000 rows hit numba's 2 GiB ceiling outright. Nulling
   the popped entry took the same tree to **102 MiB and made it 41% faster**,
   and the tree is byte-identical.
3. **`linear.b` validated in its constructors and never overrode
   `_validateParams`** ([K85]). It is the one module written before that hook
   existed, so `Ridge(-1.0, true)` was refused while
   `Ridge(1.0, true).set_params({"alpha": -1.0})` was accepted — and
   `GridSearchCV` never calls a constructor. All eight linear models now
   validate through the hook, which is the routine their constructors call.
4. **A refused `set_params` left the bad value behind** ([K86]). It wrote each
   key as it walked the dict and validated at the end, so a caught error left
   the estimator holding the rejected value, and a two-key dict whose second key
   was unknown had already written the first. Keys are now all checked before
   any value is written, and a rejected value rolls the dict back.
5. **Every mixture component started from the data's GLOBAL covariance**
   ([K87]). For blobs of σ 0.6 standing 8 apart that is ~20 times too wide, so
   the first E step hands out nearly uniform responsibilities. Each component now
   starts from its own k-means cluster plus `reg_covar·I`, which is what
   scikit-learn's `_initialize` does; one EM step on separated blobs is then
   already exact (mean responsibility 1.0 against 0.9984).

Defect 5 also exposed an assertion that was reading the old behaviour: a test
claimed two iterations on separated blobs "do not claim convergence", which is
now false **and should be** — the fit is at its optimum after two steps, and the
two runs agree to every digit. The claim moved to a fixture where a run really
is cut short.

### 16.5 The documented examples are executed ([K90])

`tests/bkit_samples_test.sh` runs every sample in `samples/bkit/` and extracts
and runs **every ```bantu block in both documents** — 61 of them — with a shared
preamble defining the names the prose introduces. A block that demonstrates a
refusal carries `// EXPECT-RAISES` and is required to fail; a block that reads a
real dataset carries `// NEEDS-DATASETS` and is skipped *loudly* when
`get_datasets.sh` has not been run, on the same condition as the gate it
mirrors. It is registered in both jobs of `.github/workflows/ci.yml`, and takes
37 s on a runner with no datasets.

This exists because of numba's [B5] correction — "documented examples run in CI"
claimed and false — and the first run justified it: **25 of 60 blocks failed.**
Not one was a library defect. A shell command inside a ```bantu fence; four
signature *listings* that no reader could run; names used but never introduced;
`train_test_split` **stratifying a continuous target**, which is an error the
tutorial was teaching; a classifier fitted to a continuous `y`, giving 120
classes and a `margin()` that refuses; and an `arctic.read_csv` example naming
`col1, col2, col3` where a headerless frame is `col0, col1, col2` — in the one
block a reader would copy for their own CSV. Every fix went into the
documentation rather than into the runner.

A gate must print `RESULT: ALL GREEN`; a demonstration program only has to run
clean, because requiring a verdict from a program that checks nothing is a
verdict nobody earned.

### 16.6 What K12 leaves open

**scikit-learn does not count a constant feature against `max_features`.** Its
splitter keeps drawing while every feature drawn so far was constant within the
node; bkit draws `max_features` once and a node whose draw contains nothing
splittable becomes a leaf. The accuracy table in §16.3 has exactly that shape —
the gap is largest where the draw is smallest — so this is the standing
hypothesis.

It is **not** fixed here, and the reason is a measurement. The *stronger* rule —
draw only among features that can split — was implemented and measured: it made
a single tree larger (1,277 → 1,400 leaves) and a forest slightly **worse**
(0.5905 → 0.5803 on a 16,000-row split, 4,000 test rows). That rule overshoots
scikit-learn's, whose guarantee is only that *at least one* non-constant feature
is considered, and the one measurement against it was on too few test rows to
resolve a point of accuracy. The faithful version, and a fixture large enough to
measure it, is the work; a change made on the strength of this evidence would be
a guess.

---

## 17. The constant-feature draw ([K91]) — closing §16.6

§16.6 left one item open with a hypothesis and no fix: **scikit-learn does not
let a constant feature consume a `max_features` slot the way bkit does**, and
the accuracy table in §16.3 has exactly the shape that predicts — a 2.9-point
gap where the draw is 7 features of 54, and 0.1 points where it is 32 of 54.
This section settles it: what scikit-learn's rule actually is, why the rule
measured in §16.6 was *not* that rule, and how the faithful one is computed
here in six native calls per node and no loop.

### 17.1 What scikit-learn's splitter actually does

`BestSplitter.node_split` draws features one at a time, Fisher–Yates style, from
the features **not already known to be constant**, and its loop condition is

```
while f_i > n_total_constants and (n_visited_features < max_features
          or n_visited_features <= n_found_constants + n_drawn_constants):
```

Three separate behaviours hide in that condition, and only the first two matter
to accuracy:

1. **Known constants are excluded from the draw.** A feature that was constant
   at an ancestor is constant in every descendant — that is arithmetic, not an
   approximation — so the splitter remembers it and never draws it again below
   that node. At depth, where most of covertype's 44 binary indicators are
   constant inside a node, this makes the *same* `max_features` draw land on
   far more features that can actually split.
2. **A draw of nothing but constants is extended.** The second clause is true
   exactly while every feature visited so far was constant, so the loop runs
   past `max_features` until the first non-constant feature appears. The
   guarantee is only that **at least one** splittable feature is considered —
   not that `max_features` of them are.
3. The `f_i > n_total_constants` clause is a termination guard: when every
   remaining feature is known-constant the node becomes a leaf.

### 17.2 Why §16.6's measurement was of a different rule

The rule implemented and rejected in §16.6 was **draw only among features that
can split** — always exactly `max_features` usable candidates. That is strictly
stronger than behaviour 2, and the difference is not cosmetic: under
scikit-learn's rule the usable candidate count at a node is somewhere between
1 and `max_features`, and that shortfall is *regularisation*. Removing it grew a
single tree from 1,277 to 1,400 leaves and cost the forest a point. So the
§16.6 measurement does not refute the hypothesis; it refutes an overshoot of it.
The faithful rule has to keep the shortfall and only guarantee the floor of one.

### 17.3 Constancy is already in the histogram

bkit never has to re-read X to find out whether a feature is constant in a node.
`tree_hist` returns `[features, bins, 3]` and every feature's bins sum to the
same row count, so a feature is constant in this node exactly when **one bin
holds all of its rows**:

```
cnt      = take(hist, [2], axis 2)          // [f, bins, 1]
nonzero  = sum(cnt > 0, axis 1)             // [f, 1]
nonconst = nonzero >= 2                     // [f, 1]
```

Three native calls on the histogram the node already built, and it is exact —
including the NaN bin, so a feature whose only variation is missing-vs-present
counts as non-constant, which is right, because that is a cut the scan can make.

### 17.4 The draw, with no retry loop

A literal retry loop would draw, test, and draw again, consuming an unpredictable
number of random values per node and breaking [C4] — reproducibility from
`nd_seed` alone, across a change in tree count. The same result comes out of
**one** draw of `n_features` uniforms, because a retry that proceeds in a fixed
random order is just a longer prefix of that order:

```
u     = random(ncol) + known * 2.0     // known constants sort to the back
rank  = argsort(argsort(u))            // a uniform permutation (K18)
rmin  = min(rank where nonconst)       // first splittable feature in draw order
limit = k   if rmin < k   else rmin + 1
mask  = rank < limit
```

`limit` is the whole rule. When the first `k` drawn contain something splittable,
`rmin < k` and the mask is the ordinary `max_features` draw. When they do not,
the prefix extends to exactly the first splittable feature and stops — behaviour
2, with no loop and with the RNG consuming **one** `random(ncol)` per node under
either policy.

That last property is weaker than it first looks, and the weaker statement is
the true one. Per node the consumption is fixed, so the stream never becomes
data-dependent and [C4] holds under both policies — the same seed grows the same
forest, and ten trees then twenty still give the same first ten. But the policy
changes how many nodes a tree has, and a forest's bootstrap for tree *t+1* is
drawn after tree *t* has grown, so the two policies' forests diverge in their
row samples too, from the first tree that grows a different number of nodes.
**The comparison in §17.6 is therefore between two models, not between two
spellings of one model** — which is why it is run on the full gate split at two
`max_features` settings rather than on one configuration, and why a difference
of a fraction of a point there would mean nothing.

The known-constant mask for the children is the parent's plus the constants this
node actually drew — *drawn*, not all of them, because scikit-learn only learns
about features it visited, and that partial knowledge is part of the rule:

```
known_child = min(known + mask * (1 - nonconst), 1.0)
```

It rides on the frontier entry next to the histogram, `ncol` doubles a node —
432 bytes at covertype's 54 features, against the 331 KB histogram already there
([K84]), so it is not what decides the grow's memory.

### 17.5 What this does not touch

The draw is per NODE and only a forest sets it ([K63]), so a booster's
`colsample` and a single decision tree are unaffected by construction: `featK_`
is null for both, and the whole computation is skipped. A node that is a leaf
for depth or `min_samples_leaf` never scans, never draws, and passes its parent's
known set through unchanged.

### 17.6 The measurement, and what it decided

The rule is implemented behind `TreeGrower.set_constant_retry` and the forest
parameter `constant_retry`, and it was made switchable before it was made
default-on, because §16.6's lesson is that the plausible version of this change
was the wrong one. The gate is `samples/bkit/gate_covertype.b`'s own split —
50,000 rows, 40,001/9,999 stratified, 25 estimators of depth 30, every number
read back from a **reloaded** `.btsd` — at both `max_features` settings, which
is the configuration §16.3's gap was measured on and the only one large enough
to resolve a point of accuracy.

| `max_features` | `constant_retry` | accuracy | nodes | fit |
|---|---|---|---|---|
| `"sqrt"` (7 of 54) | false | 83.5884% | 305,111 | 124.7 s |
| `"sqrt"` (7 of 54) | **true** | **87.6688%** | 505,877 | 291.0 s |
| 0.6 (32 of 54) | false | **88.5689%** | 429,441 | 190.4 s |
| 0.6 (32 of 54) | true | 88.4388% | 388,675 | 304.5 s |

**The hypothesis was right, and right in the shape §16.3 predicted.** Both
`false` rows reproduce the numbers this document already published, to four
decimal places (83.59% and 88.5689%), which is what makes the other two
readable. Where the draw is narrow the rule is worth **+4.08 points**; where it
is wide it is worth −0.13, which is inside the noise of two models that do not
share a bootstrap (§17.4). A gap that is large at 7 features of 54 and gone at
32 is exactly what "a constant feature does not consume a draw slot" predicts,
and nothing else on §16.3's list of rejected hypotheses predicts it at all.

**It is on by default**, because `"sqrt"` is the classifiers' default here and in
scikit-learn, so the default path is the one that gains four points. Against the
matched scikit-learn forest the position inverts: at `"sqrt"` bkit was 2.9 points
**behind** at 83.59% and is now **1.2 ahead**, 87.67% against 86.47%.

**What it costs, said plainly.** 2.3x the fit at `"sqrt"` and 1.6x at 0.6 — the
rule grows the trees it was always meant to grow (505,877 nodes against 305,111)
and adds about 86 µs a node for the constancy test. At a wide draw that buys
nothing, so a caller who has tuned `max_features` up should pass
`constant_retry: false`. The default is deliberately **not** adaptive on the
draw width: a guard of the form "not worth it below N" is the defect numba [N44]
was in this same change, and scikit-learn applies the rule unconditionally too.

**And the 0.6 rationale weakens.** The gate chose 0.6 because `"sqrt"` was
"simply worse" — 83.6% against 88.6%, five points. With the rule it is 87.67%
against 88.44%, **0.8 points**, for a third fewer nodes. 0.6 is still the better
number and the gate keeps it, but the reason is now a preference rather than a
rout.
