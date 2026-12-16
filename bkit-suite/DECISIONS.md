# bkit — Decisions

Numbered so they can be cited from code comments, tests and the CHANGELOG.
A decision is recorded here when a different choice was genuinely available.
Ecosystem-wide decisions are `E*` in
[`../docs/ecosystem-architecture.md`](../docs/ecosystem-architecture.md);
btorch's are `B*`; numba's are `N*`.

---

### K1 — The binned matrix is an opaque native handle, not an `NdArray`
**Found while writing the architecture doc, and it would have been a late
surprise.** The binned feature matrix wants one byte per cell. numba's `DType`
is `{F64, I64, BOOL}` — there is no `u8`, and `BOOL` is the only one-byte
variant. Holding bins as `I64` costs 8 bytes a cell: **800 MB for 1M × 100**,
which defeats the entire purpose of binning.

Chosen: an opaque handle owning a `uint8_t` buffer, the same shape as the
existing `col_*` and `bp_*` handles. The binned matrix is internal — users
never index it, slice it or do arithmetic on it; four kernels need
`get(row, feature)` and nothing else.

**Rejected:** adding `U8` to numba in ecosystem stage 1. That stage is already
scoped (f32, threading, GEMM), and `U8` would need the full ufunc, reduction
and linalg surface built for a dtype nobody does arithmetic in — scope creep
to serve a package three stages later.

**Rejected:** `I64` bins, for the 8× memory above.

**Forward path:** if stage 6's `q8_` work adds a real `I8`/`U8` dtype for
quantization, the handle can migrate behind the same API. Not a dead end.

---

### K2 — `clone()` is mandatory, and cross-validation must use it
Cross-validation refits on every fold. Reusing a fitted estimator across folds
leaks the test fold into training and still produces a **plausible, merely
inflated** score — the same class of failure as btorch's B10, where a falling
loss proved nothing.

So `clone()` is part of the protocol, `cross_val_score` calls it before every
fit, and a test asserts the **source estimator's coefficients are unchanged
after cross-validation**, which is the observable signature of the bug.

---

### K3 — `clone()` is written per estimator, because Bantu has no reflective constructor
A base-class `clone` would need to construct a fresh instance of the
*subclass*. Bantu offers no way to do that, so each estimator writes
`def clone() { return new Ridge(this.params_.alpha, ...); }` — three lines of
boilerplate that cannot silently share fitted state.

Related: **`super.method()` does not work** in Bantu. It lexes, parses, then
fails with `Undefined variable: super` (btorch A4, still deferred); only
`super($args)` for the constructor works. So `base.b` shares code through
`this`, never through children calling up. `fit_transform` is written in terms
of `this.fit`/`this.transform` and inherits cleanly. A design where
`StandardScaler.fit` called `super.fit()` would not have worked at all, and
finding that out mid-implementation would have cost a redesign.

---

### K4 — numba arrays are the core; `arctic` is an adapter at two points only
Core `bkit` works on dense `f64` numba arrays with `NaN` as the missing marker.
`arctic` is a declared dependency used by exactly two things:
`ColumnTransformer` (selects columns by name and type) and a `from_frame`
adapter (categorical → ordinal codes, column ordering, dtype coercion).

**Rejected:** a DataFrame-native package. A user who already has arrays would
pay for a column store they do not use, and **every algorithm would carry two
code paths** — the condition btorch avoided in B18 by composing convolution out
of im2col and matmul rather than writing a second path.

---

### K5 — Histogram-based, leaf-wise gradient boosting
LightGBM's shape rather than XGBoost's exact-split, depth-wise one.

Histogram-based because split finding becomes O(bins) instead of O(sorted
samples), and because **histogram subtraction** — a child's histogram is its
parent's minus its sibling's — roughly halves the work per level. That is the
single largest optimisation in the algorithm and it is unavailable to an
exact-split implementation.

Leaf-wise with a `max_leaves` cap, plus `max_depth` as a separate guard, since
leaf-wise growth on noisy data will happily build a 60-deep chain.

**Open:** leaf-wise vs depth-wise as the *default* is settled by measurement on
the adult gate. Leaf-wise is expected to win and must be shown to.

---

### K6 — `NaN` gets its own bin and each split learns a default direction
XGBoost's sparsity-aware behaviour. The alternative — impute to the mean first
— is both lossy and **a different model**, and it hides from the user that
anything happened.

At predict time, a `NaN` in a feature whose training data had none follows the
learned default direction of that split rather than raising, because a model
that refuses to score real-world rows is not useful. This is a documented
behaviour, not a silent one.

---

### K7 — `base.b` holds the protocol and nothing else
So `btext` can depend on it without pulling in gradient boosting, SVMs and
cross-validation ([E12]). A protocol defined inside a large module becomes a
reason not to conform to it, and the whole value of [C1] is that eleven
implementers agree.

---

### K8 — GBDT lives in this package, not its own
Cites [E3]. In Python, `xgboost` is separate from `scikit-learn` because they
are separate *organizations* — not for architectural reasons. Metrics,
preprocessing and cross-validation are exactly what wraps a GBDT in practice,
so splitting forces co-installation anyway, and the ecosystem rule is: if A is
always installed with B, they are one package.

---

### K9 — Tier 3 is a protocol test, taking gradcheck's slot
There is no autograd here, so btorch's gradcheck tier has nothing to check. Its
slot in the six tiers is taken by a **table-driven protocol test** over a
registry of every estimator in the package.

This exists because a protocol with eleven implementers fragments silently: an
estimator that forgets `clone()`, or whose `get_params()` omits a parameter
that `set_params()` accepts, breaks `GridSearchCV` in a way that surfaces as a
confusing score rather than an error. Enumerating the implementers and
asserting the contract on each catches it at the point of writing.

---

### K10 — The hessian is clamped, and a test drives it to saturation
`G²/(H+λ)` with a saturated logistic gives `H → 0`; with `λ = 0` that divides
by zero and produces a `NaN` gain which **wins every split comparison**, since
`NaN > x` is false but so is `NaN < x`, and a naive max-tracking loop keeps
whatever it saw last.

So `H` is clamped at `1e-16`, and a test deliberately drives the model to
saturation rather than hoping ordinary data never gets there.

---

### K11 — Four scalers share one `transform`, because they differ only in two numbers
`StandardScaler`, `MinMaxScaler`, `RobustScaler` and `MaxAbsScaler` are the same
transformation with different statistics: subtract a centre, divide by a scale.
So `_ScalerBase` holds `transform`, `inverse_transform`, the feature-count
guard and the `NaN` refusal, and each subclass overrides `fit` alone — nine
lines each.

`MinMaxScaler` is the one that had to be *rewritten* to fit the form. Its usual
expression is two steps (`X_std = (X - min)/(max - min)`, then
`X_std*(hi - lo) + lo`), which looks like a different transformation. It is not:

```
scale  = (max - min) / (hi - lo)
center = min - lo * scale
```

makes `(x - center)/scale` identical to the two-step formula, so it shares
everything. Forcing it into the shared form was worth doing: the round-trip gate
now tests **one** implementation four times rather than four implementations
once.

This shape works only because of [K3]: `super.method()` does not exist in Bantu,
but a child never needs it here — the shared methods read `this.center_` and
`this.scale_`, which the child set. A design where `StandardScaler.transform`
called `super.transform()` would not have run at all.

**Rejected:** four independent implementations. The round-trip property is the
one thing a scaler can get silently wrong, and four copies is four chances.

---

### K12 — The feature-count guard is load-bearing, because broadcasting makes a mismatch *silent*
`transform` on a matrix with a different number of columns than `fit` saw is a
user error that numba **cannot** catch: an `(n, 1)` input against a stored
`(1, d)` statistic broadcasts and returns a perfectly well-formed `(n, d)`
matrix of nonsense. No shape error, no `NaN`, no warning — just wrong numbers of
the right shape, which then flow into a model and score plausibly.

Every transformer therefore records `n_features_` at `fit` and checks it in
`transform` and `inverse_transform`, and the check lives in `_ScalerBase` so it
cannot be forgotten by one of four. The error states both counts, because the
caller's next question is always "how many did it expect".

This is the only guard in `preprocess.b` with no natural backstop anywhere
downstream, which is why it is a decision rather than a detail.

---

### K13 — Encoders map through `searchsorted`, not a dict
The obvious encoder keeps a Bantu dict from category to code and loops over
rows. That is O(n) *interpreter* steps per column, and the interpreter costs
about a microsecond an element.

Chosen: `nd_unique` gives the sorted categories and `nd_searchsorted` maps a
whole column to codes in one native O(n log k) call.

The part that makes this more than an optimisation is that **the
unseen-category test falls out of the same call**. Clamp the returned positions
into range, `nd_take` the category each one landed on, and compare with the
input; a mismatch *is* an unseen value:

```bantu
$pos  = nd_searchsorted($cats, $col, null);
$safe = nd_clip($pos, 0, len($cats) - 1, null);
$hit  = nd_equal(nd_take($cats, $safe, 0), $col, null);   // false => unseen
```

`handle_unknown` then chooses between raising (naming the column and the value)
and mapping to a documented slot, and both branches are those same two kernels.
A dict-based encoder needs a second pass, or a per-row branch, to answer the
same question.

`OneHotEncoder` reuses it and builds each indicator block by broadcasting the
codes against a row of `0..k-1` — one comparison kernel per feature, no scatter
and no row loop.

---

### K14 — The scalers refuse `NaN` rather than computing a statistic from a smaller sample
scikit-learn's scalers compute `NaN`-aware statistics and leave the `NaN` in
place. `bkit`'s refuse, naming the column and pointing at `SimpleImputer`.

The reason is concrete, not philosophical: numba has `nd_nanmean`, `nd_nansum`,
`nd_nanmin` and `nd_nanmax`, and **no** `nanvar`, `nanstd`, `nanmedian` or
`nanquantile`. `StandardScaler` needs `nanstd`; `RobustScaler` needs
`nanmedian` and `nanquantile`. Supporting `NaN` in `MinMaxScaler` and
`MaxAbsScaler` — which only need the existing kernels — while `RobustScaler`
quietly produced `NaN` statistics would be worse than refusing in all four: a
surface that looks uniform and is not.

One rule, one exception, nothing else to remember: everything in
`preprocess.b` refuses `NaN`; `SimpleImputer` accepts it, because filling it is
its job. The refusal is in `fit`, `transform` **and** `inverse_transform`, so
there is no third case either — a scaler fitted on clean data and handed dirty
data would otherwise emit a `NaN` column silently.

**Forward path:** `nd_nanvar`, `nd_nanstd` and `nd_nanquantile` are a small
addition to numba's reduction surface; the Welford and selection kernels exist
and already thread. When they land this becomes a one-line change in
`_ScalerBase`, and the decision should be revisited rather than kept out of
habit.

---

### K15 — A zero-variance column gets scale 1, and that keeps the round trip exact
A constant column has standard deviation, range, IQR and max-abs all zero.
Dividing by it gives `NaN` for every row — silently, because `NaN` is a
perfectly good `f64` and nothing downstream objects to one.

Chosen: substitute 1 for a zero scale, which is scikit-learn's handling, and
which has a property worth stating rather than discovering. The column
transforms to exactly `x - center` = **0**, and `inverse_transform` adds
`center` back, so `inverse_transform(transform(x)) == x` holds **exactly** on a
constant column too — the gate does not need an exemption for it.

**Rejected:** raising on a constant column. Defensible, and it is what a
careful human would want told to them, but a single constant feature in a
hundred-column matrix is common and legitimate (a flag that happens to be
constant in this sample), and failing the whole fit for it would push users to
drop the guard rather than fix the data. A `NaN` was never an option.

---

### K16 — The mode is a run-length on a sorted column, not a count per unique value
`SimpleImputer(strategy="most_frequent")` needs the most common value per
column. Counting each unique value is O(k·n) with a Bantu loop per unique, and
k is data-dependent — a high-cardinality column makes it quadratic in practice.

Chosen: sort the column, then find the longest run entirely in kernels. The run
boundaries are `nd_nonzero(nd_diff(sorted) != 0)`, the run lengths are `nd_diff`
of those boundaries, and `nd_argmax` picks the longest. O(n log n) in native
code, with the only Bantu loop running over *columns*.

Sorting also solves the `NaN` problem for free, which is why `median` uses the
same route: `nd_sort` puts `NaN` **last** (verified against the kernel, not
assumed), so the first `c` elements of the sorted column are exactly its
non-`NaN` values in order, and both statistics are indices into that prefix.
There is no `nanmedian` kernel to call ([K14]), and this does not need one.

Ties go to the **smaller** value, because the column is ascending and
`nd_argmax` returns the first maximum — the same rule scikit-learn inherits
from `scipy.stats.mode`. A test asserts it, because a tie-break that drifts is
a silently different imputation.

---

### K17 — Tier 3 is its own file, not a section of `base.b`'s test
K1's roadmap said every new estimator joins the protocol registry in
`tests/bkit_base_test.b`. Writing K2 showed why it cannot: the registry has to
name estimators from every module, so wherever it lives, **that file includes
all of `bkit`**.

`base.b` is deliberately tiny because `btext` depends on it alone ([K7]).
Making its test include eleven modules would mean a bug in `ensemble.b` fails
`base.b`'s test — exactly the coupling `base.b` exists to avoid.

Chosen: `tests/bkit_protocol_test.b` carries the package-wide registry and is
tier 3 for every phase from K2 on. `tests/bkit_base_test.b` keeps its three
deliberate doubles, including the one that forgets `clone()`, so the file that
proves the *mechanism* stays independent of the files that use it.

Each registry entry also brings **its own X and y**. One shared matrix cannot
serve the package: `LabelEncoder` takes a single label column, the encoders need
repeated categorical values rather than forty distinct floats, and a regressor
needs a `y`. Sharing one matrix would have meant either skipping the estimators
it did not suit — the ones most likely to break the contract — or giving them a
fit that does not represent them.

---

### K18 — A permutation is `argsort` of random keys, not Fisher–Yates
```bantu
nd_argsort(nd_random_uniform([$n], 0.0, 1.0), null)
```
Two kernel calls. Fisher–Yates in Bantu is `n` interpreter iterations and `n`
separate RNG draws, which for a million-row shuffle is the difference between
milliseconds and minutes — and the C-style `for` silently stops at 100,000
iterations, so the obvious implementation would also be *wrong* above that size
without saying so.

It delegates to the one RNG ([C4]) without touching it: `nd_random_uniform`
draws from `nd_seed`'s stream, so the same seed gives the same permutation and
nothing in `bkit` holds RNG state.

**The honest caveat:** `argsort` of *distinct* keys is a uniform permutation.
Two equal `f64` keys are broken by index. At n = 1,000,000 the chance of any
collision at all is about 1 in 10,000, and a collision perturbs one adjacent
pair — so the bias exists and is negligible, which is worth stating rather than
implying that the method is exact.

---

### K19 — Splitters return index arrays, never data
`split` yields `[train_idx, test_idx]` as `i64` arrays, not `X_train`/`X_test`.

Two of the reasons are obvious — a 5-fold split of a 1M × 100 matrix copies
nothing, and `cross_val_score` can take rows once per fold. The third is the one
that decided it: **the invariants become checkable.** "No group appears in two
folds" and "every index is tested exactly once" are statements about indices.
Given only `X_train` matrices you would have to search for rows to verify
either, and `splitter_check` could not exist in the form it does.

---

### K20 — A splitter is not an estimator, and gets its own protocol
`KFold` has nothing to fit and nothing to predict. Putting it through the
estimator protocol would mean `fit`, `predict`, `transform`, `score` and
`clone` all raising on every splitter, and a `protocol_check` told to skip five
of its seven assertions.

So splitters have three methods — `get_n_splits()`, `split($X, $y, $groups)`,
`partitions()` — and their own `splitter_check`, which lives in `selection.b`
for the reason `protocol_check` lives in `base.b` ([K17]): one definition of the
contract, inherited by whatever is added later.

`partitions()` is on the protocol rather than assumed by the checker because the
invariant genuinely differs. `KFold`, `StratifiedKFold` and `GroupKFold`
partition the data exactly; `TimeSeriesSplit` does **not** — the earliest rows
are never tested, which is the point of it. A checker that assumed coverage
would have to exempt `TimeSeriesSplit` by name, and the next splitter added
would be exempted by whoever added it.

---

### K21 — No `random_state` on a splitter, and the requirement that follows
scikit-learn's splitters take a `random_state`. `bkit`'s do not. Reproducibility
comes from seeding **once**, with `nd_seed`, which is already how `numba` and
`btorch` work ([C4]).

**Rejected:** a per-splitter seed. To take effect it would have to call
`nd_seed`, which clobbers the global stream for everything downstream — a model
drawing its initial weights after a grid search would get a stream chosen by the
splitter. That is exactly the "each package seeds separately" failure C4 exists
to prevent, and it would arrive as an irreproducible model rather than as an
error.

The consequence is not a limitation, it is a requirement that was needed anyway:
**`cross_val_score` and the searches materialise their splits once and reuse
them for every candidate.** Re-splitting per candidate with a shuffled splitter
compares candidates on *different folds*, so the winner is partly a draw of the
RNG. With the folds fixed, a difference in score is a difference in the
parameters.

That property is also why the test for it needs a *shuffled* splitter. With an
unshuffled one it is unfalsifiable — two calls to `split()` return the same
folds — and a mutation that re-split per candidate passed the first version of
the test for exactly that reason.

---

### K22 — The fold-size rule is written down, and stratification rotates it
With `n` rows and `k` folds, the first `n mod k` folds get `floor(n/k) + 1` rows
and the rest get `floor(n/k)`. This is scikit-learn's rule, recorded because
"balanced folds" has several reasonable definitions and a different one silently
changes every cross-validated score a user compares against a Python baseline.

`StratifiedKFold` applies the same rule **per class**, and **rotates the
starting fold from one class to the next**. Without the rotation every class puts
its extra sample in fold 0: with three classes each having one extra, fold 0 ends
up three rows larger than the last. Each class is still balanced to ±1 either
way — so a test of class ratios alone would pass — but the folds are not, and a
fold 10% larger than its neighbour makes the per-fold scores incomparable.

The rotation is one accumulator, `rot = (rot + m_c mod k) mod k`, and it is the
difference between "stratified" and "stratified and balanced".

---

### K23 — `train_test_split` returns a named dict
```bantu
$s = sel.train_test_split($X, $y, 0.25, true, null);
$s.X_train   $s.X_test   $s.y_train   $s.y_test   $s.train_index   $s.test_index
```
scikit-learn's `X_train, X_test, y_train, y_test = train_test_split(...)`
interleaves the two variables rather than grouping them, and swapping two of
them yields a working program that trains on its test set. Bantu has no tuple
unpacking at all, so the positional form would have to be read as `$r[2]` and
`$r[3]`, which is worse still. Named fields cost nothing and cannot be
transposed.

The indices come back too, because a caller who wants to split a third array
the same way — sample weights, group labels — should not have to re-derive the
split, and re-deriving it with a shuffled splitter would give a *different* one.

---

### K24 — A mistyped parameter is an error
Found while designing K3, fixed in `base.b`: `set_params` accepted any key and
added it to `params_`. So a grid over a mistyped key — `with_men` for
`with_mean` — ran every candidate with identical settings, scored them
identically, and reported a "best" configuration it had never tried. The whole
protocol exists to prevent plausible wrong numbers, and this produced one.

`set_params` now refuses a key `get_params()` does not already hold, and names
the ones it takes. Presence is tested with `keys()` rather than `== null`,
because a parameter may legitimately *hold* null — `OrdinalEncoder`'s
`unknown_value` does — so a null read cannot tell "absent" from "set to null".

`GridSearchCV` validates the whole grid against a clone of the estimator
**before** the first fit, so a typo costs a message rather than a few minutes of
fitting. For a `Pipeline` that validation has to go through the estimator
anyway, since only the pipeline knows whether `reg__shift` names a real step.

---

### K25 — `ds.accuracy` moves to `bkit.metrics`, but btorch keeps its implementation
[C5] and [E14] say the metric moves with a **delegating alias** left in
`btorch`. The move happens; the delegation does not.

The reason is [E2]'s own argument, applied to itself. `btorch` is **1.0.0 and
gated on MNIST accuracy**; `bkit` is `0.3.0` and changes every phase.
Delegating would make the stable package depend on the churning one, so a
`bkit` release could break a `btorch` install — *"blast radius becomes release
cadence"*, which is the reason these are separate packages at all. A conditional
dependency (delegate if `bkit` is installed) was the third option and is worse:
two code paths for one metric, which is exactly what [B18] avoided in btorch by
composing convolution out of `im2col` and `matmul` rather than writing a second
path.

So `bkit.metrics.accuracy_score($y_true, $y_pred)` is the home, and
`btorch.datasets.accuracy($logits, $labels)` keeps its eight lines, marked
deprecated in the source and the CHANGELOG. They are not the same function —
btorch's takes logits and argmaxes them — so a **differential test** in
`tests/bkit_metrics_test.b` asserts they agree on the same inputs, over a hand
case and over 200 random rows. That test, not the delegation, is what stops them
drifting.

**Also rejected:** having `base.b`'s `score()` delegate to `metrics.b`. The
dependency would run the wrong way — `base.b` is the file everything else
depends on, and [K7] keeps it free of everything.

---

### K26 — Every classification metric is a view of one confusion matrix
`precision_recall_fscore_support` builds the matrix once and reads everything
off it: `tp` is the diagonal, `fp` the column sum minus it, `fn` the row sum
minus it, `support` the row sum. `precision_score`, `recall_score`, `f1_score`
and `classification_report` all call that function rather than recomputing.

The payoff is not the arithmetic saved, it is that **the zero-division rule
lives in one place** ([K27]). With four independent implementations, a class
that never appears could be handled one way by `precision` and another by `f1`,
and the macro average would disagree with the per-class array it was supposedly
averaging.

The matrix itself is built without a loop over samples: encode both label
arrays to codes, form `true_code · k + pred_code`, and `nd_bincount(..., k·k)`
reshaped to `(k, k)`. Three kernel calls for any number of rows — 200,000 rows
over 10 classes in 49 ms.

**The orientation is part of the contract:** rows are true, columns predicted.
Transposing it silently swaps precision and recall, so the test asserts cell
`[0][1]` is "true 0, predicted 1" rather than only checking the row sums.

---

### K27 — A zero-support class scores 0, not `NaN`
A class present in `y_true` but never predicted has `tp + fp = 0`, so precision
is `0/0`. A class never present but sometimes predicted has `tp + fn = 0`, so
recall is. `f1` is `0/0` whenever `precision + recall = 0`.

All three yield **0**, which is scikit-learn's `zero_division=0` default.

**Rejected: `NaN`.** It propagates into the macro average, so one absent class
turns the whole model's score into `NaN` — and `NaN` is a perfectly good `f64`
that nothing downstream objects to. That is the exact silent-wrong-answer shape
this package is built against.

**Rejected: raising.** Too strict. A class missing from one cross-validation
fold is normal, and a metric that refused to score such a fold would make
`cross_val_score` fail on ordinary data.

The test covers both directions — a class in `y_true` and never predicted, and
a class predicted but never true — and asserts the macro average is a finite
number computed *from* the zeros rather than around them.

---

### K28 — The curves emit one point per *distinct* threshold, and AP is not a trapezoid
**Tie handling.** With scores `[0.8, 0.8, 0.8]` and labels `[1, 0, 1]`, a curve
that advanced one sample at a time would trace a staircase through points no
threshold can actually produce — and the area under that staircase depends on
the order the equal scores happened to arrive in. **The AUC would change when
the input was shuffled.** So a point is emitted only at the end of each run of
equal scores, found with `nd_nonzero(nd_diff(sorted) != 0)` plus the last index
— the same construction the mode uses in [K16]. A test asserts the AUC is
unchanged when two tied samples swap places, which is the property the handling
actually buys.

**Two different rules on purpose.** `roc_auc_score` is the **trapezoid** over
`(fpr, tpr)`. `average_precision_score` is the **step sum**
`Σ (R_n − R_{n−1}) · P_n`. These give different numbers on the same data —
0.625 and 0.583 on the test's hand case — and scikit-learn uses exactly this
pair. The trapezoid is optimistic on a curve that steps *down*, which a PR
curve does, which is why AP does not use it. The test asserts both values and
asserts they differ, so neither can drift into the other's rule unnoticed.

The ROC AUC is cross-checked against the **Mann–Whitney statistic** — counting
the four positive/negative pairs by hand, a tie counting ½ — because that is a
completely different route to the same number and so cannot share a bug with
the curve code.

---

### K29 — `classification_report` returns a dict; the text is a separate function
A metric whose only output is a formatted string can only be tested by matching
that string, and then every change to a column width is a test failure — which
trains whoever hits it to update the expected string rather than to check the
numbers.

So `classification_report` returns the numbers, in scikit-learn's
`output_dict=True` shape (one entry per class plus `accuracy`, `macro avg` and
`weighted avg`), and `classification_report_text` formats them. The numbers are
asserted numerically; the formatter is asserted only to mention every class, to
format to three decimals, and to produce the right number of lines.

The formatter rounds explicitly rather than using `str()`, because `str()` gives
six significant digits — the first of the three rules carried from btorch.

---

### K30 — `r2_score` raises on a constant target; MAPE clamps instead
`R² = 1 − SSE/SST`, and a constant target has `SST = 0`: the metric's own
denominator is gone. scikit-learn returns `0.0` with a warning.

`bkit` **raises**, for two reasons. One, `base.b`'s `score()` already did so
before this file existed ([K1]'s test asserts it), and one package should not
disagree with itself about the same formula. Two, `0.0` makes a *meaningless*
comparison look like a *bad* one — a reader sees a number and concludes the
model is useless, when in fact R² had nothing to measure. The error names
`mean_squared_error` as the metric for that case.

`mean_absolute_percentage_error` is the mirror image and is handled the other
way round: a zero in `y_true` makes one term infinite, and the denominator is
**clamped** to `eps` rather than raising. The asymmetry is deliberate — a
constant target breaks R² for *every* sample, while a single zero among
thousands of nonzero targets breaks one term of a mean. Refusing the whole
metric for that would be out of proportion. The consequence is that the result
is bounded rather than exact at a zero target, which is stated at the function
because a bounded-but-wrong number is only safe if the reader knows.

---

### K31 — The Gram matrix is never formed, and the measurement is the argument
The roadmap asked for *"normal equations via numba's `lstsq`; `solve` for
well-conditioned"*. The second half is wrong.

A degree-9 polynomial design on 60 points — an ordinary fit, not a contrived
one:

| | value |
|---|---|
| condition number of `X` | 2.6 × 10⁶ |
| condition number of `XᵀX` | **6.9 × 10¹²** |
| max coefficient error, `lstsq` | 1.2 × 10⁻⁹ |
| max coefficient error, normal equations | **2.8 × 10⁻³** |

Forming `XᵀX` **squares the condition number**, and the normal equations came
out *a million times* less accurate — a 0.3% error in coefficients, with
nothing in the output to show it. Against that, `lstsq` cost 41 ms versus 7 ms
on a 5000 × 60 problem, once per fit, and on a well-conditioned problem the two
agree to 2.4 × 10⁻¹⁶.

**Rejected: making it conditional.** "Use `solve` when well-conditioned"
requires knowing the condition number, which costs an SVD — more than the
`lstsq` it was avoiding. And the caller cannot be asked to know: the whole
hazard is that an ill-conditioned design looks exactly like a well-conditioned
one until the answers are wrong.

The test re-derives this rather than trusting it: it asserts both that `lstsq`
stays under 1e-6 **and** that the Gram route exceeds 1e-4 on the same data, so
the decision is checked on every run instead of remembered.

---

### K32 — `Ridge` is least squares on an augmented system
Ridge's closed form, `(XᵀX + αI)b = Xᵀy`, needs the matrix [K31] just rejected.
It is not needed:

```
minimise ‖Xb − y‖² + α‖Pb‖²   ==   minimise ‖ [    X     ] b − [ y ] ‖²
                                              [ √α · P   ]     [ 0 ]
```

Stack `√α` rows under the design and zeros under the target, then `lstsq`.
Three things fall out:

* the Gram matrix is never formed, so Ridge inherits [K31]'s accuracy;
* `P` selects the penalised columns, so **the intercept is excluded by
  construction** rather than by remembering to exclude it;
* it explains what the penalty does numerically — the added rows raise the
  smallest singular value to at least `√α`, so a rank-deficient design becomes
  full rank. Ridge is *better* conditioned than the fit it regularises, which
  is why a closed form is safe here and not in [K31].

The test checks it against the textbook `(XᵀX + αP)` solve on a small
well-conditioned matrix, where that form is trustworthy — two independent
routes to the same coefficients, agreeing to 1e-9.

---

### K33 — The iteration cap is audible, on stderr, and does not raise
Coordinate descent that stops at `max_iter` without converging returns
coefficients that are **wrong**, not approximate — and every number computed
from them afterwards is wrong too, with nothing in the output to say so.

So: `converged_` and `n_iter_` are on the estimator and asserted by a test, and
hitting the cap prints a warning to **stderr** via `eprint`. Stderr, not
stdout, because a library's diagnostic that a pipeline's output can swallow is
a diagnostic nobody reads — the same argument that fixed `--quiet` for the
`[class]` lines.

**Rejected: raising.** Hitting `max_iter` on hard data is normal. A user who
wants more iterations should get a warning and a number, not an exception in
the middle of a cross-validation that then reports nothing at all.

**Rejected: silence plus a flag.** The flag is right and insufficient: nobody
checks a flag they do not know exists. The warning is what makes the flag
discoverable.

The warning names what to change — raise `max_iter`, loosen `tol`, or scale `X`
— because coordinate descent converges far faster on columns of comparable
magnitude, and "scale your features" is the actual fix nine times in ten.

---

### K34 — `LogisticRegression`: binary IRLS, multiclass one-vs-rest
Binary uses **IRLS** — Newton on the log-likelihood — where each step is a
weighted ridge solved by [K32]'s augmented `lstsq`. Five to ten iterations on
ordinary data, quadratic convergence, no learning rate to tune.

Multiclass is **one-vs-rest**: `k` binary fits, prediction by the largest
decision value. Multinomial softmax needs a general optimiser (L-BFGS) because
its Hessian is a `k·p × k·p` block matrix — a phase of its own, not a line of
this file.

**What one-vs-rest actually costs**, since "it is worse" is usually said
without saying how: for **prediction** it is not worse — `argmax` over `k`
independent fits and `argmax` of a softmax fit agree on the great majority of
points. What it costs is **calibration**: the `k` sigmoids do not sum to 1, so
`predict_proba` normalises them, and that normalisation is an approximation
rather than a model. scikit-learn's `liblinear` solver does exactly this and
documents it the same way. The test asserts the normalised rows sum to 1 so the
approximation is visible in the suite rather than implied by the docs.

**The L2 penalty is not optional.** On separable data the unpenalised
likelihood is maximised by coefficients of infinite magnitude, so IRLS diverges
with its weights `p(1−p)` going to zero. `C` (inverse strength, as in
scikit-learn) bounds `b`, and `p` is clipped away from 0 and 1 so the weights
cannot underflow to exactly zero. A test drives it at `C = 1e6` — the weakest
penalty the model allows — on perfectly separable data and asserts the
coefficients stay finite.

---

### K35 — `SGD*` is mini-batch, and that is a different optimiser
"One pass per epoch, `nd_*`-vectorised" and "stochastic gradient descent" are
in tension: true per-sample SGD is `n` interpreter iterations an epoch, and the
interpreter costs about a microsecond a step — a 100,000-row epoch is a tenth
of a second of pure overhead before any arithmetic.

So these are **mini-batch** gradient descent, default batch 256, where each
step is one `matmul`. The batch is a declared parameter, not a hidden one.

This is an honest difference from scikit-learn's `SGDClassifier`, which really
does take one sample at a time: **the optimisation path differs, so the
coefficients differ**, though both minimise the same objective. What is asserted
instead is the property that matters — on a well-conditioned problem
`SGDRegressor` must approach `LinearRegression`'s closed-form coefficients, and
it does, to 8.8 × 10⁻⁹. An optimiser is correct when it finds the answer the
closed form already knows; reproducing another library's trajectory would be a
weaker claim and an unmaintainable test.

**The regressor centres `X` and `y`** and recovers the intercept afterwards,
like `ElasticNet`. Writing the test for "the intercept is not penalised" found
why it has to: learning the intercept by descent starts it at 0 and makes it
travel the whole way to `mean(y)`, while the step size decays as
`1/(1 + η₀·α·t)` — so a strong penalty throttles exactly the parameter with
furthest to go. Measured on a target centred at 50 with `α = 5`: the intercept
reached 37.1 after 600 epochs and was still climbing. Centring removes the
problem instead of tuning around it.

**The classifier does not centre**, because centring a 0/1 label would change
the logistic loss into a different objective. Its intercept is learned, which
is fine — on the logit scale it is O(1). It is still excluded from the penalty,
and the test for that had to assert the **intercept** rather than accuracy:
with 90/10 classes, penalising the intercept pulls it from −0.75 toward −0.15
and *raises* accuracy from 90.3% to 96.7%, because the model then predicts the
minority class at roughly its true rate instead of never. A metric can improve
while the mechanism is wrong.

---

### K36 — The SGD step size is not coupled to the penalty
The first schedule was `η₀ / (1 + η₀·α·t)`. It is broken at **both** ends, and
both were measured rather than reasoned about:

* **Strong penalty, collapsed step.** At `α = 2` on a 90/10 classification the
  intercept read −0.754 after 400 epochs, −0.938 after 4,000 and −1.046 after
  20,000 — still moving, never reporting convergence — against the **−2.069**
  that IRLS gives for the same objective. The optimiser was not converging
  slowly; it was being governed by the one parameter that has nothing to do
  with step length. Centring `X` and `y` ([K35]) hid this for the *regressor's
  intercept* by computing it in closed form, but the coefficients and the whole
  of `SGDClassifier` were still throttled.
* **No penalty, no annealing.** At `α = 0` the schedule never decays, so there
  is no annealing precisely where gradient noise most needs it.

`learning_rate` is now explicit, and the default depends only on `t`:
`"invscaling"` = `η₀ / (1 + t)^power_t` with `power_t = 0.25`, `"constant"` =
`η₀`, `"optimal"` = `1/(α·(t + t₀))` with `t₀ = 1/(α·η₀)` so that `η(0) = η₀`
under all three. The same `α = 2` fit reaches −2.031 in 400 epochs under the
default.

`"optimal"` is the old rule, **kept rather than deleted**: it is the correct
schedule for a strongly convex objective — the strong convexity constant *is*
`α` — and it is scikit-learn's name for it. It now has to be asked for, and
requires `α > 0`.

**Why `invscaling` rather than `constant`**, which taste cannot settle:

| | noiseless target | noisy target (σ = 0.5) |
|---|---|---|
| `constant` | 8.4 × 10⁻⁹ at 175 epochs | 7.8 × 10⁻³ |
| `invscaling` | 6.1 × 10⁻⁴ at 400, **9.7 × 10⁻¹¹** at 2,000 | **2.1 × 10⁻³** |

A decaying step is *slower early* on a clean problem and **not capped** — given
the epochs it converges further than a constant one. On a noisy problem it is
nearly four times closer, because the decay is what lets the iterate settle
rather than bounce around the optimum. Real targets are noisy.

**Not claimed:** the usual robustness argument for decay. Neither schedule
diverged at `η₀ = 5` on this problem, so that reason was tested and did not
hold; the noisy-target result is the one doing the work.

**A test-design note worth keeping.** The first assertion that `power_t` is
applied passed even with the value hardcoded, because the two fits drew
different mini-batch shuffles from the global RNG — it was measuring RNG
variation, not the parameter. The comparison now re-seeds before each fit, and
a companion assertion checks that the same seed and schedule give bit-identical
coefficients, which is what makes the comparison mean anything.

---

### K37 — `ColumnTransformer` lives in `compose.b`, not `base.b`

`Pipeline` is in `base.b` because the protocol harness needs it and it depends
on nothing but the contract. `ColumnTransformer` is the **only** part of bkit
that knows `arctic` exists (design doc §8), and `base.b` is what `btext`
imports for the contract alone.

Putting them together would make importing the estimator protocol drag a
dataframe package behind it. So composition splits by dependency, not by
subject matter.

**And `compose.b` does not `include` arctic either.** It duck-types: a frame is
an instance carrying `names`, `cols` and `ncols`. Reading an undefined field on
an instance yields null rather than raising, which is the same mechanism
btorch's `is_dataset` uses. `arctic` is therefore an **optional** dependency in
`package.json` — bkit works fully without it, and only the by-name column path
needs it.

**Rejected: a marker field added to arctic's `DataFrame`.** It is the cleaner
test, and btorch does exactly that with `__bt_module`. But this is the only
consumer in the ecosystem, and asking another package to carry a flag for one
consumer inverts the dependency the rest of this decision is about. If a second
consumer appears, the marker becomes right.

---

### K38 — blocks are concatenated in SPEC order, not column order

A caller can predict spec order. They cannot predict column order, because a
`OneHotEncoder` on one input column can emit any number of outputs — so
"sorted by first input column" would still leave them unable to say where
feature 37 came from.

Hence `output_ranges()`, which returns `[name, start, stop)` per spec plus the
remainder. It is not decoration: a 40-column one-hot block is otherwise
unattributable, and *"which input produced feature 37"* is the first question
anyone asks of a fitted composition. The test asserts the ranges, not just the
total width.

---

### K39 — a column may feed two transformers; the same column twice in one spec may not

Across specs it is legal and useful — a column can be both scaled and binarised
(sklearn allows this too). Within one spec it would transform the column twice
and silently widen that block by one, which no caller ever means. So the
duplicate check is **per spec**, at fit, where the indices are resolved.

`remainder` is computed from the union of all specs' columns, so a column used
twice is still "used" once for that purpose, and the passthrough block is
emitted in **ascending index order** — X's own order, not the order a dict
iteration happened to produce.

---

### K40 — a reordered frame is refused at transform, not silently mistransformed

Column names resolve to **positions** at fit time, which is what makes the array
and frame paths one code path after resolution. The consequence is that a frame
whose columns were reordered between `fit` and `transform` would resolve the
same names to different positions and transform the wrong data — with the right
shape and plausible numbers.

So `transform` records and compares the fitted column *names*, not just the
count. This is the K-series' recurring criterion: the failure worth building
machinery against is the one that produces a wrong answer looking like a right
one.

A width change between fit and transform is caught for the same reason — a
block that emits a different number of columns would shift every later block's
meaning, so it is reported with both widths and the offending spec's name
rather than producing a misaligned matrix.

---

### K41 — `fit` is `fit_transform`, and `fit` is the one that delegates

Fitting a composition already computes every block, so `fit` followed by
`transform` would do all of the work twice. `fit_transform` is the real
implementation and `fit` calls it, discarding the result — the opposite of the
base class's default, and deliberate.

The cost is one wasted concatenation when a caller only wanted `fit`. The
alternative is running every sub-transformer's `fit_transform` and then its
`transform` again, which for a 20-spec composition over 5000 rows is measurably
worse and, more importantly, would let a stateful transformer see the data twice
per fit.

**Also why `n_features_out()` and `output_ranges()` require a fit:** the widths
are *learned*, not declared. A `OneHotEncoder`'s width is a property of the
data, so there is no honest answer before fitting, and returning a guess would
be worse than raising.

---

### K42 — one criterion serves both trees, because the gain IS Gini (up to a factor)

Both `DecisionTreeRegressor` and `DecisionTreeClassifier` set `g = -y`, `h = 1`
and use the regularised gradient-boosting gain

    gain = ½[ G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) ] − γ

which is also exactly what K8's booster will use. That is not a compromise in
either direction:

**Regression — it is variance reduction.** With `g = −y`, `h = 1`, `λ = 0`:
`G = −Σy`, `H = n`, so `G²/H = n·ȳ²` and the gain is
`½[n_L ȳ_L² + n_R ȳ_R² − n ȳ²]` — scikit-learn's `squared_error` criterion
times ½. The leaf value `−G/(H+λ)` is `Σy/(n+λ)`, the mean at `λ = 0`.

**Binary classification — it is proportional to Gini decrease.** With
`y ∈ {0,1}` and `p = Σy/n` the same expression is `½[n_L p_L² + n_R p_R² − n p²]`.
Expanding the weighted Gini decrease and using `n_L p_L + n_R p_R = n p`:

    Σ n_m·Gini_m decrease = 2[n_L p_L² + n_R p_R² − n p²] = 4 × gain

A positive constant, so **the argmax is identical** — this picks the split
`criterion="gini"` picks, and the leaf value is the positive-class proportion,
i.e. the probability.

**The test computes the Gini table by hand** from counts, with no reference to
the gain formula, asserts the kernel picks the same cut, and asserts the ratio
is 4.0 to 1e-9. A derivation on paper is not evidence that the code implements
it.

**λ defaults to 0 for a tree**, not the booster's 1: a decision tree is
expected to report its leaf's mean, and `λ > 0` shrinks it toward zero. The
test pins that too — `Σy/(n+λ) = 12/6 = 2` against a mean of 4.

---

### K43 — multiclass is one-vs-rest, and that is a real difference from sklearn

scikit-learn grows ONE tree whose leaves hold a K-way distribution. This grows
K trees and takes the argmax. The predictions differ, and the documentation says
so rather than claiming a match.

It is the consistent choice here because the ecosystem's own GBDT design already
uses one tree per class per round (design doc §8.4), so multiclass boosting and
multiclass trees share a shape.

**What it would take to do it properly:** multiclass Gini is the per-class gain
*summed over K histograms before the argmax*, which needs a `tree_best_split`
that takes a list of histograms rather than one. That is a small kernel
extension and it is recorded as a **K8 item** — not faked here by averaging
one-vs-rest gains, which is a different criterion wearing the right name.

One-vs-rest scores do not sum to 1, so `predict_proba` normalises them. A row
where every tree says "not mine" would divide by zero, so it falls back to
uniform rather than returning `NaN`.

---

### K44 — the NaN direction is learned, and the scan and the partition agreed only after this was fixed

The NaN bin is the **highest** bin index per feature, so a plain prefix scan
leaves it in the right child for every cut — a fixed policy masquerading as an
algorithm. Worse, `tree_partition` was first written with `nan_left` defaulting
to *true*, so the partition would have sent missing rows the opposite way from
the scan that chose the split. The tree's own splits would not have reproduced
their own gains.

**Found by writing the design comment**, before any of it ran: the two defaults
were in the same file and disagreed.

Fixed properly rather than by matching the defaults: `tree_best_split` scans
each feature **twice**, once with the NaN bin's `(G,H,n)` added to the left
accumulator and once without, and returns `nan_left` alongside the split. This
is XGBoost's sparsity-aware behaviour, and it matters — imputing to the mean
first is both lossy and a different model.

The NaN-left pass also admits `bin = -1`, the cut with no value bins on the
left: the **missing-vs-present** split. `tree_partition` therefore accepts
`bin >= -1`, and its `nan_left` defaults to *false* (matching the scan's first
pass) rather than true.

The grower asserts that neither child came back empty. The guards should make
that unreachable; it is checked anyway, because an empty child's histogram is
all zeros and its leaf value is `0/λ` — a plausible-looking number from a node
that represents nothing.

---

### K45 — the hessian guard skips before the division, not after it

A saturated logistic gives `h → 0`, so with `λ = 0` the term `G²/(H+λ)` divides
by zero.

The tempting reasoning is that this is self-correcting: a `NaN` gain loses every
`>` comparison, so a `NaN` split can never win. That is true and it is not the
risk. **An infinite gain wins every comparison**, and `G²/0` with `G ≠ 0` is
`+inf`, not `NaN` — so the split scan would pick a child with no weight in it,
with maximum confidence.

So a child whose `H + λ` is not strictly positive is skipped **before** the
division. Written as `!(H + λ > 0.0)` rather than `H + λ <= 0.0` so a `NaN`
total is also caught.

The test drives it deliberately: every hessian zero with `λ = 0` must return
`feature = -1` and gain `0`, the *same* histogram with `λ = 1` must split
normally (proving the guard is about `H + λ` and not about refusing the data),
and one zero-hessian row among healthy ones must not produce an infinite gain.

---

### K46 — thresholds are raw values, so a fitted tree is one matrix

`tree_predict` takes `(nodes, X)` and nothing else. The design doc's sketch had
`(nodes, X, edges)`, with bin indices as thresholds; storing the bin's upper
**edge** as a raw value instead removes the edge table from prediction
entirely.

Consequences, all of them good:

- A fitted tree is one `[n_nodes, 7]` f64 matrix — `(is_leaf, feature,
  threshold, left, right, value, nan_left)`. K11's save/load is then trivial,
  and the binned handle is purely a *training* structure.
- Prediction is exact on values the training set never contained, where a bin
  lookup would have to extrapolate.
- The `-∞` threshold expresses the missing-vs-present split with no special
  case in the traversal: no present value satisfies `x <= -∞`.

`-∞` has to be built through the array path — Bantu raises on scalar division by
zero, while `nd_log(0.0)` on an array is `-inf`.

**Every node is validated once, before the row loop**, not per sample: a child
index outside the tree, a self-child, or a split on a feature `X` does not have
would otherwise be a per-row bounds check in the hot path, or a segfault. The
traversal is also bounded by the node count, so a cycle raises instead of
hanging — the four-minute hang in K2 is the precedent for not trusting a loop
to terminate because its data "should" be acyclic.

---

### K47 — the opaque binned matrix gets accessors, for the tests

[K1] made the binned matrix an opaque handle to get one byte per cell. The
consequence nobody wrote down is that an opaque structure with no window is a
structure whose contents are asserted by hope.

So `tree_bin_shape`, `tree_bin_nbins`, `tree_bin_edges`, `tree_bin_at` and
`tree_bin_bytes` exist **for the tests, not for callers** — and they are what
make the suite possible at all:

- `tree_bin_at` lets the reference histogram be computed in Bantu from the same
  bins the kernel used, so `tree_hist` is checked against something that is not
  itself.
- `tree_bin_bytes` asserts the K1 claim directly: 200000×50 is **10,000,000
  bytes**, not 80,000,000.
- `tree_bin_nbins` is how the test knows a 7-distinct-value column got 7 bins
  and a constant column got 1.

Bins are taken from the **sorted distinct** values, not from quantiles of the
raw array: a low-cardinality integer column then gets its own cardinality in
bins rather than 256 mostly-empty ones, and a constant column gets exactly one.
Quantiles of the raw array would place several edges between the same pair of
values, producing empty bins that every later scan still has to walk.

---

### K48 — the bin assignment was off by one, and the GAIN was still right

`tree_bin` assigned bins with `std::upper_bound`. The contract is *"bin b holds
values ≤ edges[b]"*, i.e. `bin(x) = min{b : edges[b] ≥ x}` — which is
`lower_bound`. `upper_bound` finds the first edge **strictly greater** than `x`,
so a value sitting exactly on its own edge was pushed one bin to the right.

Measured on 8 distinct values `0..7` with 8 bins and edges `[0,1,2,3,4,5,6]`:

    bin per row: [1, 2, 3, 4, 5, 6, 7, 7]      (wrong)
    bin per row: [0, 1, 2, 3, 4, 5, 6, 7]      (fixed)

Bin 0 was empty and the top two values were collapsed into one bin.

**What makes this worth a decision entry is what did *not* fail.** The split's
*gain* was correct — `tree_best_split` reported `0.5625`, exactly the Gini
argmax's `2.25 / 4`, because the same row partition was still reachable one bin
over. So:

- the brute-force reference agreed (it reads the same histogram);
- the "Gini decrease = 4 × gain" assertion **passed**;
- `tree_hist` against its Bantu reference **passed** (same bins both sides);
- only the independently computed **bin index** disagreed.

And the bin index is what `_threshold` looks up, so `edges[bin]` was one row
wide: the depth-1 regressor put five rows in a leaf that should have held four,
and failed its exactness assertion by 4.0.

**The lesson for the rest of the `tree_` family.** A test that asks "is the
gain right" cannot see this class of fault, because the gain is computed from
the histogram and the histogram is computed from the same wrong bins — both
sides of that comparison share the error. What caught it was asserting the
*index* against a value derived with no reference to the kernel at all (a Gini
table computed from counts). Every kernel in this family now has at least one
assertion of that kind, and K47's accessors exist to make them possible.

---

### K49 — `get_params()` must not return a key `set_params()` refuses

`ColumnTransformer.get_params()` returned `n_transformers` alongside
`remainder`, and `set_params()` accepted only `remainder`. The protocol test
found it immediately — `protocol_check` takes the **first** key `get_params()`
returns and feeds it straight back into `set_params()`, which is the invariant
`GridSearchCV` depends on: a search addresses a parameter by the name
`get_params` gave it.

Three ways out, and the choice matters:

| | verdict |
|---|---|
| accept `n_transformers` in `set_params` and apply it | impossible — the count is the length of the spec list |
| accept it and ignore it | **worse than the bug.** `set_params({"n_transformers": 5})` would succeed and change nothing, which is exactly the silent failure [K24] exists to prevent |
| **stop exposing it as a parameter** | **chosen** — it is derived structure, not a hyperparameter |

So it is a method, `n_transformers()`, and `get_params()` returns `remainder`
plus the `"<name>__<param>"` keys. Everything `get_params` offers is now
settable.

**`Pipeline` keeps `n_steps`** and its `set_params` accepts it, which is the
same shape and is left alone: it is a shipped surface, and setting it is
harmless because `get_params` recomputes the value from `len(this.steps)` on
every call rather than reading it back. Noted here so the difference is a
recorded decision rather than an inconsistency someone finds later.

---

### K50 — a malformed column list fails at construction, where it was written

`ColumnTransformer.init` validated spec shape, names and estimators but left
the **column list** to `_resolve` at fit time. The init comment already
promised the opposite — *"a malformed spec should fail once, where the caller
wrote it"* — and two tests written against that promise failed.

An empty column list and a *literally* repeated index need no knowledge of X, so
they are checked at construction. What still needs the width is caught at fit:
on a 4-column X, `[0, -4]` is the same column written two ways. So there are two
layers, each with its own message — and the fit-time check cannot be removed,
because the construction-time one cannot see it.

A grid search clones and refits many times; a malformed spec should raise once,
at the line that wrote it, not once per fold.

---

### K51 — `n_nodes()` reported a third of a 3-class model's size

A multiclass `DecisionTreeClassifier` holds K node arrays in `trees_`, and
`nodes_` was aliased to `trees_[0]` so that `_TreeBase`'s accessors had
something to return. `n_nodes()` read `np.shape(this.nodes_)[0]` — so a 3-class
model reported **one third of its own size**.

That is a wrong number rather than a missing one, which is the category this
package keeps finding and the reason the fix is recorded rather than quietly
applied:

- `n_nodes()` now sums over every tree.
- `nodes($which)` takes a tree index instead of pretending there is one, and
  refuses an out-of-range one by naming how many there are.
- `n_trees()` says how many: 1 for a regressor or a binary classifier, K for
  one-vs-rest.

`trees_` is also initialised to `null` in `_TreeBase.init` rather than only on
the classifier. Reading an undefined field on an instance yields `null`, which
would have made the `trees_ == null` test accidentally correct for the
regressor — and relying on that is exactly the subtlety that makes
`compose.b`'s duck-typing ([K37]) something to use deliberately and not by
accident.

---

### K52 — a mutation that is "caught by crashing" is caught, and is still worse

The `tree_` mutation battery broke `tree_hist`'s count channel (`cell[2] += 1.0`
→ `+= 0.0`). The suite did not report a failure — it **aborted**, with no
`PASS:` line at all. The battery scored that as caught, correctly: a suite that
does not print green is red.

But an uncaught throw ends the run, so every assertion after it is never
evaluated. For the battery that is harmless; for diagnosing a real regression it
is the K2 problem again — *"a throwing assertion aborted the whole preprocess
suite, hiding 40 assertions"* — which is why `safe_ok` exists. `bkit_tree_test.b`
has `safe_ok` but uses it in only two places, so most of its estimator section
is one throw away from hiding the rest.

**Recorded rather than fixed now**, deliberately: converting the suite wholesale
is a mechanical change to a file the battery is currently reading, and doing it
mid-battery would invalidate the remaining results. The improvement is to wrap
every estimator-level assertion in `safe_ok`, so a throw is attributed to the
assertion that caused it and the rest still run.

**What it already tells us about the kernel**, though, is useful: zeroing the
count channel makes `min_data` unsatisfiable for every cut, so no split is ever
found — and something downstream then threw rather than degrading. A grower that
cannot split should produce a single-leaf tree, not an exception. Worth checking
which guard fired once the battery is done; the candidates are the empty-child
assertion and `_threshold`'s "no bin edges" refusal, both of which are supposed
to be unreachable.

---

### K53 — the `tree_` battery so far: 3 of 3, and two of them by crashing

The first `tree_` mutation battery was interrupted part-way (the work was
committed at that point and the remainder re-run afterwards), so this records
what it had established:

| mutation | result |
|---|---|
| `tree_bin` back to `upper_bound` — i.e. [K48] reintroduced | **caught**, 4 assertions red |
| `tree_hist` drops the count channel (`cell[2] += 0.0`) | **caught**, by abort |
| `tree_hist` swaps the gradient and hessian channels | **caught**, by abort |

T1 is the one that matters most: it proves the off-by-one that shipped and was
fixed is now *gated*, so it cannot come back silently. The assertion that
catches it is the bin-index comparison against an independently computed Gini
argmax — exactly the one [K48] argues for.

T2 and T3 were caught by **aborting** rather than failing cleanly, which is
[K52]: `bkit_tree_test.b` needs `safe_ok` around its estimator section so a
throw is attributed instead of ending the run. Both also point at the same
unanswered question — a grower that can find no split should produce a
single-leaf tree, not an exception — and the guards that could be throwing are
both documented as unreachable. That is worth chasing on its own terms, not
just as test hygiene.

**Both halves are now resolved, and neither resolution was test hygiene.**
Chasing the throw found [K55]: a third site, `_leafValue`, divided by `H + λ`
with no guard at all, so a zero-hessian node raised `Division by zero` out of
the middle of `_grow`. A grower that can find no split now returns a single-leaf
tree with value 0 — gated four ways, and reached two different ways (a zero
hessian, and a row subsample whose target is constant). The attribution itself
is [K56]: all 33 sections are wrapped, and the same two mutations that used to
report *"(crashed)"* now report `PASS: 79  FAIL: 33` with the throwing section
named. T4–T12 were re-run against the restored kernel afterwards.

---

### K54 — histogram subtraction landed in K7's grower, and its gate is per channel

Subtraction was designed as a K8 item (§8.6) on the reasoning that the booster
is where the cost lives. It went into K7's grower instead, because the grower is
*shared* — K8 adds a boosting loop over it, so an optimisation inside it is
work K8 does not repeat, and more importantly it is work K8 does not have to
re-gate.

A child's histogram is its parent's minus its sibling's. The grower builds the
**smaller** child from the data and subtracts for the larger, which roughly
halves the histogram work per level. The queue item grew a fourth slot to carry
the histogram down from the parent; the root's is `null` and is built directly.

**The gate I designed for it was false.** §8.6's first draft asserted the
subtracted histogram would be *bit-identical* to one built from the child's own
index set. `tree_hist` accumulates in index order, so the parent sums rows
`0..n−1` while the sibling sums a subsequence, and `sum(A ∪ B) − sum(A) =
sum(B)` does not hold exactly in floating point. Writing the assertion down
before writing the code is what exposed it — the same order of operations that
caught [K44]'s `NaN` direction.

So the gate splits by **channel**, which says more than a single tolerance
would:

| channel | assertion | why |
|---|---|---|
| count | **bit-identical** via `nd_tobytes` | counts are integers held in doubles, all exactly representable, so any difference is a bug and not rounding |
| gradient, hessian | `< 1e-12`, and the **worst observed** difference is printed | a drift from 1e-16 to 1e-9 then shows up as a number rather than as a still-passing assertion |

Plus the property the grower actually depends on, which neither of those implies
on its own: both histograms must choose an **identical split**. A tolerance on
the channels permits a difference; a tie near the top of the gain ranking could
in principle turn that difference into a different cut, and the direct assertion
is the only thing that rules it out.

Observed on the test's dataset: both differences are exactly 0. That is not
evidence the identity holds — it is a seven-row matrix whose sums happen to be
exact — which is why the tolerance stays and the number is printed rather than
asserted to be zero.

The error does not accumulate across levels: each child derives from its
parent's histogram, not from a running total, so the depth of the tree does not
enter the bound. This is what LightGBM and XGBoost both accept.

`bkit_tree_test.b` 123 → 127 assertions.

---

### K55 — the kernel guarded the gain, the caller divided by zero

[K45] is the record of `tree_best_split` refusing a child with
`!(HL + λ > 0.0)`: the danger with a saturated hessian is not a `NaN` gain,
which loses every comparison, but `G²/0` with `G ≠ 0`, which is `+inf` and
**wins** every comparison. The kernel has had that guard since it was written.

`_leafValue` computes `−G / (H + λ)` **from the same two quantities** and had no
guard at all. In Bantu a scalar `/ 0` raises (an array `0/0` is `NaN`), so a
node whose hessians sum to zero did not produce a wrong leaf — it threw
`Division by zero` out of the middle of `_grow`, with no node, no tree and no
indication of which node.

**Reachability is the part worth being precise about.** It is *not* reachable
from K7's two estimators: both set `h = 1` per row, so `H = n ≥ 1` and the
denominator is at least `1 + λ`. It is reachable from **K8's booster**, where
logistic `h = p(1−p)` underflows to 0 across a saturated node and `reg_lambda`
defaults to 0 — so the first thing K8 does with this grower would have hit it.
That is precisely why it is fixed in the grower and not in the booster: there is
one grower ([§8.6]), and the defect is the *asymmetry* between a kernel that
guards and a caller that does not, not the booster's loss function.

**Zero is the correct value, not a fallback.** `−G/(H+λ)` is the minimiser of
the second-order approximation of the loss; at `H + λ = 0` that approximation
has no curvature and its minimiser is unbounded, which is an artefact of the
approximation rather than a step worth taking. XGBoost's `CalcWeight` returns 0
in exactly this case and LightGBM does the same. Written `!($d > 0.0)` so a
negative total (a non-convex loss) and a `NaN` total are caught too — character
for character the kernel's guard.

Gated four ways, and the mutation was run: removing the guard turns the section
red with 4 failures rather than aborting the file.

| assertion | what it pins |
|---|---|
| all-zero hessians, `λ = 0` → a tree comes back | it does not raise |
| that tree is `[1, 7]` | a grower that can find no split yields a **single leaf**, which is [K52]'s open question answered |
| its value is `0.0` | not `inf`, not `NaN` |
| the same `g`, `h` with `λ = 1` grow a real tree | the guard is about `H + λ`, not about refusing the data |
| hessians that **cancel** to exactly zero | the negative-hessian path reaches the same guard |

The general lesson, recorded in the language traps as well: **a guard the native
kernel applies, every Bantu caller computing from the same quantities must apply
too.** The kernel having one is not protection for the caller.

---

### K56 — a throw must name its section, and a `def` inside a `try` disappears

[K52] asked for this: two `tree_` mutations were "caught by aborting", which
counts as caught and is still worse than a clean red, because the battery
learned nothing about *which* assertion or *which* guard, and every section
after the throw went unreported.

`bkit_tree_test.b` now wraps **each of its 33 sections** in its own
`try`/`catch`, and a throw is attributed:

```
  FAIL  [section aborted] tree_hist over a subset
          threw: {message: ..., line: 212}
```

One failure, named by section, and the remaining sections still run and still
report. The whole-file alternative — one `try` around everything — gives one
attribution and loses every later section, which is most of what was wrong with
aborting in the first place.

This is cheap only because of a Bantu property that had to be verified rather
than assumed: **a top-level `try` block does not open a new scope for
variables.** Anything assigned inside it is visible after the `catch`, so the
file's straight-line flow — later sections reading `$B`, `$g`, `$hist` from
earlier ones — is unchanged. Converting every assertion to a closure-taking
`safe_ok` was the alternative and was rejected: Bantu closures capture by
reference, so 132 closures over shared script variables is a trap-rich rewrite
of a file whose job is to be trustworthy.

**But a `def` inside a `try` block *is* scoped to that block.** Four reference
helpers (`refHist`, `chan`, `bruteSplit`, `giniDecrease`) were defined
mid-section and became invisible to the sections that consumed them, failing as
`Undefined variable: refHist` from a line in a different block — the first run
after wrapping caught it, attributed to the right section by the very mechanism
being added. All four are hoisted above their `try`. Recorded as language trap
33, because the asymmetry (variables leak, functions do not) is not guessable.

One case was fixed rather than wrapped. The new [K55] section read `$lzN` in two
assertions after the call that produces it, so removing the guard aborted the
run on `nd_shape(null)` — a caught throw cascading into an uncaught one. Those
assertions now fail explicitly when `$lzN` is null. A section `try` is a
backstop, not a licence to let an assertion depend on a value that may not
exist.

---

### K57 — the gain is a grower side output, not an eighth node column

`feature_importances_` needs the gain of every split. A node is **7 doubles**
and `tree_predict` strides by 7 in C++, so an eighth column would be a native
change *and* a breaking change to the format every saved model uses — to carry
a number prediction never reads.

The gain is therefore recorded where it is still in hand, as `_grow` accepts
each split, into a per-feature vector published as `lastGains_` / `lastSplits_`.
Reading it back off the node array afterwards is not merely awkward, it is
impossible: the node holds the **threshold**, not the gain.

Two importances, reported separately rather than blended:

- **gain** — the total gain of every split on a feature, which is what the model
  actually used it for;
- **split** — how many splits used it, which one decisive split and ten marginal
  ones look identical under.

The accumulation is per tree, not per model, and that is the subtle part:
`_grow` overwrites its side outputs on every call, so a K-class one-vs-rest
classifier (or a 100-round booster) that read them at the end would report only
its **last** tree. `_accImportance()` folds each tree in as it is grown, and the
test asserts a 3-class model counts at least one split per tree.

A model with **no splits at all** — a constant target, or every gain
non-positive — has total 0. It returns **zeros**, not `total/0`: an array `0/0`
is `NaN` in numba, and a vector of `NaN`s reads as "unknown" when the truthful
answer is "this model uses no feature at all".

---

### K58 — the hessian clamp was harmful, and the measurement says so

The design doc said, in §8.4: *"The hessian clamp (`max(h, 1e-16)`) is not
cosmetic"* — reasoning that a saturated logistic gives `h → 0`, and keeping the
Newton step finite beats discarding it. `ensemble.b` shipped it that way for
about an hour. **It is the opposite of safe**, measured directly on the grower:

| h | λ | min_child_weight | result |
|---|---|---|---|
| **1e-16** | 0 | 0 | **splits; leaves of ±5e15** |
| 0 | 0 | 0 | one leaf, value 0 |
| 1e-16 | 1 (the default) | 1 | one leaf, value 0 |

The middle row is the correct answer and the two existing guards already give
it: `tree_best_split` refuses a child with `!(H + λ > 0)` ([K45]) and
`_leafValue` returns 0 for the same condition ([K55]). Lifting `h` to `1e-16`
makes `H + λ` clear **both** of them by a hair, and converts a refused split
into a step of five quadrillion — the `+inf` failure mode [K45] exists to
prevent, scaled down just far enough to survive a finiteness check. **The clamp
defeated the guards in exactly the configuration where they are needed**, and
it was invisible at the defaults (λ = 1 and `min_child_weight` = 1 both rescue
it), which is the worst place for a hazard to hide.

`_clampH` is now `_validH`, and it corrects only what is **invalid**:

- a **negative** hessian — no convex objective produces one, and `G²/(H+λ)` is
  meaningless for it;
- a **NaN** — which would make the gain lose every comparison and the leaf
  `NaN`.

Both become 0, which the guards then handle correctly. A genuine zero is
**passed through**, and a genuinely tiny hessian (1e-20) is left alone, so this
is not a floor. `np.maximum` **propagates** `NaN` rather than dropping it the
way IEEE `fmax` does, so the `NaN` case needs its own `where()` — asserted, not
assumed.

**Its gate is a unit test on the function, and that choice is the finding.**
Reintroducing the 1e-16 clamp left all 108 assertions green, including a
150-round saturated logistic at λ = 0: on a saturated logistic `g → 0` as fast
as `h` does, so the quotient stays small and the clamp looks harmless. The
±5e15 case needs `g` to survive while `h` vanishes — a *confidently wrong*
point — and even a deliberately mislabelled row did not reach it through two
guards and a scan. Rather than keep hunting for a fixture, the contract is
pinned on `_validH` directly, where the decision lives. All three mutations
(clamp reintroduced, negatives passed through, `NaN`s passed through) are now
caught.

---

### K59 — `get_params()` handed out the live dict, so a read accessor could write

Found by chasing a mutation that turned out to be **equivalent**. "Clone shares
the parameter dict" passed, and it passed for a good reason: the constructor
builds a fresh `_defaults()` dict and copies into it, so handing it the live
dict aliases nothing. Equivalent mutations are worth reporting as equivalent
rather than as weak tests — and following this one up found a real defect one
level out.

`Estimator.get_params()` returned `this.params_` itself, and Bantu hands dicts
over by reference. So the estimator was **writable through a read accessor**,
which bypassed both guards documented immediately beside it:

```
$p = $scaler.get_params();
$p.with_mean = false;     // changed a FITTED scaler, left fitted_ = true
$p.with_men  = true;      // ADDED a parameter nobody reads
```

The first is exactly the wrong answer `set_params`' fit-invalidation exists to
prevent — `transform` then runs with parameters that do not match the statistics
it learned. The second is [K24]'s mistyped-key bug, reachable through the
accessor next to the check for it. This was in `base.b`, so it applied to
**every estimator in the package**.

`get_params()` now returns a copy. Nothing in bkit mutated the result — every
use is a read — so the change removes only a capability that was never intended
and that defeats two documented guards.

**How deep the copy goes was measured, because Bantu's answer is asymmetric**
(language trap 35): the copy loop leaves **list** values independent, because
binding a dict's list value copies it, while a nested **dict** stays aliased.
That makes it deep enough for every parameter bkit has — `ColumnTransformer`'s
specs are lists, and `GridSearchCV` keeps its grid in `grid_`, not `params_` —
and a dict-valued parameter added later would still alias through. Both halves
are asserted in `bkit_base_test.b`, so the limit is recorded rather than
discovered.

---

### K60 — the booster's first battery: 11 of 17 missed, and five distinct reasons

`bkit_ensemble_test.b` passed 82 assertions on its first run, over an 800-line
module written in one pass. The session's own rule — *a gate nobody has tried to
break is a gate nobody has tested* — says that is a reason for suspicion, and it
was: **11 of the first 17 mutations survived.** Writing them down by cause
matters more than the count, because the causes repeat.

| cause | mutations | the shape of it |
|---|---|---|
| **a gate that proves a disjunction** | E10, E11 | "without reseeding the model differs" is satisfied by *either* subsample or colsample being drawn, so dropping one stayed green |
| **an inequality true of anything in range** | E8, E12 | `best_round() <= n_rounds()` holds for a `best_round` that kept the **worst** round, and for a `predict` that ignored it entirely |
| **an output recomputed on the read path** | E5 | `predict_proba` recomputes the softmax, so a wrong **training** gradient is invisible in it |
| **a quantity that only changes the rate** | E4, E17 | dropping the hessian to 1 turns Newton into gradient descent; on separable data it still converges to the same place |
| **a branch no test entered** | E7, E16, E6 | nothing early-stopped a *classifier*, so a flipped log-loss sign was unreachable; no fixture made an improvement follow a stall, so the patience reset was never exercised |

Each fix is a gate of a different kind, and the pattern is that **a weak gate
asserts something true of the right answer, while a strong one asserts something
false of every wrong answer**:

- the subsamples are pinned **individually and deterministically** — under one
  seed, turning each on must change the model, which needs no randomness to be
  present to mean something;
- `best_round` is checked against the stopping rule **reimplemented in the
  test**, and `predict` is required to equal `staged_predict[best_round − 1]`;
- the hessian is pinned by **hand-derived leaf values** — a depth-1 logistic
  tree on `y = [0,0,0,0,1,1,1,1]` has `F0 = 0`, `p = 0.5`, `h = 0.25`, so its
  leaves are exactly **−2 and +2**; with `h = 1` they would be ∓0.5;
- softmax is pinned by the fact that `F0 = 0` for every class makes
  `p_k = 1/K` **exactly** — a number a per-column sigmoid cannot produce for
  K ≠ 2, giving leaves of 3 and −1.5 against the sigmoid's 2 and −2;
- the stopping fixture was **replaced** with one that improves, stalls and
  improves again, and the test asserts that property of the fixture so it fails
  loudly if it stops holding.

Final: **19 mutations, 18 caught, 1 equivalent** (E14, which led to [K59]).
`bkit_ensemble_test.b` 82 → 112 assertions. Three of the fixes exist because
the first version of the gate was *vacuous rather than wrong*, which is the same
fault numba's `ok(nd_all(...))` had (N41) — the third time this session that the
instrument, not the thing measured, was the defect.

---

### K61 — "no new kernels" was checked against the kernels, not against the caller

[§8.5] is the record of checking each K8 feature against K7's five `tree_`
kernels and concluding none was missing. For the boosters that held exactly: the
whole of `ensemble.b` is one `nd_subtract` per node, an index array `tree_hist`
already accepts, and a `[f,1,1]` mask multiplied into the histogram the scan
sees. **For `ExtraTrees` it is true of the arithmetic and false of the control
flow**, and the gap is worth naming because of *how* it was missed.

§8.5 says random split thresholds reduce to *"pick a bin per candidate feature
and evaluate that one cut's gain in Bantu from the histogram"*. The arithmetic
is six numbers. But `_grow` calls `tree_best_split` **itself**, and there is no
way to hand it a cut — so the feature needs a change to the grower's structure,
not to its kernels. The check compared the feature against the kernel list and
never asked which code path would invoke it. **A sufficiency argument about
primitives says nothing about who gets to call them.**

Two resolutions, and the rejected one is the instructive half:

- **a new kernel** `tree_eval_split(..., chosen_bins)` — rejected. It is
  `tree_best_split` with the argmax removed, so the regularised gain formula
  would exist in two translation-unit locations. [K42]'s argument is that one
  criterion serving every estimator is what makes the ×4 Gini proof worth
  anything; two copies of the formula means the proof covers one of them.
- **one virtual method**, `_chooseSplit($hist, $B)`, returning the same 10-slot
  vector `tree_best_split` returns. `_TreeBase`'s implementation *is* that call;
  an extra-trees grower overrides it. Everything else — the partition, the `NaN`
  direction, the empty-child assertion, the threshold lookup, the subtraction,
  the leaf guard — stays the one implementation, which is [§8.6]'s argument for
  sharing the grower applied one level down.

Cost stated rather than assumed: a Bantu method call is 1.78 µs ([B1]) and this
one is **per node**, beside a `tree_hist` that touches `n_rows × n_features`
cells. A 1,000-node tree pays 1.8 ms of dispatch against histogram work measured
in hundreds of milliseconds, and the override's body is `O(max_features)`
vectorised slices, not one call per bin.

The override still owes the same two things the depth-wise scan does, and the
10-slot return type is what forces it to: the chosen cut is evaluated **both
ways** for `NaN` ([K44] — the `NaN` bin is the highest index, so a prefix sum
leaves it right unless the direction is chosen on merit), and it returns
`feature = −1` when either child fails `!(H + λ > 0)` ([K45], [K55]) rather than
leaving a zero-weight child to the caller.

Recorded as a decision rather than folded into §8.9 silently, because the
*method* that produced the wrong answer is reusable: a "needs no new X" claim
has to be checked against the call sites, not only against the inventory of X.

---

### K62 — the `tree_` battery, all twelve: a guard hidden behind a guard, and a tie nobody made

[K53] recorded the first three mutations of the `tree_` kernels before the
battery was interrupted. Re-run in full against the restored kernel and the
156-assertion suite:

| mutation | result |
|---|---|
| T1 `tree_bin` back to `upper_bound` ([K48]'s bug) | caught, 4 red |
| T2 `tree_hist` drops the count channel | caught, 35 red |
| T3 `tree_hist` swaps gradient and hessian | caught, 33 red |
| **T4 `best_split`'s per-CHILD hessian guard removed** | **MISSED** |
| **T5 ties go to the HIGHEST index** | **MISSED** |
| T6 `best_split` never tries NaN-left | caught, 4 red |
| T7 `partition` uses `<` instead of `<=` | caught |
| T8 `partition` swaps the children | caught, 10 red |
| T9 `predict` inverts the NaN direction | caught, 2 red |
| T10 `predict` uses `<` on the threshold | caught, 3 red |
| T11 `tree_bin` puts NaN in bin 0 | caught, 7 red |
| T12 `predict`'s cycle bound removed | caught, 2 red |

T2 and T3, which [K53] could only record as *"caught by aborting"*, now report
`PASS: 121 FAIL: 35` and `PASS: 123 FAIL: 33` with the throwing section named —
[K56] working as intended.

**T4 is the one worth generalising: a guard was hidden behind another guard.**
`tree_best_split` checks the hessian **twice**, and the two are not redundant:

```
if (!(Hs + lam > 0.0)) continue;            // per FEATURE, on the parent total
    ...
    if (!(HL + lam > 0.0) || !(HR + lam > 0.0)) continue;   // per CUT
```

Removing the second left all 156 assertions green. The reason is entirely about
the fixture: the only test that drove hessians to zero drove **all of them** to
zero, so the parent total was zero, the *first* guard skipped the whole feature,
and the second was never reached. **A fixture that trips the outer guard can
never exercise the inner one** — and the suite had been reading as though it
tested "the hessian guard" when it tested one of two.

The gate that reaches it keeps the parent healthy and starves one child: rows
0–2 carry `h = 1` and rows 3–6 carry `h = 0`, so the parent total is 3 and the
feature is scanned, while the cut at bin 2 gives `H_R = 0` with `G_R = 2`. Its
gain without the guard is `G²/0 = +inf`, which wins every comparison — [K45]'s
failure mode exactly, reached through the path [K45]'s own test could not take.
Asserted on the returned slots (`H_L > 0` and `H_R > 0`) rather than on the gain
alone, so it names the property instead of a symptom.

**T5 is simpler and was invisible for a simpler reason: no fixture had a tie.**
Changing `gain > bestGain` to `>=` moves the winner from the first maximal cut
to the last, and nothing in 156 assertions produced two equal gains. That is not
cosmetic. Duplicate and perfectly correlated columns are ordinary, and which one
a tree splits on decides what `feature_importances_` reports and whether two
fits of the same data agree on their structure rather than only on their
predictions. The gate uses two **identical** columns, and asserts the tie is
real — the two features' best gains compared bit for bit — before asserting the
lower index wins. Without that first half the second proves nothing.

Both causes are the same species as [K60]'s five: **a branch no fixture entered**
and **a comparison no fixture made ambiguous**. The battery is the only thing
that finds either, because both read as fully covered from the test file alone.

`bkit_tree_test.b` 156 → 166 assertions.

---

### K63 — a random forest samples features per NODE, and the accuracy gate is what said so

`RandomForest*` reuses the booster's column-sampling hook on its first draft:
draw `max_features` columns, call `set_features(cols)`, grow the tree. That is a
**random subspace ensemble**, not a random forest, and the difference is not
pedantry about a name:

> With `f = 6` features and `k = 2`, a tree that draws its columns **once**
> never sees the one informative feature with probability 2/3. Two thirds of the
> forest is then fitted to noise.

Measured, on a target one feature explains: **R² 0.66 where it should be 0.995**,
and a held-out MSE *worse* than a single deep tree — which inverts the one claim
a forest exists to make. Breiman's forests redraw the candidate set at **every
node**, and that is what lets every tree use the informative feature while still
decorrelating them.

**The gate that caught it was the accuracy gate, not the structural one.** The
structural assertion — *"with `max_features = 1` no tree references more than
one split feature"* — passed, because the implementation was per-tree and the
assertion described per-tree behaviour. A test written from the implementation
agrees with the implementation. The two assertions that failed were
`R² > 0.9` and *"the forest generalises better than one deep tree"*, both of
which are statements about the **estimator's purpose** rather than about its
mechanics. That is the argument for keeping at least one gate per component
phrased in terms of what the thing is *for*.

The structural assertion is now **inverted**, and in that form it distinguishes
the two designs rather than restating one of them: per-node sampling makes a
single tree reference *many* features (6 of 6, measured), while per-tree
sampling pins it at two — one real feature plus the leaves' filler zero.

**Two hooks, not one switch.** `set_features(cols)` samples once per tree and
stays the **booster's**, because that is XGBoost's `colsample_bytree` and is
correct there; `set_features_per_split(k)` is the **forest's**, and `_grow`
redraws the mask at each node. A single parameter serving both would have to
mean different things to different callers, which is how the first version came
to be wrong. The mask is rebuilt in three native calls and no Bantu loop —
`rank(uniform(f)) < k` selects `k` of `f` without replacement, [K18]'s
construction reused.

**The defaults differ by task, and that is scikit-learn's behaviour for a
reason**: a regressor considers every feature at each split (`max_features =
1.0`) while a classifier considers `sqrt(f)`. Using `"sqrt"` for both — the
first draft again — is precisely the configuration measured above. Each subclass
sets its own default, and `_forestDefaults()` leaves it `null` so the choice is
visible at the subclass rather than buried in a shared table.

---

### K64 — an average is only checkable by reproducing the average

The forest battery's two survivors were the same defect wearing different
clothes, and the shape is worth keeping:

| mutation | why every gate stayed green |
|---|---|
| **F4** the forest averages over `n − 1` trees | a *uniform scale error*. Every prediction is multiplied by 30/29; `R² > 0.9` absorbs it, and the classifier's row normalisation **cancels it exactly** |
| **F9** the classifier averages thresholded 0/1 labels instead of probabilities | a majority vote still classifies easy data perfectly, and the rows still sum to 1 after normalisation — so "it classifies well" and "every row sums to 1" are both true of the wrong estimator |

F9 is the sharper one, because §8.8 names it specifically as the thing not to
do — *"a majority vote over hard labels throws away every tree's confidence and
is a different, worse estimator"* — and the suite had an assertion for each of
the properties a vote preserves and none for the property it destroys.

**Normalisation is an information-destroying step, and every assertion
downstream of one is blind to anything it cancels.** Row-normalised
probabilities cannot see a scale error at all. Accuracy cannot see one either,
because argmax is invariant under it. Between them they covered the whole
classifier surface and tested nothing about the average.

The fix is the same for both and is not a threshold: **reconstruct the average
from the public node arrays and demand bit equality.**

```
sum over trees of tree_predict(nodes(t, k), X)  /  n_trees   ==  predict(X)
```

That is an independent computation in the sense [K48] requires — it goes through
`tree_predict` and the node arrays, not through `_avgCols` — and it is exact, so
it catches a wrong divisor, a sum instead of a mean, a threshold inserted before
the average, and any future change to that path, none of which a tolerance or an
accuracy bound can see. The classifier's version reproduces the clip, the
concat and the row normalisation too, which is the point: the gate has to end up
where `predict_proba` ends up, or it is comparing different things.

Both reconstructions were added, and F4, F9 and F10 (sum instead of mean) are
caught by them. The general rule: **an aggregate's gate must recompute the
aggregate, because every property that survives aggregating is by definition
insensitive to how it was aggregated.**

Final: **10 forest mutations, 10 caught.** `bkit_ensemble_test.b` 140 → 156
assertions. Two of the ten (F6 `sqrt(f)` computed as `f`, F8 the out-of-bag
counter marking every row) were caught only by the **unit** gates on
`_nFeatures` and `n_in_bag` — both added because listing the mutations *before
running them* made the holes obvious. Writing the battery is itself a review of
the suite, and the cheapest part of it happens before any mutation runs.

One process note, because it is the second time this session: the first run of
this battery was invalidated part-way because the test file it reads was being
edited while it ran. The numbers for F1–F8 remained valid (assertions were only
added, never weakened), but the battery was re-run end to end against the final
file rather than reported from a mixture. **A battery pins the file it reads;
editing that file mid-run forfeits the run.**

---

### K65 — ExtraTrees is one optional argument, and [K61]'s rejection was wrong

[K61] looked at three ways to let the grower take a *random* split instead of
the best one, and recorded the middle one. Implementing it found the third,
which is better than both — and, more usefully, found that the reason [K61]
gave for rejecting the first was **not a real reason**.

[K61] rejected a `tree_eval_split` kernel because *"the gain formula would exist
in two places"*. Two functions in one translation unit can share one inline
helper, so that confuses **two call sites** with **two copies**. The objection
that survives is smaller and still sufficient: a second entry point duplicates
the *validation* — the shape checks, the `nbins` agreement, the `NaN`-bin
bookkeeping — and that is exactly where [K44] and [K48] both lived.

The chosen answer avoids both problems by not being a second anything:

```
tree_best_split(hist, binned, λ?, γ?, min_child_weight?, min_data?, cuts?)
```

`cuts` is a per-feature vector of bin indices; when present, feature `f`
considers **only** the cut at `cuts[f]`. The change inside the loop is one line,
placed after the prefix accumulation and never before it, because the running
`(G_L, H_L, n_L)` still has to walk every bin on the way to the chosen one:

```
if (haveCuts && b != (int)cuts[f]) continue;
```

It beats the virtual method [K61] chose on every axis [K61] argued over. One
loop means one formula. One entry point means one set of validations. The scan
stays **native**, so ExtraTrees pays nothing per node, where the override would
have paid `O(max_features)` Bantu dispatches *and* put the regularised gain in a
second **language**, free to drift from the C++ one with no test able to see it
until the two disagreed. And the `NaN` double pass, the guards, the tie-break
and the 10-slot return are inherited rather than reimplemented — which matters
more here than anywhere else, because a randomly chosen cut is far likelier than
a scanned one to leave a child empty or weightless, so [K45]'s and [K55]'s
guards move from the cold path to the hot one.

**The draw stays in Bantu**, and that is a testing decision as much as a [C4]
one. No RNG inside a kernel keeps the forest reproducible from `nd_seed` alone;
more importantly it keeps the kernel **deterministic given its argument**, so a
test hands it a known vector and asserts the exact split it must return. A
kernel that drew its own cuts could only be checked statistically.

**It never clamps.** A bin index outside `0 .. vbins−2` raises, and a fractional
one raises rather than truncating. Rounding into range would turn an off-by-one
in the drawing expression into a working forest with a silently biased cut
distribution — [K48]'s failure mode exactly, a wrong answer that still produces
plausible trees. The consequence is that the *caller* has to be right about the
admissible range, which is why the grower computes each feature's value-bin
count **once per tree** (it is a property of the binned matrix, not of the node)
and emits `−1` for a feature with fewer than two of them: such a feature has no
cut to offer, and `−1` is already what the scan treats as "skip" when there is
no `NaN` bin and as the missing-vs-present cut when there is.

The gate that matters most is the one tying the two paths together:

> forcing each feature to the cut the **full scan** chose must reproduce the
> full scan's 10-slot answer **bit for bit**.

That is what says the restricted path and the scanning path share one formula,
rather than agreeing to within a tolerance. Alongside it, the gain of a forced
cut is checked against the formula recomputed from the histogram's own
`cumsum` — an independent route in [K48]'s sense, since it goes through the
histogram rather than through the kernel.

**Twelve mutations, twelve caught** — five on the kernel's `cuts` path (ignored
entirely; the filter placed *before* the prefix accumulation rather than after;
an out-of-range index clamped instead of refused; the filter inverted to keep
every bin **but** the chosen one; a fractional index truncated) and seven on the
Bantu side. Two of the seven exposed gaps nothing else would have:

- **nothing asserted the cuts vary WITHIN one tree.** A per-tree draw is still
  reproducible, still differs between seeds, and still differs from the scanned
  tree — every existing assertion holds. The one thing it cannot do is put two
  different thresholds on one feature in one tree, so that is what the gate
  measures (observed: 5). This is [K63]'s per-tree/per-node distinction again,
  arriving a second time in a different disguise.
- **no random-cut fixture contained `NaN`**, so counting the `NaN` bin into the
  value-bin total was *equivalent* on every matrix in the file. With `NaN` the
  count is overstated by one and a draw can land on the last value bin, which
  the kernel refuses. Twenty-five seeded trees over a `NaN`-bearing matrix now
  have to grow without a single out-of-range draw.

Everything else about `ExtraTrees*` is the forest with `_randomCuts()` returning
true. `bootstrap` defaults to **false**, matching Geurts et al., and not as
imitation: the randomness is already in the thresholds, so resampling the rows
as well mostly just removes training data. The test asserts the difference
structurally — with no bootstrap and every feature available, a RandomForest
grows five **identical** trees while an ExtraTrees still grows five different
ones, which isolates the switch to the one thing that changed.

---

### K66 — permutation importance, and what it says about a duplicated column

It lives in `selection.b`, beside `cross_val_score`, and not in `ensemble.b`.
It needs `score()` and nothing else, so it works on a pipeline, a linear model
and a forest alike; putting it inside any one estimator would be a copy per
estimator, and putting it in `base.b` would give the dependency-free protocol
file a reason to know about permutations.

**It does not refit, and that is the definition rather than an optimisation.**
Refitting on a shuffled column measures how well the model *class* can do
without the feature. Permuting without refitting measures how much *this fitted
model* depends on it. They are different quantities, scikit-learn answers the
second, and the second is also the one worth having after a long fit. An
unfitted estimator is **refused** rather than fitted for the caller, because
fitting it here would silently answer the other question.

**The column is permuted, not zeroed.** Shuffling preserves the feature's
marginal distribution and destroys only its relationship to `y`, so the model is
still handed values it considers plausible. Zeroing moves every row to a point
the model may never have seen, which measures extrapolation rather than
reliance. The mutation that zeroes instead of shuffles is in the battery.

**What it says about redundant columns was measured, and it is not the usual
one-line warning.** The familiar caveat — *"correlated features can both score
near zero"* — covers one of two cases, and the one this suite exercises behaves
differently:

| case | result |
|---|---|
| two **identical** columns | the split finder breaks ties toward the lower feature index ([K62]), so the model genuinely never reads the duplicate. Measured: the copy scores **exactly 0** while the original scores **2.03** |
| two **correlated but distinct** columns | the model reads some signal off each, so permuting either leaves the rest recoverable and both under-report |

The first answer is **correct** and is not the same claim as "that feature does
not matter": its twin matters enormously. It is a fact about the fitted model,
and it is the clearest demonstration available that permutation importance and
`feature_importances_("gain")` answer different questions — gain says what the
model used, permutation says what breaking it costs, and they disagree exactly
where redundancy lives. Both are reported; neither replaces the other.

**The restore is gated by the shape of the result, not by a reference run**, and
the reason is worth recording because the first version of that gate was wrong.
Each feature's column must be put back before the next is permuted, or every
importance after the first is measured against a model whose earlier columns are
still shuffled — and all of them would still look plausible. The obvious gate is
to re-run one feature in isolation and compare, but a re-run that reseeds and
rebuilds `X` draws *different* permutations, so it is not the same computation
and asserting equality would be asserting noise. What a missing restore actually
does is specific: feature 1 would be charged the cost of breaking features 0
**and** 1, around 2.0 instead of around 0, and so would every feature after it.
So the gate is that features 1–3 **together** cost less than a tenth of feature
0 — which is exactly the statement that each column was put back, phrased in
quantities the run already produces.

**`> 0.0` is not an assertion that anything varies**, and this is the finding
worth carrying elsewhere. The gate for "the drops differ between permutations"
was written as `importances_std[0] > 0.0`, and the mutation that replaces the
shuffle with a **deterministic** fill (zeroing the column) sailed through it.
Five identical drops do not produce a standard deviation of zero — they produce
**4.44e-16**, the residue of `mean((d − mean(d))²)` where `mean(d)` differs from
`d` in the last bit. That is [K60]'s "inequality true of anything in range" in a
numerical disguise, and it is worse than the arithmetic version because the
number *looks* like zero in any printout.

The repaired gate is phrased against the quantity it qualifies —
`std > 0.001 × mean` — which 0.0706 against 2.03 clears by a factor of thirty
and 4.44e-16 fails by thirteen orders of magnitude. A third mutation was added
to pin it from the other side: replacing the column with **its own mean** is
deterministic *and* stays inside the feature's range, so it defeats both a
naive "did anything change" check and any gate that only knows about
out-of-range values. It is caught.

One mutation was **near-equivalent and became a real gate only by reading the
message**. Dropping the explicit "must be fitted" check still raises, because
`score()` carries its own `_check_fitted` — so `raises()` cannot tell the two
apart and the mutation survived. The guard's entire value is *which* error
arrives: `"this measures what a fitted model relies on; it does not fit anything
itself"` rather than a generic complaint from three frames down. The gate now
asserts the message text, which is the only thing that distinguishes them.

Final: **9 mutations, 9 caught.**

---

### K67 — leaf-wise growth is one swap, and the equivalence is the gate

[§8.6] said `max_leaves` would be *"a follow-up inside that same grower: pick
the highest-gain frontier node instead of draining a queue"*, and that with the
cap unset *"the two policies produce the same set of splits, so it changes node
ordering and not the model"*. Both halves held, and the second is now a
measurement rather than an argument.

**The policy is one swap into the queue head.** The depth-wise loop drains
`$pend` in order; leaf-wise scans the live frontier for the highest gain and
swaps that item into the position the loop is about to read. Everything below
the swap is identical under both policies — a second loop would have been a
second place to get the `NaN` direction, the empty-child assertion and the
histogram subtraction right, which is the argument [§8.6] makes for sharing the
grower, applied one level down.

**The restructuring it did require was moving the scan.** Leaf-wise has to
compare gains *before* choosing, so a node's histogram, totals and best split
are now computed when it **joins** the frontier rather than when it leaves it,
and cached on the queue item. `_evalNode` holds that, and depth-wise calls it
identically and simply ignores the ranking — which is why the change is
measurable as *ordering only*. Computing the split twice, once to rank and once
to use, would have put the scan, the feature mask and the random-cut draw in two
places.

The scan is skipped for a node that cannot split anyway. That is not an
optimisation added afterwards: the two conditions are exactly the ones the
depth-wise loop already tested before scanning, so the work is identical.

**The equivalence gate needs both halves.** With no cap:

| assertion | why |
|---|---|
| the two policies predict **bit-identically** | the set of splits is the same, so the partition is the same and so are the leaf values |
| the node **arrays differ** | without this, the first assertion would also hold if the switch did nothing at all |

**Split counts are exact; gains are not** — [K54]'s per-channel structure
arriving a second time, for the same reason. The per-feature split counts are
integers held in doubles and agree bit for bit; the gains are the same floats
summed in a *different order*, and floating-point addition is not associative,
so they agree to **2.1e-16 relative** (one ULP) and the gate says so rather than
demanding identity.

**What the policy is for, measured.** On a target with structure concentrated in
a narrow region — a staircase below `x = 0.25`, a plateau above — at an
**identical** seven-leaf budget:

| policy | depth | training MSE |
|---|---|---|
| depth-wise, `max_depth = 3` | 3 | 0.1797 |
| leaf-wise, `max_leaves = 7` | **4** | **0.1406** |

Leaf-wise goes a level deeper where the gain is, because it is not obliged to
split the plateau at every level. On a *smooth* target the two produce the same
tree, which is why the gate uses an asymmetric fixture and says so: the
advantage is data-dependent, and claiming it generally would be claiming more
than the measurement supports.

`max_leaves` is **not a constructor argument**. Adding a seventh positional slot
to six existing ones is where transposing two becomes silent, and every
estimator already has `set_params` — which, as [K68] found immediately, was not
checking anything.

---

### K68 — `set_params` validated the key and never the value

Found by writing a gate for `max_leaves = 1` and watching it pass. The cap is
refused by the constructor; through `set_params` it was accepted, and the
estimator grew a **one-node tree** and reported it as a fit.

It was not specific to the new parameter. Driving nine invalid values through
`set_params` on a `DecisionTreeRegressor`:

| value | before |
|---|---|
| `max_depth = 0` | **accepted** — one-node tree |
| `max_depth = −5` | **accepted** — one-node tree |
| `min_samples_leaf = 0` | **accepted** |
| `min_samples_leaf = 2.5` | **accepted** |
| `max_leaves = 1` | **accepted** — one-node tree |
| `max_leaves = "many"` | **accepted** — one-node tree, from a *string* |
| `max_bins = 1` | refused — **by the kernel** |
| `max_bins = 9999` | refused — **by the kernel** |
| `reg_lambda = −1` | refused — **by the kernel** |

Five accepted outright, and the four that were refused were refused three calls
later by C++, with a message naming a kernel the caller never invoked. **Every
check bkit performs in a constructor was bypassable**, and bypassable through
precisely the method that matters most: `GridSearchCV` never calls a
constructor. A grid containing `max_depth: 0` scored a degenerate model and
reported it as a legitimate candidate — which is [K24]'s failure exactly, one
level down. [K24] fixed the mistyped **key**; this is the unchecked **value**.

The fix is a protocol hook, not a patch per estimator. `Estimator.set_params`
calls `this._validateParams()` after applying the dict, and the base
implementation is a **no-op**, so an estimator with nothing to check is
unaffected. `tree.b` overrides it with the routine its *constructor* already
calls, so the two cannot drift — the override is the routine, not a copy of it —
and `ensemble.b` overrides it with `_checkParams`/`_checkForest`.

All nine values are now refused by bkit, by name, before anything is fitted.
Nothing in the package relied on the hole: every suite stayed green.

---

### K69 — PCA through the SVD, and the third return that is not transposed

**PCA goes through the SVD of the centred matrix and never forms the
covariance.** The textbook route takes the eigendecomposition of
`Xᵀ X / (n−1)`; this package refuses it for the same reason §6 refuses it for
linear models — **the Gram matrix squares the condition number**. A design
matrix at 1e8, ordinary for unscaled real data, gives a covariance at 1e16,
which is the whole of double precision. The singular values of `X` are the
square roots of the eigenvalues of `XᵀX`, so the SVD reaches the same answer at
half the condition number. The cost is real and is stated: SVD on `[n, f]` is
more work than `eigh` on `[f, f]` when `n ≫ f`. A wrong component at 1e-3 is
worse than a slow one.

**`nd_svd` returns `[U, S, V]`, not `[U, S, Vh]`.** NumPy returns `Vh` and this
file assumed the same. numba's own linalg test states the convention plainly —
*"V is n-by-k"*, reconstructing with `nd_T(V)` — so it is a deliberate choice,
and the fix belonged in `decompose.b` rather than a complaint belonging in
numba.

What makes it worth a decision record is **how quietly it failed**. `U S V` has
the right shape. The fit completed, every singular value was correct, every
explained-variance ratio was correct and summed to 1, the component matrix was
the right size, and the numbers in it looked entirely plausible. Four
assertions caught it and three of them were consequences rather than causes.
The one that named it was structural:

> the transformed columns must be **orthogonal**, because that is what a
> principal component *is*.

`transform` returns `U·S` when the components are right, and `U` has orthonormal
columns, so `ZᵀZ` must be diagonal. With the un-transposed `V` the largest
off-diagonal was **0.499**. No comparison of values would have found it without
a reference, and a reference built the same wrong way would have agreed —
[K48]'s point exactly. **A property the output must satisfy catches a class of
error that a comparison against a recomputed value cannot.**

**The sign convention is pinned, and checked through the public surface.**
`U S Vᵀ` is unchanged when a column of `U` and the matching row of `Vᵀ` are both
negated, so a bare SVD yields components whose sign is an artefact of the LAPACK
driver: two runs on the same data can disagree, and so can one run on data
differing in the last bit. The rule is scikit-learn's — make the
largest-magnitude entry of each left singular vector positive — with ties broken
by the lowest index so it is **total**, as [K62] does for splits. Without the
tie-break the suite would be flaky rather than wrong, which is harder to notice.

`U` is not exposed, so the gate goes through `transform`, which returns `U·S`
with every `S` non-negative: *the largest-magnitude entry of each transformed
column must be positive*. The same claim, observable.

**`TruncatedSVD` is a different estimator, not a faster PCA.** It factorises `X`
rather than `X − x̄`, because centring a sparse matrix destroys its sparsity. The
test asserts **both** halves — identical to PCA on already-centred data, and
substantially different on uncentred data, where its leading singular value is
over twice PCA's because the first component points at the mean. Only the
second half says the centring step is genuinely absent.

**`n_components` as a fraction is a variance target**, resolvable only after
seeing the data, so the requested value and the resolved count are separate and
`n_components()` requires a fit — the same split [K6] makes for
`ColumnTransformer`'s learned widths. Gated on a fixture with variances in a
100:10:1 ratio, where the answer for a target just under and just over each
cumulative ratio is known in advance.

**A constant matrix reports zeros, not NaN.** Every singular value is zero, so
the ratios are `0/0`. Returning `NaN` would propagate into any downstream sum;
zeros state the truth about that matrix, which is that it has no variance
anywhere — the same call [K57] makes for an importance vector with no splits.

---

### K70 — a defensive clamp made a sign error silent

`_dist2` computes `‖a−c‖² = ‖a‖² − 2a·c + ‖c‖²` so that a whole k-means
assignment step is **one matmul** plus two broadcasts. That is what makes
k-means viable in Bantu at all: the per-element work is native and the loop body
is a handful of `nd_*` calls per *iteration* rather than per point. `‖a‖²` does
not depend on `c`, so it could be dropped from the `argmin` entirely; it is kept
because the inertia wants it, and the inertia is computed once per run.

**The first version subtracted `‖c‖²` instead of adding it.** The interesting
part is not the typo, it is what happened next:

1. every squared distance came out **negative**;
2. the function clamps at zero — `maximum(d, 0)` — because the identity is exact
   in real arithmetic and can go slightly negative in floating point when a row
   and a centre coincide, and a negative "squared distance" becomes `NaN` the
   moment anyone takes its root;
3. so **every distance became exactly 0**;
4. the fit completed, converged, and returned three centres that looked
   entirely plausible — one of them sitting neatly halfway between two blobs.

The only visible symptom was an **inertia of exactly 0**. Two labels for three
requested clusters was the second clue, and both were noticed only because the
smoke test printed numbers whose correct values were known in advance.

**The clamp is right and is kept.** The lesson is not to remove it; it is that a
defensive clamp converts a wrong answer into a *quiet* wrong answer, so anything
behind one needs a gate that does not go through it. `_dist2` is now checked
against a **brute-force double loop** — the definition, in Bantu, sharing no
arithmetic with the matmul form — plus two properties that would have caught the
sign error with no reference at all:

- `_dist2(A, A)` must have a **zero diagonal**;
- no squared distance may be **negative** (which, with the clamp in place, is
  about the clamp doing nothing rather than doing its job);

and one hand-computable case: `(3,4)` is at squared distance **25** from the
origin. Worst deviation from brute force, measured: **1.8e-15**.

This is [K69]'s lesson arriving a second time in a different costume. There, the
un-transposed `V` produced plausible components and only *the transformed
columns must be orthogonal* caught it. Here, a clamped sign error produced
plausible centres and only *the distance must equal the definition* caught it.
**Both times the diagnostic assertion was a property the output must satisfy,
and both times a comparison against a recomputed value would have agreed with
the bug** — because the recomputation would have gone through the same wrong
expression.

Two smaller decisions recorded with it:

**An empty cluster is relocated, not dropped.** Dropping it silently returns
fewer clusters than the caller asked for — a wrong answer that looks like a
right one, and a later `predict` would index a centre that does not exist.
Relocation to the farthest point keeps `k` an invariant rather than a request,
and is what scikit-learn does. The gate asks four clusters of three distinct
points and requires four non-`NaN` centres back.

**`n_init` keeps the lowest inertia**, which is the objective Lloyd's algorithm
descends; keeping the best by anything else would be choosing a run by a
criterion it was not optimising. The gate for it is **exact rather than
statistical**: under one seed, an `n_init = 5` run's first restart *is* the
`n_init = 1` run, so its kept inertia cannot be worse.

**Convergence is on centre movement, not label churn**, because labels can be
stable while centres still move on a tie.

**The first battery was 7 of 12, and all four survivors were [K60]'s pattern
again** — a gate that cannot distinguish the right answer from a wrong one:

| mutation | why it survived | the exact replacement |
|---|---|---|
| the negative clamp removed | at `f = 3` and magnitude 1 the identity **cancels exactly**, so removing the clamp changed nothing on the fixture | cancellation needs dimension *and* magnitude: measured at `f = 50`, magnitude 1e7, **15 of 1600** entries go negative, worst **−1**. The gate uses that fixture and also asserts `transform` yields no `NaN` there |
| an empty cluster keeps its old centre | *"four non-`NaN` centres came back"* is equally true of leaving the stranded centre where it was | **not fixable, and that is the finding** — see below |
| `n_init` keeps the **last** restart | on separated blobs every restart finds the same optimum, so "best" and "last" are the same number | Lloyd draws nothing, so five sequential `n_init = 1` fits consume exactly one `n_init = 5` fit's draws: the kept inertia must **equal the minimum** over them. Fixture deliberately awkward — measured restarts `[92.6, 131.3, 94.6, 94.6, 94.6]`, so best ≠ last |
| convergence always "succeeds" (shift forced to 0) | `n_iter < max_iter` and `n_iter >= 1` are both true of a loop that always stops after one pass | the converged centres must be a **fixed point** (more iterations move nothing) *and* reaching it must take **more than one pass** |

**The relocation mutation survived every attempt, and the honest conclusion is
that it is equivalent.** Three fixtures were measured:

- k-means++ places every initial centre **on a data row** and spreads them by
  `D²`, so a stranded centre is already on a row whether or not anything moves
  it — which is why the "sits on a data row" assertion cannot distinguish the
  two;
- over **30 seeds** with `k = 3` across four separated blobs — more groups than
  clusters, so an empty cluster is never forced — **no cluster ends empty**,
  with relocation *or* without. k-means++ does not strand one when there is
  somewhere better to be;
- the only fixture that reliably empties a cluster is `k` exceeding the number
  of **distinct points**, and there the farthest point is at distance zero from
  an existing centre, so relocation fires (traced: it does move the centre) and
  lands somewhere just as good.

So the branch is **reachable, correct, and unobservable in its effect** — the
same shape as K7's empty-child assertion, which is also documented unreachable
and also kept. It stays because it protects `k` as an invariant and prevents a
`0/0` mean, and the test now says in as many words that the assertions around it
are an invariant check rather than evidence the relocation was tested. Claiming
a gate that does not exist is worse than recording its absence.

Final: **12 mutations, 11 caught, 1 equivalent.**

The convergence gate also corrected a false claim of mine. I first asserted that
a one-iteration fit gives *different* centres from the converged one; it does
not. On separated blobs the first pass already finds the final assignment, so
the second moves nothing — the loop simply cannot know that until it has run and
measured a zero shift. So the thing to assert is the **count**, not the centres,
and the test says so explicitly rather than leaving a reader to wonder why the
weaker-looking assertion is the right one.

---

### K71 — DBSCAN expands over a frontier, and one dropped conjunct was a hang

Two decisions, and the second is the interesting one.

**Expansion is level-synchronous over a frontier, not a point-at-a-time
stack.** §10.6 originally said "iterative over an explicit stack", and the stack
is the wrong iteration for this language. A stack visits one point per
iteration, so its cost is one *interpreter* loop pass per edge — which is the
one thing this section exists to avoid, since the entire reason the neighbour
search is a GEMM is that the per-element work must stay native. A whole
frontier's reach is a single chunked distance pass:

> `reach = (min over the frontier of d²(·, ·)) ≤ eps²`

so the loop body runs once per BFS **level** — a cluster's hop diameter —
instead of once per edge. `min`-then-compare rather than an or-fold over rows,
because "within eps of *any* frontier row" is one reduction written that way.
Measured: 4,000 points in eight blobs, chunk 256, **1.7 s**.

**The newly-claimed set is `reached AND still unlabelled`, and the second half
is a termination argument.** The implementation wrote the comment and then
dropped the conjunct:

```
$new = $r;                       // the comment above it said "reached AND still unlabelled"
```

`reach` reports the frontier's own rows as reached — they are at distance
exactly zero from themselves. A frontier of core points that is not filtered by
"still unlabelled" therefore regenerates itself *identically* on every pass, and
the fit never returns. **The symptom was not a wrong answer; it was a hang**, on
any input containing a single core point — which is to say on the first fixture
the test file runs.

That is a different failure class from [K70] and worth naming beside it. K70 was
a wrong answer made quiet by a clamp; this was no answer at all. The reason both
cost the same to find is that neither one is *visible in the output* — one lies
and one never speaks.

The same conjunct also carries the documented tie-break (a border point joins
the **first** cluster that reaches it, since an already-labelled point is not
"new"), so one term holds up both the termination proof and the ordering
guarantee. That is exactly why it was easy to drop, and why §10.6 now says so in
as many words instead of leaving it as an implementation detail.

Gated on a fixture no earlier test had: **1,500 points on a line, each 0.5 from
its neighbours with `eps = 0.6`** — one cluster 1,499 hops across, half again
Bantu's 1000-deep call cap. It is the input §10.6 names as the reason expansion
cannot recurse, and it is also the input that makes a non-terminating loop
obvious rather than slow. Runs in 3.1 s.

**`predict` is refused by name.** DBSCAN labels the rows it was fitted on and
builds no model to apply to new data; scikit-learn makes the same choice. The
alternative — nearest-core-point assignment — is a *different algorithm* nobody
asked for. The protocol asks only that `predict` before `fit` raises, which
DBSCAN satisfies for a reason `protocol_check` cannot see, so it is listed in
the tier-3 registry **deliberately**: a conformance suite that accepts an
estimator for the wrong reason is worth knowing about, and the registry comment
says which one this is.

**The chunk is a memory knob and is gated as one.** A full pairwise matrix at
`n = 10,000` is 800 MB; at `n = 4,000` it is 128 MB, where `chunk = 256` peaks
at 8 MB. So the assertion is not that chunking is fast, it is that it is
**invisible**: five chunk sizes from 1 to 5,000 give byte-identical labels on
the same data, and at 4,000 points a quarter of the block size does too.

### K72 — three mutations survived, and all three were a fixture that could not disagree

The battery was 26 mutations: 23 first, of which **20 were caught and 3
survived**, then 3 more written to pin the replacements. Final: **26 of 26**.
The three survivors are the entry, because all three are the same mistake in
different clothes — a fixture on which the right answer and the wrong answer are
the same number.

| survivor | why the fixture could not tell | the replacement |
|---|---|---|
| `_reach` compares `< eps²` instead of `<= eps²` | the border-point fixture has a point at exactly `eps` from one core point **and** at `0.9 eps` from another, so excluding the boundary still left it claimed | `eps = 2`, a core block at `x = 0, 0.5, 1, 1.5, 2`, and a probe at `x = 4` whose nearest core point is at **exactly** 2.0 and whose next-nearest is at 2.5. Every coordinate is dyadic, so `16 − 2·8 + 4 = 4` is exact in binary — "exactly `eps²`" means exactly, and the test asserts the measured value is `4` before relying on it. `_nbrCounts` has its own `<=`, pinned separately at `min_samples = 2`, where the probe's core status rests entirely on counting the neighbour at exactly `eps` |
| log-sum-exp without the row maximum subtracted | the fixture was two components **60 σ apart in six dimensions**, where the far component's density underflows but each row's *own* component has a log density of about **+8** — so `sum(exp(·))` is around 4,000 and never underflows. log-sum-exp protects the **sum** | the fixture has to be a row far from **every** component, not a component far from every row. A query point 10,000 units out has a log density near **−5.3 × 10⁸** in both components: with the maximum subtracted the sum is `log(1 + tiny)` and the answer is finite (measured: `−5.31059e+08`); without it, `sum(exp(·))` is exactly 0, `log` gives `−inf`, and `exp(lp − (−inf))` is `+inf` — responsibilities of **infinity** from a query the model should merely call unlikely |
| `n_init` keeps the **lowest** lower bound | three components on three separated blobs: all four restarts return **−2.14426 to every printed digit**, so "highest" and "lowest" are the same number | 200 **uniform** points — no cluster structure at all — asked for four components, where EM genuinely lands in different optima: measured `[−0.114945, −0.114458, −0.114945, −0.114962]`. The best is the **second** restart, so the gate separates "keeps the max" from first, last *and* min, and two further mutations (keeps-first, keeps-last) were written to prove it. The fixture's own precondition — that the four restarts differ at all — is now **asserted rather than assumed**, which is the assertion whose absence let the mutation through |

The third one is [K70]'s survivor arriving again in the same phase: there,
`n_init` keeping the *last* restart survived because every k-means restart on
separated blobs finds the same optimum. The lesson did not transfer because the
estimator changed, and that is the honest reading — **"restarts differ" is a
property of the fixture, not of the algorithm, so every `n_init` gate in this
package needs its own awkward data and needs to say so.**

Recorded with them, from the same battery:

- **`G11` — the Cholesky replaced by `Σ` itself — was caught by 7 assertions**,
  which is the differential test in §10.7 doing exactly the job it was written
  for. The identity "Cholesky, never `Σ⁻¹`" is an accuracy claim, so it is
  checked against the route it refuses — `inv` and `slogdet`, the one place in
  this package where forming an inverse is correct. Worst difference:
  **5.7 × 10⁻¹⁴**.
- **`G4` — `reg_covar` dropped from the M step — was caught by only 2
  assertions**, both on the collapsed-component fixture (three identical points,
  three components). That is thin for a parameter the design calls mandatory,
  and it is thin for a structural reason: `reg_covar` is also added at
  *initialisation*, so dropping it from the M step alone leaves the first
  iteration well conditioned. The fixture is correct and the count is recorded
  rather than padded.
- **numba has no triangular solve.** Its architecture doc listed one; it does
  not exist (numba N43). The quadratic form therefore goes through `nd_solve` on
  the triangular factor: more flops than back-substitution, exact to the same
  precision, and still never forming the inverse — which is the property that
  matters. A triangular-solve kernel would make this cheaper and change no
  answer, so it is an optimisation, not a correction.

---

### K73 — the no-tree decision was right and my arithmetic for it was wrong

§11.1 was written before the code, as every section here is, and it justified a
brute-force kNN search with an estimate: one query against `n = 10,000` rows at
`f = 10` is 10⁵ multiply-adds, numba's single-threaded GEMM runs at
5.94 GFLOP/s, so the distances cost **17 µs** — and a KD-tree, visiting hundreds
of interpreted leaves, "has to be wrong by two orders of magnitude before it
wins".

Measured, at `n = 4,000`, `f = 10`, in blocks of 256 queries:

| stage | per query | share |
|---|---|---|
| `base.sqdist` — GEMM plus two broadcasts | **129 µs** | 13% |
| `nd_argsort` — selecting the `k` smallest | **848 µs** | 87% |
| `predict`, end to end | 961 µs | |

**Both halves of the estimate were wrong, in different ways.**

The 17 µs was 7× optimistic because it quoted a **peak-FLOP** number for a
**bandwidth-bound** kernel. The GEMM here is `[256, 10] × [10, 4000]`: `K = 10`
is thin, the output block is 8.2 MB on its own, and the `‖a‖²` and `‖b‖²`
broadcasts walk it twice more at the 7.9 GB/s elementwise rate measured in
[generative-architecture.md §3]. There is no arithmetic density to reach peak
with.

And the conclusion was overstated, because **the selection is 87% of a query,
not the distance.** "A tree has to be wrong by two orders of magnitude" is not
what the numbers say. What they say is narrower and more useful:

- the **distance** half is unambiguously better as a GEMM — no interpreted
  alternative comes near 129 µs for 4,000 × 10 distances;
- the **selection** half is where a tree would really win, since a tree never
  materialises all `n` distances, and a Bantu KD-tree visiting a few hundred
  leaves lands in the same hundreds-of-µs range. Brute force still wins at these
  sizes, by a small factor rather than a decisive one;
- **the fit side is what keeps the decision easy**, and it is the part the
  original argument got right. Brute force's `fit` is `O(1)`; a tree build is
  `O(n log n)` *interpreted* operations — for `n = 100,000`, over a million
  interpreter passes before one query is answered — and above `f ≈ 20` a KD-tree
  degenerates to brute force anyway, so the build is paid for nothing.

**So the fix is not a tree, it is `nd_argpartition`, and the measurement sizes
the ask.** Ten `nd_argmin` passes over the same block — a crude stand-in for a
partial selection — cost **145 µs** per query against `argsort`'s 848: a 5.8×
saving on 87% of the work, where a real `O(n + k log k)` partition would do
better still. `neighbors.b` is the only call site in this package that would
notice, which is exactly the kind of evidence a new kernel should need.

The lesson is not "estimate better". It is that **a design section's numbers are
claims and belong in the test**, where this one now is: the tier-4 section
prints the per-query figure and asserts a bound on it, so the next person to
read §11.1 is reading something measured rather than something argued.

### K74 — a gate that could not fail, and the inf that was worse than the NaN

The kNN battery was 23 mutations. The first 20 caught **17**; three survived,
and three more were then written to pin the replacements. Final: **23 run, 22
caught, 1 equivalent.** The survivors, in order of how much they say:

**1. `a NaN in X is refused` was a gate that could not fail.** The fixture built
its NaN as the literal `0.0 / 0.0` — and **scalar division by zero RAISES in
Bantu**. So the fixture threw while being constructed, `raises()` caught that
and passed, and the guard it was supposed to be testing was never reached.
Removing the guard entirely changed nothing. Array division is the one that
yields `NaN` quietly, which is both how the fixture has to be built and the
reason the guard exists at all. The test now **asserts that the fixture contains
exactly one NaN** before relying on it.

**2. Writing that gate properly found a real defect, and then a second one.**
The guard existed only in `fit`. `predict` and `kneighbors` had none, so a
non-finite *query* produced non-finite distances, `nd_argsort` placed them
wherever its comparator happened to, and the caller got `k` arbitrary neighbours
and a confident answer. **A guard on one side of an estimator is not a guard.**

Then the second: the replacement fixture was `1/0`, which is **`inf`, not
`NaN`** — so an `isnan` guard let it straight through. And `inf` is the *worse*
of the two. A `NaN` distance at least sorts unpredictably; **every `inf`
distance ties**, and a stable `argsort` therefore returns rows `0..k−1` — `k`
arbitrary neighbours, in index order, with nothing at all to suggest the query
was meaningless. Both guards are now finiteness guards, and both halves are
gated separately, with the fixtures' own NaN and inf counts asserted.

**3. The regressor divided by `k` instead of by the sum of the weights, and
every existing assertion agreed with it** — because with **uniform** weights the
sum of the weights *is* `k`. The only distance-weighted check was "produces no
NaN". This is [K72]'s pattern in a third costume: a fixture on which the right
answer and the wrong answer are the same number. Replaced with a hand-computed
weighted mean on a fixture where the two denominators differ by more than 0.5 —
3 against 4.667 — and the test asserts *that gap* as well, so a future fixture
cannot quietly stop distinguishing them.

**4. `clone()` sharing the live parameter dict is equivalent, and the evidence is
structural rather than statistical.** `_paramsCopy()` returning `this.params_`
itself survives every assertion, including the one written for it. The reason is
that the constructor does `this.params_ = _knnDefaults()` and then `set_params`,
which assigns **key by key** into that fresh dict — so the dict handed to the
factory is only ever read, and nothing aliases. It is unobservable through the
public API because `_paramsCopy()` has exactly one caller and hands its result
straight to the factory.

The copy stays, for the reason K7's unreachable empty-child assertion stays: it
would stop being equivalent the moment a parameter *value* were itself a list or
a dict, and it costs one dict walk per clone. Recorded as equivalent with the
mechanism, rather than papered over with a contrived fixture — claiming a gate
that does not exist is worse than recording its absence ([K70]).

### K75 — naive Bayes, and four fixtures that could not tell the difference

25 mutations over the three models: **23 of the first 25 caught, 2 survived**,
both fixed and then pinned. Final: **25 run, 25 caught.** What is worth keeping
is not the count, it is that *every* miss in this phase — and in [K72] and
[K74] before it — was the same mistake: **a fixture on which the right answer
and the wrong answer are the same number.** Four instances, in one phase:

**1. `alpha = 0` made both classes impossible, so the prediction did not move.**
The design's claim is that an unsmoothed naive Bayes lets *one unseen token*
make an entire class impossible, including for a document that is otherwise
overwhelmingly that class. The first fixture used nine copies of token 0 as the
class-0 evidence — and token 0 never appears in class 1 either. So with
`alpha = 0` **both** log-likelihoods went to `−inf`, `argmax` fell through to the
lowest label, and the prediction was unchanged. The assertion "something is
`−inf`" passed while proving nothing.

The fixture now uses tokens seen in *both* classes as the evidence, and the test
asserts that **exactly one** class goes `−inf` — because if both do, the
argmax's tie-break hides the error. That assertion is the fixture's own
precondition, and it is the kind this phase keeps learning to write down.

**2. `BernoulliNB` not binarising at `predict` survived**, because every fixture
either passed data that was already 0/1 — where binarising is a no-op — or
checked only `feature_count_`, which is a **fit-time** quantity. [K74]'s lesson
with a transform in place of a guard: *one side of an estimator is not the
estimator.*

The replacement is an **invariance**, which is stronger than a value: above the
threshold the magnitude cannot matter, so two rows with the same above/below
pattern must have *identical* likelihoods. Without binarisation at predict a
`40` would multiply its term fortyfold, since the likelihood is
`x·(log θ − log(1−θ)) + Σ log(1−θ)`. The second assertion runs it the other way
— thresholding inside `predict` must agree exactly with thresholding outside it.

**3. `predict` returning the class CODE instead of the label survived**, because
every naive Bayes fixture used labels `0, 1, 2` — which *are* their own codes.
The kNN sections had used `−5` and `100` for exactly this reason; the naive Bayes
sections had not, so one file contained both the lesson and the omission. All
three models are now fitted on labels `−7, 42, 1000`.

**4. [K74]'s `clone()` equivalence has a case that is not equivalent, and
`priors` is it.** That entry recorded the dict copy as unobservable *while every
parameter value is a scalar*. `priors` is a **list**, so it is the case where the
copy earns its keep — and it is now asserted rather than reasoned about: a
clone's `priors` can be changed without reaching the source.

Recorded with them, from the same battery:

- **`B12` — an untransposed `logtheta` in the GEMM — was caught by 4 assertions
  and 4 section throws**, which is the triple-loop reference doing its job. A
  `[n, f] × [C, f]` matmul is non-conformable *unless* `C = f`, and the fixture
  has `C = 2`, `f = 5`; a square-ish fixture would have made this a silent wrong
  answer rather than a throw, which is why the reference is the definition and
  not a rearrangement ([K69] is the same lesson for PCA's `V`).
- **`B17` — `n_c + α` instead of `n_c + 2α` in Bernoulli's denominator — was
  caught by 5 assertions**, all of them from the triple loop and the closed form
  at the all-zero row. Neither is a tolerance: the absent term there *is* the
  whole likelihood, so a wrong denominator moves a number the test knows exactly.

### K76 — the SVM: a Newton step that is already written, and two of §11.8's own claims

22 mutations, **21 of the first 22 caught**, the survivor fixed and pinned.
Final: **22 run, 22 caught.** With K74 and K75 that is **70 mutations over K10,
69 caught, 1 equivalent.**

**The decision §15.4 had been holding open since K0 is settled, and neither
option as posed was right.** Full SMO updates two dual coefficients per step, so
one pass is `O(n)` *interpreter* iterations — [K35]'s objection to per-sample SGD
at a larger constant — and the only thing it buys that the primal does not is
**kernels**, which `bkit` has no machinery to spend on. Hinge-via-SGD, the
"existing solver may be enough" option, has no stopping criterion beyond an
epoch budget, and an SVM's answer is a *margin*: "approximately the max margin
after 200 epochs" cannot be checked against anything.

**The third option is better than either, and the reason is an identity.** For
the L2-regularised squared hinge, on the active set `A = { i : yᵢzᵢ < 1 }`, the
local quadratic model is `½‖w‖² + C Σ_A (1 − yᵢ xᵢᵀw)²` — and because
`yᵢ ∈ {−1,+1}` makes `(1 − yᵢz)² = (yᵢ − z)²`, that is

> `C [ Σᵢ aᵢ (yᵢ − xᵢᵀw)² + (1/2C)‖P w‖² ]`,  `aᵢ = 1` on the active set,

which is **exactly `_weighted_ridge_solve(Xd, y, a, 1/(2C), skip)`** — the inner
solve of IRLS, written for [§6.5], already gated by [K32], going through `lstsq`
so no Gram matrix is formed ([K31]), with the intercept unpenalised by the
construction [§6.3] established. **A Newton step for the SVM is a function this
package already had and already tested.** One `lstsq` per iteration; 4000×20 in
**10 Newton steps, 90 ms, 99.75% accuracy**, and halving the data changes the
count by one — the iteration count is a property of the conditioning, not of `n`.

**Stationarity is the first gate, and it needs no reference value at all.**
`‖∇f‖` at the returned `w`, computed by a loop written from the definition, is
**1.7e-15** against **436** at the origin. Backed by optimality *by
perturbation*: the objective is convex, so a point that no one-coordinate
perturbation improves **is** the global minimum — a proof rather than a smoke
test — plus a coarse grid that beats nothing.

**Two of §11.8's own claims were wrong, and measurement corrected both.**

**1. The `C`/margin gate had the direction backwards.** It said "raising `C` must
not *decrease* the margin". `C` is the *price* of violating the margin, so
raising it buys a closer fit with a larger `‖w‖`, and the geometric margin
`2/‖w‖` **shrinks**:

| `C` | `‖w‖` | margin | hinge loss | Newton steps |
|---|---|---|---|---|
| 0.01 | 0.358 | 5.59 | 4.014 | 4 |
| 0.1 | 0.562 | 3.56 | 0.618 | 5 |
| 1 | 0.792 | 2.52 | 0.0300 | 7 |
| 10 | 0.863 | 2.32 | 0.000419 | 8 |
| 100 | 0.872 | 2.29 | 4.3e-06 | 9 |

The assertable statement is the standard regularisation path: **`‖w‖`
non-decreasing in `C`, hinge loss non-increasing**. This is [K73] in the same
phase — a design section's claims are claims, and belong where they can fail.

**2. The relative tolerance survived the battery, and the fixture that proves it
is ill-conditioned rather than large.** Replacing `‖g‖ ≤ tol·‖g(0)‖` with an
absolute `‖g‖ ≤ tol` changed nothing on any fixture: on well-scaled data the
exact Newton solve drives the gradient to ~1e-15 in a handful of steps, which
satisfies both tests at the same iteration. [K72]'s pattern a fifth time.

Scaling the data up does **not** separate them — scaling `X` up shrinks `‖w‖`
and the gradient with it, so the absolute test is satisfied *more* easily. What
separates them is **conditioning**: with columns at 1e-6, 1 and 1e6, the
gradient plateaus at **0.22 absolute** while being **4.1e-16 relative**, so an
absolute tolerance of 1e-9 could never be met and the fit would exhaust
`max_iter` on a solution it had already found. The test asserts the fixture's own
precondition — that the attained gradient is *above* `tol` — which is the
assertion whose absence let the mutation through.

That fixture also produced an honest correction to a *test* assertion of mine.
I first asserted >95% accuracy on it and got **0.80**, which is the model being
right: the planted boundary needs the 1e-6 column, giving it any influence costs
a weight near 1e6, and `½‖w‖²` will not pay that. The fit correctly ignores it.
That is the textbook reason to standardise features, visible as a number, and
the assertion now says so instead of asserting an accuracy the objective
forbids.

**Recorded with them:**

- **The line search is load-bearing, and removing it turns monotone descent
  red** — caught by exactly the assertion written for it. §11.8 names the
  iterate: when every point clears its margin the active set is **empty**, the
  model minimises `‖w‖²` alone, the solve returns `w = 0`, and then every point
  is active again. `w = 0` has a worse objective, so Armijo backtracking refuses
  it. Gated additionally at `C = 1e5` on separable data — the regime where the
  active set nearly empties — where it still converges, in 14 steps.
- **`margin()` refuses a one-vs-rest fit** rather than returning a number nobody
  can interpret: three hyperplanes have no single margin. Multiclass is OvR, the
  choice [§6.5] made for logistic regression, and a documented difference from a
  true multiclass SVM ([K34], [K43]) rather than a claimed match.
- **The gradient's active-set predicate must be the solve's.** A mutation moving
  one of them to `r > 0.5` was caught by 4 assertions, and the failure mode is
  subtle enough to be worth naming: if the two disagree on the boundary, the step
  is not a Newton step for the gradient being measured, and the line search is
  then backtracking against a direction that is not a descent direction for the
  function it is evaluating.

### K77 — the header was JSON, and JSON was lossy

Persistence is a JSON header over a binary payload ([§12.1]). The arrays go
through `nd_tobytes`, which is exact by construction; everything else — the
estimator's name, its parameters, a resolved count, an objective string — goes
in the header. **So the first question of this phase was whether a double
survives `json.stringify` → `json.parse`. It did not, in four separate ways.**

| | before | after |
|---|---|---|
| `1/3` | `0.333333` — **six significant digits** | `0.3333333333333333` |
| `DBL_MAX` | `-9223372036854775808` | `1.7976931348623157e+308` |
| `1e19` | `-9223372036854775808` | `1e+19` |
| `2.2250738585072014e-308` | parsed back as **`null`** | exact |
| `inf` | `inf` — not JSON; the document would not reparse | `null` |

Non-integral doubles went through `ostringstream <<` at its default precision.
Integral doubles took a `(long long)` cast guarded only by `floor(x) == x`,
which every integral double above 2^63 satisfies — undefined behaviour, giving
`INT64_MIN`. `NaN`/`inf` were emitted as platform text. And `std::stod` throws
`out_of_range` whenever `strtod` sets `ERANGE`, which it does for a **subnormal**
result, so an ordinary small double came back as nothing at all.

**A `var_smoothing` of 1e-9, a `tol` of 1e-9, an `alpha` of 1/3: every one would
have reloaded as a different number, and `predict` would then have been
bit-identical to nothing.** Fixed at the root — shortest-round-trip
serialization, `strtod` parsing — with `tests/lang_json_test.b` as the gate, and
the whole language benefits: the ORM, the HTTP layer and the PWA payloads were
all paying the six-digit cost.

**The lesson for the design is the shape of the mistake, not the bug.** §12.3
said "the header holds the spec" as though that settled exactness. It was an
assumption about a serializer, written down as a fact, in the one phase whose
entire gate is bit-identity. The design now states the assumption and names the
test that holds it.

**And one name collision cost an hour of the same kind.** Extending
`btorch/serialize.b` with a `kind` parameter put it in a function whose entry
loop already did `$kind = $entries[$i][2]`. One namespace, no shadowing warning:
every file written claimed to be a `"param"` — the last entry's kind. The gate
caught it on the first round trip, which is the argument for having the gate be
bit-identity against a real load rather than an inspection of the bytes.

### K78 — `raises()` checks that something threw, not which guard fired

23 mutations over `persist.b`, the two state-bearing shared bases, `base.b`'s
stub and the container. **16 of the first 23 caught, 7 survived.** Six of the
seven had one cause, and it is a cause worth naming because it is about the test
*helper* rather than about any fixture:

> `raises($fn, $name)` passes when `$fn` throws **anything**.

So every refusal in the file was satisfied by the wrong error:

| mutation | what threw instead |
|---|---|
| the unfitted-save check removed | `_state()` blew up reading a null coefficient array |
| the payload **length** check removed | the **digest** caught the truncation and called it corruption |
| the `kind` check removed | the "not a .btsd" fixture was a path that did not exist |
| the registry check removed | nothing — the negative case called itself `"Ridge"`, which *is* registered |
| the spec-version gate removed | nothing tested it at all |
| `OneHotEncoder`'s learned width not saved | nothing — `transform` never reads `nout_` |

This is [K74]'s lesson one level up. There, a *fixture* could not fail because
scalar `0/0` raised while it was being built. Here, an *assertion* could not
discriminate because it asked a question with only one possible answer. The fix
is `raisesWith($fn, $needle, $name)`, which asserts **which** refusal fired —
and with it, five of the six are caught by one assertion each.

The sixth needed a different fix, and it is the more interesting one: **a round
trip has to cover the estimator's whole surface, not the method you think of
first.** `OneHotEncoder.nout_` is a width learned at fit and read only by
`inverse_transform`, so a `transform`-only gate could never see it. The test
now round-trips the inverse as well, *and* asserts that the reloaded encoder
still refuses the wrong width — because "the inverse agrees" would also hold if
the width had reloaded as zero and stopped guarding anything.

Two smaller findings recorded with it:

**A learned quantity that could be recomputed is saved anyway.** `nout_` is the
sum of the per-column category counts minus the drops, and `combos_` is
determined by `(nfeat, degree, interaction_only, include_bias)`. Both could be
rebuilt at load. Both are saved, because rebuilding is a *second implementation*
of the rule that produced them — the drop rule and the enumeration order — and
the two diverge the first time either rule changes. [K6] makes the same call for
`ColumnTransformer`'s learned output widths.

**The post-load `fitted()` assertion is equivalent, and is kept.** `load`
asserts that `_restore` left the estimator fitted; removing that assertion
changes nothing, because every `_restore` in the package sets the flag — and the
mutation that makes one *forget* it (P10) is caught anyway, by `transform`'s own
`_check_fitted`. So the assertion's only effect is **which message the caller
sees and when**: a load-time refusal naming the cause, rather than a
"not fitted" from `transform` three calls later. Recorded as equivalent with the
mechanism, and kept for that reason — the same shape as [K74]'s `clone()` dict
copy and [K70]'s empty-cluster relocation.

### K79 — the bin edges are not state, and four survivors were state nobody predicts with

16 mutations over the tree and ensemble state pairs and the shared packing
helpers. **11 of the first 16 caught, 5 survived**, all five fixed and pinned.
Final: **16 run, 16 caught.**

**The bin edges are not part of a tree's state, and §12.6 said they were.** A
decision tree's `predict` is `tree_predict(nodes_, X)` and nothing else; the
booster's is the same call per round. A node array's threshold column holds
**real feature values**, not bin indices — so a saved tree scores raw data
without the binning it grew from, and the edges are a fit-time structure only.

Which is just as well, because the binned matrix is deliberately **not an
`NdArray`** ([§8.3]): it is an opaque native handle over a `uint8_t` buffer, so
it could not have gone through an array container even if prediction had wanted
it. The design table was written from the shape of the *algorithm* rather than
from what the prediction path reads, which is the same mistake [K73] made about
where a kNN query spends its time — **a design claim about internals needs the
measurement, not the mental model.**

Measured: 200 rounds at depth 6 over 2000 × 12 writes **203 arrays** — 200 node
arrays plus `gains`, `splits` and `nbins` — for **1.19 MB**, saving in 25 ms and
loading in 36 ms; a 60-tree forest at depth 8 is 63 arrays and 1.51 MB.

**Four of the five survivors were one gap: state that `predict` never reads is
still state.** A round trip that compares predictions cannot see any of it.

| survivor | why no prediction changed | the replacement |
|---|---|---|
| a tree's `gains_` / `splits_` not saved | importances are a side output of the grower ([K57]), not a column of the node array | `feature_importances_("gain")` and `("split")` compared bit-for-bit across a file |
| a forest's `oob_` written as an **empty array** instead of omitted | nothing read it after a reload, and both shapes predict identically | `oob_` asserted **non-null** after a bootstrapped fit and **null** after `bootstrap: false` — the only assertion that can tell "absent" from "empty" |
| `GradientBoostingClassifier.explicitObj_` not saved | it is read by `_prepareTarget`, at **fit** time — not by predict, which my own code comment claimed | a loaded booster whose objective was *named* must still refuse a three-class **refit**; one whose objective was *inferred* must still adapt. Both directions gated |
| `unpack_list` / `unpack_nested`'s missing-key checks removed | no fixture produced a file with a **gap** | a header edited to claim nine trees over a five-tree payload — and `"5"` → `"9"` is the same number of bytes, so the header length stays right and the payload digest stays valid. The gap is the only thing wrong with it |

The fifth was the one real defect: `pack_nested` with its two indices
transposed, caught by three assertions.

**A reloaded model has to *report* the same things, not merely predict the
same.** That is the sentence this entry exists for, and it generalises past
persistence: every gate in this package that compares only the headline output
is blind to whatever the estimator also exposes.

**And the same-byte-length header edit is now this file's standard tamper
fixture.** It isolates exactly one field: `"spec_version":1` → `2`,
`"n_trees":5` → `9`. Any edit that changes the header's *length* would be caught
by the length check, and any edit to the *payload* by the SHA-256 — so an
assertion about a header field needs an edit that neither of those can see,
which is what makes these three fixtures the only ones that test what they
claim to.

### K80 — the same gap a third time, and the one place it was not cosmetic

22 mutations over the decomposition, clustering and neighbours state pairs.
**15 of the first 22 caught, 7 survived**, all seven fixed and pinned. Final:
**22 run, 22 caught.** With [K78] and [K79]: **61 mutations across K11, 60
caught, 1 equivalent.**

**Every one of the seven survivors was state that `predict` never reads** — the
third battery in a row to find that, which stops being a coincidence and starts
being a property of how these tests get written. A round trip comparing
predictions is the cheap gate, it is the obvious one, and it is blind to most of
an estimator.

**And one of the seven was not a reporting nicety.** `_DecompBase.transform`
skips centring when `mean_` is null, **because that is how `TruncatedSVD`
works** ([§10.4]). So a reloaded `PCA` that lost its mean does not fail — it
**silently becomes a TruncatedSVD**: no error, no `NaN`, a plausible transform
of the wrong thing. This is [K70]'s shape in a new costume, where a branch that
exists for a legitimate second behaviour turns a missing field into a different
model rather than into an error.

The generic round-trip table could not see it, and the reason is worth naming:
it compares a reloaded PCA against **the PCA it was saved from**, and both lost
the mean. So the gate is [§10.4]'s own disagreement test, run across a file —
on uncentred data a PCA must still disagree with a TruncatedSVD, measured at
more than 1.0 — plus `mean()` asserted non-null and bit-identical, plus a
reloaded `TruncatedSVD`'s mean asserted **still null** rather than a zero vector.

The other six:

| survivor | why `predict` could not see it | the gate now |
|---|---|---|
| KMeans' `inertia_` | `predict` needs only the centres | the reported inertia and iteration count, on a fixture whose inertia is printed so the assertion is about a real number |
| KMeans' `labels_` | same | the labelling, bit for bit |
| `GaussianMixture`'s `lower_bound_` | same | the bound, the iteration count and the convergence flag |
| naive Bayes' **prior** | an equal prior shifts every class **alike**, so the argmax does not move — and the fixture's priors were 8/8/8 | an **unequal** 16/6/2 fixture, gated on `joint_log_likelihood` and `predict_proba` rather than on `predict` |
| `GaussianNB`'s `epsilon_` | `var_smoothing × max variance`, computed at fit and folded into `vars_`, which *is* saved — so it is reported and never read again | the reported epsilon |
| the kNN classifier's `ycode_` dtype | every reader casts it, so `f64` and `i64` give identical answers | `np.dtype` asserted equal — a reloaded model whose fields have different **types** is not the same model |

That last one is recorded as a *type* claim rather than a value claim on purpose.
It would have been fair to call it equivalent and drop the `astype`; the reason
not to is that "the reload is indistinguishable from the original" is the
property this whole phase sells, and a dtype is distinguishable.

**The standing rule that comes out of three batteries: gate every accessor the
estimator exposes, not the headline output.** It is now written into the roadmap
for part 4 and K12, because the next person to add an estimator will write the
cheap gate first too.

Two smaller decisions recorded with it:

**`LinearSVC`'s intercept changes shape with the mode** — a scalar for two
classes, a `[C]` array for one-vs-rest — so it goes to the payload only when it
is an array, and the loader branches on the saved class count. Writing a
one-element array for the binary case would have been simpler and would have
made `intercept()` return an array where it used to return a number.

**`logprior_` is derived at load rather than stored.** It is `log(prior_)` and
nothing else, so storing it would be storing the same numbers twice and giving
them two chances to disagree. The mutation that derives it from a zero prior is
caught by the posterior gate above, which is the right place for it.

### K81 — the composites: where the recursion goes, and two orders that are both wrong

20 mutations over the composite machinery. **19 of the first 19 that ran were
caught**, plus one that had been skipped on a bad anchor and then found a real
duplication. Final: **20 run, 20 caught — the first battery of this phase with
no survivors.** That is the only evidence worth having that [K78], [K79] and
[K80] taught something: these tests gated every accessor from the start, rather
than after a mutation said to.

**The recursion lives in `persist.b`, not in the composite.** A `Pipeline`'s
fitted state *is* its children's, so persistence has to recurse — and rebuilding
a child means constructing an estimator **by name**, which needs the factory
registry. The registry is in `persist.b`, and `base.b` must not learn about it
([§1] keeps `base.b` to the protocol so `btext` can depend on it). So the
division is: the composite **describes its children and accepts them back**;
`persist.b` **owns the registry and drives the walk**.

**The obvious alternative was passing a builder function into `_restore`, and
Bantu forbids it.** Extra arguments **raise** — measured, `Too many arguments
for function` — so a third `$build` parameter would have meant editing all 37
leaf `_restore` methods to accept something 36 of them ignore. *Missing*
arguments arrive as `null`, so the opposite widening would have been free. The
asymmetry is worth knowing before designing around it, and it is the reason the
contract grew two new methods with leaf defaults instead of one wider one.

**Then two orderings, both wrong, and both for reasons that are the rest of the
package working correctly.** A composite's `get_params()` carries `step__param`
keys ([§2]) that address through to its children:

1. **Replay them before the children exist** → `set_params` refuses with *"no
   step named 'sc'"*. The correct refusal to the wrong question: addressing
   resolves against the step list, and there is no step list yet.
2. **Replay them after** → each addressed key calls `set_params` on the
   **child**, which **clears that child's `fitted_`** ([K68]). A correctly
   restored `StandardScaler` then arrives at `transform` unfitted. K68 doing
   exactly its job, one level down from where it was designed.

**And they are redundant either way**, which is the resolution: every child's
own parameters are replayed during its own rebuild, so a composite's addressed
keys carry nothing that has not already been set. The replay filters out any key
containing `__`. For a leaf that filter removes nothing, so there is one
sequence rather than a branch — construct, structure, children, own parameters,
own state.

**`_structure()` is a hook because a name check would have needed two homes.**
A `ColumnTransformer`'s column selectors are neither state nor parameters: its
constructor takes `[name, estimator, columns]` triples, so there is nowhere to
slot a rebuilt child until the selectors exist. The first implementation special
-cased `"ColumnTransformer"` in `save` — and the nested
`Pipeline([ColumnTransformer, model])` case then failed, because a *child*'s
selectors were never written. A generic `_structure()` / `_restoreStructure()`
pair put it in one place, and `persist.b` now names no estimator at all outside
its registry.

**Nesting is depth, not a case.** `Pipeline([ColumnTransformer, model])` and
`Pipeline([Pipeline, model])` both work because a child is collected by exactly
the function that collects its parent.

**The skipped mutation found dead code.** Its anchor matched twice: the registry
and fitted checks existed in **both** `save` and `_collect`. The duplicate made
the recursive copy dead for the top level, so removing it survived the whole
suite. They now live in `_collect` alone, at every depth — and the case that
reaches them is real rather than defensive: **a half-fitted pipeline.**
`set_params` on one step clears *that step's* flag and nothing propagates, so a
composite can report `fitted()` while a child does not, through the public API.
Saving it would write a file with a hole in it; it is now refused, naming the
step.

---

### K82 — a Pipeline forwarded `predict` and nothing else

Found by the breast-cancer gate, which wanted `roc_auc_score` and therefore
`predict_proba`, from the one place preprocessing belongs. `$pipe.predict_proba`
read as **`null`** — a missing method is `null` in Bantu, not an error — so the
call failed one frame later, inside `nd_*`, with a message about the array layer.

Every metric that takes a **score** rather than a label — `roc_auc_score`,
`log_loss`, `average_precision_score`, `brier_score_loss` — was unreachable
from a pipeline. That is not a missing convenience: a scaled logistic regression
is the canonical pipeline, and the probabilities are the reason to fit one.

`predict_proba`, `predict_log_proba` and `decision_function` now forward through
one `_delegate($X, $name, $fn)`, and `predict` itself was refactored onto the
same `_through($X)` helper so the two cannot drift in **which steps they
transform through** — a pipeline that transformed through the final step in one
method and not the other would be a far quieter bug than the one being fixed.

**The final step is asked for the method rather than assumed to have it.**
Because an absent method is `null`, the guard can name both the estimator and
the method:

```
Pipeline.predict_proba: the final step "reg" is a Ridge, which has no
predict_proba(). A pipeline forwards only what its last step implements.
```

**Rejected: synthesising probabilities from `decision_function`.** A sigmoid
over a margin is a calibration, Platt's needs a held-out fit, and inventing one
inside a forwarding method would return numbers that look like probabilities and
are not. A pipeline forwards what its last step implements, and nothing else.

---

### K83 — the loader verifies bytes in `sh` and interprets them in Bantu

The datasets are fetched and SHA-256 verified by `samples/bkit/get_datasets.sh`
and never committed — [B25]'s method, for the same reason: a repository is not a
data store, and a checksum is a better promise than a copy.

The boundary between the script and `datasets.b` is the decision. **The script
fetches and verifies; every interpretation of the bytes happens in Bantu.** No
`sed` normalising a delimiter, no awk dropping a header, no intermediate file
whose digest nobody published. The digest checked is the digest of the file the
gate **reads**, which for the two archives means after decompression — a digest
of a `.gz` proves the download and not the data.

CSV parsing goes through **arctic**, an optional dependency of bkit and a hard
one of the samples. A pure-Bantu reader would be a second implementation of
something the ecosystem has natively, and the difference is not marginal: arctic
reads adult's 48,842 × 15 in **76 ms**, where a per-field Bantu loop is minutes.

Two loader rules that are silent when broken, both of which cost a debugging
round:

- **Code the train and test frames together.** A categorical code comes from the
  dictionary of the column it is built over, so coding two files separately
  gives the same string different codes — and nothing complains, because both
  frames are internally consistent. Every loader concatenates, codes, and splits
  afterwards.
- **One ragged line types a whole column as text.** `adult.test` opens with
  `|1x3 Cross validator`, and the UCI files are delimited by `", "` where arctic
  splits on one character, so a numeric column arrives as `" 39"`. `strip()`
  then `cast("f64")` handles both and is idempotent on a column that was already
  numeric.

---

### K84 — the grower kept every node's histogram for the whole grow

The covertype gate did not merely slow down; it **failed**:

```
nd_multiply: allocating 331776 bytes would put numba over its
2147483648-byte limit
```

A 7 MiB dataset exhausted a 2 GiB array budget. The frontier is a list of
`{indices, histogram, depth, ...}` entries consumed with a read cursor
(`$qi`), and nothing ever dropped the consumed entry — so every histogram and
every index array a tree had ever built stayed reachable until the tree
finished. One tree at depth 30 over 16,000 × 54 peaked at **1,239 MiB of live
arrays**.

The fix is one line, `$pend[$qi] = null` as the entry is popped, and the result
is not only that the gate runs:

| | peak live arrays | time | tree |
|---|---|---|---|
| before | 1,239 MiB | 1,866 ms | — |
| after | **102 MiB** | **1,108 ms** | **byte-identical** |

A 12× reduction and 41% faster, for the same tree. The speed was not predicted
and is worth naming: the allocator was recycling nothing, so every new histogram
came from a fresh mapping rather than from a freed one.

**The test had to be a memory test, which is a thing this suite had not needed
before.** An assertion on peak bytes would be machine-dependent; instead the
gate **lowers `nd_max_bytes` to 256 MiB**, grows a 2,000 × 54 tree to depth 20
(3,989 nodes), restores the cap, and asserts the tree is byte-identical to the
uncapped one. Calibrated both ways: with the fix it completes under 200 MiB;
without it, it fails under 400 MiB and needs the full 2 GiB.

**Why this escaped 1,749 assertions.** Every tree test was small enough to
finish inside the budget, and a leak that is bounded by one `fit` is invisible
to a test that only checks the answer. The gate is the first thing in the
package to fit a tree whose transient state was larger than the data.

---

### K85 — the linear models validated in the constructor, not in the hook

[K68] moved validation into the `_validateParams()` protocol hook so that
`set_params` would check **values** and not only keys. `linear.b` was written
before that hook existed and kept its checks in the factory functions, so:

```bantu
lin.Ridge(0.0 - 1.0, true);                      // correctly refused
lin.Ridge(1.0, true).set_params({"alpha": 0.0 - 1.0});   // ACCEPTED
```

This is worse than a missing check, because `GridSearchCV` never calls a
constructor: a grid of `{"alpha": [...]}` reaches the estimator entirely through
`set_params`, so a malformed candidate would be fitted and scored and reported
as a result rather than refused.

All six linear estimators now override `_validateParams()`, over five
module-level validators (`_num`, `_whole`, `_bool`, `_nonneg`, `_positive`) so
the message for "must be a number" is written once.

**Two subtleties this surfaced.** `Lasso` is an `ElasticNet` whose `params_`
**drops** the `l1_ratio` key, so the inherited validator must read
`this._rho()` rather than the key, or `Lasso` cannot construct at all. And
`Lasso`'s factory **replaces** `params_` after construction, so it re-validates
afterwards — a validator that runs before the parameters are final has checked
the wrong object.

---

### K86 — a refused `set_params` left the bad value behind

Found while writing the tutorial's §2, by trying to document what a refusal
does. `set_params` wrote each value as it validated it, so a call that threw on
its *second* key had already applied its first — and a caller that catches the
error, as a search driver reasonably might, continues with an estimator in a
state it never asked for. With one key, the bad value itself stayed in `params_`
and a later `fit` used it.

The order is now: **validate every key, snapshot the dict, write them all, run
`_validateParams()`, and on a throw restore the snapshot and rethrow.** An
estimator you caught an error from is the estimator you had.

The snapshot is a shallow copy, which is correct for `params_` as it is actually
used — every value is a scalar, a string or a list treated as immutable — and
is recorded here because a parameter holding a mutable handle would need a
deeper one.

---

### K87 — every mixture component started from the *global* covariance

`GaussianMixture` seeds its means from k-means and then gave **every** component
the covariance of the whole dataset plus `reg_covar·I`. For blobs of σ 0.6
standing 8 apart, that is roughly 20 times too wide in every direction: each
component starts believing it might own any point in the data, and EM has to
spend iterations shrinking what the k-means labels already told it.

Each component now starts from the covariance of **its own** k-means cluster.
The labels were already computed; using them for the means and not for the
spread was leaving information on the floor.

Measured after **one** EM iteration on three separated blobs: mean
responsibility for the assigned component is **exactly 1.0**, against 0.9984
before, with an exact 200/200/200 partition and weights exactly 1/3.

**Selecting a cluster's rows needs care in numba**: `nd_compress(mask, a)` with
no axis **flattens**, so the rows are selected by compressing the row *numbers*
and then `nd_take`-ing them:

```bantu
$rows = np.astype(np.compress(np.equal($lab, 1.0 * $j, null),
                              np.arange(0.0, 1.0 * $n, 1.0)), "i64");
$mine = np.take($A, $rows, 0);
```

A cluster with fewer than two members keeps the global covariance, because a
one-point covariance is singular and `reg_covar` alone is not a distribution.

**This change falsified a test that was passing**, which is the part worth
recording. `tests/bkit_cluster_test.b` asserted that two EM iterations on
separated blobs do **not** report convergence — true only because the old
initialisation needed several iterations to undo itself. The claim moved to a
fixture where a run really is cut short (200 uniform points, 4 components,
`max_iter` 2 → not converged at −0.13251, against 15 iterations → converged at
−0.114763), and the blob fixture now asserts that two iterations **are**
convergence, which is what a good initialisation means.

---

### K88 — `max_features` on covertype, and six explanations that were wrong

The forest gate was the one that did not pass on the first attempt: 77.3% at
depth 12 and 82.0% at depth 20 against a target of 85%. Chasing it produced the
most useful measurement in the phase, and six rejected hypotheses, each tested
against scikit-learn on **identical** data:

| hypothesis | verdict |
|---|---|
| the trees themselves differ | **no**: 154/507/1,478 leaves against 150/500/1,478 at depth 8/12/20, MSE within 0.01 |
| one-vs-rest costs accuracy | **no, and the opposite**: scikit-learn's own OvR forest scored 0.8519 against its native multiclass 0.8437 at depth 20 |
| 256-bin quantisation | **no**: binned scikit-learn 0.8559 against raw 0.8519 |
| refusing zero-gain splits | **no effect at all**: 0.5905 either way |
| the bootstrap RNG | **no**: distinct fraction 0.6312 against a theoretical 0.6321, no range artefacts |
| one bootstrap shared by the K class-trees | **no measurable effect**: +0.07 and −0.44 points on two configurations — implemented, measured, reverted |

The answer was `max_features`. On an identical 40,001/9,999 split at 25
estimators and depth 30:

| `max_features` | bkit | scikit-learn | gap |
|---|---|---|---|
| `"sqrt"` (7 of 54) | 83.59% | 86.47% | −2.9 points |
| 0.33 (17 of 54) | 87.84% | 88.37% | −0.5 points |
| 0.6 (32 of 54) | **88.57%** | 88.69% | **−0.1 points** |

Two conclusions. **The gate uses 0.6**, because on this dataset `"sqrt"` is
simply worse *for both implementations* — 44 of covertype's 54 columns are
binary indicators (4 wilderness areas, 40 soil types) and most are constant
inside any deep node, so a draw of 7 often contains nothing that can split. And
**the residual discrepancy is a function of the draw size**, concentrated where
the draw is small and gone where it is large, which is the signature of
scikit-learn's rule that a *constant* feature does not count against the draw.

**That rule is not implemented, and the reason is a measurement.** The stronger
version — draw only among features that *can* split — was written and measured:
a single tree grew from 1,277 to 1,400 leaves and the forest fell from 0.5905 to
0.5803. It overshoots scikit-learn's guarantee, which is only that *at least
one* non-constant feature is considered, up to a bounded number of redraws. The
faithful rule and a fixture large enough to resolve a tenth of a point are the
work; a change on this evidence would be a guess, so it is [§16.6]'s open item.

---

### K89 — the PCA gate as specified could not fail

[§13.1] asks the PCA gate to agree with numba's SVD to 1e-10. **`PCA.fit` *is*
the SVD of the centred matrix**, so that comparison passes at exactly 0.0, and
it would keep passing if the centring were deleted — it is a tautology wearing a
tolerance.

The gate that can fail is against the **other** route to the same answer: the
eigenvectors of `X'X/(n−1)`, which [§10] rejected as the implementation
precisely because it squares the condition number. Rejected as a *gate* it is
not — a second, independently wrong-for-production path is exactly what a
differential test wants.

`samples/bkit/gate_synthetic.b` computes both, gates on the eigendecomposition
at 1e-8 (measured **8.33e-16**), and **reports the SVD comparison as the
tautology it is** rather than printing a 0.0 that flatters the library.

The same discipline caught a mistake of mine in the same file: "the same seed
gives bit-identical centres" failed, and the library was right — the sample
seeded before *generating* the data, not before the *fit*, so the two fits read
the RNG stream at different points. The sample now re-seeds immediately before
each fit, and says why in a comment, because this is the trap anyone writing a
reproducibility check in Bantu will hit.

---

### K90 — the documented examples run in CI, and 25 of 60 did not

numba's [B5] correction says that "documented examples run in CI" was once
claimed in that project and was **false** — two of nine failed the first time a
runner was actually pointed at them. btorch answered it with
`tests/btorch_samples_test.sh`. bkit's docs are 1,421 lines with 61 ```bantu
blocks, so the same gate exists here: `tests/bkit_samples_test.sh` extracts
every block, prepends a preamble defining the names the prose introduces, and
runs it. A block demonstrating a refusal is marked `// EXPECT-RAISES` and is
**required** to fail.

**25 of 60 blocks failed the first run.** None of them was a library defect, and
that is the point: every one was a documentation defect, the class of mistake
that looks right on the page for as long as nobody executes it.

| what was wrong | blocks |
|---|---|
| `bantu engine bkit`, a **shell** command, inside a ```bantu fence | 1 |
| signature *listings* — `lin.SGDRegressor(...)`, `DecisionTreeClassifier(/* the same six */)` | 2 |
| names used but never introduced: `$X_new`, `$grid`, `$back`, `$dict`, `$e` | 8 |
| `train_test_split($X, $y, 0.2, true, $y)` — **stratifying a continuous target** | 3 |
| a classifier fitted to a continuous `y`: 120 classes, and `margin()` refuses | 2 |
| `arctic.read_csv` columns named `col1, col2, col3` where a headerless frame is **`col0, col1, col2`** | 1 |
| blocks that raise by design, unmarked | 3 |
| aliases and fixture shape (`comp`, `ds`, `arctic`, a 4-column `$X` addressed at column 4) | 5 |

**Every fix is in the documentation, not in the runner.** The signature listings
became real calls with real arguments, which documents the defaults as well as
the order. The stratified splits take a `$labels` variable, because a tutorial
that stratifies a continuous target is teaching an error. And the `arctic` block
is the one a reader would copy for their own CSV, where off-by-one column names
cost an afternoon.

**Two rules the runner enforces rather than trusts.** A gate must print
`RESULT: ALL GREEN`; a demonstration program only has to run clean, because
requiring a verdict from a program that checks nothing is a verdict nobody
earned. And a dataset-dependent block carries `// NEEDS-DATASETS` and is skipped
*loudly* when the data is absent, on the same condition as the gate it mirrors —
a silent skip is how a suite reports green for work it never did.
---

### K91 — the constant-feature draw, and the 8.4x the fix was hiding

§16.6 left `max_features` open with a hypothesis: scikit-learn's forest is 2.9
points ahead at `"sqrt"` and 0.1 behind at 0.6 on an identical covertype split,
and a gap that closes as the draw widens is what you would see if **a constant
feature did not consume a draw slot**. Closing it needed three things that the
roadmap named and one that it did not.

**1. The rule is weaker than the one §16.6 measured.** `BestSplitter.node_split`
loops while

```
f_i > n_total_constants and (n_visited_features < max_features
     or n_visited_features <= n_found_constants + n_drawn_constants)
```

The second clause is true exactly while *every* feature visited so far was
constant, so the loop runs past `max_features` only until the first splittable
feature appears. The guarantee is **at least one**, not `max_features`. §16.6
implemented and rejected "draw only among features that can split", which
always yields `max_features` usable candidates — strictly stronger, and the
shortfall it removes is regularisation: the tree grew from 1,277 to 1,400 leaves
and the forest lost a point. That measurement refutes an overshoot of the
hypothesis, not the hypothesis.

**2. Constancy is already in the histogram.** `tree_hist` returns
`[features, bins, 3]` and every feature's bins sum to the node's row count, so a
feature is constant here exactly when one bin holds all of its rows. No second
pass over X, and the NaN bin counts — a feature whose only variation is
missing-vs-present has a cut the scan can make.

**3. There is no retry loop.** A literal one would draw, test and draw again,
consuming a data-dependent number of random values and breaking [C4]. The same
answer comes from **one** draw of `n_features` uniforms, because a retry in a
fixed random order is a longer prefix of that order: rank the draw, find the
lowest rank among the splittable features, and the limit is `max_features` or
that rank plus one, whichever is larger. Known constants are pushed to the back
of the permutation by adding 2 to their uniforms. One `random(ncol)` a node
under either policy, so the stream never becomes data-dependent and [C4] holds
for both. It does **not** make the two forests seed-matched: a policy that grows
more nodes consumes more of the stream, and the next tree's bootstrap is drawn
after it, so the models diverge in their row samples as well. §17.6 compares two
models, which is why it is measured at two `max_features` settings on the full
gate split instead of on one configuration.

**4. And the fix looked 5.9x too slow, which was not the fix's fault.** The
first measurement had the right accuracy and a fit of 34.3 s against 5.8 s. The
cause was `nd_sum` refusing its fused path when the innermost remaining axis is
narrower than 8 — and bkit's histogram is 3 wide. That is numba [N44], an 8.4x
defect on every array of that shape, and it had been sitting under this package
since D3c. Then `nd_take` turned out to cost 160 us on that histogram however
little it gathers, so the constancy test was rewritten to use one
`nd_count_nonzero` over all three channels and pick the count channel with a
mask-and-sum — 269 to 86 us a node — and `nd_take` itself was fixed in numba
([N45]). The fit went 34.3 -> 15.9 -> 11.2 s with the node count and the
accuracy unchanged at every step, which is how you know the three changes were
all performance and none of them behaviour.

**The parameter exists for the measurement.** `constant_retry` is a forest
parameter, default true, and scikit-learn has no such switch. It is here because
the roadmap's standing rule is that the draw is not changed without re-running
`gate_covertype.b`, and a measurement nobody can re-run is an anecdote:
`BKIT_COV_MF` and `BKIT_CONST_RETRY` on that gate reproduce all four rows of the
table in §17.6.

### K92 — the two binning hooks are exempt, and now they are exempt on the record

The package-surface audit (ecosystem E26–E27) lists `tree_bin_at` and
`tree_bin_bytes` as registered kernels no `bkit/` source calls. They are
exactly that, and deliberately: K1 already wrote down that
`tree_bin_shape`, `tree_bin_nbins`, `tree_bin_edges`, `tree_bin_at` and
`tree_bin_bytes` "exist for the tests, not for callers". Three of the five are
called by `tree.b` anyway; these two are not.

Nothing changes about them. What changes is that the exemption is now **data in
a gate** (`tests/package_surface_test.sh`) instead of a sentence in a document,
so a kernel added tomorrow without a wrapper fails a test rather than waiting
for the next audit. The distinction the gate enforces is the one that matters:
a kernel is exempt because something else is its public face, or because it
exists to let a test see inside — never because wrapping it was forgotten.

`tree_bin_bytes` is also the assertion behind K1's central memory claim
(200,000 x 50 is 10,000,000 bytes, not 80,000,000), so it earns its place
without a caller.
