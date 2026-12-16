# bkit — Changelog

Every entry is prefixed so the log can be grepped: **[design]**, **[feature]**, **[bug fix]**,
**[perf]**, **[test]**, **[docs]**.

Phases do not advance until all six gate tiers are green (see [`ROADMAP.md`](ROADMAP.md)).
Measured numbers are recorded with the machine they were taken on, because a number without a
machine is not a measurement.

---

## Phase K0 — Tracking docs

- **[design]** `docs/bkit-architecture.md` — the module layout, the estimator protocol, the
  gradient-boosting design, the `tree_` native family, and every rejected alternative with its
  reason.
- **[design]** `bkit-suite/ROADMAP.md` (K0–K12) and `DECISIONS.md` (K1–K10).

### Found during design, before any code

- **The binned feature matrix has no dtype to live in.** A GBDT wants one byte per cell; numba's
  `DType` is `{F64, I64, BOOL, F32}` and `BOOL` is the only one-byte variant. Holding bins as
  `I64` costs **800 MB for 1M × 100**, which defeats the entire purpose of binning. Resolved as an
  opaque native handle owning a `uint8_t` buffer, the same shape as the existing `col_*` and `bp_*`
  handles (K1 in DECISIONS). Adding `U8` to numba was rejected: it would need the full ufunc,
  reduction and linalg surface built for a dtype nobody does arithmetic in.
- **`super.method()` does not work in Bantu.** It lexes, it parses, and then it fails with
  `Undefined variable: super`; only `super($args)` for the constructor works. A protocol where
  `StandardScaler.fit` called `super.fit()` would not have run at all, so everything shared in
  `base.b` is written in terms of `this` (K3). Finding this mid-implementation would have cost a
  redesign.

---

## Phase K1 — `base.b`, the estimator protocol

- **[feature]** `Estimator`: `fit` / `predict` / `transform` / `clone` raise **by name** when a
  subclass has not implemented them, and `get_params` / `set_params` / `fit_transform` / `score` /
  `_check_fitted` are provided in terms of `this`. An unimplemented method that returned null
  instead would surface later as "cannot index null" somewhere unrelated.
- **[feature]** `set_params` **invalidates the fit**. Leaving `fitted_` true would let `predict`
  run with coefficients belonging to the old parameters — a wrong answer rather than an error.
- **[feature]** `score` implements the scikit-learn defaults (accuracy for a classifier, R² for a
  regressor) with `nd_*` calls rather than by importing `metrics.b`, because this file must stay
  dependency-free (K7). **R² on a constant target raises** instead of returning `NaN` from 0/0.
- **[feature]** `Pipeline`, with `step__param` addressing in `get_params`/`set_params`. That is not
  decoration: it is what makes `GridSearchCV` over a pipeline possible, and a grid search that
  silently ignored the parameters it was handed would report a best score for a configuration it
  never tried. A key naming a step that does not exist raises.
- **[feature]** `Pipeline.clone()` is **deep** — each step is cloned, so a cloned pipeline shares no
  estimator with its source. A shallow copy of the step list would share the estimators themselves
  and quietly defeat K2.
- **[feature]** `protocol_check($est, $X, $y)` — tier 3's mechanism, in `base.b` rather than in the
  test file so every later phase inherits one definition of the contract instead of writing its own
  idea of it. It returns a list of failures rather than throwing, because a test wants every
  estimator's result and not just the first failure.
- **[test]** `tests/bkit_base_test.b` — 46 assertions. The protocol check runs over every estimator
  in the file, **and over a deliberately broken one** that forgets `clone()`: a check that cannot
  fail proves nothing. Also that a clone of a fitted estimator is unfitted (K2, the one that
  matters), that two estimators' outputs share no memory, that a 3-stage pipeline equals the
  hand-written composition **exactly**, and that 1000 clones leak nothing.
- **[bug fix]** **In the language:** a class from an included file could be inherited from but not
  instantiated. `extends` resolves a parent name against the global class registry; `new X()`
  resolved it against the scope, and a class declaration binds its name in the environment where it
  appears — which for an included file is that file's own. So `class Ridge extends Estimator`
  worked while `new Estimator()` said `Undefined variable: Estimator`. A name written after `new`
  now resolves against the registry too. Gated on the keyword, so a bare `X()` still resolves
  through the scope alone and the factory pattern (`def Linear()` shadowing `class Linear`) is
  unchanged. Regression test: `tests/lang_class_include_test.b`.

## Phase K2 — `preprocess.b`

Eleven estimators over two base classes, 1,011 lines. Design:
[`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §3; decisions K11–K17.

- **[feature]** `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` — four scalers
  sharing **one** `transform`, `inverse_transform`, feature-count guard and `NaN` rule, because
  they differ only in the two statistics they compute (K11). `MinMaxScaler` was rewritten into the
  same centre/scale form rather than kept as its own two-step formula: with
  `scale = (max - min)/(hi - lo)` and `center = min - lo·scale`, `(x - center)/scale` is
  *identically* the two-step expression, so it shares everything. The round-trip gate then tests
  one implementation four times instead of four implementations once.
- **[feature]** `OrdinalEncoder`, `OneHotEncoder`, `LabelEncoder`, with `handle_unknown` on the
  first two. `inverse_transform` on all three.
- **[feature]** `SimpleImputer` with `mean`, `median`, `most_frequent` and `constant`.
- **[feature]** `PolynomialFeatures` with `degree`, `interaction_only`, `include_bias` and
  `feature_names()`.
- **[feature]** `Normalizer` (`l1`/`l2`/`max`, row-wise) and `Binarizer`.
- **[design]** **Statistics are `(1, d)` arrays and `transform` is two kernel calls** over the whole
  matrix, so the only Bantu loops in the file run over *columns* or over output features — never
  over rows. Measured: a 100,000 × 20 `fit_transform` takes **75 ms**; the interpreter costs about
  a microsecond an element, so a per-row loop would be minutes. The test asserts a budget for
  exactly that reason.
- **[design]** **The feature-count guard is load-bearing** (K12). `transform` on the wrong number
  of columns is a user error numba *cannot* catch: an `(n, 1)` input against a stored `(1, d)`
  statistic **broadcasts** and returns a well-formed `(n, d)` matrix of nonsense — no shape error,
  no `NaN`, no warning. It is the one guard in the file with no backstop downstream.
- **[design]** **Encoders map through `nd_searchsorted`, not a dict** (K13): one native O(n log k)
  call for a whole column, and the unseen-category test falls out of the same call rather than
  needing a second pass — clamp the positions, `nd_take` the category each landed on, compare with
  the input, and a mismatch *is* an unseen value. Measured: 50,000 × 4 with 200 categories in
  **44 ms**.
- **[design]** **A zero-variance column gets scale 1** (K15), which is scikit-learn's handling and
  has a property worth stating: the column transforms to exactly `x - centre` = 0 and the inverse
  adds the centre back, so the round-trip stays **exact** on a constant column and the gate needs
  no exemption for it. Dividing by zero would have given `NaN` for every row — silently, because
  `NaN` is a perfectly good `f64`.
- **[design]** **One rule about `NaN`, one exception** (K14): everything here refuses it, naming the
  column; `SimpleImputer` accepts it. The refusal is in `fit`, `transform` **and**
  `inverse_transform`, so there is no third case to remember — a scaler fitted on clean data and
  handed dirty data would otherwise emit a `NaN` column silently. The reason it is a refusal rather
  than scikit-learn's `NaN`-aware statistics is concrete: numba has `nanmean`/`nansum`/`nanmin`/
  `nanmax` and **no** `nanvar`, `nanstd`, `nanmedian` or `nanquantile`, which three of the four
  scalers need. Supporting `NaN` in two of them while a third quietly produced `NaN` would be worse
  than refusing in all four.
- **[design]** **The mode is a run-length on a sorted column** (K16), not a count per unique value:
  boundaries from `nd_nonzero(nd_diff(sorted) != 0)`, lengths from `nd_diff` of those, longest by
  `nd_argmax`. O(n log n) in kernels instead of O(k·n) with a Bantu loop per unique. Sorting also
  solves `NaN` for free — `nd_sort` puts `NaN` last, verified against the kernel rather than
  assumed, so the first `c` sorted elements are exactly the non-`NaN` values and `median` needs no
  `nanmedian` either. Ties go to the smaller value, matching `scipy.stats.mode`, and a test asserts
  it.
- **[design]** An **all-`NaN` column raises** for the three statistical strategies. scikit-learn
  drops such a column with a warning; that silently changes the feature count for everything
  downstream, which is worse than stopping. Under `constant` it is accepted, because the fill value
  does not come from the data.
- **[design]** **`PolynomialFeatures`' column order is part of the contract**, not an
  implementation detail: a model trained on one ordering and scored against another is wrong in a
  way no count of columns detects. The order is scikit-learn's, and the test asserts the *list* of
  names — `["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]` — not its length.
- **[test]** `tests/bkit_preprocess_test.b` — **174 assertions**: tier 1, tier 2 and tier 4.
  Every differential value is hand-computed or closed-form, never this implementation's own output.
  The gates: the round trip to 1e-12 for all four scalers *and* for a constant column; a
  column-count mismatch refused by all nine fitted transformers; `NaN` refused at fit, transform
  and inverse by all nine refusers, each naming the column; an all-`NaN` column refused by each
  statistical strategy. The polynomial output width is also checked against the **closed form** — `C(d+g, g)` with
  repetition, `sum C(d, r)` with interactions only — over twenty (features, degree) pairs, because
  an off-by-one in the advance rule shows up only at a size nobody writes out by hand. Stress:
  100,000 × 20 fit, 50,000 × 4 encode, 1,000 clones measured for leaks, and a clone of a fitted scaler asserted not to touch its source.
- **[test]** `tests/bkit_protocol_test.b` — **32 assertions**, tier 3 for the package: the contract
  over 23 estimator configurations, plus a three-stage `Pipeline` asserted equal to the
  hand-written composition **bit for bit** and `step__param` reaching into a step. It is its own
  file rather than a section of `bkit_base_test.b` (K17), because the registry must name estimators
  from every module and `base.b`'s test must not include eleven of them — `base.b` is small
  precisely so `btext` can depend on it alone.
- **[test]** **The suite was mutation-tested, not merely run.** Thirteen independent breakages of
  `preprocess.b` were each shown to turn it red: the zero-scale guard (11 assertions), the `NaN`
  refusal (12), the feature-count guard (11), the polynomial bias position (10), `ddof=1` (4), an
  unseen category coded silently (4), `>=` for `>` (2), `MinMaxScaler`'s range offset (2), a
  `clone()` returning `this` (2), mode ties (1), the median's middle index (1), a one-hot inverse
  claiming category 0 (1), and the polynomial advance rule. A suite that has never been shown to
  fail is a suite nobody has tested.

  Worth stating plainly: the **protocol** test stays green under ten of the thirteen, and that is
  correct rather than a gap. Tier 3 asserts the contract — `clone()` isolation, `get_params`
  agreement, raising before `fit` — and a scaler with the wrong arithmetic satisfies the contract
  perfectly. Tier 2 is what catches wrong numbers. The two mutations tier 3 *did* catch are the two
  that break the contract itself: `clone()` returning `this`, and the squared terms vanishing.
- **[bug fix]** **An empty fit was refused by the four scalers only.** The encoders fitted happily
  on zero rows — `nd_unique` of an empty column gives an empty category list — and the failure
  arrived on the first *real* `transform` as `nd_take: index -1 is out of range for axis 0 with 0
  elements`: a kernel message about an index, for a mistake made in an earlier call. Now one rule
  in one place, refused by all eleven and naming the estimator. Transforming zero rows stays
  allowed, because zero rows in and zero rows out is the right answer.
- **[bug fix]** **In the test harness, found by that mutation run:** an assertion whose own
  expression throws took the whole process down and hid the forty assertions after it, so one
  mutation reported one failure. Throwing assertions now report a failure and continue.
- **[bug fix]** **In the enumerator, found by that mutation run and a real hazard:** one mutant of
  `PolynomialFeatures`' advance rule made the combination loop **hang** — four minutes of silence,
  no output, no error. The advance rule and the index cap have to agree for the loop to terminate,
  and they are written in two places. The emit loop is now bounded by `C(n+r-1, r)` (or `C(n, r)`
  for `interaction_only`), computed multiplicatively so the intermediates stay exact, and
  overrunning it raises with the counts named. The same mutant now fails in milliseconds with
  *"the advance rule and the index cap have gone out of agreement"*. A hang is a worse failure than
  a wrong answer, and the bound is also a statement of what the enumeration is supposed to produce.
- **[bug fix]** **In the language, found while running this phase:** `bantu run --quiet` still
  printed a `[class] X extends Y` line, to **stdout**, for every class in every included file —
  thirteen lines for a script that includes `bkit`. `--quiet` exists to suppress exactly these
  informational lines, and `[class] Defined:` already honoured it. A program's library internals
  are not its caller's data, and for a `sua` handler or anything emitting JSON they were landing in
  the output stream. Now gated like its neighbour. The companion `WARNING: parent class not found`
  is **not** silenced — it goes to stderr instead, and says what the consequence is, because
  execution continues with no parent and the first symptom is "X.fit is not implemented" from a
  class that plainly implements `fit`.

## Phase K3 — `selection.b`

Four splitters, cross-validation and two parameter searches, 922 lines. Design:
[`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §4; decisions K18–K24.

- **[feature]** `train_test_split` (with a stratified option) and
  `train_test_split_indices`; `KFold`, `StratifiedKFold`, `GroupKFold`,
  `TimeSeriesSplit`; `cross_val_score`, `cross_validate`; `GridSearchCV`,
  `RandomizedSearchCV`; plus `param_grid`, `as_splitter`, `take_rows` and `splitter_check`.
- **[design]** **A splitter is not an estimator** (K20). `KFold` has nothing to fit and nothing to
  predict, so forcing it through the estimator protocol would mean five of seven methods raising on
  every splitter. They get their own three-method contract — `get_n_splits`, `split`, `partitions` —
  and their own `splitter_check`, in `selection.b` so later phases inherit one definition of it.
  `partitions()` is on the protocol rather than assumed by the checker because `TimeSeriesSplit`
  deliberately never tests the first rows: a checker that assumed coverage would exempt it by name,
  and the next splitter would be exempted by whoever added it.
- **[design]** **Splitters return index arrays, never data** (K19). A 5-fold split of a 1M × 100
  matrix copies nothing, and `cross_val_score` takes rows once per fold — but the deciding reason is
  that **the invariants become checkable**. "No group appears in two folds" is a statement about
  indices; given only `X_train` matrices you would have to search for rows, and `splitter_check`
  could not exist in the form it does.
- **[design]** **No `random_state` on any splitter** (K21). Reproducibility comes from seeding once
  with `nd_seed`, the ecosystem's single RNG authority ([C4]). A per-splitter seed would have to
  call `nd_seed` to take effect, clobbering the stream for everything downstream — a model drawing
  its weights after a grid search would get a stream chosen by the splitter. The consequence is a
  requirement that was needed anyway: **the searches materialise their splits once** and reuse them
  for every candidate, because re-splitting per candidate with a shuffled splitter compares
  candidates on different folds and makes the winner partly a draw of the RNG.
- **[design]** **A permutation is `nd_argsort` of random keys** (K18) — two kernel calls instead of
  `n` interpreter iterations with `n` RNG draws. The C-style `for` also stops silently at 100,000
  iterations, so a hand-written Fisher–Yates would be *wrong* above that size without saying so.
  Recorded with its caveat: `argsort` of distinct keys is uniform, and two equal `f64` keys break by
  index — about a 1-in-10,000 chance of any collision at n = 1,000,000, perturbing one adjacent pair.
- **[design]** **The fold-size rule is written down and stratification rotates it** (K22). The first
  `n mod k` folds get one extra row, which is scikit-learn's rule; a different one silently changes
  every score a user compares against a Python baseline. `StratifiedKFold` applies it per class and
  **rotates the starting fold between classes** — without that, every class puts its extra in fold 0
  and three classes make fold 0 three rows larger than the last. Each class is still within ±1
  either way, so a test of class ratios alone passes; the *folds* are what go wrong.
- **[design]** `train_test_split` returns a **named dict** (K23), not four positionals.
  scikit-learn's `X_train, X_test, y_train, y_test` interleaves the two variables, and swapping two
  gives a working program that trains on its test set. Bantu has no tuple unpacking at all, so the
  positional form would read as `$r[2]`/`$r[3]`. The indices come back too, so a caller splitting a
  third array the same way does not have to re-derive the split — which with a shuffled splitter
  would give a *different* one.
- **[bug fix]** **In `base.b`, found while designing this phase:** `set_params` accepted **any** key
  and added it to `params_`. A grid over a mistyped key — `with_men` for `with_mean` — therefore ran
  every candidate with identical settings, scored them identically, and reported a best
  configuration it had never tried (K24). It now refuses a key `get_params()` does not hold and
  names the ones it takes. Presence is tested with `keys()` rather than `== null`, because a
  parameter may legitimately *hold* null — `OrdinalEncoder`'s `unknown_value` does.
  `GridSearchCV` validates the whole grid before the first fit, so a typo costs a message instead of
  minutes of fitting. Regression test in `tests/bkit_base_test.b`, grown to **53 assertions**,
  including that a parameter whose value *is* null stays settable — the reason presence is tested
  with `keys()` and not with `== null`.
- **[test]** `tests/bkit_selection_test.b` — **117 assertions**, tiers 1–4. The gates: train and
  test never overlap in any fold of any splitter; `cross_val_score` leaves the estimator it was
  given unfitted and never shows it a row; the search's `best_score()` equals a hand-recomputed mean
  over the same folds to 1e-15, **and so does every other candidate's**; every training index
  precedes every test index in `TimeSeriesSplit`; each of four groups is tested in exactly one fold,
  re-checked at 50 rows with 7 random groups. Stress: a 50,000-row shuffled 5-fold split in **13 ms**
  with coverage and overlap verified across all 50,000 rows.
- **[test]** `tests/bkit_protocol_test.b` grown to **39 assertions**: `GridSearchCV` and
  `RandomizedSearchCV` join the estimator registry (they *are* estimators, `clone()` isolation
  included), and the **splitter** contract is checked there too, so the package-wide tier 3 covers
  both protocols and a reader asking "what conforms to what" has one file to open.
- **[test]** **Fourteen mutations, and four of them initially passed** — which is the entire case for
  running a battery rather than reading the test and nodding:
  * *re-splitting per candidate* was unfalsifiable against an **unshuffled** splitter, since two
    calls to `split()` return the same folds. The test now fits with `KFold(shuffle=true)` and
    reproduces the folds by re-seeding.
  * *sampling with replacement* in `RandomizedSearchCV` survived one lucky seed — drawing 4 of 5
    distinct happens about 19% of the time. The check now runs ten seeds, where replacement would
    be a 6-in-100-million coincidence.
  * *removing the shuffle* from `train_test_split` passed every assertion about sizes, disjointness,
    coverage and reproducibility, because all of those hold for an unshuffled split. The test now
    asserts the number of **distinct** test sets across seeds.
  * *removing the rare-class floor* from the stratified split passed, because at `test_size=0.5` a
    2-member class already rounds to 1 and the floor never fired. The test now exercises 0.2 and 0.9,
    the fractions where the floor and the cap actually do the work.
- **[perf]** `_complement` and `splitter_check` were passing `nd_put` two **Bantu lists** built by
  `nd_to_list`, where the kernel takes index arrays and a scalar directly: 29 ms against 1 ms for
  100,000 indices, best of five on an idle machine. That path runs once per fold per candidate of a
  grid search. The 50,000-row split went 17 ms → **13 ms**; the first reading after the change said
  32 ms, which was the rest of the suite running beside it — the figure here is from an idle
  machine, like every other number in this log.
- **[bug fix]** **Two of this file's own assertions were wrong, not the code.** A guessed optimum
  (`the best shift is 0`) held for a coarse grid and failed for a finer one — the true optimum on ten
  rows is wherever the per-fold train means sit relative to the test means. It is now the **argmax of
  a hand-recomputed table**, which is the property a search actually owes. And a 400-byte residue
  after 200 splits was read as a leak; it is exactly one 5-fold split of ten rows, still referenced
  by the loop variable. The test now runs 200 and 800 iterations and asserts the residue is **equal**,
  then drops the reference and asserts it reaches zero — both stronger than "did not grow".

## Phase K4 — `metrics.b`

Classification, probability, regression and ranking metrics, 701 lines. Design:
[`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §5; decisions K25–K30.

- **[feature]** classification: `confusion_matrix`, `accuracy_score`,
  `precision_recall_fscore_support`, `precision_score`, `recall_score`, `f1_score` (per class,
  `micro`, `macro`, `weighted`), `classification_report`, `classification_report_text`, `labels_of`.
- **[feature]** probability: `roc_curve`, `roc_auc_score`, `precision_recall_curve`,
  `average_precision_score`, `log_loss` (binary and multiclass), `brier_score_loss`.
- **[feature]** regression: `mean_squared_error`, `root_mean_squared_error`,
  `mean_absolute_error`, `r2_score`, `explained_variance_score`,
  `mean_absolute_percentage_error`.
- **[feature]** ranking: `ndcg_score` (with `k`), `mrr_score`, both over a single query or a batch.
- **[design]** **`metrics.b` depends on nothing but numba** — not even on `base.b`. Nothing here is
  an estimator, so the protocol has nothing to say about them and tier 3 does not apply. Same
  decision as [K7] and for the same reason: a user who wants `f1_score` should not import scalers,
  splitters and a gradient booster to get it. The corollary is that `base.b`'s `score()` does **not**
  delegate here — the dependency would run the wrong way.
- **[design]** **Every classification metric is a view of one confusion matrix** (K26). The payoff
  is not arithmetic saved, it is that the zero-division rule lives in **one place**: with four
  independent implementations a never-predicted class could be handled one way by `precision` and
  another by `f1`, and the macro average would disagree with the array it was averaging. The matrix
  is built with no loop over samples — encode, `true·k + pred`, `nd_bincount`, reshape — three
  kernel calls for any number of rows. **The orientation is contractual**: rows true, columns
  predicted, and the test asserts cell `[0][1]` rather than only the row sums, because transposing
  it silently swaps precision and recall.
- **[design]** **A zero-support class scores 0, not `NaN`** (K27). `NaN` propagates into the macro
  average, so one absent class would turn the whole model's score into `NaN` — and `NaN` is a
  perfectly good `f64` that nothing downstream objects to. Raising was the other option and is too
  strict: a class missing from one cross-validation fold is ordinary.
- **[design]** **The curves emit one point per *distinct* threshold** (K28). That is what tie
  handling means, and the property it buys is stated and tested: with scores `[0.8, 0.8, …]` a curve
  advancing one sample at a time traces a staircase through points no threshold can produce, and its
  area depends on the order the equal scores arrived in — **the AUC would change when the input was
  shuffled**. A test asserts the AUC is identical when two tied samples swap places.
- **[design]** **`roc_auc_score` is the trapezoid; `average_precision_score` is the step sum**
  (K28). Different numbers on the same data — 0.625 and 0.583 on the hand case — and scikit-learn
  uses exactly this pair. The trapezoid is optimistic on a curve that steps *down*, which a PR curve
  does. The test asserts both and asserts they differ, so neither can drift into the other's rule.
- **[design]** **`r2_score` raises on a constant target; MAPE clamps instead** (K30). The asymmetry
  is deliberate: a constant target breaks R² for *every* sample, while one zero among thousands of
  targets breaks one term of a mean. `base.b`'s `score()` already raised before this file existed,
  and one package should not disagree with itself about the same formula.
- **[design]** **`classification_report` returns a dict; the text is a separate function** (K29). A
  metric whose only output is a formatted string can only be tested by matching that string, and
  then a column-width change is a test failure — which trains whoever hits it to update the expected
  string rather than check the numbers.
- **[feature]** **C5 resolved: the metric moved, the delegation did not** (K25).
  `bkit.metrics.accuracy_score` is the home. `btorch.datasets.accuracy` keeps its implementation,
  marked deprecated, because btorch is **1.0.0 and gated on MNIST accuracy** while bkit is 0.x and
  changes every phase — delegating would let a bkit release break a btorch install, which is [E2]'s
  own blast-radius argument. They are not even the same function (btorch's takes logits), so a
  **differential test** asserts they agree on a hand case and on 200 random rows of 10 classes.
  That test, not a shared implementation, is what stops them drifting.
- **[test]** `tests/bkit_metrics_test.b` — **123 assertions**, tiers 1, 2 and 4. **Every reference
  value is derived independently of the implementation:** the 3-class confusion matrix written out
  cell by cell; the tie-handled AUC cross-checked against the **Mann–Whitney statistic** over the
  four positive/negative pairs with a tie counting ½, which is a wholly different route to 0.625;
  `r2_score` and `explained_variance_score` against scikit-learn's own documented example
  (0.9486081… and 0.9571734…); `log_loss` on a clipped certainty against −ln(1e-15); NDCG against a
  term-by-term DCG/IDCG computation. Stress: 200,000 rows over 10 classes in **49 ms**, with
  `trace/n` asserted equal to `accuracy_score` so the bincount encoding is verified at a size no
  hand case reaches, and 200,000 **tied** scores asserted to collapse to one threshold.
- **[test]** **Sixteen mutations, all sixteen caught** — a transposed matrix, `NaN` for zero
  division, precision and recall swapped, support from the column sum, a support-weighted "macro",
  a curve ignoring ties, each area rule swapped for the other, an unclipped `log_loss`, `r2`
  returning 0 on a constant target, a perturbed `r2` denominator, an unclamped MAPE, a linear NDCG
  gain, a shifted NDCG discount, a 0-based MRR rank, and a length mismatch left to broadcast.
- **[bug fix]** **Two of this file's own expected values were wrong, not the code.** The NDCG
  reference was remembered as 0.9481156 — which is the published figure for those relevances under
  the **linear** gain convention, a different metric with the same name; the exponential gain
  scikit-learn defaults to gives 0.9488107, confirmed term by term. And a line count said 6 where
  eight lines have seven separators.

## Phase K5 — `linear.b`

Seven estimators, 798 lines. Design:
[`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §6; decisions K31–K35.

- **[feature]** `LinearRegression`, `Ridge`, `ElasticNet`, `Lasso`, `LogisticRegression`
  (binary and multiclass), `SGDRegressor`, `SGDClassifier`. Each reports `coef_`, `intercept_`,
  `n_iter_` and `converged_`; the classifiers add `decision_function` and `predict_proba`.
- **[design]** **The Gram matrix is never formed, and the measurement is the argument** (K31). The
  roadmap asked for "`solve` for well-conditioned"; on a degree-9 polynomial design over 60 points
  the condition number of `X` is 2.6 × 10⁶ and of `XᵀX` is **6.9 × 10¹²**, and the normal equations
  came out **a million times** less accurate — 2.8 × 10⁻³ against 1.2 × 10⁻⁹, a 0.3% coefficient
  error with nothing in the output to show it. `lstsq` cost 41 ms against 7 ms on a 5000 × 60
  problem, once per fit. Not made conditional either: deciding "is this well-conditioned" needs the
  condition number, which costs an SVD — more than the `lstsq` it was avoiding.
- **[design]** **`Ridge` is least squares on an augmented system** (K32): stack `√α` rows under the
  design and zeros under the target. The Gram matrix is never formed, **the intercept is excluded by
  construction** rather than by remembering to, and it explains what the penalty does numerically —
  the added rows raise the smallest singular value to at least `√α`, so Ridge is *better*
  conditioned than the fit it regularises, which is why a closed form is safe here and not in K31.
- **[design]** **The iteration cap is audible, on stderr, and does not raise** (K33). Coordinate
  descent that stops at `max_iter` returns coefficients that are *wrong*, not approximate. So
  `converged_`/`n_iter_` are on the estimator **and** the cap warns through `eprint` — stderr, not
  stdout, because a diagnostic a pipeline's output can swallow is one nobody reads. Raising was
  rejected: hitting `max_iter` on hard data is normal, and an exception mid-cross-validation reports
  nothing at all. A flag alone was rejected too — nobody checks a flag they do not know exists.
- **[design]** **`LogisticRegression` is binary IRLS with multiclass one-vs-rest** (K34), and what
  OvR costs is stated precisely: not *accuracy* — `argmax` over `k` fits agrees with a softmax fit
  on the great majority of points — but **calibration**, since the `k` sigmoids do not sum to 1 and
  `predict_proba` normalises them. The L2 penalty is not optional: on separable data the unpenalised
  likelihood is maximised at infinite coefficients, so a test drives `C = 1e6` on perfectly
  separable clouds and asserts the coefficients stay finite.
- **[design]** **`SGD*` is mini-batch, and that is a different optimiser from scikit-learn's**
  (K35). True per-sample SGD is `n` interpreter iterations an epoch at ~1 µs a step. The honest
  consequence is stated — the optimisation path differs, so the coefficients differ — and what is
  asserted instead is the property that matters: `SGDRegressor` reaches `LinearRegression`'s
  closed-form coefficients to **8.8 × 10⁻⁹**. An optimiser is correct when it finds what the closed
  form already knows.
- **[bug fix]** **`Lasso` was applying no L1 penalty at all, and reporting a clean convergence.**
  `_Lasso.init` replaced `params_` with a dict that omitted `l1_ratio`, so `fit` read **null** — and
  in Bantu `alpha * null` is **0**, silently. Lasso therefore ran as pure L2 and produced **zero**
  sparsity where `ElasticNet(α, 1.0)` zeroed 8 of 10 coefficients. Fixed by reading the ratio
  through an overridable `_rho()`, **and** by validating that `alpha` and `l1_ratio` are numbers, so
  the whole class of "missing key plus null-as-zero arithmetic" becomes an error with a message
  instead of a plausible wrong answer. The test pins the equivalence `Lasso ≡ ElasticNet(α, 1)` to
  1e-14 so it cannot come back.
- **[perf]** **`SGDRegressor` now centres `X` and `y`** and recovers the intercept afterwards, like
  `ElasticNet`. Writing the "intercept is not penalised" test found why it must: learning the
  intercept by descent starts it at 0 and makes it travel to `mean(y)`, while the step decays as
  `1/(1 + η₀·α·t)` — a strong penalty throttles exactly the parameter with furthest to go. Measured
  at `α = 5` on a target centred at 50, the intercept reached **37.1** after 600 epochs and was
  still climbing; centred, it lands at 49.979 against a mean of 49.978.
- **[bug fix]** **The SGD step size was coupled to the penalty, and it throttled convergence**
  (K36). The schedule was `η₀ / (1 + η₀·α·t)`, which is broken at *both* ends. At `α = 2` on a
  90/10 classification the intercept read −0.754 after 400 epochs, **−0.938 after 4,000 and −1.046
  after 20,000** — still moving, never reporting convergence — against the **−2.069** that IRLS
  gives for the same objective. The optimiser was not slow; it was governed by the one parameter
  that has nothing to do with step length. At `α = 0` it never decayed at all. Centring `X` and `y`
  hid this for the regressor's *intercept* by computing it in closed form, but the coefficients and
  the whole of `SGDClassifier` were still throttled.

  `learning_rate` is now explicit — `"invscaling"` (default, `η₀/(1+t)^power_t`), `"constant"`,
  `"optimal"` — and the default depends only on `t`. The same `α = 2` fit reaches **−2.031 in 400
  epochs**. `"optimal"` is the old rule, kept rather than deleted because it is correct for a
  strongly convex objective and is scikit-learn's name for it; it now requires `α > 0`.
- **[design]** **`invscaling` over `constant` was settled by measurement, not taste.** Noiseless
  target: constant 8.4e-9 at 175 epochs, invscaling 6.1e-4 at 400 but **9.7e-11 at 2,000** — slower
  early, *not* capped. Noisy target (σ = 0.5): constant 7.8e-3, invscaling **2.1e-3**, nearly four
  times closer, because the decay is what lets the iterate settle instead of bouncing around the
  optimum. Real targets are noisy. The usual robustness argument for decay was also tested and
  **does not hold here** — neither schedule diverged at `η₀ = 5` — so it is not claimed.
- **[test]** `tests/bkit_linear_test.b` — **135 assertions**, tiers 1–4. Differential against closed
  forms throughout: exact coefficient recovery on noiseless data, Ridge's augmented form against the
  textbook `(XᵀX + αP)` solve to 1e-9, and the K31 gate asserting **both** that `lstsq` stays under
  1e-6 *and* that the Gram route exceeds 1e-4 on the same data, so the decision is re-derived on
  every run. Plus a cross-module check that `base.b`'s `score()` and `metrics.b`'s `r2_score` — two
  independent implementations, since `base.b` deliberately does not delegate — agree to 1e-14.
  Stress: 20,000 × 20 in 31 ms (LinearRegression), 30 ms (Ridge), 28 ms (Lasso) and 356 ms
  (LogisticRegression, 11 IRLS iterations).
- **[test]** **Twenty-three mutations, four of which initially passed** — and all three were properties
  asserted in *shape* but not in *substance*:
  * a **hard** threshold instead of a soft one kept the sparsity and lost the shrinkage, so every
    assertion passed. The test now compares the surviving coefficients against least squares **on
    the support Lasso selected** — L1 shrinks, it does not merely select.
  * `ElasticNet` returning `mean(y)` as the intercept instead of `mean(y) − x̄·b` passed, because
    nothing asserted the intercept against a known value. It now checks a target shifted by 100.
  * penalising SGD's intercept passed, because `maxabs(coef)` says nothing about it. Asserting it
    needed the **mechanism, not a metric**: with 90/10 classes the bug *raises* accuracy from 90.3%
    to 96.7%, since the model then predicts the minority class at roughly its true rate instead of
    never.
  * hardcoding `power_t` passed, because the two fits being compared drew **different mini-batch
    shuffles** from the global RNG — the assertion was measuring RNG variation, not the parameter.
    It now re-seeds before each fit, with a companion assertion that the same seed and schedule
    give bit-identical coefficients, which is what makes the comparison mean anything.
- **[test]** `tests/bkit_protocol_test.b` grown to **49 assertions**: the registry carries the seven
  real estimators and a `GridSearchCV` over `Ridge`, so the contract is checked against models with
  a right answer of their own. The `ConstRegressor` double stays, with a new job — as the simplest
  conforming estimator, it tells a fault in the *check* apart from a fault in a model's arithmetic.

---

## Phase K6 — `Pipeline` + `ColumnTransformer`

`bkit/compose.b`, 512 lines. `Pipeline` already shipped in K1; this phase adds
`ColumnTransformer` and settles the 50-stage Pipeline stress K1 deferred.

### Added

- **[feature]** **`ColumnTransformer([[name, estimator, columns]], remainder)`** —
  different preprocessing per column, concatenated into one matrix. Columns are
  integer indices, arctic column **names**, or a mix; `remainder` is `"drop"`
  (default) or `"passthrough"`.
- **[feature]** **`output_ranges()`** returns `[name, start, stop)` per spec plus
  the remainder, and **`n_features_out()`** the total. Not decoration: a
  40-column one-hot block is otherwise unattributable, and *"which input
  produced feature 37"* is the first question anyone asks of a fitted
  composition. Both require a fit, because the widths are **learned** and there
  is no honest answer before one ([K41]).
- **[feature]** **`"<name>__<param>"`** in `get_params`/`set_params`, so
  `GridSearchCV` can tune inside a composition — the same addressing `Pipeline`
  uses, with the same refusal of an unknown key ([K24]): a search that silently
  ignored one would report a best score for a configuration it never tried.
- **[feature]** `get_transformer(name)`, which names what it *does* have when it
  cannot find what was asked for.

### Design

- **[design]** **It is not in `base.b`** ([K37]). `ColumnTransformer` is the only
  part of bkit that knows `arctic` exists, and `base.b` is what `btext` imports
  for the contract alone — importing the estimator protocol must not drag a
  dataframe package behind it. Composition splits by **dependency**, not by
  subject matter.
- **[design]** **`compose.b` does not `include` arctic.** It duck-types: a frame
  is an instance carrying `names`, `cols` and `ncols`, and reading an undefined
  field on an instance yields null rather than raising — the mechanism btorch's
  `is_dataset` uses. So `arctic` is an **optional** dependency in
  `package.json`; bkit works fully without it and only the by-name path needs it.
  *Rejected:* a marker field added to arctic's `DataFrame`. It is the cleaner
  test, but this is the ecosystem's only consumer, and asking another package to
  carry a flag for one consumer inverts the dependency this decision is about.
- **[design]** **Names and indices resolve to integer positions against one
  materialised matrix** before any transformer runs. So there is exactly one code
  path after resolution and the frame case cannot drift from the array case — and
  a frame is converted **once**, not once per spec.
- **[design]** **Blocks concatenate in spec order, not column order** ([K38]). A
  caller can predict spec order; they cannot predict column order, because a
  `OneHotEncoder` on one input emits an arbitrary number of outputs.
- **[design]** **`fit` delegates to `fit_transform`**, not the reverse ([K41]).
  Fitting already computes every block, so the base class's default would do all
  the work twice and let a stateful transformer see the data twice per fit.

### Fixed before it shipped

- **[design]** **A reordered frame is refused at transform** ([K40]). Names
  resolve to positions *at fit time*, so a frame whose columns were reordered in
  between would transform the wrong data — at the right shape, with plausible
  numbers. `transform` therefore compares the fitted column **names**, not just
  the count. Same reasoning for a block whose width changes between fit and
  transform: it would shift every later block's meaning, so it is reported with
  both widths and the offending spec's name.
- **[design]** **The same column twice in one spec is refused** ([K39]) — it
  would transform the column twice and silently widen that block by one. Across
  *different* specs it is legal and useful (a column both scaled and binarised),
  which is why the check is per spec. `remainder` is the complement of the
  union, emitted in **ascending index order** so the passthrough block carries
  X's own order rather than a dict's.

### Gates

- **[test]** `tests/bkit_compose_test.b` — tiers 1, 2 and 4. The central gate is
  **exactness**: the composition is built twice, once through
  `ColumnTransformer` and once by slicing and concatenating by hand, and
  required to agree to 1e-12 with the same column order. A composition that is
  merely plausible — right shape, reasonable numbers — is the failure worth
  building against, because a block in the wrong place produces a model that
  trains fine and predicts from the wrong features.
- **[test]** The **no-refit-leak** assertion: a `ColumnTransformer` fitted on one
  matrix and applied to another with a different mean must *not* recentre it.
  The classic silent leak, asserted directly rather than assumed.
- **[test]** **50-stage Pipeline** (deferred here from K1). Standardising an
  already-standardised matrix is idempotent, so after fifty passes the output
  must still be exactly centred and unit-variance — which also proves no stage
  was skipped — with `set_params` reaching the fiftieth step by name.
- **[test]** **20 specs over `[5000, 30]`** with a passthrough tail, asserting
  the tail is X's own columns untouched and that `output_ranges()` places the
  twentieth block and the remainder correctly.
- **[test]** `tests/bkit_protocol_test.b` grown to **38 registry entries** with
  three `ColumnTransformer` modes. The protocol does not know it composes, which
  is the point of putting it there.

---

## Phase K7 — `tree.b` and the `tree_` native family

The first native work in this package. Five kernels plus five accessors in
`bantu-src/compiler/src/tree_native.hpp`, and `bkit/tree.b` on top.

### Added

- **[feature]** **`tree_bin`** — bins from the **sorted distinct** values, at
  most 256, with `NaN` getting a dedicated bin (the highest). A 7-distinct-value
  integer column gets 7 bins, not 256 mostly-empty ones; a constant column gets
  exactly 1. Quantiles of the raw array would put several edges between the same
  pair of values and leave empty bins that every later scan still walks.
- **[feature]** **`tree_hist`** — the hot loop: one byte load and three float
  adds per (sample, feature). Output `[features, bins, 3]` holding
  `(Σg, Σh, count)`.
- **[feature]** **`tree_best_split`** — a running prefix per feature, scanned
  **twice** so the `NaN` direction is learned ([K44]).
- **[feature]** **`tree_partition`** — a stable index partition; `bin = -1` is
  the missing-vs-present split.
- **[feature]** **`tree_predict`** — traversal over a `[n_nodes, 7]` array with
  **raw-value thresholds**, so a fitted tree is one matrix and prediction needs
  no bin table at all ([K46]).
- **[feature]** `DecisionTreeRegressor` and `DecisionTreeClassifier`, and
  `tree_` registered in `kNativeFamilies` so an unbound `tree_*` self-diagnoses
  as a stale binary rather than a bare `Undefined variable`.

### Design

- **[design]** **One criterion serves both estimators** ([K42]). Both set
  `g = −y`, `h = 1` and use the same regularised gain K8's booster will. For
  regression that **is** variance reduction (scikit-learn's `squared_error`
  times ½, leaf = the mean). For binary classification it is **proportional to
  Gini decrease** — `Σ n_m·Gini_m decrease = 4 × gain` — so the argmax is
  identical to `criterion="gini"`, and the leaf is the positive-class
  proportion, i.e. the probability. The derivation is in the file header; the
  test computes a Gini table from counts and asserts both the cut and the
  factor 4.0.
- **[design]** **The kernels live in numba's translation unit**, with their own
  file, prefix and registration function. Crossing the deliberately narrow
  `ndarray_api.hpp` wall would mean exporting X as a flat `vector<double>` —
  **800 MB of copy for 1M × 100**, to feed kernels whose purpose is to replace
  those doubles with one byte per cell. Sharing the TU also gets `-O3
  -ftree-vectorize`, which the histogram loop is the reason for.
- **[design]** **The `NaN` direction is learned** ([K44]), not fixed. The `NaN`
  bin is the highest index, so a plain prefix scan would always leave it in the
  right child — and `tree_partition` was first written defaulting it *left*, so
  the partition would have sent missing rows the opposite way from the scan that
  chose the split. Found by writing the design comment, before any of it ran.
- **[design]** **Multiclass is one-vs-rest**, which is a real difference from
  scikit-learn's single K-way tree, and is documented as one rather than
  claimed as a match ([K43]). True multiclass Gini needs the gain summed over K
  histograms *before* the argmax — a `tree_best_split` taking a list, recorded
  as a K8 item.

### Fixed

- **[bug fix]** **The bin assignment was off by one, and the gain was still
  right** ([K48]). `upper_bound` pushed a value sitting exactly on its own edge
  one bin right: 8 distinct values binned as `[1,2,3,4,5,6,7,7]` instead of
  `[0..7]`, bin 0 empty and the top two collapsed. The *gain* was correct —
  the same row partition was reachable one bin over — so the brute-force
  reference agreed, the `4 × gain` ratio held and `tree_hist` matched its own
  reference. Only the independently computed **bin index** disagreed, and that
  index is what the threshold lookup uses, so predictions were one row wide.
  `lower_bound` is the correct search for a "values ≤ edges[b]" contract.
- **[design]** **The hessian guard skips before the division** ([K45]). A
  saturated logistic gives `h → 0`; the tempting reasoning is that a resulting
  `NaN` gain loses every comparison and is therefore safe. The real risk is the
  other branch: `G²/0` with `G ≠ 0` is `+inf`, which **wins** every comparison
  and would pick a split on a child with no weight in it, with maximum
  confidence. Written `!(H + λ > 0.0)` so a `NaN` total is caught too.

- **[perf]** **Histogram subtraction**, the single largest optimisation in the
  algorithm: a child's histogram is its parent's minus its sibling's, so the
  grower builds the **smaller** child from the data and subtracts for the
  larger. Roughly halves the histogram work per level. It was designed as a K8
  item and moved here because the grower is *shared* — K8 adds a boosting loop
  over it, so this is work K8 neither repeats nor has to re-gate.
- **[test]** **The gate I wrote for it in the design was false, and the design
  said so before the code ran.** §8.6's first draft asserted a subtracted
  histogram would be **bit-identical** to one built directly. `tree_hist`
  accumulates in index order, so the parent sums rows `0..n−1` while the sibling
  sums a subsequence, and `sum(A ∪ B) − sum(A) = sum(B)` does not hold exactly
  in floating point. The gate is now per **channel**: the **count** channel must
  be bit-identical via `nd_tobytes` (counts are integers held in doubles, all
  exactly representable, so any difference is a bug and not rounding), while the
  gradient and hessian channels must agree to `< 1e-12` **and the worst observed
  difference is printed**, so a drift from 1e-16 to 1e-9 shows up as a number
  rather than as a still-passing assertion. Both differences are currently
  exactly 0, which is a property of a seven-row matrix and not evidence the
  identity holds. Plus the property the grower actually depends on and which
  neither channel assertion implies: both histograms must choose an
  **identical split**. (K54.)
- **[bug fix] The kernel guarded the gain; the caller divided by zero.** [K45] is
  the record of `tree_best_split` refusing a child with `!(H + λ > 0)`, because
  `G²/0` with `G ≠ 0` is `+inf` and **wins** every comparison. `_leafValue`
  computes `−G/(H + λ)` from the **same two quantities** and had no guard at all
  — and a scalar `/0` *raises* in Bantu, so a node whose hessians sum to zero
  threw `Division by zero` out of the middle of `_grow` with no node, no tree and
  no indication of which node. Not reachable from K7's estimators (both set
  `h = 1`, so `H = n ≥ 1`); **reachable from K8's booster**, where logistic
  `h = p(1−p)` underflows to 0 across a saturated node and `reg_lambda` defaults
  to 0. Fixed in the *grower*, because the grower is shared and the defect is the
  asymmetry between a kernel that guards and a caller that does not. **Zero is
  the right value, not a fallback**: at `H + λ = 0` the second-order
  approximation has no curvature and its minimiser is unbounded, which is an
  artefact of the approximation — XGBoost's `CalcWeight` returns 0 here and
  LightGBM does the same. Written `!($d > 0.0)` so a negative or `NaN` total is
  caught too. (K55.)
- **[test]** The mutation was run: removing that guard turns the section **red
  with 4 failures** instead of aborting the file. The gate also answers [K52]'s
  open question directly — a grower that can find no split returns a
  **single-leaf `[1,7]` tree** with value 0, and the same `g`/`h` with
  `reg_lambda = 1` grow a real tree, so the guard is about `H + λ` and not about
  refusing the data. Hessians that *cancel* to exactly zero are covered
  separately, since that is the path a negative-hessian loss reaches.
- **[test] A throw now names its section.** [K52]: two `tree_` mutations were
  "caught by aborting", which counts as caught and is still worse than a clean
  red — the battery learned nothing about which assertion fired and every later
  section went unreported. Each of `bkit_tree_test.b`'s **33 sections** is
  wrapped in its own `try`, and a throw prints
  `FAIL [section aborted] <section>` plus the message, as one failure, with the
  remaining sections still running. Cheap only because a top-level `try` in
  Bantu **does not open a new scope for variables** (verified, not assumed), so
  the file's straight-line flow is unchanged; converting 132 assertions to
  closure-taking `safe_ok` was rejected, because Bantu closures capture by
  reference. **A `def` inside a `try` *is* scoped to it**, though — four
  reference helpers vanished and failed as `Undefined variable` from a different
  block, caught on the first run by the mechanism being added, and all four are
  now hoisted. (K56, language trap 33.)

### Gates

- **[test]** `tests/bkit_tree_test.b` — tiers 1, 2 and 4. Every kernel's
  reference is computed **in Bantu from the bins the kernel itself produced**,
  never by calling the kernel a second way. `tree_hist` is required to be
  **bit-identical** to a pure-Bantu triple loop, not merely close.
- **[test]** The hessian saturation case is driven deliberately: every hessian
  zero with `λ = 0` must find no split and report gain `0`; the *same* histogram
  with `λ = 1` must split normally, which proves the guard is about `H + λ` and
  not about refusing the data.
- **[test]** `tree_predict` refuses a malformed tree instead of walking off it —
  wrong layout, a feature X does not have, a child index outside the tree, a
  self-child, and a two-node **cycle**, which raises rather than hanging. The
  four-minute hang in K2 is the precedent for not trusting a loop to terminate
  because its data "should" be acyclic.
- **[test]** **`tree_bin_bytes` asserts K1's whole justification directly**:
  200000×50 binned is exactly **10,000,000 bytes**, not 80,000,000.
- **[test]** A tree draws no randomness, so the suite asserts two fits are
  bit-identical **without** reseeding, not just with.
- **[test]** `tests/bkit_protocol_test.b` grown to **42 registry entries** —
  the first estimators backed by native kernels, so the protocol is also
  checking that a `tree_*` handle survives clone/get_params/set_params without
  the contract knowing a handle exists.

---

## Phase K8 — `ensemble.b`, gradient boosting

- **[feature]** `GradientBoostingRegressor` and `GradientBoostingClassifier`,
  over **four objectives**: `squared_error`, `logistic`, `softmax` (K trees per
  round, normalised jointly) and `poisson`. Shrinkage, row subsampling
  (`subsample`), column subsampling (`colsample`), early stopping on a held-out
  fold, `staged_predict`, and gain / split-count feature importances.
- **[design] It adds NO kernels, and that was the point of §8.5.** K7's five
  `tree_` kernels are sufficient, checked feature by feature: histogram
  subtraction is one `nd_subtract` per node; row subsampling is an index array
  `tree_hist` already accepts; column subsampling zeroes the unselected
  features' rows in the histogram the *scan* sees, so a zeroed feature has
  `G = H = n = 0` and fails both `min_data` and the hessian guard — two
  independent reasons, neither a special case in C++. The new work is the
  boosting *loop*, and the per-element work stayed in C++.
- **[design] ONE grower, exposed rather than copied** ([§8.6]). Every tree is
  grown by `tree.TreeGrower`, which *is* `_TreeBase._grow` unchanged. The gate
  is an identity, not a similarity: **one round at `learning_rate = 1.0` is
  bit-identical to `DecisionTreeRegressor` fitted to `y − ȳ`**, because
  `squared_error` sets `F0 = ȳ` and `g = F0 − y = −(y − ȳ)`, `h = 1`, which is
  exactly what the tree computes. That ties everything K7 already tests
  (binning, the scan, the `NaN` direction, the threshold lookup) to gates that
  have been broken twelve ways, and leaves this file testing what is new.
- **[design] Parameters arrive as a DICT**, a deliberate break with the rest of
  bkit's positional constructors. A booster has fourteen; a fourteen-slot
  positional constructor is where transposing two arguments is silent and
  unreadable at the call site, and `get_params`/`set_params` have always spoken
  dicts. **An unknown key raises** ([K24]).
- **[design]** Early stopping **splits the validation fold before binning**
  ([§8.7]), so bin edges cannot be chosen using data the model is scored on —
  a quieter leak than training on it, because it inflates the stopping round
  rather than the score. Asserted structurally, not by eye: a 24-row single
  feature bins to 24 bins, and the model trained with a 25% fold reports 18.
- **[bug fix] The hessian clamp was harmful and is gone** (K58). `max(h, 1e-16)`
  was prescribed by the design doc and shipped for about an hour. Measured: at
  `λ = 0` it turns a correctly refused split into **leaves of ±5e15**, because
  lifting `h` makes `H + λ` clear both [K45]'s and [K55]'s guards by a hair. It
  was invisible at the defaults, which is the worst place for a hazard to hide.
  Only *invalid* hessians are now corrected — negative and `NaN`, both to 0 —
  and a genuine zero is passed through to the guards. `np.maximum` propagates
  `NaN` rather than dropping it like IEEE `fmax`, so that case needs its own
  `where()`; asserted, not assumed.
- **[bug fix] `get_params()` returned the live dict**, so every bkit estimator
  was writable through a read accessor (K59): `$p = $m.get_params();
  $p.with_mean = false;` reconfigured a **fitted** model and left `fitted_`
  true, and `$p.with_men = true` added a parameter — [K24]'s bug reachable
  through the accessor beside the check for it. It returns a copy now. How deep
  that copy goes was **measured**, because Bantu is asymmetric: list values come
  out independent, nested dicts still alias (language trap 35).
- **[feature]** `feature_importances_("gain" | "split")` on the boosters **and**
  on K7's trees. The gain is recorded as a grower side output, not an eighth
  node column: a node is 7 doubles and `tree_predict` strides by 7 in C++, so an
  eighth would be a native change *and* a format break, to carry a number
  prediction never reads (K57). Folded in per tree, because `_grow` overwrites
  its side outputs — read at the end, a K-class model would report only its last
  tree.

### Gates

- **[test]** `tests/bkit_ensemble_test.b` — **112 assertions**, tiers 1, 2 and 4,
  every section wrapped in its own `try` so a throw is attributed (K56).
- **[test] The first run passed 82 of 82, and 11 of the first 17 mutations
  survived it** (K60). The five causes are written up individually, because they
  repeat: a gate proving a *disjunction* (either subsample **or** colsample being
  drawn satisfied it); an inequality true of anything in range
  (`best_round <= n_rounds` holds for a `best_round` that kept the **worst**
  round); an output **recomputed on the read path** (`predict_proba` recomputes
  the softmax, hiding a wrong training gradient); a quantity that only changes
  the **rate** (dropping the hessian to 1 is gradient descent, which still
  converges); and a **branch no test entered** (nothing early-stopped a
  classifier, so a flipped log-loss sign was unreachable).
- **[test]** The replacements pin numbers rather than directions: the hessian is
  checked against **hand-derived leaf values** (a depth-1 logistic tree on
  `[0,0,0,0,1,1,1,1]` has `F0 = 0`, `p = 0.5`, `h = 0.25`, so its leaves are
  exactly **−2 and +2**; with `h = 1` they would be ∓0.5), and softmax by the
  fact that `F0 = 0` makes `p_k = 1/K` **exactly** — a value a per-column
  sigmoid cannot produce for K ≠ 2. Final: **19 mutations, 18 caught, 1
  equivalent**, and the equivalent one led to K59.
- **[test]** The early-stopping fixture was replaced with one that improves,
  stalls and improves again, **and the test asserts that property of the
  fixture**, so it fails loudly if it stops exercising the patience reset.
- **[test]** `tests/bkit_protocol_test.b` grown to **47 registry entries** — the
  first estimators built from a parameter *dict*, so the protocol also checks
  that construction style against `protocol_check`'s round-trip.
- **[test]** `tests/bkit_tree_test.b` grown to **156**: `TreeGrower` is asserted
  bit-identical to `DecisionTreeRegressor` on the same `g`/`h`, the column mask
  is asserted to confine every split to the allowed features *and* to restore
  the unmasked tree bit-for-bit when cleared, and a row subsample over a
  constant target must grow a single leaf.

### The `tree_` kernel battery, all twelve (K62)

- **[test]** [K53] recorded three mutations before the battery was interrupted;
  re-run in full against the restored kernel and the 156-assertion suite,
  **10 of 12 were caught** — and T2/T3, which could previously only be recorded
  as *"caught by aborting"*, now report `PASS: 121 FAIL: 35` and
  `PASS: 123 FAIL: 33` with the throwing section named ([K56] working).
- **[test] T4 found a guard hidden behind a guard.** `tree_best_split` checks
  the hessian twice — once per **feature** on the parent total, once per
  **candidate cut** on `H_L`/`H_R` — and removing the second left all 156
  assertions green. The only fixture that drove hessians to zero drove *all* of
  them to zero, so the parent total was zero, the first guard skipped the whole
  feature, and the second was unreachable. **A fixture that trips the outer
  guard cannot exercise the inner one**, and the suite had read as though it
  tested "the hessian guard" when it tested one of two. The new gate keeps the
  parent healthy (`h = 1` on three rows) and starves one child (`h = 0` on
  four), so a cut with `H_R = 0` and `G_R = 2` would score `+inf` and win —
  [K45]'s failure mode reached by the path [K45]'s own test could not take.
- **[test] T5 found a tie nobody had made.** Changing the scan's
  `gain > bestGain` to `>=` moves the winner from the first maximal cut to the
  last, and nothing in 156 assertions produced two equal gains. Not cosmetic:
  duplicate and perfectly correlated columns are ordinary, and which one a tree
  splits on decides what `feature_importances_` reports and whether two fits
  agree on their *structure* and not only their predictions. The gate uses two
  identical columns and **asserts the tie is real** — the two features' best
  gains compared bit for bit — before asserting the lower index wins; without
  that first half the second proves nothing.
- **[test]** `tests/bkit_tree_test.b` 156 → **166 assertions**.

### Random forests (K63)

- **[feature]** `RandomForestRegressor` and `RandomForestClassifier`, over the
  same `tree.TreeGrower`. Bootstrap sampling, per-node feature sampling, and
  averaging **in probability space** — a classifier averages `predict_proba` and
  then takes the argmax, because a majority vote over hard labels discards every
  tree's confidence and is a different, worse estimator.
- **[bug fix] Feature sampling must be per NODE, not per tree** — the first
  draft reused the booster's `set_features()` hook, which draws once per tree.
  That is a random **subspace** ensemble: with 6 features and `k = 2`, a tree
  never sees the one informative feature with probability 2/3, so two thirds of
  the forest fits noise. Measured **R² 0.66 where it should be 0.995**, and a
  held-out MSE *worse than a single deep tree* — inverting the one claim a
  forest exists to make. `set_features_per_split(k)` redraws the mask at every
  node; the mask is three native calls and no Bantu loop
  (`rank(uniform(f)) < k`, [K18]'s construction).
- **[bug fix] `max_features` defaults differ BY TASK**, as scikit-learn's do:
  every feature for a regressor, `sqrt(f)` for a classifier. Using `"sqrt"` for
  both is exactly the configuration measured above.
- **[test] The gate that caught both was the ACCURACY gate, not the structural
  one.** The structural assertion — *"with `max_features = 1` no tree references
  more than one split feature"* — passed, because the implementation was
  per-tree and the assertion described per-tree behaviour; a test written from
  the implementation agrees with the implementation. What failed was `R² > 0.9`
  and *"the forest generalises better than one deep tree"*, both statements
  about what the estimator is **for**. The structural assertion is now inverted
  so it distinguishes the two designs instead of restating one.
- **[test]** §8.8's sharp reproducibility gate: **fitting 20 trees reproduces
  the first 10 exactly**, which rules out a per-tree seed derived from the tree
  count — the natural wrong implementation, and one that looks reproducible
  until `n_estimators` changes. Paired with an assertion that tree 10 differs
  from tree 0, so the first is not vacuous.
- **[test]** With `bootstrap: false` and every feature available a forest draws
  **no randomness at all**, so its trees must be bit-identical to one another —
  the cleanest available proof that the two switches are the only source of
  variation, and it needs no seeding to hold. Turning on either switch alone
  must then make them diverge.
- **[perf]** Out-of-bag coverage is counted with `np.bincount`, one O(n) native
  call per tree. The obvious construction — compare `arange(n)` against the
  sample broadcast the other way — builds an n×n boolean **per tree**: 10¹⁰
  cells for 10,000 rows and 100 trees. Caught by reading the code for cost
  before it was ever run.
- **[test] An average is only checkable by reproducing the average** (K64). The
  forest battery's two survivors were one defect in two costumes: averaging over
  `n − 1` trees (a *uniform scale error*, which `R² > 0.9` absorbs and which the
  classifier's row normalisation **cancels exactly**), and averaging thresholded
  0/1 labels instead of probabilities — a majority vote, the one thing §8.8
  names as wrong, which still classifies easy data perfectly and still produces
  rows summing to 1. The suite had an assertion for every property a vote
  *preserves* and none for the property it destroys. **Normalisation is an
  information-destroying step, and every assertion downstream of one is blind to
  whatever it cancels.** Both are now gated by reconstructing the average from
  the public node arrays — `Σ tree_predict(nodes(t,k), X) / n_trees` — and
  demanding **bit equality**, which no tolerance or accuracy bound can
  substitute for.
- **[test]** `tests/bkit_ensemble_test.b` 112 → **156 assertions**.

### ExtraTrees — one optional kernel argument (K65)

- **[feature]** `ExtraTreesRegressor` and `ExtraTreesClassifier`: the forest with
  one switch flipped, so each node draws **one candidate cut per feature**
  instead of scanning every bin. `bootstrap` defaults to **false**, matching
  Geurts et al. — the randomness is already in the thresholds, so resampling the
  rows as well mostly removes training data.
- **[feature] `tree_best_split` takes an optional `cuts` vector**, one bin index
  per feature; when present, feature `f` considers only `cuts[f]`. One line
  inside the existing loop. **This supersedes [K61]**, which chose a virtual
  `_chooseSplit` override — and whose stated reason for rejecting a kernel
  argument was itself wrong: *"the gain formula would exist in two places"*
  confuses two **call sites** with two **copies**, since two functions in one
  file can share one inline helper. The surviving objection (a second entry
  point duplicates the *validation*, which is where [K44] and [K48] both lived)
  is answered by not adding an entry point at all.
- **[design]** The argument wins on every axis [K61] argued over: one loop means
  one formula; one entry point means one set of validations; the scan stays
  **native**, where the override would have paid `O(max_features)` Bantu
  dispatches per node *and* put the regularised gain in a second **language**,
  free to drift silently. The `NaN` double pass, the guards, the tie-break and
  the 10-slot return are inherited — which matters most here, because a random
  cut is far likelier than a scanned one to leave a child empty or weightless,
  moving [K45]'s and [K55]'s guards onto the hot path.
- **[design] The draw stays in Bantu**, which is a testing decision as much as a
  [C4] one: no RNG in a kernel keeps the forest reproducible from `nd_seed`
  alone, and keeps the kernel **deterministic given its argument**, so a test
  hands it a known vector and asserts the exact split. A kernel drawing its own
  cuts could only be checked statistically.
- **[design] It never clamps.** An index outside `0 .. vbins−2`, or a fractional
  one, raises. Rounding into range would turn an off-by-one in the drawing
  expression into a working forest with a silently biased cut distribution —
  [K48]'s failure mode. The grower therefore computes each feature's value-bin
  count **once per tree** and emits `−1` where there are fewer than two, which
  the scan already treats as "skip".
- **[test]** The gate that ties the two paths together: **forcing each feature
  to the cut the full scan chose reproduces the full scan's 10-slot answer bit
  for bit.** Alongside it, a forced cut's gain is checked against the formula
  recomputed from the histogram's own `cumsum` — an independent route in
  [K48]'s sense, through the histogram rather than through the kernel.
- **[test]** Two gaps the battery found, both invisible beforehand: nothing
  asserted the cuts **vary within one tree** (a per-tree draw is still
  reproducible, still differs between seeds, and still differs from the scanned
  tree — it just cannot put two thresholds on one feature; measured 5), and no
  random-cut fixture contained **NaN**, so counting the NaN bin into the
  value-bin total was equivalent on every existing matrix. 25 seeded trees over
  a NaN-bearing matrix now have to grow without a single out-of-range draw.
- **[test]** `tests/bkit_tree_test.b` 166 → **188**,
  `tests/bkit_ensemble_test.b` 156 → **175**,
  `tests/bkit_protocol_test.b` 51 → **55 registry entries**.

### Permutation importance (K66)

- **[feature]** `selection.permutation_importance(est, X, y, n_repeats?,
  scorer?)` — how much a **fitted** model relies on each feature, measured by
  shuffling that column and watching the score fall. It lives beside
  `cross_val_score` rather than inside `ensemble.b` because it needs `score()`
  and nothing else, so it works on a pipeline, a linear model and a forest
  alike. Returns the per-feature mean and standard deviation over repeats, the
  raw drops, and the baseline.
- **[design] It does not refit**, and that is the definition rather than an
  optimisation: refitting on a shuffled column measures what the model *class*
  can do without the feature, while permuting measures what *this fitted model*
  depends on. An **unfitted estimator is refused** rather than fitted for the
  caller, because fitting it here would silently answer the other question.
- **[design] The column is permuted, not zeroed.** Shuffling preserves the
  feature's marginal distribution and destroys only its relationship to `y`;
  zeroing moves every row somewhere the model may never have seen, which
  measures extrapolation rather than reliance.
- **[docs] What it says about a duplicated column was measured, and the usual
  one-line warning covers the other case.** With two **identical** columns the
  split finder breaks ties toward the lower index ([K62]), so the model never
  reads the duplicate: it scores **exactly 0** while its twin scores **2.03**.
  That is correct, and is not the claim "this feature does not matter". With
  two **correlated but distinct** columns the familiar caveat applies and both
  under-report. It is the clearest demonstration that gain importance and
  permutation importance answer different questions — gain says what the model
  used, permutation says what breaking it costs — so both are reported and
  neither replaces the other.
- **[test] The restore gate is phrased in the run's own quantities**, and the
  first version of it was wrong. Each column must be put back before the next
  is permuted, or every later importance is measured against a model whose
  earlier columns are still shuffled — and all of them still look plausible.
  The obvious gate, re-running one feature in isolation, draws *different*
  permutations once it reseeds, so asserting equality would be asserting noise.
  A missing restore instead charges feature 1 the cost of breaking 0 **and** 1,
  so the gate is that features 1–3 **together** cost under a tenth of feature 0.

### Leaf-wise growth, and the parameter check that was not there (K67, K68)

- **[feature]** `max_leaves` switches the **shared** grower from depth-wise
  breadth-first to leaf-wise. It is **one swap into the queue head**: leaf-wise
  scans the live frontier for the highest gain and swaps that item into the
  position the loop is about to read, so everything below the swap is identical
  under both policies.
- **[design]** What it required was **moving the scan**. Leaf-wise compares
  gains *before* choosing, so a node's histogram, totals and best split are now
  computed when it **joins** the frontier and cached on the queue item;
  `_evalNode` holds that and depth-wise calls it identically, ignoring the
  ranking. Computing the split twice — once to rank, once to use — would have
  put the scan, the feature mask and the random-cut draw in two places.
- **[test] The equivalence gate needs both halves**: with no cap the two
  policies predict **bit-identically** *and* build **different node arrays**.
  Without the second, the first would also hold if the switch did nothing.
- **[test] Split counts are exact, gains are not** — [K54]'s per-channel
  structure again, for the same reason: counts are integers in doubles, gains
  are the same floats summed in a different order, and addition is not
  associative. They agree to **2.1e-16 relative** (one ULP).
- **[perf]** What the policy is for, measured on an asymmetric target (a
  staircase below `x = 0.25`, a plateau above) at an **identical** seven-leaf
  budget: depth-wise reaches depth 3 for a training MSE of **0.1797**,
  leaf-wise reaches depth **4** for **0.1406**. On a *smooth* target the two
  produce the same tree — the advantage is data-dependent and the gate says so.
- **[bug fix] `set_params` validated the KEY and never the VALUE** (K68), found
  by writing a gate for `max_leaves = 1` and watching it pass. Nine invalid
  values driven through it: **five were accepted** — `max_depth = 0` and
  `max_leaves = "many"` among them, each growing a **one-node tree** reported
  as a fit — and the four that were refused were refused **by the kernel**,
  three calls later, naming a kernel the caller never invoked. Every check bkit
  performs in a constructor was bypassable, through precisely the method that
  matters most: **`GridSearchCV` never calls a constructor**, so a grid
  containing `max_depth: 0` scored a degenerate model and reported it as a
  legitimate candidate. That is [K24]'s failure one level down — K24 fixed the
  mistyped key, this is the unchecked value.
- **[design]** Fixed as a **protocol hook**, not a patch per estimator:
  `Estimator.set_params` calls `this._validateParams()` after applying the
  dict, with a **no-op** default so an estimator with nothing to check is
  unaffected. `tree.b` overrides it with the routine its *constructor* already
  calls — the override **is** that routine, not a copy — and `ensemble.b`
  overrides it with `_checkParams`/`_checkForest`. Nothing in the package
  relied on the hole: every suite stayed green.
- **[bug fix]** `TreeGrower.set_max_leaves` assigned before validating and
  reset to `null` on the throw, so a rejected value silently replaced the
  previous cap with "no cap". A refused call that still changes the object is
  worse than either outcome alone.
- **[test]** `tests/bkit_tree_test.b` 188 → **229**,
  `tests/bkit_ensemble_test.b` 197 → **210**, `tests/bkit_base_test.b` 59 →
  **61**. Nine mutations on the policy and the validator, nine caught.

---

## Phase K9 (part 1) — `decompose.b`: PCA and TruncatedSVD

- **[feature]** `PCA` and `TruncatedSVD` over numba's `svd`. `n_components` as a
  count, as a **fraction** (a variance target, resolved at fit), or null for all
  of them; `transform`, `inverse_transform`, `components()`,
  `singular_values()`, `explained_variance()`, `explained_variance_ratio()`.
- **[design] Through the SVD of the centred matrix, never the covariance**
  (K69). Forming `XᵀX/(n−1)` **squares the condition number** — a design matrix
  at 1e8 gives a covariance at 1e16, the whole of double precision — and the
  singular values of `X` are the square roots of that matrix's eigenvalues, so
  the SVD reaches the same answer at half the conditioning. The cost is stated
  rather than hidden: SVD on `[n, f]` is more work than `eigh` on `[f, f]` when
  `n ≫ f`, and a wrong component at 1e-3 is worse than a slow one.
- **[bug fix] `nd_svd` returns `[U, S, V]`, not `[U, S, Vh]`** as NumPy does —
  numba's own linalg test states it (*"V is n-by-k"*, reconstructing with
  `nd_T(V)`), so the transpose belonged here. **It failed almost silently**:
  `U S V` has the right shape, the fit completed, every singular value and every
  variance ratio was correct and summed to 1, and the components looked
  plausible. The assertion that named it was **structural** — *the transformed
  columns must be orthogonal, because that is what a principal component is* —
  where the largest off-diagonal was **0.499**. A comparison against a reference
  built the same wrong way would have agreed ([K48]).
- **[design] Singular-vector signs are pinned**, by scikit-learn's rule (largest
  magnitude entry of each left singular vector positive), with ties broken by
  the lowest index so the rule is **total** — without that the suite is flaky
  rather than wrong, which is harder to notice. `U` is not exposed, so the gate
  goes through `transform`, which returns `U·S`: *the largest-magnitude entry of
  each transformed column must be positive*.
- **[design] `TruncatedSVD` is a different estimator, not a faster PCA.** It
  factorises `X` rather than `X − x̄` because centring a sparse matrix destroys
  its sparsity. The test asserts **both** halves — identical to PCA on centred
  data, and substantially different on uncentred data, where its leading
  singular value is over twice PCA's because the first component points at the
  mean. Only the second says the centring is genuinely absent.
- **[design]** A constant matrix reports **zeros**, not `NaN`: the ratios are
  `0/0`, and `NaN` would propagate into any downstream sum while zeros state the
  truth about that matrix — the same call [K57] makes for an importance vector
  with no splits.
- **[test]** `tests/bkit_decompose_test.b` — **44 assertions**, and **12
  mutations, 12 caught**, including the `V`/`Vᵀ` bug itself (five assertions
  red). `tests/bkit_protocol_test.b` 55 → **59 registry entries**.

## Phase K9 (part 2) — `cluster.b`: KMeans

- **[feature]** `KMeans` with k-means++ init, `n_init` restarts, Lloyd
  iterations, `transform` (distance to every centre) and a `score` that is the
  **negated** inertia so higher is better and a grid search over `n_clusters` is
  not inverted.
- **[perf] One GEMM per assignment step.** `‖a−c‖² = ‖a‖² − 2a·c + ‖c‖²`, so a
  whole assignment is one matmul plus two broadcasts — the per-element work is
  native and the loop body is a handful of `nd_*` calls per *iteration* rather
  than per point. 4000×6 into 8 clusters with 3 restarts: **69 ms**.
- **[bug fix] A defensive clamp made a sign error silent** (K70). The identity's
  first version **subtracted** `‖c‖²`; every distance came out negative, the
  `maximum(d, 0)` clamp turned them all into **exactly zero**, and the fit
  completed and returned three plausible centres — one sitting neatly halfway
  between two blobs. The only visible symptom was an **inertia of exactly 0**.
  The clamp is right and is kept (cancellation genuinely produces negatives:
  measured at `f = 50`, magnitude 1e7, **15 of 1600** entries, worst **−1**), so
  the lesson is that anything behind a clamp needs a gate that does not go
  through it. `_dist2` is now checked against a **brute-force double loop** plus
  two properties — zero diagonal, no negatives — and one hand-computable case.
  Worst deviation from brute force: **1.8e-15**.
- **[design]** This is [K69]'s lesson in a second costume: there an
  un-transposed `V` gave plausible components and only *the transformed columns
  must be orthogonal* caught it; here a clamped sign error gave plausible
  centres and only *the distance must equal the definition* caught it. **Both
  times a comparison against a recomputed value would have agreed with the
  bug**, because the recomputation goes through the same wrong expression.
- **[design]** An **empty cluster is relocated, not dropped** — dropping it
  returns fewer clusters than asked for and a later `predict` would index a
  centre that does not exist. `n_init` keeps the **lowest inertia**, the
  objective Lloyd descends. Convergence is on **centre movement**, since labels
  can be stable while centres still move on a tie.
- **[test]** `tests/bkit_cluster_test.b` — **53 assertions**; **12 mutations, 11
  caught, 1 equivalent**. The first battery was 7 of 12 and all four survivors
  were [K60]'s pattern: the clamp gate's fixture was too benign to make it
  load-bearing, "four non-NaN centres" was equally true of no relocation,
  "`n_init = 5` is no worse than 1" was true of keeping the *last* restart, and
  "fewer than `max_iter`" was true of a loop that always stops after one pass.
  Each replacement is exact rather than directional — notably *the kept inertia
  equals the minimum over the restarts*, since Lloyd draws nothing and five
  sequential `n_init = 1` fits consume exactly one `n_init = 5` fit's stream.
- **[test]** The relocation mutation is recorded as **equivalent** with the
  evidence rather than papered over with a contrived fixture: k-means++ puts
  every initial centre on a data row and spreads them by `D²`, so over 30 seeds
  with `k = 3` across four separated blobs **no cluster ends empty either way**.
  The branch is reachable, correct and unobservable — the same shape as K7's
  empty-child assertion, and kept for the same reason.
- **[test]** `tests/bkit_protocol_test.b` 59 → **61 registry entries**, now
  including a **clusterer** — a task `base.b`'s `score()` does not dispatch on,
  so the contract is checked against an estimator that has no `y` at all.

## Phase K9 (part 3) — `cluster.b`: DBSCAN and GaussianMixture

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[feature]** `DBSCAN` — chunked neighbour search, level-synchronous
  expansion, `labels()`, `core_mask()`, `n_clusters()`, `n_noise()`. `predict`
  is **refused by name**: DBSCAN labels the rows it was fitted on and builds no
  model to apply to new ones, and inventing a nearest-core rule would make it
  the one estimator whose output does not mean what its name says.
- **[feature]** `GaussianMixture` — EM over full covariances, `predict`,
  `predict_proba`, `score_samples`, `score`, `weights()`, `means()`,
  `covariances()`, `lower_bound()`, `n_iter()`, `converged()`. Initialised from
  a KMeans fit rather than a random draw, as scikit-learn does.
- **[design] DBSCAN's constraint is memory, not speed** — a full pairwise matrix
  at `n = 10,000` is 800 MB, and at `n = 4,000` it is 128 MB where `chunk = 256`
  peaks at **8 MB**. So the gate is not that chunking is fast, it is that it is
  **invisible**: five chunk sizes from 1 to 5,000 give byte-identical labels,
  and a quarter of the block size does too at 4,000 points. **1.7 s** for 4,000
  points in eight blobs.
- **[design] Expansion is level-synchronous over a frontier, not over a
  point-at-a-time stack** (K71), which is a change from §10.6's first draft. A
  stack costs one *interpreter* pass per edge, which defeats the reason the
  neighbour search is a GEMM at all; a whole frontier's reach is one chunked
  distance pass, so the loop body runs once per BFS **level** — a cluster's hop
  diameter — instead of once per edge.
- **[bug fix] One dropped conjunct was a HANG, not a wrong answer** (K71). The
  newly-claimed set is `reached AND still unlabelled`; the code wrote that
  comment and then assigned `$new = $r`. `reach` reports the frontier's own rows
  as reached — distance exactly zero from themselves — so an unfiltered frontier
  of core points **regenerates itself identically every pass and the fit never
  returns**, on any input containing a single core point. A different failure
  class from [K70] and worth naming beside it: K70 was a wrong answer made quiet
  by a clamp, this was no answer at all, and neither is visible in the output —
  one lies and one never speaks. The same conjunct carries the documented
  tie-break (a border point joins the **first** cluster that reaches it), so one
  term holds up both the termination proof and the ordering guarantee.
- **[test]** Gated on a fixture no earlier test had: **1,500 points on a line**,
  each 0.5 from its neighbours with `eps = 0.6` — one cluster **1,499 hops**
  across, half again Bantu's 1000-deep call cap. It is the input §10.6 names as
  the reason expansion cannot recurse, and the input that makes a
  non-terminating loop obvious rather than merely slow. 3.1 s. With
  `min_samples = 3` the two **end** points stop being core (two neighbours
  against three) and are still claimed, which is the border rule at the one
  place it is unambiguous.
- **[design] GaussianMixture goes through the Cholesky and never forms `Σ⁻¹`**,
  and because that is an *accuracy* claim it is checked against the route it
  refuses — `inv` and `slogdet`, the one place in this package where forming an
  inverse is correct. Worst difference: **5.7e-14**.
- **[design]** numba has **no triangular solve** — its architecture doc listed
  one and it does not exist (numba N43) — so the quadratic form uses `nd_solve`
  on the triangular factor: more flops than back-substitution, the same
  precision, and still no inverse, which is the property that matters.
- **[design]** `N_k` is **floored at 1e-300, not guarded**. A component that
  loses all its responsibility would otherwise divide by zero into `NaN` means;
  flooring leaves it the parameters it had, so the next E step can offer it rows
  again. Covariances start from the **data's own** covariance rather than
  per-cluster ones, which would be singular whenever a cluster holds fewer rows
  than features — ordinary at initialisation, and the one moment `reg_covar`
  cannot be relied on.
- **[test] 26 mutations, 26 caught — but 3 of the first 23 survived, and all
  three were the same mistake: a fixture on which the right answer and the wrong
  answer are the same number** (K72).
  - `_reach` with a **strict** `eps`: the border fixture had a point at exactly
    `eps` from one core point *and* at `0.9 eps` from another, so excluding the
    boundary still left it claimed. Replaced with a probe whose **only** link is
    at exactly `eps`, on dyadic coordinates so `16 − 2·8 + 4 = 4` is exact in
    binary — and the test asserts that measured 4 before relying on it.
    `_nbrCounts`' own `<=` is pinned separately.
  - **log-sum-exp without the row maximum**: the fixture was two components 60 σ
    apart in six dimensions, where each row's *own* component has a log density
    of about **+8**, so the sum never underflows. log-sum-exp protects the
    **sum**, so the fixture must be a row far from *every* component — a query
    10,000 units out, log density **−5.31059e+08**, finite with the maximum
    subtracted and `−inf → +inf` responsibilities without it.
  - **`n_init` keeping the lowest bound**: three components on three separated
    blobs give all four restarts as **−2.14426 to every digit**. Replaced with
    200 **uniform** points asked for four components —
    `[−0.114945, −0.114458, −0.114945, −0.114962]`, best is the **second** — so
    the gate separates max from first, last and min, and two further mutations
    (keeps-first, keeps-last) were written to prove it. **This is [K70]'s own
    survivor arriving again in the same phase**, and the reading is that
    "restarts differ" is a property of the *fixture*, not of the algorithm.
- **[test]** `tests/bkit_cluster_test.b` 53 → **143 assertions**, including
  tier-4 sections for both estimators: 4,000×6 DBSCAN with the chunk gate,
  the 1,500-hop chain, and GaussianMixture at 4,000×6 into 8 components
  (**196 ms**, 4 iterations, every planted centre recovered, each component
  claiming exactly its own 500 rows). `k = 1` is gated against its **closed
  form** — one component must be the data's own mean and covariance, to 1e-12.
- **[test]** `tests/bkit_protocol_test.b` 61 → **64 registry entries**. DBSCAN
  is listed **deliberately** although its `predict` raises after a fit as well
  as before one: the contract asks only that `predict` before `fit` raises, and
  DBSCAN satisfies that for a reason `protocol_check` cannot see. A conformance
  suite that accepts an estimator for the wrong reason is worth knowing about,
  so the registry says which one it is.
- **[docs]** `docs/bkit-architecture.md` §10.6 and §10.7 rewritten to match what
  was built: the frontier, the termination argument, `predict`'s refusal, the
  missing triangular solve, the KMeans initialisation, the `N_k` floor, and the
  stopping test on the bound's *increase* rather than on a parameter shift.
- **[bug fix]** `bkit/package.json`'s `tests` list had been missing
  `bkit_ensemble_test.b`, `bkit_decompose_test.b` and `bkit_cluster_test.b`
  since K8 — a manifest that under-reports its own gates. All three added.

**K9 is complete**, and with it `cluster.b` at 808 lines. The whole bkit suite:
**1,391 assertions, all green.**

## Phase K10 (part 1) — `neighbors.b`: k-nearest neighbours

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[design]** `docs/bkit-architecture.md` **§11**, written before any code and
  covering all three of K10's families: the search, naive Bayes and the linear
  SVM. Sections 12–15 renumbered to make room.
- **[feature]** `KNeighborsClassifier` and `KNeighborsRegressor`: `uniform` and
  `distance` weights, `kneighbors()` returning distances and indices,
  `predict_proba`, `classes()`, and `score` inherited from the protocol
  (accuracy / R²).
- **[design] The search is a chunked GEMM, not a KD-tree.** A tree's per-node
  work is interpreted where a GEMM's per-element work is native; brute force's
  `fit` is `O(1)` where a tree build is `O(n log n)` **interpreted** operations
  — for `n = 100,000`, over a million interpreter passes before one query is
  answered — and above `f ≈ 20` a KD-tree degenerates to brute force anyway, so
  the build is paid for nothing.
- **[docs] §11.1's own arithmetic was wrong by 7×, and its conclusion was
  overstated** (K73). It estimated the distances at **17 µs** from GEMM peak;
  measured at `n = 4,000`, `f = 10`, in blocks of 256 queries:

  | stage | per query | share |
  |---|---|---|
  | `base.sqdist` | **129 µs** | 13% |
  | `nd_argsort` | **848 µs** | 87% |
  | `predict` end to end | 961 µs | |

  The estimate quoted a **peak-FLOP** figure for a **bandwidth-bound** kernel —
  `[256, 10] × [10, 4000]` has `K = 10`, the output block alone is 8.2 MB, and
  the two norm broadcasts walk it again. And **the selection, not the distance,
  is 87% of a query**, so "a tree has to be wrong by two orders of magnitude" is
  not what the numbers say. The no-tree decision survives on the fit-side
  argument, which was the part that was right. The per-query figure is now
  printed and bounded **in the test**, because a design section's numbers are
  claims.
- **[perf] `nd_argpartition`, asked for with a number** (K73): ten `nd_argmin`
  passes over the same block — a crude stand-in for a partial selection — cost
  **145 µs** per query against `argsort`'s 848. A 5.8× saving on 87% of the
  work, and `neighbors.b` is the only call site in this package that would
  notice.
- **[design] `sqdist`, `rowsq` and `logsumexp_rows` move to `base.b`**, and
  `cluster.b` delegates to them. A numerically delicate function with two
  implementations diverges silently, and the one in `cluster.b` is already gated
  against a brute-force double loop — so sharing it means the gate covers both
  callers. `base.b` stays cheap for `btext` ([E12]) because all three are pure
  numba with no estimator and no solver in them.
- **[design] The vote is one `nd_index_add`** into an `[m, C]` accumulator at a
  flat `row·C + class` index, where looping over classes is `C` passes and
  one-hotting materialises `[m, k, C]`. **`nd_index_add` mutates its first
  argument in place and also returns it** — measured, and not what the name
  suggests — so the accumulator is allocated at the call site.
- **[design] Both tie-breaks are measured, not assumed.** `nd_argsort` is
  **stable** (four tied values come back in index order), so the `k`-th
  neighbour under a tie is the lowest training index; a tie in the vote goes to
  `nd_argmax`'s lowest index, so the **lowest class label** wins. Both match
  scikit-learn, and both are asserted.
- **[design] `weights = "distance"` special-cases a zero distance**, because
  `nd_divide` by zero returns `inf` **silently** — only *scalar* division raises
  in Bantu — and normalising a row containing one gives `inf/inf = NaN`, from a
  query that merely coincided with a training point. A row containing any zero
  distance gives weight 1 to the zeros and 0 to everything else, which makes the
  gate a **closed form**: on the training data every row predicts its own label
  exactly, for every `k` from 1 to 6.
- **[design] `n_neighbors > n_samples` is an error, not a clamp** — a clamped
  `k` answers a different question and returns an answer that looks right.
- **[bug fix] The finiteness guard existed only in `fit`** (K74). `predict` and
  `kneighbors` had none, so a non-finite query produced non-finite distances,
  `nd_argsort` placed them wherever its comparator happened to, and the caller
  got `k` arbitrary neighbours and a confident answer. **A guard on one side of
  an estimator is not a guard.**
- **[bug fix] And `isnan` was the wrong guard: `inf` is worse than `NaN` here.**
  A `NaN` distance at least sorts unpredictably; **every `inf` distance ties**,
  so a stable `argsort` returns rows `0..k−1` — `k` arbitrary neighbours, in
  index order, with nothing to suggest the query was meaningless. Both are now
  refused by name, through one `_finite` helper, on both sides.
- **[test] A gate that could not fail** (K74). `a NaN in X is refused` built its
  NaN as the literal `0.0 / 0.0`, and **scalar division by zero raises in
  Bantu** — so the fixture threw while being *constructed*, `raises()` caught
  that and passed, and the guard under test was never reached. Removing the
  guard entirely changed nothing. The fixture is now built by array division,
  and the test **asserts it contains exactly one NaN** before relying on it.
- **[test] 23 mutations, 22 caught, 1 equivalent.** The first 20 caught 17. Two
  survivors were real gaps (above); the third — the regressor dividing by `k`
  instead of by the weight sum — survived because **with uniform weights the
  weight sum *is* `k`**, so every existing assertion agreed with it and the only
  distance-weighted check was "produces no NaN". That is [K72]'s pattern in a
  third costume, now replaced with a hand-computed weighted mean on a fixture
  where the denominators differ by more than 0.5 — **and the test asserts that
  gap too**, so a future fixture cannot quietly stop distinguishing them.
- **[test]** `clone()` sharing the live parameter dict is recorded as
  **equivalent**, with the mechanism rather than a contrived fixture: the
  constructor does `params_ = _knnDefaults()` then `set_params`, which assigns
  key by key, so the dict handed to the factory is only ever read. The copy
  stays — it stops being equivalent the moment a parameter *value* is itself a
  list or dict.
- **[test]** `tests/bkit_neighbors_test.b` — **71 assertions**, gated against a
  brute force that shares nothing with the implementation: distances from an
  explicit triple loop, and **selection from repeated minimum-scanning with the
  lowest index winning a tie**. Both halves matter — a reference reusing
  `nd_argsort` would agree with a broken gather, and one reusing `sqdist` would
  agree with a sign error. Worst distance difference: **1.3e-15**, with the
  indices byte-identical.
- **[test]** `tests/bkit_protocol_test.b` 64 → **68 registry entries**. kNN is
  the first estimator whose `fit` stores the **training data** rather than a
  summary of it, so `clone()` isolation matters here in a way it does not for a
  model that keeps only coefficients: a shared `X_` would make a cloned
  estimator predict from the other fold's rows.
- **[design]** Open item §15.4 — "SVM: SMO or a linear-only approximation?" — is
  **settled in §11.8, and neither option as posed.** Full SMO is rejected (two
  dual coefficients per step is [K35]'s objection at a larger constant, and
  kernels are the only thing it buys); hinge-via-SGD is rejected (no stopping
  criterion, and an SVM's answer is a *margin*). The choice is the
  L2-regularised **squared hinge by Newton over the active set**, where — because
  `yᵢ ∈ {−1,+1}` makes `(1 − yᵢz)² = (yᵢ − z)²` — a Newton step **is**
  `_weighted_ridge_solve(Xd, y, active, 1/(2C), skip)`, already gated by [K32]
  and going through `lstsq` so no Gram matrix is formed.

**K10 part 1 is complete.** `neighbors.b` is 353 lines. The whole bkit suite:
**1,466 assertions, all green.**

## Phase K10 (part 2) — `neighbors.b`: naive Bayes

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[feature]** `GaussianNB`, `MultinomialNB`, `BernoulliNB`, sharing one
  `_NBBase`: `joint_log_likelihood`, `predict_log_proba`, `predict_proba`,
  `predict`, `classes()`, `class_prior()`, `class_count()`, plus each model's
  own parameters (`theta()`/`var()`/`epsilon()`, `feature_log_prob()`/
  `feature_count()`, `absent_log_prob()`).
- **[design] One log-posterior, and never a product of probabilities.** All
  three compute `argmax_c [log P(c) + log P(x|c)]` in log space throughout. The
  gate is a fixture where the claim bites: 400 tokens, log-likelihoods reaching
  **−56,660**, and `exp()` of them **exactly zero** — so a model forming the
  product would be taking an `argmax` over zeros and returning class 0 for every
  row. All forty rows still classify correctly and every posterior still sums
  to 1.
- **[design]** `predict_proba` goes through `base.logsumexp_rows`, the function
  moved there in part 1 — so the row-maximum-subtracted log-sum-exp has one
  implementation shared with Gaussian mixtures, and nothing numerically delicate
  is written twice.
- **[design]** The `argmax` is taken on the **joint**, not on the normalised
  posterior: the normaliser is constant along a row so it cannot change the
  argmax, and skipping it skips an `exp` that can only lose precision.
- **[test] Each likelihood is gated against an independent TRIPLE LOOP** over
  rows, classes and features — the definition, sharing no matmul and no
  broadcast. Worst differences: **2.8e-14** (Gaussian), **3.6e-15**
  (Multinomial), **8.9e-16** (Bernoulli). That reference is what catches a
  transposed parameter matrix: a `[n, f] × [C, f]` matmul is non-conformable
  *unless* `C = f`, so a square fixture would have made it a silent wrong answer
  rather than a throw ([K69]'s lesson for PCA's `V`, again).
- **[design] `var_smoothing` and `alpha` are not optional**, and the tests
  assert they *matter* rather than that they exist:
  - with `var_smoothing = 0`, a fixture whose column is constant **within a
    class** gives a **non-finite** likelihood — the variance is zero, the
    density unbounded. `epsilon_` is `1e-9 ×` the largest feature variance,
    scale-relative on purpose: an absolute floor is enormous in millivolts and
    nothing in millions.
  - with `alpha = 0`, one token never seen in a class makes `log θ = −inf` and
    that class **impossible for every row containing it**. The test shows the
    answer flipping: a document of nine class-0-indicative tokens plus one
    unseen token is class 0 at `alpha = 1` and class 1 at `alpha = 0`.
- **[test] That `alpha` fixture is the phase's best example of a gate that
  proved nothing** (K75). The first version used nine copies of a token that
  never appears in class 1 *either*, so at `alpha = 0` **both** classes went
  `−inf`, `argmax` fell through to the lowest label, and the prediction never
  moved. The test now asserts that **exactly one** class goes `−inf` — because
  if both do, the tie-break hides the error.
- **[design] `BernoulliNB` keeps the absent-feature term**, which is the term
  implementations drop and the only thing separating it from `MultinomialNB` on
  binary data. It is a per-class constant — `Σ_f log(1−θ_cf)` — which is exactly
  why it looks droppable and is not: it shifts the classes relative to each
  other. Gated **two ways**, because only the second says the term is really
  there:
  - at the all-zero row the likelihood **is** that sum plus the log prior,
    exactly, while `MultinomialNB`'s is exactly the log prior — so the two
    models' difference there is a **closed form** (measured: −3.47 on the
    fixture, not a rounding difference);
  - and on a fixture where absence is informative, the two **predict different
    classes** — the term changes the answer, not only the number.
  The same shape as §10.4's `TruncatedSVD` gate: agreement after centring *and*
  disagreement before.
- **[design] `priors` is a list, validated in two places**, because its *length*
  cannot be known before the fit sees how many classes there are — §10.3's split
  between a requested value and a resolved one. Type and sign at construction;
  length and sum at fit.
- **[design] Every guard is on both sides, on purpose this time.**
  `MultinomialNB`'s non-negativity and the shared finiteness check run at `fit`
  **and** at `predict`, which is [K74]'s lesson applied deliberately rather than
  after a battery found it missing.
- **[test] 25 mutations, 25 caught** — 23 of the first 25, with both survivors
  fixed and then pinned:
  - **`BernoulliNB` not binarising at `predict`** survived, because every
    fixture either passed data already 0/1 (where binarising is a no-op) or
    checked only `feature_count_`, a **fit-time** quantity. Replaced with an
    **invariance**, which is stronger than a value: two rows with the same
    above/below-threshold pattern must have *identical* likelihoods, since a
    `40` would otherwise multiply its term fortyfold.
  - **`predict` returning the class CODE** survived, because every naive Bayes
    fixture used labels `0, 1, 2` — which *are* their own codes. The kNN
    sections already used `−5` and `100` for exactly this reason, so one file
    held both the lesson and the omission. All three models are now fitted on
    `−7, 42, 1000`.
- **[test]** [K74]'s `clone()` equivalence now has its non-equivalent case
  asserted: `priors` is a **list**, so the dict copy stops being merely
  defensive, and the test changes a clone's priors and checks the source.
- **[test]** `tests/bkit_neighbors_test.b` 71 → **140 assertions**, including
  tier 4 at 4000×300 in six classes: `MultinomialNB` fit **28 ms** / predict
  **22 ms**, `GaussianNB` **100 ms**, `BernoulliNB` **56 ms**, all over 99%
  accurate — the whole `[n, C]` log-likelihood is one GEMM for two of them and
  `C` broadcasts for the third, so none of it scales with `n` in interpreter
  passes.
- **[test]** `tests/bkit_protocol_test.b` 68 → **75 registry entries**.
  `MultinomialNB` and `BernoulliNB` take the non-negative integer fixture, not
  the continuous one: handing them `$Xc` would test the refusal rather than the
  contract.

**K10 part 2 is complete.** `neighbors.b` is 794 lines. The whole bkit suite:
**1,542 assertions, all green.**

## Phase K10 (part 3) — `neighbors.b`: `LinearSVC`, and K10 complete

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[feature]** `LinearSVC`: `C`, `fit_intercept`, `max_iter`, `tol`;
  `decision_function`, `predict`, `margin()`, `coef()`, `intercept()`,
  `n_iter()`, `converged()`, `objective()`, `objective_history()`. Binary, and
  one-vs-rest above two classes.
- **[design] Open item §15.4 is settled, and neither option as posed was
  right** (K76). Full SMO: two dual coefficients per step is `O(n)`
  **interpreter** iterations per pass — [K35]'s objection to per-sample SGD at a
  larger constant — and **kernels** are the only thing it buys, which `bkit` has
  no machinery to spend on. Hinge-via-SGD: no stopping criterion beyond an epoch
  budget, and an SVM's answer is a *margin*.
- **[design] A Newton step for the squared hinge IS a weighted ridge solve**, so
  the chosen method is also the one already written and already gated. On the
  active set the local model is `½‖w‖² + C Σ_A (1 − yᵢxᵢᵀw)²`, and because
  `yᵢ ∈ {−1,+1}` makes `(1 − yᵢz)² = (yᵢ − z)²` that is exactly
  `_weighted_ridge_solve(Xd, y, a, 1/(2C), skip)` — IRLS's inner solve from
  [§6.5], gated by [K32], through `lstsq` so no Gram matrix is formed ([K31]),
  intercept unpenalised by construction ([§6.3]). **4000×20: 10 Newton steps,
  90 ms, 99.75% accuracy**, and halving the data changes the count by one — the
  iteration count follows the *conditioning*, not `n`.
- **[test] Stationarity is the first gate and needs no reference value.**
  `‖∇f‖` at the returned `w`, from a loop written from the definition, is
  **1.7e-15** against **436** at the origin. Plus **optimality by
  perturbation** — the objective is convex, so a point no one-coordinate
  perturbation improves *is* the global minimum, which makes it a proof rather
  than a smoke test — and a coarse grid that beats nothing.
- **[test]** The **two-point closed form**: points at ±1 give `w = (1, 0)`,
  `b = 0` and a margin of exactly **2**, matched to 1e-5.
- **[docs] §11.8's `C`/margin gate had the direction backwards** (K76). It said
  raising `C` must not decrease the margin. `C` is the *price* of violating the
  margin, so raising it buys a closer fit with a larger `‖w‖` and the geometric
  margin **shrinks**: `‖w‖` 0.358 → 0.872 and margin 5.59 → 2.29 as `C` goes
  0.01 → 100, with the hinge loss falling 4.01 → 4.3e-06. The assertable
  statement is the standard regularisation path — `‖w‖` non-decreasing, hinge
  loss non-increasing — and that is what the test makes. [K73] in the same
  phase: a design section's claims belong where they can fail.
- **[test] The relative tolerance survived the battery, and the fixture that
  proves it is ILL-CONDITIONED rather than large** (K76). An absolute
  `‖g‖ ≤ tol` changed nothing on any fixture, because on well-scaled data the
  exact Newton solve reaches ~1e-15 in a few steps and both tests fire at the
  same iteration. Scaling `X` **up** does not separate them — that shrinks `‖w‖`
  and the gradient with it. Conditioning does: at columns of 1e-6, 1 and 1e6 the
  gradient plateaus at **0.22 absolute** while being **4.1e-16 relative**, so an
  absolute 1e-9 could never be met and the fit would exhaust `max_iter` on a
  solution it had already found. The test asserts the fixture's own precondition
  — that the attained gradient is *above* `tol`.
- **[test]** And that fixture corrected an assertion of mine: I first required
  >95% accuracy there and measured **0.80**, which is the model being *right*.
  The planted boundary needs the 1e-6 column, giving it influence costs a weight
  near 1e6, and `½‖w‖²` will not pay that. The textbook reason to standardise
  features, as a number — the assertion now says so rather than demanding an
  accuracy the objective forbids.
- **[design] The Armijo line search is not optional**, and removing it turns
  monotone descent red — caught by exactly the assertion written for it. The
  iterate it rules out: when every point clears its margin the active set is
  **empty**, the model minimises `‖w‖²` alone, the solve returns `w = 0`, and
  then every point is active again. Also gated at `C = 1e5` on separable data —
  where the active set nearly empties — where it still converges in 14 steps.
- **[design] `margin()` refuses a one-vs-rest fit** rather than returning a
  number nobody can interpret: three hyperplanes have no single margin.
  Multiclass is OvR, the choice [§6.5] made for logistic regression and a
  documented difference from a true multiclass SVM ([K34], [K43]).
- **[design]** `neighbors.b` includes `linear.b`, a deliberate intra-package
  dependency — `ensemble.b` already includes `tree.b` and `selection.b`. Moving
  the ridge solve into `base.b` is rejected: [§1] keeps `base.b` to the protocol
  alone so `btext` can depend on it ([E12]) without pulling in a solver.
- **[test] 22 mutations, 22 caught** (21 of the first 22). Worth naming: a
  mutation moving the **gradient's** active-set predicate away from the
  **solve's** was caught by 4 assertions, and the failure mode is subtle — if
  the two disagree on the boundary, the step is not a Newton step for the
  gradient being measured, and the line search backtracks against a direction
  that is not a descent direction for the function it is evaluating.
- **[test]** `tests/bkit_neighbors_test.b` 140 → **192 assertions**;
  `tests/bkit_protocol_test.b` 75 → **78 registry entries** (binary, one-vs-rest
  and no-intercept). `LinearSVC` is also the registry's check that an
  **iterative** estimator reports `fitted()` only once it has finished.

**K10 is complete.** `neighbors.b` is 1,140 lines. Across its three parts: **70
mutations, 69 caught, 1 equivalent.** Every miss in K9 and K10 — eight of them —
was the same mistake, a fixture on which the right answer and the wrong answer
are the same number, and two of §11's own numeric claims were corrected against
measurement rather than left standing. The whole bkit suite: **1,597 assertions,
all green.**

## Phase K11 (part 1) — `persist.b`: `.btsd`, and a JSON header that was lossy

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[design]** `docs/bkit-architecture.md` **§12**, written before the code and
  covering all of K11: the container, the state contract, the header, the gate,
  and what each family's payload differs in.
- **[feature]** `persist.save($est, $path)`, `persist.load($path)`,
  `persist.peek($path)` and `persist.known()`. `.btsd` with
  `kind: "bkit.estimator"`.
- **[design] The container is btorch's, extended — not a second one.** [C3] is
  explicit that the twelve load-failure messages should not be written thrice,
  and `btorch/serialize.b` has them plus the magic, the version gate, the length
  check and the SHA-256 — and already accepts a **dict of arrays**, which is
  what an estimator's state reduces to. It gains an optional `kind` and `spec`;
  **a file written without `kind` reads as `"btorch.module"`**, so every
  checkpoint predating the field stays loadable and the format version does not
  move.
- **[design]** `persist.b` is the **only file in `bkit` that knows `btorch`
  exists**, so `btorch` is an `optionalDependency` — exactly the treatment
  `arctic` gets for `compose.b` ([K37]). Includes are per-file, so a user who
  never imports `persist.b` never loads an autograd engine.
- **[design] There is no reflection in Bantu, so each estimator declares its own
  state** — measured, not assumed: `keys(obj)` on an instance returns `[]` and
  `str(obj)` is `<instance>`. `_state()` / `_restore()`, with **parameters
  excluded**: `get_params`/`set_params` already carry them uniformly, so
  `_state` holds only *fitted* state. One pair on `_ScalerBase` covers all four
  scalers; one on `_LinearModel` covers six models.
- **[design] The registry is 37 ZERO-ARGUMENT factories**, because the
  constructors in this package disagree about their shape — some take a dict,
  some eight positional arguments, some none — and a signature-matched table
  would be 37 chances to transpose two parameters in the one code path whose job
  is fidelity. Missing arguments arrive as `null`, so a bare call gives
  defaults, and `load` replays the saved dict through `set_params` — which also
  **re-validates** every value ([K68]), so a hand-edited header cannot produce
  an estimator no constructor could have made.
- **[docs] §12.5 first said the opposite, and the registry is why.** It
  concluded from "`set_params` invalidates the fit" that the factory should take
  the parameter dict directly. The better answer is to use `set_params` and
  **assert the order**: `_restore` must run after it, so `load` checks
  `fitted()` and fails there rather than returning a model that silently
  refuses to predict. The fix for order-dependence is to make the dependence
  *checked*, not to design it away at the cost of 37 hand-written signatures.
- **[bug fix] THE JSON HEADER WAS LOSSY, and fixing it was the first act of this
  phase** (K77). `json.stringify` wrote non-integral doubles at **six
  significant digits** (`1/3` → `0.333333`), integral doubles above 2^63 through
  an **undefined** `(long long)` cast (`DBL_MAX` → `-9223372036854775808`), and
  `NaN`/`inf` as platform text that is not JSON at all; `json.parse` returned
  **`null`** for any subnormal, because `std::stod` throws on `strtod`'s
  `ERANGE`. A `var_smoothing` of 1e-9, a `tol` of 1e-9, an `alpha` of 1/3 would
  each have reloaded as a **different number**, and `predict` would then have
  been bit-identical to nothing. Fixed at the root in the interpreter, with
  `tests/lang_json_test.b` (34 assertions) as the gate — and the whole language
  benefits, since the ORM, the HTTP layer and the PWA payloads were all paying
  it.
- **[bug fix] A name collision made every file claim to be a `"param"`** (K77).
  The new `kind` parameter landed in a function whose entry loop already did
  `$kind = $entries[$i][2]`. One namespace, no shadowing warning. The
  bit-identity gate caught it on the first round trip, which is the argument for
  gating against a real *load* rather than an inspection of the bytes.
- **[bug fix] `tests/btorch_data_test.b` wrote to a session-specific scratchpad
  path** — an absolute path under `/private/tmp` naming one machine's user id and
  one session's uuid, so the directory belonged to one machine and one session. A committed test that writes to a
  path only its author has is a test that passes for its author alone. Now
  `/tmp` with a distinct prefix, as `bkit_persist_test.b` is.
- **[test] 23 mutations, 22 caught, 1 equivalent** — but **16 of the first 23**,
  and **six of the seven survivors had one cause** (K78): `raises()` passes when
  the function throws *anything*. Removing the unfitted-save check left `_state`
  to blow up on a null array; removing the length check left the **digest** to
  catch the truncation and call it corruption; removing the `kind` check left a
  missing file to be missing; removing the registry check changed nothing,
  because the negative case called itself `"Ridge"`, which *is* registered. The
  fix is `raisesWith($fn, $needle, $name)`, asserting **which** refusal fired —
  [K74]'s lesson applied to the test *helper* rather than to a fixture.
- **[test] The seventh survivor needed the other half of the lesson: a round
  trip has to cover the whole surface.** `OneHotEncoder.nout_` is a width
  learned at fit and read **only by `inverse_transform`**, so a
  `transform`-only gate could never see it. The test now round-trips the
  inverse *and* asserts the reloaded encoder still refuses the wrong width —
  because "the inverse agrees" would also hold if the width had reloaded as zero
  and stopped guarding anything.
- **[design] A learned quantity that could be recomputed is saved anyway.**
  `nout_` and `combos_` are both derivable at load; rebuilding them is a
  *second implementation* of the drop rule and the enumeration order, and the
  two diverge the first time either changes ([K6] made the same call for
  `ColumnTransformer`'s widths).
- **[test]** The post-load `fitted()` assertion is recorded as **equivalent**
  with the mechanism rather than defended: every `_restore` sets the flag, and
  the mutation that makes one forget is caught anyway by `transform`'s own
  `_check_fitted`. Its only effect is *which* message the caller sees and
  *when* — a load-time refusal naming the cause. Kept for that, like [K74]'s
  `clone()` copy and [K70]'s relocation.
- **[test]** `tests/bkit_persist_test.b` — **55 assertions**: 19 round trips all
  **bit-identical** (`nd_tobytes` compared as bytes, never a tolerance), float
  parameters exact to the bit, `peek` without reconstructing, truncation and
  corruption distinguished *by message*, a spec version from the future refused
  on a fixture that is byte-for-byte the same length so neither the header
  length nor the digest can be what rejects it, a `btorch.module` file refused
  by kind, and **the registry asserted to be the coverage list** — a registered
  estimator with no round-trip case fails.

**K11 part 1 is complete.** `persist.b` is 240 lines, 18 estimators registered.
The whole bkit suite: **1,652 assertions, all green.**

## Phase K11 (part 2) — `persist.b`: trees and ensembles

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[feature]** `_state`/`_restore` for the trees and the ensembles — eight more
  estimators registered, 26 of the package's 37 now saving and loading. One pair
  on `_TreeBase` covers both decision trees; one shared body covers both
  boosters and all four forests.
- **[docs] The bin edges are NOT part of a tree's state, and §12.6 said they
  were** (K79). `predict` is `tree_predict(nodes_, X)` and nothing else, and a
  node array's threshold column holds **real feature values** — so a saved tree
  scores raw data without the binning it grew from. Just as well: the binned
  matrix is deliberately not an `NdArray` ([§8.3]) but an opaque native handle
  over a `uint8_t` buffer, so it could not have gone through an array container
  even if prediction had wanted it. The table was written from the shape of the
  *algorithm* rather than from what the prediction path reads — [K73]'s mistake
  about kNN's cost, in a second place.
- **[design] The three packing shapes live in `base.b`**, beside `sqdist` and
  `logsumexp_rows` and for the same reason: `preprocess.b`, `tree.b` and
  `ensemble.b` all need the same flattening. `pack_list` for a list of arrays,
  `pack_nested` for a list of **lists** of them (a booster's rounds, a forest's
  trees — each is `n_out_` node arrays), and `pack_opt` for an array that may
  legitimately be null, **omitted** rather than written empty because "absent"
  and "empty" are different states.
- **[design] Every length is in the spec, never inferred** from which keys
  happen to exist. Inferring would load the first `n` entries it found and
  report a model with fewer trees than it was saved with — which predicts,
  scores and is wrong.
- **[design]** `super.method()` does not exist in Bantu, so
  `GradientBoostingClassifier` cannot extend its parent's `_state`. The shared
  body is a module-level function both call, which is the shape every other
  piece of sharing in this package takes.
- **[bug fix] A code comment of mine was wrong about `explicitObj_`**: it said
  `predict_proba` branches on it. It is read by `_prepareTarget`, at **fit**
  time. Which changes what the gate has to be — see below.
- **[test] 16 mutations, 16 caught** — 11 of the first 16, and **four of the five
  survivors were one gap: state that `predict` never reads is still state.**
  - a tree's **importances** are a side output of the grower ([K57]), so
    dropping them changes no prediction. Now `feature_importances_("gain")` and
    `("split")` are compared bit-for-bit across a file.
  - a forest's **`oob_`** written as an *empty array* instead of omitted
    predicts identically either way. Now asserted non-null after a bootstrapped
    fit and **null** after `bootstrap: false` — the only assertion that can tell
    absent from empty.
  - **`explicitObj_`** matters only when a loaded model is **refitted**: an
    objective that was *named* must still refuse a three-class refit, and one
    that was *inferred* must still adapt. Both directions gated.
  - the **missing-key checks** in `unpack_list`/`unpack_nested` had no fixture,
    because nothing produced a file with a gap.
- **[test] The same-byte-length header edit is now the standard tamper fixture.**
  `"n_trees":5` → `"n_trees":9` is the same number of bytes, so the header
  length stays right and the payload SHA-256 stays valid: the gap is the only
  thing wrong with the file. Any edit that changed the header's *length* would
  be caught by the length check and any edit to the *payload* by the digest, so
  an assertion about a header field needs an edit neither of those can see.
- **[test]** **A reloaded model has to *report* the same things, not merely
  predict the same.** That generalises past persistence: any gate comparing only
  the headline output is blind to whatever else the estimator exposes.
- **[test]** `tests/bkit_persist_test.b` 55 → **82 assertions**; 35 round trips,
  all bit-identical. Tier 4: **200 rounds at depth 6 over 2000 × 12 — 203
  arrays, 1.19 MB, save 25 ms, load 36 ms**; a 60-tree forest at depth 8, 63
  arrays and 1.51 MB.

**K11 part 2 is complete.** `persist.b` is 250 lines, 26 estimators registered.
The whole bkit suite: **1,679 assertions, all green.**

## Phase K11 (part 3) — `persist.b`: decomposition, clustering, neighbours

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[feature]** `_state`/`_restore` for the remaining eleven estimators. **All
  37 in the package now save and load bit-identically**, across 52 round trips.
  One pair on `_DecompBase` covers `PCA` and `TruncatedSVD`; one shared
  module-level body covers all three naive Bayes models; one on `_KNNBase`
  covers both kNN estimators, with the classifier overriding for its labels.
- **[design]** `PCA`'s **resolved** component count and its **requested**
  fraction are saved separately, because `n_components = 0.9` means "enough for
  this much variance" and cannot be resolved without the data ([§10.3]). A
  reloaded `PCA(0.9)` reports the fraction it was asked for *and* the count the
  fit decided — it cannot re-derive the second from data it no longer has.
- **[design]** `DBSCAN` is the one estimator whose round trip **cannot be gated
  on a prediction**: `predict` refuses by name ([§11.5]) because it builds no
  model to apply to new data. Its state *is* its report, so the gate is
  `labels()`, `core_mask()`, `n_clusters()` and `n_noise()` — plus the reloaded
  model **still refusing** `predict`, because persistence must not hand it a
  capability it never had.
- **[design]** `LinearSVC`'s `intercept_` is a **scalar** for two classes and an
  array for one-vs-rest, so it goes to the payload only when it is an array and
  the loader branches on the saved class count. Normalising it to a one-element
  array would have been simpler and would have changed what `intercept()`
  returns.
- **[design]** `logprior_` is **derived at load**, not stored: it is
  `log(prior_)` and nothing else, so storing it would give the same numbers two
  chances to disagree.
- **[bug fix] A reloaded PCA that lost its `mean_` silently becomes a
  TruncatedSVD** (K80). `_DecompBase.transform` skips centring when the mean is
  null — because that is how `TruncatedSVD` works ([§10.4]) — so the failure is
  not an error or a `NaN` but a **plausible transform of the wrong thing**.
  [K70]'s shape in a new costume: a branch that exists for a legitimate second
  behaviour turns a missing field into a *different model*.
  The generic table could not catch it, because it compares a reloaded PCA
  against the PCA it was saved from and both lost the mean. The gate is
  [§10.4]'s own disagreement test **across a file**: on uncentred data a PCA
  must still disagree with a TruncatedSVD, measured at more than 1.0.
- **[test] 22 mutations, 22 caught** — 15 of the first 22, and **all seven
  survivors were state `predict` never reads.** Third battery in a row to find
  that, which stops being a coincidence: KMeans' inertia and labelling,
  `GaussianMixture`'s lower bound, naive Bayes' **prior** (invisible to
  `predict`, because an equal prior shifts every class alike and the argmax does
  not move — the fixture's priors were 8/8/8, and are now **16/6/2** with the
  gate on `joint_log_likelihood` and `predict_proba`), `GaussianNB`'s reported
  epsilon, and the kNN classifier's label codes returning `f64` where the fit
  produced `i64`.
- **[test]** That last one is gated as a **type** claim: `np.dtype` asserted
  equal. It would have been fair to call it equivalent and drop the `astype`;
  the reason not to is that "the reload is indistinguishable from the original"
  is what this phase sells, and a dtype is distinguishable.
- **[test] The standing rule from three batteries: gate every accessor the
  estimator exposes, not the headline output.** Written into the roadmap for
  part 4 and K12, because the next person to add an estimator will write the
  cheap gate first too.
- **[test]** `tests/bkit_persist_test.b` 82 → **128 assertions**. Tier 4 adds
  kNN's payload: **224,653 bytes over 2000 × 12**, against 192,000 for the raw
  f64 matrix alone — the only estimator whose file scales with the **dataset**
  rather than the model, since `fit` keeps the matrix ([§11.1]).

**K11 parts 1–3 are complete**, with **61 mutations across them, 60 caught, 1
equivalent.** `persist.b` is 268 lines, all 37 estimators registered. What
remains of K11 is the composites — `Pipeline` and `ColumnTransformer`, whose
state is their children's, recursively. The whole bkit suite: **1,725
assertions, all green.**

## Phase K11 (part 4) — `persist.b`: the composites, and K11 complete

Machine: 12 hardware threads, f64, numba's default 1 thread.

- **[design]** `docs/bkit-architecture.md` **§12.7**, written before the code.
- **[feature]** `Pipeline` and `ColumnTransformer` persist recursively — **all
  39 registered** (37 leaf estimators and both composites), 56 round trips all
  bit-identical. A child's arrays are namespaced under its step key; its
  descriptor — estimator name, parameters, state, structure, children — goes in
  the header.
- **[design] The recursion lives in `persist.b`, not in the composite** (K81).
  Rebuilding a child means constructing an estimator **by name**, which needs
  the factory registry — and `base.b` must not learn about it ([§1]). So the
  composite describes its children and accepts them back; `persist.b` owns the
  registry and drives the walk. Two protocol additions, `_children()` and
  `_restoreChildren()`, each with a leaf default, so nothing else changed.
- **[design] Passing a builder into `_restore` was impossible: extra arguments
  RAISE in Bantu** — measured. A third parameter would have meant editing all 37
  leaf `_restore` methods to accept something 36 ignore. *Missing* arguments
  arrive as `null`, so the opposite widening would have been free; the asymmetry
  is worth knowing before designing around it.
- **[bug fix] Two orderings, both wrong, both because the rest of the package
  works correctly.** A composite's `get_params()` carries `step__param` keys
  that address through to children. Replay them **before** the children exist
  and `set_params` refuses with *"no step named 'sc'"* — the right refusal to
  the wrong question. Replay them **after** and each one calls `set_params` on
  the **child**, clearing the `fitted_` that was just restored ([K68] doing its
  job one level down), so a correctly restored `StandardScaler` reaches
  `transform` unfitted. They are **redundant** either way — every child's
  parameters are replayed during its own rebuild — so the replay filters any key
  containing `__`. For a leaf that removes nothing, so there is one sequence
  rather than a branch.
- **[bug fix] `_structure()` is a generic hook because a name check needed two
  homes.** A `ColumnTransformer`'s column selectors are neither state nor
  parameters — its constructor takes triples, so there is nowhere to put a
  rebuilt child until they exist. The first version special-cased the name in
  `save`, and nested `Pipeline([ColumnTransformer, model])` then failed because
  a **child**'s selectors were never written. `persist.b` now names no estimator
  outside its registry.
- **[test] Nesting is depth, not a case.** `Pipeline([ColumnTransformer,
  model])` and `Pipeline([Pipeline, model])` both round-trip bit-identically,
  because a child is collected by the same function that collects its parent.
- **[bug fix] A skipped mutation found dead code.** The registry and fitted
  checks existed in **both** `save` and `_collect`; the duplicate made the
  recursive copy dead for the top level, so removing it survived the whole
  suite. They live in `_collect` alone now, at every depth — and the case that
  reaches them is real: **a half-fitted pipeline.** `set_params` on one step
  clears that step's flag and nothing propagates, so a composite can report
  `fitted()` while a child does not, through the public API. Saving it would
  write a file with a hole; it is refused, naming the step.
- **[test]** Every composite accessor is gated ([K80]'s rule, where it matters
  most): step names and order, the task following the last step, `n_steps`,
  `get_step()`, `output_ranges()`, `n_features_out()`, `remainder`, the input
  width still guarding — and **`step__param` addressing still reaching the
  reloaded children**, which is what makes a `GridSearchCV` over a loaded
  pipeline possible.
- **[test] 20 mutations, 20 caught — the first battery of this phase with no
  survivors.** That is the only evidence worth having that the previous three
  taught something: these tests gated every accessor from the start rather than
  after a mutation said to.
- **[test]** `tests/bkit_persist_test.b` 128 → **152 assertions**.

**K11 IS COMPLETE.** `persist.b` is 399 lines, 39 estimators registered, and
across its four parts: **81 mutations, 80 caught, 1 equivalent.** Only **K12**
remains — docs, samples and the accuracy gates, every number measured from a
reloaded `.btsd` model. The whole bkit suite: **1,749 assertions, all green.**

---

## Phase K12 — the package, the docs, the samples and the accuracy gates

Machine: 12 hardware threads, f64, numba's default 1 thread. **bkit 1.11.0 → 1.12.0.**

- **[docs]** `docs/bkit.md` (722 lines) — the reference: install, the protocol,
  every module, every estimator's signature and accessors, the traps, and a
  **Measured** table in which no number is quoted that was not run.
- **[docs]** `docs/bkit-tutorial.md` (699 lines, 17 sections) — the teaching
  path, from one estimator to the adult walk-through, built around the mistakes:
  the preprocessing leak, the group that straddles the split, inertia as a
  non-score, accuracy without a base rate, and an iterative fit that hit
  `max_iter`.
- **[docs]** `docs/bkit-architecture.md` **§16** — the loader boundary, what the
  gates measure, the `max_features` table, the six rejected hypotheses, the five
  defects, and what K12 leaves open.
- **[feature]** `samples/bkit/get_datasets.sh` — fetches adult, california
  housing, covertype and wdbc into `${BANTU_BKIT_DATA:-~/.bantu/datasets/bkit}`
  and verifies the **SHA-256 of the file each gate reads**, which for the two
  archives is the digest *after* decompression. **No dataset is committed**
  ([B25]'s method).
- **[feature]** `samples/bkit/datasets.b` — the four loaders over `arctic`.
  Adult's 48,842 × 15 in **76 ms**; the train and test frames are concatenated,
  coded, then split, because coding them separately gives the same string
  different codes and nothing complains ([K83]).
- **[feature]** Six runnable programs: `01_estimators.b`, `02_pipeline.b`,
  `03_selection.b`, `04_boosting.b`, `05_save_load.b`, `06_unsupervised.b`.
- **[feature]** Six accuracy gates, **every number read from a reloaded `.btsd`
  model** rather than from the one just fitted:

  | gate | target | measured |
  |---|---|---|
  | `gate_adult.b` — GBDT binary, 100 rounds, depth 6 | ≥ 87%, ≥ 0.92 AUC | **87.2612%**, **0.926854** |
  | `gate_california.b` — GBDT regression, 200 rounds | RMSE ≤ 0.50 | **0.453675** (R² 0.846) |
  | `gate_covertype.b` — forest, 50,000 rows, 25 × 7 trees | ≥ 85% | **88.5689%** |
  | `gate_cancer.b` — logistic regression in a scaled pipeline | ≥ 97% | **97.3684%** (AUC 0.997354) |
  | `gate_synthetic.b` — k-means centroids | 1e-6 | **8.67e-19** |
  | `gate_synthetic.b` — PCA against `eigh` of the covariance | 1e-8 | **8.33e-16** |

- **[design] The PCA gate as specified could not fail** ([K89]). `PCA.fit` *is*
  the SVD of the centred matrix, so [§13.1]'s "agrees with numba's SVD to 1e-10"
  passes at exactly 0.0 and would keep passing with the centring deleted. The
  gate that can fail is against the eigendecomposition of `X'X/(n−1)` — the
  route [§10] rejected as the implementation *because* it squares the condition
  number, which is exactly what a differential reference should be. Both are
  computed; the tautological one is reported as what it is.
- **[bug fix] A `Pipeline` forwarded `predict` and nothing else** ([K82]).
  `$pipe.predict_proba` read as **`null`** — an absent method is `null` in
  Bantu — so every metric that takes a score (`roc_auc_score`, `log_loss`,
  `average_precision_score`, `brier_score_loss`) was unreachable from the one
  place preprocessing belongs. `predict_proba`, `predict_log_proba` and
  `decision_function` now forward through one `_delegate`, and `predict` was
  refactored onto the same `_through($X)` so the methods cannot drift in which
  steps they transform through. A final step that lacks the method is named:
  *"the final step "reg" is a Ridge, which has no predict_proba()"*.
- **[bug fix] [perf] The tree grower kept every node's histogram for the whole
  grow** ([K84]). The covertype gate did not slow down, it **failed** — a 7 MiB
  dataset exhausted numba's 2 GiB budget. The frontier is consumed with a read
  cursor and nothing released the consumed entry, so one tree at depth 30 over
  16,000 × 54 peaked at **1,239 MiB of live arrays**. One line, `$pend[$qi] =
  null`, takes that to **102 MiB** and 1,866 ms → **1,108 ms** (41% faster, the
  allocator having been recycling nothing) for a **byte-identical** tree.
- **[bug fix] The linear models validated in their constructors, not in the
  `_validateParams` hook** ([K85]), so `set_params({"alpha": -1})` was accepted
  on every one of them — and `GridSearchCV` never calls a constructor, so a
  malformed candidate would have been fitted and reported as a result. Six
  overrides over five shared validators. `Lasso` validates `this._rho()` rather
  than the dropped `l1_ratio` key, and re-validates after its factory replaces
  `params_`.
- **[bug fix] A refused `set_params` left the bad value behind** ([K86]). It
  wrote each value as it checked it, so a throw on the second key kept the
  first, and a single bad key kept the bad value. It now validates every key,
  snapshots `params_`, writes, runs `_validateParams()`, and **rolls back** on a
  throw.
- **[bug fix] Every mixture component started from the GLOBAL covariance**
  ([K87]) — for blobs of σ 0.6 standing 8 apart, ~20× too wide in every
  direction, when the k-means labels that seeded the means were right there.
  Each component now starts from **its own** cluster's covariance (a cluster of
  fewer than two keeps the global one, since a one-point covariance is
  singular). After **one** EM iteration: mean responsibility **exactly 1.0**
  against 0.9984 before, an exact 200/200/200 partition, weights exactly 1/3.
- **[test] That fix falsified a passing assertion, and the assertion was the
  thing that was wrong.** "Two EM iterations do not claim convergence" was true
  only because the old initialisation needed several iterations to undo itself.
  The claim moved to a fixture where the run really is cut short (200 uniform
  points, 4 components, `max_iter` 2 → not converged, −0.13251, against 15
  iterations → converged, −0.114763); the blob fixture now asserts that two
  iterations **are** convergence.
- **[design] `max_features` is the covertype story, and six other explanations
  were wrong** ([K88]). At 25 estimators and depth 30 on an identical
  40,001/9,999 split: `"sqrt"` 83.59% against scikit-learn's 86.47%, 0.33 87.84%
  against 88.37%, **0.6 88.57% against 88.69%**. Rejected on identical data: the
  trees themselves (154/507/1,478 leaves against 150/500/1,478), one-vs-rest
  (scikit-learn's own OvR beat its native multiclass), 256-bin quantisation
  (binned beat raw), refusing zero-gain splits (no effect at all), the bootstrap
  RNG (0.6312 distinct against 0.6321 theoretical), and one bootstrap shared by
  the K class-trees (implemented, ±0.4 points, reverted). The gap shrinking as
  the draw grows is the signature of scikit-learn's constant-feature rule; the
  **stronger** version of that rule was implemented and measured **worse** (a
  tree 1,277 → 1,400 leaves, the forest 0.5905 → 0.5803) and reverted, so the
  faithful bounded-retry version is [§16.6]'s open item rather than a guess.
- **[design] Leaf-wise growth loses on real data, and the design doc expected it
  to win.** On adult, 100 rounds: depth-wise at depth 6 scores **87.26% in
  2.84 s**, leaf-wise with 31 leaves **87.23% in 3.36 s** — a fraction of a point
  worse and 18% slower. Depth-wise stays the default; [§7]'s open item is
  settled by measurement.
- **[test]** `tests/bkit_base_test.b` 61 → **79** (a `_ThreshClassifier` and a
  `_Fussy` double, the pipeline's forwarded methods gated bit-identically
  against the bare last step, the rollback), `tests/bkit_linear_test.b` 135 →
  **176** (twelve constructor/`set_params` pairs, the Lasso case, and positive
  controls), `tests/bkit_tree_test.b` 229 → **232** (the grow under a lowered
  `nd_max_bytes`, calibrated both ways: it completes under 200 MiB with the fix
  and needs 2 GiB without), `tests/bkit_cluster_test.b` 143 → **152**.
- **[test] Every sample and every documented example now runs in CI** ([K90])
  (`tests/bkit_samples_test.sh`, registered in both `ci.yml` jobs; 37 s with no
  datasets on this machine, 67 run and 5 skipped). The six gates are skipped by
  name when `get_datasets.sh` has not been run, and the covertype gate needs
  `BKIT_RUN_GATES=1` on top of that because it takes 217 s. `tests/run_samples.sh`
  learned the same skips, so a full local gallery run does not quietly become a
  four-minute one.
- **[bug fix] Pointing that runner at the docs the first time failed 25 of 60
  blocks**, which is numba's [B5] correction a second time: a claim that the
  documented examples work is worth nothing until something executes them. Fixed
  in the docs, not in the runner — a shell command inside a ```bantu fence (now
  its own ```sh block); four blocks that were signature *listings* rather than
  code (now real calls with real arguments, which also documents the defaults);
  `$X_new`, `$grid`, `$back` and `$dict` used but never introduced;
  `train_test_split($X, $y, 0.2, true, $y)` **stratifying a continuous target**,
  which is an error the tutorial was teaching; `LinearSVC` and
  `KNeighborsClassifier` fitted to a continuous `y`, giving 120 classes and a
  `margin()` that refuses; and an `arctic.read_csv` example reading
  `col1, col2, col3` where a headerless frame is **`col0, col1, col2`** — the
  column names in the one block a reader would copy for their own CSV.
- **[docs]** `// EXPECT-RAISES` marks the three blocks that demonstrate a
  refusal (btorch's convention), and the two refusals that shared a block were
  split, because only the first statement of a raising block ever executes.
- **[feature]** `.gitignore` un-ignores `samples/bkit/`. `samples/*` stops git
  descending into the directory, so without it every file of the gallery would
  have been silently dropped from the commit that claims to add it — the fourth
  time that trap has been hit in this repository, and the first time it was
  caught before the commit rather than after.
- **[feature]** `bkit/package.json` 1.12.0: `docs` now lists all three
  documents, `samples: samples/bkit/`, and the engine floor re-verified with
  `bantu engine bkit` (implied 1.4.0 by `nd`, declared `>=1.4.0`).

**K12 IS COMPLETE, AND SO IS bkit.** 12 modules, 10,645 lines, 37 leaf
estimators and 2 composites, all 39 saving and loading bit-identically; 13 test
files and **1,820 assertions**, all green; six accuracy gates on real data, every
number from a reloaded model. What K12 found is the argument for its own
existence: **1,749 unit assertions all passed while the library could not finish
a job on real data** — four of the five defects were found by a sample reaching
for an accessor the tests had never called.

---

## Phase K13 — the constant-feature draw ([K91])

K12 closed with four open items. The first was the only one that was *work*
rather than a recorded finding, and this phase closes it.

- **[feature]** A constant feature no longer consumes a `max_features` slot.
  `TreeGrower.set_constant_retry` plus the forest parameter `constant_retry`
  (default **true**) implement scikit-learn's two behaviours: a feature found
  constant at an ancestor leaves the draw for good, and a draw of nothing but
  constants is extended until **one** splittable feature appears — one, not
  `max_features`, because the shortfall is regularisation and removing it
  entirely is the rule §16.6 measured and rejected.
- **[design]** No retry loop. A loop would consume a data-dependent number of
  random values and break [C4]; the same answer is a longer *prefix* of one
  permutation, so the draw is still exactly one `random(ncol)` a node. Known
  constants leave the draw by having 2 added to their uniforms, which sorts them
  past anything a fresh uniform can be.
- **[design]** Constancy is read off the node's own histogram — every feature's
  bins sum to the node's row count, so one bin holding all the rows *is*
  constancy. X is never re-read.

| covertype, 50,000 rows, 25 estimators, depth 30 | `constant_retry` false | true |
|---|---|---|
| `max_features` `"sqrt"` (7 of 54) | 83.5884% | **87.6688%** |
| `max_features` 0.6 (32 of 54) | **88.5689%** | 88.4388% |

  Both `false` cells reproduce K12's published numbers to four decimal places.
  **+4.08 points** where the draw is narrow — the classifiers' default — and
  −0.13 where it is wide. Against the matched scikit-learn forest at `"sqrt"`,
  bkit moves from 2.9 points behind to **1.2 ahead**. Cost: 2.3x the fit at
  `"sqrt"`, 1.6x at 0.6, which is the bigger trees the rule was always meant to
  grow plus ~86 µs a node for the constancy test.

- **[perf]** Two numba defects the measurement exposed, both fixed at root
  rather than worked around in Bantu. The first fit looked **5.9x** too slow and
  the new code was not the cause: [N44], an axis reduction refusing its fused
  path when the innermost remaining axis is narrower than 8 — and a histogram's
  count channel is 3 wide (**8.4x**). Then [N45], `nd_take` costing 165 µs on
  that histogram however little it gathers (**8.9x**, and **10.8x** on an MNIST
  minibatch). The fit went 34.3 → 15.9 → 11.2 s on the calibration case with the
  node count and the accuracy unchanged at every step, which is how you know all
  three changes were performance and none of them behaviour.
- **[test]** `tests/bkit_tree_test.b` 232 → **251 assertions**; the suite 1,820 →
  **1,839**, all green. The fixture that separates the policies is 20 features of
  which one carries the signal: with `max_features` 1 the plain draw splits the
  root on 1 seed in 20 and the constant-aware draw on 20 of 20. Also asserted:
  a node with nothing splittable stays a leaf under both (scikit-learn's
  termination guard), known constants are never drawn, the children inherit
  exactly the constants their parent *drew*, and a node past `max_depth` learns
  nothing because it drew nothing.
- **[test]** `samples/bkit/gate_covertype.b` takes `BKIT_COV_MF` and
  `BKIT_CONST_RETRY`, so the four rows above are re-runnable rather than quoted.
  The roadmap's standing rule is that the draw is not changed without re-running
  that gate, and a measurement nobody can re-run is an anecdote.
- **[docs]** Architecture §17 (six subsections) and [K91]. §16.3's table is
  labelled as the BEFORE, since its first conclusion no longer holds: `"sqrt"`
  was "simply worse" by five points and is now worse by 0.8.

---

## The two binning hooks are exempt on the record (2026-12-16)

- **[test]** `tree_bin_at` and `tree_bin_bytes` are registered kernels no `bkit/` source calls, and
  K1 had already written down why: they exist for the tests, not for callers. The exemption is now
  **data in a gate** (`tests/package_surface_test.sh`) rather than a sentence in a document, so a
  kernel added without a wrapper fails a test instead of waiting for an audit. Nothing about the
  kernels changed. [K92]
- **[bug fix, interpreter]** Found while auditing this: the ten `tree_*` kernels had **no entry in
  the engine floor table**, so `bantu engine bkit` listed 69 of the builtins bkit calls and none of
  the eight `tree_*` ones across 41 call sites. Its derived floor was right by coincidence —
  `tree_*` shipped in the same release as `nd`. Fixed in the interpreter; see the root CHANGELOG and
  `docs/ecosystem-architecture.md` E26.
