# bkit — Roadmap

Classical machine learning for Bantu: scikit-learn's shape with an
xgboost/lightgbm-class gradient-boosting implementation inside it. The public
API is pure Bantu; the atoms are numba's `nd_*` plus a new `tree_` family.

Design: [`../docs/bkit-architecture.md`](../docs/bkit-architecture.md).
Decisions: [`DECISIONS.md`](DECISIONS.md). Ecosystem context and ordering:
[`../docs/ecosystem-architecture.md`](../docs/ecosystem-architecture.md)
(stage 3).

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done (feature **and**
differential **and** stress green)

**Every phase is gated by six tiers, all green before it advances:**

| tier | proves | form |
|---|---|---|
| 1. feature | every estimator does what it claims, including its failure modes | `tests/bkit_*_test.b`, ending `RESULT: ALL GREEN` |
| 2. **differential** | the answers are *right* — scikit-learn / LightGBM reference values embedded in the test | hand-computed small cases; closed forms where they exist |
| 3. **protocol** | every estimator satisfies the [C1] contract, including `clone()` isolation | one table-driven test over every estimator in the package |
| 4. stress | survives size, repetition, abuse | 1M×100 fit, 10,000 trees, degenerate and all-`NaN` columns |
| 5. regression | nothing else broke | the whole existing suite on the same build |
| 6. sanitizers | no latent memory defect | ASan + UBSan over the full bkit suite |

Tier 3 is new to this project. A protocol with eleven implementers fragments
silently, so it is enumerated and asserted rather than trusted.

**Three rules carried from btorch, and they apply here too.**
1. Never assert on a stringified number — `str()` gives six significant digits.
   Use `nd_allclose` or a tolerance.
2. Never use the C-style `for` above 100,000 iterations — `evaluator.hpp` caps
   it at `safety < 100000` and exits **silently**. Use `while`.
3. **A falling training error proves nothing.** An overfit tree reaches zero
   training error with a wrong split rule. Correctness comes from tier 2.

**Prerequisite:** ecosystem stage 2 (the `bantu` engine field) must land first.
`bkit` ships the first new native family since that gap was found, and it is
the first package that would hit the trap in the wild.

---

## Phase K0 — Tracking docs
- [x] `docs/bkit-architecture.md`
- [x] `bkit-suite/ROADMAP.md`, `DECISIONS.md`
- [x] `bkit-suite/CHANGELOG.md`

## Phase K1 — `base.b`, the estimator protocol

Deliberately tiny and deliberately first: `btext` depends on this file alone
([E12]), and every later phase implements it.

| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| `Estimator` base | `fit`/`predict`/`get_params`/`set_params`/`clone`, plus `fit_transform`/`score`/`_check_fitted` provided in terms of `this` | each method present; calling an unimplemented one raises **by name** | — | [x] |
| `clone()` per estimator | no reflective constructor in Bantu, so each writes its own ([K3]) | a cloned estimator is unfitted and shares no array with its source | 1,000 clones leak 0 bytes | [x] |
| `Pipeline` | a list of `(name, estimator)`; `fit` chains `fit_transform`, `predict` chains `transform` | a 3-stage pipeline equals the hand-written composition exactly | 50-stage pipeline | [x] feature + exactness; the 50-stage stress belongs with K6's `ColumnTransformer` |
| **protocol test harness** | table-driven over a registry of every estimator | tier 3's mechanism, written here so later phases inherit it | — | [x] in `base.b`, so every phase inherits one definition of the contract |

**K1 found a language bug, fixed in the interpreter.** A class from an included
file could be **inherited from but not instantiated**: `extends` resolves a
parent against the global class registry, while `new X()` resolved it against
the scope — and a class declaration binds its name where it appears, which for
an included file is that file's own environment. So `class Ridge extends
Estimator` worked and `new Estimator()` said `Undefined variable`. A name after
`new` now resolves against the registry too, gated on the keyword so the
factory pattern is untouched. Regression: `tests/lang_class_include_test.b`.

## Phase K2 — `preprocess.b`

| Item | Feature test | Status |
|---|---|---|
| `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` | `inverse_transform(transform(x)) == x` to 1e-12; zero-variance column does not divide by zero | [x] one shared `transform` for all four ([K11]); the round trip holds on a constant column too ([K15]) |
| `OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder` | unseen category at transform time raises by name, or maps to a documented slot under `handle_unknown` | [x] via `nd_searchsorted`, which answers "is this category known" in the same call ([K13]) |
| `SimpleImputer` (mean/median/most_frequent/constant) | an all-`NaN` column raises rather than producing `NaN` statistics | [x] mode and median by run-length on the sorted column, so neither needs a `nanmedian` kernel ([K16]) |
| `PolynomialFeatures` | column count and ordering match a reference enumeration | [x] the test asserts the list of NAMES for the small cases, and the width against the closed form over twenty (d, degree) pairs |
| `Normalizer`, `Binarizer` | — | [x] |

**Gates, all green:** `tests/bkit_preprocess_test.b` 174 assertions (tiers 1, 2, 4),
`tests/bkit_protocol_test.b` 32 assertions (tier 3, package-wide). Measured on
an M-series Mac: 100,000 × 20 `fit_transform` in **75 ms**, 50,000 × 4 ordinal
encode with 200 categories in **44 ms**.

**The suite was mutation-tested.** Thirteen independent breakages of
`preprocess.b` were each shown to turn it red — the zero-scale guard, the `NaN`
refusal, the feature-count guard, the polynomial bias position, `ddof=1`, a
silently-coded unseen category, `>=` for `>`, `MinMaxScaler`'s range offset, a
`clone()` returning `this`, mode ties, the median's middle index, a one-hot
inverse claiming category 0, and the polynomial advance rule.

That battery found **two defects of its own**, which is the argument for running
one at all:
* an assertion whose own expression throws took the process down and hid
  everything after it, so one mutation reported one failure — fixed with the
  `safe_ok` wrapper;
* one mutant of the combination advance rule **hung** the interpreter for four
  minutes with no output. The emit loop is now bounded by the exact combination
  count and raises when it is passed, so the same mutant fails in milliseconds
  with the reason named. A hang is a worse failure than a wrong answer.

The protocol test stays green under ten of the thirteen, which is correct rather
than a gap: tier 3 asserts the *contract*, and a scaler with wrong arithmetic
satisfies the contract perfectly. The two it does catch are the two that break
the contract itself.

**Two things K2 changed about the plan.**
1. **Tier 3 moved to its own file** ([K17]). The registry has to name estimators
   from every module, so wherever it lives that file includes all of `bkit` —
   and `base.b` is small precisely so `btext` can depend on it alone ([K7]).
   `tests/bkit_protocol_test.b` carries the registry; `bkit_base_test.b` keeps
   the doubles that prove the mechanism, including the one that forgets
   `clone()`.
2. **Each registry entry brings its own `X` and `y`.** One shared matrix cannot
   serve the package: `LabelEncoder` takes a single label column, the encoders
   need repeated categorical values rather than 40 distinct floats, and a
   regressor needs a `y`.

## Phase K3 — `selection.b`

| Item | Feature test | Status |
|---|---|---|
| `train_test_split` (stratified option) | **seeded via `nd_seed` only** ([C4]); same seed → identical split, twice | [x] returns a named dict, not four positionals ([K23]); the rare-class floor and cap are exercised at the fractions where they fire |
| `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit` | folds partition exactly: every index once, no overlap; stratified preserves class ratios to ±1 | [x] plus the rotation that keeps the **folds** balanced and not only the classes ([K22]), and `partitions()` on the protocol so `TimeSeriesSplit` is not an exemption ([K20]) |
| `cross_val_score`, `cross_validate` | **clones before every fit**; a test asserts the source estimator's coefficients are unchanged afterwards ([K2]) | [x] the source is asserted unfitted *and* never to have seen a row |
| `GridSearchCV`, `RandomizedSearchCV` | the reported best score equals a hand-run refit at those params | [x] to 1e-15, and so does **every** candidate's reported mean |

**Gates, all green:** `tests/bkit_selection_test.b` 117 assertions (tiers 1–4),
`tests/bkit_protocol_test.b` grown to 39 (both protocols). 50,000-row shuffled
5-fold split in **13 ms**, with coverage and overlap verified across all 50,000
rows.

**Fourteen mutations, four of which initially passed.** That is the case for a
battery rather than a careful read:
* re-splitting per candidate was **unfalsifiable** against an unshuffled
  splitter — two `split()` calls return the same folds — so the test now fits
  with `KFold(shuffle=true)` and reproduces the folds by re-seeding;
* sampling with replacement survived one lucky seed (4-of-5 distinct happens
  19% of the time); the check now runs ten;
* removing the shuffle from `train_test_split` passed everything about sizes,
  disjointness, coverage and reproducibility, since all of it holds unshuffled;
* removing the rare-class floor passed because at `test_size=0.5` a 2-member
  class already rounds to 1 and the floor never fired.

**Two of the test's own expectations were wrong, not the code.** A guessed
optimum held for a coarse grid and failed for a finer one; it is now the argmax
of a hand-recomputed table, which is the property a search actually owes. And a
400-byte residue after 200 splits was read as a leak — it is exactly one
5-fold split of ten rows, still referenced by the loop variable.

## Phase K4 — `metrics.b`

| Item | Feature test | Status |
|---|---|---|
| classification: accuracy, precision, recall, F1 (micro/macro/weighted), confusion matrix, `classification_report` | against hand-computed 3-class cases; zero-support class does not divide by zero | [x] all of them views of **one** confusion matrix ([K26]), so the zero rule lives in one place ([K27]); the matrix orientation is asserted cell by cell, because transposing it silently swaps precision and recall |
| `roc_auc_score`, `roc_curve`, `precision_recall_curve`, `average_precision` | ties in score handled by the trapezoid rule, asserted against a hand case | [x] and the AUC is asserted **unchanged when two tied samples swap places**, which is the property tie handling actually buys. AP is the **step sum**, not the trapezoid — a different number on the same curve, asserted to differ ([K28]) |
| `log_loss`, `brier_score` | clipped at `eps`, so a confident wrong prediction is finite, not `inf` | [x] `−ln(1e-15) = 34.5`, and a larger `eps` asserted to clip harder; binary and multiclass |
| regression: MSE, RMSE, MAE, R², MAPE, explained variance | R² on a constant target is defined (or raises) rather than `0/0` | [x] R² **raises**, matching `base.b`'s `score()`; MAPE **clamps** instead, and the asymmetry is argued ([K30]) |
| ranking: NDCG, MRR | — | [x] single query or batch, with `k` |
| **move `ds.accuracy` here**, alias left in btorch ([C5], [E14]) | the btorch alias still works and warns once | [x] **deviated, with the reason recorded** ([K25]): the metric moved, the *delegation* did not. btorch is 1.0.0 and gated on MNIST accuracy; bkit is 0.x. A **differential test** keeps the two from drifting |

**Gates, all green:** `tests/bkit_metrics_test.b` 123 assertions. 200,000 rows
over 10 classes in **49 ms**, with `trace/n` asserted equal to `accuracy_score`
so the bincount encoding is checked at a size no hand case reaches.

**Every reference value is derived independently of the implementation** — the
3-class matrix written out cell by cell, the tie-handled AUC cross-checked
against the **Mann–Whitney statistic** (a wholly different route to 0.625), R²
and explained variance against scikit-learn's documented example, `log_loss`
against −ln(1e-15), NDCG term by term from DCG and IDCG.

**Sixteen mutations, all sixteen caught** — no gaps this time, which is what the
earlier phases' gaps taught the test to assert: the *property* (order-invariance
of the AUC) rather than only the value.

**Two of the test's own expected values were wrong, not the code.** The NDCG
reference was remembered as 0.9481156, which is that example's published figure
under the **linear** gain convention — a different metric with the same name.
The exponential gain scikit-learn defaults to gives 0.9488107.

## Phase K5 — `linear.b`

| Item | How | Status |
|---|---|---|
| `LinearRegression` | ~~normal equations via numba's `lstsq`; `solve` for well-conditioned~~ **`lstsq` always** | [x] **the "`solve` for well-conditioned" half was wrong and is now measured, not argued** ([K31]): `XᵀX` squares the condition number, and on a degree-9 polynomial design the normal equations came out a **million times** less accurate — 2.8e-3 against 1.2e-9 — for 34 ms saved once per fit |
| `Ridge` | ~~closed form with the penalty on the Gram matrix~~ **augmented least squares** | [x] same reason ([K32]): `√α` rows stacked under the design give the identical solution, never form the Gram matrix, and exclude the intercept **by construction** |
| `Lasso`, `ElasticNet` | coordinate descent with a convergence tolerance **and an iteration cap that warns when hit** | [x] the warning goes to **stderr**, because one a pipeline's stdout can swallow is one nobody reads; it does not raise, since hitting the cap on hard data is normal ([K33]) |
| `LogisticRegression` | IRLS or L-BFGS; multinomial via softmax | [x] **binary IRLS, multiclass one-vs-rest** ([K34]). Softmax needs a general optimiser — its Hessian is `k·p × k·p` — which is a phase of its own. What OvR costs is *calibration*, not accuracy, and the test makes the approximation visible |
| `SGDClassifier`/`SGDRegressor` | one pass per epoch, `nd_*`-vectorised | [x] **mini-batch**, which is what those two phrases together can mean ([K35]). Asserted by the property that matters: it reaches `LinearRegression`'s closed form to 9.7e-11. `learning_rate` is explicit and its default is **not** coupled to `alpha` ([K36]) |

**Gates, all green:** `tests/bkit_linear_test.b` 135 assertions,
`tests/bkit_protocol_test.b` grown to 49. 20,000 × 20: LinearRegression 31 ms,
Ridge 30 ms, Lasso 28 ms, LogisticRegression 356 ms in 11 IRLS iterations.

**A real bug, and the language behaviour that hid it.** `Lasso` was applying
**no L1 penalty at all** and reporting a clean convergence: `_Lasso.init`
replaced `params_` without `l1_ratio`, so `fit` read `null` — and in Bantu
`alpha * null` is **0**, silently. It ran as pure L2 and produced *zero*
sparsity where `ElasticNet(α, 1.0)` zeroed 8 of 10 coefficients. Fixed twice
over: the ratio now comes through an overridable `_rho()`, **and** `alpha` and
`l1_ratio` are type-checked, so the whole class of "missing key meets
null-as-zero arithmetic" raises with a message.

**Twenty-three mutations, four of which initially passed**, every one a
property asserted in shape but not in substance:
* a **hard** threshold kept the sparsity and lost the shrinkage — the test now
  compares against least squares on the support Lasso *selected*;
* returning `mean(y)` as `ElasticNet`'s intercept passed, because nothing
  checked the intercept against a known value;
* penalising SGD's intercept passed, and asserting it needed the **mechanism,
  not a metric**: with 90/10 classes the bug *raises* accuracy from 90.3% to
  96.7%;
* hardcoding `power_t` passed, because the two fits compared drew **different
  mini-batch shuffles** from the global RNG — the assertion was measuring RNG
  variation. It re-seeds before each fit now.

**Writing a test found a design weakness, and then a second, deeper one.**
First: `SGDRegressor` learned its intercept by descent from 0 while the step
decayed as `1/(1 + η₀·α·t)`, so a strong penalty throttled exactly the
parameter with furthest to go — at `α = 5` on a target centred at 50 it reached
**37.1** after 600 epochs, still climbing. Centring `X` and `y` fixed that
intercept.

But centring only *moved* the problem: the schedule itself was wrong ([K36]).
At `α = 2` the classifier's intercept read −0.754 at 400 epochs, −0.938 at
4,000 and **−1.046 at 20,000**, still moving, against IRLS's **−2.069**. The
step size is now a function of `t` alone unless `"optimal"` is asked for, and
the same fit reaches **−2.031 in 400 epochs**. Choosing between `"invscaling"`
and `"constant"` was settled by measurement: identical on clean data given the
epochs, but invscaling is **nearly four times closer on a noisy target**, and
real targets are noisy.

## Phase K6 — `Pipeline` + `ColumnTransformer` ✅

`ColumnTransformer` is the only part of `bkit` that touches `arctic`
([§9 of the design doc]) — and it does so by **duck-typing**, not by including
it, so `arctic` is an *optional* dependency and bkit works fully without it
([K37]).

| Item | Feature test | Status |
|---|---|---|
| `ColumnTransformer([[name, est, cols]], remainder)` | the composition equals the hand-written slice-and-concat to 1e-12, with the same column order | [x] exactness is the central gate; a merely plausible composition is the failure worth building against |
| columns by index, by arctic name, or mixed | both resolve to integer positions against one materialised matrix before any transformer runs | [x] one code path after resolution, so the frame case cannot drift from the array case ([K37]) |
| `remainder` = `drop` \| `passthrough` | the passthrough block is X's own columns in **ascending** index order | [x] |
| `output_ranges()` / `n_features_out()` | `[name, start, stop)` per spec, so a one-hot block is attributable | [x] widths are *learned*, so both require a fit ([K41]) |
| `"<name>__<param>"` in `set_params` | an unknown key raises; a grid search must not score a config it never tried | [x] same refusal as `Pipeline` ([K24]) |
| deep `clone()` | fitting a clone leaves the original unfitted, and the column *list* is copied too | [x] lists are shared by reference in Bantu, so a shallow clone would leak |
| a reordered frame at transform time | refused, naming both column lists | [x] the silent-wrong-answer case this exists to prevent ([K40]) |
| **50-stage `Pipeline`** (deferred here from K1) | shape preserved, output still exactly standardised, `set_params` reaches the fiftieth step | [x] |

**Gates, all green:** `tests/bkit_compose_test.b` (tiers 1, 2, 4),
`tests/bkit_protocol_test.b` grown to **38 registry entries** with three
`ColumnTransformer` modes — the protocol does not know it composes, which is the
point of putting it there.

**Not built, and why:** `make_pipeline` / `make_column_transformer` (sklearn's
auto-naming conveniences). They would add surface without adding capability, and
auto-generated step names make `"<step>__<param>"` addressing harder to predict,
not easier. `FeatureUnion` is a `ColumnTransformer` whose every spec names all
columns, so it is already expressible.

## Phase K7 — `tree.b` and the `tree_` native family ✅

The first native work in this package. Five kernels; the binned matrix is an
**opaque handle**, not an `NdArray` ([K1] in DECISIONS).

| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| `tree_bin` | bins from the **sorted distinct** values, ≤256; `NaN` to a dedicated bin, the highest | 7 distinct → 7 bins, constant → 1 bin, `NaN` → highest; binning is monotone | 200000×50 binned is **exactly 10,000,000 bytes** = n×f, not 8× | [x] ([K47]) |
| `tree_hist` | the hot loop: byte load + 3 float adds per cell | **bit-identical** to a pure-Bantu triple loop over the same bins, not merely close | 10M cells | [x] |
| `tree_best_split` | regularised gain scan, a running prefix, **two passes per feature** for the NaN direction | matches a brute-force Bantu reference over all (feature, bin); the chosen cut equals the argmax of a hand-computed **Gini** table, ratio 4.0 | **`h→0` with `λ=0` must not win — the danger is `+inf`, not `NaN`** | [x] ([K44], [K45]) |
| `tree_partition` | stable index partition; `bin = -1` is the missing-vs-present split | left ∪ right = parent, disjoint, order preserved, every left row's bin ≤ the cut | — | [x] |
| `tree_predict` | traversal over `[n_nodes, 7]`, **raw-value thresholds** | leaf values and `NaN` routing per node; malformed trees refused, cycles raise | large node array | [x] ([K46]) |
| `DecisionTreeClassifier`/`Regressor` | over the above, `g = −y`, `h = 1` | the gain **is** variance reduction and **is proportional to Gini**, both asserted; leaf = mean; `λ` shrinks it | depth-50 on 600 distinct rows; single-sample leaves | [x] ([K42]) |
| **register `tree_` in `kNativeFamilies`** | `types.hpp`, so an unbound `tree_*` self-diagnoses ([B21]) | an unbound name names the family | — | [x] |

**Where the kernels live.** Their own file (`tree_native.hpp`), their own prefix,
their own registration function — but **numba's translation unit**. Every kernel
reads an `NdArray`'s raw storage; crossing the deliberately narrow
`ndarray_api.hpp` wall would mean exporting X as a flat `std::vector<double>`,
which for 1M×100 is **800 MB of copy** to feed kernels whose entire purpose is to
replace those doubles with one byte per cell. Sharing the TU also gets them the
`-O3 -ftree-vectorize` that `ndarray_native.cpp` alone is built with — which the
histogram loop is the reason for. The family is separate; the compilation unit is
shared, for a measured reason.

**Not done, and recorded rather than faked:** true multiclass Gini needs the gain
summed over K histograms *before* the argmax, i.e. a `tree_best_split` that takes
a list. Multiclass is one-vs-rest here, which is a real difference from
scikit-learn and is documented as one ([K43]). The list form is a K8 item.

## Phase K8 — `ensemble.b` — **the headline**

| Item | How | Status |
|---|---|---|
| **`GradientBoostingClassifier`/`Regressor`** | histogram-based over the **shared** grower; histogram subtraction landed in K7 | [x] |
| objectives | `squared_error`, `logistic`, `softmax` (one tree per class per round), `poisson` | [x] |
| the hessian | **not** clamped at 1e-16 — that was measured to be harmful ([K58]); only negative and `NaN` are corrected, and a zero goes to the guards | [x] |
| missing values | `NaN` to its own bin; each split learns a default direction, used for unseen `NaN` at predict time | [x] |
| early stopping | on a validation fold split **before binning**, with `n_iter_no_change` and `tol` | [x] |
| row / column subsampling | `subsample`, `colsample`; seeded via `nd_seed` alone, no estimator carries RNG state | [x] |
| `feature_importances_` | gain and split count, recorded as a grower side output ([K57]) | [x] |
| `RandomForestClassifier`/`Regressor` | bootstrap + **per-node** feature sampling, over the same grower | [x] |
| feature sampling, per node not per tree | a forest redraws the candidate set at every split ([K63]); per-tree sampling is a random *subspace* ensemble and scored R² 0.66 where this scores 0.995 | [x] |
| `max_features` defaults by task | every feature for a regressor, `sqrt(f)` for a classifier — scikit-learn's split, and the measured reason for it | [x] |
| `ExtraTrees*` | random split thresholds, via one optional `cuts` argument to `tree_best_split` ([K65]) — **not** the `_chooseSplit` override [K61] chose, whose stated reason for rejecting a kernel argument was itself wrong | [x] |
| permutation importance | `selection.b`, beside `cross_val_score` — model-agnostic, needs `score()` and nothing else. **Does not refit** ([K66]): that is the definition, not an optimisation | [x] |
| leaf-wise growth (`max_leaves`) | one swap into the queue head, inside the shared grower ([K67]). With the cap unset the two policies predict **bit-identically** while building different node arrays — ordering, not the model | [x] |

**K8 is split along the roadmap's own rows**, and all but two are done: the
boosters, the four objectives, stopping, the subsamples, the importances, the
random forests and ExtraTrees. Gated by `tests/bkit_ensemble_test.b` (175
assertions) and `tests/bkit_tree_test.b` (188), with four mutation batteries
behind them — 19 booster mutations (18 caught, 1 equivalent), 12 `tree_` kernel
mutations (12 caught), 10 forest mutations (10 caught) and 7 ExtraTrees
mutations (7 caught).

**K8 is complete.** Every row is built and gated, behind seven mutation
batteries: 19 booster (18 caught, 1 equivalent), 12 `tree_` kernel (12), 10
forest (10), 12 ExtraTrees (12), 9 permutation importance (9), 9 leaf-wise and
parameter validation (9).

## Phase K9 — `cluster.b`, `decompose.b`

| Item | How | Status |
|---|---|---|
| `PCA`, `TruncatedSVD` | the SVD of the **centred** matrix, never the covariance — the Gram matrix squares the condition number ([K69]). Agreement with numba's SVD asserted to 1e-10 rather than reimplemented | [x] |
| singular-vector signs | pinned by scikit-learn's rule with a lowest-index tie-break, so two runs agree; gated through `transform`, since `U` is not exposed | [x] |
| `n_components` as a fraction | a **variance target**, resolved at fit — so the request and the resolved count are separate fields | [x] |
| `KMeans` | k-means++ init seeded from `nd_seed` alone; one GEMM per assignment step (4000×6 into 8 clusters, 3 restarts: **69 ms**); empty clusters **relocated**, not dropped | [x] |
| `DBSCAN` | chunked neighbour search — the constraint is memory, not speed: a full matrix at n = 10,000 is 800 MB, where chunk = 256 peaks at 8 MB. Expansion is **level-synchronous over a frontier**, not over a point-at-a-time stack ([K71]): a whole level's reach is one chunked distance pass, so the interpreter loop runs once per BFS level and not once per edge | [x] |
| DBSCAN terminates | the newly-claimed set is `reached AND still unlabelled`, and the second half is a **termination** argument, not an optimisation — `reach` reports the frontier's own rows at distance zero ([K71]). Gated on a 1500-point chain whose cluster is 1499 hops across, half again Bantu's call-depth cap | [x] |
| `GaussianMixture` | EM through the **Cholesky**, never `Σ⁻¹` — checked against the route it refuses, with `inv` and `slogdet`, to **5.7e-14**; `reg_covar` not optional, because a collapsed component has an unbounded likelihood | [x] |

**K9 is complete.** Gated by `tests/bkit_decompose_test.b` (44 assertions) and
`tests/bkit_cluster_test.b` (**143**), behind three mutation batteries: 12
decompose (12 caught), 12 KMeans (11 caught, 1 equivalent) and 26 DBSCAN /
GaussianMixture (26 caught, three of them only after the gates that let them
through were replaced — [K71], [K72]). `tests/bkit_protocol_test.b` carries **64**
registry entries.

Design in [`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §10,
written before any of it.

## Phase K10 — `neighbors.b`

| Item | How | Status |
|---|---|---|
| `KNeighborsClassifier` / `Regressor` | the search is a **chunked GEMM, not a tree**: a tree's per-node work is interpreted, and brute force's `fit` is `O(1)` where a tree build is `O(n log n)` *interpreted* operations ([K73]). `uniform` and `distance` weights, `kneighbors()` returning distances and indices | [x] |
| the measurement, not the estimate | §11.1's own arithmetic was **wrong by 7×** and its conclusion overstated: the **selection is 87%** of a query (848 µs of 961 at `n = 4,000`), not the distance (129 µs), because a `K = 10` GEMM is bandwidth-bound ([K73]). The per-query figure is now printed and bounded *in the test* | [x] |
| `nd_argpartition`, asked for with a number | ten `nd_argmin` passes cost 145 µs against `argsort`'s 848 — 5.8× on 87% of the work. Numba ask, not a preference | [ ] |
| the shared numerics move to `base.b` | `sqdist`, `rowsq` and `logsumexp_rows`: `cluster.b` delegates, so [K70]'s brute-force gate covers both callers, and a numerically delicate function stops having two implementations | [x] |
| `GaussianNB` / `MultinomialNB` / `BernoulliNB` | one log-posterior, never a product of probabilities — gated on a 400-token fixture where `exp()` of the log-likelihood **is exactly zero**, so a model forming the product would argmax over zeros. Each likelihood checked against an independent **triple loop**, not a rearrangement | [x] |
| `var_smoothing` and `alpha` proven load-bearing | not asserted to exist — asserted to *matter*: with `var_smoothing = 0` the same constant-column fixture gives a **non-finite** likelihood, and with `alpha = 0` one unseen token makes a whole class impossible and flips the answer ([K75]) | [x] |
| `BernoulliNB`'s absent-feature term | gated **two ways**: at the all-zero row the likelihood *is* `Σ log(1−θ)` exactly, where Multinomial's is exactly the log prior — so the two models' difference there is a **closed form**, not an observation. Plus a fixture where it changes the predicted class | [x] |
| `priors` | a list parameter, validated for type at construction and for length and sum **at fit**, since the class count is not known before then ([§10.3]'s split). It is also the case where [K74]'s `clone()` dict copy stops being equivalent, now asserted | [x] |
| `LinearSVC` | the L2-regularised **squared hinge by Newton over the active set**, where a Newton step **is** `_weighted_ridge_solve` ([K32]) — so neither SMO nor hinge-via-SGD, and the design says why ([§11.8]). One `lstsq` per iteration; 4000×20 in **10 Newton steps, 90 ms, 99.75%** | [x] |
| stationarity as the first gate | `‖∇f‖` at the returned `w`, computed by an **independent loop**, is **1.7e-15** against 436 at the origin. Plus optimality by perturbation — the objective is convex, so a point no perturbation improves *is* the global minimum — and a coarse grid that beats nothing | [x] |
| the two-point closed form | points at ±1: `w = (1, 0)`, `b = 0`, margin exactly **2**, matched to 1e-5 | [x] |
| the line search, and the iterate it rules out | monotone descent asserted at **every** accepted iterate; removing the line search turns that red. The iterate is the empty active set, where the solve returns `w = 0` and everything becomes active again ([§11.8]) | [x] |
| `C` and the margin — **the design had this backwards** | it said raising `C` must not decrease the margin. Measured: `‖w‖` 0.358 → 0.872 and margin 5.59 → 2.29 as `C` goes 0.01 → 100, so `C` buys fit at the price of margin. The assertable statement is `‖w‖` **non-decreasing** and hinge loss non-increasing ([K76]) | [x] |
| the tolerance is **relative** | and the fixture that proves it is **ill-conditioned**, not merely large: at columns of 1e-6/1/1e6 the gradient plateaus at **0.22 absolute** while being 4e-16 relative, so an absolute tolerance could never be met ([K76]) | [x] |
| multiclass is one-vs-rest | the choice [§6.5] made for logistic regression, and a documented difference from a true multiclass SVM ([K34], [K43]) rather than a claimed match. `margin()` **refuses** a one-vs-rest fit instead of returning a number nobody can interpret | [x] |

**K10 IS COMPLETE** — kNN, the three naive Bayes models and `LinearSVC` — gated
by `tests/bkit_neighbors_test.b` (**192 assertions**) behind three batteries: 23
mutations for kNN (22 caught, 1 equivalent, [K74]), 25 for naive Bayes (25
caught, [K75]) and 22 for the SVM (22 caught, [K76]). **70 mutations, 69 caught,
1 equivalent.**

**Every miss across K9 and K10 was one mistake**: a fixture on which the right
answer and the wrong answer are the same number. Eight instances now ([K72],
[K74], [K75], [K76]) — separated blobs where every restart finds the same
optimum, uniform weights where the weight sum *is* `k`, labels that *are* their
own codes, a NaN fixture that raised while being constructed, `alpha = 0`
sending *both* classes to `−inf` so the argmax's tie-break hid the error,
Bernoulli fixtures already binary so binarising was a no-op, and an absolute
gradient tolerance that is indistinguishable from a relative one until the data
is ill-conditioned. The habit that follows: **assert the fixture's own
precondition**, so a gate that has stopped discriminating says so.

**And two of §11's own claims were wrong, both corrected against measurement
rather than left in place**: the kNN cost estimate (17 µs for what is 129 µs,
and the *selection* is 87% of a query, [K73]) and the direction of the `C`/margin
relationship ([K76]).

Design in [`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §11,
written before any of it.

## Phase K11 — `persist.b`

`.btsd` with `kind: "bkit.estimator"` ([C3]). **A loaded model predicts
bit-identically to the model that was saved.**

| Item | How | Status |
|---|---|---|
| the container is **btorch's, extended** | [C3] says the twelve load-failure messages should not be written thrice, so `btorch/serialize.b` gains an optional `kind` and `spec` and `bkit` reuses it. A file written without `kind` reads as `"btorch.module"`, so every checkpoint predating the field stays loadable and the format version does not move | [x] |
| `persist.b` is the only file that knows `btorch` exists | so `btorch` is an **optionalDependency**, exactly as `arctic` is for `compose.b` ([K37]). Includes are per-file, so a user who never imports `persist.b` never loads an autograd engine | [x] |
| the state contract | `_state()` / `_restore()` per estimator, because Bantu has **no field enumeration** — measured, `keys(obj)` returns `[]` — so a reflective dump is impossible, not merely unwise. Parameters are *not* in it: `get_params`/`set_params` already carry them uniformly | [x] |
| the registry is the **coverage list** | 37 zero-argument factories, and the test asserts every registered name has a round-trip case. Zero-argument because the 37 constructors disagree about their shape, and a signature-matched table would be 37 chances to transpose two parameters in the one path whose job is fidelity | [x] |
| **the JSON header was lossy, and fixing it came first** | `json.stringify` wrote non-integral doubles at **six significant digits**, integral doubles above 2^63 through an undefined `(long long)` cast, and `NaN`/`inf` as text JSON has no syntax for — while `json.parse` returned `null` for any subnormal. A `tol` of 1e-9 would have come back a different number ([K77]) | [x] |
| part 1: preprocess + linear | 18 estimators, 19 round trips, all **bit-identical**. One pair on `_ScalerBase` covers four scalers; one on `_LinearModel` covers six models | [x] |
| part 2: trees, ensembles | the node arrays — **and not the bin edges**: `predict` is `tree_predict(nodes_, X)` and a node's threshold column holds **real feature values**, so a saved tree scores raw data without the binning it grew from. Just as well, since the binned matrix is deliberately not an `NdArray` ([§8.3]) and could not have been saved anyway ([K79]) | [x] |
| the three packing shapes, once | `pack_list` / `pack_nested` / `pack_opt` in `base.b`, beside `sqdist` and `logsumexp_rows`: a list of arrays, a list of **lists** of them (a booster's rounds, a forest's trees), and an array that may legitimately be null — **omitted** rather than written empty, because absent and empty are different states | [x] |
| every length in the spec | never inferred from which keys exist: inferring would load the first `n` entries it found and report a model with fewer trees than it was saved with, which predicts, scores and is wrong. Gated on a header edited to claim nine trees over a five-tree payload — same byte length, so neither the length check nor the SHA-256 is what rejects it | [x] |
| measured | 200 rounds at depth 6: **203 arrays, 1.19 MB**, save 25 ms, load 36 ms. 60 trees at depth 8: 63 arrays, 1.51 MB | [x] |
| part 3: decompose, cluster, neighbours | all eleven. `PCA`'s **resolved** `n_components` and its requested fraction kept separate ([§10.3]); `GaussianMixture`'s list of covariances through `pack_list`; `LinearSVC`'s intercept, which is a **scalar** binary and an array one-vs-rest, so the loader branches on a saved class count rather than normalising the type away | [x] |
| `DBSCAN`, the one with no prediction to compare | `predict` refuses by name ([§11.5]), so its round trip is gated on `labels()`, `core_mask()`, `n_clusters()` and `n_noise()` — and on the reloaded model **still refusing** `predict`, because persistence must not hand it a capability it never had | [x] |
| **a reloaded PCA that lost its mean silently becomes a TruncatedSVD** | `transform` skips centring when `mean_` is null, which is how TruncatedSVD works ([§10.4]) — so the failure is a plausible transform of the wrong thing, with no error and no NaN. Gated by [§10.4]'s own disagreement test, across a file ([K80]) | [x] |
| measured | kNN over 2000 × 12 writes **224,653 bytes** against 192,000 for the raw f64 matrix alone — the only estimator whose payload scales with the **data** rather than the model | [x] |
| the composites | `Pipeline` and `ColumnTransformer`, recursively: a child's arrays namespaced under its step key, its descriptor in the header. **The recursion lives in `persist.b`, not in the composite** ([K81]) — rebuilding a child means constructing by name, and the registry is there; a composite only describes its children and accepts them back | [x] |
| passing a builder into `_restore` was impossible | **extra arguments RAISE** in Bantu (measured), so a third parameter would have meant editing all 37 leaf `_restore` methods to accept something 36 ignore. Missing arguments arrive as `null`, so the opposite widening would have been free — an asymmetry worth knowing before designing around it | [x] |
| a composite's addressed parameters are **not** replayed | `get_params()` carries `step__param` keys that resolve against the step list: replay them early and `set_params` refuses ("no step named 'sc'"), replay them late and each calls `set_params` on the **child**, clearing the `fitted_` that was just set ([K68] doing its job one level down). They are also redundant — every child's parameters are replayed during its own rebuild — so the replay filters any key containing `__` | [x] |
| `_structure()`, a generic hook | a `ColumnTransformer`'s column selectors are structure rather than state: its constructor takes triples, so there is nowhere to slot a rebuilt child until they exist. A name check in `persist.b` would have been needed in **two** places, which is how the nested `Pipeline([ColumnTransformer, model])` case broke first time | [x] |
| nesting is depth, not a case | `Pipeline([ColumnTransformer, model])` and `Pipeline([Pipeline, model])` both work because a child is collected by the same function that collects its parent | [x] |
| a **half-fitted** pipeline is refused | `set_params` on one step clears that step's flag and nothing propagates, so a composite can report `fitted()` while a child does not — reachable through the public API, and now refused by name ([K81]) | [x] |

**K11 IS COMPLETE** — **all 39** registered (37 leaf estimators and both
composites), 56 round trips all bit-identical — gated by
`tests/bkit_persist_test.b` (**152 assertions**)
behind four batteries: **23 for part 1** (22 caught, 1 equivalent, [K78]),
**16 for part 2** (16 caught, [K79]), **22 for part 3** (22 caught, [K80]) and
**20 for part 4** (20 caught, [K81]). **81 mutations, 80 caught, 1
equivalent.**

**Part 4 was the first battery of the phase with no survivors**, and that is
the only evidence worth having that the previous three taught something: its
tests gated every accessor from the start rather than after a mutation said
to.

**Part 1's lesson was about the test helper**: `raises()` checks that something
threw, not *which* guard fired, so six of its seven survivors passed for the
wrong reason — the unfitted-save check removed left `_state` to blow up on a
null array, the length check removed left the digest to catch the truncation and
call it corruption, the kind check removed left a missing file to be missing.
`raisesWith` asserts which refusal fired.

**Part 2's was about what a round trip compares**: four of its five survivors
were **state that `predict` never reads** — a tree's importances, a forest's
out-of-bag rows, the booster's `explicitObj_` — so comparing predictions could
not see any of it. A reloaded model has to *report* the same things, not merely
predict the same; and `explicitObj_` matters only when a loaded model is
**refitted**, which is now gated in both directions.

**Part 3 found the same gap a third time, and in the worst place.** All seven of
its survivors were unread-by-`predict` state, and one of them was not a
reporting nicety: a PCA that lost its `mean_` **silently becomes a
TruncatedSVD**, because `transform` skips centring when the mean is null. No
error, no NaN, a plausible transform of the wrong thing. The others were
KMeans' inertia and labelling, GaussianMixture's lower bound, naive Bayes' prior
(invisible to `predict`, because an equal prior shifts every class alike and the
argmax does not move — so the fixture now has **unequal** priors and the gate is
the posterior), GaussianNB's reported epsilon, and the kNN classifier's label
codes coming back `f64` where the fit produced `i64`.

**Three batteries, three times the same lesson.** A round trip that compares
predictions is the cheap gate and it is blind to most of an estimator — so the
standing rule for part 4 and for K12: **gate every accessor the estimator
exposes, not the headline output.**

Design in [`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §12.

## Phase K12 — The package, docs, samples, gates ✅
- [x] `bkit/package.json` at 1.12.0, `docs` listing all three documents,
      `samples: samples/bkit/`, engine floor re-verified with `bantu engine bkit`
- [x] `docs/bkit.md` — the reference, 722 lines, every number measured
- [x] `docs/bkit-tutorial.md` — the teaching path, 699 lines, 17 sections
- [x] `samples/bkit/` — `get_datasets.sh`, `datasets.b`, six programs, six gates
- [x] all six accuracy gates green, every number from a **reloaded** `.btsd`
- [x] `tests/bkit_samples_test.sh` — **every sample and every documented example
      executed in CI**, registered in `.github/workflows/ci.yml` (both jobs), and
      `samples/bkit/` un-ignored in `.gitignore`, which `samples/*` would
      otherwise have dropped from this very commit for the fourth time

| gate | configuration | target | **measured** |
|---|---|---|---|
| GBDT binary | adult, canonical test file, 100 rounds, depth 6 | ≥ 87% accuracy, ≥ 0.92 ROC-AUC | **87.2612%**, **0.926854** |
| GBDT regression | california housing, 200 rounds, depth 6 | RMSE ≤ 0.50 | **0.453675** (R² 0.846) |
| Random forest | covertype, 50,000 rows, 25 estimators, depth 30 | ≥ 85% accuracy | **88.5689%** |
| Logistic regression | breast cancer (wdbc), scaled pipeline | ≥ 97% accuracy | **97.3684%** (AUC 0.997354) |
| k-means | synthetic, known centroids | within 1e-6 | **8.67e-19** |
| PCA | synthetic, against `eigh` of the covariance | 1e-10 | **8.33e-16** |

Datasets are fetched and SHA-256 verified by `samples/bkit/get_datasets.sh`
into `~/.bantu/datasets/bkit`, **never committed** — the method `get_mnist.sh`
established ([B25]).

**The PCA gate as specified is a tautology and the sample says so** ([K89]).
`PCA.fit` *is* the SVD of the centred matrix, so comparing it with that SVD
passes at exactly 0.0 and would keep passing if the centring were dropped. The
gate that can fail is against the other route to the same answer — the
eigenvectors of `X'X/(n−1)`, which §10 rejected as the implementation precisely
because it squares the condition number. Both are computed; the tautological one
is reported as what it is.

**Building the gates found five defects in the library**, each fixed with a
test that fails without the fix:

| | defect | found by |
|---|---|---|
| [K82] | `Pipeline` forwarded only `predict`, so `predict_proba` on a classifier pipeline read as `null` rather than raising | the breast-cancer gate |
| [K84] | the tree grower held every frontier entry alive for the whole grow — 1,239 MiB of live arrays for a 7 MiB dataset | the covertype gate, which hit numba's limit |
| [K85] | the linear models validated in the constructor, not in `_validateParams`, so `set_params` accepted a negative `alpha` | writing §8 of the tutorial |
| [K86] | `set_params` wrote values as it checked them, leaving a refused call half-applied | the same |
| [K87] | `GaussianMixture` initialised every component from the **global** covariance, a worse start than the k-means labels it already had | writing §13 of the tutorial |

**`max_features` is the covertype story** ([K88]). On an identical 40,001/9,999
split at 25 estimators and depth 30: at `"sqrt"` bkit scores 83.59% against
scikit-learn's 86.47%, at 0.33 87.84% against 88.37%, and at 0.6 **88.57%
against 88.69%**. The gap shrinks with the draw size, which is the signature of
scikit-learn's rule that a *constant* feature does not count against
`max_features` — recorded as an open item rather than guessed at. Six other
explanations were tested against scikit-learn on identical data and all
rejected: the trees themselves, one-vs-rest, 256-bin quantisation, refusing
zero-gain splits, the bootstrap RNG, and one bootstrap shared across the K
class-trees. A seventh — drawing only among features that can still split — was
implemented, measured worse, and reverted.

Design in [`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) §16.

---

## Phase K13 — The constant-feature draw ([K91]) ✅

The one open item K12 left that was work rather than a finding: §16.6's
`max_features` gap, closed and measured.

- [x] `bkit/tree.b` — `TreeGrower.set_constant_retry`, the known-constant mask
      carried down the frontier, and the draw computed as a prefix of ONE
      permutation rather than a retry loop (no extra randomness, [C4] intact)
- [x] `bkit/tree.b` — `_binsUsed`, constancy read off the node's own histogram
      in one `nd_count_nonzero`; no second pass over X
- [x] `bkit/ensemble.b` — `constant_retry`, a forest parameter, default **true**,
      validated like every other switch
- [x] `samples/bkit/gate_covertype.b` — `BKIT_COV_MF` and `BKIT_CONST_RETRY`, so
      the measurement below is re-runnable rather than quoted
- [x] `tests/bkit_tree_test.b` 232 → **251 assertions** (suite 1,820 → **1,839**)
- [x] two numba defects the measurement exposed, fixed at root: [N44] (an axis
      reduction refusing its fused path below width 8 — **8.4x**) and [N45]
      (`nd_take`, the gather under every minibatch — **8.9–10.8x**)

| `max_features` | `constant_retry` | accuracy | nodes | fit |
|---|---|---|---|---|
| `"sqrt"` (7 of 54) | false | 83.5884% | 305,111 | 124.7 s |
| `"sqrt"` (7 of 54) | **true** | **87.6688%** | 505,877 | 291.0 s |
| 0.6 (32 of 54) | false | **88.5689%** | 429,441 | 190.4 s |
| 0.6 (32 of 54) | true | 88.4388% | 388,675 | 304.5 s |

Both `false` rows reproduce K12's published numbers to four decimal places,
which is what makes the other two readable. **+4.08 points where the draw is
narrow** — which is the classifiers' default — and −0.13 where it is wide, inside
the noise of two models that do not share a bootstrap. Against the matched
scikit-learn forest at `"sqrt"`, bkit goes from 2.9 points behind to **1.2
ahead**. Full reasoning and cost: architecture §17.

## Where to resume

**bkit is COMPLETE. K0–K13 are all done**, and there is no next phase in this
roadmap. The package is 12 modules and 10,645 lines of Bantu over numba's `nd_*`
and the `tree_` family, 37 leaf estimators and 2 composites, all 39 of which
save and load bit-identically, gated by 13 test files and **1,839 assertions**,
all green, plus six accuracy gates on real data.

**What is open, and deliberately so:**

1. ~~**The `max_features` gap on covertype**~~ — **CLOSED by K13** ([K91]).
   The hypothesis was right and in the predicted shape: a constant feature no
   longer consumes a draw slot, which is worth **+4.08 points** at `"sqrt"`
   (83.5884% → 87.6688%) and −0.13 at 0.6, so the gap really was a function of
   the draw size. bkit is now 1.2 points *ahead* of the matched scikit-learn
   forest at `"sqrt"` rather than 2.9 behind. The rule is on by default and
   costs 2.3x the fit at `"sqrt"`; pass `constant_retry: false` if
   `max_features` is tuned high, where it buys nothing. §16.6's stronger rule
   stays rejected — it was never scikit-learn's rule. Measurement, cost and
   re-run instructions: architecture §17.
2. **Leaf-wise growth loses on real data** and the architecture doc expected it
   to win. On adult, depth-wise at depth 6 scores 87.26% in 2.84 s; leaf-wise
   with 31 leaves scores 87.23% in 3.36 s — a fraction of a point worse and 18%
   slower. Depth-wise stays the default; the finding is recorded, not fixed.
3. **No calibration.** `LinearSVC` has a margin and no `predict_proba`, and no
   estimator has a Platt or isotonic wrapper. That is a package, not a defect.
4. **The covertype gate costs 217 s** (209 s of it the fit), which is why it is
   a sample and not a test. `BKIT_COV_ROWS` and `BKIT_COV_TREES` shrink it.

**The documented examples are executed, not merely written** ([K90]). 61 ```bantu
blocks across `docs/bkit.md` and `docs/bkit-tutorial.md` are extracted and run
by `tests/bkit_samples_test.sh`, with a shared preamble for the names the prose
introduces; a block that demonstrates an error is marked `// EXPECT-RAISES` and
is **required** to fail. Pointing the runner at them the first time found **25
broken blocks of 60** — a shell line inside a ```bantu fence, four blocks that
were signature listings rather than code, `$X_new` and `$grid` and `$back` never
defined, `train_test_split` stratifying a continuous target, `LinearSVC.margin`
on 120 classes, and an arctic example that said `col1, col2, col3` where a
headerless frame is `col0, col1, col2`. That is numba's [B5] correction again:
a claim that the examples work is worth nothing until something runs them.

**What a reader should do first:** run `samples/bkit/get_datasets.sh`, then
`bantu run samples/bkit/gate_adult.b`. If that prints `RESULT: ALL GREEN` the
whole stack — arctic's CSV reader, the booster, `persist.b` and the metrics —
is working on real data in under three seconds of fit.

**How to run everything:**

```sh
B=./bantu-src/compiler/build/bantu
for t in tests/bkit_*_test.b; do $B run "$t" | tail -2; done   # 1,839 assertions
BANTU=$B bash tests/bkit_samples_test.sh        # samples + 61 doc blocks (37 s)
bash samples/bkit/get_datasets.sh               # 79 MB on disk, SHA-256 verified
BKIT_RUN_GATES=1 BANTU=$B bash tests/bkit_samples_test.sh   # + covertype (~4 min)
```

**Three things the gates taught, which outlive this phase.** The accuracy
numbers are the first in this package measured on **real** data rather than on a
fixture, and the fetch-and-verify script is part of the gate, not a convenience.
Every gate reads a **reloaded** model, which is the method [B25] established and
the reason a reload defect cannot hide behind a fitted one. And the standing
rule from K11's four batteries held again: **gate every accessor an estimator
exposes, not the headline output** ([K80]) — four of K12's five defects were
found by a sample reaching for an accessor the tests had never called.

---

## History — what later phases inherited



**What K8 inherited** (kept because the reasoning still governs `ensemble.b`):
a split finder already checked against an independent criterion ([K42]), so the
new work was the boosting loop, histogram subtraction, the four objectives and
early stopping — not split finding.

**Two things K8 should not rediscover:**
1. **True multiclass Gini needs `tree_best_split` to take a LIST of
   histograms**, summing the gain over K before the argmax. K7's multiclass is
   one-vs-rest, which is documented as a real difference from scikit-learn
   ([K43]) rather than claimed as a match.
2. ~~**Histogram subtraction has no test yet**~~ — **done in K7** ([K54]), and
   the assertion this list asked for was **false**: a subtracted histogram is
   *not* bit-identical to one built directly, because `tree_hist` accumulates in
   index order and `sum(A ∪ B) − sum(A) = sum(B)` does not hold in floating
   point. The gate splits by channel instead — counts bit-identical, gradients
   and hessians to a tolerance with the worst observed difference printed, and
   both histograms required to choose an identical split.

`base.b` is 776 lines, `preprocess.b` 1,125, `selection.b` 1,051, `metrics.b` 695,
`linear.b` 993, `compose.b` 605, `tree.b` 1,086, `ensemble.b` 1,430, `decompose.b` 308,
`cluster.b` 878, `neighbors.b` 1,299 and `persist.b` 399 — **10,645 lines** over the
`tree_` family in `bantu-src/compiler/src/tree_native.hpp`;
`tests/bkit_base_test.b` is 79 assertions,
`tests/bkit_preprocess_test.b` 174, `tests/bkit_selection_test.b`
117, `tests/bkit_metrics_test.b` 123, `tests/bkit_linear_test.b` 176,
`tests/bkit_compose_test.b` 77, `tests/bkit_tree_test.b` 232,
`tests/bkit_ensemble_test.b` 210, `tests/bkit_decompose_test.b` 44,
`tests/bkit_cluster_test.b` 152, `tests/bkit_neighbors_test.b` 192, `tests/bkit_persist_test.b` 152 and
`tests/bkit_protocol_test.b` 92 (78 registry entries) — **1,820 assertions**, all
green. Read
[`../docs/bkit-architecture.md`](../docs/bkit-architecture.md) first, then
[`DECISIONS.md`](DECISIONS.md).

Ecosystem **stage 2** (the engine field) landed first, as required, and
`bkit/package.json` declares `"bantu": ">=1.4.0"` — verified against the floor
its own sources imply with `bantu engine bkit`.

The traps every phase from K6 on had to respect, and which anything built
on bkit still must:

* every estimator is `_Name` plus a same-named factory `def Name(...)`, because
  a `def Name()` shadows a `class Name`, and `new Name(...)` inside the factory
  then re-enters the factory until the call-depth guard fires;
* a field and a method cannot share a name (one namespace), hence `fitted_`,
  `params_`, `name_`, `task_`;
* `append($list, $v)` **mutates and returns the new LENGTH** — `$l = append($l, $v)`
  replaces the list with a number;
* every new estimator joins the registry in **`tests/bkit_protocol_test.b`**
  ([K17]) — not `bkit_base_test.b`, which stays independent of the rest of the
  package — and brings its own `X` and `y` with it;
* `preprocess.b`'s module-level helpers are reusable and already tested:
  `_as2d`, `_as1d`, `_no_nan`, `_check_nfeat`, `_safe_scale`, `_copy_list`,
  `_encode_col` and `_first_unseen`. `selection.b`'s splitters need `_as2d` and
  the feature-count discipline immediately;
* statistics live as `(1, d)` arrays so `transform` is a broadcast, and **no
  Bantu loop ever runs over rows** (§3.1). K3's K-fold indices are the same
  rule: build them as arrays and let `nd_take` do the gathering;
* `nd_sort` puts `NaN` **last**, which is how `median` and the mode avoid
  needing kernels numba does not have ([K16]);
* a throwing assertion must not abort a test file — use the `safe_ok` wrapper
  that `tests/bkit_preprocess_test.b` defines, or the first failure hides the
  rest;
* `selection.b` already has what K4 needs for its own tests: `KFold`,
  `cross_val_score` and `take_rows`, plus `_permutation` for any sampling;
* **`set_params` refuses an unknown key** now ([K24]), so a metric or scorer
  exposing a parameter must declare it in `params_` at construction;
* **`score()` raises on a constant target** — R² is 0/0 — so any test target
  used with cross-validation should have distinct values, or a 2-row fold will
  abort the file. This cost two debugging rounds in K3;
* **mutation-test the suite, and expect some mutations to pass.** Four of
  fourteen did in K3; none of sixteen did in K4, because K3's gaps taught the
  tests to assert the *property* (the AUC is unchanged when tied samples swap)
  and not only the value. A gate nobody has tried to break is a gate nobody has
  tested;
* `metrics.b` is where every score belongs — K5's `LinearRegression.score`
  should be R² *via `base.b`'s existing formula*, not a third copy, and any new
  metric goes in `metrics.b` rather than beside the model that wanted it ([C5]);
* **derive every expected value independently** of the code under test. K4's
  two wrong expectations were both remembered rather than computed, and one of
  them (NDCG 0.9481156) is a real published number — for a *different* gain
  convention;
* **`number * null` is `0` in Bantu, silently**, and `null == 0` is *false*, so
  you cannot detect it afterwards either. This cost K5 a real bug in `Lasso`
  (see above). Any value read from a dict and used in arithmetic should be
  type-checked at the boundary — `linear.b` does this for `alpha` and
  `l1_ratio`;
* `linear.b`'s `_ridge_solve` and `_weighted_ridge_solve` are the reusable
  numerical core: penalised least squares with an unpenalised prefix, and its
  weighted form. K7's trees do not need them, but any further linear model
  does;
* **a metric can improve while the mechanism is wrong.** K5's hardest
  assertion to get right was "SGD does not penalise its intercept", because the
  bug *raises* accuracy on imbalanced data. Assert the coefficient the bug
  would move, not a score downstream of it.
