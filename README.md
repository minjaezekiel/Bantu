# Bantu

**Bantu Programming Language v1.4.0.** Upstream published v1.4.0 on 2026-10-17;
this tree is **ahead of that release**, and everything in the v1.4.0 section
below is in these sources. The distinction matters in practice: the published
binary contains **none** of the native array, imaging, columnar or crypto
builtins, so the packages in this repository cannot run on it. `bantu engine`
says so precisely, and `bantu install` refuses rather than failing later — see
[What's New in v1.4.0](#whats-new-in-v140).

A high-level, dynamically-typed programming language implemented as a tree-walking interpreter in C++17. The entire toolchain — interpreter, linter, package manager, cycle-collecting runtime, HTTP server, WebSocket engine, WebRTC engine, SQLite/PostgreSQL drivers, FFI, native n-d arrays, matplotlib-style charts with a byte-identical SVG+PNG raster backend, project scaffolding, VSCode extension, and cross-platform desktop installer generator — ships as a single static binary with zero runtime dependencies.

```bash
bantu --version     # → Bantu v1.4.0
bantu init myapp
cd myapp && bantu run
```

## What's New in v1.4.0

Two things, and the second is why the first needs saying out loud: a
**scientific-computing stack written in Bantu**, and a **manifest that can
finally state which interpreter a package needs**.

### The libraries

Every one of these is written in Bantu, on native primitives in the binary.
None can run on v1.3.2, which has no `nd_*` builtins at all.

| package | what it is |
|---|---|
| [`numba`](numba/) | NumPy-class arrays: n-dimensional, strided, zero-copy views, broadcasting, ~55 element-wise functions, reductions over any axis with pairwise summation, sorting, fancy indexing, and linear algebra written from scratch (matmul, solve, inv, det, Cholesky, QR, least squares, eigh, SVD) |
| [`btorch`](btorch/) | PyTorch-shaped deep learning: reverse-mode autograd over a define-by-run tape, 40+ differentiable ops with every gradient checked against central differences, `nn.Module`, Conv1d/2d, BatchNorm, LayerNorm, Embedding, SGD/Adam/AdamW/RMSprop/Adagrad, LR schedulers, DataLoader, checkpoints with a SHA-256. Trains MNIST to **98.16%** with an MLP and **98.98%** with a CNN |
| [`pillow`](pillow/) | Imaging in the shape of Python's Pillow: all 20 modes, the six resampling filters, PNG/BMP/TGA/PPM. Fidelity is **differential** — checked against Pillow 13, not against its documentation |
| [`arctic`](arctic/) | Columnar frames: CSV, Feather, Parquet and SQLite readers and writers, group-by, joins |
| [`bplot`](bplot/) | Plotting on a raster backend written from scratch, straight to PNG |
| [`bkit`](bkit/) | Classical machine learning in scikit-learn's shape — **complete**, 37 leaf estimators and 2 composites over 1,839 assertions, with six accuracy gates measured on real data from a **reloaded** model: GBDT **87.26%** / **0.9269 AUC** on the adult census, **RMSE 0.4537** on california housing, a 175-tree random forest **88.44%** on covertype, logistic regression **97.37%** on breast cancer, k-means centroids to 8.7e-19 and PCA to 8.3e-16. The estimator protocol (`fit`/`predict`/`transform`/`get_params`/`set_params`/`clone`), `Pipeline` with `step__param` addressing, eleven preprocessing transformers (four scalers, three encoders, `SimpleImputer`, `PolynomialFeatures`, `Normalizer`, `Binarizer`), model selection — `train_test_split`, `KFold`/`StratifiedKFold`/`GroupKFold`/`TimeSeriesSplit`, `cross_val_score`, `GridSearchCV`/`RandomizedSearchCV` metrics (classification from one confusion matrix, tie-handled ROC and PR curves, clipped `log_loss`, the regression set, NDCG and MRR), and linear models — `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression` (binary IRLS, multiclass one-vs-rest) and mini-batch SGD, `ColumnTransformer` for per-column preprocessing — by index or by `arctic` column name, with `output_ranges()` so a one-hot block stays attributable — and **decision trees over the `tree_` native family**: histogram-based, one byte per binned cell (200000×50 is exactly 10,000,000 bytes), with the missing-value direction *learned* per split. Both trees use the same regularised gain the gradient booster will: with `g = −y, h = 1` it **is** variance reduction for regression and is **proportional to Gini decrease** (factor 4) for binary classification, so one criterion serves both and the test proves it against a hand-computed Gini table — and **gradient boosting over that same grower**: `GradientBoostingRegressor`/`Classifier` with four objectives (`squared_error`, `logistic`, `softmax`, `poisson`), shrinkage, row and column subsampling, early stopping on a fold split *before* binning (so bin edges cannot come from data the model is scored on), `staged_predict`, and gain / split-count importances. It adds **no new kernels** — the five `tree_` kernels were checked feature by feature and are sufficient — and its gate is an identity rather than a similarity: one round at `learning_rate = 1.0` is **bit-identical** to a decision tree fitted to `y − ȳ`. Its parameters arrive as a dict, because a booster has fourteen of them and a fourteen-slot positional constructor is where transposing two arguments is silent. **Random forests over that same grower** too: bootstrap sampling, feature sampling redrawn at every *node* rather than once per tree (per-tree sampling is a random *subspace* ensemble, and with six features and `k = 2` two thirds of the trees never see an informative one — measured R² 0.66 against 0.995), and averaging in probability space, because a majority vote over hard labels discards every tree's confidence. **`ExtraTrees*`** too, where each node draws one candidate cut per feature instead of scanning every bin — implemented as a single optional `cuts` argument to `tree_best_split` rather than a second kernel or a Bantu reimplementation of the gain, so the formula, the `NaN` double pass, the guards and the tie-break are all inherited; the gate is that *forcing each feature to the cut the full scan chose reproduces the full scan bit for bit*. **`max_leaves`** switches that same grower from depth-wise to leaf-wise; with no cap the two predict *bit-identically* while building different node arrays, so the policy changes node ordering and not the model, and on an asymmetric target at an identical seven-leaf budget leaf-wise reaches depth 4 for a training MSE of 0.1406 against depth-wise's 3 and 0.1797. **Permutation importance** sits in `selection.b` beside `cross_val_score` and does *not* refit — that is the definition, not an optimisation. And `set_params` re-validates parameter **values** through a protocol hook, because it used to check only the key: `max_depth: 0` was accepted and grew a one-node tree, which `GridSearchCV` — which never calls a constructor — would have scored and reported as a candidate. **`decompose.b`** adds `PCA` and `TruncatedSVD` through the SVD of the *centred* matrix rather than the eigendecomposition of the covariance — forming `XᵀX` squares the condition number, so an ordinary 1e8 design matrix becomes a 1e16 covariance, which is the whole of double precision. Singular-vector signs are pinned (with a lowest-index tie-break) so two runs agree, and `n_components` may be a *fraction*, meaning "enough components for this much variance". **`cluster.b`** adds `KMeans`, where a whole assignment step is *one matmul* — `‖a−c‖² = ‖a‖² − 2a·c + ‖c‖²`, so the per-element work stays native and 4000×6 into 8 clusters takes 69 ms. k-means++ is seeded from `nd_seed` alone, an empty cluster is relocated rather than dropped (so `k` stays an invariant), and the distance identity is gated against a brute-force double loop — because its first version had a sign error that a defensive `maximum(d, 0)` clamp turned into a silent zero. **`DBSCAN`** too, where the constraint is *memory* rather than speed — a full pairwise matrix at `n = 10,000` is 800 MB — so every distance pass is chunked, one GEMM per block of rows, and five chunk sizes from 1 to 5,000 give byte-identical labels because the knob changes the peak and nothing else. Expansion is **level-synchronous over a frontier**: a whole BFS level's reach is one chunked pass, so the interpreter loop runs once per level rather than once per edge, and the newly-claimed set is `reached AND still unlabelled` — where the second half is a *termination* argument, since `reach` reports the frontier's own rows at distance zero and an unfiltered frontier regenerates itself for ever. Gated on a 1,500-point chain whose single cluster is 1,499 hops across, half again Bantu's 1000-deep call cap. `predict` is refused **by name**, because DBSCAN labels the rows it saw and builds no model to apply to new ones. And **`GaussianMixture`**, whose EM goes through the **Cholesky factor** and never forms `Σ⁻¹` — checked against the route it refuses, with `inv` and `slogdet`, agreeing to 5.7e-14 — with responsibilities through log-sum-exp with the row maximum subtracted, and `reg_covar` mandatory rather than cosmetic: a component that collapses onto one point has a singular covariance and a likelihood diverging to `+∞`, which EM will walk straight towards. No model forms `XᵀX`: the Gram matrix squares the condition number, so every fit goes through `lstsq` on the design matrix. **`neighbors.b`** adds `KNeighborsClassifier`/`Regressor`, whose search is a **chunked GEMM rather than a KD-tree** — a tree's per-node work is interpreted where a GEMM's per-element work is native, brute force's `fit` is `O(1)` where a tree build is `O(n log n)` *interpreted* operations, and above `f ≈ 20` a KD-tree degenerates to brute force anyway. Measured, the **selection is 87% of a query** (848 µs of 961 at `n = 4,000`) and not the distance (129 µs), which is a numba ask for `nd_argpartition` with a number attached rather than a reason for a tree. The three naive Bayes models share one log-posterior and **never form a product of probabilities** — gated on a 400-token fixture where `exp()` of the log-likelihood is *exactly zero*, so a model forming the product would take an `argmax` over zeros; `var_smoothing` and `alpha` are proven to *matter* rather than to exist (with either at zero the same fixture gives a non-finite likelihood, or one unseen token makes a whole class impossible and flips the answer), and `BernoulliNB` keeps the **absent-feature term** that separates it from `MultinomialNB`, gated by the closed form it satisfies at the all-zero row. And `LinearSVC` solves the L2-regularised **squared hinge by Newton over the active set** — where, because the labels are ±1, a Newton step **is** the weighted ridge solve IRLS already uses, so one `lstsq` per iteration and no Gram matrix: 4000×20 in **10 Newton steps**, with stationarity gated at `‖∇f‖ = 1.7e-15` against 436 at the origin by an independently written gradient. Full SMO is rejected — two dual coefficients per step is the same objection that rules out per-sample SGD, and kernels are all it buys — and so is hinge-via-SGD, because an epoch budget is not a stopping criterion and an SVM's answer is a margin. Reproducibility comes from `nd_seed` alone; splitters return index arrays and never copy data. Every estimator's conformance to the protocol is asserted in one table-driven test. **`persist.b`** saves a fitted estimator as a `.btsd` — btorch's container, so one integrity story serves the ecosystem — and the gate is bit-identity rather than a tolerance: a reloaded model predicts **byte-for-byte** what the saved one did, for all 39 estimators, `DBSCAN` (which has no `predict` at all, so its round trip is gated on labels and the core mask) and nested composites included. And writing the gates is what found the five defects 1,749 unit assertions could not: a `Pipeline` that forwarded only `predict`, so every score-taking metric was unreachable from it; a tree grower that held **1,239 MiB** of live arrays for a 7 MiB dataset, now 102 MiB and 41% faster for a byte-identical tree; linear models validating in the constructor instead of the hook `GridSearchCV` drives; a refused `set_params` leaving the bad value behind; and a mixture whose every component started from the *global* covariance. `samples/bkit/` fetches its datasets and verifies them by SHA-256 rather than committing them. And the one open item those gates left is now closed: **a constant feature no longer consumes a `max_features` slot**, which is what scikit-learn's splitter does and what the measured gap pointed at all along — it is worth **+4.08 points** at `"sqrt"` (83.59% → **87.67%**, from 2.9 points behind the matched scikit-learn forest to **1.2 ahead**) and nothing at a wide draw, which is precisely the shape the hypothesis predicted. Finding it cost two numba kernels their defects: an axis reduction that refused its fused path whenever the innermost remaining axis was narrower than eight (**8.4x**, and a histogram's count channel is 3 wide) and `nd_take`, the gather under every minibatch and embedding lookup, whose loop nest read down a column (**10.8x** on an MNIST minibatch) |
| [`bonnx`](bonnx/) | ONNX model import — train on a GPU in PyTorch, deploy with one static Bantu binary. **Phases O1–O2 of nine:** the protobuf wire reader and the schema. `onnx.load(path)` gives plain dicts and lists with the weights already f32 and already shaped; a 10M-parameter tensor loads in 46 ms. Unknown fields are skipped by wire type so next year’s opsets still load, and what cannot be represented — float16, external data — refuses by name rather than loading wrong |
| [`hash`](hash/) · [`crypto`](crypto/) · [`uuid`](uuid/) | SHA-1/2, HMAC, AES-GCM, Ed25519, X25519, P-256, Argon2, PBKDF2, scrypt, base64/32/hex, and UUIDs v1/v3/v4/v5/v7 |
| [`orm`](orm/) · [`lugha`](lugha/) · [`random`](random/) | A Django-style ORM, natural-language helpers, and distributions |

### Deterministic threading

`nd_set_threads(n)`, **opt-in, default 1**. The whole value rests on one
property: the answer does not depend on how many threads computed it — not
"agrees to a tolerance", **bit-identical**. Floating-point addition is not
associative, so chunk *boundaries* come from the data's shape alone and never
from the thread count, and each chunk writes output no other chunk touches.
Asserted with exact equality at 1, 2, 3, 4, 8 and 16 threads.

Measured on a 10-core machine:

| | 1 thread | threaded | |
|---|---|---|---|
| `nd_matmul`, 1024³ f64 | 5.95 GFLOP/s | 30.25 GFLOP/s | **5.09×** |
| `nd_exp`, 1M elements | 48 ms | 10 ms | **4.8×** |
| `nd_log`, 1M elements | 116 ms | 21 ms | **5.5×** |
| MNIST MLP epoch | 18.3 s | 11.7 s | 1.56× (matmul is ~35–40% of it) |

Only the ops with work to share are threaded. `nd_add` is **0.83×** on six
threads at a million elements — one core already saturates the memory bus — so
the cheap element-wise ops stay sequential. An op that got *slower* when you
turned threading on would make `nd_set_threads` something to be afraid of.

### Reductions that were nested the wrong way round

Found by measuring before threading: `nd_sum($m, 0, …)` on a 2048×2048 array
took **66 ms where axis 1 took 2.4 ms** — a 27× asymmetry for the same data and
the same number of adds, because the loops walked one strided column per
output. Inverting them is **bit-identical** (each output still sees its
elements in the same order) and gives:

| axis-0 reduction, 2048×2048 f64 | before | after | |
|---|---|---|---|
| `nd_sum` | 1328 ms | 100 ms | **13.3×** |
| `nd_max` / `nd_min` | 1350 / 1572 ms | 84 / 92 ms | **16×** |
| `nd_var` / `nd_std` | 1571 / 1674 ms | 122 / 121 ms | **13×** |
| `nd_argmax` / `nd_ptp` | 1578 / 1544 ms | 129 / 103 ms | **12–15×** |

`nd_count_nonzero` over a 4M-element bool array went 412 → 35 ms separately,
and `nd_max` over a *contiguous* axis 130 → 71 ms once its NaN early-`return`
stopped blocking vectorisation.

### `"bantu"`: the version a package needs

A Bantu package does not only depend on other packages — it depends on the
**interpreter**, because its libraries are written on native builtins. Nothing
in a manifest could say so, and the failure mode was the worst kind: the
package installed happily, and then a program using it died on `Undefined
variable: nd_zeros`.

```json
{ "name": "btorch", "version": "1.0.0", "bantu": ">=1.4.0" }
```

```bash
bantu engine              # what this binary provides, and the floor table
bantu engine ./btorch     # the floor that package needs, from its own sources
bantu engine --check-table
```

- `install` and `add` **refuse before writing anything**, naming the
  requirement, the running version and the build id.
- The floor is **computed, not remembered**: `bantu engine <dir>` scans a
  package's sources for the native builtins it calls *and* the grammar it uses,
  and a declaration lower than that is a failure. The grammar half is checked
  against the real v1.3.2 parser, built from git — which is how a fourth
  feature nobody remembered turned up: that parser rejects `1.0e300` inside a
  call, while accepting it in a plain assignment.
- `>=`, `>`, `^`, `~`, a bare version (a floor, not a pin) and `*` are
  understood. Compound ranges, `||`, upper bounds and prerelease metadata are
  refused **by name** — a range nobody can parse must not quietly become "any
  version", because that is the same silence the field replaced.

### Merged from upstream's v1.4.0 release

Two builtins that came from upstream's published v1.4.0 rather than from this
tree's library work, and are documented here because nothing above covers them:

| Change | Highlights |
|---|---|
| **`sua.fs` filesystem namespace** | Twenty-six native builtins: `exists`, `stat`, `mkdir`/`mkdirp`, `rmdir`/`rmdir_rec`, `remove`, `rename`, `copy`/`copy_rec`, `readdir`/`listdir`, `cwd`/`chdir`, `tempdir`, `abspath`/`basename`/`dirname`/`join`/`split`, `readfile`/`writefile`/`appendfile` (with `_bytes` binary variants), `chmod`. POSIX and Windows. Gated by `tests/fs_test.b`. |
| **`format()` string formatting** | Python-style: `format("Hello, {}!", "World")`, `{0}`/`{1}` positional, `format("{name} is {age}", {"name": "Ada", "age": 36})` keyed, and `{{`/`}}` escapes. Gated by `tests/format_test.b`. |

## What's New in v1.3.0

A **core-language correctness release**: several features that were advertised via keywords but silently failed now work, the parser can no longer loop on a bad token, and a batch of requested capabilities lands. Full details in [`CHANGELOG.md`](CHANGELOG.md) (entries are tagged `[feature]` / `[bug fix]` / `[patch]`), [`docs/language-features.md`](docs/language-features.md), and [`docs/v1.3.0-status.md`](docs/v1.3.0-status.md).

| Change | Highlights |
|---|---|
| **Fixed: compound assignment** | `+=` `-=` `*=` `/=` used to raise `Unknown operator` and could spin a `for` loop forever. They now apply the base operator correctly. |
| **Fixed: `break` / `continue`** | Were inert no-ops; they now exit/skip loop iterations. |
| **Fixed: `try` / `catch`** | Runtime errors are genuinely catchable — `$e` is `{message, type, line}`. Errors now propagate instead of printing and continuing. |
| **Fixed: parser recovery** | A syntax error is reported once and the parser resynchronizes (no more runaway loops). `run`/`build` refuse to execute code with errors. |
| **`const` is truly final** | Reassigning a `const` is now a compile **and** runtime error (like Java's `final`). |
| **`switch` / `case` / `default` [NEW]** | Braces required, no fallthrough. |
| **`throw` [NEW]** | `throw <any value>;` — caught by `try`/`catch`. |
| **Dict iteration [NEW]** | `for $key, $value in $dict.items() { }`, plus `.keys()` `.values()` `.size()` and `keys()`/`values()`/`entries()`. |
| **List mutators [NEW]** | `append` `pop` `insert` `remove` `extend` — and `push()`/`.push()`/`.pop()` now actually mutate (they were silent no-ops). |
| **File I/O [NEW]** | Python-style `open/read/readline/readlines/write/close` + `readfile`/`writefile`/`appendfile`. |
| **FFI [NEW]** | `loadlib("libm.dylib")` + `func(lib, "sqrt", "double", ["double"])` calls real C via libffi (Linux/macOS). |
| **Parameterized SQL [NEW]** | `sua.sqlite.query(sql, [params])` binds `?` safely; the ORM now binds every value instead of escaping. |
| **Linter + compile gate [NEW]** | `bantu lint file.b [--json]`; the VSCode extension shows errors (red) and warnings (yellow) live as you type. |
| **Anonymous functions [NEW]** | `def($a, $b) { … }` as a first-class value; also `$reserved` words usable as variable names and bare `return;`. |

## What's New in v1.2.2

v1.2.2 is a **drop-in maintenance release** on top of v1.2.1. No language changes, no breaking API changes — every v1.2.1 program runs unchanged. The release adds a new **cross-platform desktop installer generator** and improves robustness of the `include` module system.

| Change | Highlights |
|---|---|
| **`bantu installer` command [NEW]** | One command packages any Bantu project into a cross-platform installer: `.deb` for Linux, `.exe` for Windows (NSIS), `.app` for macOS, and a full Android Studio project + APK for Android phones. **Bundles the bantu interpreter by default** so the app runs on machines without Bantu installed. See `bantu installer --help` or the docs chapter. |
| **Path canonicalization** | `include` paths are now resolved through `realpath()` (POSIX) / `GetFullPathName` (Windows). The same file reached via `./pkg/x.b`, `../pkg/x.b`, and `pkg/x.b` now collapses to a single canonical key — so the cycle guard can no longer accidentally execute a module twice when it is reached via two different relative paths in the same project. |
| **Cycle-guard diagnostic** | Circular includes used to be silently skipped. They now print `Skipping already-loaded module: <path>` (or `[INCLUDE ERROR] Maximum include depth (64) exceeded` for pathological chains). |
| **Depth limit** | New `kMaxIncludeDepth = 64` guard prevents stack-exhaustion crashes on self-generating or pathological include chains. |
| **Error attribution** | `Module not found` errors now include the importing file: `Module not found: ./missing.b (imported from /app/routes.b)`. |
| **`--quiet` / `-q` flag** | `bantu --quiet run server.b` suppresses informational `[INCLUDE] Loaded …` and `[Executed in … us]` lines. Errors still print to `stderr`. Useful for production server logs. |
| **`$BANTU_PATH` search path** | When a module can't be found via the standard resolution order, `include` now falls back to each directory in `$BANTU_PATH` (POSIX `:`-separated, Windows `;`-separated). Enables shared module libraries outside the project tree: `export BANTU_PATH=/opt/bantu/lib:~/bantu-modules`. |

## What's New in v1.2.1 (the foundation release)

| Feature | Highlights |
|---|---|
| **`include` keyword** | Language-level module imports. `include "./routes.b";` (direct) or `include "./ctrl.b" as ctrl;` (namespaced). Path resolution + cycle guard. |
| **PostgreSQL driver** | `sua.postgres.connect/query/exec/close`. Default binary ships a deterministic stub; build with `-DBANTU_POSTGRES=ON` for real libpq. |
| **MySQL driver** | `sua.mysql.connect/query/close`. ⚠️ **Simulation only** — despite the `-DBANTU_MYSQL=ON` option, `sua.mysql.*` returns canned rows and never reaches a real server (see [`docs/v1.3.0-status.md`](docs/v1.3.0-status.md)). Use SQLite or PostgreSQL for real data. |
| **WebRTC engine** | `sua.webrtc.peer/createOffer/createAnswer/addIceCandidate/dataChannel/send/close`. Real libdatachannel when built with `-DBANTU_WEBRTC=ON`. |
| **VSCode extension** | Syntax highlighting, autocomplete, hover hints, Go-to-Symbol, snippets, **blue-B file icon** for `*.b` files, one-click Run (F5). |
| **`bantu build-windows`** | One command → NSIS `.exe` installer (Windows-only). Superseded in v1.2.2 by the cross-platform `bantu installer`. |
| **Three sample apps** | `samples/blogsite` (modular Sua + SQLite), `samples/webrtc-chat` (signaling + browser UI), `samples/pg-dashboard` (PostgreSQL analytics). |
| **PDF documentation** | 36-page official guide at `docs/Bantu-Programming-Language-v1.2.2.pdf` (Dracula-themed). |

## Install (standalone, one line)

The fastest way to get the `bantu` toolchain — no manual PATH editing, no compiler:

**Linux / macOS**

```sh
curl -fsSL https://raw.githubusercontent.com/AsseySilivestir/Bantu/main/scripts/installers/install.sh | sh
```

**Windows (PowerShell)**

```powershell
irm https://raw.githubusercontent.com/AsseySilivestir/Bantu/main/scripts/installers/install.ps1 | iex
```

**macOS installer package** — prefer a graphical install? Download `Bantu-<ver>-macos-<arch>.pkg`
from the [releases page](https://github.com/AsseySilivestir/Bantu/releases) and double-click it
(installs `bantu` to `/usr/local/bin`, the Python-style standard). Windows users can likewise use
the `Bantu-<ver>-x64.msi`.

Then open a new terminal and run `bantu --version`. Installer sources live in
[`scripts/installers/`](scripts/installers/); release artifacts are built by
[`.github/workflows/release.yml`](.github/workflows/release.yml).

## Download

Prefer to grab an archive yourself? Every asset below is built and attached automatically on each version tag by [`release.yml`](.github/workflows/release.yml) — see the [latest release](https://github.com/AsseySilivestir/Bantu/releases/latest).

| Asset | Platform | Notes |
|---|---|---|
| `bantu-linux-x64.tar.gz` | Linux x86-64 | Pre-built `bantu` binary |
| `bantu-macos-arm64.tar.gz` | macOS (Apple silicon) | Pre-built `bantu` binary |
| `bantu-macos-x64.tar.gz` | macOS (Intel) | Pre-built `bantu` binary |
| `Bantu-<ver>-macos-<arch>.pkg` | macOS | Double-click installer → `/usr/local/bin/bantu` |
| `bantu-windows-x64.zip` | Windows x64 | Pre-built `bantu.exe` |
| `Bantu-<ver>-x64.msi` | Windows x64 | Standard MSI installer (adds Bantu to PATH) |
| `bantu-vscode-<ver>.vsix` | VSCode 1.75+ | Extension: highlighting, autocomplete, **live linting** |
| [`Bantu-Programming-Language-v1.2.2.pdf`](docs/Bantu-Programming-Language-v1.2.2.pdf) | Any | Official guide (still the v1.2.2 edition) |

The one-line installers above consume these assets, so `curl … | sh` is the recommended path on every platform.

## Quick Start

Bantu ships as a **single static binary** with a built-in PATH integrator
and an offline package manager — so you can scaffold, install, and run new
Bantu projects with the same ergonomics as `npm init`, `cargo new`, or
Spring Initializr. **No internet required.**

### One-time setup (Linux / macOS)

The [one-line installer](#install-standalone-one-line) above is the recommended
path — it detects your OS/arch, installs the binary onto your `PATH`, and
verifies it. To also seed the offline package registry:

```bash
curl -fsSL https://raw.githubusercontent.com/AsseySilivestir/Bantu/main/scripts/installers/install.sh | sh

# optional: seed the local package registry
bantu setup --seed

# verify (open a NEW terminal if PATH was just changed)
bantu --version
# → Bantu v1.4.0
```

Prefer a graphical install on macOS? Download `Bantu-<ver>-macos-<arch>.pkg`
from the [releases page](https://github.com/AsseySilivestir/Bantu/releases) and
double-click it — it installs `bantu` to `/usr/local/bin`.

### One-time setup (Windows x64)

No Visual Studio, no CMake, no compilation required. Either run the one-liner:

```powershell
irm https://raw.githubusercontent.com/AsseySilivestir/Bantu/main/scripts/installers/install.ps1 | iex
```

…or download `Bantu-<ver>-x64.msi` from the
[releases page](https://github.com/AsseySilivestir/Bantu/releases) and double-click it.

Either way you get:
- `bantu.exe` installed to `%LOCALAPPDATA%\Bantu\bin\` (one-liner) or `Program Files\Bantu` (MSI)
- That folder added to your `PATH`
- An entry in *Add/Remove Programs* (MSI)

Open a **new** Command Prompt (so PATH reloads) and verify:

```bat
bantu --version
:: → Bantu v1.4.0
```

To uninstall later: run `uninstall.bat` from the original zip folder,
or use *Add/Remove Programs* in Windows Settings.

### One-time setup (macOS) — build from source

The v1.3.2 release ships pre-built binaries for **Linux x86-64**, **macOS**, and
**Windows x64** only. There is no pre-built macOS binary in the release
(yet) — on macOS, build `bantu` from source. It's a single C++17 file
that compiles in ~30 seconds with the Xcode command-line tools.

```bash
# 1. Install Xcode command-line tools (one-time, ~200 MB)
xcode-select --install

# 2. Clone the Bantu source
git clone https://github.com/AsseySilivestir/Bantu.git
cd Bantu/bantu-src/compiler

# 3. Build (uses clang++ shipped with Xcode)
#    build-mac.sh, NOT build.sh -- build.sh is the Linux script and links
#    libcurl by its Linux soname, which fails at the link step on macOS.
./build-mac.sh

# 4. The freshly-built bantu binary lands at ./build/bantu
#    Add it to your PATH:
sudo cp build/bantu /usr/local/bin/bantu
sudo chmod +x /usr/local/bin/bantu

# 5. Open a NEW terminal, then verify
bantu --version
# → Bantu v1.4.0
```

**Optional — real PostgreSQL/MySQL/WebRTC drivers:**

The default macOS build ships deterministic stubs (same as Linux/Windows
release builds). To link real drivers:

```bash
# Install dependencies via Homebrew
brew install libpq mysql-client libdatachannel

# Rebuild with the drivers you want
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DBANTU_POSTGRES=ON \
         -DBANTU_MYSQL=ON \
         -DBANTU_WEBRTC=ON \
         -DCMAKE_PREFIX_PATH="$(brew --prefix libpq);$(brew --prefix libdatachannel)"
cmake --build . --config Release -j
sudo cp bantu /usr/local/bin/bantu
```

**Common macOS install failures and fixes:**

| Symptom | Cause | Fix |
|---|---|---|
| `xcode-select: error: command line tools are already installed` then build fails | Stale Xcode CLT | `sudo rm -rf /Library/Developer/CommandLineTools && xcode-select --install` |
| `'iostream' file not found` | Xcode CLT missing or broken | `xcode-select --install` (allow the ~200 MB install to finish) |
| `clang: error: no such file or directory: 'build.sh'` | Wrong directory | `cd Bantu/bantu-src/compiler` (build.sh lives there) |
| `ld: library ':libcurl.so.4' not found` at the link step | Ran `./build.sh`, the Linux script, on macOS | Run `./build-mac.sh` instead (or `make build`, which now picks by `uname`) |
| `bantu: command not found` after install | PATH not refreshed | Open a **new** Terminal tab, or `source ~/.zshrc` |
| `bantu installer ... --platform macos` warns "Could not locate bantu binary to bundle" | Older bantu binary using PATH-lookup fallback | Rebuild from this commit or later — `_NSGetExecutablePath` is now used |
| `permission denied: /usr/local/bin/bantu` | Owned by root | `sudo chown $(whoami) /usr/local/bin/bantu` (or reinstall with `sudo`) |
| dyld library load errors at runtime | Built with shared libpq / libdatachannel but those aren't on DYLD_LIBRARY_PATH | Either rebuild without `-DBANTU_POSTGRES=ON` or `export DYLD_LIBRARY_PATH="$(brew --prefix libpq)/lib"` |

### Building a macOS `.app` for your own Bantu app

Once Bantu itself is installed, you can package any `.b` program as a
standard macOS `.app` bundle:

```bash
cd /path/to/your-bantu-app
bantu installer server.b --platform macos --name "MyApp" --version "1.0.0"
# → dist/MyApp.app

open dist/MyApp.app       # runs it
# Distribute as a .dmg:
hdiutil create -volname 'MyApp' -srcfolder dist/MyApp.app -ov -format UDZO dist/MyApp-1.0.0.dmg
```

The `.app` bundles the `bantu` interpreter at `Contents/MacOS/bantu`
(via `_NSGetExecutablePath` — so the bundle is fully self-contained and
runs on any macOS 10.13+ machine, no Bantu install required on the
target).

### Your first project

```bash
bantu init myproject         # new CLI project
cd myproject
bantu run                    # runs main.b

# Or scaffold a Sua web app (Spring Initializr-style)
bantu init --web shop
cd shop && bantu run server.b

# Install packages (offline, from the seeded local registry)
bantu search                 # browse available packages
bantu add math-utils         # install + add to bantu.json
bantu list                   # show installed packages
```

### VSCode extension (optional, recommended)

```bash
code --install-extension bantu-vscode-1.3.0.vsix
```

Gives you `.b` syntax highlighting, autocomplete, hover hints, snippets,
Go-to-Symbol, and the **blue-B file icon** in the VSCode explorer.

## Hello, Bantu!

```bantu
// hello.b
print("Hello, Bantu!");
```

```bash
bantu run hello.b
# → Hello, Bantu!
```

## Modular App (v1.2.2 `include`)

```bantu
// server.b
include "./db.b";              // direct — brings listPosts, getPost, createPost into scope
include "./routes.b" as routes; // namespaced — exposes routes.registerAll(sua)

initDb();
routes.registerAll(sua);
sua.server.listen(3000);
```

## Sua Web Framework

```bantu
sua.server.get("/api/health", def($req, $res) {
    $res.json({ "ok": true, "version": "1.2.2" });
});

sua.server.post("/api/users", def($req, $res) {
    $name = $req.body["name"];
    $id = createUser($name);
    $res.status(201);
    $res.json({ "id": $id, "name": $name });
});

sua.server.listen(3000);
```

Full reference: **[docs/sua.md](docs/sua.md)** — routing, `$req`/`$res`, static files, the HTTP
client, and known limitations.

### Progressive Web Apps

One config call makes any sua app installable and offline-capable, and adds push notifications.
Modelled on Python's django-pwa (see [docs/pwa-research.md](docs/pwa-research.md)).

```bantu
sua.pwa.configure({
    "name": "My App",
    "theme_color": "#2563eb",
    "icons": [{"src": "/icons/icon-192.png", "sizes": "192x192", "type": "image/png"}],
    "precache": ["/", "/css/app.css"]
});
```

That auto-registers `/manifest.json`, `/serviceworker.js`, `/offline` and `/pwa.js`, and injects the
`<head>` tags into your HTML. Start a new one with `bantu init --pwa <name>`.

Push notifications are real Web Push — RFC 8291 payload encryption and RFC 8292 VAPID signing,
implemented natively:

```bantu
$keys = sua.push.keys("./vapid.json");
sua.push.configure({
    "public_key": $keys.public_key,
    "private_key": $keys.private_key,
    "subject": "mailto:you@example.com"
});

sua.push.send_all({"head": "Build finished", "body": "All tests passed.", "url": "/builds"});
```

## Database Drivers

```bantu
// SQLite (always available)
sua.sqlite.connect("app.db");
$rows = sua.sqlite.query("SELECT * FROM users");

// PostgreSQL (real with -DBANTU_POSTGRES=ON)
sua.postgres.connect("host=localhost dbname=app user=postgres password=secret");
$rows = sua.postgres.query("SELECT * FROM users");

// MySQL (real with -DBANTU_MYSQL=ON)
sua.mysql.connect("localhost", "root", "secret", "app", 3306);
$rows = sua.mysql.query("SELECT * FROM users");
```

## ORM (Django + ultraorm style)

Prefer models and query builders to raw SQL? Bantu ships a full ORM written in
Bantu itself — models, chained/lazy querysets with field lookups (`age__gte`,
`name__icontains`, `id__in`, …), `Q` objects for OR/NOT, bulk insert, auto-diff
migrations, and one-line database switching across SQLite/Postgres/MySQL.

```bantu
include "lib/orm.b" as orm;

$conn = orm.open({"driver": "sqlite", "path": "app.db"});
$User = orm.model($conn, "users", [
    orm.pk("id"),
    orm.field("name",  "text", {"nullable": false}),
    orm.field("age",   "int",  {})
]);

orm.insert($User, {"name": "Ada", "age": 36});
$adults = orm.all(orm.orderBy(orm.filter(orm.query($User), [["age__gte", 18]]), ["-age"]));
```

Full reference: **[docs/orm.md](docs/orm.md)** · library: [`lib/orm.b`](lib/orm.b) ·
tests: `bantu run lib/orm_test.b` · demo: `bantu run samples/orm-demo/main.b`.

## WebRTC (v1.2.2)

```bantu
$peer  = sua.webrtc.peer("alice");
$offer = sua.webrtc.createOffer("alice");
$chan  = sua.webrtc.dataChannel("chat");
sua.webrtc.send("chat", "hello, world!");
```

## Build Desktop Installers (v1.2.2 NEW — cross-platform, incl. Android)

The `bantu installer` command packages any Bantu project into a single
self-contained desktop installer — **the installer bundles the Bantu
interpreter itself**, so end users can run your app on machines that
don't have Bantu installed. Ship the installer to a friend, they
double-click it, the app appears in their launcher. No internet required.

```bash
bantu installer                            # auto-detect host platform
bantu installer app.b --platform linux     # → dist/<name>_<ver>_amd64.deb
bantu installer app.b --platform windows   # → dist/<name>-Setup-<ver>.exe
bantu installer app.b --platform macos     # → dist/<Name>.app
bantu installer app.b --platform android   # → dist/android/<name>/ (Android Studio project + APK)
```

| Platform | Output | What it does |
|---|---|---|
| **Linux**   | `.deb` + `.desktop` entry | Bundles `bantu` at `/usr/lib/<name>/`, drops launcher at `/usr/bin/<name>`, adds app launcher icon |
| **Windows** | NSIS `.exe` installer     | Installs to `%LOCALAPPDATA%\<name>`, adds Start Menu shortcut, registers uninstaller in *Add/Remove Programs* |
| **macOS**   | `.app` bundle             | Standard `Contents/{MacOS,Resources}` layout with `Info.plist` — wrap into `.dmg` with `hdiutil` |
| **Android** | Android Studio project    | Full Gradle project under `dist/android/<name>/` — bundles `.b` sources in `assets/`, optional arm64 `bantu` in `jniLibs/`, builds a debug APK via `./build-apk.sh`. App runs fully offline in a WebView pointed at the bundled Bantu HTTP server. |

### Android specifics

The Android target generates a complete, ready-to-build Android Studio
project. End users sideload the resulting `app-debug.apk` on any Android
7.0+ phone — **no Bantu installed on the device required**.

The project bundles:

- your `.b` source files + `bantu.json` under `app/src/main/assets/bantu/`
- a pre-built `arm64-v8a/libbantu.so` under `app/src/main/jniLibs/`
  (if you provide one — see `BUILD-ANDROID.md` for NDK cross-compile
  instructions; the installer looks in `./android/libbantu.so`,
  `~/.bantu/android/arm64-v8a/libbantu.so`, or `$BANTU_ANDROID_ARM64`)
- a `MainActivity.kt` that launches `./bantu run <entry>.b` as a
  subprocess and renders the Sua web app in a WebView
- a `build-apk.sh` wrapper that runs `gradle assembleDebug`

```bash
# Generate the Android project from your Bantu web app
bantu installer app.b --platform android

# Build the APK (one-time: install Android SDK + NDK + cross-compile bantu for arm64)
cd dist/android/MyApp
./build-apk.sh

# Install on a connected phone
adb install -r app-debug.apk
```

Options: `--name`, `--version`, `--icon`, `--bundle-bantu` / `--no-bundle-bantu`.
Defaults are read from `bantu.json` if present. See **Chapter 9** of the
official guide PDF for the full walkthrough.

### Legacy: Build Windows Installer (v1.2.1)

The older `bantu build-windows` command (Windows-only NSIS installer) is
still available for backwards compatibility:

```bash
# Generates dist/MyApp-Setup-1.0.0.exe (NSIS installer, Windows-only)
bantu build-windows --name "MyApp" --version "1.0.0"
```

For new projects, prefer `bantu installer --platform windows`.

## Build from Source (optional — only if you want to hack on Bantu itself)

You only need this if you're contributing to Bantu or want a custom build
with the optional real PostgreSQL / MySQL / WebRTC drivers. **For normal
use, just download the pre-built release zip** (Linux or Windows) — see
the [Download](#download) section above.

```bash
git clone https://github.com/AsseySilivestir/Bantu.git
cd Bantu/bantu-src/compiler
mkdir build && cd build

# Default build (stub drivers, ~660 KB binary)
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Full build with all real drivers
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DBANTU_POSTGRES=ON \
         -DBANTU_MYSQL=ON \
         -DBANTU_WEBRTC=ON
make -j$(nproc)

sudo cp bantu /usr/local/bin/
bantu --version    # → Bantu v1.4.0
```

## Repository Layout

```
Bantu/
├── bantu-src/compiler/      # C++17 interpreter (lexer, parser, evaluator, server, package_manager)
│   ├── src/
│   │   ├── main.cpp         # CLI entry point (run/build/init/setup/installer/build-windows/bench/...)
│   │   ├── lexer.hpp        # Tokenizer + keywords
│   │   ├── parser.hpp       # Recursive-descent parser
│   │   ├── evaluator.hpp    # Tree-walking evaluator (3.4k lines, includes sua.* framework)
│   │   ├── module_resolver.hpp  # [v1.2.2] include path resolution
│   │   ├── ndarray_*.hpp    # [v1.4.0] the nd_* array kernels (numba's native half)
│   │   ├── parallel.hpp     # [v1.4.0] the deterministic thread pool
│   │   ├── engine_req.hpp   # [v1.4.0] the "bantu" engine field and floor tables
│   │   ├── bantu_version.hpp # [v1.4.0] the one place the version number lives
│   │   └── ...
│   └── CMakeLists.txt       # Build config (with -DBANTU_POSTGRES/MYSQL/WEBRTC flags)
├── drivers/                 # [v1.2.2] Optional real-driver glue
│   ├── postgres_driver.hpp  # libpq wrapper (HAS_LIBPQ)
│   ├── mysql_driver.hpp     # mysqlclient wrapper (HAS_MYSQL)
│   └── webrtc_engine.hpp    # libdatachannel wrapper (HAS_RTC)
├── vscode-extension/        # [v1.2.2] VSCode extension
│   ├── package.json
│   ├── syntaxes/bantu.tmLanguage.json
│   ├── snippets/bantu.json
│   ├── language/bantu-language-configuration.json
│   ├── icons/               # blue-B file icon (light + dark)
│   ├── src/                 # TypeScript sources (extension, completion, hover, symbol, task)
│   └── README.md
├── windows-installer/       # [v1.2.2] NSIS template reference
├── samples/                 # [v1.2.2] Real apps
│   ├── blogsite/            # Modular Sua + SQLite blog (uses include keyword)
│   ├── webrtc-chat/         # WebRTC signaling + browser UI
│   └── pg-dashboard/        # PostgreSQL analytics dashboard
├── docs/
│   └── Bantu-Programming-Language-v1.2.2.pdf  # 36-page official guide (Dracula theme)
├── numba/                   # [v1.4.0] NumPy-class arrays, in Bantu
├── btorch/                  # [v1.4.0] PyTorch-shaped deep learning, in Bantu
├── pillow/                  # [v1.4.0] imaging, differential-checked against Pillow 13
├── arctic/                  # [v1.4.0] columnar frames (CSV/Feather/Parquet/SQLite)
├── bplot/                   # [v1.4.0] plotting on a from-scratch raster backend
├── bkit/                    # [v1.4.0] classical ML, scikit-learn's shape, with a GBDT
├── hash/ crypto/ uuid/      # [v1.4.0] SHA-2, HMAC, AES-GCM, Ed25519, P-256, UUIDs
├── orm/ lugha/ random/      # [v1.4.0] ORM, language helpers, distributions
├── tests/                   # 92 Bantu suites, run by tests/*.sh and bantu run
├── tools/                   # fixture generators and the reference-corpus fetcher
├── windows/                 # Windows .bat helpers (start, stop, reset-db)
├── public/                  # Sua default static files
├── README.md                # This file
├── CHANGELOG.md             # v1.0.0 → … → v1.3.2 → v1.4.0 (unreleased)
├── LICENSE                  # MIT
└── QUICKSTART.md
```

## Documentation

- **Official guide:** [`docs/Bantu-Programming-Language-v1.2.2.pdf`](docs/Bantu-Programming-Language-v1.2.2.pdf) — 36 pages, Dracula-themed, covers every feature including `bantu installer`
- **The ecosystem plan:** [`docs/ecosystem-architecture.md`](docs/ecosystem-architecture.md) — what belongs in a package and what belongs in the binary, the dependency DAG, and every decision with the reason it was made
- **Interpreter internals:** [`docs/interpreter-performance.md`](docs/interpreter-performance.md) — what the evaluator actually spends its time on, measured rather than guessed, and the two phases of fixes that followed: dispatch on a type tag instead of `dynamic_cast` (5–6× on straight-line code), then interned names, a scope pool and a call path that stopped asking the scope chain the same question three times (a further 1.33–1.93×). §7.5 records what is still deliberately unfixed, and why
- **Array internals:** [`docs/numba-architecture.md`](docs/numba-architecture.md) and [`docs/numba-dtype-architecture.md`](docs/numba-dtype-architecture.md) — the three-tier kernel loop, dtypes, the thread pool's determinism contract
- **Library docs:** [`docs/numba.md`](docs/numba.md) · [`docs/btorch.md`](docs/btorch.md) · [`docs/pillow.md`](docs/pillow.md) · [`docs/arctic.md`](docs/arctic.md) · [`docs/bplot.md`](docs/bplot.md) · [`docs/bkit.md`](docs/bkit.md) and [`docs/bkit-tutorial.md`](docs/bkit-tutorial.md)
- **Machine learning design:** [`docs/bkit-architecture.md`](docs/bkit-architecture.md) — the estimator protocol, the preprocessing transformers, `ColumnTransformer`, the `tree_` native family, the histogram-based gradient booster built on it, and §16 on what the accuracy gates found: five defects that 1,749 unit assertions could not see, and the `max_features` measurement that closes the gap to scikit-learn from 2.9 points to 0.1
- **Generative models:** [`docs/generative-architecture.md`](docs/generative-architecture.md) — what a GAN actually costs on this stack, measured: the package layer is within 5% of its kernels, so the work is all below it. Includes what is reachable (images at 64–128px, audio) and what is not (video), with the condition for revisiting
- **Decision logs:** `numba-suite/DECISIONS.md`, `btorch-suite/DECISIONS.md` and their siblings — every non-obvious choice, including the ones that turned out wrong and what replaced them
- **Quick start:** [`QUICKSTART.md`](QUICKSTART.md)
- **Samples:** [`samples/`](samples/) — three runnable apps
- **Regression across interpreter versions:** `tools/differential_regression.sh` runs every suite and sample under two interpreters — the baseline taken straight out of git, since `bantu` is tracked — and compares their output byte for byte, so a change in what a *program* does cannot hide behind a green suite
- **Test data:** `tools/get_pillow_reference.sh` verifies pillow's 2,911-file differential corpus against `tests/fixtures/pillow/reference.sha256` in 0.21 s with no network, and fetches it from a pinned commit if a partial or sparse checkout left it out. CI runs it ahead of the suites on both Linux and macOS. `samples/bkit/get_datasets.sh` (79 MB) and `samples/bkit/get_mnist.sh` (54 MB) fetch the accuracy-gate datasets, which are *not* in the repository
- **VSCode extension:** [`vscode-extension/README.md`](vscode-extension/README.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)

## Community

- **Source:** https://github.com/AsseySilivestir/Bantu
- **Issues:** https://github.com/AsseySilivestir/Bantu/issues
- **Original fork:** https://github.com/AsseySilivestir/bantusua-local

## License

MIT — see [LICENSE](LICENSE).

## Attribution

Bantu was created by **Assey Silivestir Peter**. The language is named after the Bantu language family spoken across sub-Saharan Africa — a nod to the developer's Tanzanian roots and the language's goal of being accessible to developers in low-bandwidth, offline-first environments.

---

*v1.3.2 is the last published release (September 2026). v1.4.0 is in development in this tree.*
