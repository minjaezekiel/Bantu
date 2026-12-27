# The Bantu AI/ML ecosystem — architecture and plan

How Bantu gets a competitive machine-learning stack, what goes where, and in
what order. This is the umbrella document: each stage below links to its own
design doc, and each new package gets the usual
`<pkg>-suite/{ROADMAP,DECISIONS,CHANGELOG}.md` triplet once it starts.

Written after `btorch` 1.0.0 shipped (MNIST: 98.16% MLP, 98.98% LeNet-5). The
question that prompted it was "should all of this be one package?" — the answer
is no, and the reasoning is [E2](#e2).

---

**Generative models** (GANs for images, voices and video) are a target laid over
these stages rather than a stage of their own, because what they need is spread
across all three tiers. Their design, and the measurements that decide the order
of the work, are in
[generative-architecture.md](generative-architecture.md) — including the finding
that the package layer costs only 5% over its kernels, so the work is almost
entirely below it.

## 1. Three tiers, not two

The framing that resolves most of the packaging questions. Every item on the
roadmap splits across three places, and **the highest-leverage work is not in a
package at all**:

| tier | what lives there | versioned with | example |
|---|---|---|---|
| **1. The binary** | native kernel families | the language | `nd_matmul`, `tree_hist`, `tok_bpe` |
| **2. Packages** | pure Bantu over those atoms | themselves, via the registry | `numba`, `btorch`, `bkit` |
| **3. Neither** | patterns, samples, CLI subcommands, docs | nothing | the serving pattern |

f32, threading, a packed GEMM, FFT, int8 matmul and histogram split-finding are
**all tier 1**. They ship inside `bantu`. A package cannot add a dtype, cannot
start a thread pool, and cannot make a kernel faster — so planning stage 1 as a
package would have been a category error.

Tier 3 is the one that gets forgotten. Not everything useful is a library.

---

## 2. The dependency graph

Strictly a DAG. An arrow means "depends on". Nothing points left.

```
                         ┌──────────────┐
                         │ bantu binary │   nd_ col_ bp_ tree_ tok_ sp_ q8_
                         └──────┬───────┘
                                │
                         ┌──────▼───────┐
                         │    numba     │   arrays, dtypes, FFT, RNG authority
                         └──┬────┬───┬──┘
              ┌─────────────┘    │   └──────────────┬─────────────┐
              │                  │                  │             │
        ┌─────▼─────┐      ┌─────▼─────┐      ┌─────▼────┐  ┌─────▼────┐
        │  arctic   │      │  btorch   │      │  bsci    │  │  btext   │
        │ dataframes│      │ autograd  │      │  scipy   │  │tokenizers│
        │ + parquet │      │ + nn      │      │          │  │          │
        └─────┬─────┘      └──┬─────┬──┘      └────┬─────┘  └────┬─────┘
              │               │     │               │             │
              │         ┌─────▼──┐  │               │             │
              │         │ bonnx  │  │               │             │
              │         │ import │  │               │             │
              │         └────────┘  │               │             │
              │                     │               │             │
              └──────────┬──────────┴───────────────┘             │
                         │                                        │
                   ┌─────▼──────┐                                 │
                   │    bkit    │◄────────────────────────────────┘
                   │ classical  │   (btext vectorizers implement
                   │     ML     │    bkit's transformer protocol)
                   └─────┬──────┘
                         │
                   ┌─────▼──────┐        ┌──────────┐
                   │   bstats   │        │ bvision  │──► pillow, btorch
                   │ statsmodels│        │transforms│
                   └────────────┘        └──────────┘
```

Two edges deserve comment:

- **`bsci` does not depend on `btorch`** ([E18](#e18)). `bsci.optimize` takes a
  plain objective plus an optional gradient over numba arrays. A btorch user
  bridges it with a five-line documented pattern. Pointing the arrow the other
  way would make every scientific-computing user install an autograd engine.
- **`btext` → `bkit` is a protocol edge, not a code edge in the obvious
  direction.** `btext`'s vectorizers implement `bkit`'s transformer protocol so
  they drop into a `Pipeline`. That means `btext` depends on `bkit` for the
  protocol definition only — which is why the protocol is defined in a single
  small file that is cheap to depend on ([E12](#e12)).

---

## 3. Package map

**Four new packages, two deferred.**

| package | analogue | contains | native family | depends on | stage |
|---|---|---|---|---|---|
| **`bkit`** | scikit-learn **+** xgboost/lightgbm | preprocessing, model selection, metrics, linear models, pipelines, trees, **GBDT**, k-means/PCA, naive Bayes, kNN, SVM | `tree_` | numba, arctic | 3 |
| **`bonnx`** | onnxruntime (import side) | ONNX model import → `nn.Module`; export later | — | numba, btorch | 4 |
| **`btext`** | tokenizers + sklearn.feature_extraction.text | BPE/WordPiece/Unigram, normalizers, vocab, tf-idf, n-grams | `tok_` | numba, bkit | 5 |
| **`bsci`** | scipy | optimize, stats, signal, sparse, interpolate, special | `sp_` | numba | 6 |
| **`sauti`** | librosa + soundfile | WAV read/write, framing/windows/STFT, mel filterbanks, MFCC, resample, SpecAugment, Griffin–Lim | — | numba | gen |
| `bvision` *(deferred)* | torchvision | augmentation, transforms, CIFAR/ImageFolder readers | — | pillow, btorch | — |
| `bstats` *(deferred)* | statsmodels | GLM, ARIMA/ETS, survival, inference | — | bsci, arctic | — |

**Existing packages that grow instead:**

| item | home | why not its own package |
|---|---|---|
| dtype templating, f32, threading, packed GEMM, FFT, `nd_memmap`, int8 dtype | **binary + `numba`** | it is the array layer; a package cannot add a dtype |
| RNN/GRU/LSTM, MultiheadAttention, TransformerEncoder | **`btorch`** (`rnn.b`, `attention.b`) | they are `nn.Module`s over primitives that already exist; torch ships them in core |
| the four adversarial objectives, `gradient_penalty`, R1, spectral norm, generator EMA | **`btorch`** (`gan.b`) | a loss is not a layer, and a GAN's correctness lives almost entirely in its objective |
| `InstanceNorm2d`, `GroupNorm`, `PixelShuffle`, `Upsample` | **`btorch`** (`nn.b`) | same as ConvTranspose2d below |
| ConvTranspose2d, grouped/depthwise conv, AdaptiveAvgPool2d | **`btorch`** (`nn.b`) | same |
| int8 quantization | **`btorch`** (`quant.b`) | it must know every layer type to swap it ([E5](#e5)) |
| Parquet, Arrow, out-of-core scans | **`arctic`** | Parquet is a dataframe format; arctic already has optional Arrow |

---

## 4. Native family allocation

Adding a native prefix means adding a row to `kNativeFamilies` in
`bantu-src/compiler/src/types.hpp:499`, so that an unbound name produces the
stale-binary diagnosis rather than a bare `Undefined variable` (B21). Families
are a deliberate, enumerable commitment — not an accident.

| family | owner | status | added in |
|---|---|---|---|
| `nd_` | numba | shipped | — |
| `col_` | arctic | shipped | — |
| `bp_` | bplot / raster | shipped | — |
| `aead_` `sodium_` `pwhash_` `b64url_` `ct_` | crypto | shipped | — |
| `webpush_` | Web Push | shipped | — |
| `gc_` | the collector | shipped | — |
| **`tree_`** | bkit | **shipped** | stage 3 (K7) |
| **`tok_`** | btext | planned | stage 5 |
| **`q8_`** | btorch.quant | planned | stage 6 |
| **`sp_`** | bsci.sparse | planned | stage 6 |

**No `pb_` family.** ONNX parsing needs a varint/length-delimited scanner, and
the first instinct is to make it native. The decision is to **measure first**
([E9](#e9)): write the reader in Bantu over `nd_frombytes`, profile it on a
100 MB model, and add `pb_` only if it is the bottleneck. The project's own
norm is that two of three performance suspects were wrong when last measured.

---

## 5. The five contracts

These must be settled once. Each is cheap now and expensive after three
packages have each invented their own.

### C1 — One estimator protocol

`bkit` defines it; `btext` vectorizers and (later) `bvision` transforms conform.

```
fit($X, $y)              -> this            // $y null for unsupervised
predict($X)              -> array
predict_proba($X)        -> array           // classifiers only
transform($X)            -> array           // transformers only
fit_transform($X, $y)    -> array
score($X, $y)            -> number
get_params()             -> dict            // for grid search
set_params($dict)        -> this
clone()                  -> a fresh unfitted copy with the same params
```

`clone()` is not optional: cross-validation must refit from scratch, and
reusing a fitted estimator across folds leaks the test set into training. That
is a silent correctness bug that still produces a plausible score — the same
class of failure as B10 ("a falling loss is not evidence").

### C2 — One dataset protocol

`btorch.data.Dataset` already defines `len()` / `get(i)`. `bvision` and `btext`
datasets **extend** it. They do not reinvent it, and `DataLoader` works on all
of them without a special case.

### C3 — One model container

`.btsd` already exists: a JSON header over a binary payload with a SHA-256
(B23). `bkit` saves GBDTs and scalers into **the same container** with a
different `kind` field in the header — it does not invent `.bkit`.

```json
{ "kind": "btorch.module" | "bkit.estimator" | "btext.tokenizer",
  "format_version": 1, "...": "per-kind payload description" }
```

One loader, one integrity story, and one `bantu inspect <file>` that works on
any model any package produced. Twelve distinct load-failure messages already
exist; they should not be written thrice.

### C4 — One RNG

`nd_seed` (native, thread-local) is already the single authority, and
`bt.manual_seed` delegates to it. `bkit`'s KFold shuffle, `btext`'s sampling
and `bvision`'s augmentation **must** delegate too, never carry their own
state. Reproducibility is the ecosystem's differentiator; it dies quietly if
each package seeds separately.

*Consequence for stage 1:* `nd_seed` is documented as per-thread. A thread pool
([E15](#e15)) must therefore either seed deterministically per partition or
keep all RNG on the calling thread. Resolved in
[`numba-dtype-architecture.md`](numba-dtype-architecture.md).

### C5 — One metrics home

`ds.accuracy` currently lives in `btorch/datasets.b`. Once `bkit.metrics`
exists, that is the wrong house: move it, leave a delegating alias in btorch so
no existing script breaks, and note the deprecation in the CHANGELOG.

---

## 6. Decisions

Numbered so code comments, tests and CHANGELOGs can cite them. A decision is
recorded when a different choice was genuinely available.

<a id="e1"></a>
### E1 — Kernels in the binary, libraries in packages, patterns in neither
See §1. The corollary that matters: a package's `package.json` must be able to
declare a **language** floor, not just package versions ([E17](#e17)).

<a id="e2"></a>
### E2 — Not one mega-package
A single `bai` fails for a concrete reason, not an aesthetic one: **btorch is
at 1.0.0 behind MNIST accuracy gates.** Put a tokenizer in the same package and
every tokenizer change must clear a 107-second CNN epoch to merge — blast
radius becomes release cadence. And `bonnx` will churn for a year as operators
are added while a GBDT can reach 1.0 in weeks; those cannot share a version
number honestly.

Twelve packages fails too: each costs a manifest, a suite triplet, a docs page,
a tutorial, a test tier and a registry publish. btorch just paid that bill.

**The rule:** *if A is always installed with B, they are one package.*

**Rejected:** grouping by technique (all the "linear" things together, all the
"tree" things together). Users do not install by technique.

<a id="e3"></a>
### E3 — GBDT lives inside `bkit`
In Python, `xgboost` is separate from `scikit-learn` because they are separate
*organizations* — not for architectural reasons. Metrics, preprocessing and
cross-validation are exactly what wraps a GBDT in practice, so splitting forces
co-installation anyway. [E2](#e2)'s rule applies: merge.

<a id="e4"></a>
### E4 — FFT lives in `numba`, not `bsci`
NumPy has `numpy.fft`, and that is correct: a DFT is an array transform. So
`nd_fft`/`nd_rfft`/`nd_ifft` are kernels exposed through numba, and
`bsci.signal` builds windows, spectrograms, filters, `convolve` and `resample`
on top.

**Rejected:** FFT in bsci. It would mean a numba user cannot transform an array
without a scipy-class dependency, which inverts the layering.

<a id="e5"></a>
### E5 — Quantization lives inside `btorch`
It must know every layer type in order to swap it. A separate package breaks
every time `nn.b` adds a layer — a dependency edge pointing at a moving
internal API. torch ships `torch.quantization` in core for the same reason.

<a id="e6"></a>
### E6 — Parquet/Arrow in `arctic`; memory-mapping in `numba`
Parquet is a dataframe format and arctic already has optional Arrow. `nd_memmap`
belongs in numba because NumPy has `memmap` and the thing being mapped is an
array. Neither is a new package.

<a id="e7"></a>
### E7 — Serving is a sample, not a package
It is `btorch` + `sua` + a documented pattern. Write
`samples/btorch/serve.b`. If that sample gets copied three times in real use,
*then* it is a package. Not before.

**Rejected:** a `bserve` package now. Batching, model registry, warm-up and
health checks are perhaps 300 lines, but designing them without a single user
is how you get an API nobody wants and cannot remove.

<a id="e8"></a>
### E8 — Experiment tracking is deferred entirely
A run directory, a metrics JSONL and a config snapshot cover 80% of it, and
`.btsd` plus `bplot` cover the rest. Revisit only if stages 3–6 produce a real
need.

<a id="e9"></a>
### E9 — No general protobuf package; a minimal reader inside `bonnx`
ONNX has a fixed schema. A general protobuf library is a year of work for a
feature nobody asked for. Write the wire-format reader in Bantu inside bonnx,
profile it on a 100 MB model, and promote it to a `pb_` native family **only if
measured to be the bottleneck** — not on suspicion.

<a id="e10"></a>
### E10 — One model container: `.btsd` with a `kind` header
See [C3](#c3-one-model-container).

<a id="e11"></a>
### E11 — `nd_seed` is the only RNG
See [C4](#c4-one-rng).

<a id="e12"></a>
### E12 — The estimator protocol is defined by `bkit`, in one small file
`bkit/base.b` holds the protocol and nothing else, so `btext` can depend on it
without pulling in GBDT, SVMs and cross-validation. A protocol defined inside a
large module becomes a reason not to conform.

<a id="e13"></a>
### E13 — The dataset protocol is defined by `btorch.data`
See [C2](#c2-one-dataset-protocol). It already exists and already works; a
second one would be strictly worse.

<a id="e14"></a>
### E14 — Metrics move to `bkit.metrics`, with an alias left behind
See [C5](#c5-one-metrics-home). Non-destructive: the language is in production,
so nothing that works today may stop working.

<a id="e15"></a>
### E15 — Threading uses a deterministic fixed partition, not work stealing
**The single most consequential decision here.** A work-stealing pool changes
floating-point reduction order run to run, which makes results irreproducible —
killing the determinism-and-audit story that is Bantu's best differentiator
against PyTorch.

So: a thread pool with a **fixed partition computed from shape and thread
count**, giving bit-identical results regardless of how many threads run, plus
`nd_set_threads(n)`. Slightly slower than work stealing. Keeps the property
that makes the stack worth choosing in a regulated setting.

**Rejected:** (a) work stealing, for the reason above; (b) language-level
threads, which touch the GC and the evaluator and are a far larger change for
the same arithmetic benefit.

<a id="e16"></a>
### E16 — The dtype templating pass precedes f32
Every kernel today has an f64 fast path and a generic path. Adding f32 and
int8 by hand turns that into a 4×2 matrix of hand-written branches. Template
each kernel once over `T` **first**, then add dtypes. More boring; the
difference between a week and a quarter at stage 6.

Grounded: the surface is **76 `DType::F64` branches** and ~44 `double*` sites
across `ndarray_*`, and `NdArray::ptr<T>()` is **already templated** with
`offset`/`strides` counted in **elements, not bytes** — so f32 requires no
stride arithmetic changes at all. The job is bounded.

<a id="e17"></a>
### E17 — `package.json` gains a `bantu` engine field
No manifest has one today (verified across the tree). The moment `btorch` 1.1
needs `nd_fft`, it depends on a **binary** version, not a package version, and
the manifest cannot say so. The failure mode is the stale-binary bug already
fixed once (B21), arriving through the registry and reported as
`Undefined variable: nd_fft`.

<a id="e22"></a>
### E22 — the version number had stopped moving, and that is what broke the manifest

E17 predicted the engine field would be needed "the moment `btorch` 1.1 needs
`nd_fft`". Checking before writing the parser showed the deadline had passed
long ago: **v1.3.2 (2026-09-06) is the last release, and it contains no native
builtins at all.** 409 of today's 456 registered builtins postdate it. Nine
packages in the registry require a binary nobody can download.

The cause is not the manifest format. It is that the version number stopped
being part of the work: five libraries' worth of native surface landed under
one unchanged version string, which is also why the stale-install bug (B21) was
invisible enough to need a build id.

So the rule is written where the number is defined, in `src/bantu_version.hpp`:
**a new native family or builtin bumps the minor.** A floor table cannot name a
version that does not exist, and a package author cannot declare a floor that
has never shipped.

<a id="e23"></a>
### E23 — a floor is computed from the code, not remembered by the author

`bantu engine <dir>` scans a package's `.b` files for native builtin calls, maps
each to its family's floor, and reports the maximum — and `bantu doctor` prints
three numbers per package: what the sources imply, what the manifest declares,
and what is running. A declaration *lower* than the implication is a failure,
not a warning, because that is the case that installs on a binary which cannot
run it.

The scan skips comments and string literals, so `// nd_fft( is next` cannot
raise a package's floor: a false positive is still wrong, and it would be
reported to the author as a fact about their code.

It also covers **syntax**, which it did not at first — and the first version of
this section recorded that as a known limit. It was not an acceptable one. The
grammar has grown too, and a pure-Bantu package using a construct an older
parser rejects is in the same position as one calling a builtin that does not
exist, except it fails at parse time with a message about a brace. E25 has the
features, how they were found, and the oracle that keeps the list honest.

<a id="e25"></a>
### E25 — the syntax floor, found by asking the old binary

The builtin floor was the easy half. The grammar has grown too, and
`bantu engine` said nothing about it — so a pure-Bantu package using a
post-1.3.2 construct would declare no floor at all and fail at parse time on an
older binary, with a message about a brace.

Enumerating grammar changes from the parser diff was the obvious approach and
the wrong one. **v1.3.2 is 22 source files and builds in about a minute**, so it
can be asked instead: feed it a snippet, see whether it parses. That turned a
reading exercise into a measurement, and the measurement found four features:

| feature | what v1.3.2 does |
|---|---|
| `else if` chains | rejects; it needed `else { if ... }` |
| `extends mod.Class` | stops at the dot |
| `implements mod.Iface` | stops at the dot |
| an exponent literal inside `( )` or `[ ]` | takes `e300` for an identifier |

The fourth one is why the oracle earns its keep. With the first three
implemented, the detector agreed with the oracle on **59 of 60** source files in
this repository — and the one disagreement was `btorch.b`, where v1.3.2 reports
`Expected ')' after arguments (got: 'e300')` on `pad(..., 0.0 - 1.0e300)`. No
amount of reading the keyword tables would have found that: **no keywords were
added since 1.3.2 at all** (seven were de-reserved), so a keyword diff says the
grammar never changed.

The exponent rule also has a genuine edge, and it is the kind that a guess gets
wrong in both directions: v1.3.2 **accepts** `$z = 1.0e300;` and `return
1.0e300;`, and **rejects** `f(1.0e300)`, `(1.0e300)`, `[1.0e300]` and
`if (1.0e300 > 1)`. So the detector tracks bracket depth and counts `{` as a
bracket only in a value position — because a block brace is not a bracket, and
flagging `def g() { return 1.0e300; }` would be a false positive.

Of the 60 files in the eleven packages here, **12 are rejected by the 1.3.2
parser** (arctic, pillow, btorch, lugha). The limitation this replaces was not
theoretical; it was simply invisible, because those packages' *builtin* floors
were already 1.4.0 and so the right answer came out for the wrong reason.

`tests/engine_syntax_oracle.sh` rebuilds the oracle and re-derives every
verdict: 60 files plus 14 constructs, and it skips cleanly with a message when
git or a compiler is unavailable rather than passing silently. A feature missing
from the table shows up there as a file the oracle rejects and the detector
passes, which is exactly how the fourth one surfaced.

<a id="e24"></a>
### E24 — the table is checked against the BINARY, not against the sources

`bantu engine --check-table` asks the running interpreter which builtins it
registers and asserts each is either in the last release's baseline
(`tests/builtins_v1.3.2.txt`, taken from git) or covered by the floor table.

This was going to be a source grep over registration calls, and the grep was
written first. It missed **26 builtins** — `exp`, `log2`, `sinh`, `tanh`,
`cbrt`, `isnan`, `degrees` and the rest of the scalar math family — because
they are registered through a helper the pattern did not know about. The binary
knew. A gate that reads the sources is a gate on the sources; a gate that asks
the binary is a gate on what users get.

<a id="e26"></a>
### E26 — a builtin the floor table does not know is skipped, not reported

`--check-table` found eleven builtins with no floor: `format` and the ten
`tree_*` kernels that bkit's histogram trees are built on. That is the finding.
**The defect is what happened to them on the other side of the subsystem.**

`bantu engine bkit` printed this, and it is wrong in a way nothing flagged:

```
  native builtins called:  69
  floor implied:           1.4.0   (by nd)
  floor declared:          ">=1.4.0"  -> >= 1.4.0
  [OK]
```

bkit calls eight distinct `tree_*` kernels across 41 call sites in `tree.b` and
`ensemble.b`. **Not one of them appears in that list of 69.** The scan is

```cpp
const Family* f = familyFor(word);
if (!f) continue;                      // ← here
```

and `familyFor` returns `nullptr` for two completely different things: a name
that needs no floor because v1.3.2 already shipped it (`print`, `abs`, `len`),
and a name that needs one and nobody wrote it down. The scanner cannot tell
them apart, so it treats both as "not my problem" and moves on.

The floor it derived is right, and it is right **by coincidence**: `tree_*`
first shipped in the same release as `nd`, so the maximum came out the same.
Had the tree kernels landed in 1.5.0, bkit would have declared `>=1.4.0`,
installed happily on a 1.4.0 binary, and died inside `tree.b` on
`Undefined variable: tree_hist` — which is, word for word, the failure the
engine field was built to abolish. The subsystem's own header says a
requirement nobody can parse must not quietly become "any version". A builtin
nobody has placed must not quietly become "needs nothing" for the same reason.

So the skip is closed rather than the table merely filled. Three parts:

1. **The v1.3.2 baseline moves into the header** as `baselineV132()`. It was
   only ever readable from `bantu-src/compiler/tests/builtins_v1.3.2.txt`,
   relative to the working directory, which is why only `--check-table` could
   use it — an installed binary has no repository to read. The list is a frozen
   historical fact (49 names, released 2026-09-06, commit `7f4b2aa`), so
   embedding it costs nothing and makes the check work for a user who has
   `bantu` and no clone. `--check-table` now cross-checks the file against the
   embedded copy, so the two cannot drift apart silently.

2. **The scan records what it cannot place.** `scanSourceFloor` takes the set
   of builtins the running binary registers. A called name that the binary
   registers, that is absent from the baseline, and that no family claims goes
   into `SourceFloor::unplaced` instead of being dropped.

3. **`bantu engine <dir>` fails on a non-empty `unplaced`**, and says plainly
   that the interpreter's table is incomplete rather than blaming the package —
   because it is the interpreter's table that is wrong, and the package author
   cannot fix it.

4. **The scan reads every source file the package owns.** Looking for the first
   three, a fourth turned up: `sourceFloorOfDir` listed ONE directory and
   stopped. pillow keeps six of its thirty-four `.b` files in `pillow/codecs/`,
   so the scan read 82% of the package. `codecs/png.b` holds the only calls to
   `bp_crc32` and `bp_zlib` in all of pillow: the package depends on **bplot's**
   raster family, and the tool whose entire job is to find a package's
   dependencies reported neither. The names do appear at the top level, in
   three comments in `deflate.b` — which the scan correctly ignores, since a
   floor must come from what the code CALLS, so there was no second source of
   evidence to catch it. Right floor again, coincidence again: `bp_` is also
   1.4.0. The count went 91 → 95.

   It now descends, and what it refuses to descend into carries as much weight:
   `bantu_modules` holds installed dependencies whose calls belong to *them*,
   and attributing numba's `nd_*` to pillow would be a floor derived from
   someone else's code. Dot-directories are tooling. Depth is bounded at 8 so a
   symlink loop cannot turn a version check into a hang.

The order matters: filling in `tree_` and `format` makes today's eleven go
away, and only closing the skip stops the twelfth from being silent.

**Three of the four were the same mistake** — a check whose picture of the
subject is incomplete, and which reports on the part it can see with the same
confidence it would report on the whole. The table could not place a name, so it
skipped it; the walk could not see a directory, so it ignored it; the suite's
package list was typed, so it covered what somebody remembered. None of the
three had a way to say "I did not look at everything", and a check that cannot
say that will eventually say "[OK]" about nothing in particular.

<a id="e27"></a>
### E27 — the gate that no scheduled thing ran

Both of these failures were sitting in the working tree, reproducible in under
a second, for as long as the kernels had existed. `tests/engine_field_test.sh`
and `tests/numba_surface_test.sh` were written precisely to catch them and
**neither is run by CI**. The macOS job runs a hand-maintained list of 25
shell suites; these two are not on it. The linux job runs no shell suite at all.

A gate nobody runs is documentation. Both are added to the macOS job and to
the linux job — to *both*, deliberately, even though the check looks
platform-independent: the two builds do not register the same set. A builtin
that exists only behind `#ifdef __linux__`, or only when libsodium is linked,
is invisible to a gate that runs on one platform. `zsh` joins the linux job's
apt line, because both suites are zsh scripts and running them under bash
produces fake syntax errors rather than results.

The hand-maintained list is itself the smaller version of this bug, and
`engine_field_test.sh` had caught it in its own way: its package loop was
eleven directory names typed out by hand, and **bkit was not among them** —
the one package whose builtins were missing from the table. The loop now
derives the list from the filesystem: every directory holding a `package.json`
whose `main` ends in `.b`. A new package is covered the day it exists.

**The audit was then run over the other three packages, and it is the gate that
was missing rather than the wrappers.** `numba_surface_test.sh` existed only
for numba; arctic, bkit and bplot had none, and eleven more kernels were
sitting unreached — every one of them for as long as it had existed, with no
test able to fail about it. `tests/package_surface_test.sh` now covers all
three, exemptions as data with a reason each, and runs in both CI jobs.

Nine of the eleven are legitimately exempt, for four different reasons, which
is the point of recording a reason rather than a count: test oracles in bkit
(K92) and bplot, `bp_crc32` and `bp_zlib` which are **production code in
pillow** rather than test-only as bplot's own architecture doc claimed, and
`bp_png_save`, a redundant path that was *measured* before being left alone
(433 ms against `bp_png` + `writefile`'s 433 ms; BP39).

The other two were real, and finding them needed the method to change.
**A name diff is not a reachability check.** It is sound for numba, a flat
façade where a mention of `nd_sum` IS the wrapper. arctic is a Series/DataFrame
API, where a mention can be an internal use that exposes nothing: `col_where`
is mentioned by `Series.clip`, which pins values to bounds with it, so the diff
reported it covered while `Series` had **no conditional method of any kind**.
Measuring mentions would have closed the audit with the most-used conditional
in any dataframe library still unreachable from the package. So the shell gate
is the necessary half — nothing is forgotten — and a Bantu suite per package is
the sufficient half, calling each capability the way a caller reaches it
(`tests/arctic_surface_test.b`, 23/23). The gate's own header says so, because
a check that is mistaken for a stronger one is worse than no check (A9).

<a id="e20"></a>
### E20 — stage 1 is resequenced: value-ordered, not completion-ordered
**The original order inside stage 1 was wrong, and re-deriving it from
dependencies rather than from tidiness is what showed it.**

It said D2b (generic ufunc functors) → D3 (threading) → D4 (packed GEMM). But
**D2b's entire benefit was gated behind D4.** f32 was unusable for training
until `nd_matmul` preserved it (N31), so making f32 element-wise arithmetic
happen at f32 width delivered nothing to anybody: there were no f32 models to
run it on. Putting the gated item first is the one ordering that cannot pay.

So D4's **f32-GEMM half was pulled forward** and done first, together with D2c
(the btorch plumbing). That turns f32 from a shipped-but-unusable dtype into a
working one — the worst state to leave anything in is "built, tested, and
reachable by nobody".

Revised order, by value delivered per unit of risk:

| | item | why here |
|---|---|---|
| ✅ | **f32 GEMM + D2c** | completes a shipped feature; halves model and optimizer memory |
| ✅ | **D3 deterministic threading** | the largest multiplier that exists (core count), and the one stage 3 also wants |
| ✅ | **stage 2** (the `bantu` engine field) | a package can state which binary it needs; nine of them needed one never released |
| ✅ | **stage 3 (`bkit`)** | where the paying work is — **COMPLETE, K0–K13**: 12 modules, 37 leaf estimators + 2 composites, 1,839 assertions, six accuracy gates on real data |
| after | **D4 packed GEMM** (skinny shapes) | helps convolution only |
| after | **D2b** generic functors | helps f32 element-wise only |
| after | **`nd_nanvar` / `nd_nanstd` / `nd_nanquantile`** | the four scalers refuse `NaN` only because these do not exist ([K14]); the Welford and selection kernels are already written and already thread |

<a id="e21"></a>
### E21 — stage 1 and stage 3 are interleaved, not swapped
The open trade was: *GBDTs are nearly insensitive to f32 vs f64, so should
`bkit` jump ahead of the array layer?* Neither "yes" nor "no" is the best
answer.

**`bkit` does not need f32 at all** — its hot structure is a byte-per-cell
binned matrix ([K1]) and its hot loop is integer bin indexing with float
accumulation. True.

**But `bkit` badly wants D3.** `tree_hist` is O(samples x features) per node and
partitions cleanly over samples: each thread builds a partial histogram and the
partials are summed in fixed index order, so it is race-free *and*
deterministic by construction — exactly the shape D3's fixed-partition design
([E15]) serves. Built before D3, `bkit` either ships single-threaded or gets
revisited; built after, it gets the cores nearly free.

So the right cut is not between stages, it is **through** stage 1:

- take the stage-1 parts that either complete a shipped feature (f32 GEMM) or
  multiply `bkit` (D3 threading), **then** do stage 2 and `bkit`;
- defer the stage-1 parts that serve narrower constituencies — D4's packed-GEMM
  half (convolution) and D2b (f32 element-wise) — until after.

`bkit` therefore moves **earlier** than the original plan, without `bkit`
paying for a single-threaded histogram or the array layer being left
half-finished.

**Requirement this places on D3:** the thread pool must be a *reusable
primitive*, not something welded into the `nd_*` kernels, because `tree_` and
later `tok_` need it too. If D3 ships a pool that only `nd_*` can call, this
interleave stops working and `bkit` is back to single-threaded.

---

<a id="e18"></a>
### E18 — `bsci.optimize` does not depend on `btorch`
See §2. The bridge is a documented pattern, not a dependency edge.

<a id="e19"></a>
### E19 — f64 remains the default dtype, forever
f32 is opt-in. Every existing test must pass unchanged after stage 1, bit for
bit. A default-dtype change would silently alter every published result and
every gradcheck tolerance in the tree.

---

<a id="e28"></a>
### E28 — a stale blocker hid a real one, and the stage table hid that bkit was done

Three findings from reading the ecosystem's own resume points against the code
(2026-12-16), recorded because the *shape* of each recurs:

**1. The stale blocker.** `bonnx-suite/ROADMAP.md` said O1 was "blocked on stage
1 item D2 (`f32`)". D2 shipped long ago. A blocker is written once, when it is
true, and then nothing re-reads it when the thing it names lands — so stage 4
had sat behind a sentence that stopped being true several stages ago. Clearing
it is one `git log`; the cost of not clearing it was the stage.

**2. What was behind it.** Checking the cleared blocker rather than simply
deleting it found a real one, narrower and in a different package:
`nd_frombytes(buf, "f32")` returned an **f64** array, because `parseElem` in
`ndarray_native.cpp` mapped `"f32"` to `DType::F64`. The readers predate the
f32 dtype and were never revisited when it arrived. A 10M-parameter payload —
O1's own gate shape, and the shape of an ONNX initializer — arrived as 80 MB in
148 ms where it should be 40 MB; now 40 MB in **47 ms**. Half the memory and
3.1× the speed at the one door every model comes through. The lesson is not
"check blockers", it is **check the thing the blocker names, not the blocker**:
had the sentence simply been deleted as stale, O1's weight loading would have
been built on a doubling it could not see. Full account: [N47]; the
half-carried-out plan item that allowed it is marked in
[`numba-dtype-architecture.md`](numba-dtype-architecture.md) §2.2 item 5.

**3. The stage table said bkit was next.** It had said `K3 next` while bkit's own
roadmap said *complete, K0–K13, 1,839 assertions, six accuracy gates* — in two
rows of this file, both stale, both pointing a reader at work that was finished.
A per-package roadmap gets updated because the person updating it is inside that
package; the cross-package table does not, because nobody is ever inside it. That
is a structural reason to re-derive this table from the package roadmaps when any
stage closes, not a reason to be more careful.


<a id="e29"></a>
### E29 — the substrate was broken, and a measurement taken on it would have justified the wrong fix

Behind the stale blocker of [E28](#e28) there was a second real one, and it was
not in `bonnx` or in `numba`. It was in the language.

`Value` carried its string payload **by value**, and reading a variable returns
a `Value` copy — so **every mention of a string variable deep-copied the whole
string**. Reading one byte out of a 16 MB buffer cost 4.6 ms; out of the 100 MB
ONNX model that `bonnx` O1 is specified against, ~29 ms. A reader that touched
50,000 header bytes — conservative for a ResNet-18 — would have spent 24 minutes
on the headers of a file it never finished.

**The hazard this is an instance of is worth more than the bug.** O1's fourth
roadmap item is *"profile on a 100 MB model: decides whether a `pb_` native
family is needed"*, and [E9] commits the project to settling that by
measurement. Had the reader been written and profiled first, the measurement
would have been honest, reproducible, and would have said that protobuf parsing
in Bantu is hopeless — and the project would have acquired a native protobuf
family it does not need, permanently, on good evidence.

A profile bounds the program *on the substrate it ran on*. "Measure, don't
guess" is right and insufficient; the missing half is **check that what you are
measuring is the thing you think you are measuring.** The tell here was
available before any bonnx code existed: the same operation against buffers
4,096× apart in size cost 2,719× more, and a ratio that tracks the input size
means a copy, whatever the absolute numbers are.

Fixed at the root rather than in `bonnx`: the payload is copy-on-write above 32
bytes and inline below it, so the three rows above are now flat
(`docs/interpreter-performance.md` §8). The reader was then written in Bantu,
profiled as the roadmap asks, and the answer is no `pb_` family — on a
substrate where that answer means something.

**A third hand-typed package list.** `engine_syntax_oracle.sh` still iterated
`hash crypto uuid random numba arctic pillow btorch bplot orm lugha` — eleven
names by hand, with **bkit not among them**, which is precisely the defect
[E26](#e26)/[E27](#e27) found in `package_surface_test.sh` and the engine floor
table and that was fixed *there*. bkit has been complete since before that file
was last touched and was never checked by it; `bonnx` would have been the second
omission. The list is now derived the way `engine_field_test.sh` derives its
own — every top-level directory with a `package.json` whose `main` is a `.b`
file — with the same guard against a discovery that silently comes back empty.
It finds **13**.

The pattern is worth naming, because this is three for three: **a gate that
enumerates its own subjects by hand reports ALL GREEN over a subset, and the
report looks identical to real coverage.** Fixing one instance does not fix the
others, so when one is found the right move is to grep for the rest.

Two smaller lessons came with it, both from the project's own guard rails
working:

* **The first fix was a 1.64× regression on short strings** and
  `benchmarks/bigstring.b`'s guard rows caught it before it shipped. A
  performance phase needs a benchmark for the case it is *not* trying to
  improve, or it trades silently.
* **The structural prediction about where the time would go was inverted** —
  [O6]. Three for three now, against btorch phase 9's two-of-three.

<a id="e30"></a>
### E30 — profiling a package produced a fix to the language, for the second time running

[E29](#e29) was found before `bonnx` O1 was written. This one was found *by*
`bonnx` O2, and the tell was a number that looked good.

The O2 schema reader builds one dict per protobuf message, so it was profiled
against the bare wire walk it sits on — and it measured **1.35×** it. That is
the wrong shape for "my code is slow" and the right shape for "the primitive is
slow", so the primitives were measured instead:

| operation | cost |
|---|---:|
| an interpreted function call | 0.49 µs |
| reading a dict field | 0.09 µs |
| **one key in a dict literal** | **0.55 µs** |

One key cost more than a whole function call, and an eight-key dict — an ONNX
node, a sua request — cost 4.7 µs to build. Two causes, both visible in the
source. `BantuOrderedMap` built its hash index **from the first key**, so every
insertion paid an `unordered_map` node allocation and a second heap copy of the
key string; a three-key cursor allocated six times. And `evalDict` ended
`return Value(std::move(obj));` where the only constructor that could bind to it
took a `const ObjectMap&` — so **the move moved nothing and every dict literal
in the language was copied whole**, then the original destroyed.

Fixed at the root: the index is lazy above 16 entries, `Value` has an
`ObjectMap&&` overload, and `evalDict` reserves the key count it already knows.
An eight-key dict went from 10.84 µs to 1.70 µs and the ONNX walk 1.41× faster
end to end (`interpreter-performance.md` §9). It is every dict in every package
— arctic's columns, bkit's estimator state, btorch's `state_dict`, sua's request
and response objects — and it had been there since `BantuOrderedMap` was written
to fix a *correctness* bug and never profiled.

**The pattern, now twice:** the package at the top of the stack is where the
language's costs become legible, because it is the first thing to do a cheap
operation tens of thousands of times. Both of the fixes that came out of
`bonnx` are in the interpreter and neither is in `bonnx`.

**The corollary for reviews.** Both defects read as correct. `index_.emplace`
next to `items_.emplace_back` looks like a map maintaining its invariants;
`Value(std::move(obj))` looks like the optimisation it fails to be. Neither is
the kind of line anyone flags, and only a measurement with a *unit to compare
against* — "a key costs more than a call" — makes them visible. That unit is why
`benchmarks/dictcost.b` leads with a function-call row.

---

## 7. The stages

Order fixed by the user. Each stage's gates follow btorch's six tiers: feature,
differential, gradcheck (where gradients exist), stress, regression,
sanitizers. **Every stage re-runs `benchmarks/run.sh`** so an interpreter-wide
regression cannot hide.

| stage | what | where | design doc |
|---|---|---|---|
| **1** | dtype templating → f32 → **f32 GEMM** → deterministic threading → (packed GEMM, generic functors deferred — E20) | binary + `numba` | [`numba-dtype-architecture.md`](numba-dtype-architecture.md) |
| **2** | the engine field + dependency check | binary (package manager) | ✅ done — §7.2 below |
| **3** | `bkit` with GBDT | new package | [`bkit-architecture.md`](bkit-architecture.md) |
| **4** | `bonnx` import | new package | [`bonnx-architecture.md`](bonnx-architecture.md) |
| **5** | `btext` + btorch phase 8 | new package + `btorch` | [`btext-architecture.md`](btext-architecture.md) |
| **6** | int8 quant + `bsci` | `btorch` + new package | [`bsci-architecture.md`](bsci-architecture.md) |

### 7.1 Stage 1 — the array layer (multiplies everything below)

Phases tracked in [`../numba-suite/ROADMAP.md`](../numba-suite/ROADMAP.md) as
D1–D4. Full design in
[`numba-dtype-architecture.md`](numba-dtype-architecture.md).

| phase | item | gate |
|---|---|---|
| **D1** | dtype templating pass — `load<T>`/`store<T>`, `itemsize`, `promote`, a dispatch macro replacing the hand-written `if (cdt == F64)` pairs | **every existing test bit-identical**; no new dtype yet |
| **D2** | `f32` dtype end to end — construction, ufuncs, reductions, linalg, sort, manip, I/O, `nd_astype` | f32 within 1e-6 of the f64 answer; f64 paths bit-identical; memory halves |
| **D3** | deterministic threading — fixed partition, `nd_set_threads(n)` | **bit-identical across 1/2/4/8/16 threads**; ASan+TSan clean, TSan on the *integrated* build and not only a component harness (N33) |
| **D4** | packed GEMM micro-kernel for skinny shapes (`K=25, N=6`) | the three conv matmuls faster; `numba_fastpath_test.b` still exact |

Why first: it multiplies every stage below. f32 halves memory and doubles SIMD
width; threading multiplies by core count; the packed GEMM closes the
convolution gap that phase 9 measured and left open.

The counter-argument, stated honestly: **GBDTs on tabular data are nearly
insensitive to f32 vs f64 and are the commercially valuable item.** If
`bkit` landing sooner matters more than every later package being faster, stages
1 and 3 swap. The order below reflects the choice made.

### 7.2 Stage 2 — the engine field (small; unblocks safe publishing)

| phase | item | gate |
|---|---|---|
| **L0** | the version number moves when a native family lands | one place defines it; the floor table cannot name a version that does not exist |
| **L1** | `"bantu": ">=1.4.0"` parsed from `package.json` into `Manifest` | malformed ranges rejected by name |
| **L2** | `bantu install` refuses, with the required version and the current build id, before writing any file | a too-old binary produces one clear message, not a runtime `Undefined variable` |
| **L3** | backfill every existing manifest with the floor it actually needs | `bantu doctor` reports each package's floor against the running build |
| **L4** | a native-family → minimum-version table, so `nd_fft` maps to a stated floor | adding a kernel without updating the table fails a test |
| **L5** | the **syntax** floor as well as the builtin one, checked against the v1.3.2 parser itself | every file that parser rejects is flagged, and every file it accepts is not (E25) |

Deliberately before stage 3: `bkit` ships a new native family (`tree_`), and it
is the first package that would hit this trap in the wild.

#### L0, which the evidence forced

E17 said "the moment `btorch` 1.1 needs `nd_fft`, it depends on a binary
version and the manifest cannot say so". Checking the version history before
writing the parser showed the problem is not in the future tense.

The released versions are 1.1.0 (2026-06-17) through **1.3.2 (2026-09-06)**,
and 1.3.2 is still what `BANTU_VERSION` reports. The native sources tell the
rest:

| native family | first commit | in 1.3.2? |
|---|---|---|
| `crypto_*`, `sha256_*` | 2026-08-28 | **no** |
| `col_*` (dataframe) | 2026-09-06 | **no** |
| `nd_*` (ndarray) | 2026-09-13 | **no** |
| `raster_*` (imaging) | 2026-09-16 | **no** |
| `nd_set_threads` | 2026-11-10 | **no** |

`git ls-tree` at the 1.3.2 tag lists 22 files in `compiler/src`, and none of
them is `ndarray_native.cpp`, `raster_native.cpp`, `dataframe_native.hpp` or
`crypto_native.hpp`. **No released binary contains a single `nd_*` builtin.**

So every package in the registry today — `hash`, `crypto`, `uuid`, `random`,
`numba`, `arctic`, `pillow`, `btorch`, `bplot` — requires a binary that has
never been released. A user who installs `numba` with the 1.3.2 they downloaded
gets `Undefined variable: nd_zeros`, which is E17's failure mode arriving
already, for nine packages, rather than later for one.

That makes the version bump part of the work rather than a release chore: a
floor table is worthless if every floor it can honestly state is a version that
does not exist. **1.4.0** is the first release with the native families, so it
is the floor for all of them, and the engine field's first job is to say so.

#### What the range syntax accepts, and what it refuses

`>=1.4.0`, `^1.4.0` (same major, at least this), `~1.4.0` (same major and
minor), `>1.4.0`, a bare `1.4.0` (treated as `>=`, because an engine
requirement of *exactly* one build is almost never what a package author
means), and `*` or absent for "any".

Refused **by name**, with the unsupported token quoted back: compound ranges
(`>=1.2 <2.0`), alternatives (`1.2 || 1.3`), upper bounds (`<2.0.0`),
prerelease and build metadata. An upper bound is the interesting refusal: "this
package does not work on newer Bantu" is a real thing to want to say, but
nobody can know it at publish time, and a field that encodes a guess about the
future would make every future release look broken. A package that genuinely
breaks on a later binary is a bug report, not a manifest entry.

#### Where the floor comes from

Not from the author's memory. `bantu engine <dir>` scans a package's `.b` files
for native builtin calls, maps each to its family's floor, and reports the
maximum — so the backfill in L3 is computed from what the code actually calls,
and an author who adds an `nd_fft` call is told the floor moved. The same
computation backs `bantu doctor`, which compares three numbers per package: the
floor its sources imply, the floor its manifest declares, and the version
running.

### 7.3 Stage 3 — `bkit` (where the paying work is)

Phases K0–K12 in [`../bkit-suite/ROADMAP.md`](../bkit-suite/ROADMAP.md);
design in [`bkit-architecture.md`](bkit-architecture.md).

The headline is **K7–K8**: histogram-based trees and a gradient-boosting
implementation of xgboost/lightgbm class. Blunt truth behind the ordering —
most production tabular ML is GBDT, not deep learning, and btorch cannot do it.

### 7.4 Stage 4 — `bonnx` import (relevance without a training-speed race)

Phases O0–O8 in [`../bonnx-suite/ROADMAP.md`](../bonnx-suite/ROADMAP.md).

Strategically the highest-leverage single package: train on a GPU in PyTorch,
deploy with one static Bantu binary at the edge. It buys access to the world's
existing models without competing on training throughput, which is a race this
stack cannot win and should not enter.

### 7.5 Stage 5 — `btext` + btorch phase 8 (opens NLP)

`btext` phases T0–T7 in
[`../btext-suite/ROADMAP.md`](../btext-suite/ROADMAP.md); btorch's sequence
layers as phase 8 in
[`../btorch-suite/ROADMAP.md`](../btorch-suite/ROADMAP.md). Paired because
neither is useful alone: a tokenizer with nothing to feed, or an attention
layer with no way to turn text into ids.

### 7.6 Stage 6 — int8 quantization + `bsci` (edge inference, then science)

Quantization as `btorch/quant.b` plus the `q8_` family; `bsci` phases S0–S6 in
[`../bsci-suite/ROADMAP.md`](../bsci-suite/ROADMAP.md).

int8 is the performance story for a stack with no GPU: 4× the arithmetic
throughput and 4× less memory, pairing exactly with the static-binary
deployment wedge.

---

## 8. Not scheduled

Honest list of things identified as valuable and deliberately left out of the
six stages, so they are not mistaken for oversights:

| item | why not now |
|---|---|
| `nd_memmap` / out-of-core arrays | needed only once a dataset exceeds RAM; no such dataset in the tree yet |
| `bvision` | `bkit` + `pillow` cover the near-term cases; torchvision's value is its model zoo, which `bonnx` supplies instead |
| `bstats` | depends on `bsci.optimize` (stage 6), so it cannot start earlier |
| ONNX **export** | import is the asymmetric win; export matters only once models are *trained* here at scale |
| distributed training | no multi-machine story, and stage 1's threading is the honest ceiling |
| GPU | a different project; the wedge is explicitly CPU + static binary |
| A4 `super.method()` | still deferred from btorch phase A; nothing in stages 1–6 needs it |
| f16 / bf16 | revisit after f32 and int8 prove the templating holds |

---

## 9. Open questions

Recorded rather than guessed, with the measurement that would settle each.

1. ~~**Does the protobuf reader need to be native?**~~ **Settled 2026-12-27:
   no.** A 100 MB model parses and loads every weight in **493 ms**
   (`tests/bonnx_wire_stress.b`). The prediction behind the question was
   inverted, though: it expected the blobs to dominate, and the split is
   450 ms of header work to 43 ms of weights — the per-field Bantu work is
   **~91 %** of the load. The answer stands on "fast enough", not on the reason
   given for expecting it ([E29](#e29), [O6]).
2. **How much does the packed GEMM actually buy at `K=25, N=6`?** The inner
   loop is too short to vectorise; the win may be in the packing, not the
   kernel. Measure before committing to D4's scope.
3. **Can threading stay bit-identical for `nd_sum`?** Pairwise summation's tree
   shape depends on partition size. A fixed partition fixes the shape, but the
   result will differ from the single-threaded answer unless the partition is
   also used at one thread. Stage 1 must decide whether "identical across
   thread counts" includes `n=1` — see
   [`numba-dtype-architecture.md`](numba-dtype-architecture.md) §5.
4. **Does `bkit` need `arctic` at all, or just numba arrays?** A GBDT wants
   column-major access and missing-value handling, which is arctic's job. But
   the dependency is heavy for a user who already has arrays. Possibly two
   entry points.
5. **Is `tree_` one family or does `bkit` also need `hist_`?** Depends on
   whether binning is reusable outside trees.

---

## Where to resume

**Stage 1: D1, D2a, D2c, D4's f32 half and D3a/D3b are done. D3c is next, then stage 2 and `bkit`.**

| item | state |
|---|---|
| **D1** dtype templating pass | ✅ done — 18 suites green, `numba_fastpath_test.b` exact, paired A/B shows no regression |
| **D2a** f32 in numba | ✅ done — `tests/numba_f32_test.b` 78/78; stores in 4 bytes, **computes in double** (N29) |
| **D4 f32 GEMM** (half of D4, pulled forward — E20) | ✅ done — `nd_matmul`/`nd_dot` preserve f32 with an **f64 accumulator**; measured 5.93e-08 at K=1024 |
| **D2c** btorch f32 plumbing | ✅ done — `set_default_dtype`, optional dtype on 9 constructors, `Module.to/float/double/dtype`, f32 `.btsd`; `tests/btorch_f32_test.b` 36/36. **MNIST MLP in f32: 97.99% against f64's 98.16%, on exactly half the memory (210.8 MB vs 421.0 MB)** |
| **D3a** threaded matmul | ✅ done — `parallel.hpp` as a reusable primitive, `nd_set_threads`; **1024³ matmul 5.95 → 30.25 GFLOP/s (5.09x)**, fwd1 4.5x, bwd1 4.0x, MNIST epoch 1.56x; bit-identical at 1/2/3/4/8/16 threads, `tests/numba_threading_test.b` 57/57. TSan on the **integrated** interpreter found a lifetime bug the determinism suite could not see (N33) |
| **D3b** threaded element-wise ufuncs | ✅ done — only the compute-bound ops, measured: **`exp` 4.83x, `log` 5.51x, `power` 5.06x at n=1M**, while `add` is 0.83x threaded and so is left sequential (N34). `tests/numba_elemwise_threads_test.b` 376/376; the pool now rethrows a body's exception by lowest chunk index (N35) |
| **D3c** reductions | ✅ mostly done, and it turned out not to be about threads at all. Measuring first found a **27x loop-order defect**: `nd_sum` axis 0 took 66 ms where axis 1 took 2.4 ms. Inverting the loops is bit-identical and gives **sum 13.3x, max 16.1x, min 17.1x**, plus 1.83x on the contiguous `max` whose NaN early-return blocked vectorisation (N37). After that the fused sum is at the memory bus (12.46 GB/s), so threading it would buy nothing — only the compute-bound `nd_var`/`nd_std` (0.92 GB/s, a division per element) is still worth threads. `tests/numba_reduce_axis_test.b` 79/79 |
| **stage 2** the engine field | ✅ done — `"bantu": ">=1.4.0"` parsed and enforced before any file is written; `bantu engine` computes a package's floor from the builtins its sources call; the floor table checked against the running binary, not the sources (E22–E24). The finding that forced it: **v1.3.2 contains no native builtins at all**, so all 11 packages required a binary that had never been released. **Completed 2026-12-16 (E26–E27):** the table was missing `format` and bkit's ten `tree_*` kernels, a builtin the table could not place was being silently skipped rather than reported, the package loop was eleven names typed by hand with bkit not among them, and neither gate was run by CI |
| **stage 3 (`bkit`)** | ✅ done — K0–K13, 1,839 assertions, six accuracy gates; K13 put it 1.2 points *ahead* of a matched scikit-learn forest at `max_features="sqrt"` ([K91]) |
| **stage 4 (`bonnx`)** | **in progress** — O0, O1 and O2 done (2026-12-27): `bonnx/wire.b`, the protobuf wire reader (107 assertions; a 100 MB model loads in 493 ms and a 10M-parameter tensor in 46 ms, so **no `pb_` native family**, [O6]) and `bonnx/schema.b`, the six ONNX messages (156 feature and refusal assertions plus a tier-4 stress suite). O3, the MLP operator set, is next. Its recorded blocker, "stage 1 item D2 (f32)", was stale — but **three** real ones were found behind it, every one outside bonnx: `nd_frombytes` read f32 as f64 ([E28](#e28), [N47]); a Bantu string was deep-copied on every read, which made any reader over a model file quadratic ([E29](#e29)); and a dict key cost more than a function call while every dict literal was copied whole ([E30](#e30)) |
| **D4** packed GEMM (skinny shapes) | deferred — helps convolution only |
| **D2b** generic ufunc functors | deferred — helps f32 element-wise only; its benefit was gated behind D4 (E20) |

Three things f32 falsified, each of which would have been silent, and each now
pinned by a named assertion rather than by luck:

- **N28** — a bare Bantu number is an f64 array, so `f32 + 0.5` returned f64.
  One scalar multiply undid the dtype. Fixed with weak scalars.
- **N30** — three kernels encoded "not f64 therefore i64", so `nd_cumsum` on
  f32 returned **i64** and truncated 1116.8 to 1117.
- **N31** — linear algebra still returns f64, which is why D2c is *blocked*
  rather than merely pending.

Read in this order:
1. this file (you are here)
2. [`numba-dtype-architecture.md`](numba-dtype-architecture.md) — §2.4 records what implementation changed about the plan
3. [`../numba-suite/ROADMAP.md`](../numba-suite/ROADMAP.md) — D1–D5 tables and the measured results
4. [`../numba-suite/DECISIONS.md`](../numba-suite/DECISIONS.md) — N23–N31
