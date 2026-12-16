# numba — Roadmap

Native `NdArray` foundations plus the pure-Bantu `numba` library that sits on them. The *atoms* (an
`NdArray` type with zero-copy views, ~150 `nd_*` kernels, operator dispatch) are native; everything
above them — the API, defaults, composed helpers — is Bantu. Design and rationale live in
[`docs/numba-architecture.md`](../docs/numba-architecture.md) and
[`DECISIONS.md`](DECISIONS.md).

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done (feature **and** stress tests green)

**Every phase is gated by five tiers, all green before it advances:**

| tier | proves | form |
|---|---|---|
| 1. feature | every builtin does what it claims, including its failure modes | `tests/numba_*_test.b`, ending `RESULT: ALL GREEN` |
| 2. differential | the answers are *right*, not merely stable | NumPy reference values embedded in the test; libm for transcendentals; pure-Bantu loops for small cases |
| 3. **stress** | it survives size, repetition and abuse | scale · RSS · adversarial input · aliasing · numerical · concurrency |
| 4. regression | nothing else broke | the whole existing suite (lang, scope, crypto, uuid, random, orm, arctic, sua, webpush) on the same build |
| 5. sanitizers | no latent memory defect | ASan + UBSan over the full numba suite |

Results recorded in [`CHANGELOG.md`](CHANGELOG.md). Every phase also re-runs `benchmarks/run.sh` so
an interpreter-wide regression cannot hide.

**Two rules that apply to every phase.** Never assert on a stringified number — `str()` gives six
significant digits and leaks scientific notation; use `nd_allclose`. Never use the C-style `for`
above 100,000 iterations — `evaluator.hpp` caps it at `safety < 100000` and exits **silently**, so a
benchmark looping 200k times reports a wrong-but-plausible number and passes.

---

## Phase 0 — Tracking docs
- [x] `docs/numba-architecture.md`
- [x] `numba-suite/ROADMAP.md`, `DECISIONS.md`, `CHANGELOG.md`

## Phase A — Adoption plumbing ✅ (first: everything else rides on it)

These are cross-cutting interpreter fixes, not numba code. Each was latent for every existing
package, so each fixes `arctic`, `hash`, `crypto`, `uuid`, `random` and `orm` at the same time.

| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| `include "numba" as np` resolves after `bantu add` | `module_resolver.hpp`: `bantu_modules/<name>/` added to the candidate list, honouring `package.json`'s `main`, then `<name>.b`/`index.b`/`main.b` | ✅ `tests/lang_module_test.b` 13/13 | ✅ manifest `main` in a subdirectory, no-manifest fallback, a `"main"`-lookalike value, explicit relative paths unaffected, missing module | [x] |
| A repeat `include` binds the alias | modules cached by canonical path; every later include binds that same namespace object (module-singleton, as in Node). `sua.include()` shares the cache | ✅ `tests/lang_module_test.b` | ✅ diamond dependency, both aliases proven to be the same object, genuine cycle terminates and is reported by name | [x] |
| `print($handle)` renders the value | `types.hpp`: a repr registry keyed by handle tag; arctic registers one for columns (numba's lands in Phase 1) | ✅ `tests/lang_repr_test.b` 17/17 | ✅ empty, single, nulls, utf8 quoting, datetime overlay, 1000/1001 summarization boundary, **100 reprs of a 200k column in 0 ms** | [x] |
| **[found] `push` was O(n²)** | it returned the mutated list, deep-copying every `Value`. `parseExpressionStatement` now marks a call whose result is discarded, so the copy is skipped; `$x = push($x, v)` still returns the list | ✅ `tests/lang_list_test.b` 23/23 | ✅ 20,000 pushes **9,616 ms → 70 ms**; 100,000 **~4 min → 271 ms**; linear scaling asserted | [x] |
| **[found] `len($var)` copied its argument** | reads the length from the real storage; a user-defined `len()` still shadows the builtin | ✅ `tests/lang_list_test.b` | ✅ `$out[len($out)] = v` ×20,000 **7,027 ms → 58 ms**; every `len` answer unchanged (list/string/dict/non-container/literal) | [x] |

Both quadratic defects were **pre-existing** — the shipped release binary reproduces them, and could
not finish `bantu bench`'s own "list push 100k" in ten minutes. Hot paths measured before and after
against that release on the same machine: 1M arithmetic loop 2,336 → 2,186 ms, `fib(24)`
1,906 → 1,941 ms, 50k dict set 171 → 178 ms. Full detail in [`CHANGELOG.md`](CHANGELOG.md).

## Phase 1 — `NdArray` core, buffers, zero-copy views ✅

Feature suite `tests/numba_array_test.b` **127/127**; stress suite `tests/numba_stress.sh` **13/13**;
full regression green (34 `tests/` suites, 31 package-local, plus the `const_bad` linter negative).

**Phase 1.1 hardening ✅** — a review of the three claimed safety properties probed each on a real
build instead of reasoning about it, and found the allocation ceiling did **not** hold: it was
per-allocation, so twelve 200 MB arrays sat live against a 2 GiB limit with no error. Fixed with
live-byte accounting plus a `BANTU_ND_MAX_BYTES` hard ceiling script cannot raise (N17). Also found
and fixed: `makeView` validated nothing (N19), `nd_slice` never type-checked its arguments and
wrapped `stride * step` to 0 via signed overflow — producing a stride-0 axis on a *writable* array
(N19) — and the limit and PRNG were process-global while sua runs handlers on detached threads (N18).
Read-only propagation was re-verified across every view- and copy-producing builtin and **held**.
See `docs/numba-security.md`.

| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| `NdArray`, `Buffer`, handle tag `"ndarray"`, `has_native("ndarray")` | `ndarray_native.{hpp,cpp}` + `ndarray_api.hpp`; registered in all four build files, that TU alone at `-O3 -ftree-vectorize` (verified in the generated CMake rules) | ✅ | — | [x] |
| Creation, introspection, astype/copy/ascontiguous, `print()` repr | 35 `nd_*` builtins; own xoshiro256++ stream so results are reproducible and independent of `random()` | ✅ | ✅ `nd_zeros([10000000])` in **47 ms** (gate 300 ms) | [x] |
| Shape ops as **views** | `nd_reshape/transpose/T/ravel/flatten/swapaxes/moveaxis/expand_dims/squeeze/slice/broadcast_to/flip` | ✅ | ✅ **zero-copy proved two ways** — `nd_base_id` compares the real buffer address, and a write through one handle is read through another. reshape+transpose of 10M: **0 ms**; strided slice: **0 ms** | [x] |
| **Security: shape-product overflow + allocation ceiling** | checked multiplication for every product; ceiling default 2 GiB, `nd_max_bytes(n)`; `broadcast_to` is `writable=false`; every index bounds-checked with the axis and extent named | ✅ 19 adversarial cases, each also asserting the message names what was wrong | ✅ **180,000 bad calls all raised catchably**, RSS +80 KB, process correct afterwards | [x] |
| Lifetime | `shared_ptr` RAII; a view keeps its base alive | ✅ a slice returned from a function whose base went out of scope still reads correctly | ✅ 200k arrays **RSS +8 KB**; 200k view chains **RSS +24 KB** | [x] |
| `np.help()`, `np.info($a)` | shipped in Phase 6 with the `numba.b` façade (`numba/numba.b`) | — | — | [x] |

One correction made during the work: `nd_is_view` first asked only "do I cover the whole buffer?",
which a transposed view does — so it reported a transpose as an independent array. It now asks
whether the buffer is shared, which is the question a user actually has.

## Phase 2 — Broadcasting and element-wise ufuncs ✅

Feature suite `tests/numba_ufunc_test.b` **111/111**; stress **19/19**; full regression **69/69**.
10M `nd_add` at **13 ms / 18.0 GB/s**, within 3% of a hand-written standalone C++ loop on the same
machine — single-core bandwidth is the wall. Three defects found by measurement and fixed: predicates
returned garbage on i64 arrays, logical ops rounded floats instead of testing truthiness, and the
kernel dispatch declared its ops as function pointers, defeating inlining and vectorization (1.69×
recovered). Non-temporal stores were **rejected on measurement** — the literature's 1.40× is an x86
result and they are slower here. See `numba-suite/CHANGELOG.md` and `docs/numba-acceleration.md`.


| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| Broadcasting ✅ | right-aligned shape rule; stretched axes get **stride 0**; errors name the axis and both extents | `tests/numba_ufunc_test.b` | ~30 shape pairs incl. every failure case with its expected message | [ ] |
| The 3-tier loop ✅ | tier 0 flat `__restrict`; tier 1 splat; tier 2 **coalesce dims** then an N-d odometer with the branch hoisted out of the inner loop | ″ | 4-D strided ops; `out=` views forcing tier 2 | [ ] |
| ~55 ufuncs + comparisons + boolean logic + `out=` ✅ | promotion `bool → i64 → f64`; i64 exact for `+ - * // %` | ″ | differential vs pure Bantu on 100k, max rel err < 1e-15; denormals, ±inf, NaN, overflow boundaries | [ ] |
| **Aliasing and writability** ✅ | overlap by buffer identity + element extent → copy (NumPy behaviour) | ″ | `nd_add($a,$a,$a)`; `out=` on a partially overlapping view; **writes through a `broadcast_to` result raise** | [ ] |
| Performance ✅ | — | — | **MEASURED: 13 ms / 18.0 GB/s on Apple M-series, vs 13.37 ms for a standalone C++ loop.** PER-PLATFORM target, not a flat 10 GB/s** — see N22: one core sustains ~10 concurrent L1 misses, capping a single thread near 8.1 GB/s at a 79 ns memory latency, so the flat figure was unreachable by construction on a high-latency cloud vCPU. Apple silicon ≥ 15 GB/s (20 was a guess; one core measured at 17.5 GB/s for the bare loop); x86 desktop ≥ 10 GB/s; shared vCPU ≥ 5 GB/s single-threaded, or ≥ 10 GB/s with the `std::thread` tier-0 if it lands | [ ] |
| Memory-system work (N22) — **NT stores measured and rejected**; threading deferred to Phase 3+ with the ceiling now confirmed reached; page-alignment and huge pages still open | page-align large buffers; `madvise(MADV_HUGEPAGE)`; a fixed-size `std::thread` parallel-for designed against sua's per-connection threads | — | NT stores measured against the scalar path on cache-resident **and** DRAM-resident sizes (they *lose* when the destination fits in cache); the thread pool must not multiply against sua's per-connection threads | [ ] |
| `out=` honours the safety gates ✅ | every destination through `requireWritable()` + `nd_shares_memory()` | `broadcast_to` as `out=` **raises**; an `out=` overlapping an input is copied or refused, never garbage | aliasing fuzzed across offset/stride/flip combinations | [ ] |
| `nd_empty` genuinely uninitialised (N20) ✅ | skip the `memset` for it alone; live-byte accounting still bounds it | contents unspecified but shape/dtype/strides correct | allocation of 10M `nd_empty` is **not** charged 40 ms of page-touching | [ ] |
| Vectorization actually happened ✅ | `-O3` per-file override + CI grep of `-fopt-info-vec-optimized` | — | tier-0 loops present in the log on **both** Linux GCC and macOS Clang | [ ] |

## Phase 3 — Reductions with `axis`, scans, sorting, indexing ✅

`tests/numba_reduce_test.b` **137/137**; stress **26/26**; regression **71/71**. The accuracy gate
came out at **2.33e-16** relative for 10M copies of `0.1`, against the 1e-12 threshold a naive
accumulator fails by construction. 10M `nd_sum` at **4 ms** (target 12). One target missed honestly:
1M `nd_argsort` at **142 ms** against 80 — see `numba-suite/CHANGELOG.md` for why it is recorded
rather than re-baselined. One defect found and fixed: storing NaN or infinity in an i64 array wrote
INT64_MIN and 0 respectively, silently.


| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| Reductions with `axis`/`keepdims` ✅ | `axis` accepts null / number / list | `tests/numba_reduce_test.b` | every axis and axis-pair of a (7,5,3) array vs embedded NumPy reference values | [ ] |
| **Accuracy** ✅ **2.33e-16** | pairwise summation for `sum`/`mean`; Welford for `var`/`std` | ″ | **sum of 10M copies of 0.1 → rel err < 1e-12** (a naive accumulator fails this by design) | [ ] |
| Scans, `diff`, `nan*` variants ✅ | `cumsum/cumprod/cummax/cummin` | ″ | all-NaN slices; empty axes | [ ] |
| Sorting and search ✅ | `sort/argsort/partition/argpartition/searchsorted/unique/unique_counts/bincount/histogram` | ″ | 10M sort; already-sorted and reverse-sorted; all-equal; NaN ordering | [ ] |
| Fancy and boolean indexing ✅ | `take/put/mask/compress/nonzero/where` | ″ | out-of-range indices **raise**; empty masks; a mask of the wrong length | [ ] |
| Performance — `nd_sum` ✅, `nd_argsort` ⚠ | — | — | 10M `nd_sum` **4 ms** (target 12) ✅; 1M `nd_argsort` **142 ms** against a target of 80 — **missed**, recorded not re-baselined: it materialises a double buffer plus an index buffer before `std::stable_sort`, where `col_argsort`'s 73 ms is a typed direct-on-buffer sort. The fix belongs with the work that would parallelise it | [ ] |

## Phase 4 — Interpreter operator / index / dot dispatch ✅  *(a language change)*

`tests/lang_native_ops_test.b` **102/102**; regression **73/73**. The ±2% benchmark gate **passes**,
but establishing that took a control group: a **byte-identical binary measured against itself**
swings up to ±1.97%, so the gate sits at this harness's noise floor and the naive before/after
readings (+13.2%, then +2.66%) were never signal. Final paired-ratio measurement against that
control: arithmetic +0.61% vs a +0.52% control, list index +0.81% vs a +0.94% control — i.e.
indistinguishable from zero. Two placement defects and one silent-zero defect found and fixed along
the way; see `numba-suite/CHANGELOG.md`.


| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| `$a + $b`, `2 * $a`, `-$a`, `$a > 0.5` ✅ | one predicted branch at the top of `evalBinaryOp`/`evalUnaryOp`, falling through to the existing switch | `tests/lang_native_ops_test.b` | mixed handle/number/string/list/dict/null operands in every position | [ ] |
| `$a[$mask]`, `$m[1]` is a view, `$m[1][2] = 9` writes through ✅ | arms in `evalIndexAccess` / `evalIndexAssign` | ″ | chained subscripts; negative indices; out-of-range **raises** | [ ] |
| Nothing else changed ✅ | — | ″ | strings still concat; `==` on lists/dicts unchanged; `&&`/`\|\|` unchanged; **full existing regression green** | [ ] |
| **The benchmark gate** ✅ | `benchmarks/hotpath.b` + a paired-ratio harness **with a control group**: the same byte-identical binary measured against itself, to establish the noise floor before claiming anything about the treatment | — | **PASSED.** Control +0.52%/+0.94%, treatment +0.61%/+0.81% — indistinguishable. The floor is ±1.97%, so the ±2% gate can only be answered with a control; without one, +2.66% reads as a regression that does not exist | [ ] |

## Phase 5 — Linear algebra ✅

`tests/numba_linalg_test.b` **69/69**; regression **75/75**. All three gates pass with room:
500×500 solve residual **1.24e-14** (gate 1e-10), 200×200 SVD reconstruction **1.97e-13**
(gate 1e-12), 1000³ matmul **255 ms / 7.8 GFLOP/s** (gate 500 ms / 4 GFLOP/s). QR orthogonality
7.8e-16, eigh orthogonality 1.1e-15. No defects found — the residual-based test design caught
nothing because there was nothing to catch.


| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| `dot/matmul/inner/outer`, transpose | blocked matmul, 64×64 tiles, `ikj` order; blocked copy-transpose | `tests/numba_linalg_test.b` | 1000×1000×1000 matmul **≤ 500 ms (≥ 4 GFLOP/s)**; batched matmul; non-conformable shapes raise | [ ] |
| LU family | partial pivoting → `solve`, `inv`, `det`, `slogdet`, `matrix_rank`; triangular substitution | ″ | 500×500 solve residual **< 1e-10**; singular and near-singular matrices **raise clearly, never return garbage** | [ ] |
| Cholesky, QR, `lstsq`, `pinv`, `norm`, `trace`, `cond` | Householder QR | ″ | non-SPD input to `cholesky` raises; rank-deficient `lstsq` | [ ] |
| `svd` (one-sided Jacobi), `eigh` (cyclic Jacobi) | N13 | ″ | SVD reconstruction 200×200 **< 1e-12**; `eigh` orthogonality ‖VᵀV−I‖ and ‖AV−VΛ‖ **< 1e-12**; ill-conditioned inputs | [ ] |

## Phase 6 — The package, the arctic bridge, the docs — PARTIAL

Done: the façade and its composed helpers (`tests/numba_pkg_test.b` **51/51**), the package
(`bantu publish` → `bantu add` → bare `include "numba" as np` **verified end to end in a clean
project**), `docs/numba.md`, `samples/numba/` and `tests/run_samples.sh` wired into both CI jobs.
Two defects fixed: `any` and other keywords could not be used as property names (latent for any dict
with a key called `number`/`string`/`delete`), and `samples/blogsite/db.b` called a `sua.sqlite`
method that does not exist — broken on the shipped release, found within minutes of writing the
sample runner.

Also done: **arctic's 21 transcendental `col_*` kernels** (native, preserving the null/NaN
distinction numba cannot express) and **the bridge** — `nd_from_column` (zero-copy borrow, proved by
buffer identity and by outliving its source), `nd_to_column` (copy, structurally), `nd_from_frame`
(column-major then a transposed view, feeding straight into `nd_lstsq`). `tests/numba_arctic_bridge_test.b`
**49/49**.

**Closed since:** `arctic.b`'s `to_ndarray()` on both `Series` and `DataFrame` (plus `from_columns`
/ `from_column`, and 21 transcendental methods on `Series`); the **sua-concurrency gate**
(`tests/numba_sua_test.sh` **8/8** — 60 concurrent handlers all correct, per-thread seeds, impossible
allocations caught with the worker still serving, live bytes exactly 0 → 0); and an
end-to-end integration suite (`tests/numba_arctic_integration_test.b` **33/33**) that found two
serious defects the unit suites could not.

**Still open: cross-platform CI has been wired into both jobs but not OBSERVED — no Linux or Windows
machine and no Docker here, so only macOS has actually run.**


| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| Composed helpers ✅ | `polyfit/polyval`, `interp`, `gradient`, `cov/corrcoef`, `meshgrid`, moving average — pure Bantu | `tests/numba_pkg_test.b` | degenerate fits; single-point interp | [ ] |
| arctic transcendentals ✅ | ~15 `col_sqrt/exp/log/…` natively, on the existing `unaryOp` shape with null propagation | `tests/arctic_transcendental_test.b` | nulls propagate; domain errors → NaN not crash | [ ] |
| The bridge ✅ | `nd_from_column` (zero-copy borrow), `nd_to_column` (copy), `nd_from_frame` (F-contiguous); `arctic.b` `to_ndarray()` behind `has_native("ndarray")` | `tests/numba_arctic_bridge_test.b` | round-trip exact; borrow **provably zero-copy via `nd_base_id`**; a column with nulls is refused by name; the borrowed array outliving the column | [ ] |
| Package, docs, gallery ✅ | `numba/{numba.b, numba_test.b, package.json}`, `docs/numba.md`, `samples/numba/`, `tests/run_samples.sh` | — | **every documented example and every sample executed by CI**; `bantu add numba` then `include "numba" as np` works from a clean project | [ ] |
| Concurrency | — | — | numba called inside a sua handler under `sua_concurrency_test.sh`; a big allocation inside a handler **raises rather than OOM-killing the worker** | [ ] |
| Cross-platform | — | — | CI green on Linux, macOS **and** Windows | [ ] |

> **Correction, recorded by bplot's B5.** The *Package, docs, gallery* row gives "every documented
> example and every sample executed by CI" as its gate. The samples half was true; **the documented
> examples were never executed by anything**. When `tests/run_doc_examples.sh` first ran `docs/numba.md`,
> two of its nine examples failed — see the numba CHANGELOG. Both are fixed and the runner is in CI,
> so the gate holds from that point, not before.

> **The same correction, a second time (2026-12-16).** `tests/numba_surface_test.sh` was written to
> assert that the façade reaches every kernel, and **nothing ran it either** — not CI, not any
> runner. It had been reporting `nd_conv2d`, `nd_conv2d_dw` and `nd_conv2d_dx` as unreachable from
> the package for as long as those kernels had existed. Both this suite and
> `tests/engine_field_test.sh` are now steps in the linux **and** macOS jobs
> (`docs/ecosystem-architecture.md` E27). The pattern is worth naming, since it is now twice: a
> gate written and not wired is indistinguishable from a gate that passes, and the roadmap row
> reads the same either way. **A row claiming a gate is not closed until something scheduled runs
> it.**

## Phase 7 — Deferred, each needing its own justification

Nothing here is scheduled. Each item lands only on a concrete measured wall, with its own gate.

- AVX2/FMA **runtime** dispatch via `__builtin_cpu_supports` (portable binary preserved), only where
  profiling shows ALU-bound — realistically matmul and transcendentals.
- Vectorizable polynomial `exp`/`log`/`sin`/`cos`, gated on **≤ 1 ULP vs libm** across a dense
  domain sample including denormals, ±inf, NaN and overflow boundaries.
- A buffer free-list, to remove first-touch page-fault cost in chained expressions.
- Threading via `nd_set_threads(k)`, default 1, only above ~1M elements, and only for matmul,
  reductions and sorts. Note sua forks workers and the evaluator is single-threaded, so a pool
  inside the interpreter needs care.
- `F32` dtype; complex; FFT.
- `BANTU_BLAS` — revisit only on a concrete user wall, macOS/Accelerate first (N12).

---

## Phase 8 — Dtypes and parallelism (ecosystem stage 1)

Three of Phase 7's deferred items now have a plan and an order: **f32**,
**threading** and **FFT**. Full design:
[`../docs/numba-dtype-architecture.md`](../docs/numba-dtype-architecture.md).
Ecosystem context:
[`../docs/ecosystem-architecture.md`](../docs/ecosystem-architecture.md)
(stage 1 — first, because it multiplies every stage after it).

Items are **D1–D5** (`N*` is taken by decisions in
[`DECISIONS.md`](DECISIONS.md)).

**What the ground actually looks like, measured before planning:**

| fact | value | where |
|---|---|---|
| `NdArray::ptr<T>()` | **already templated** | `ndarray_native.hpp:344` |
| `offset`, `strides` | **in elements, signed — not bytes** (N4) | `ndarray_native.hpp:332` |
| `DType::F64` branches | **76** across 9 files | `ndarray_*` |
| `double*` / 8-byte sites | **~44**, concentrated in linalg (11), ufunc (6), native.cpp (5) | `ndarray_*` |
| compute-dtype decision | one function, `computeDType` | `ndarray_ufunc.hpp:22` |

Strides being in elements (N4) is why f32 is tractable at all: **a 4-byte dtype
changes no stride arithmetic anywhere.**

| Item | How | Feature test | Stress test | Status |
|---|---|---|---|---|
| **D1 ✅ dtype templating pass** — no new dtype; every kernel body written once over `T` | six near-duplicate dispatch blocks → five type-templated arms (`binTier0/1/2`, `unTier0/2`), plus `extremeFast<T>` and `sumContigT<T>`; `load<T>`/`store<T>` beside `loadD`/`storeD`; `itemsize` a real table; `dtypeTraits<T>` carrying **`acc` separately from the storage type**; `NB_DISPATCH_COMPUTE` (arithmetic width) and `NB_DISPATCH_STORAGE` (stored width) for the pure-storage sites | **all 18 numba + btorch suites green**, `numba_fastpath_test.b`'s exact bit-equality assertions among them | paired A/B vs the pre-D1 binary, 6 rounds per side, alternating order, each case calibrated to ~400 ms: **no case regressed on both min and median** | [x] |
| **D2a ✅ `f32` in numba** (stores in 4 bytes; **computes in double** — N29) | `DType::F32` through the enum, `itemsize`, `dtypeName`, `dtypeFromName`, `promote`, the three generic accessors, `loadI`/`storeI`, both dispatch macros, `narrowToFloat` saturation, weak scalars (N28), `reduceDType`/`floatResultDType` (N30), f32 arms in all five ufunc tiers + `extremeFast<float>` + `sumContigT<float>` | `tests/numba_f32_test.b` **74/74**: f32 within 1e-6 of the f64 answer per op class; promotion lattice exhaustive; every reduction's and scan's result dtype asserted by name; `inf`/`NaN`/subnormal round-trips; narrowing overflow saturates rather than UB | **f64 bit-identical** (all 18 prior suites green, `numba_fastpath_test.b` exact); `nd_nbytes` f32 **exactly half** f64; accumulator split proven at **2.89e-08** on a case f32 arithmetic cannot represent | [x] |
| **D4a ✅ f32 GEMM** (half of D4, pulled forward — E20) | `gemmContigT<T>`/`gemmTransAT<T>` over the input type with the accumulator kept `double`; `gemmReadyIn`/`gemmTransposedIn` take the dtype; `nd_matmul` and `nd_dot` return f32 only when BOTH operands are f32 | `nd_matmul(f32,f32)` is f32, `(f32,f64)` widens, `(f64,f64)` unchanged; the transposed-A path carries f32 too | **f64 bit-identical** (`numba_fastpath_test` exact, green); at K=1024 the f32 answer sits at **5.93e-08** against the f64 one, i.e. f32 *storage* resolution, which is the f64 accumulator doing its job | [x] |
| **D2c ✅ btorch f32 plumbing** | `bt.set_default_dtype`/`get_default_dtype`, an optional trailing dtype on 9 constructors, `Module.to/float/double/dtype`, f32 in `.btsd`, and **13 hard-coded `"f64"` sites inside backward closures, masks, the backward seed, `one_hot` and the optimizer's state slots** | `tests/btorch_f32_test.b` **36/36** | **the MNIST MLP gate re-run in f32** — see the D2c results below | [x] |
| **D2d ✅ the f32 byte reader** — the one D2 item that was listed and not done (`numba-dtype-architecture.md` §2.2 item 5 and §3 item 7: *"D2 makes f32 a storage dtype rather than only a wire format"*) | `parseElem` maps `"f32"`/`"float"` to `DType::F32`, and `nd_frombytes` gained a dedicated F32 fill branch that byte-swaps straight into the float buffer; the old `el.width == 4` float case left the F64 branch, now reachable only at width 8 | `tests/numba_bytes_test.b` **58 → 66**: f32/f32le/f32be all read as f32, a full array round trip, and two guards that **i32 still reads as i64** (no i32 dtype) and f64 still reads as f64 | **no value changed, proven not argued** — the same payload read both ways, `nd_tobytes` compared byte for byte; measured on 10M f32 parameters: **80 MB → 40 MB, 148 ms → 47 ms** (N47) | [x] |
| **D2b `f32` arithmetic** — the ~55 ufunc functors become generic (`[](auto x, auto y)`) so f32 work happens at f32 width | mechanical; f64 deduces `double` and stays bit-identical | f32 element-wise measurably faster than f64, not merely smaller | — | [ ] |
| **D3 deterministic threading** | a pool whose chunk **boundaries** come from shape alone (assignment stays dynamic — it cannot affect the answer), `nd_set_threads(n)`, default **1** (opt-in) | **bit-identical output at 1, 2, 3, 4, 8, 16 threads**, asserted with exact equality | TSan **on the integrated interpreter**, not only a component harness (it was the difference between clean-and-wrong and finding the bug — N33) + ASan + UBSan; `nd_live_bytes` does not grow; **no per-call heap allocation** | D3a ✅ matmul (5.09x), D3b ✅ element-wise (`exp` 4.83x), D3c ✅ reductions **by loop order, not by threads** (13–17x, [N37]), D3d ✅ the width guard that undid D3c below 8 (8.4x at W=3, [N44]) |
| **D4 packed GEMM + f32 GEMM** for skinny shapes (`K=25, N=6`); also makes matmul preserve f32 (**f32 in, f64 accumulator, f32 out** — N31), which is what unblocks D2c | register-blocked `A`/`B` panels, a measured `4×4` or `8×4` micro-kernel, shape-gated | `numba_fastpath_test.b` unchanged and passing | no regression at the large square shapes already at 7.8 GFLOP/s | [ ] |
| **D5 FFT** (for `bsci`, ecosystem stage 6) | radix-4 for powers of two, mixed-radix for small prime factors, **Bluestein for arbitrary lengths**; `nd_rfft`/`nd_irfft` for real input | `ifft(fft(x)) == x` to 1e-12; **Parseval**; `rfft` agrees with `fft` on the first `N/2+1` bins | 10M-point transform; **every length works** — no silent zero-padding | [ ] |

### Results so far

**D1 — the templating pass.** Six near-duplicate dispatch blocks across
`applyBinary`'s three tiers and `applyUnary`'s two became five type-templated
arms (`binTier0/1/2`, `unTier0/2`), plus `extremeFast<T>` for the reduction
fast path and `sumContigT<T>` for the summation one. A new dtype is now **one
line per call site**.

Gate: all 18 numba and btorch suites green, **`numba_fastpath_test.b` included**
— it asserts exact bit-equality against the generic paths, which makes it the
right canary for this refactor. Paired A/B against the pre-D1 binary, 6 rounds
per side with alternating order and each case calibrated to ~400 ms: **no case
regressed on both min and median.** (A first A/B run was discarded: every case
shifted ~20-30% *except* the two longest-running ones, the signature of
session-wide drift rather than of a code change.)

**D2a — f32 exists and is correct.** `tests/numba_f32_test.b`, **74/74**.

The shape of the work was not what the plan assumed. Every generic path funnels
through `getAsDouble`/`setFromDouble` and every reduction through a
`double`-returning callback, so adding `F32` to a handful of accessors made the
whole library work on f32 at once; the fast paths were then one templated arm
each. Correctness first, speed per-arm — rather than dtype-by-kernel, which
would have left the library half-f32 for a long time.

Two things f32 falsified, both of which would have been silent:

| finding | effect before the fix |
|---|---|
| **N28** a bare Bantu number is an f64 array, so it widened f32 | `f32_array + 0.5` returned **f64** — one scalar multiply undid the dtype |
| **N30** three kernels encoded "not f64 therefore i64" | `nd_cumsum` on f32 returned **i64**, truncating 1116.8 to 1117 (relative error 1.0, against the 5.9e-8 f32 storage permits) |

Proven, not assumed: the accumulator split (N24) is pinned by summing 2^25
followed by 999,999 ones — a case f32 arithmetic *cannot* represent, since
f32's ulp at 2^25 is 4.0 and a naive f32 accumulator cannot move at all.
Measured relative error **2.89e-08**, against ~2.9e-2 for an f32 accumulator.

Honest limit (N29): f32 **stores** in 4 bytes but **computes** in double,
because the ufunc functors are declared `[](double, double)`. Half the memory,
no SIMD-width gain yet. That is D2b, now deferred (E20) because its benefit was
gated behind the f32 GEMM anyway.

**D4a + D2c — f32 training, measured.** The MNIST MLP, same model, same seed,
same optimizer and schedule, switched only by `BTORCH_DTYPE`:

| | f64 | f32 |
|---|---|---|
| live arrays after load | 421.03 MB | **210.78 MB** |
| epoch 1 loss | 0.271603 | 0.271986 |
| epoch 4 loss | 0.0522984 | 0.0531816 |
| final test accuracy | 97.51% | **97.79%** |
| final train accuracy | 98.60% | 98.87% |
| wall clock, 4 epochs | 74.5 s | 71.8 s |

**Memory is exactly half** (210.78 x 2 = 421.56 against 421.03; the ~0.1%
remainder is the label arrays, which are i64 and do not shrink). That is the
win f32 was adopted for, and it covers the model, the gradients *and* Adam's
two state slots per parameter — which is why the optimizer's slots had to stop
being hard-coded f64.

Accuracy **is not worse**: f32 came out 0.28 points *higher*, and the per-epoch
losses track f64 to within 2% at every epoch, so the two runs are following the
same trajectory rather than diverging. The small edge is f32's rounding acting
as mild regularisation, not a real improvement; the honest claim is "f32 tracks
f64", not "f32 is better".

Speed is near-identical (71.8 s vs 74.5 s), exactly as N29 predicts: the
arithmetic still happens in double, so what improved is bytes moved, not
operations issued.

**At 8 epochs — the configuration the published 98.16% came from:**

| | f64 | f32 | gap |
|---|---|---|---|
| epoch-8 loss | 0.0212818 | 0.0215144 | 1.1% |
| **final test accuracy** | **98.16%** | **97.99%** | **0.17 pt** |
| final train accuracy | 99.615% | 99.433% | 0.18 pt |
| wall clock | 129.7 s | 140.4 s | — |

**The D2c gate is met:** f32 is within **0.17 points** of f64, against a stated
band of 0.3. And the f64 run reproduces the previously published **98.16%
exactly**, which is worth noting twice over — it confirms the earlier figure
came from 8 epochs (the sample defaults to 4, which gives 97.51%), and it is
direct evidence for the determinism property the whole stack is being built
around.

**No speed claim.** f32 was faster at 4 epochs (71.8 s vs 74.5 s) and slower at
8 (140.4 s vs 129.7 s). That is machine noise, not a signal, and it is exactly
what N29 predicts: the arithmetic still happens in `double`, so f32 changes
bytes moved and not operations issued. Anyone wanting f32 to be *faster* wants
D2b.

### The `Pairwise` problem — solved without changing anyone's answer

`Pairwise` (`ndarray_reduce.hpp:21`) is a binary-counter tree: after `n`
elements, set bit `k` of `n` holds the sum of exactly `2^k` values. **Its tree
shape is a function of `n` alone.** Split 1M elements as 2×500k and each thread
builds a tree over 500k; adding the two partials is a different summation order
and so a different answer in the last bits.

This section used to end "there is no partitioning that reproduces the
single-threaded answer", and plan for a one-time re-baseline of `nd_sum`. **That
was wrong** (N26, superseded by N36), and the premise is exactly what makes it
wrong: *because* the shape is a function of `n`, after a multiple of `2^m` adds
level `m` holds the sum of the last `2^m` values associated as a perfect
subtree, and every level below it is empty.

So the partition that works is an **aligned** one:

* chunks of exactly `128 * 2^m` elements (128 is the block loop's stride);
* each chunk summed independently from an empty counter — which produces
  bit-for-bit the double the global tree would hold at level `m`;
* chunk sums injected back at level `m` in ascending chunk order, via an
  `addLevel(m, v)` that mirrors `add` with the counter shifted;
* the remainder — under one chunk, including the sub-128 tail — added
  sequentially, where its carries cannot reach level `m`.

`bantu-src/compiler/tests/pairwise_partition_test.cpp` checks 1813 size/chunk
combinations: **all 1813 bit-identical.** `nd_sum` and `nd_mean` keep every bit
they have today, at every thread count. Axis reductions need none of it — one
accumulator per output element is disjoint-write parallelism.

### What is *not* threaded in D3, and why

| kernel | threaded | reason |
|---|---|---|
| `nd_matmul` | **yes** | each thread owns distinct output rows, so per-`(i,j)` summation order is untouched and bit-identity is trivial |
| element-wise ufuncs | **only the compute-bound ones** | no cross-element dependency, so correctness is free — but `add` is 0.83x on six threads at n=1M because one core already saturates the bus, so only the transcendentals are threaded (N34) |
| reductions | **no** — and that is a measurement, not an omission | the defect was the loop ORDER: axis-0 reductions were 27x slower than axis-1 for the same data. Inverted, bit-identically, they run at the memory bus (12.46 GB/s), where N34 measured threading at 0.83x. Only `nd_var`/`nd_std` (0.92 GB/s, Welford's per-element division) is compute-bound enough to want cores (N37). The aligned-chunk partition that *would* have kept the bits exact is still recorded in N36 and tested, for when a reduction is compute-bound enough to need it |
| `nd_im2col` | not yet | disjoint output rows, so it is safe; but it is data movement, and N34's measurements say memory-bound kernels gain nothing. To be measured rather than assumed either way |
| **`nd_col2im`** | **no** | it *accumulates* into overlapping destinations — a data race and order-dependent. Left sequential until a per-thread-accumulator design is measured |
| sort, scans | no | sequential by nature |
| **`nd_random_*`** | **no** | `nd_seed` is thread-local; parallel generation needs a per-partition seeding decision that would break [C4] |

### Order, and why
```
D1 templating ──► D2 f32 ──► D3 threading ──► D4 packed GEMM ──► D5 FFT
```
D1 first (N23): hand-adding f32 to 76 branch sites, then int8 to the resulting
152, is the path that turns a week into a quarter. D2 before D3 because these
kernels are memory-bound — threading an f64 kernel measures the memory bus, not
the cores, so f32 first makes D3's scaling numbers the real ones. D3 before D4
because the packed GEMM's benefit depends on how much of the matmul is already
parallel.

Each item is independently shippable and independently revertible.

### Tier 6 — ASan + UBSan, stage 1

Built separately in the scratchpad (`-fsanitize=address,undefined
-fno-sanitize-recover=undefined -fno-omit-frame-pointer`); the production
`build-mac.sh` is not touched, as in previous phases.

**Clean.** 22 of 22 suites green, no `AddressSanitizer` report and no UBSan
runtime error anywhere — across the new f32 storage paths, the five templated
ufunc arms, `extremeFast<T>`, `sumContigT<T>` and the weak-scalar dtype
computation.

This tier mattered more than usual here. f32 writes **4-byte** elements through
code that assumed 8 bytes in ~44 places, and a wrong `itemsize` is not a crash:
it reads half of one value and half of the next. Tests compare numbers and
would not necessarily see it; ASan does.

Fixed while here: `numba_linalg_test`'s 4 GFLOP/s throughput gate now honours
`BANTU_SKIP_PERF=1`, like `numba_fastpath_test`'s budgets already did. It used
to fail on every sanitizer run — a throughput gate measures the machine as much
as the code, and under ASan the interpreter is 4-8x slower — and was explained
away each time instead. Verified both ways: skipped under ASan (68/68 green),
still firing on a normal build at **6.60 GFLOP/s**.
