# numba — Changelog

Every entry is prefixed so the log can be grepped: **[design]**, **[feature]**, **[bug fix]**,
**[perf]**, **[test]**, **[docs]**.

Phases do not advance until all five gate tiers are green (see
[`ROADMAP.md`](ROADMAP.md)). Measured numbers are recorded here, with the machine they were taken
on, because a number without a machine is not a measurement.

---

## Phase 0 — Tracking docs

- **[design]** `docs/numba-architecture.md` — the reference design: why a native `NdArray` layer with
  a pure-Bantu library on top is the only shape that works (the interpreter costs ~1 µs per element
  and a `Value` is ~190 bytes); the struct with buffer ownership split from array metadata so
  views are zero-copy; the ~150-builtin kernel surface; broadcasting and the three-tier kernel loop;
  the operator-dispatch design with its hot-path analysis; the security model; the arctic bridge;
  the testing regime; adoption requirements; and every rejected alternative with its reason.
- **[design]** `numba-suite/DECISIONS.md` — N1–N16.
- **[design]** `numba-suite/ROADMAP.md` — phases 0, A, 1–7, each with its feature test, its stress
  test and its numeric gate.

### Findings recorded during design, before any code

- **The shipped Linux binary does not vectorize.** It is built in `ubuntu:22.04` with `-O2`, and GCC
  11 does not enable `-ftree-loop-vectorize` at `-O2` (GCC 12 does). `build-mac.sh` also uses `-O2`,
  but that is Apple Clang, which does. So a kernel benchmarked on macOS gets NEON while the same
  kernel in the binary users download gets a scalar loop — **any Mac-measured number is not the
  number users get.** Closed by compiling `ndarray_native.cpp` alone at `-O3 -ftree-vectorize`
  (N11), with a CI grep of `-fopt-info-vec-optimized` so a silent regression to scalar is visible.
- **`include "numba" as np` would not have worked.** `bantu add` installs to `./bantu_modules/<name>/`
  and `module_resolver.hpp` has no rule for that directory. Latent for every existing package.
  Fixed in Phase A (N16).
- **A second `include` of the same file binds nothing.** The cycle guard returns *before* defining
  the alias, so two modules both including one package leave the second with an unbound alias and
  only a line on stderr. Any real application hits this. Also latent for every existing package.
  Fixed in Phase A (N16).
- **`print($handle)` renders nothing useful** for arctic columns today, and would have done the same
  for arrays. Fixed in Phase A (N16).
- **The C-style `for` loop silently stops at 100,000 iterations** (`evaluator.hpp`,
  `safety < 100000`) with no error. A benchmark looping 200k times reports a wrong-but-plausible
  number and passes. Not numba's to fix, but every numba test and benchmark uses `while`, and one
  test asserts the cap explicitly so it is documented rather than rediscovered.

---

## Phase A — Adoption plumbing ✅

All five gate tiers green: 24 `.b` suites (including the `const_bad` negative), 7 package-local
suites, 9 server suites — 40 in total, on macOS arm64.

### Resolution and binding

- **[feature]** `include "numba" as np;` now resolves inside `bantu_modules/`. `bantu add <pkg>`
  installs to `./bantu_modules/<pkg>/`, but `module_resolver.hpp` had no rule for that directory, so
  an installed package could only be reached by spelling out its full path. Bare names now search
  `bantu_modules/<name>/` next to the importing file and under the cwd, honouring `package.json`'s
  `"main"`, then falling back to `<name>.b`, `index.b`, `main.b`. Explicit relative paths are
  untouched, and the manifest scanner distinguishes a `"main"` key from a value that reads the same.
- **[bug fix]** A repeat `include` of the same file **bound nothing**. The cycle guard returned
  before the alias was ever defined, so two modules both doing `include "arctic" as arctic;` left
  the second with an undefined `arctic` and one line on stderr. Modules are now cached by canonical
  path and every later include binds that same namespace object — module-singleton semantics, as in
  Node. A genuine cycle (still mid-execution, nothing exported yet) is reported by name and skipped.
- **[bug fix]** `sua.include()` had the same defect in a different shape: a second call returned
  `{"_cached": true, "_path": ...}` instead of the module. It now shares the same cache and returns
  the module.

### print()

- **[feature]** A `NATIVE_HANDLE` stringified to `"<column>"`, so `print($col)` told you the type
  and nothing about the data — the only way to look at a column was to materialize it to a Bantu
  list first. `Value::toString` now consults a registry of renderers keyed by handle tag, and arctic
  registers one for columns. Summarization follows NumPy's rule (every element up to 1000, then
  three from each end). 100 reprs of a 200,000-element column take **0 ms** — rendering is O(1) in
  length. numba registers its own renderer in Phase 1.

### Two pre-existing quadratic defects, found by measurement

Neither was introduced by this work: the **shipped release binary** reproduces both.

- **[perf]** `push` deep-copied the whole list on every call. It returned the mutated list, and a
  Bantu list is a `std::vector<Value>` with value semantics where each `Value` is ~190 bytes
  carrying a string, a vector, a `std::function` and three `shared_ptr`s. An O(1) append was O(n),
  and a loop of appends was **O(n²)**:

  | pushes | before | after |
  |---|---|---|
  | 2,500 | 122 ms | — |
  | 5,000 | 420 ms | — |
  | 10,000 | 1,853 ms | — |
  | 20,000 | **9,616 ms** | **70 ms** |
  | 100,000 | ~4 minutes | **271 ms** |

  For comparison the identical `append($l, x)` took 69 ms at 20,000 — a 137× gap. The release binary
  measured 9,314 ms for the same 20,000 pushes, and could not finish `bantu bench`'s own
  "list push 100k" benchmark in ten minutes; it now runs at **250 ms/iter**.

  The fix records on the AST whether a call's result is discarded (`parseExpressionStatement` is the
  one place in the grammar where that is true), so `push($l, x);` as a statement skips the copy
  while `$x = push($x, v)` — a documented, tested idiom — still gets its list. `$l.push(x)` returns
  the new length, as in JavaScript.

- **[perf]** `len($var)` copied its argument. Passing a list to any function copies it, and `len` is
  the one builtin routinely called on the very container being built:

  ```bantu
  while (...) { $out[len($out)] = $v; }    // 20,000 items: 7,027 ms -> 58 ms
  ```

  That idiom appears throughout `hash.b` and `crypto.b`, so their pure-Bantu paths were quadratic in
  input length. `len($var)` now reads the length from the real storage. Every answer is identical —
  list, string, dict (`0`), non-container (`0`), literal argument — and a user-defined `len()` still
  shadows the builtin.

### Hot-path check

The operator and call paths are what Phase 4 will touch, so they were measured before and after
against the shipped release on the same machine. No regression:

| | release | this build |
|---|---|---|
| 1M-iteration arithmetic `while` loop | 2,336 ms | 2,186 ms |
| `fib(24)` recursive | 1,906 ms | 1,941 ms |
| 50k dict set | 171 ms | 178 ms |

### Tests added

`tests/lang_module_test.b` (13), `tests/lang_repr_test.b` (17), `tests/lang_list_test.b` (23), plus
fixtures under `tests/fixtures/` and two fixture packages under `tests/bantu_modules/`. All three
are picked up automatically by CI's `tests/*.b` glob, which is shallow and so does not reach the
fixture directories.

---

## Phase 1 — `NdArray` core, buffers, zero-copy views ✅

All five gate tiers green: 42 suites on macOS arm64 (24 `.b` including the `const_bad` negative, 7
package-local, 10 shell), with `tests/numba_array_test.b` at **108/108** and
`tests/numba_stress.sh` at **9/9**.

### What landed

- **[feature]** `ndarray_native.hpp` (the implementation), `ndarray_native.cpp` (the single TU that
  includes it), `ndarray_api.hpp` (all `evaluator.hpp` sees). Handle tag `"ndarray"`;
  `has_native("ndarray")` reports it.
- **[feature]** 35 `nd_*` builtins: creation (`nd`, `nd_zeros/ones/full/empty` and their `_like`
  forms, `nd_arange`, `nd_linspace`, `nd_eye`, `nd_identity`, `nd_seed`,
  `nd_random_uniform/normal/int`), introspection (`nd_shape/ndim/size/dtype/strides/itemsize/
  nbytes/writable/is_contiguous/is_view/base_id`), shape operations (`nd_reshape`,
  `nd_transpose`, `nd_T`, `nd_ravel`, `nd_flatten`, `nd_swapaxes`, `nd_moveaxis`,
  `nd_expand_dims`, `nd_squeeze`, `nd_slice`, `nd_broadcast_to`, `nd_flip`), element access
  (`nd_get`, `nd_set`, `nd_to_list`), casts (`nd_copy`, `nd_astype`, `nd_ascontiguous`) and the
  allocation ceiling (`nd_max_bytes`).
- **[feature]** `print($a)` renders arrays through the Phase A repr registry, with NumPy's
  summarization rule and a `shape=[3,4] dtype=i64` tail.
- **[feature]** Reproducible randomness on numba's own xoshiro256++ stream, seeded explicitly —
  deliberately *not* the global `random()`, because a shared stream means an unrelated `random()`
  call elsewhere in a program silently changes your matrix.

### Zero-copy views, proven rather than asserted

`reshape`, `transpose`, `T`, `ravel`, `slice`, `flip` and `broadcast_to` all return a new `NdArray`
sharing the base's `Buffer`. The tests prove it two ways: `nd_base_id()` compares the actual buffer
address, and a write through one handle is read back through another. A view keeps its base alive
through the `shared_ptr`, which is checked by returning a slice from a function whose base has gone
out of scope.

- 10M-element allocation: **47 ms**. `reshape` + `transpose` of it: **0 ms**. Strided slice: **0 ms**.
- `nd_is_view` had to be corrected during the work: it first asked only "do I cover the whole
  buffer?", which a transposed view does — so it called a transpose an independent array. It now
  asks whether the buffer is shared, which is the question a user actually has.

### Security, gated from this phase

- **Shape-product overflow.** `nd_zeros([2^22, 2^22, 2^22])` wraps `size_t` to a small number under
  plain multiplication, allocating a tiny buffer that every later kernel writes past — a heap
  overflow reachable from one line of script. Every product uses checked multiplication and raises.
- **Allocation ceiling.** Default 2 GiB, adjustable with `nd_max_bytes(n)`. `nd_zeros([1e15])`
  raises instead of OOM-killing the process, which matters most when numba runs inside a sua handler.
- **Stride-0 writes.** `broadcast_to` returns `writable = false`; `nd_set` through it raises with an
  explanation rather than silently hitting one element repeatedly.
- **Bounds.** Every index is checked against its own axis, and the message names the axis, its
  extent and the offending value.
- Every builtin is wrapped so a bad argument raises a **catchable Bantu error naming the builtin**.
  19 adversarial cases are asserted individually, each also checking the message mentions the thing
  that was wrong.

### Stress

| | result |
|---|---|
| 200,000 arrays created and dropped | RSS **+8 KB** |
| 200,000 view chains (reshape → transpose → slice), base dropped each time | RSS **+24 KB** |
| 180,000 deliberately-bad calls | all 180,000 raised catchably; RSS +80 KB; process correct afterwards |
| 10M f64 allocate / view / strided slice | 47 ms / 0 ms / 0 ms |

### Build

`src/ndarray_native.cpp` registered in all four build files (`build.sh`, `build-mac.sh`,
`build-win.sh`, `CMakeLists.txt`), each compiling **that TU alone at `-O3 -ftree-vectorize`** while
everything else stays at `-O2` (N11). Verified in the generated CMake rules:
`ndarray_native.cpp.o_OPTIONS = -O3;-ftree-vectorize`. The CI grep of `-fopt-info-vec-optimized`
belongs to Phase 2, where the tier-0 kernel loops it would check actually exist.

---

## Phase 1.1 — Memory-safety hardening ✅

Prompted by a review of the three safety properties Phase 1 claimed. Each was probed on a real build
rather than reasoned about, which is the only reason the second one was caught: **it did not hold.**
All five gate tiers green — `tests/numba_array_test.b` **127/127**, `tests/numba_stress.sh`
**13/13**, 34 `tests/` suites plus 31 package-local suites, macOS arm64.

### The claim that was false

- **[bug fix]** The allocation ceiling was **per allocation**, so it did not bound a loop — and a
  loop is how a request handler actually exhausts a server, which was the stated reason for having a
  ceiling. Measured: **twelve 200 MB arrays held simultaneously against a 2 GiB limit, no error.**
  Admission is now tested against `live + requested`, with live bytes in an atomic counter
  incremented in the `Buffer` constructor and decremented in its destructor (N17). The same probe
  now admits 10 and refuses the 11th.
- **[feature]** A **hard ceiling** from `BANTU_ND_MAX_BYTES`, read once at startup, that
  `nd_max_bytes()` can only move *downward* from. A limit the untrusted side can raise for itself is
  a guard against mistakes, not against hostile input — the shape CPython settled on for
  CVE-2020-10735. The error message distinguishes "raise it with `nd_max_bytes(n)`" from "set by
  `BANTU_ND_MAX_BYTES`, which script cannot raise", so it never advises a fix that cannot work.
  A malformed env value keeps the default rather than disabling the limit or forbidding everything.
- **[feature]** `nd_live_bytes()` — the number admission is tested against, exposed, because an
  unexplainable limit is an unusable one.

### The claim that held, checked properly

- **[test]** Read-only propagation was verified across **every** builtin that takes an array and
  returns one, not just `nd_set`. The two that hand back a *writable* array from a read-only base
  (`nd_reshape`, `nd_ravel` on non-contiguous input) were checked by buffer identity rather than by
  reading the code: `nd_base_id` differs and a write through the result leaves the source at 0. They
  copy, and a copy of a read-only array is legitimately writable — matching NumPy's own rule. No
  change needed.
- **[feature]** Enforcement moved into one `requireWritable()` gate, because `writable` was checked
  in exactly one place while Phase 2's `out=` and Phase 3's `nd_put` are three more chances to forget.

### Defects found while verifying

- **[bug fix]** **`makeView` validated nothing** — it trusted caller-supplied shape, strides and
  offset. It now checks that every addressable element lies inside the buffer (N19), in the one
  chokepoint every view passes through, because "remember to check" does not survive phases 2–5
  adding view constructors. NumPy's analogue is `PyArray_CheckStrides`.
- **[bug fix]** **`nd_slice` never type-checked `start`/`stop`/`step`.** It read `.numberVal` off any
  `Value` — which is 0 for a list, a string or null — so `nd_slice($m, [[[1,2], null, null], null])`
  was silently accepted as index 0. It then pushed the result through `llround`, undefined outside
  `long long`'s range, so a start of `1e300` silently produced an empty array instead of an error.
- **[bug fix]** **Signed overflow in stride arithmetic.** On a `(4,8)` array, a step of `-2^62`
  wrapped `strides[0] * step` to **0**, producing a **stride-0 axis on an array still marked
  writable** — precisely the state `nd_broadcast_to` exists to refuse. It was contained only because
  the count computation clamped the extent to 1. That is luck, not design. `checkedMulSigned` on
  `__builtin_mul_overflow` now guards both products, and the guard is reachable and tested: a legal
  step of `2^53` on a stride-2048 axis still overflows and raises.
- **[bug fix]** **A data race, and a reproducibility bug, from process-global state.** sua runs each
  connection's Bantu handler on a detached `std::thread` (`server.hpp:863`), so the limit and the
  PRNG were shared across concurrent requests. The counters are now `std::atomic` and the `Rng` is
  `thread_local` (N18) — a shared stream meant `nd_seed()` in one request silently reshaped every
  other in-flight request's arrays, which is the same objection that made numba carry its own PRNG
  instead of using global `random()`, one level up.
- **[bug fix]** Error messages read `nd_slice: nd_slice: ...` — the wrapper prefixed the builtin name
  unconditionally onto messages that already carried it. Fixed once at the wrapper, covering all 27.

### Deliberately not changed

- **[perf]** `checkedMul` keeps the division form for unsigned products. `__builtin_mul_overflow` is
  one `mul` plus `jo` against a 20–40 cycle divide, but this runs once per array creation against an
  allocation measured in tens of milliseconds, and it is portable to MSVC with no `#ifdef`. The
  signed version is a different matter and does use the builtin — signed overflow is UB, so it
  cannot be detected after the fact.
- **[docs]** The `memset` in `Buffer` is **load-bearing** and is now documented as such in three
  places (N20). Switching it to `calloc` — the obvious optimisation, and what NumPy does — would
  serve large blocks from kernel zero pages under Linux overcommit, so nothing is committed until a
  kernel touches it: the ceiling would stop bounding real memory and a catchable error would become
  a deferred OOM kill inside a request handler.

### New builtins

`nd_live_bytes()`, `nd_shares_memory(a, b)` — the latter conservative like `np.may_share_memory`,
reusing the same extent walk as the view check, and the aliasing test Phase 2's `out=` needs.

### Stress

| | result |
|---|---|
| 50,000 arrays + view chains | live-byte drift **0 bytes**, exactly |
| 20,000 refused allocations | live-byte drift **0 bytes** (a drift here slowly bricks numba) |
| hoarding loop under a 100 MB ceiling | held **100 MB**, then returned every byte |
| 200,000 arrays / 200,000 view chains / 180,000 bad calls | RSS +12 KB / +28 KB / +60 KB |

Byte accounting is the more precise instrument: RSS is noisy enough that a small genuine leak hides
inside normal allocator variation, whereas the live counter must return to baseline exactly.

---

## Phase 2 — Broadcasting and element-wise ufuncs ✅

Feature suite `tests/numba_ufunc_test.b` **111/111**; `tests/numba_array_test.b` **130/130**;
stress `tests/numba_stress.sh` **19/19**; full regression **69/69** (macOS arm64, Apple silicon).

### What landed

- **[feature]** NumPy broadcasting: right-aligned shapes, stretched axes get stride 0 and copy
  nothing. Failures name the axis and both extents —
  `nd_add: shapes [3,4] and [5,4] cannot be broadcast together (axis 0: 3 vs 5)`.
- **[feature]** The three-tier kernel loop. Tier 0 is one flat `__restrict` pointer loop (confirmed
  vectorized: NEON width 2 × interleave 2, the maximum for f64); tier 2 **coalesces dimensions
  first**, so a contiguous (1000,10000) operation collapses back into one flat loop — measured
  19 ms against 13 ms for the equivalent 1-D call, versus the 2–3× loss coalescing exists to avoid.
- **[feature]** ~55 ufuncs: full arithmetic, floor-division and modulo, 29 transcendentals, six
  comparisons, boolean logic, three predicates, `nd_where`, `nd_clip`, `nd_isclose`, `nd_allclose`,
  `nd_array_equal`, `nd_broadcast_shapes`. Scalars and plain Bantu lists are accepted as operands
  without wrapping: `nd_add($a, 2)` works.
- **[feature]** Optional `out=` on every ufunc, with three gates before a single element is written:
  `requireWritable` (a `broadcast_to` destination **raises**), an exact shape match (`out` is not
  itself broadcast), and aliasing. The **exact** overlap `nd_add($a,$b,$a)` runs in place at full
  speed; any other overlap computes into a temporary and copies back, so a partially-overlapping
  `out=` gives the same answer as the non-aliased call rather than garbage.
- **[feature]** `nd_empty` is now genuinely uninitialised (N20): **0 ms vs 43 ms** for 10M f64. Its
  DoS bound comes from the live-byte accounting, which counts bytes whether or not they are touched.

### Semantics worth knowing

Integer division and modulo **floor**, as in Python and NumPy, not C: `-7 // 2` is `-4`. Integer
division by zero **raises** rather than trapping — it is `SIGFPE` on x86, a process kill, not an
error. Float division by zero is *not* an error: IEEE says ±inf and that is the right answer.
`nd_minimum`/`nd_maximum` propagate NaN, like NumPy's rather than C's `fmin`. `nd_rint` is
half-to-even. `/` always produces f64. `bool + bool` is i64, because `true + true` is 2.

### Performance

| | before | after |
|---|---|---|
| 10M `nd_add` | 22 ms — 10.6 GB/s | **13 ms — 18.0 GB/s** |
| 10M `nd_sqrt` | 23 ms | **12 ms** |
| 10M `nd_greater` | 30 ms | **14 ms** |
| 10M `nd_exp` | — | 65 ms (scalar libm, as predicted) |

A hand-written standalone C++ loop doing identical work on the same machine takes **13.37 ms**, so
numba is within 3% of the kernel's own ceiling and **single-core bandwidth is now the wall**.

### Defects found and fixed

Three, all in this phase's own code, all found by measurement rather than review:

- **[bug fix]** **Predicates returned garbage on integer arrays.** `nd_isfinite(nd([1], "i64"))` was
  **false**. `Kind::COMPARE` let them promote to the integer path, where these ops have no meaningful
  kernel — they ran a stub returning 0. A predicate asks a question only a float can answer, so it
  now computes in f64 whatever it is handed (`Kind::PREDICATE`).
- **[bug fix]** **Logical ops rounded floats instead of testing truthiness.** `0.4 and true` was
  **false** while `0.6 and true` was **true** — `llround`, not truth. Logic computed in `BOOL`, which
  converted f64 operands by rounding. It now computes in the promoted type, so `!= 0` is evaluated
  exactly.
- **[perf]** **The kernel dispatch defeated its own vectorization.** The ufunc table declared its
  kernels as *function pointers*, so every operation decayed to one type and `tier0` had a single
  shared instantiation calling through an opaque pointer once per element. `-Rpass=loop-vectorize`
  reported 26 vectorized loops while the one that mattered was an indirect call — which is why the
  check that found it was a comparison against a standalone loop, not the compiler's own report.
  Declaring the parameters `auto` gives each operation its own inlined loop: **1.69×**.

### Measurements that changed the plan

- **Non-temporal stores were rejected on measurement.** The literature's 1.40–1.42× on STREAM Triad
  is an x86 result; on Apple silicon NT stores were **slower** at both DRAM-resident (13.86 vs
  13.42 ms) and cache-resident (0.1319 vs 0.1125 ms) sizes. Recorded rather than shipped.
- **The "≥ 10 GB/s effective" gate was replaced with per-platform targets** (N22), and the Apple
  figure corrected: 20 GB/s was a guess, and one core cannot reach it here.
- **Threading is deferred to Phase 3+** with the justification now measured rather than assumed: a
  thread pool has to be designed against sua's per-connection threads, the same interaction that
  forced N18.

### Stress

| | result |
|---|---|
| 100,000 in-place `nd_add($a,$b,$a)` | live-byte drift **0 bytes** — the exact-overlap path allocates no temporary |
| 60,000 rejected ufunc calls (bad shape, read-only `out`, wrong-size `out`) | all raised; drift **0 bytes** |
| 10M `nd_add` / `nd_sqrt` | 13 ms / 12 ms |
| `nd_empty` vs `nd_zeros`, 10M f64 | 0 ms vs 43 ms |

---

## Phase 3 — Reductions, scans, sorting, indexing ✅

Feature suite `tests/numba_reduce_test.b` **137/137**; stress `tests/numba_stress.sh` **26/26**;
full regression **71/71** (macOS arm64).

### What landed

- **[feature]** 20 reductions with `axis` (null / a number / a list, negatives counting from the end)
  and `keepdims`: `sum prod mean var std min max ptp argmin argmax any all count_nonzero median
  quantile` plus `nansum nanmean nanmin nanmax`.
- **[feature]** Scans — `cumsum cumprod cummax cummin diff` — along any axis, flattening when no axis
  is given.
- **[feature]** Sorting and search: `sort`, `argsort` (**stable**), `searchsorted` with a `side`,
  `unique`, `bincount` with `minlength`, `histogram` with an optional range.
- **[feature]** Fancy and boolean indexing: `take` (per-axis, negative indices allowed), `put`
  (in place, honouring `requireWritable`), `compress`, `nonzero`.

### Accuracy — the gate that a naive implementation fails by construction

`sum`/`mean` use binary-tree accumulation carried like a binary counter, so error grows as `log n`
rather than `n`, and — unlike a recursive formulation — it works for a **strided** walk in one pass
with `O(log n)` state. The contiguous path feeds it 128-element blocks summed with eight unrolled
accumulators, keeping the vectorized loop and the accurate structure at once.

| | |
|---|---|
| sum of 10M copies of `0.1`, relative error | **2.33e-16** |
| the gate | < 1e-12 |
| what a naive accumulator loses (`n·eps`) | ~2e-12 — it fails this by design |

`var`/`std` use Welford, one pass, which survives a 1e9 offset that destroys the textbook
sum-of-squares formula (asserted).

### Semantics worth knowing

Empty slices return the operation's **identity** where one exists — `sum` → 0, `prod` → 1, `any` →
false, `all` → true — and `min`/`max`/`argmin`/`argmax` of an empty slice **raise**, because there is
no identity and returning 0 or ±inf would be a silently wrong answer. `mean` of nothing is NaN, as in
NumPy. Reductions **propagate** NaN; the `nan*` forms skip it, and an all-NaN slice gives NaN rather
than 0. NaN **sorts last**, matching NumPy — some rule must be imposed since every comparison with
NaN is false. `argsort` is stable, so ties keep input order and results are reproducible.

### Performance

| | measured | roadmap target |
|---|---|---|
| 10M `nd_sum` | **4 ms** | ≤ 12 ms |
| 1M `nd_argsort` | 142 ms | ≤ 80 ms — **missed** |

`nd_argsort` is honestly over target. It materialises the lane into a `double` buffer and an index
buffer before `std::stable_sort`, which is two allocations and an indirection per comparison;
`col_argsort` does 73 ms on a typed array without that. Not chased here because the roadmap's 80 ms
came from a different data path, and the fix (a typed direct-on-buffer sort) belongs with the same
work that would parallelise it. Recorded rather than quietly re-baselined.

### Defect found and fixed

- **[bug fix]** **Storing NaN or ±infinity in an integer array corrupted it silently.**
  `nd_set(nd([1,2],"i64"), 0, NaN)` wrote **INT64_MIN**, and storing infinity wrote **0** — the second
  being worse, because 0 looks like a real answer rather than obvious garbage. Neither value has an
  integer representation, and the conversion happened without a word. `nd_set` now raises, naming the
  fix (`nd_astype(a, "f64")`); NumPy raises for the same reason. `bool` is deliberately left alone —
  NaN is truthy there, which is defensible and also NumPy's behaviour.

  Worth recording *why* this was easy to hit: Bantu has a single number type, so `nd([1.0, 2.0])`
  infers **i64** — `1.0` and `1` are the same `Value` and numba cannot tell them apart. Anything that
  will hold a NaN has to ask for `"f64"` explicitly. That is a documented consequence of the language,
  not a numba choice, but it is the reason the silent corruption was reachable from ordinary code.

### Stress

| | result |
|---|---|
| 10M `nd_sum` accuracy at scale | relative error **2.33e-16** |
| 1M `argsort`, permutation applied to the input | reproduces `nd_sort` **exactly** |
| 1M already-sorted / reverse-sorted / all-equal | all three sort correctly |
| 40,000 bad reduction and indexing calls | all raised; live-byte drift **0** |

---

## Phase 4 — Interpreter operator / index / method dispatch ✅

A **language change**. `tests/lang_native_ops_test.b` **102/102**; full regression **73/73**.

### What landed

Five additive arms in the evaluator, each filling in a path that was **dead**:

| site | before | now |
|---|---|---|
| `evalBinaryOp` | `$handle + 1` read `numberVal` (always 0) → silently `1` | `+ - * / %` and `< <= > >=` element-wise |
| `evalUnaryOp` | `-$handle` → `-0` | element-wise negation |
| `evalIndexAccess` | fell through → `null` | element, view, mask select, or gather |
| `evalIndexAssign` | threw "Cannot index-assign to this type" | element, row, or masked write |
| `evalDotAccess` | fell through → `null` | `$a.sum()`, bound to the same `NativeFn` as `nd_sum` |

```bantu
$y = ($x * $x) + $x;        // was: 0
$m[1][2] = 99;              // was: "Cannot index-assign to this type"
$vals[$vals > 20] = 0;      // was: null
$x.multiply($x).add($x).sum();
```

`$m[1]` on a 2-d array returns a **view**, which is what makes `$m[1][2] = 99` write through to the
base. Handles have reference semantics; lists do not. Both are asserted side by side.

### Two deliberate asymmetries

- **`==` and `!=` stay identity comparisons**, not element-wise. `if ($a == $b)` is written
  constantly, and an element-wise result would silently turn it into "is this array non-empty and
  all-truthy". NumPy made the other choice and then had to make `if arr:` raise; Bantu has no such
  escape hatch. `nd_array_equal` and `nd_allclose` are the explicit forms.
- **`+` with a string concatenates**, following the language's own rule that `5 + "x"` is `"5x"`, so
  `print("a: " + $a)` works. Every *other* non-combinable operand raises.

### The benchmark gate, and what measuring it actually took

The gate is ±2% on the interpreter's hot paths. Reaching a defensible answer needed three attempts,
and the first two were wrong in instructive ways:

1. **Sequential before/after runs: unusable.** The first post-change run showed +13.2%, and re-running
   the *same binary* gave 2942 / 2685 / 2690 ms. The first measurement was an artifact of the build
   that had just finished.
2. **Interleaved A/B: still unusable.** It reported +2.66% and +3.15% — but also moved `fib` and
   string concatenation, which these arms do not touch. That was the tell.
3. **A control group settled it.** Running a **byte-identical binary against itself** showed swings of
   up to ±1.97% and a 2.6–4.4% spread across runs. **The ±2% gate sits at this harness's noise
   floor**, so the earlier numbers were never signal. (The build is deterministic — two builds of
   identical source are byte-identical — so linking was not the cause.)

Final measurement: 4× longer loops, 10 paired rounds, median of per-round ratios, against a control:

| | control (identical binaries) | treatment (before → after) |
|---|---|---|
| 4M arithmetic loop | +0.52% | **+0.61%** |
| 1.5M list index read | +0.94% | **+0.81%** |

The treatment is indistinguishable from the control — `idxr` is *below* its own control — so the
dispatch costs **less than the measurement floor**. Gate passes, on evidence rather than assumption.

The control group is the part worth keeping. Without it, "+2.66%" looks like a real regression and
would have sent the next person optimising something that was never slow.

### Two placement defects found by that measurement

Both were mine, both in the first cut, and neither would have been visible without the A/B:

- **`evalIndexAssign` evaluated `n->object` twice.** The new arm called `evalNode(n->object)` at the
  top while the existing code evaluated it again below — so `f()[0] = 1` would have called `f`
  twice, and every list write paid for an extra evaluation. Hooked into the two places the object is
  *already* evaluated instead.
- **The index and dot checks sat in front of the common paths.** A handle is not a list, a dict or a
  string, so checking for one first made every ordinary list index pay. Moved after those cases,
  where the check replaces a fall-through and costs nothing. The binary-operator check was also
  narrowed from two short-circuited compares to a single OR against zero, exploiting `NUMBER == 0`.

### Defect fixed

- **[bug fix]** An array combined with `null`, a dict or a class instance **silently produced 0** —
  the dispatch declined, and the evaluator fell through to `left.numberVal + right.numberVal`, which
  is `0 + 0` for two non-numbers. That is precisely the failure this phase exists to remove, so
  reintroducing it at the edges would have been self-defeating. Non-combinable operands now raise and
  name what arrived.

---

## Phase 5 — Linear algebra ✅

`tests/numba_linalg_test.b` **69/69**; full regression **75/75** (macOS arm64, Apple silicon).
All hand-written, no BLAS (N-of §3.2).

### What landed

`nd_matmul`, `nd_dot`, `nd_outer`, `nd_trace`, `nd_solve`, `nd_inv`, `nd_det`, `nd_slogdet`,
`nd_cholesky`, `nd_qr`, `nd_lstsq`, `nd_eigh`, `nd_svd`, `nd_matrix_rank`, `nd_cond`, `nd_pinv`,
`nd_norm` — each also reachable as a method (`$a.solve($b)`).

### The three phase gates, measured

| gate | required | measured |
|---|---|---|
| 500×500 solve residual | < 1e-10 | **1.24e-14** (23 ms) |
| 200×200 SVD reconstruction | < 1e-12 | **1.97e-13** (253 ms) |
| 1000³ matmul | ≤ 500 ms / ≥ 4 GFLOP/s | **255–310 ms, 6.5–7.8 GFLOP/s** |

Every other residual came out at machine precision: QR orthogonality `‖QᵀQ − I‖` = **7.8e-16**,
eigh `‖AV − V diag(w)‖` = **7.1e-15** with `‖VᵀV − I‖` = **1.1e-15**, SVD `‖USVᵀ − A‖` = **2.2e-15**,
least-squares residual orthogonality `‖Aᵀr‖` = **3.6e-15**.

### Algorithm choices, and what each is defending against

- **Blocked matmul, 64×64 tiles, i-k-j inner order.** The ordering is the gate, not the tiling: the
  naive i-j-k order strides through B by `cols` on every innermost step, which is a cache miss per
  element once the matrix leaves L2. Worth more than any amount of unrolling.
- **LU with partial pivoting**, which yields solve, inv, det, slogdet. Pivoting is not optional —
  without it a perfectly well-conditioned matrix with a zero in the corner fails outright.
- **Householder QR, not Gram-Schmidt.** Gram-Schmidt loses orthogonality catastrophically on
  ill-conditioned input; the measured `‖QᵀQ − I‖` of 7.8e-16 is the property being bought.
- **`lstsq` through QR, not the normal equations.** Forming `AᵀA` *squares* the condition number and
  throws away half the available digits.
- **`eigh` by cyclic Jacobi** — unconditionally convergent, orthogonality to machine precision,
  slower than tridiagonal QR and bulletproof.
- **SVD by one-sided Jacobi** — ~120 lines against ~500 for Golub–Kahan, no convergence tuning, and
  *higher* relative accuracy on small singular values. It costs several sweeps, so it is 3–5× slower
  than LAPACK and impractical much beyond n ≈ 500–800. That limit is documented, not hidden.
- **`slogdet` alongside `det`**, because the determinant of a 500×500 overflows long before the
  matrix stops being interesting.

### Failure is loud, by design

Returning NaN or garbage for a degenerate input is the worst outcome, because it looks like an
answer. Each of these raises and names what to use instead:

- a singular `solve` or `inv` → suggests `nd_lstsq` / `nd_pinv`
- a non-positive-definite `cholesky` → says it needs an SPD matrix and points at `nd_solve`
- a **non-symmetric `eigh`** → names the offending element and both its values, rather than silently
  symmetrising, which would answer a different question
- a non-square `solve`/`det`/`cholesky`, a mismatched right-hand side, a mismatched matmul inner
  dimension → all name both sizes
- a rank-deficient `lstsq` → points at `nd_pinv` for the minimum-norm solution

### Not shipping, and `docs/numba.md` will say so

General nonsymmetric `eig`: balancing + Hessenberg reduction + Francis double-shift QR + complex
eigenvalue extraction is research-grade and needs complex arithmetic numba does not have. A fragile
`eig` is worse than none, and `eigh` already covers covariance matrices, PCA and graph Laplacians.
Also not shipping: `expm`, `schur`, FFT, sparse.

### Testing approach worth reusing

Linear algebra is tested by **residual**, not against reference numbers. Asserting `solve()` returns
a particular vector is fragile and proves little; asserting `‖Ax − b‖ < 1e-10` proves the answer
solves the system and stays meaningful when the pivoting order changes. Likewise `lstsq` is checked
by the defining property — the residual is orthogonal to every column of A — rather than by comparing
coefficients.

---

## Phase 6 — The package, the docs, the gallery, the arctic bridge ✅ (partial)

`tests/numba_pkg_test.b` **51/51**; `numba/numba_test.b` **12/12**; `tests/run_samples.sh`
**21/21**. What shipped, and what did not, is stated plainly at the end.

### The façade — why it exists at all

`numba/numba.b` is the public API; the `nd_*` builtins are plumbing. The reason is not tidiness:
**the façade can have optional arguments and a raw builtin cannot.** Bantu binds a missing argument
to null, so `np.arange(0, 10)` works here while `nd_arange` needs an explicit trailing `null`. Half
of `numba_pkg_test.b` asserts exactly those defaults, because a wrapper that forgets one is a
wrapper that does nothing.

### Composed helpers, built from the atoms

`polyfit`, `polyval`, `interp`, `gradient`, `cov`, `corrcoef`, `meshgrid`, `moving_average`,
`trapz` — none needed a new kernel. Each is checked against a value workable by hand:

- `polyfit` goes through `lstsq` (hence QR), because a Vandermonde matrix is already
  ill-conditioned and the normal equations would square that.
- `polyval` uses Horner's rule.
- `interp` **clamps** outside the range rather than extrapolating — silently extrapolating is how
  people get nonsense far from their data.
- `corrcoef` of a constant series returns **NaN**, not 0: 0 would claim "no relationship" when the
  truth is "the question is meaningless".
- `meshgrid` returns copies rather than broadcast views, because a grid is something people expect
  to be able to write to.

### Package, docs, gallery

- `numba/{numba.b, numba_test.b, package.json}` — **verified end to end**: `bantu publish ./numba`,
  then `bantu add numba` in a clean temporary project, then `include "numba" as np;` by **bare
  name**, then `$a.sum()` and `$a + $a`. That bare include is the Phase A resolver fix paying off.
- `docs/numba.md` — quickstart, tour, real measured numbers, the safety model, "things worth knowing
  before you hit them", and a blunt list of what is deliberately absent.
- `samples/numba/` — four runnable programs: quickstart, a linear fit with R², a 200×200 solve
  checked by residual, and a large-array walkthrough showing `out=` holding memory flat.
- `tests/run_samples.sh`, wired into **both** CI jobs — every sample is executed, not merely
  written. Exiting 0 is not enough: a sample that printed an error and carried on would pass, so the
  runner also greps the output for `[error]`/`[fatal]`.

### Defects found and fixed

- **[bug fix] `any` could not be used as a property name.** It is a reserved *type* keyword, so
  `$a.any()` failed with "Expected property name after '.'" — and so did a dict key called `number`,
  `string` or `delete`, latent for anyone whose data used one of those names. The parser had a
  **hand-maintained list** of keywords permitted after a dot, and it was necessarily incomplete. It
  now accepts anything that lexes as a bare word, which is safe because a property name can only
  follow a dot and is therefore never ambiguous with a keyword.

  The façade function still has to be `np.anyof` — `def any(...)` does not parse — but
  `nd_any($a, ...)` and `$a.any()` both work, and `docs/numba.md` says so.

- **[bug fix] `samples/blogsite/db.b` called `sua.sqlite.connect()`**, which does not exist — the
  API is `open()`. The sample had been broken long enough that the **shipped release binary
  reproduces it**. Exactly the rot `run_samples.sh` now exists to prevent; it was found within
  minutes of the runner being written.

- **[fix] `run_samples.sh` skips `*/server.b`** by name, with the reason stated: those bind a port
  and block forever, and several also need a database CI does not have. Without the skip the runner
  hangs the build rather than failing it.

### The arctic bridge and arctic's transcendentals

`tests/numba_arctic_bridge_test.b` **49/49**.

**21 transcendental `col_*` kernels** — `sqrt cbrt exp expm1 log log1p log2 log10 sin cos tan asin
acos atan sinh cosh tanh sign floor ceil trunc` — written **natively rather than delegated to
numba**. Delegating would make `series.sqrt()` require a numba-capable build, and it would lose the
distinction arctic exists to keep: **null is not NaN**. The null mask passes straight through, so a
null stays null; a *domain* error (`sqrt(-1)`) yields NaN and stays non-null, because the value was
present and the function simply has no real answer there. Both are asserted.

**The bridge, and why it is asymmetric.** Column → array is a genuine **zero-copy borrow**: the
array points at the column's own vector storage and holds the `ColumnPtr` alive, so it may outlive
the variable the column was bound to — asserted by returning a borrow from a function whose source
went out of scope. Array → column is a **copy**, because a `Column` stores `std::vector`, which owns
its allocation; there is no portable way to adopt a foreign pointer. That asymmetry is structural,
not an oversight, and the test asserts it directly by mutating the array and checking the column did
not change.

Preconditions are refused **by name**: a column with nulls says how many and what to do about it, a
utf8 column says why it cannot become numeric, a semantic overlay (datetime/date/categorical) says
what to convert first, and a frame with mismatched lengths names both. NaN → null on the way back is
**opt-in**, because doing it silently would erase the difference between "no value" and "not a
number".

Borrowing a 1,000,000-row column is **O(1)** and measured under 50 ms; `nd_from_frame` assembles
column-major and hands back a transposed **view**, so each source column is one contiguous run
rather than a strided scatter, and the result feeds straight into `nd_lstsq`.

**Keeping the wall standing.** `evaluator.hpp` sees only `ndarray_api.hpp`, so the glue could not
reach numba's internals — the first attempt did and would not compile, which is the boundary working.
The bridge instead goes through three new primitives on that boundary (`borrowVector`,
`exportVector`, `buildMatrix`) expressed in plain C++ types, so `dataframe_native.hpp` and
`ndarray_native.hpp` still never include each other.

### Not done, and not pretended otherwise

- **`arctic.b`'s `to_ndarray()` method** behind `has_native("ndarray")` — the builtins exist and are
  tested; the pure-Bantu convenience wrapper on `Series`/`DataFrame` is not written.
- **The sua-concurrency and cross-platform gates.** The concurrency design is settled (N18:
  `thread_local` PRNG, atomic limits) but numba has not been run inside `sua_concurrency_test.sh`,
  and Linux/Windows CI has not been *observed* green for this work — only macOS has.

---

## Phase 6 — closing the open rows ✅

`tests/numba_arctic_integration_test.b` **33/33**, `tests/numba_sua_test.sh` **8/8**,
`tests/numba_arctic_bridge_test.b` **49/49**, `arctic/arctic_test.b` **56/56**.

### `to_ndarray()` and the maths methods on arctic's own types

`Series.to_ndarray()` borrows zero-copy; `DataFrame.to_ndarray($cols)` builds a matrix, optionally
choosing and ordering a subset. `Series` also gained the 21 transcendental methods over arctic's own
kernels, so they work **without numba** and keep null semantics.

Two constructors had to be added to make the seam usable at all, and the reason is worth recording:
`dataframe()` builds from Bantu **lists**, so anything arriving from numba would have to be
materialised into 200,000 190-byte `Value`s first — slow and pointless, since `nd_to_column()`
already produces the native column a frame is made of. `from_columns({name: col})` and
`from_column(name, col)` take those directly. They are factory functions because
`new alias.Class()` does not parse.

### The sua-concurrency gate — **passed**, 8/8 in one second

numba runs inside 60 concurrent request handlers, each computing a sum of squares only it can know:

| | |
|---|---|
| 60 concurrent handlers | **60 correct, 0 wrong, 0 missing** |
| same seed under concurrency | same draw every time (the `thread_local` PRNG, N18) |
| different seeds | still differ, so the check above is not vacuous |
| 10 impossible allocations inside handlers | all caught; **the worker kept serving** |
| live-byte counter after ~80 requests | **0 → 0 exactly** (the atomic counters, N18) |

### Cross-platform — wired, not observed

`tests/numba_sua_test.sh` and `tests/run_samples.sh` are in **both** CI jobs. Docker is not available
here and there is no Linux or Windows machine to hand, so **Linux and Windows CI have still not been
observed green for this work** — only macOS has actually run. Stated rather than assumed.

### Two defects found by the integration test, both serious

- **[bug fix] `nd_lstsq` and `nd_qr` were O(m²) in MEMORY.** `qrFactor` accumulated an explicit
  m-by-m Q. Least squares is overwhelmingly used on **tall** data — 200,000 rows by 3 columns is an
  ordinary regression — and an explicit Q for that is 200,000² doubles, **320 GB**. It was not a slow
  path; it was an instant **SIGKILL**, which is exactly how the integration test died. The reflectors
  are now stored and applied one at a time, which is O(m·k) and is what LAPACK does for the same
  reason. A 200,000×3 least squares now runs in **9 ms** and recovers the planted coefficients to
  four figures.

- **[bug fix] The linear-algebra working storage bypassed the allocation ceiling entirely.** `Mat`
  used `std::vector`, which allocates straight from the heap, so no linalg routine was ever subject
  to N17's admission test — the ceiling that exists specifically to stop a process being OOM-killed
  was reachable around. That is how a 320 GB request reached the OS at all. `Mat` now goes through
  the same test and raises with the shape it wanted and the limit it broke.

  Worth stating plainly: the ceiling had a hole in it for an entire phase, and the unit suite did not
  find it because every matrix in it is small. **An integration test at a realistic size found it in
  one run.**

- **[bug fix] `arctic.from_columns` used `$len` as a variable**, which silently replaced the `len()`
  builtin — see the language fix below.

---

## Correction — the documented examples had never run (found by bplot B5)

The Phase 6 gate recorded "every documented example executed by CI". No test executed them.
`tests/run_doc_examples.sh`, written for bplot's documentation, runs every ```` ```bantu ```` block of
a doc as one program in reading order — and on its first run over `docs/numba.md`, two of nine
failed:

- **[bug fix]** *Reductions* — `np.sum($m, [0, 2], null)` asked for axis 2 of the tour's 2×3 `$m`.
  Now `[0, 1]`.
- **[bug fix]** *Working with large arrays* — the destination-buffer loop used `$a` and `$b` without
  defining them, so in reading order it picked up a 2×2 and a 500-element array from earlier sections
  and failed to broadcast; a reader copying the block alone got an undefined variable. It now builds
  its own 10,000,000-element operands.
- **[test]** `tests/run_doc_examples.sh` covers `docs/numba.md` in both CI test jobs, so the gate is
  enforced from here on.

---

## Ecosystem stage 1, D3 — deterministic threading

Machine for every number below: macOS, 10 performance cores (12 hardware
threads reported), Apple Clang, `-O3 -ftree-vectorize` for `ndarray_native.cpp`.

### D3a — the pool, and threaded matmul

- **[feature]** `bantu-src/compiler/src/parallel.hpp` — `parallelFor(nChunks, body)`, a
  reusable primitive rather than something welded into `nd_*`, because `bkit`'s histogram
  builder and `btext`'s tokenizer need it next. Workers are created once and never
  retired; the sequential path (one thread, pool busy, nested region, one chunk) takes no
  lock and allocates nothing.
- **[feature]** `nd_set_threads(n)` / `nd_get_threads()` / `nd_hardware_threads()`.
  **Default 1: threading is opt-in** (N32). `nd_set_threads(0)` adopts the hardware count.
  The count is one process-wide atomic, not thread-local — a program that set it at
  start-up and then served requests on sua handler threads would otherwise find the
  setting silently gone.
- **[perf]** `nd_matmul`, both kernels, threaded over row blocks:
  **1024³ 5.95 → 30.25 GFLOP/s (5.09x)** at 8 threads; `fwd1 128x784x256` 145 → 32 ms
  (4.5x); `bwd1 784x128x256` 112 → 28 ms (4.0x); the MNIST MLP epoch 18.3 → 11.7 s
  (1.56x — Amdahl, matmul is ~35-40% of an epoch).
- **[perf]** Row chunking finer than the 64-row register block: `M = 128` gave only two
  blocks and so only 1.22x. Safe because chunk size cannot affect a disjoint-output
  answer, and it took `fwd1` from 260 to 63 ms.
- **[test]** `tests/numba_threading_test.b` — 57 assertions, **exact equality** against the
  single-threaded answer over four shapes (including `257x193x65`, whose last block is one
  row) on both gemm paths, at 1/2/3/4/8/16 threads, f64 and f32.
- **[bug fix]** **The pool returned while a worker was still inside the caller's body** — a
  use-after-free, plus the next region claiming chunks while a straggler ran the previous
  one's. A worker started with `seen = 0`, so a worker created *during* a region consumed
  the generation of the region that had already finished and decremented the completion
  counter for the region being set up. Fixed by giving each worker the generation current
  at its birth; `active_` now counts only the workers that will take chunks, and only those
  report back. **Found by ThreadSanitizer on the integrated interpreter in under two
  minutes.** The determinism suite was green throughout — it compares answers, and the
  answers were right. The standalone pool harness was also clean, because it warmed the
  pool before measuring and so never created a worker inside a region under test (N33).
- **[test]** `tests/numba_pool_tsan_test.b` — the sanitizer-sized sibling: shapes just past
  the parallel threshold, region *count* rather than region size, 30 ms uninstrumented.

### D3b — threaded element-wise ufuncs

- **[perf]** Only the compute-bound ops, measured rather than assumed (N34):
  **`exp` 4.83x, `log` 5.51x, `power` 5.06x, `tanh` 4.53x at n=1M**, 1.7-3.9x at 131k,
  1.25-2.8x at the 16384-element threshold.
- **[design]** **`add` is 0.83x on six threads at n=1M** (0.91x at 4M, 0.88x at 16M) — one
  core already saturates the memory bus and the region handshake is pure cost. So the cheap
  ops are left sequential: an op that got *slower* when a user turned threading on would
  make `nd_set_threads` a thing to be afraid of. `sqrt` and `divide` win only inside a
  131k-262k band whose edges are this machine's cache sizes, and a rule that holds on one
  machine is not a rule.
- **[design]** Cost is declared at the registration site as a trailing `Cost::HEAVY`, next
  to the functor, defaulting to `Cost::CHEAP` — so a new ufunc is sequential until somebody
  measures it. The failure mode of forgetting the tag is "no speed-up", never "slower" and
  never "wrong".
- **[perf]** The sequential path is unchanged: measured paired and alternating against the
  previous build over add/multiply/less/negative/sqrt at n = 1k, 64k and 1M, all within
  noise. `__restrict` is re-asserted on locals inside each chunk body, because passing the
  pointers through a lambda capture would otherwise drop the no-alias promise and with it
  the vectorisation that is the whole point of tier 0.
- **[feature]** A parallel body that throws is caught per chunk, and the exception from the
  **lowest chunk index** is rethrown on the caller's thread after the pool is released
  (N35). By index rather than by arrival, so the error message does not depend on the
  thread count; the pool is released first, so a failure cannot leave every later region in
  the process running single-threaded.
- **[test]** `tests/numba_elemwise_threads_test.b` — 376 assertions: 22 threaded ops × 3
  shapes × 5 thread counts exact, the cheap ops asserted unchanged, f32, below-threshold and
  empty, tier-1 scalar and tier-2 strided paths, `out=` destinations, inf/NaN/subnormals
  placed deliberately on chunk boundaries, identical error messages at 1 and 6 threads, and
  no live-byte growth over 500 threaded regions.
- **[test]** `bantu-src/compiler/tests/parallel_test.cpp` — the properties no Bantu program
  can reach: a throwing body, which exception wins, nesting, twelve concurrent callers ×
  60 regions, and the pool still working after an error. Green, and green under TSan.

### D3c — found while planning it

- **[design]** **N26 was wrong, and nothing has to change.** It claimed no partition could
  reproduce `Pairwise`'s single-threaded sum, and planned a one-time re-baseline of
  `nd_sum`'s last bits on that basis. Because the tree's shape is a function of the element
  count, an *aligned* partition reproduces it exactly: a chunk of `128 * 2^m` elements summed
  from an empty counter is bit-for-bit the double the global tree holds at level `m`, and
  injecting the chunk sums at level `m` in ascending order rebuilds the global state. So
  `nd_sum` and `nd_mean` will keep every bit they have today, at every thread count (N36).
- **[test]** `bantu-src/compiler/tests/pairwise_partition_test.cpp` — 1813 size/chunk
  combinations, chunks from 1024 to 65536 elements, sizes on and around chunk boundaries with
  tails of 0, 1, 127, 128, 129 and 1000 elements. **1813/1813 bit-identical.**

### D3c — reductions: the defect was the loop order

- **[bug fix] [perf]** **A 27x loop-order asymmetry in axis reductions.**
  `nd_sum($m, 0, null, null)` on a 2048x2048 f64 array took 66 ms where axis 1 took
  2.4 ms — same 32 MB, same number of adds. The loops were nested one output at a time,
  each walking a column with stride 2048, so every load was its own cache line and the
  array was re-streamed once per output. Inverted to stream the input in memory order
  with one accumulator per output, which is **bit-identical** because each output still
  sees its elements in the same order. 20 reps, 2048x2048 f64:

  | reduction | before | after | |
  |---|---|---|---|
  | `nd_sum` axis 0 | 1328 ms | 100 ms | **13.3x** |
  | `nd_max` axis 0 | 1350 ms | 84 ms | **16.1x** |
  | `nd_min` axis 0 | 1572 ms | 92 ms | **17.1x** |
  | `nd_max` axis 1 | 130 ms | 71 ms | **1.83x** |

  Also applies to `nd_mean`, `nd_prod`, `nd_any` and `nd_all`, for f64, f32, i64 and bool.
- **[perf]** Two things took the sum path from 4.7x to 12.1x, both from the structure of
  the accumulator rather than from tuning. **The carry depth is shared**: every
  accumulator in a tile has been fed the same number of elements, so the binary counter's
  carry depth at step `i` is the trailing-1-bit count of `i` for all of them, and hoisting
  it out of the per-output loop removes an unpredictable branch per element. **Eight rows
  at a time**: Pairwise's association for eight adds from an aligned count is exactly
  `((r7+r6)+(r5+r4)) + ((r3+r2)+(r1+r0))`, so eight rows combine in registers and inject
  at level 3 instead of touching the partials array eight times — without which the
  level-0 writes alone double the memory traffic.
- **[bug fix] [perf]** **`nd_max` over a CONTIGUOUS axis was slower than over a strided
  one** once the strided path was blocked — the inversion that says a fast path is not
  fast. Its NaN early `return` is a loop-carried control dependency, so nothing
  vectorised: 5.2 GB/s against the summation loop's 12.4 next to it. Now eight independent
  extremum accumulators (a NaN can never enter one — every comparison against NaN is
  false) plus one branchless `x != x` flag, with a scalar rescan for the first NaN only
  when the flag is set. 9.45 GB/s, and `min`/`max` being exact and order-independent means
  splitting the accumulators cannot change a bit.
- **[design]** **And then threading the reductions is not worth doing.** The fused sum runs
  at 12.46 GB/s against the contiguous path's 12.4 — both at the bus, where D3b already
  measured threading at 0.83x. What is left worth threads is the compute-bound
  `nd_var`/`nd_std`, whose Welford pass does a division per element and runs at 0.92 GB/s.
  A 27x loop-order defect was sitting underneath a plan to buy 6x with threads (N37).
- **[test]** `tests/numba_reduce_axis_test.b` — 79 assertions, every one EXACT equality
  against the old code path, which is still reachable because the inverted loops need at
  least 8 outputs: a narrow column slice of the same array takes the old path while the
  full array takes the new one. Same data, same order, two implementations. Covers sum,
  mean, min, max, prod, any, all; f64/f32/i64/bool; 2048, 2047, 129, 128 and 13 rows
  (whole groups of eight, a ragged tail, and no whole group at all); NaNs in the first,
  middle and last row; inf and -inf; 3-D; strided views; a reversed axis (negative stride,
  which the new path declines); keepdims; one row; one column; an empty axis.

### D3c, continued — the same defect in the reductions that carry more state

- **[bug fix] [perf]** `nd_var`, `nd_std`, `nd_argmin`, `nd_argmax`, `nd_ptp` and
  `nd_count_nonzero` had the identical loop-order defect. 2048x2048 f64, axis 0, 20 reps:

  | | before | after | |
  |---|---|---|---|
  | `nd_var` | 1571 ms | 122 ms | **12.9x** |
  | `nd_std` | 1674 ms | 121 ms | **13.8x** |
  | `nd_argmax` | 1578 ms | 129 ms | **12.2x** |
  | `nd_ptp` | 1544 ms | 103 ms | **15.0x** |
  | `nd_count_nonzero` | 1357 ms | 99 ms | **13.7x** |

  Welford needs two doubles per output, argmin/argmax two, ptp two. The count is not
  per-output state — every accumulator in a tile has been fed the same number of elements,
  so Welford's `n` is the loop index plus one, which is the same observation the sum path's
  shared carry depth rests on. Bit-identical for the same reason as N37.
- **[bug fix]** **`nd_std` nearly shipped without the fix.** `nd_var` got the hook;
  `nd_std`, registered separately against the same Welford helper, did not, and measured
  1674 ms while `nd_var` had gone to 122. Caught by measuring every op rather than the one
  that was changed, and fixed by making both call one shared `welfordFused`. An
  optimisation applied at the call site instead of the shared helper gets applied to some
  of the callers (N38).
- **[perf]** The contiguous inner loops for `any`, `all`, `count_nonzero` and
  `argmin`/`argmax` were paying a dtype switch and a lambda call **per element**. Written
  over `T`: `nd_count_nonzero` on a 4M bool array 412 -> 35 ms (**11.8x**), `nd_argmax`
  175 -> 125 ms. `any`/`all` also now stop at the first element that settles the answer,
  which the old path did not: 484 -> 1 ms on random data, and **2.2x** in the worst case
  where the answer is only known at the last element. Both figures are recorded, because
  the first one is the early exit and not the loop (N39).
- **[test]** `tests/numba_reduce_axis_test.b` grown to 125 assertions: the multi-state
  reductions against the old path for f64/f32/i64, `ddof`, argmax ties and NaN indices,
  3-D, strided views; and the contiguous loops against the *blocked* path by transposing a
  copy — two implementations with the same per-output visit order, which is what makes
  even `argmax`'s index comparable. Plus the early exit asserted not to change an answer
  settled only at the final element, and every length 1..20 for the unrolled count loop.

### Stage 2 follow-up — the engine field learned about grammar

- **[feature]** A package's floor now comes from the **syntax** it uses as well as the builtins it
  calls. Without that, a pure-Bantu package using a post-1.3.2 construct declared no floor at all
  and failed at parse time on an older binary, with a message about a brace.
- **[design]** The features were found by **asking the v1.3.2 interpreter**, not by reading the
  parser diff. It is 22 source files and builds in about a minute, so it can be used as an oracle:
  feed it a snippet, see whether it parses. Four features turned up — `else if` chains,
  `extends mod.Class`, `implements mod.Iface`, and an exponent literal inside `( )` or `[ ]`.

  The fourth is why the oracle earns its keep. With the first three implemented the detector agreed
  with the oracle on **59 of 60** source files here, and the one disagreement was `btorch.b`, where
  v1.3.2 reports `Expected ')' after arguments (got: 'e300')` on `pad(..., 0.0 - 1.0e300)`. A
  keyword diff would never have found it: **no keywords were added since 1.3.2 at all** — seven were
  de-reserved — so by that measure the grammar never changed.
- **[design]** The exponent rule has a real edge in both directions: v1.3.2 **accepts**
  `$z = 1.0e300;` and `return 1.0e300;`, and **rejects** `f(1.0e300)`, `(1.0e300)`, `[1.0e300]` and
  `if (1.0e300 > 1)`. So the detector tracks bracket depth and counts `{` as a bracket only in a
  value position — a block brace is not a bracket, and flagging `def g() { return 1.0e300; }` would
  be a false positive reported to an author as a fact about their code.
- **[test]** `tests/engine_syntax_oracle.sh` — 74 assertions: it rebuilds the v1.3.2 interpreter
  from git and compares its verdict with the detector's for all 60 package source files (it rejects
  **12** of them, in arctic, pillow, btorch and lugha) plus 14 constructs including every near
  miss. It skips cleanly with a message when git or a compiler is unavailable, rather than passing
  silently. A feature missing from the table shows up there as a file the oracle rejects and the
  detector passes.
- **[test]** `bantu-src/compiler/tests/engine_req_test.cpp` grown to 82 assertions.

### Stage 3 follow-up — thirteen kernels were unreachable from the package

- **[bug fix]** `numba.b` is the public API and its own header states the rule: *every builtin
  gets a wrapper even when the wrapper looks like it does nothing*, because a wrapper can have
  optional arguments and a builtin cannot. Nothing enforced it, and **thirteen kernels had drifted
  out of reach of the package surface**: `nd_concat`, `nd_stack`, `nd_split`, `nd_tile`,
  `nd_repeat`, `nd_pad` (NumPy's whole joining family), the six bitwise operations and the two
  shifts, `nd_tobytes`/`nd_frombytes`, `nd_index_add`, and `nd_set_threads`/`nd_get_threads`/
  `nd_hardware_threads` — **the entire D3 threading knob**. A user of the `numba` *package* could
  not turn threading on at all; only someone calling the raw builtin could, and the D3 work had
  just finished advertising it.
- **[design]** The gap was invisible from either side, which is the part worth recording. The
  kernels are registered and have their own tests (`numba_manip_test.b`, `numba_bitwise_test.b`,
  `numba_bytes_test.b`, `numba_index_add_test.b`, `numba_threading_test.b`); the wrappers that do
  exist are tested in `numba_pkg_test.b`. No test compared the two **sets**.
- **[test]** `tests/numba_surface_test.sh` — 4 assertions that close it permanently. It asks the
  running binary what it registers (`bantu engine --builtins`) rather than grepping the C++ for
  registration calls, which is ecosystem E24's lesson: 26 builtins are registered through a helper
  a source grep did not recognise. Seven deliberate omissions are listed as data with their
  reasons — btorch's three convolution-lowering kernels, arctic's three DataFrame-bridge kernels,
  and `nd_base_id`, a view-identity hook for tests — and each exemption must still name a kernel
  that exists, so a stale exemption is also a failure.
- **[test]** `tests/numba_pkg_test.b` grown by 25 assertions covering every new wrapper, because a
  name-set diff cannot tell you that `repeat` reached `nd_repeat` with the arguments in the right
  order. They include the two distinctions that are easy to get backwards — `concat` joins an
  existing axis while `stack` makes a new one, and `tile` repeats the whole array while `repeat`
  repeats each element — plus `index_add` accumulating where `put` would overwrite, and a 4-thread
  matmul asserted bit-identical to the 1-thread one through the façade.
- **[bug fix]** Two traps in the surface test's own extraction, both of which fired on the first
  run: a lowercase-only pattern drops `nd_T`, and `nd_[a-z_]+` matches `nd_dims` **inside** the
  word `expand_dims` and then reports a kernel nobody called. The pattern now anchors at an
  identifier boundary and is case-sensitive in the right direction.
- **[test]** The `1000`-cubed matmul throughput gate in `numba_linalg_test.b` is now **best of
  three**. It read 3.66 GFLOP/s against its 4.0 floor while the rest of the suite ran beside it,
  and over 5 GFLOP/s on an immediate re-run of the same binary: a single timing measures the
  machine's instantaneous load, not its capability. The threshold is unchanged — a build that
  really regressed below 4 GFLOP/s still fails all three — and the two extra matmuls cost about a
  second.

---

## D3d — the width guard on the fused axis reduction ([N44])

- **[perf]** `nd_sum`, `nd_mean`, `nd_min`, `nd_max`, `nd_prod`, `nd_any`, `nd_all`,
  `nd_var`, `nd_std`, `nd_ptp`, `nd_argmin`, `nd_argmax` and `nd_count_nonzero` over a **strided**
  axis now take D3c's inverted loops at **every** innermost width. They were refused below 8
  (`outerShape[last] < 8` in `outerFusedApplies` and `outerSimpleApplies`), on the argument that a
  narrower axis had too little width to pay for the tiling — but the path that refusal falls back
  to is the per-output walk D3c exists to replace, so the guard reinstated the 27x asymmetry
  rather than avoiding a cost. **8.4x at W = 3**, measured on `[R, 257, W]` f64 over axis 1 at
  ~41,600 elements a shape, 400 reps, MacBook x86_64: 275 → 37 us at W = 3, 272 → 35 at W = 4,
  272 → 32 at W = 7, and unchanged at 8 and above. The constant is now `kFusedMinWidth`, named,
  with the table beside it.
- **[test]** `tests/numba_reduce_axis_test.b` 125 → **171 assertions**, and its method changed. It
  reached the old path *through the guard* — a seven-column slice fell back while the full array
  did not — so lowering the threshold would have left every one of those 42 assertions passing
  with nothing on the other side of the comparison ([K89]'s tautology, reached by editing a header).
  The probe is now structural: a **step-2** column slice has a strided innermost remaining axis and
  cannot be fused whatever a threshold says. 46 new assertions walk widths 1 through 9 for sum,
  mean, min, max and count_nonzero, plus a ragged 13-deep reduce at width 3.
- **[test]** Bit-identity checked **old binary against new**, not path against path within one
  build: 155,655 f64 results across 9 widths and 11 reductions, written as raw bytes by both
  binaries and compared with `cmp`. Zero differences, inf and NaN placement included.
- **[docs]** [N44] in `DECISIONS.md`: a fast path's guard has to be measured against the path it
  falls back to, not against zero. Found from bkit, whose `[features, bins, 3]` histogram is 3
  wide and paid the fallback once a node.

---

## D3e — `nd_take`, the gather every training step runs ([N45])

- **[perf]** `nd_take` rewritten: indices move to the OUTER loop (they were innermost, so a row
  gather read down a column), the innermost remaining axis becomes an explicit strided loop with a
  `memcpy` when both sides are contiguous, and the element copy is typed instead of going through
  `getAsDouble`/`setFromDouble` between two arrays of identical dtype. The pre-pass that walked the
  output's lanes into a heap vector is gone — one odometer over both arrays gives both bases.
  Measured old binary against new, same machine, same script: a `[54, 257, 3]` channel gather
  **165.5 → 18.5 us (8.9x)**, a 128-row embedding lookup off a 50,000-row table **80 → 14 us
  (5.7x)**, and a 1024 x 784 MNIST minibatch **10,570 → 980 us (10.8x)**, which is 1.22 ns an
  element.
- **[test]** All 19 numba suites green, `numba_index_add_test.b`'s adjoint identity included.
  `nd_sort` and `nd_argsort` re-measured paired and alternating, best of seven, to rule out a
  shift from sharing the translation unit: equal within `clock()`'s millisecond resolution.
- **[docs]** [N45]: an operation and its adjoint are written and tested together and then optimised
  one at a time, and the adjoint-identity test passes at any speed — so when one half of a pair is
  made fast, the other half is a thing to go and measure. `nd_index_add` had had its typed slab
  path for the embedding gradient since A5; `nd_take` never got one.

---

## The package surface reaches the direct convolution (2026-12-16)

- **[bug fix]** `nd_conv2d`, `nd_conv2d_dw` and `nd_conv2d_dx` had **no wrapper in `numba.b`**, so
  the fastest convolution in the repository was reachable only by naming the raw builtin and
  bypassing the package. `tests/numba_surface_test.sh` had been reporting all three since the
  kernels landed; nothing ran it. Added `np.conv2d`, `np.conv2d_dw` and `np.conv2d_dx`, each
  defaulting stride to 1, padding to 0 and dilation to 1 — so `np.conv2d($x, $w)` is the common
  call where the builtin wants eight arguments. [N46]
- **[test]** `tests/numba_conv2d_test.b` **109 → 114**: nine assertions that the wrappers are
  *callable and correct*, not merely written. Each is bit-compared against the raw builtin with all
  arguments given, then against the same call with the tail dropped, because the defaults are the
  only thing the wrapper contributes and a wrapper that silently reorders two arguments passes a
  name diff. One more asserts a bad shape through the wrapper still carries the kernel's own
  diagnosis (`nd_conv2d: expected a 4-d [N, Cin, H, W] input`) rather than a bare failure.
- **[docs]** `docs/numba.md` gained a *Convolution* section with the measured table — forward
  3.65x, `dw` 7.95x, `dx` 5.08x against the composed path at G2's shape on 12 threads — and its
  examples are executed by `tests/run_doc_examples.sh`, which rejected the first draft because its
  gradient came from the strided convolution and was pushed back through the unstrided one.
- **[docs]** Corrected a false claim in the same file: *Deliberately not included* still listed
  **float32**, and said numba has three dtypes. `f32` shipped with D4's GEMM half, `nd_matmul`
  preserves it with an f64 accumulator, and btorch trains in it on half the memory. There are four.

---

## f32 survives the round trip it was promised (2026-12-16)

- **[bug fix]** `nd_frombytes(.., "f32", ..)` returned an **f64** array. The mapping table read
  `{ 4, false, true, big, DType::F64 }` — four bytes on the wire, eight in memory. These readers
  predate numba's f32 dtype and were never revisited when it arrived, and the header above them
  states the goal they broke: i64 and u64 were added "so every dtype the array library has survives
  a round trip". f32 did not, from the day it shipped. Now returns f32. [N47]
- **[perf]** Measured on a 10M-parameter f32 payload (40 MB on the wire, the shape of an ONNX
  initializer), same program under both binaries on an Apple Silicon Mac:

  | | old | new |
  |---|---|---|
  | `nd_dtype` | `f64` | `f32` |
  | `nd_nbytes` | 80,000,000 | **40,000,000** |
  | `nd_itemsize` | 8 | 4 |
  | load | 148 ms | **47 ms** |

  Half the memory and 3.1x the speed. The time is not a tuning win — it is the widening and its
  allocation no longer happening. `nd_frombytes` gained a dedicated F32 branch that byte-swaps
  straight into the float buffer with no double in the middle, and the old `el.width == 4` float
  case left the F64 branch, which is now reachable only at width 8.
- **[test]** `tests/numba_bytes_test.b` **58 → 66**. The suite had no `ok()` helper (only `eq` and
  `throws`); it has one now. The assertion that read `eq(nd_dtype(...), "f64", "f32 gives f64
  dtype")` — a test that pinned the defect in place — is inverted, with a comment saying why it
  once passed. Added: f32be and bare-`f32` variants; a full array round trip asserting dtype,
  values and byte identity; and the proof that **no value changed**, reading the same payload both
  ways and comparing `nd_tobytes` output bit for bit rather than arguing from `float → double` being
  exact. Two guards hold the line on what must *not* change: **i32 still reads as i64** (numba has
  no i32 dtype) and f64 still reads as f64.
- **[docs]** `bonnx-suite/ROADMAP.md`'s "Where to resume" said O1 was blocked on "stage 1 item D2
  (f32)". D2 shipped long ago; this was the real and much narrower blocker behind that sentence,
  and an ONNX loader is exactly a thing that reads float32 initializers out of bytes. Corrected, and
  the two stale bkit rows in `docs/ecosystem-architecture.md`'s stage table ("K3 next", "next") now
  say what bkit's own roadmap has said since K13: complete.

## nd_frombytes stopped copying the buffer it was handed (2026-12-27)

`nd_frombytes` began with `std::string buf = a[0].stringVal;` — a full copy of
the source before a single element was decoded. Loading a 40 MB tensor
therefore moved it twice.

It borrows now. The change is three lines and became worth making only once
`Value`'s string payload was copy-on-write (`docs/interpreter-performance.md`
§8): before that, the argument had already been deep-copied on its way into the
call, so removing this copy would have halved a cost that was already the wrong
shape. With the payload shared, this was the only copy left on the path.

Measured through it, in `tests/bonnx_wire_stress.b`: **160 tensors totalling
100 MB of f32 weights load in 43 ms**, and a single 10M-parameter tensor in
46 ms end to end including the protobuf framing around it — 870 MB/s, arriving
as 40 MB of f32 rather than 80 MB of f64, which is the other half of what N47
fixed.

One copy remains on the `bonnx` path and is left there deliberately:
`wire.array()` hands `nd_frombytes` a `substr` of the tensor's region, and an
`offset`/`length` pair on the builtin would remove it. The whole weight path is
43 ms of a 493 ms model load, so the most it could buy is ~20 ms against a
change to a builtin's signature. Declined on the measurement, not on principle
(`bonnx-suite/DECISIONS.md` O6).
