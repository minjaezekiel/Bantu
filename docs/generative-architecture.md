# Generative models in Bantu — the design, and what the measurements say

**Objective.** Generative-adversarial and related models that produce
**images**, **voices** and **video**, with the underlying packages designed to
support them rather than retrofitted later.

This document exists because the obvious plan — "add GAN layers to btorch" — is
the wrong plan, and a day of measurement says so. The package layer is already
within 5% of its kernels. Every hour a generative model will spend is in four
specific places, three of them below the packages entirely. Designing the
package surface without fixing those would produce a GAN API that is correct,
tested, and unusable.

It is the companion to [ecosystem-architecture.md](ecosystem-architecture.md),
which already places FFT in numba ([E4]), and RNN/attention/ConvTranspose2d in
btorch. This document does not relitigate those. It adds the audio layer, the
generative layer, and the performance work those two depend on — and it puts a
measured number on each.

---

## 1. What already works

Measured on this machine (12 hardware threads, f64, **1 thread** unless a row
says otherwise — 1 is numba's default, which §3 is about).

### 1.1 Audio, end to end, with no new kernels

| step | result |
|---|---|
| decode a 16 kHz mono WAV | ~60 lines of pure Bantu: walk the RIFF chunks, `nd_frombytes(…, "i16")`, scale by 1/32768 |
| verified against | a WAV written by Python's `wave` module — peak reads back `0.610352`, exactly the `20000/32768` written |
| STFT | a matmul against a real DFT basis `[nbins, n_fft]` |
| STFT verified | 1000 / 2000 / 4000 Hz tones peak in bins 25 / 50 / 100 — exact, not approximate |
| log-mel, `n_fft=400`, `hop=160`, 80 mels | 1 s → 17 ms · 10 s → 102 ms · 60 s → 613 ms = **98× realtime** |
| mel filterbank construction | 140 ms, once per process |

**There is no FFT kernel in the ecosystem, and the audio frontend does not need
one.** An STFT as a dense matmul is `O(n_fft²)` per frame against the FFT's
`O(n_fft log n_fft)`, but at `n_fft = 400` the constant decides it: the matmul
runs in native GEMM, a radix-2 FFT written in Bantu would run in the evaluator.
98× realtime is enough to feed any trainer this stack can run.

So `nd_rfft` is **not** on the critical path for voice. It stays an [E4]
commitment for `bsci.signal`, for long windows and for phase-accurate
reconstruction — not a blocker.

### 1.2 A speech model trains

A Conv1d keyword spotter, 134k parameters, `[80 mels, 101 frames]` input,
35 classes, batch 32:

| | |
|---|---|
| forward + backward + Adam step | 292 ms |
| per clip | 9.1 ms |
| **one epoch of Speech Commands** (85k clips) | **12.9 min** |

Twenty epochs is an afternoon. Keyword spotting, speaker identification, voice
activity detection, language and emotion classification are all reachable now.

### 1.3 An image GAN trains

A DCGAN at 64×64, batch 16. Upsampling is `repeat_interleave`, which btorch
already differentiates — and which modern generators prefer over transposed
convolution anyway, because it cannot produce checkerboard artifacts.

| model | parameters | per step | 50k steps |
|---|---|---|---|
| base 128 | G 361,731 + D 99,489 | 1,875 ms | 26.0 h |
| base 256 | G 916,995 + D 392,513 | 4,627 ms | 64.3 h |
| base 256, **8 threads** | same | 3,196 ms | **44.4 h** |

Reachable, in days. That is the honest baseline the rest of this document tries
to improve, and §3 says by how much.

---

## 2. The package layer is not the problem

This was the surprise, and it redirected the whole plan.

| measurement | result |
|---|---|
| native `nd_im2col` + `nd_matmul`, `[16,64,32,32]` k=3 | 270.1 ms (4.47 GFLOP/s) |
| the same conv through `bt.conv2d` (autograd tensors) | 284.8 ms — **1.054× the kernel** |
| forward + backward | 757.3 ms = 2.80× the kernel, which is near-optimal: backward is ~2× forward's work |
| `bt.relu` with grad vs without, 2.1M elements | 4.0 ms vs 4.6 ms |
| native call dispatch | 5.87 µs |

**btorch's autograd costs about 5%.** A tree-walking interpreter was the prime
suspect and it is not guilty: at ML tensor sizes one native call per op amortises
the 5.87 µs dispatch into nothing, and btorch makes one call per op.

The consequence for this project is specific and worth stating plainly:

> **Writing generative layers in pure Bantu costs nothing measurable. Making
> them fast is entirely a kernel problem.**

That is the opposite of the usual conclusion about interpreted ML, and it is why
§4 designs the package surface freely while §3 does the optimisation work
underneath it.

---

## 3. Where the time actually goes

Four places. Ordered by measured payoff, which is not the order intuition gives.

### G1 — Threads default to 1, and the ML stack never asks

| 1024³ f64 matmul | GFLOP/s |
|---|---|
| 1 thread | 5.94 |
| 2 | 11.97 |
| 4 | 21.91 |
| 8 | **31.58** |
| 12 (all) | 30.83 |
| 8, f32 | 31.58 — **no dtype gain** |

A **5.3× speedup, available with one call**, that nothing in btorch or bkit
makes. The knob (`nd_set_threads`) was literally unreachable from package code
until it was wrapped in bkit phase K1; before that no Bantu program could ask
for it at all.

The interpreter default stays 1 — see [G7](#g7), which corrects the reason the
existing documentation gives for it. **The ML packages must opt in on the user's
behalf**, because for them the default is simply 1/5 of the machine.

Note also that f32 buys *nothing* in GEMM (31.58 either way), which says the
GEMM is memory- or blocking-bound rather than SIMD-width-bound, and predicts
[G3](#g3).

### G2 — `im2col` memory traffic dominates convolution

One 32→32 conv at 64×64, batch 16, on 8 threads: **194 ms for 1.21 GFLOP =
6.2 GFLOP/s**, while plain GEMM on the same threads does 31.6.

The cause is the `im2col` matrix: `[N·OH·OW, Cin·k·k]` = `[65536, 288]` =
18.9M elements = **151 MB written and read back** to perform 1.21 GFLOP. The
arithmetic is not the cost; manufacturing its operand is.

This is why 8 threads bought the GAN only **1.45×** instead of 5.3×: a convnet
is not a GEMM benchmark.

**Design:** a direct blocked convolution kernel that never materialises the
column matrix, keeping a tile of it in cache. This is the single largest win
available to image and audio generation, because every layer of both a generator
and a discriminator is a convolution.

**Rejected:** threading `im2col`. It makes a memory-bound copy wider, not
cheaper, and leaves the 151 MB intact.

### G2a — `nd_conv2d`: the direct kernel, and why it is bit-identical

Written before the code. [G2] commissioned "a direct blocked convolution kernel
that never materialises the column matrix"; this is its design.

**The signature.** `nd_conv2d(x, w, sh, sw, ph, pw, dh, dw)` over
`x [N, Cin, H, W]` and `w [Cout, Cin, KH, KW]`, returning
**`[N, Cout, OH, OW]` directly**. The geometry arguments and their validation
are `nd_im2col`'s, through the same `convGeom` helper — one geometry
implementation, not two.

Returning `[N, Cout, OH, OW]` rather than `[N, OH, OW, Cout]` removes a second
cost nobody counted: the present path ends in `permute(out, [0,3,1,2])`, which
for the §G2 shape copies 65,536 × 32 doubles = **16 MB**. The direct kernel
writes the final layout, so that copy stops existing.

#### It is BIT-IDENTICAL to `im2col` + `matmul`, and that is the whole design

A direct convolution is usually sold with a tolerance, because changing the loop
structure changes the summation order. **It does not have to.** `im2col` + GEMM
computes each output as

> `out[row, co] = Σ_k cols[row, k] · wmat[co, k]`,  `k = ci·KH·KW + kh·KW + kw`

and `gemmContigT` sums that **monotonically ascending in `k`**: it tiles `k` in
blocks of 64, but for a fixed `(row, co)` the blocks ascend and `k` ascends
within each, so the sequence of additions is `k = 0, 1, 2, …`. A direct kernel
whose loops are `ci`, then `kh`, then `kw`, accumulating as it goes, performs
**the same additions in the same order**.

So the only thing that changes is **whether the operand is materialised**, not
the order it is summed in — and the gate becomes an exact byte comparison
instead of a tolerance. That matters well beyond tidiness:

- no trained number moves. The MNIST CNN's **98.98%** stands without retraining,
  and a saved `.btsd` checkpoint still predicts bit-identically ([B25]);
- a tolerance-based gate would have to pick a tolerance, and any tolerance loose
  enough to pass is loose enough to hide a transposed weight. [K69] and [K70]
  are both cases where a plausible wrong answer passed a tolerance;
- it is checkable against something that already exists, rather than against a
  second implementation written for the test.

**The one deviation, stated:** `gemmContigT` skips a multiply when `aik == 0.0`,
which every padded position produces. Skipping `0 · b` is numerically identical
unless `b` is `inf` or `NaN`, where `0 · inf = NaN` would have propagated. The
direct kernel skips the out-of-range reads instead of reading zeros, so it
matches the skip rather than the sum — and the gate therefore includes a
**padded** input, which is where those zeros live.

#### Threading and blocking

Parallel over **`(n, co)` planes**: each writes its own `OH × OW` block of the
output and touches no other, which is `parallel.hpp`'s first accepted form. The
plane count is `N · Cout` — a function of the shape alone, never of the thread
count, as contract point 1 requires. Within a plane the `k` loop is untouched,
so the answer does not move when the thread count does, exactly as [D3] argued
for the GEMM.

The working set per plane is one `Cin · KH · KW` weight vector (288 doubles =
2.3 KB for §G2's shape, L1-resident) against a sliding window of the input. The
column matrix never exists, so the 151 MB of write-then-read-back is simply not
performed — which is the entire point.

#### Measured: 4.95× on the kernel, and the loop order is the whole story

| | 1 thread | 12 threads |
|---|---|---|
| `im2col` + GEMM | 362 ms (3.3 GFLOP/s) | 218 ms (5.5 GFLOP/s) |
| `nd_conv2d` | 286 ms (4.2 GFLOP/s) | **44 ms (27.5 GFLOP/s)** |
| speedup | 1.27× | **4.95×** |

Convolution now runs at **87% of plain GEMM's 31.6 GFLOP/s** on the same
threads, against 18% before. Bit-identity holds at every geometry and every
thread count.

**And the first implementation was 3.7× SLOWER than the path it replaced**,
which is the part worth keeping. Written the obvious way — output-stationary,
one accumulator per output element walking `Cin·KH·KW` taps inside — it measured
403 → 1509 ms. Each output touches `Cin` separate channel planes, 32 KB apart at
this shape, so every tap is a fresh cache line and nothing vectorises. **Avoiding
im2col's 151 MB bought less than the locality it cost.**

The fix is to put the taps *outside* and the spatial sweep *inside*: for each
`(ci, kh, kw)` the weight is one scalar and the inner loop is
`y[oh][ow] += wk · x[ih][iw]` over a contiguous span of `ow` — an AXPY, both
streams sequential and vectorisable. **The summation order is unchanged**, because
`k` is now the outer loop: the sweep adds tap `k` to every output before moving
to `k+1`, so each individual output still receives its additions in ascending
`k`. Which is precisely why the restructuring was safe to try — the bit-identity
gate could not be fooled by it.

So "direct convolution" is not the design; **the loop order is the design**, and
the traffic argument alone would have shipped a regression.

#### Forward first — and a training step got SLOWER, so conv2d routes

| | before | after |
|---|---|---|
| forward, no gradient | 212 ms | **46 ms (4.6×)** |
| forward + backward | 513 ms | 603 ms (**0.88×**) |

The forward win is real and the training step **regressed**, for a reason the
design did not anticipate: the composed path's `cols` is an **autograd node**, so
the forward materialises it and **the backward reuses it**. A direct forward skips
it — and then `dW = Gᵀ · cols` has to build it again. Training paid im2col's full
cost anyway, plus the direct forward on top.

So `bt.conv2d` **routes**: the direct kernel when no gradient is required, the
composed path when one is. Inference, `no_grad`, and a frozen generator sampling
images take the fast path; a training step is unchanged (523 vs 525 ms/step
interleaved — 0.35%, noise). `conv2d_direct` and `conv2d_im2col` are both
reachable so the gates can compare them without going through the routing.

Routing between them is safe *because* they are bit-identical — in the output and
in both gradients. It cannot change an answer, only a cost. That is the property
that turns a performance choice into a free one.

**Stage 2 is the two backward convolutions**, and the regression above is the
argument for them:

> `dW[co,ci,kh,kw] = Σ_{n,oh,ow} G[n,co,oh,ow] · X[n,ci,ih,iw]`
> `dX[n,ci,ih,iw]  = Σ_{co,kh,kw} G[n,co,oh,ow] · W[co,ci,kh,kw]`

Both are convolutions, both currently route through `col2im`, and until both are
direct the **training** path cannot drop `cols` at all — which is why the routing
exists rather than a flag. When they land, the branch goes away and the 1.26×
the arithmetic predicts for training becomes reachable.

#### What this costs btorch's composition argument

`bt.conv2d` is deliberately **composed** of six already-gradchecked ops —
`im2col`, `reshape`, `transpose`, `matmul`, `add`, `permute` — so that
*"conv2d is NOT a hand-written gradient"*. A direct forward makes it one op, and
one op needs a backward closure.

That is a real loss and it is paid deliberately. What survives is the part that
was load-bearing: the backward is **built from the same verified pieces**
(`col2im` and `matmul`, whose adjointness `tests/numba_manip_test.b` already
asserts over eight geometries), and the whole op is **gradchecked against
central differences** like every other op in the package. So the *verification*
argument holds even though the *composition* does not — and the forward's
bit-identity means the two paths can be kept side by side and compared, which a
rewrite that moved the numbers could not offer.

### G2b — the two backward convolutions, and the grouping that decides them

Written before the code. [G2a] left stage 2 open: `dW` and `dX` still route
through `col2im`, so a training step cannot drop `cols` and `bt.conv2d` has to
branch. This is their design.

```
dW[co,ci,kh,kw] = Σ_{n,oh,ow}  G[n,co,oh,ow] · X[n,ci,ih,iw]
dX[n,ci,ih,iw]  = Σ_{co,kh,kw} G[n,co,oh,ow] · W[co,ci,kh,kw]
```

Two builtins, matching the forward's conventions and sharing `convGeom`:

- `nd_conv2d_dw(g, x, kh, kw, sh?, sw?, ph?, pw?, dh?, dw?)` → `[Cout, Cin, KH, KW]`
- `nd_conv2d_dx(g, w, shape, sh?, sw?, ph?, pw?, dh?, dw?)` → `shape`

`dx` takes the image `shape` for the same reason `nd_col2im` does: several `H`
give the same `OH` once stride and padding are involved, so it cannot be
recovered. `dw` takes `kh, kw` explicitly (there is no weight to read them from);
`dx` reads them from `w`.

#### Bit-identity is still the gate, and for the backward it is not free

[G2a]'s argument was that the forward's summation order is *already* the one a
direct kernel wants: `k = ci·KH·KW + kh·KW + kw` ascending, so `ci, kh, kw`
loops reproduce it exactly. **The backward does not get that for free**, and the
difference is the whole content of this section.

Read the composed path's order off the code rather than assuming it:

- `gemmContigT` and `gemmTransAT` both sum **monotonically ascending in the
  contraction index**, and both **skip when the left operand is exactly `0.0`**;
- `nd_col2im` accumulates with rows `(n, oh, ow)` ascending **outermost** and
  `(c, kh, kw)` inside.

**For `dW` the two orders agree.** `dW = Gᵀ · cols` contracts over
`row = (n, oh, ow)`, so each `dW[co,ci,kh,kw]` is summed over `(n, oh, ow)`
ascending — and `(kh, kw)` indexes *different accumulators*, which never
interact. So `(kh, kw)` may go anywhere in the loop nest. That is a free hand,
and it is what makes `dW` the easy one.

**For `dX` they disagree, and in a way that is easy to get silently wrong.**
`dcols = G · Wᵀ` fixes the inner sum over `co`, and `col2im` then accumulates
those per-`(oh,ow)` results into the pixel in `(oh, ow)` ascending order. So the
grouping the existing path produces is

> `dX[pixel] = Σ_{(oh,ow) ascending} ( Σ_{co ascending} G·W )`

with the `co` sum **completed before** anything is added to the pixel. A fast
kernel wants the opposite: `co` outermost, so that `G[n,co]` is streamed once.
Floating-point addition is not associative, so **swapping those two loops
changes the bits** — and that is not a nicety. A tolerance-gated backward is
exactly how [K69] and [K70] passed while being wrong.

It is tempting to resolve this by declaring gradient bit-order unimportant. It
is not: thread-count invariance ([D3]) and resuming a checkpoint onto the same
trajectory both depend on it, and giving it up would also give up the one gate
that cannot be fooled.

#### Two orderings that recover it

**`dX`: run the kernel taps BACKWARDS.** For a fixed pixel, `ih = oh·SH + kh·DH − PH`,
so as `kh` **descends** `oh` **ascends** — and likewise `kw` descending gives
`ow` ascending. So a scatter loop of `kh` descending, then `kw` descending, then
the spatial sweep ascending, writes each pixel's contributions in exactly
`col2im`'s `(oh, ow)` ascending order. Within one `oh` a pixel is reached by one
`kh` only, and by `KW` different `(ow, kw)` pairs — which `kw` descending orders
correctly.

That fixes the *outer* grouping. The *inner* `co` sum is recovered with a small
accumulator: for one output row `oh`, hold `acc[KH·KW][OW]` (3×3 at `OW` 64:
**4.6 KB, L1-resident**), loop `co` ascending accumulating
`acc[kh,kw][ow] += G[n,co,oh,ow] · W[co,ci,kh,kw]` — a clean AXPY, both streams
contiguous — and only then scatter `acc` into `dX` in the backwards tap order
above. `G[n]` is read once per `(n, ci)` plane and the accumulator never leaves
L1.

**`dW`: nine accumulators in registers.** The free hand over `(kh, kw)` means
the whole `KH·KW` block can be accumulated in **one streaming pass**: hold
`acc[KH·KW]` (9 doubles for a 3×3 — registers), walk `(n, oh, ow)` ascending
once, and add each tap's product to its own accumulator. `G[n,co]` and `X[n,ci]`
are each read once per `(co, ci)` pair instead of `KH·KW` times — on the [G2]
shape that is **1 GB of traffic rather than 9.4 GB**, and the inner `ow` loop is
a plain vectorisable reduction.

The rejected alternative for `dW` is one dot product per
`(co, ci, kh, kw)` output. It is simpler and equally bit-identical, and it
re-reads both operands `KH·KW` times — the same mistake as [G2a]'s first loop
order, which is the reason to write the traffic down before writing the loop.

#### Threading

`dW` parallelises over `(co, ci)` pairs: each writes its own `KH·KW` block of a
`[Cout, Cin, KH, KW]` output and touches no other. `dX` parallelises over
`(n, ci)` planes: each writes its own `H × W` image plane. Note `dX` **cannot**
go over `(n, co)` — every `co` contributes to every `ci`, so those units would
overlap on the output, which is `parallel.hpp`'s prohibited form. Both counts
are functions of the shape alone (`Cout·Cin` and `N·Cin`), never of the thread
count, as contract point 1 requires, and in both the reduction loop is untouched
inside a unit, so the answer does not move when the thread count does.

#### The deviation, stated

Both gemms skip the multiply when the **left** operand is exactly `0.0`, which
here is `G[n,co,oh,ow]`. **Neither kernel reproduces that skip**, and the first
draft of this section wrongly claimed `dW` did: in the loop order that was
actually fastest, `G` is the *vector* element of the inner loop in both kernels,
not a scalar, so branching on it per element would cost exactly the pipelining
the order was chosen for. There are three places a zero is skipped or summed
differently:

- `G == 0.0` — the gemms skip, these kernels multiply;
- a **padded** position, where `cols[row,k] == 0.0` — the gemms compute `G · 0`
  and add it, these kernels skip the out-of-range read;
- `W == 0.0` in `dX` — this kernel skips, the gemm multiplies.

All three are the same statement: **not skipping `0 · b` is bit-identical to
skipping it unless `b` is `inf` or `NaN`.** The subtlety that makes that safe is
worth writing down, because it is a signed-zero argument and not an obvious one:
adding `±0.0` can only change an accumulator that is `-0.0`, and an accumulator
initialised to `+0.0` can never *become* `-0.0` (`+0.0 + ±0.0 = +0.0`, and a
non-zero accumulator is unchanged by `±0.0`). Both kernels, both gemms and
`col2im`'s output all start at `+0.0`. So the divergence is confined to
non-finite data — the same place [G2a] confined the forward's.

**This matters more than the forward's did**, and the gate reflects it: a
post-`ReLU` gradient is *full* of exact zeros, so the zero paths here are the
common case rather than an edge, and bit-identity is asserted on gradients that
have been through a `relu`.

#### Measured: the loop order again, and two orders that were both regressions

| at the [G2] shape, 1.21 GFLOP | 1 thread | 12 threads |
|---|---|---|
| `dW` composed (`Gᵀ·cols`) | 340 ms | 316 ms (3.8 GF/s) |
| `dW` direct | **178 ms (1.91×)** | **28 ms (43.1 GF/s, 11.3×)** |
| `dX` composed (`col2im(G·Wmat)`) | 364 ms | 219 ms (5.5 GF/s) |
| `dX` direct | **178 ms (2.04×)** | **34 ms (35.5 GF/s, 6.4×)** |
| both, composed sharing one `cols` | 678 ms | 521 ms |
| both, direct | **342 ms (2.0×)** | **62 ms (8.4×)** |

The composed `dW` **barely threads at all** — 340 ms at one thread, 316 at
twelve — and that is not a mystery: `gemmTransAT` parallelises over `i`-blocks
of its output's rows, the output is `[Cout, Cin·KH·KW]`, and `Cout` is 32, so at
`IB = 64` there is exactly one block. The weight gradient of a convolution is
the shape that kernel's partition cannot divide.

**`dW` took three loop orders to get right**, and the first two were both slower
than the path they replaced:

| `dW` inner loop | 1 thread | 12 threads |
|---|---|---|
| `ow` innermost, one accumulator | 430 ms (**0.70×**) | 59 ms |
| `KH·KW` taps innermost | 679 ms (**0.50×**) | 158 ms |
| `co` unrolled by 4, `ow` innermost | **178 ms (1.91×)** | **28 ms (11.3×)** |

The reasoning that produced each is the useful part:

1. `ow` innermost looks ideal — one accumulator, a contiguous span, no tests.
   But `a += gr[ow] * xx[ow]` is a **reduction into a scalar**, and a reduction
   cannot be vectorised *or even pipelined* without reassociating it, which is
   precisely what bit-identity forbids. It ran as one serial FMA chain.
2. So put the `KH·KW` taps innermost for nine independent chains — and it got
   **worse**. The accumulators then live in an array rather than in registers,
   so every tap became a load-modify-store to L1: nine times the accumulator
   traffic to hide a latency that was cheaper than the traffic.
3. What works is unrolling over **`co`**: four accumulators in *named scalars*,
   four independent chains interleaved in one loop body, and one load of the
   `x` row feeding all four. The chains are independent because they are
   different **outputs** — no sum is reassociated.

So [G2a]'s lesson repeats in a sharper form. There it was "the loop order is the
design, not directness". Here it is: **bit-identity does not cost performance,
but it does dictate which axis you are allowed to unroll.** Reassociation is
forbidden; interleaving independent outputs is free. Two of the three orders
above respect bit-identity equally and differ by 3.8×.

#### The routing is gone, and a training step is 2.78×

| 32→32 conv, 64×64, batch 16, 12 threads | ms/step |
|---|---|
| composed (`conv2d_im2col`) | 512 |
| direct, both gradients native | **184 (2.78×)** |

[G2a] had to route `bt.conv2d` around its own forward kernel whenever a gradient
was wanted, because the composed backward needed the `cols` a direct forward
skips — a 0.88× regression if it did not. **That branch is deleted.** `conv2d`
is now `conv2d_direct` unconditionally, `conv2d_im2col` stays reachable as the
reference the gates compare against, and the measured step is 2.78× rather than
the 1.26× the arithmetic alone predicted — because the win is traffic, not
flops.

#### Gates

`nd_tobytes` equality against the composed path — `nd_matmul` + `nd_col2im` and
`nd_matmul` + `nd_im2col` — over the same ten geometries [G2a] used (padding,
stride, dilation, 1×1, non-square kernels, `Cin ≠ Cout`), at every thread count,
plus a gradient that has been through a `relu` so the zeros are real. Then
`bt.conv2d` gradcheck against central differences, and bit-equality of
`conv2d_direct`'s gradients to `conv2d_im2col`'s, which is what lets the routing
be deleted.

### G3 — Elementwise ops run at a fraction of memory bandwidth

2,097,152 f64 elements (`[16,32,64,64]`), 8 threads:

| op | time | effective |
|---|---|---|
| `nd_add`, `nd_multiply`, `nd_maximum` | 4.25 ms each | **7.9 GB/s** |
| `nd_transpose` (a view) | 0 ms | — |
| `bt.repeat_interleave` ×2 (the upsample) | 25.1 ms | — |

7.9 GB/s, on a machine whose memory system does an order of magnitude more.
Identical timings for three different ops is itself the diagnosis: they are all
bound by the same loop, not by their arithmetic.

A generator is *mostly* these — every activation, every BatchNorm, every
upsample, every residual add.

**Threading is not the answer here, and was already known not to be.** The
changelog records `nd_add` at **0.83×** on six threads at a million elements —
slower — which is why only the ops with arithmetic to share were threaded in the
first place. Measured again here: 4.25 ms at 1 thread, 4.8 ms at 8.

That also means 7.9 GB/s is *not* a bandwidth ceiling, because more threads
would move it if it were. Something else binds the loop. The leading suspect is
the **output allocation**: every call mints a fresh 16.8 MB buffer, so the cost
includes first-touch page faults on memory that is written once and thrown away.
The existing tier-1 comment reports `out=` not helping — but it measured that at
32k elements, where the buffer fits in cache and there are no faults to pay. At
2.1M that test needs redoing before anything is designed on top of it.

**Design, in the order the evidence supports it:** measure `out=` and a reused
destination at 2.1M first; then fuse the scalar and broadcast cases so a chain
like `(x - mu) / sigma * gamma + beta` does not round-trip four full buffers
through memory; then the `f32` path, which halves the traffic for real. [G1]
showed f32 is worthless for GEMM; for a loop that is actually traffic-bound it
is the whole point. **Not** threading, which has already been measured and
refuted twice.

### G4 — A broadcast operand cost 3.4× the same-shape one

This section started out claiming something else, and the measurement refuted
it. The original text is worth stating because the correction is the finding:

> ~~`BatchNorm2d` costs 112 ms against a ~16 ms memory bound because it
> `permute`s the whole tensor twice per forward pass. This one is a
> package-level fix with no kernel work at all.~~

The permutes are real — 13.8 ms each to materialise `[16,32,64,64]` in a
transposed stride order, four per training step. So BatchNorm2d was rewritten to
reduce over axes `(0,2,3)` and broadcast `[1,C,1,1]` statistics back, with no
permute anywhere. Measured result: **112 ms → 109 ms.** A 2% win on a predicted
7×.

Which meant the diagnosis was wrong, so the next step was to time the pieces:

| op on `[16,32,64,64]` f64, 8 threads | time |
|---|---|
| `nd_add(x, 1.0)` — scalar operand | 4.8 ms |
| `nd_multiply(x, y)` — same shape | 5.3 ms |
| **`nd_subtract(x, [1,C,1,1])` — broadcast** | **18.0 ms** |
| **`nd_multiply(x, [1,C,1,1])` — broadcast** | **16.0 ms** |
| **`[65536,32] - [1,32]` — trailing broadcast** | **17.8 ms** |
| `nd_mean(x, [0,2,3])` | 7.7 ms |

**A broadcast operand does strictly less memory traffic and took 3.4× as long.**
And it was not a stride-pattern accident: broadcasting on the innermost axis and
on the outermost cost the same, so it was the walk itself.

That accounts for BatchNorm2d almost exactly — four broadcast ops at ~18 ms
each, in both the old implementation and the new one. The permutes were a 29 ms
side-show in front of a 72 ms main event.

**Cause.** `applyBinary` in `ndarray_ufunc.hpp` has tier 0 (same shape,
contiguous, vectorized) and tier 1 (one operand a single value, vectorized).
Anything else fell to tier 2, a per-element odometer that calls a lambda and a
dtype-dispatched `load`/`store` for every element. A broadcast *vector* matched
neither fast tier.

This is the tier-1 story one rank up, and the code says so: tier 1 exists
because scalar operands were found to be 4.5× slower than same-shape ones for
*less* traffic. The same reasoning was never extended to a broadcast vector.

**Fix — tier 1b.** After coalescing, the innermost run of a broadcast operation
is always one of three shapes, and each is already a solved problem:

| | innermost strides | per-run kernel |
|---|---|---|
| mode 0 | both operands contiguous (`[N,C]` op `[1,C]`) | `tier0` |
| mode 1 | right operand stride 0 — one value over the run | `tier1` |
| mode 2 | left operand stride 0 | `tier1r` |

So tier 1b changes only the *walk*: it hands each innermost run to the identical
vectorized kernel tier 0 and tier 1 already use, on the same values in the same
order. Results are bit-for-bit what tier 2 produced, which [E15]/N25 require.

| | before | after |
|---|---|---|
| `x - [1,C,1,1]`, 2.1M f64 | 18.0 ms | **4.9 ms** |

**3.7× — and now faster than the same-shape case** (4.9 against 5.9 ms), which
is the right answer: it reads 16.8 MB plus 32 elements instead of 33.6 MB.

**Why this is the item that mattered most.** Broadcasting against a per-channel
vector is not a corner case — it is every normalisation layer, every bias add,
every conditioning and scaling operation in a generator or discriminator. It was
sitting under all of them.

**On the rewritten `BatchNorm2d`:** it is kept, now that broadcast is fast, for
the 29 ms of pure copying it removes — but the honest record is that it was
written to fix something it did not fix, and it earned its place only after the
real cause was found. It keeps the child `BatchNorm1d` registered so that every
serialized parameter name (`bn.gamma`, `bn.running_mean`, …) is unchanged and
checkpoints written before it still load.

**The gate was broken, and the fix is why we know.** Tier 1b's tests passed —
73 green — and then the kernel was deliberately broken five ways, as every
phase of this project requires. **Four of the five mutations passed**, including
one that swapped the operands of `a - b`. The fault was not in the kernel: it
was that `same()`, the helper whose only job is bit-for-bit comparison, wrote

```bantu
ok(nd_all(nd_logical_or($eq, $bothnan, null), null, null), $name);
```

and `nd_all` returns a **0-d ndarray handle**, which is always truthy. Every
`same()` assertion in `numba_fastpath_test.b` and `numba_splat_test.b` — the two
files that exist to prove fast paths agree bit for bit — had been unable to
fail, along with three more sites in the f32 tests.

Repairing it exposed three assertions that had been wrong for as long as they
had existed: they called `nd_random_normal(...)` **twice**, once on each side,
so they compared products of *different* random matrices. With the comparison
real, M1 is caught by exactly the two assertions written for it. Recorded as
numba [N41].

This is the second time in this document that the thing being measured was
fine and the instrument was not. It is worth stating as a working rule: **a new
fast path is not verified until a deliberately broken version of it fails the
suite**, and that check tests the suite as much as the kernel.

**A latent bug found on the way.** `bt.mean($x, [0,2,3], true)` — the reduction
BatchNorm2d, GroupNorm and InstanceNorm2d all need — computed the right forward
value and then raised inside `nd_reshape` on the backward pass. `nd_mean` had
always accepted a list of axes; btorch's `_meanBackward`/`_sumBackward` assumed a
scalar, comparing an axis index against a list (never true) and indexing
`$shape[$axis]` with one. Multi-axis reductions were unusable with autograd.
Fixed with one axis-normalisation helper shared by `sum` and `mean`, which also
made negative axes correct; gradchecked across list, scalar, negative and null
axes.

---

## 4. The package plan

With §2 established, the surface can be designed on correctness and ergonomics
alone. Nothing below needs to be native.

### G5 — A new package, `sauti`, for audio I/O and features

`sauti` (Swahili, *sound/voice*) is to audio what `pillow` is to images: it owns
decoding, encoding and the feature frontend. It depends on numba alone.

| module | contains |
|---|---|
| `sauti/wav.b` | RIFF read/write, 8/16/24/32-bit PCM and float, mono and multichannel |
| `sauti/feature.b` | framing, windows, STFT (matmul basis now, `nd_rfft` when it lands), mel filterbanks, log-mel, MFCC, deltas |
| `sauti/transform.b` | resample, trim, normalise, pre-emphasis, SpecAugment |
| `sauti/griffinlim.b` | spectrogram → waveform, so a generative model is *audible* without a neural vocoder |

**Why not inside `bsci.signal`** ([E4] put spectrograms there): a spectrogram is
a signal-processing operation, but *decoding a WAV file* is not, and a voice
model needs both. Forcing audio I/O into a scipy-class package means a user who
wants to read a file imports an optimiser. `sauti` owns the format; `bsci.signal`
keeps the general filter/convolve/resample theory, and may call into `sauti` or
duplicate twenty lines rather than invert the layering.

**Why not inside `pillow`:** it is an imaging package. Sharing nothing but the
word "codec" is not a reason to share a package.

**Griffin–Lim earns its place as a correctness tool, not a feature.** Without it
the only way to check an audio generator is to look at a spectrogram, which is
exactly how people ship models that score well and sound wrong.

### G6 — Generative pieces go into `btorch`, split by what they are

[E2] (not one mega-package) and the existing btorch layout both apply.

| file | contains | why there |
|---|---|---|
| `btorch/nn.b` (grow) | `ConvTranspose2d`, `Upsample`, grouped/depthwise conv, `InstanceNorm2d`, `GroupNorm`, `PixelShuffle`, `AdaptiveAvgPool2d` | they are `nn.Module`s over existing primitives; torch ships them in core |
| `btorch/gan.b` (new) | the four adversarial objectives — non-saturating BCE, hinge, least-squares, WGAN — plus `gradient_penalty`, R1, spectral norm, EMA of generator weights | a loss is not a layer, and a GAN's correctness lives almost entirely here |
| `btorch/rnn.b` (new) | `RNN`, `GRU`, `LSTM` | already an [ecosystem] commitment; needed for audio sequence models |
| `btorch/attention.b` (new) | `MultiheadAttention`, `TransformerEncoderLayer` | same. `lugha/encoder.b` has a hand-written 4-head attention with its own backward — that is the proof it works, and the reason to write it once properly |

**`btorch/gan.b` exists as its own file because of what breaks in GANs.** The
failure modes are mode collapse, a discriminator that wins, and a generator that
diverges — all of which are properties of the *objective and its gradients*, not
of any layer. Putting the four objectives, the penalties and the EMA in one
tested file is what makes those failures diagnosable instead of mysterious.

**Spectral normalisation needs a power iteration carried across steps**, which
means state on the module and a `train()`/`eval()` distinction that already
exists for Dropout and BatchNorm. It is listed here so that requirement is
designed in, not discovered.

### G7 — The thread default stays 1, but not for the documented reason

`DECISIONS N25` and the comment at `ndarray_native.cpp:236` justify the default
of 1 like this:

> A library whose numeric results change when it is installed on a machine with
> more cores is a support nightmare.

**They do not change.** Checked byte-for-byte via `nd_tobytes` at 1, 3, 7, 8 and
12 threads, on deliberately non-round shapes — a 1,000,003-element `sum` and
`mean`, and a 997×1013×601 `matmul`:

```
threads=1   sum true  mean true  matmul true
threads=3   sum true  mean true  matmul true
threads=7   sum true  mean true  matmul true
threads=8   sum true  mean true  matmul true
threads=12  sum true  mean true  matmul true
```

Which is exactly what N25's own fixed partition promises two paragraphs earlier
— "bit-identical results at any thread count". The decision contradicts its own
design: the stated *reason* for the default is refuted by the stated *property*
of the mechanism.

The default should still be 1, for the reason that survives measurement: a
`sua` web server embedding this interpreter must not silently take 12 cores for
one request. That is an oversubscription argument, not a reproducibility one,
and it says something different about who should opt in.

**So:** correct the rationale in both places, and have the ML packages opt in
explicitly, with `nd_set_threads(1)` documented as the reproduction path it
genuinely is — not as protection against a divergence that does not occur.

---

## 5. Video — the honest answer

**Not on this compute story, and no amount of the above changes that.**

Video generation means a 3-D generator over tens of frames. The 64×64 image GAN
in §1.3 takes 3.2 s per step for 1.3M parameters. A 16-frame 64×64 model is at
least 16× the activations and in practice 30–50× the compute of its image
equivalent, at a parameter count several times larger. Applying every win in
§3 — call it 10× in aggregate, which is optimistic — still leaves a single
training run in the months.

The gap is not kernel quality. It is that this is a CPU, and video generation is
where the arithmetic stops fitting on one.

**What this document commits to instead:**

- Images at 64×64 now, 128×128 after [G2](#g2) and [G3](#g3).
- Audio generation — a GAN vocoder on mel input, or a small diffusion model —
  which is *smaller* than the image case and well inside reach.
- Nothing is designed in a way that forecloses video. Conv3d is a geometry
  change to the same im2col/GEMM path, and `[N,C,T,H,W]` is a shape, not an
  architecture. If a GPU backend ever happens, video becomes a scheduling
  question rather than a redesign.

**Rejected: designing a video API now.** An untested API for a workload that
cannot run is a liability — it would be written against guesses, and the first
real run would break it. The measurement to revisit this is a 128×128 image GAN
completing in under 6 hours. Until that holds, video is out of scope and said so.

---

## 6. Order of work

Ordered by measured payoff per unit of risk, not by what is most interesting.

| # | item | basis | kind | status |
|---|---|---|---|---|
| 1 | **tier 1b: broadcast operands** | [G4]: 18.0 → **4.9 ms**, 3.7× | kernel | **done** |
| 2 | **multi-axis `sum`/`mean` backward** | [G4]: it raised; GroupNorm/InstanceNorm need it | package | **done** |
| 3 | **`BatchNorm2d` without the permutes** | [G4]: 29 ms of copying removed | package | **done** |
| 4 | ML packages opt into threads; correct N25's rationale | [G1]: 5.3× on GEMM | package + docs | **done** — `bt.use_all_cores()`, and N25's reason was wrong ([G7]) |
| 5a | **`nd_conv2d`, the direct forward** | [G2]: 6.2 against 31.6 GFLOP/s, 151 MB of avoidable traffic | kernel | **done** — 5.5 → **27.5 GFLOP/s**, 4.95× on the kernel and 4.6× on a no-gradient forward, **bit-identical** to `im2col`+GEMM. The first loop order was 3.7× *slower*; `conv2d` routes until 5b lands ([G2a]) |
| 5b | the two **backward** convolutions | [G2a]: without them a training step cannot drop `cols`, so it regressed 0.88× and the forward kernel is routed around | kernel | **done** — `nd_conv2d_dw` **11.3×** and `nd_conv2d_dx` **6.4×** at 12 threads, both **bit-identical** to the composition; the routing is deleted and a training step is **2.78×** (512 → 184 ms). `dW` needed three loop orders, two of which were regressions ([G2b]) |
| 6 | threaded + fused elementwise loop, f32 path | [G3]: 7.9 GB/s against an order of magnitude more | kernel | |
| 7 | `sauti` — wav, feature, transform, griffinlim | [G5]; the frontend already runs at 98× realtime | package | |
| 8 | `btorch/nn.b` growth, then `btorch/gan.b` | [G6] | package | |
| 9 | `btorch/rnn.b`, `btorch/attention.b` | [G6] | package | |
| 10 | `nd_rfft` / `nd_irfft` | [E4]; *not* a blocker — see §1.1 | kernel | |

Items 5 and 6 are where the remaining order of magnitude is, and both are
bounded, testable kernel work rather than architecture.

**Every item ships with its measurement.** The numbers in this document were
produced by benchmarks in the session that wrote it, several of which refuted
what the plan assumed — that the interpreter was the bottleneck (§2), that f32
would help GEMM ([G1]), that threading would help a convnet ([G2]), and that
thread count perturbs results ([G7]). The next eight items get the same
treatment, and this document gets corrected when they do — [G4] is the first
entry that was, and it was corrected by measurement within hours of being
written.
