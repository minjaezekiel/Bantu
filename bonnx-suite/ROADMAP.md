# bonnx — Roadmap

ONNX model import for Bantu. Train on a GPU in PyTorch; deploy with one static
Bantu binary at the edge.

Design: [`../docs/bonnx-architecture.md`](../docs/bonnx-architecture.md).
Decisions: [`DECISIONS.md`](DECISIONS.md). Ecosystem context:
[`../docs/ecosystem-architecture.md`](../docs/ecosystem-architecture.md)
(stage 4).

**Prerequisites:** ecosystem stage 1 item **D2** (`f32`). ONNX models are
almost universally f32; loading them into f64 doubles resident memory and makes
every intermediate differ in the last bits from what the exporting framework
computed, which is exactly what differential testing needs to match.

**Gates:** the usual six tiers, with tier 2 being **differential against
`onnxruntime`** — the only way to know an import is right.

| tier | proves | form |
|---|---|---|
| 1. feature | each operator and the loader do what they claim | `tests/bonnx_*_test.b` |
| 2. **differential** | agreement with `onnxruntime` to 1e-5 in f32 | committed `.btsd` fixtures, generated offline |
| 3. **refusal** | an unsupported operator fails **by name**, at load time | every unsupported op asserted to raise |
| 4. stress | a 100 MB model; 1,000-node graphs; adversarial protobuf | malformed input raises, never crashes |
| 5. regression | nothing else broke | the whole suite |
| 6. sanitizers | ASan + UBSan over the full bonnx suite | — |

---

## Phase O0 — Tracking docs
- [x] `docs/bonnx-architecture.md`
- [x] `bonnx-suite/ROADMAP.md`, `DECISIONS.md`

## Phase O1 — The protobuf wire reader

| Item | How | Test | Status |
|---|---|---|---|
| varint, tag, wire types 0/1/2/5 | pure Bantu over `nd_frombytes` | round-trip against hand-encoded bytes; 10-byte varints; truncation raises | [ ] |
| **skip unknown fields by wire type** | never by guess | a message with injected unknown fields of every wire type parses identically | [ ] |
| weight payloads | read via `nd_frombytes` out of the length-delimited region, **one call per tensor** | a 10M-parameter tensor loads in one call | [ ] |
| **profile on a 100 MB model** | decides whether a `pb_` native family is needed ([O1] in DECISIONS) | the measurement recorded whatever it says | [ ] |

Skipping unknown fields correctly is what gives this reader a lifespan: ONNX
gains fields with every opset, and a reader that errors on an unrecognised
field number breaks on next year's exports.

## Phase O2 — The schema subset
`ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto` —
hand-written, not generated. Initializer binding, input/output naming,
`value_info` shapes.

## Phase O3 — Operators: the MLP set
`Gemm` `MatMul` `Add` `Mul` `Relu` `Sigmoid` `Tanh` `Softmax` `LogSoftmax`
`Flatten` `Reshape` `Transpose` `Identity` `Constant`.

Each table entry supplies **both** `infer` (shape) and `run`. Per-operator
differential fixtures, because a whole-model mismatch is nearly undiagnosable
while a per-operator one names the culprit.

## Phase O4 — Operators: the CNN set
`Conv` `MaxPool` `AveragePool` `GlobalAveragePool` `BatchNormalization` `Pad`
`Concat` `Dropout` `Clip` `LeakyRelu` `Gelu` `Erf`.

`Conv` maps to `bt.conv2d`, which is im2col composed with matmul ([B18]) — so
**no new gradient anywhere in this package.** Depthwise/grouped convolution is
forced into btorch here by the MobileNetV2 gate.

## Phase O5 — Operators: shape and reduction
`Shape` `Slice` `Gather` `Squeeze` `Unsqueeze` `Split` `ReduceMean` `ReduceSum`
`ReduceMax` `ArgMax` `Cast` `Where` `Expand`.

Scope fixed by **surveying ten exported torchvision models first**, rather than
by guessing which operators matter.

## Phase O6 — The graph executor
Topological order, shape inference at load, initializer binding, intermediate
lifetime (free a tensor once its last consumer has run — otherwise a 50-layer
network holds every activation).

Because btorch's operations are differentiable, **an interpreted graph is
already trainable**; gradients flow with no extra work.

## Phase O7 — `to_module` (opt-in, allowed to fail)
Pattern-matches recognised sequences into a real `nn.Sequential`, returning
`null` where it cannot. For fine-tuning and for inspecting an imported model
with btorch's own tools. The interpreter (O6) is the path that must always
work.

## Phase O8 — Export — **unscheduled**
Import is the asymmetric win. Export matters once models are trained here at
scale.

---

## The accuracy gate

Not "it loads":

> **A ResNet-18 exported from PyTorch, imported by `bonnx`, classifies a fixed
> image set identically to `onnxruntime` — same argmax on every image, logits
> agreeing to 1e-4.** Plus MobileNetV2, for depthwise convolution.

A model that loads and produces plausible-looking but wrong logits is the
failure mode this package must not have, and only a reference comparison
catches it.

---

## Where to resume
**O0 done; O1 next, and now unblocked.** ~~Blocked on stage 1 item D2 (`f32`).~~

That sentence was stale, and when it was checked (2026-12-16) a narrower, real
blocker was found behind it — and fixed, in the same pass.

f32 shipped long ago with D4's GEMM half: `nd(.., "f32")` is a real dtype,
`nd_matmul` preserves it with an f64 accumulator, and btorch trains in it on half
the memory. So O1 was never gated on the dtype existing. What *was* missing is
the **byte reader**, which is exactly what O1 is built on: `nd_frombytes(buf,
"f32")` read 4-byte floats correctly and then materialised them as **f64**,
because `parseElem` in `ndarray_native.cpp` mapped `"f32"` to `DType::F64`.

That mattered here more than anywhere, because O1's own gate is *"a 10M-parameter
tensor loads in one call"* and ONNX stores weights as f32. That tensor arrived as
**80 MB in 148 ms** and needed an `nd_astype` to become the 40 MB it should have
been — the whole memory argument for f32, undone at the only door a model comes
through.

**Fixed in numba, not here** (`numba-suite/DECISIONS.md` N47): `parseElem` now
targets `DType::F32` and `nd_frombytes` has a float32 fill path that writes
straight into the float buffer. The same tensor now arrives as **40 MB in 47 ms**.
No value changed — the test reads the same payload both ways and compares
`nd_tobytes` output byte for byte — and i32 still widens to i64, which it must,
numba having no i32 dtype.

**So when writing O1:** read weight payloads with `nd_frombytes(buf, "f32",
shape)` and keep them f32. Do **not** copy
`btorch/datasets.b`'s `nd_astype(nd_frombytes(...), "f64")` pattern, which exists
for u8 image bytes and has its own reason; and `btorch/serialize.b`'s
`if (nd_dtype($arr) != $dt) { nd_astype(...) }` guard is now a no-op for f32 —
there is nothing left to correct for.
