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

## Phase O1 — The protobuf wire reader ✅

`bonnx/wire.b`, 2026-12-27. Tests: `tests/bonnx_wire_test.b` (87 assertions)
and `tests/bonnx_wire_stress.b` (20, including the two measurements).

| Item | How | Test | Status |
|---|---|---|---|
| varint, tag, wire types 0/1/2/5 | pure Bantu over `nd_frombytes` | round-trip against hand-encoded bytes; 10-byte varints; truncation raises | ✅ |
| **skip unknown fields by wire type** | never by guess | a message with injected unknown fields of every wire type parses identically | ✅ |
| weight payloads | read via `nd_frombytes` out of the length-delimited region, **one call per tensor** | a 10M-parameter tensor loads in one call | ✅ |
| **profile on a 100 MB model** | decides whether a `pb_` native family is needed ([O1] in DECISIONS) | the measurement recorded whatever it says | ✅ |

Skipping unknown fields correctly is what gives this reader a lifespan: ONNX
gains fields with every opset, and a reader that errors on an unrecognised
field number breaks on next year's exports.

**What it does beyond the table.** A 64-bit varint does not fit in a Bantu
number, so the decoder accumulates into two 32-bit halves — which are exact —
and refuses rather than rounds when the value needs more than 53 bits. A
negative `int64` arrives as a ten-byte varint and its two's complement is
undone in those halves, so `-1` reads back as `-1`. `skip()` steps over an
unknown varint **without decoding it**, because refusing to skip a field we are
not reading, on the grounds that we could not have represented its value, is
exactly the breakage unknown-field skipping exists to prevent. A region is a
sub-cursor that shares the buffer and narrows its own end, so a malformed
length is contained rather than trusted, and entering a nested message costs
nothing.

**The two measurements** (`tests/bonnx_wire_stress.b`, i7-9750H):

| | |
|---|---|
| 10M-parameter tensor, parsed and loaded | **46 ms**, 870 MB/s, 40 MB resident as f32 |
| 100 MB model, 160 tensors + 2,000 nodes, 12,802 fields | **493 ms** — 450 ms of header work, 43 ms of weights |
| per field, visited and skipped | 35 µs |

**`pb_` is not needed** — see [O6] — but the structural argument that predicted
it would not be is wrong, and that is the more useful half of the result.

### What O1 was really blocked on
Not `f32`, and not the schema. **A Bantu string was deep-copied on every read**,
so a reader holding a model file was quadratic in the model: one byte out of a
16 MB buffer cost 4.6 ms, and out of a 100 MB model ~29 ms. Writing this module
first and profiling it would have "proved" that protobuf needs a native family,
and the conclusion would have been wrong — the language was at fault, not the
loop. Fixed in the same pass: `interpreter-performance.md` §8.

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

**O0 and O1 done; O2 next.** The wire reader is in `bonnx/wire.b` and knows
nothing about ONNX — no field numbers, no message names. O2 is where the schema
arrives, hand-written against that reader.

### Writing O2
`ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto`, with
the field numbers the format fixes:

```
ModelProto       ir_version 1  producer_name 2  opset_import 8  graph 7
GraphProto       node 1  name 2  initializer 5  input 11  output 12  value_info 13
NodeProto        input 1  output 2  name 3  op_type 4  attribute 5  domain 7
AttributeProto   name 1  f 2  i 3  s 4  t 5  type 20  floats 7  ints 8  strings 9
TensorProto      dims 1  data_type 2  name 8  raw_data 9  float_data 4  int64_data 7
```

Three things the reader already decided, which O2 should not relitigate:

* **Unknown fields are skipped, not refused.** Every message loop ends in
  `else { wire.skip($c, $t.wire); }`. A schema reader that raises on a field
  number it does not know breaks on next year's opset, and the test that pins
  this is already written.
* **Keep weights at f32.** `wire.array($region, "f32", $dims)` is the one call
  per tensor; do **not** copy `btorch/datasets.b`'s
  `nd_astype(nd_frombytes(...), "f64")` pattern, which exists for u8 image
  bytes and has its own reason. `nd_frombytes` returns f32 as f32 since
  2026-12-17 (numba `DECISIONS` N47), so there is nothing left to correct for.
* **`TensorProto.dims` is `int64`,** which means `wire.packed_varints` when it
  arrives packed and `wire.varint_i64` when it does not. Both forms are legal
  and exporters emit both.

`TensorProto` also carries the typed arrays (`float_data`, `int64_data`) as an
alternative to `raw_data`; PyTorch's exporter writes `raw_data`, but ONNX files
produced by other tools do use the typed form, and a packed `float_data` is a
length-delimited region of fixed32s — which is `wire.array(..., "f32", ...)`
again, not a loop.

A per-message test file per phase, as O1 has, rather than one `bonnx_test.b`:
the suites stay readable and a failure names the message.
