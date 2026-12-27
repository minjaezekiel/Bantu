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

## Phase O2 — The schema subset ✅

`bonnx/schema.b`, 2026-12-27. Tests: `tests/bonnx_schema_test.b` (156
assertions) and `tests/bonnx_schema_stress.b` (tier 4).

| Item | How | Test | Status |
|---|---|---|---|
| `ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto`, `ValueInfoProto` | hand-written against `wire.b`, field numbers as literals so they check against `onnx.proto3` by eye | every message built from hand-encoded bytes | ✅ |
| initializer binding | a dict keyed by name; a **duplicate name raises** | two initializers of one name | ✅ |
| input/output naming | `input` is what you must feed, `input_all` is the file verbatim ([O8]) | an IR≤3 graph whose input list repeats its weights | ✅ |
| `value_info` shapes | numeric, **symbolic** (`"batch_size"`) and unknown dims | all three, plus a type with no shape at all | ✅ |
| every storage form of a tensor | `raw_data`, `float_data`, `double_data`, `int32_data`, `int64_data`, `uint64_data`, `string_data` | each, **packed and unpacked, and split across two tags** | ✅ |
| refuse by name | float16, bfloat16, complex, float8, external data, segments, rank > 32 | the message is asserted, not just the raise | ✅ |
| unknown fields skipped at **every** level | inside model, graph, node, attribute and tensor | five injected fields of every wire type, parse asserted identical | ✅ |
| subgraphs | `If`/`Loop`/`Scan` recurse, **depth capped at 32** | 40 levels raise instead of exhausting the C++ stack | ✅ |

**What it does beyond the table.** Fields may arrive **in any order**, so a
tensor's payload is decoded *after* the message loop rather than inside it —
`raw_data` cannot be read without `data_type` and `dims`, and protobuf does not
promise those came first ([O9]). `AttributeProto.type` is treated as advisory
and **presence decides**, because exporters have shipped files that leave it
unset and a reader that switches on it returns an empty attribute for them
([O10]). And because protobuf has no magic number, the wrong file *usually
parses*: a PyTorch `.pt` would have been reported as "no GraphProto", so ZIP,
JSON, XML and PNG are sniffed and named ([O12]).

**Found by the stress suite, which is the point of having one:** a tensor of
rank 5,000 surfaced `nd_frombytes`' own error, which names neither the tensor
nor the file. It now refuses by name at 32.

### What O2 found underneath itself
The schema layer measured only **1.35× the bare wire walk**, which is the shape
of "the primitive is slow", not "my code is slow". The primitive was **dict
construction**: ~0.55 µs a key — more than a whole interpreted function call —
because `BantuOrderedMap` built its hash index from the first key, and because
`evalDict` ended `return Value(std::move(obj));` where the only matching
constructor took a `const&`, so **every dict literal in the language was copied
whole**. Fixed in the same pass; `interpreter-performance.md` §9 has it.

| | before | after |
|---|---:|---:|
| an eight-key dict (an ONNX node) | 10.84 µs | **1.70 µs** |
| the same, in function-calls' worth | 8.3 | **1.2** |
| the ONNX schema walk, 28,104 fields | 1,086 / 1,040 / 969 ms | **758 / 733 / 689 ms** |

**1.41× end to end**, interleaved: 1.21× from the interpreter fix and 1.21–1.25×
from bonnx's own `wire.b` fast paths and inlined `eof`. Raw-tag dispatch was
measured at a further 1.09× and **declined** — see [O13]. Second phase running
in which profiling this package produced a fix to the language.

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

**O0, O1 and O2 done; O3 next.** `bonnx/wire.b` knows the wire format,
`bonnx/schema.b` knows the field numbers, and neither knows an operator. O3 is
where operators arrive.

### What O3 inherits
A parsed model, already shaped the way an executor wants it:

```
$m.graph.node[$i].op_type                  "Gemm"
$m.graph.node[$i].input                    ["X", "W", "B"]   -- "" for an omitted optional
$m.graph.node[$i].attribute["transB"]      {name, kind, value, type}
$m.graph.initializer["fc1.weight"].data    an f32 ndarray, already the right shape
$m.graph.input                             what the caller must FEED (not the weights)
$m.graph.value_info[$i].shape              [1, 3, 224, 224] or ["batch_size", 3, 224, 224]
$m.opset[""]                               17
```

### Writing O3
`Gemm MatMul Add Mul Relu Sigmoid Tanh Softmax LogSoftmax Flatten Reshape
Transpose Identity Constant`, each table entry supplying **both** `infer`
(shape) and `run`, with per-operator differential fixtures — a whole-model
mismatch is nearly undiagnosable while a per-operator one names the culprit.

Five things O2 settled, which O3 should not relitigate:

* **An attribute's `kind` is what arrived, not what field 20 says** ([O10]). Read
  `$a.value` and check `$a.kind`; do not switch on `$a.type`, which is 0 in
  files real exporters have shipped.
* **An omitted optional input is an empty name, not a missing entry.** `Conv`
  without a bias arrives as `["X", "W", ""]`, and treating `""` as absent
  shifts every later operand. The test for it is written.
* **Weights are already f32 and already shaped.** `$t.data` is the array; there
  is no `nd_astype` to do and no reshape. Do not copy
  `btorch/datasets.b`'s `nd_astype(nd_frombytes(...), "f64")`, which exists for
  u8 image bytes and has its own reason.
* **A shape entry may be a string.** `"batch_size"` is a symbolic dimension, kept
  by name on purpose ([O8]) so that a shape error can say which one. Shape
  inference has to handle number, string and null.
* **Refusing an unknown `op_type` belongs to O3, not the loader** ([O12]). The
  loader must keep loading models whose operators it cannot run, because
  inspecting *which* operators a failed import needs is the first thing anyone
  does.

### Two things the next phase should know about the language
* **`nd_frombytes` has no offset/length pair**, so `wire.array()` copies each
  region once via `substr`. Measured and declined twice now (~20 ms of a 493 ms
  load). Revisit only if the header cost ever comes down far enough to make the
  weights the majority.
* **Lists are still copied by value on every read.** `$nodes = $m.graph.node`
  copies 2,000 handles. Index `$m.graph.node[$i]` in a loop instead of binding
  the list. It is the sibling of the string problem fixed in
  `interpreter-performance.md` §8 and is listed as open in §9.5.

### Differential testing is still blocked
Tier 2 — agreement with `onnxruntime` to 1e-5 — needs fixtures generated
offline. **This machine has no `onnx`, no `torch` and no `onnxruntime`**
(checked 2026-12-27), so every O1 and O2 fixture is hand-encoded from
`onnx.proto3` instead, which is a better test of the *reader* and no test at all
of agreement. The `.btsd` fixtures have to come from a machine that has the
Python stack, and O3's per-operator fixtures are the first ones that genuinely
need it.
