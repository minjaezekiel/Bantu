# Stage 4 — `bonnx`: ONNX model import

Phases **O0–O8** in [`../bonnx-suite/ROADMAP.md`](../bonnx-suite/ROADMAP.md).
Context: [`ecosystem-architecture.md`](ecosystem-architecture.md).

**The strategic case.** Train on a GPU in PyTorch or TensorFlow; deploy with
one static Bantu binary at the edge. This package buys access to the world's
existing models without competing on training throughput — a race this stack
cannot win and should not enter. It is the highest-leverage single package on
the roadmap for that reason, not because importing a file format is
interesting.

---

## 1. Hard dependency on stage 1's f32

**ONNX models are almost universally f32.** Loading them into f64 works — it
widens exactly, since every f32 is representable as an f64 — but it doubles
memory on the one thing that is already large (a 100 MB model becomes 200 MB
resident) and makes every intermediate result differ in the last bits from what
the exporting framework computed.

With f32 (D2), weights load byte-for-byte and activations match the reference
framework to f32 precision, which is what differential testing against
`onnxruntime` requires. This is the concrete reason stage 1 precedes stage 4
rather than the other way round.

f64 loading stays available as a fallback and is useful for one thing:
diagnosing whether a disagreement with the reference is a precision artefact or
a real bug.

---

## 2. Reading the file

### 2.1 A minimal protobuf reader, in Bantu

ONNX is protobuf. Decision [E9]: **no general protobuf package.** ONNX has a
fixed schema, and a general protobuf library is a year of work for a feature
nobody asked for.

The wire format needs exactly four things:

| piece | what |
|---|---|
| varint | base-128, little-endian groups, continuation bit |
| tag | `(field_number << 3) \| wire_type` |
| wire types | `0` varint, `1` 64-bit, `2` length-delimited, `5` 32-bit |
| skip | unknown fields must be skipped by wire type, never by guess |

Skipping unknown fields correctly is the part that matters for longevity: ONNX
gains fields with every opset, and a reader that errors on an unrecognised
field number breaks on next year's exports. A reader that skips them keeps
working.

Weight payloads are read with `nd_frombytes` directly out of the
length-delimited region — no element-by-element decode, which would be
1.78 µs per weight.

### 2.2 Whether the reader must be native — **settled 2026-12-27: no**

It was open, to be settled by measurement rather than suspicion ([E9]). It has
been. `bonnx/wire.b` is Bantu, `tests/bonnx_wire_stress.b` profiles it, and a
100 MB model — 160 tensors, 2,000 nodes, 12,802 fields — parses and loads every
weight in **493 ms**. That is not a bottleneck, so there is no `pb_` family.

**The structural argument above was wrong, and the wrongness is the useful
part.** It predicted that the per-field Bantu work would be trivial next to the
blobs. The split is 450 ms of header work against 43 ms of weights: the field
work is ~91 % of the load, the exact inverse. Reading 100 MB through
`nd_frombytes` is nearly free; walking 12,802 fields in an interpreted language
is not. The decision stands on "half a second is fast enough", not on the
reason given for expecting it. Decision [O6] records both.

The reason to resist the instinct was that btorch's phase 9 found **two of
three performance suspects wrong**. This is the third.

What the profile *did* reward was ordinary optimisation inside the module: the
first version cost 110 µs a field, almost all of it interpreted calls —
`tag` → `varint` → `varint_parts` → `u8` per byte, with a dict built for every
varint however short. One-byte fast paths (values under 128 are the large
majority in a protobuf file) and inline byte reads brought it to 35 µs. **3×,
with nothing native.**

### 2.2.1 What this phase was actually blocked on

Neither f32 nor the schema. **A Bantu string was deep-copied on every read**,
so a reader holding a model file was quadratic in the model: one byte out of a
16 MB buffer cost 4.6 ms, and out of a 100 MB model ~29 ms. A reader written
and profiled before that was found would have "proved" that protobuf needs a
native family, and the measurement would have been honest and the conclusion
wrong — the language was at fault, not the loop. Fixed in the same pass;
`interpreter-performance.md` §8 has it.

It is worth naming the general hazard, because this package is full of
opportunities for it: **a measurement taken on a broken substrate justifies the
wrong fix, and justifies it convincingly.**

### 2.3 The schema subset

Only what is needed, hand-written rather than generated:

```
ModelProto      -> opset_import, graph
GraphProto      -> node[], initializer[], input[], output[], value_info[]
NodeProto       -> op_type, name, input[], output[], attribute[]
AttributeProto  -> name, type, i/f/s/ints/floats/t
TensorProto     -> dims[], data_type, raw_data | float_data | int64_data
```

---

## 3. Execution: interpret the graph, do not rebuild a Module

The central design decision, and the non-obvious one.

| approach | verdict |
|---|---|
| **(a) interpret the graph** — hold nodes and initializers, execute in topological order over btorch tensors | **chosen as the primary path** |
| (b) reconstruct an `nn.Module` tree — map `Conv` → `nn.Conv2d`, etc. | opt-in, pattern-matched, secondary |

**(a) is strictly more general.** ONNX graphs are not layer trees; exporters
fuse, split and reorder, so a `Conv` followed by `BatchNormalization` may
arrive as either two nodes or one folded `Conv`. A reconstruction that only
handles graphs resembling btorch layers fails on most real exports, and fails
*by not recognising a pattern* — which is hard to report usefully.

Interpreting the graph needs only that each operator maps to btorch tensor
operations. Since those operations are differentiable, **an interpreted graph is
already trainable**: gradients flow through it without any extra work. That
removes most of (b)'s advantage.

**(b) survives as `bonnx.to_module($model)`**, which pattern-matches recognised
sequences and returns a real `nn.Sequential` where it can, `null` where it
cannot. Useful for fine-tuning with standard optimisers and for inspecting an
imported model with btorch's own tools. It is allowed to fail; the interpreter
is not.

### 3.1 Shape inference

Needed before execution, because `Reshape(-1, ...)` and `Gemm`'s transpose
flags cannot be resolved without it, and because a shape error should be
reported at load time against a node name rather than mid-inference as an
array error. Implemented per operator alongside the operator itself — each
entry in the operator table supplies both `infer` and `run`.

---

## 4. Operator coverage, and refusing honestly

ONNX has roughly 190 operators. Covering all of them is not a goal and
pretending to would be worse than not trying.

| tier | operators | phase |
|---|---|---|
| **MLP** | `Gemm` `MatMul` `Add` `Mul` `Relu` `Sigmoid` `Tanh` `Softmax` `LogSoftmax` `Flatten` `Reshape` `Transpose` `Identity` `Constant` | O3 |
| **CNN** | `Conv` `MaxPool` `AveragePool` `GlobalAveragePool` `BatchNormalization` `Pad` `Concat` `Dropout` `Clip` `LeakyRelu` `Gelu` `Erf` | O4 |
| **shape/reduce** | `Shape` `Slice` `Gather` `Squeeze` `Unsqueeze` `Split` `ReduceMean` `ReduceSum` `ReduceMax` `ArgMax` `Cast` `Where` `Expand` | O5 |
| **sequence** | `LSTM` `GRU` `RNN` `Attention` `LayerNormalization` | after stage 5 |

**An unsupported operator must fail by name, at load time, with the node name
and the opset version.** Never a silent wrong answer, never a late failure. The
error also lists how many nodes of that type the graph contains, because "this
model needs `Resize`, 14 times" is actionable and "unsupported operator" is not.

Every btorch operation these map onto already exists — `Conv` becomes
`bt.conv2d`, which is im2col composed with matmul (B18), so there is no new
gradient anywhere in this package.

---

## 5. Differential testing against `onnxruntime`

The only way to know an import is right. The method is pillow's, already proven
in this project: **generate reference values with the reference implementation
offline, embed them in the test, and never make the test depend on having the
reference installed.**

| # | step |
|---|---|
| 1 | a Python script (dev-only, in `tools/`) exports small models from PyTorch to ONNX |
| 2 | it runs them under `onnxruntime` on fixed seeded inputs |
| 3 | it writes inputs and outputs to a `.btsd` fixture, SHA-256 verified |
| 4 | `tests/bonnx_differential_test.b` loads the fixture, runs the model under `bonnx`, and asserts agreement to **1e-5** in f32 |
| 5 | the fixture is committed; the Python script is not a build dependency |

Per-operator fixtures as well as whole-model ones: a whole-model match is
reassuring but a mismatch in it is nearly undiagnosable, while a per-operator
fixture names the culprit.

### 5.1 The accuracy gate

The gate is not "it loads". It is:

**A ResNet-18 exported from PyTorch, imported by `bonnx`, classifies a fixed
set of images identically to `onnxruntime` — same argmax on every image, logits
agreeing to 1e-4.** Plus a MobileNetV2 for depthwise convolution, which is
also what forces grouped convolution into btorch.

A model that loads and produces plausible-looking but wrong logits is the
failure mode this package must not have, and only a reference comparison
catches it.

---

## 6. What is out

| item | why |
|---|---|
| **ONNX export** | import is the asymmetric win; export matters once models are trained here at scale. Deferred to O8, unscheduled |
| training-mode graphs (`TrainingInfoProto`) | effectively unused in practice |
| quantized ONNX (`QLinearConv`) | revisit after stage 6's `q8_` lands — then it is cheap |
| control flow (`If`, `Loop`, `Scan`) | rare outside sequence models; needs subgraph execution |
| custom operators / domains | out of scope |
| opset < 7 | pre-2017; not worth the branches |

---

## 7. Open items

| # | item | settled by |
|---|---|---|
| 1 | ~~does the protobuf reader need `pb_`?~~ | **settled 2026-12-27: no.** 100 MB in 493 ms; §2.2 and [O6]. The prediction behind the question was inverted — the field work is ~91 % of the load, not the blobs |
| 2 | how much of a real export does the O3+O4 set cover? | survey ten exported torchvision models before committing to O5's list |
| 3 | does `to_module` pattern matching pay for itself? | if fine-tuning an imported model is a real request; otherwise drop it |
| 4 | external-data models (weights in a sidecar file) | common above 2 GB; needs a path-resolution and sandboxing decision |
