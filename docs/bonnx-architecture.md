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

### 2.3 The schema subset — **written and measured 2026-12-27**

Only what is needed, hand-written rather than generated, in `bonnx/schema.b`
against `wire.b`:

```
ModelProto      -> ir_version, producer_*, opset_import, graph
GraphProto      -> node[], initializer[], input[], output[], value_info[]
NodeProto       -> op_type, name, domain, input[], output[], attribute[]
AttributeProto  -> name, type, f/i/s/t/g/floats/ints/strings/tensors/graphs
TensorProto     -> dims[], data_type, raw_data | float_data | int64_data | ...
ValueInfoProto  -> name, type -> tensor_type -> elem_type, shape
```

#### 2.3.1 What a parsed model is

Plain dicts and lists, no class tree. A `ModelProto` becomes:

```
{ir_version, producer_name, producer_version, domain, model_version,
 doc_string, opset {domain -> version}, opset_import [{domain, version}],
 graph}
```

Dicts because they are reference values, so handing a sub-message to the next
level down costs a pointer; and because a dict prints, which means a failing
test shows the parse rather than a handle.

**Lists are value values, and that is a trap this package has to know about.**
`$nodes = $model.graph.node;` copies the list — 2,000 elements for a real
graph. The elements are dict handles, so it is 2,000 refcount bumps and not
2,000 deep copies, but it is not free and the executor should index
`$model.graph.node[$i]` rather than bind the list in a loop.

#### 2.3.2 Initializers are a dict, and `graph.input` is partitioned

Every consumer of an initializer looks it up **by the name a node's input
refers to**, so the natural form is `{name -> tensor}`, not a list that O6
would index linearly 2,000 times.

The partition is the part that is easy to get wrong. Through IR version 3 an
initializer was **also required to appear in `graph.input`**; from IR version 4
it must not. Both kinds of file exist in the wild, and a loader that reports
`graph.input` verbatim tells the caller to feed it 160 weight tensors. So:

| field | means |
|---|---|
| `graph.input` | what the caller must actually feed — entries shadowed by an initializer removed |
| `graph.input_all` | exactly what the file listed, in order |

Neither is derivable from the other after the fact, and the useful one gets
the short name.

A **duplicate initializer name raises.** A dict would otherwise silently keep
the last one, and "the model loaded but one layer has another layer's weights"
is the worst class of bug this package can ship.

#### 2.3.3 `AttributeProto.type` is advisory; presence decides

ONNX says an attribute carries its type in field 20. Real exporters have
shipped files where it is absent, and `type == UNDEFINED` is also what a
reader sees for a field it skipped. A reader that switches on `type` reads
nothing from those files and reports an empty attribute rather than an error.

So **which value field arrived decides**, and the declared `type` is kept
alongside for diagnostics and cross-checked only when both are present. An
attribute parses to `{name, kind, value, type}` where `kind` is the field that
was actually there (`"f"`, `"i"`, `"s"`, `"t"`, `"g"`, `"floats"`, `"ints"`,
`"strings"`, `"tensors"`, `"graphs"`).

Two value fields in one attribute raises: that is a corrupt file, not an
opset this reader has not seen.

#### 2.3.4 Every storage form of a tensor, including the ones PyTorch never writes

A `TensorProto` holds its payload in `raw_data` **or** in one of the typed
repeated fields. PyTorch's exporter writes `raw_data`; TensorFlow's converter,
`onnx.helper.make_tensor` with `raw=False`, and every hand-built test model
write the typed form. Supporting only `raw_data` would pass every fixture this
project generates from PyTorch and fail on half of what users bring.

| storage | field | read as |
|---|---|---|
| `raw_data` | 9 | `wire.array(region, elem, dims)` — one call, no Bantu per element |
| `float_data` | 4 | packed fixed32 region, which is the same `wire.array` call |
| `double_data` | 10 | packed fixed64 region, likewise |
| `int32_data` | 5 | packed varint |
| `int64_data` | 7 | packed varint |
| `uint64_data` | 11 | packed varint |
| `string_data` | 6 | a list of byte strings; not an array |

**Packed is a hint, not a guarantee.** `[packed = true]` tells an *encoder*
what to prefer; a conforming encoder may emit the unpacked form, where each
element is its own tag-and-value. So each typed field is read by wire type:
wire type 2 is the packed region, and the scalar wire type appends one
element. Costing nothing, this is the difference between reading a file and
reading the files one toolchain happens to produce.

#### 2.3.5 `data_type` maps to a numba element name, and refuses by name where it cannot

```
1 FLOAT -> f32le    6 INT32  -> i32le    11 DOUBLE -> f64le
2 UINT8 -> u8       7 INT64  -> i64le    12 UINT32 -> u32le
3 INT8  -> i8       9 BOOL   -> u8       13 UINT64 -> u64le
4 UINT16-> u16le
5 INT16 -> i16le
```

`FLOAT16` (10), `BFLOAT16` (16), `COMPLEX64/128` (14/15) and the float8 types
**raise at load time, naming the type**, because numba has no dtype that holds
them and a silent widen would change what the exporting framework computed —
the whole reason stage 1 added `f32` ([D2]). Half-precision models are common
enough that the message says so explicitly rather than "unsupported data_type
10".

`STRING` (8) parses to a list of byte strings, not an array; it appears in
metadata-ish initializers and in `Constant` attributes, never as a weight.

Integer types widen to numba's `i64` and `BOOL` to `i64` of 0 and 1, because
those are the dtypes the array library has. That is lossless; the float16 case
is not, which is why one refuses and the other does not.

#### 2.3.6 External data refuses, and says which file

A `TensorProto` with `data_location == EXTERNAL` keeps its bytes in a sidecar
file named in `external_data`; models above protobuf's 2 GB message limit are
all stored this way. Reading it means resolving a relative path out of a model
file, with the traversal question that implies, and it is not what O2 is for.

What O2 must not do is treat the empty `raw_data` as a tensor of zeros. It
raises, **naming the tensor and the file it wanted**, so the message tells the
user what to do (`onnx.load` with `load_external_data=True`, re-save). A
`segment`ed tensor raises the same way.

#### 2.3.7 Subgraphs recurse, with a depth cap

`If`, `Loop` and `Scan` carry whole `GraphProto`s in their attributes, so
graph parsing is recursive and the same function reads them. Recursion over
attacker-supplied input needs a bound: a file can nest a graph attribute as
deep as it has bytes for, and an interpreted recursion deep enough to exhaust
the C++ stack is a crash rather than an error. **Depth is capped at 32** and
exceeding it raises by name. No real model nests past 3.

#### 2.3.8 Weights load eagerly

Measured, not assumed: of a 493 ms load for a 100 MB model, **43 ms is the
weights** ([O6]). Lazy loading would hold a cursor over the file for the life
of the model, make every consumer handle a tensor that has no data yet, and
buy at most those 43 ms. Eager.

#### 2.3.9 O2 validates bytes, not meaning

Whether `op_type` exists, whether shapes agree, whether an attribute is the
one that operator wants — all of that is O3 and O6, which know the operator
table. O2's contract is "these bytes became a model, or you were told exactly
why not". Conflating the two makes both sets of messages worse: a loader that
refuses an unknown `op_type` cannot load a model to *inspect* what operators
it needs, which is the first thing anyone does with an import that failed.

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
| 4 | external-data models (weights in a sidecar file) | common above 2 GB; needs a path-resolution and sandboxing decision. **O2 refuses them by name**, naming the file it wanted and the `onnx.load(..., load_external_data=True)` round trip that removes them, so nothing is silently wrong while this is open ([O11]) |
| 5 | differential fixtures against `onnxruntime` | **blocked on a machine with the Python stack.** This one has no `onnx`, `torch` or `onnxruntime` (checked 2026-12-27), so every O1 and O2 fixture is hand-encoded from `onnx.proto3` — a better test of the reader and no test at all of agreement. O3's per-operator fixtures are the first that genuinely need it |
| 6 | float16 models | refused by name, because widening to f32 would change the bits the exporter computed ([O11]). A real `f16` dtype in numba is the only honest answer, and it is a stage-1 question, not a bonnx one |
