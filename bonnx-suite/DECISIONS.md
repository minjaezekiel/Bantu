# bonnx — Decisions

Ecosystem-wide decisions are `E*` in
[`../docs/ecosystem-architecture.md`](../docs/ecosystem-architecture.md);
btorch's are `B*`.

---

### O1 — No general protobuf package; a minimal reader here, native only if measured
Cites [E9]. ONNX has a fixed schema, and a general protobuf library is a year
of work for a feature nobody asked for.

The reader is written in Bantu first and profiled on a 100 MB model. A `pb_`
native family is added **only if the measurement says it is the bottleneck.**

The reason to resist the instinct: btorch's phase 9 found that **two of three
performance suspects were wrong**, and the real cost was somewhere nobody had
guessed. The structural argument here is that a 100 MB model is a few thousand
protobuf *messages* wrapping a few hundred large tensor blobs, and the blobs go
through `nd_frombytes` in one call each — so the per-field Bantu work may be
trivial. Or it may not.

---

### O2 — Interpret the graph; do not rebuild an `nn.Module`
The central design decision, and the non-obvious one.

ONNX graphs are **not layer trees.** Exporters fuse, split and reorder, so a
`Conv` followed by `BatchNormalization` may arrive as two nodes or as one
folded `Conv`. A reconstruction that only handles graphs resembling btorch
layers fails on most real exports — and fails *by not recognising a pattern*,
which is very hard to report usefully.

Interpreting needs only that each operator maps to btorch tensor operations.
Since those are differentiable, **an interpreted graph is already trainable**,
which removes most of reconstruction's advantage.

`to_module` survives as an opt-in (O7) that is *allowed* to fail. The
interpreter is not.

---

### O3 — f32 is a prerequisite, not a nice-to-have
ONNX models are almost universally f32. Loading into f64 works — every f32 is
exactly representable — but it doubles resident memory on the one thing that is
already large, and makes every intermediate differ in the last bits from the
exporting framework. Differential testing to 1e-5 against `onnxruntime` is only
meaningful in the dtype the reference computed in.

f64 loading stays available, and is useful for exactly one thing: telling
whether a disagreement is a precision artefact or a real bug.

---

### O4 — An unsupported operator fails by name, at load time
ONNX has roughly 190 operators. Covering all of them is not a goal, and
pretending to would be worse than not trying.

So the refusal is a **tier of its own** (tier 3): an unsupported operator
raises at load time with the node name, the opset version, **and how many nodes
of that type the graph contains** — because "this model needs `Resize`, 14
times" is actionable and "unsupported operator" is not.

Never a silent wrong answer. Never a late failure mid-inference.

---

### O5 — Differential fixtures are committed; Python is not a test dependency
The method already proven twice in this project (pillow's differential
references, btorch's embedded PyTorch values): a dev-only script in `tools/`
exports models, runs them under `onnxruntime`, and writes inputs and outputs to
a SHA-256-verified `.btsd` fixture. The fixture is committed; the script is not
a build dependency.

Per-**operator** fixtures as well as whole-model ones, because a whole-model
match is reassuring but a whole-model mismatch is nearly undiagnosable.

---

### O6 — No `pb_` native family: measured, and the reason is not the predicted one
Settles open item 1 of [`../docs/bonnx-architecture.md`](../docs/bonnx-architecture.md)
and the fourth row of O1.

**The measurement** (`tests/bonnx_wire_stress.b`, i7-9750H, 2026-12-27): a
100 MB model — 160 tensors of 156,250 f32 each, 2,000 nodes, 12,802 protobuf
fields — parses and loads **every** weight in **493 ms**. A 10M-parameter
tensor on its own takes 46 ms and arrives as 40 MB of f32. At half a second
for 100 MB the reader is not the bottleneck in anything `bonnx` will do, and a
native family would be a second implementation of a format this one already
reads correctly.

**But the argument in [O1] for expecting that was wrong**, and that is worth
more than the verdict. It said:

> a 100 MB model is a few thousand protobuf *messages* wrapping a few hundred
> large tensor blobs, and the blobs go through `nd_frombytes` in one call each
> — so the per-field Bantu work may be trivial.

It is not trivial. Of the 493 ms, **450 ms is header work and 43 ms is the
weights** — the per-field cost is ~91 % of the load, the exact inverse of the
prediction. Reading 100 MB of weights through `nd_frombytes` is nearly free;
walking 12,802 fields in an interpreted language is not.

So the decision stands and its justification is replaced. **`pb_` is declined
because half a second is fast enough, not because the field work is small.**
The distinction matters for whoever revisits this: if the budget ever tightens,
the lever is the per-field cost, and a `pb_` varint scanner is then the obvious
answer rather than a speculative one.

This is the second time in this project that a performance prediction was
measured and inverted — btorch's phase 9 found two of three suspects wrong —
which is the argument for [E9]'s rule rather than an exception to it.

**What was done instead, and what it bought.** The first version of the reader
cost 110 µs a field. Profiling attributed almost all of it to interpreted
*calls*: `tag` → `varint` → `varint_parts` → `u8` per byte, with a dict built
and returned for every varint however short. One-byte fast paths in `varint()`,
`tag()` and `skip()` — values under 128 are the large majority in a protobuf
file, being every tag of a field under 16 and every length under 128 — and
reading bytes inline instead of through `u8()` brought it to **35 µs**, and the
100 MB load from 1,405 ms to 450 ms. Nothing native was needed to get 3×.

**One optimisation was measured and declined.** `wire.array()` hands
`nd_frombytes` a `substr` of the region, which copies it once; an `offset` and
`length` pair on `nd_frombytes` would remove that copy. The whole weight path
is 43 ms of a 493 ms load, so the most it could buy is ~20 ms, against a change
to a builtin's signature. Not worth it today; worth revisiting if the header
cost ever comes down far enough to make the weights the majority.

---

### O7 — The cursor is a dict, and that is a language fact rather than a preference
A reader built out of small functions needs a cursor whose position survives
the call. **Bantu dicts are reference values and lists are value values**, so
`$c.pos = $c.pos + 1` inside `wire.u8($c)` is visible to the caller and the
same code over a list cursor would silently read the same byte forever.

The cursor's three fields — `buf`, `pos`, `end` — are therefore part of this
module's contract and are documented at the top of it, not hidden. A hot loop
may test `$c.pos < $c.end` directly instead of calling `wire.eof($c)`; at
~7 µs an interpreted call that is a quarter of the cost of visiting a field,
and pretending the shape is private would make the module slower for no
encapsulation anyone can use.

---

### O8 — The schema is dicts and lists, and `graph.input` is the partitioned one
A parsed model is plain dicts and lists, no class tree. Dicts because they are
**reference values**, so handing a sub-message down costs a pointer, and
because a dict prints — a failing test shows the parse rather than a handle.

The one place where the obvious shape is wrong is `graph.input`. Through IR
version 3 an initializer was *also required* to appear in `graph.input`; from
IR version 4 it must not. Both kinds of file exist, and a loader that reports
the field verbatim tells the caller to feed it 160 weight tensors. So:

| field | means |
|---|---|
| `graph.input` | what the caller must actually feed |
| `graph.input_all` | exactly what the file listed, in order |

Neither is recoverable from the other afterwards, so the useful one gets the
short name.

Initializers are a **dict keyed by name**, not a list, because every consumer
looks one up by the name a node's input gives — and a **duplicate name raises**.
A dict would otherwise keep the last one silently, and "the model loaded but
one layer has another layer's weights" is the worst bug this package could
ship. It is also the kind of bug that survives every smoke test.

---

### O9 — A tensor's payload is decoded AFTER the message loop, not inside it
`raw_data` cannot be interpreted without `data_type` and `dims`, and **protobuf
does not promise they arrived first.** Field order on the wire is the
encoder's choice; ONNX's own writers happen to emit in field order, which is
why a reader that decodes inside the loop passes every fixture this project
generates and fails on a conforming file it has simply never been handed.

So `tensor()` records *where* the bytes are — a cursor, which costs nothing —
and decodes once the loop has ended and the type is known. The test for it is
a message written in reverse field order, which is the only way to notice.

The same reasoning covers the repeated fields. `[packed = true]` tells an
*encoder* what to prefer, not what a decoder may assume, and a packed field may
legally be **split across several occurrences of its tag**. Every repeated
numeric field here therefore dispatches on the wire type and concatenates:
wire type 2 is a packed region, the scalar wire type is one element, and the
fixed-width ones accumulate as raw bytes so that packed regions, scalar
elements and any mixture of them decode in one `nd_frombytes` at the end.

---

### O10 — `AttributeProto.type` is advisory; presence decides
ONNX says an attribute carries its type in field 20. Exporters have shipped
files where it is absent, and `0` is also what a reader sees for a field it
skipped — so a reader that switches on `type` returns an *empty attribute*
for those files rather than an error, which is the worst of both.

Presence decides. The declared type is kept beside the value for diagnostics
and cross-checked only when both are there. Two value fields in one attribute
**raise**: `AttributeProto`'s value fields are separate optional fields rather
than a `oneof`, so protobuf itself does not catch it, and picking one would
hand an operator the wrong argument.

---

### O11 — What cannot be represented refuses by name, at load time
Three refusals, each chosen over a plausible silent alternative:

* **float16 and bfloat16 do not widen to f32.** numba has no dtype for them, and
  widening would change the bits the exporting framework computed — which is
  the entire reason stage 1 added `f32` ([D2]). Half-precision models are
  common enough that the message names the type and says what to convert with,
  rather than "unsupported data_type 10".
* **External data does not become zeros.** A `TensorProto` with
  `data_location == EXTERNAL` keeps its bytes in a sidecar file; every model
  above protobuf's 2 GB limit is stored this way. The refusal names the file it
  wanted and the `onnx.load(..., load_external_data=True)` round trip that
  fixes it. Following the path itself means resolving a relative path out of a
  model file, with the traversal question that implies, and is not what O2 is
  for.
* **A rank above 32 refuses by name.** ONNX puts no limit on rank and a numba
  array holds 32 dimensions. The first version let `nd_frombytes` raise
  instead, whose message names neither the tensor nor the file — found by the
  stress suite, which is what a stress suite is for.

Integer types widen to `i64` and `BOOL` to `i64` of 0 and 1, because those are
the dtypes the array library has and that widening *is* lossless. One refuses
and the other does not, and the difference is whether information is lost.

---

### O12 — O2 validates bytes, not meaning
Whether `op_type` exists, whether shapes agree, whether an attribute is the one
an operator wants: all of that is O3 and O6, which hold the operator table.
O2's contract is "these bytes became a model, or you were told exactly why
not".

Conflating the two makes both sets of messages worse. A loader that refuses an
unknown `op_type` cannot load a model in order to **inspect which operators it
needs** — the first thing anyone does with an import that failed.

The one exception is sniffing, and it is not a semantic check: protobuf has no
magic number, so the *wrong file usually parses*. A leading `0x50` is "field
10, varint"; `ModelProto` has no field 10; the field is skipped as an unknown
one; and the user is told "no GraphProto" for a PyTorch checkpoint. Four
comparisons once per load turn that into "this is a ZIP archive, not an ONNX
model — export with `torch.onnx.export`". ZIP, JSON, XML and PNG are named.

---

### O13 — Raw-tag dispatch was measured and declined; the cheap half was taken
A protobuf reader in C dispatches on the **whole tag** — comparing against the
constant 34, "field 4, length-delimited" — rather than on the field number,
which also checks the wire type for free. `wire.tagnum()` exists and does that,
with no `{field, wire}` dict built.

Measured on the 28,104-field benchmark, the three candidate savings separate
cleanly:

| change | gain |
|---|---|
| inline `$c.pos < $c.end` instead of calling `wire.eof()` | 1.05–1.11× |
| one-byte fast paths inside `lenbytes()` and `region()` | (together with the above, 1.21–1.25×) |
| raw-tag dispatch through the whole schema on top | a further **1.09–1.10×** |

**The first two were taken, the third was not.** The fast paths are inside
`wire.b` and invisible at the call site; the inlined `eof` is what [O7] made
the cursor's shape public for. Raw-tag dispatch would scatter `if ($t == 42)`
through a reader whose entire value is that it can be checked against
`onnx.proto3` by eye — 9% is not worth that, and after phase 4's dict fix the
remaining cost is the interpreted call itself, which is an interpreter problem.
`tagnum()` stays because it is tested and O3's operator dispatch may want it.

**What the profiling actually found was underneath bonnx.** The schema layer
measured only 1.35× the bare wire walk, which is the shape of "the primitive is
slow", not "my code is slow" — and the primitive was dict construction, at
~0.55 µs a key, with every dict literal in the language then copied whole by a
`std::move` that moved nothing. `interpreter-performance.md` §9 has it. Second
phase running: **the useful result of profiling this package was a fix to the
language.**
