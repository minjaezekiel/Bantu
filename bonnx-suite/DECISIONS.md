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
