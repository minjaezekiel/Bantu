# Interpreter performance — what actually costs, and the fix

Bantu is a tree-walking interpreter. Its speed has been described in this repository for a while as
"~1 µs per interpreted operation", with `Value`'s 192-byte size named as the likely cause. **That
attribution was wrong**, and this document replaces it with a profile.

> Measurements: **Intel Core i7-9750H @ 2.60 GHz, macOS 15.7.9, Apple clang 17**, `bantu` built by
> `build-mac.sh` (`-O2`), commit `7cac1d4`. Profiles taken with `sample(1)` over six seconds of a
> 20-million-iteration arithmetic loop.

---

## 1. The measurement

```bantu
$i = 0; $s = 0;
while ($i < 20000000) { $s = $s + $i * 2 - 1; $i = $i + 1; }
```

Self-time attribution, main thread, 4,716 attributed samples:

| | samples | share |
|---|---|---|
| **`dynamic_cast` machinery** | **3,753** | **79.6 %** |
| everything else | 963 | 20.4 % |

Broken out, the `dynamic_cast` half:

| symbol | samples |
|---|---|
| `dyn_cast_slow` | 794 |
| `__dynamic_cast` | 732 |
| `dyn_cast_try_downcast` | 545 |
| `__si_class_type_info::search_below_dst` | 436 |
| `__si_class_type_info::search_above_dst` | 382 |
| `__class_type_info::search_below_dst` | 336 |
| `__class_type_info::search_above_dst` | 234 |
| `dyn_cast_get_derived_info` | 164 |
| `is_equal` | 67 |
| `dyn_cast_to_derived` | 63 |

And the other half, every entry above 0.9 %:

| symbol | samples | share |
|---|---|---|
| hash-map `find` internals | 197 | 4.2 % |
| `Evaluator::evalNode` itself | 173 | 3.7 % |
| `bzero` — zeroing a 192-byte `Value` | 87 | 1.8 % |
| `evalBinaryOp` | 75 | 1.6 % |
| `murmur2/cityhash` — hashing a variable name | 73 | 1.5 % |
| `evalWhile` | 69 | 1.5 % |
| `Value::~Value` | 53 | 1.1 % |
| `Value::Value(const Value&)` | 44 | 0.9 % |

**Every cost that has previously been blamed for Bantu's speed — the 192-byte `Value`, its string
and vector and `std::function` members, the allocator, the environment's string hashing — adds up to
20 %.** The dispatcher is four times all of them combined.

### Why it is so expensive

`Evaluator::evalNode` dispatches by trying each node type in turn:

```cpp
if (auto n = dynamic_cast<NumberNode*>(node.get()))   return evalNumber(n);
if (auto n = dynamic_cast<StringNode*>(node.get()))   return evalString(n);
…                                                     // 38 of these
if (auto n = dynamic_cast<IncludeNode*>(node.get()))  return evalInclude(n);
```

Three things compound:

1. **`dynamic_cast` is not a comparison, it is a search.** It calls into the runtime
   (`__dynamic_cast` in `libc++abi`), which walks the class hierarchy comparing `type_info` records.
   The profile shows `search_above_dst` and `search_below_dst` doing real work on every call — a
   *failing* cast is the expensive case, and 38-way sequential dispatch is mostly failing casts.
2. **Position is cost.** The chain is ordered by when each node type was added, not by frequency.
   `VariableNode` is 7th, `AssignNode` 9th, `BinaryOpNode` 12th, `CallNode` **20th**,
   `IndexAccessNode` **22nd**. Every function call in every Bantu program pays for nineteen failed
   searches first.
3. **It runs per node, per visit.** The loop above evaluates ~10 nodes per iteration; at 20 million
   iterations that is 200 million dispatches, each averaging ~19 failed casts.

There are 39 node types and 57 `dynamic_cast`s in `evaluator.hpp` — 38 in the dispatch chain, the
rest in `resolveLValue`, `borrowLValue`, `evalCall` and the assignment paths, several of which are
themselves hot.

---

## 2. The fix: a type tag and a switch

**Give `ASTNode` a `NodeKind` tag set by its own constructor, and dispatch with `switch`.**

```cpp
enum class NodeKind : uint8_t { Number, String, Bool, Null, List, Dict, Variable, … , Include };

struct ASTNode {
    NodeKind kind;
    int line, col;
    virtual ~ASTNode() = default;
    ASTNode(NodeKind k, int l = 0, int c = 0) : kind(k), line(l), col(c) {}
};

// The tag comes from the base-class name, so the struct's declaration line is
// the single place it is written and there is nothing to keep in sync.
template <NodeKind K>
struct ASTNodeK : ASTNode {
    static constexpr NodeKind kKind = K;
    ASTNodeK(int l = 0, int c = 0) : ASTNode(K, l, c) {}
};

struct NumberNode : ASTNodeK<NodeKind::Number> {
    double value;
    NumberNode(double v, int l, int c) : ASTNodeK(l, c), value(v) {}
};
```

```cpp
#define NODE(K, T) nodeExact<NodeKind::K, T>(node.get())
switch (node->kind) {
    case NodeKind::Number:   return evalNumber(NODE(Number, NumberNode));
    case NodeKind::Variable: return evalVariable(NODE(Variable, VariableNode));
    …
}
```

One load of a byte already in the same cache line as the vtable pointer, and one jump through a
table the compiler builds. **O(1), and identical for the 39th node type and the 1st.**

### Why this and not the alternatives

**Virtual dispatch / the Visitor pattern** — `virtual Value accept(Visitor&)` on every node. Also
O(1), also correct, and type-safe without a tag to maintain. Rejected for two reasons specific to
this codebase. First, it requires 39 `accept` overrides in `ast.hpp` plus a 39-method visitor
interface, and every future node type must be added in three places instead of two. Second, and
decisively, **it would move evaluation out of `evaluator.hpp`** or force every `evalX` through an
indirection layer; the whole evaluator is deliberately one file today, and that is worth more to
long-term maintenance than the few nanoseconds between a jump table and a vtable. The switch keeps
every `evalX(XNode*)` function byte-for-byte as it is.

**A bytecode compiler and VM.** The real long-term answer for another order of magnitude, and out of
scope here: it is a rewrite of evaluation, not a change to it, and it would have to reproduce the
semantics of 39 node types before anything ran at all. This fix is a prerequisite for it rather
than a competitor — the `NodeKind` tag is exactly what a compiler would switch on to emit opcodes.
Recorded as deferred, with its own justification required.

**Reordering the existing chain by frequency.** A five-line change that would help — putting
`Variable`, `BinaryOp` and `Call` first — and it is a patch, not a fix: still O(n) in the number of
node types, still slow for whatever is last, and it silently degrades every time someone adds a node
type. Rejected as exactly the "easiest solution" this project does not take.

**Caching the resolved type on the node.** Adds a field and a branch and still needs the first cast.
Strictly worse than a tag set at construction, which is free.

### Making a wrong tag impossible rather than unlikely

A tag plus `static_cast` is fast precisely because it skips the runtime check. If a tag ever
disagreed with its type, the `static_cast` would be undefined behaviour — a silent, memory-corrupting
failure mode, and one worth engineering against rather than hoping about.

**The two ways to express a mismatch are both compile errors**, which is better than the test-based
plan this document originally proposed:

1. **A node cannot mis-tag itself.** The tag is not written in the constructor where it could be
   copy-pasted wrong; it comes from the base class, `ASTNodeK<NodeKind::Number>`, which appears on
   the struct's own declaration line and passes `K` up itself.
2. **A case cannot cast to the wrong type.** `nodeExact<K, T>` takes the kind from the switch's own
   case label and `static_assert`s `T::kKind == K`. Labelling `case NodeKind::Bool` with a cast to
   `StringNode` does not compile — verified by deliberately breaking one and watching it fail:
   *"evalNode: this case label does not match the node type it casts to"*.

Two further defences cover the parts a compiler cannot see — `nodeIf<T>` at the twenty call sites
outside the dispatcher, and any node type added later:

3. **`-DBANTU_CHECK_NODEKIND` makes every cast a checked one**, aborting with both type names on a
   mismatch. The **whole test suite runs that way in CI**, so this holds for node types nobody has
   written yet.
4. **The `dynamic_cast` chain is kept as `default:`.** A node whose kind is not in the switch still
   evaluates correctly, just slowly. The change cannot break a node type; at worst it fails to
   accelerate one.

---

## 3. The second fix: `$s = $s + $part` is still O(n²)

`join()` gave Bantu a linear way to build a string, but it did not make the *quadratic* way stop
being quadratic. Existing code, and anyone who reaches for the obvious idiom, still pays
**6,752 ms for 40,000 appends** because every `+` copies the whole accumulated string.

**The fix is the one CPython uses** (`unicode_concatenate` in `ceval.c`, since 2.4, and the reason
the "string concatenation is quadratic in Python" folklore is false in practice): when the result of
`x + y` is being assigned straight back to `x`, the old value of `x` is dead the instant the
assignment completes, so it can be **appended to in place instead of copied**.

In Bantu this is a peephole in `evalAssign`, and the parser has already arranged for it to cover
both spellings — `$s += $x` desugars to exactly `AssignNode(s, BinaryOp(PLUS, Variable(s), x))`:

```
assignment to X, whose value expression is a '+' chain
whose left-most leaf is Variable(X), and X currently holds a STRING
   → evaluate the rest of the chain left to right, appending each piece
     into X's own buffer; never materialise the intermediate result
```

Walking the left spine means `$s = $s + $a + $b + $c` is handled too, not just the two-operand case:
`+` is left-associative, so the leftmost leaf of the chain is the accumulator.

**Correctness, case by case:**

| case | why it is safe |
|---|---|
| `$s = $s + $s` | the right-hand side is evaluated into a temporary *before* the append begins |
| `$t = $s; $s = $s + "x"` | `Value` holds `std::string` **by value**, so `$t` already owns a separate buffer |
| `$s = $s + f()` where `f` mutates `$s` | the right operand is fully evaluated first, then the borrow is taken |
| `$s = $x + $s` | left-most leaf is not the target — the peephole does not fire, ordinary path |
| `$s` is a number | the peephole checks the live type and declines; numeric `+` is untouched |
| `$s` is `const` | assignment raises as it always did, before any append |

### Fields and elements, not just locals

`$fig.parts += $x` and `$a[$i] += $x` are different node types (`DictAssignNode`, `IndexAssignNode`)
and were not covered by the first version of this. That left the language 64× apart on two spellings
of the same operation — 40,000 appends into a local took 22 ms and into a dict field 1,413 ms — which
is not a defensible thing for a language to do, especially since accumulating into a field is what
object-oriented code does. Both now take the same path, at 18 ms.

They are held to a **stricter** rule than a local, and the difference is the interesting part. For
`$s = $s + f()`, no `f` can touch `$s`: `Environment::assign` stops at the nearest function boundary,
so a callee assigning to `$s` creates its own local. A *field* has no such protection — dicts, lists
and class instances are reachable through references, so a callee holding the same object can replace
the very string being appended to. For those targets the bar is therefore absolute: **no operand may
run any code at all** (`isPureExpr` — literals, variables, arithmetic and field reads, nothing else).
An impure operand declines the fast path and takes the ordinary one, evaluated exactly once, which a
test asserts by counting the calls.

Identity is decided syntactically (`sameLValue`): `$o.a.b`, `$a[3]` and `$a[$i]` qualify, a computed
index like `$a[f()]` does not, because it may not name the same element twice.

**Why not a rope, or a copy-on-write string?** A rope (Boehm–Atkinson–Plass) makes concatenation
O(1) but makes indexing, comparison and every C-string boundary slower and more complicated, and
there are 94 sites in the tree that touch `stringVal` directly. Copy-on-write with an append-when-
unique check is closer, but it changes `Value`'s representation — the one thing this document's
profile says is **not** where the time goes — and would still not help, because evaluating the left
operand hands back a copy that makes the buffer non-unique anyway. The assignment-level peephole
needs no representation change, touches one function, and fixes the idiom people actually write.

---

## 4. What this deliberately does not fix

The profile names the next two costs precisely, and neither is addressed here, because each deserves
its own measurement after the dispatcher stops dominating:

- **Variable lookup by string hash — 4.2 % + 1.5 % + `Environment::get` 0.4 %.** Every `$x` hashes a
  `std::string` and walks a scope chain of `unordered_map`s. The real fix is lexical addressing —
  resolving names to (depth, slot) at parse time and indexing a vector. That is a change to scoping,
  with closures and `sua`'s per-request environments to get right, and it is a phase of its own.
  After the dispatcher fix it becomes proportionally ~30 % of what remains, which is when it will be
  worth doing and not before.
- **`Value` is 192 bytes** — `bzero` 1.8 %, copy 0.9 %, destruct 1.1 %, plus allocator traffic. A
  tagged union or NaN-boxed representation would shrink it to 16, but it touches 94 `.stringVal` and
  67 `.listVal` sites and every native library in the tree. **At ~5 % it is not worth that risk
  today**, and this document exists partly to record that the intuition naming it as the bottleneck
  was measured and found wrong.

Both stay on the roadmap with the same rule numba's Phase 7 has: only on a concrete measured wall.

> **Closed in §7.** The wall arrived: a profile of a bare arithmetic loop put the string hash at
> the top of the whole interpreter. Variable lookup by string hash is fixed — names are interned to
> integers — and a second cost this section did not name, an `Environment` allocated per loop
> iteration, is fixed with it. `Value`'s 208 bytes are *still* deferred, for the reasons §7.5
> restates with the measurement behind them.

> **This section is the BEFORE.** The numbers and shares below describe the interpreter as it stood
> after the dispatcher fix and before §7.

---

## 5. The six questions

**Scalable?** Yes, in the dimension that was failing. Dispatch stops being O(number of node types),
so the 40th node type costs what the 1st does — the current design gets *slower for every program*
each time the language grows. String building stops being O(n²).

**Maintainable, long-term?** Yes, and better than what it replaces. Adding a node type is: write the
struct, add an enum member, add a case — and forgetting the case is caught by the compiler's
`-Wswitch` warning on an unhandled enumerator, where forgetting a line in the old chain was silent.
No new dependency, no new file, and every `evalX` function unchanged.

**Easy, and the Bantu way?** It is invisible to users: no syntax, no builtin, no behaviour change.
That is the right shape for a performance fix.

**Documentable and testable?** Yes: a checking build that aborts on any tag mismatch, a test that
verifies all 39 tags against their real types, the full suite green under both builds, and an
order-controlled before/after benchmark.

**Efficient?** The profile bounds it: with dispatch at 79.6 %, removing nearly all of it has a
**ceiling of 4.9×**. Real gains will be lower — the switch is not free, and the long tail grows in
proportion. The phase is gated on the measurement, not on this estimate.

**Secure?** The one new risk is the unchecked `static_cast`, and §2 answers it with four layers:
constructor-set tags, a checking build that the whole suite must pass, a test over every node type,
and the old chain retained as `default:` so an unmapped node degrades to slow rather than to
undefined. The string peephole reduces memory traffic rather than adding any, and mutates a buffer
only after proving it is the assignment target's own and that every operand has already been
evaluated.

---

## 6. Results

Order-controlled: best-of-two per ordering, then best across both orderings, because this harness
was previously shown to carry a ~2.7 % position bias — larger than the gate it is measured against.

### `benchmarks/hotpath.b`

| | before | after | |
|---|---|---|---|
| 1M arithmetic while loop | 2,574 ms | **448 ms** | **5.7×** |
| 1M comparison loop | 2,436 ms | **539 ms** | **4.5×** |
| 500k unary negation | 1,171 ms | **200 ms** | **5.9×** |
| `fib(24)` recursive | 1,910 ms | **1,535 ms** | 1.24× |
| 200k list index read | 575 ms | **101 ms** | **5.7×** |
| 100k list index write | 213 ms | **41 ms** | **5.2×** |
| 50k dict set | 178 ms | **45 ms** | **4.0×** |
| 100k string concat (short) | 181 ms | **35 ms** | **5.2×** |

`fib(24)` is the honest outlier and the informative one: a recursive call is dominated by building
an `Environment` (a `shared_ptr` allocation) and copying arguments, not by dispatch, so it gains
1.24× where straight-line code gains 5–6×. That is the shape of the next phase, not a disappointment
in this one.

### `benchmarks/bench.b`, per iteration

| | before | after | |
|---|---|---|---|
| 1M-iteration arithmetic loop | 2,119 ms | **383 ms** | **5.5×** |
| `fib(28)` recursive | 13,353 ms | **10,741 ms** | 1.24× |
| list push 100k | 226 ms | **59.8 ms** | 3.8× |
| dict set 100k | 274 ms | **103 ms** | 2.7× |
| string concat 10k | 26.7 ms | **3.0 ms** | 8.9× |

### String building, which was the other half of the job

| appends | before | after | |
|---|---|---|---|
| 40,000 | 6,752 ms | **23 ms** | **294×** |
| 100,000 | ~42 s (extrapolated) | **53 ms** | |
| 200,000 | — | **112 ms** | |

Linear, where it was quadratic: 50k → 100k → 200k costs 26 → 44 → 112 ms.

### The profile afterwards

`dynamic_cast` **79.6 % → 0.0 %**. It does not appear in the profile at all. What replaced it at the
top is exactly what §4 predicted:

| | share |
|---|---|
| hash-map `find` (variable lookup) | 19.8 % |
| `murmur2/cityhash` (hashing variable names) | 8.5 % |
| allocator (`tiny_malloc` + `free_tiny`) | 12.9 % |
| `Value` copy / destroy / assign | 14.3 % |
| `evalWhile` | 7.2 % |
| `evalNode` (the switch itself) | 7.2 % |
| `evalBinaryOp` | 6.7 % |
| the append peephole's per-assignment test | 1.9 % |

**Variable lookup is now ~28 % and `Value` plus the allocator ~27 %** — the two items §4 named as
deferred, in the order it named them. They are the next phase, when there is a reason for one.

### What it cost to get the peephole to ~0 %

Two rounds of measurement, both worth recording:

- **The first version reserved `size() + extra` on every append**, which forces an exact-size
  reallocation and a full copy every time. The optimisation *was* the quadratic term: 40,000 appends
  still took 893 ms and 200,000 took 58 s. `std::string` already grows geometrically; the fix is to
  reserve only past what it would do on its own.
- **The second version allocated a `std::vector` per assignment** to hold the `+` chain's operands,
  which cost 25 % on assignment-heavy loops — paid by every `$i = $i + 1` in the language, not just
  by string building. The memo on the node now carries the *piece count*, so the single-piece case
  (nearly all of them) runs with no container at all, and a non-string target costs one scope lookup
  that replaces the one `Environment::assign` would have done anyway.

### Verification

- Full suite green: 34 `.b` suites, 12 `.sh` suites, and the `const_bad` negative fixture.
- **The entire suite green again under `-DBANTU_CHECK_NODEKIND`**, where every dispatch cast is
  verified against RTTI — now a CI step, so it holds for every node type added later.
- A deliberately mislabelled case was confirmed to fail at **compile** time, via `nodeExact`'s
  `static_assert`.
- ASan + UBSan + tag checking together, across the language, numba, arctic, crypto and webpush
  suites: no report.
- `tests/lang_perf_test.b`, 59 assertions, most of them about the semantics the peephole must not
  have changed — scoping (an assignment inside a function still creates a local rather than mutating
  a global), aliasing (`$t = $s` keeps its own copy, `$s = $s + $s` reads the old value), `const`
  still raising, and numbers, lists, dicts and handles still taking the ordinary operator path.

### A defect found while doing this

**`benchmarks/bench.b` called `sua.clock()`, which does not exist**, so it raised on its first
benchmark. `benchmarks/run.sh` runs it, which means the benchmark suite has been failing, and the
numbers published in `benchmarks/results.md` and `benchmarks/README.md` came from a script that no
longer runs. Fixed to the global `clock()`, which already returns milliseconds, so the `* 1000.0`
scaling it applied was wrong too. Both tables in this section come from the repaired script, with
the *same* script run against both binaries.

---

## 7. Phase 2 — the two costs §4 deferred, and a silent defect found on the way

§4 named the next two costs and set one condition for acting on them: *"Both stay on the roadmap
with the same rule numba's Phase 7 has: only on a concrete measured wall."* This section is that
wall and what was done about it.

### 7.1 The measurement

`sample` over `while ($i < $N) { $s = $s + $i; $i = $i + 1; }`, four seconds, the idle worker
threads excluded. Heaviest leaves:

| leaf | samples |
|---|---|
| `std::__murmur2_or_cityhash<unsigned long,64>::operator()` | **27** |
| `Value::Value(Value const&)` | 21 |
| `Value::operator=(Value&&)` | 21 |
| `Evaluator::evalNode` | 18 |
| `Value::~Value()` | 16 |
| `allocate_shared<Environment>` | **16** |
| `Evaluator::evalBinaryOp` | 13 |
| `Evaluator::evalWhile` | 13 |
| `vector<Value>` construct / destroy | 12 |
| `tiny_malloc` + `free_tiny` | 13 |

The single largest leaf in the whole interpreter is a string hash. That is the cost of hashing the
characters of `"i"`, `"s"` and `"N"` several times per iteration, every iteration, for the life of
the program — and then comparing the strings again on the bucket hit, and repeating the whole thing
in the parent scope and its parent. Second on the list, and not previously called out at all, is a
`shared_ptr` allocation **per turn of a loop whose body declares nothing**.

The per-call floor, measured separately on this machine:

| | cost |
|---|---|
| a bare `while` iteration (`$i < $N`, `$i = $i + 1`) | 0.47 µs |
| + a call to an empty 0-argument function | 0.65 µs |
| + a call with 1 argument | 1.23 µs |
| + a call with 3 arguments | 2.21 µs |
| + the cheapest native builtin (`nd_ndim`) | 0.62 µs |
| + a dict member read | 0.145 µs |

**Roughly half a microsecond per argument**, which is ~1,500 cycles to copy one value into one
binding. That is the number that matters for machine learning on this stack: a package layer like
bkit or btorch is a few million small calls, and at half a microsecond each the kernels stop being
the thing being measured.

### 7.2 The scope pool — one `Environment` instead of one per block

Every block the evaluator enters — an `if` body, a loop body, a function call — got its own
`Environment`, and each was a `make_shared`: a control block, an `unordered_map`, an
`unordered_set`, and a registration with the cycle collector, built and torn down per block.

Scopes are stack-shaped unless something captures one, so they can be recycled. `acquireScope`
takes one from a pool, `recycleScope` returns it, and `Environment::resetScope` empties and
re-parents it on the way out. `clear()` keeps both containers' buckets, so a recycled scope
allocates nothing at all.

Three properties make this safe to add to code that restores `env_` by hand on several exception
paths:

- **Missing a recycle is harmless.** The scope is freed by refcount exactly as before and the pool
  is one entry shorter, so none of the exception paths needed restructuring.
- **Recycling a captured scope is impossible.** A scope goes back only when `use_count() == 1`, and
  the count is checked again on the way out. A closure, an object or a bound method that kept a
  reference raises it, and the caller allocates as it always did.
- **Reuse is *safer* than what it replaces.** The old code destroyed a scope at the end of every
  iteration, so any raw `Environment*` that outlived it dangled. This keeps the object alive and
  only empties it.

The cycle collector needed no change. It only clears a victim's outgoing references and lets
refcounting do the freeing (`gc_collect.hpp`, `clearNode`), so a pooled scope it decides is
unreachable is *cleared* — a no-op on an already-empty scope — and never destroyed, because the
pool holds a strong reference, and `resetScope` re-parents it on the way out regardless.

**The pool is `thread_local`, not a member.** sua runs each connection on its own detached thread
and a Bantu handler there calls ordinary Bantu functions through the same `Evaluator`; a shared
`std::vector` pushed and popped from several threads is undefined behaviour, and a `use_count()`
read racing a release from another thread is worse than the allocation it was meant to save.

### 7.3 Names as integers

An `Environment` was `unordered_map<std::string, Value>`. It is now `unordered_map<NameId, Value>`,
where a `NameId` is a dense `uint32` handed out once per distinct name by `names.hpp`. The parser
interns, so `VariableNode`, `AssignNode`, `VarDeclNode` and `BantuFunction::paramIds` all carry the
id before the program runs and **nothing hashes a string at run time**. libc++'s
`std::hash<uint32_t>` is the identity function, so a lookup is a mask and a pointer chase, and the
comparison on the hit is an integer compare rather than a `memcmp`.

Every operation comes in two forms — `defineId`/`define`, `findId`/`get`, `assignId`/`assign` — with
one implementation. The string form interns and delegates, costing exactly what the old code cost,
which is what the ~200 native-builtin registration sites and any runtime-constructed name keep
using. They cannot drift apart because there is only one body.

Two things went with it. `Value get()` returned **by value** — 208 bytes holding a `std::string`, a
`std::vector`, a `std::function` and four `shared_ptr`s, plus four atomic increments, to read a
number; `findId()` returns a pointer. And the function-call path asked
`closure->has("this") && closure->get("this").isClassInstance()` and then `env_->has("this")` with
two more `env_->get("this")` calls — five walks of the whole scope chain and three 208-byte copies,
on every call in the language, to answer a question that is "no" for nearly all of them. One
`findId` per side now answers it and copies nothing until there is something to copy.

### 7.4 What the call path was doing with strings

Interning exposed how much string work `evalCall` did before it called anything. Every call whose
callee is a plain name — nearly every call there is — ran:

1. `env_->has(fname)`, a full walk of the scope chain, to decide whether the name shadowed one of
   the six in-place list mutators. The walk came **first** and the name test second, so a call to
   anything at all paid it; after interning it would also have paid a mutex to turn the string into
   an id. The six integer compares are the selective test and cost nothing, so they come first now
   and only `append`/`push`/`pop`/`insert`/`remove`/`extend` reach the lookup.
2. `callVar->name == "len"`, a string compare, then `env_->getRef("len")`.
3. `env_->has(varNode->name)` followed by `env_->get(varNode->name)` — two more full walks, and a
   208-byte `Value` copied out of the binding to look at one bit of it — to decide whether the name
   is a class. One `findId` answers both, and copies nothing. (The class pointer is taken out
   *before* the arguments are evaluated: the old code held a copy, so an argument expression that
   rebound the name could not pull the definition out from under it, and taking `classDefVal` first
   keeps that property with a pointer.)

That is three walks of the whole scope chain, three hashes and one 208-byte copy, per call, before
the call began.

**Why not lexical addressing** — resolving a name to `(depth, slot)` at parse time and indexing a
vector with no search at all, which is what §4 proposed and what a bytecode VM would do? Because it
is a change to what scoping *means* here. Bantu lets a binding appear at runtime that the parser
never saw: `include` publishes a module's bindings into a scope, sua defines per-request variables,
and a native package registers builtins into the global scope after parsing has finished. A
parse-time slot number cannot be complete. Interning is the part of the idea that holds regardless
of when a binding appears, and it leaves the door open for slot numbers later, for the names that
*can* be seen.

### 7.5 What this deliberately still does not fix

- **`Value` is 208 bytes**, and `Value` copy, move-assign and destroy together are still the largest
  group in the profile. A tagged union or NaN-boxing would take it to 16. The worst single member is
  `std::function<Value(std::vector<Value>)> nativeFn` at 48 bytes with a non-trivial copy — only
  five call sites, so that part is cheap — but `listVal` and `stringVal` are value-semantic by
  language design and 94 + 67 sites read them directly. Still not worth the risk in one step; the
  `nativeFn` member alone is a measurable, contained next move.
- **`Environment` is still a node-based map.** Flat arrays of ids beside flat arrays of values would
  be faster again, and the ids are now in place to do it. The blocker is aliasing, not effort:
  `unordered_map` keeps references to its elements valid across an insertion and the evaluator
  relies on that — `existingAssignSlot()` and `resolveLValue()` hand out a `Value*` into the
  container and write through it, and a `vector` would invalidate those the next time a binding
  appeared. That is a defect class that reproduces once a month. Removing the string hash was the
  measured win; changing the container's aliasing guarantees needs its own measurement and its own
  gate.

### 7.6 A hazard recorded, not introduced

sua's connection threads share one `Evaluator`, one `env_` and one global scope chain **with no lock
at all**. A handler that defines a global while another handler reads one is a data race today, and
has been. Nothing in this phase makes it worse — the scope pool is per-thread and the intern table
takes a mutex precisely so that neither adds to it — but it is written down here because measuring
this area is how it came to light, and it is the kind of thing that is only ever found on purpose.

### 7.7 The defect found on the way

**A C-style `for` loop stopped after 100,000 iterations and said nothing.** `evalFor` carried
`int safety = 0;` and looped only while `cond && safety < 100000`. No error, no warning, no
diagnostic: the loop simply ended and the program carried on with whatever partial result it had.

```
for  ran 100000 of 250000
while ran 250000 of 250000
```

Nothing else in the language does this — `while` has no cap, `each` has no cap, and a runaway loop
in either is the programmer's to notice, which is the only contract that can be explained. A silent
cap is worse than no cap *and* worse than an error, because it converts an infinite loop, which is
obvious, into a wrong answer, which is not. On a pass over a million training rows it would quietly
drop nine tenths of the data and report success.

The cap is gone, and `tests/lang_control_flow_test.b` gained four assertions that fail on the old
binary (`got 100000, wanted 250000`) and pass on the new one, plus eight more that pass on **both**
— those are the regression guards for §7.2, asserting semantics that must *not* have changed:
a body-local is fresh each iteration, a closure per iteration keeps its own binding in `while`,
`for` and `each`, a body-local does not leak out, a nested loop does not share its parent's scope,
and recursion through pooled `if` scopes is still correct.

### 7.8 The regression evidence, and the one thing a suite could not have told us

A suite says the new build passes its own assertions. It does not say that a program written
against an *older* interpreter still behaves the same, because a suite only checks what somebody
thought to assert. `tools/differential_regression.sh` answers the other question: it runs the same
programs under two interpreters and compares their output byte for byte, with wall-clock timings,
throughput figures, temporary directory names and the invoked path normalised away and **nothing
else**. The baseline comes out of git — `bantu` is tracked, so every commit carries the exact
interpreter that shipped with it, and there is no old source to rebuild and no binary kept in a
scratch directory that a reboot deletes. Its exit status is the number of programs whose output
changed, so it can gate a commit.

Over 161 programs — every `tests/*.b` plus every non-server sample — **151 were byte-identical and
10 changed, every one of them accounted for**:

| program | difference | why |
|---|---|---|
| `lang_control_flow_test.b` | 4 FAIL → 4 ok, 42/4 → 46/0 | the `for` cap, §7.7. The intended change |
| `bkit_selection_test.b` | live bytes +160 | the scope pool retains up to 64 emptied scopes |
| `btorch_data_test.b` | live bytes +384 | ditto |
| `btorch_indexing_test.b` | live bytes +3,760 | ditto |
| `btorch_conv_test.b` | live bytes +5,656 | ditto |
| `lang_list_selfmutate_test.b` | "ratio 3" → "ratio 3.5" | a printed timing ratio; the assertion is `< 16` and still `ok` |
| `numba_conv2d_test.b` | speedup 4.81× → 3.83× | two binaries measured back to back contend differently; the floors are 1.1× / 2.5× |
| `numba_fastpath_test.b` | 82/1 **FAILURES** → 83/0 **ALL GREEN** | the baseline misses a timing gate the new binary makes — a difference in the right direction |
| `samples/bkit/03_selection.b` | `[0,1,0,1,0]` → `[1,0,0,1,0]` | printed per-fold fit times in whole milliseconds |
| `samples/btorch/mnist_cnn.b` | "28 epochs already done" → "31 epochs already done" | **the harness, not the interpreter**: the sample resumes from a checkpoint it writes, so running it twice in a row makes the second run continue the first. Both reached 99.16% |

**The live-byte rows are the real finding, and they are a cost, not a leak.** A pooled scope is
emptied but keeps its hash buckets, and the pool holds at most `kScopePoolMax = 64` of them per
thread, so the interpreter's steady-state footprint rises by a bounded amount — measured at 160 to
5,656 bytes, the larger figures where the retained scopes had held more bindings. It does not grow
with iteration count: `btorch_conv_test.b` measures 200 rounds and `btorch_data_test.b` 50 epochs,
and both tests assert a growth bound that still passes. Several kilobytes, once, against an
allocation removed from every block the evaluator enters, is the trade — but it is a trade, and a
suite comparing only against its own expectations would never have shown it.

**The `mnist_cnn.b` row is a limit of the method worth naming.** A program that writes state and
resumes from it cannot be compared by running it twice: the second run legitimately starts somewhere
else. There are two such programs in this tree and the difference is obvious on sight, so the tool
does not try to detect them — but a harness that *silently* reported such a program as unchanged
would be worse than one that shows the difference and leaves the reading to a person.

Two portability traps were found writing the tool, both of the silent kind:

- **macOS has no `timeout(1)`**, so every program's output began with
  `timeout: command not found` — identical on both sides, which is why the first run reported *every*
  program as changed rather than none.
- **A `grep` wrapper on this machine returned no match for a pattern plainly in the file**, so
  `sua.server.listen(5000)` passed the "is this a server?" filter and two sample servers ran for
  fifty minutes with nothing to stop them. The filter is `awk` now. This is the second time that
  wrapper has cost a measurement here: it also reported a green suite as failing, twice,
  reproducibly, from a runner built on `grep -q`.
- **BSD `sed` does not know `\b`** and matches it as a literal backspace, so `s/[0-9]+ ?ms\b/T ms/`
  silently never fired and every timing leaked into the comparison. `[[:>:]]` is the end-of-word
  assertion that works, and it still protects `a msg here` from becoming `a T sg here`.

### 7.9 Results

Paired and alternating, best-of-four per row, both binaries measured in the same run — the first
attempt at this comparison was taken while a test suite was running in the background and reported
the new binary as *slower*, which is how the harness earned the pairing.

| `benchmarks/hotpath.b` | before | after | |
|---|---|---|---|
| 500k unary negation | 232 ms | **120 ms** | **1.93×** |
| 1M arithmetic while loop | 514 ms | **292 ms** | **1.76×** |
| 100k string concat | 41 ms | **25 ms** | **1.64×** |
| `fib(24)` recursive | 176 ms | **107 ms** | **1.64×** |
| 200k list index read | 118 ms | **73 ms** | **1.62×** |
| 50k dict set | 46 ms | **29 ms** | **1.59×** |
| 1M comparison loop | 629 ms | **412 ms** | **1.53×** |
| 100k list index write | 48 ms | **36 ms** | 1.33× |

Split between the three changes, measured the same way at each step:

- the **scope pool** is 1.21–1.31× on its own, uniformly across every row;
- **interning** adds a further 1.09–1.55× on top of it;
- the **call-path cleanup** of §7.4 is what lifts the call-heavy rows the rest of the way —
  `fib(24)` went 1.30× → **1.64×** and `50k dict set` 1.28× → **1.59×** with nothing else changed,
  which is the three scope-chain walks per call becoming one.

---

## 8. Phase 3 — a string was copied every time it was read

§4 deferred `Value`'s 208 bytes with a rule: *"only on a concrete measured wall."* The wall arrived
on 2026-12-27, from an unexpected direction, and it is **not** the 208 bytes. It is one member of
them.

`Value` carries its string payload **by value**:

```cpp
class Value {
    Type type;
    double numberVal = 0;
    std::string stringVal;     // ← here
    ...
};
```

Reading a variable is `evalVariable`, which ends `return *v;` — a `Value` copy. So **every mention of
a string variable copied the whole string**, and a program that holds a large buffer and looks at
bytes inside it was quadratic in the size of the buffer.

### 8.1 The measurement

`benchmarks/bigstring.b`. The same four operations against a 4 KB buffer and a 16 MB one — 4,096×
the bytes. Per-operation cost, best of a 20,000-iteration loop (2,000 for 16 MB, because some rows
cost milliseconds each):

| operation | 4 KB | 16 MB | ratio |
|---|---|---|---|
| `$z = $buf` | 0.6 µs | **7,201 µs** | 12,002× |
| `ord(substr($buf, $i, 1))` | 1.7 µs | **4,623 µs** | 2,719× |
| `f($buf)`, the body only `len($s)` | 1.8 µs | **13,858 µs** | 7,699× |
| `len($buf)` — the control | 0.6 µs | 0.5 µs | **0.8×** |

The control is the point of the table. `len($var)` already has a no-copy fast path, added in §3's
phase for exactly this reason (it is quoted in the source: *"Passing a list to ANY function copies
it"*). It is flat. Everything without such a path scales with the buffer.

**Reading one byte out of a 16 MB buffer cost 4.6 ms.** Extrapolated to the 100 MB ONNX model that
`bonnx` phase O1 is specified against, one byte costs ~29 ms, and a reader that touches 50,000 header
bytes — a conservative count for a ResNet-18 — would take **24 minutes to parse the field headers of
a file it never finished reading.**

### 8.2 Why the earlier phases did not find it

Both earlier phases profiled a **20-million-iteration arithmetic loop**, and that is a fair profile of
what interpreters usually spend their time on. It has no strings in it. §4's estimate — `Value` copy
at 0.9 %, destruct 1.1 %, `bzero` 1.8 % — is correct for that program and says nothing about this
one, because the cost here is not *per Value* but *per byte of payload*, and the benchmark had no
payload.

This is the second time in this project that a profile answered precisely the question it was given
and the question turned out to be the wrong one. The lesson worth keeping is that **a profile of one
program bounds that program**, and "~5 % of a loop that holds no data" does not bound a program whose
whole job is to hold data.

### 8.3 The fix: copy-on-write, not a smaller `Value`

§4 proposed a tagged union or NaN boxing to shrink `Value` to 16 bytes. That would not have fixed
this: a 16-byte `Value` pointing at a uniquely-owned string still copies the string when the `Value`
is copied. The size of the handle is not the problem; the **ownership** of the payload is.

So the payload becomes shared, and copies become copy-on-write. `Value`'s `std::string stringVal`
becomes a `BantuStr`, which holds the string one of two ways:

```cpp
class BantuStr {
    std::string s_;                      // the payload while p_ is null
    std::shared_ptr<std::string> p_;     // the shared payload
    static constexpr size_t kShareAbove = 32;
public:
    const std::string& str() const { return p_ ? *p_ : s_; }
    std::string& mut();                  // detach if shared, promote if outgrown
};
```

### 8.3.1 Why there are two representations, and what the first attempt cost

The first version held the payload in a `shared_ptr` unconditionally. It fixed the large case
completely — and it made **every short string ~230 ns more expensive**, because `std::string`'s
small-string optimisation stores up to 22 bytes inside the string object, so copying `"abc"`
allocates nothing at all while sharing it allocates a control block.

The guard rows of `benchmarks/bigstring.b` exist for this and caught it. Best of three,
300,000 iterations, same machine, back to back:

| | before | shared always | |
|---|---|---|---|
| `$z = $k + "b"` | 232 ms | 381 ms | **1.64×** |
| `$z = str($i)` | 301 ms | 406 ms | 1.35× |
| `$z = ($k == "abc")` | 229 ms | 272 ms | 1.19× |
| `$z = $i + 1` — the control | 185 ms | 207 ms | 1.12× |

The control row is how much of that is the machine rather than the change; the top row is four times
it. Bantu builds short strings constantly — `hash.b` and `crypto.b` do it per block, `json` per
token, every `sua` response per header — so paying for 16 MB buffers with a 1.6× slower
concatenation is not a trade worth making, and a phase that shipped it would have been a net loss
for most programs.

Hence the threshold. **At or below 32 bytes the string is stored inline exactly as before**: no
allocation, no atomic, no indirection. Above it the payload is shared. 32 sits just above libc++'s
22-byte and libstdc++'s 15-byte inline capacity, so the rule is really *inline whatever can be
copied without allocating, share everything that would have allocated anyway* — and nothing
interesting happens near the boundary, because the two regimes it separates are three orders of
magnitude apart.

### 8.3.2 Promotion happens on write, never on read

A string can be born short and grow: `$doc = $doc + $part`, 20,000 times, is how a 200 KB document
gets built, and it must not end up as a 200 KB inline buffer that is copied on every subsequent
mention. So `mut()` **promotes** — moves the bytes into a shared buffer — as soon as the accumulator
outgrows the threshold. Promotion is a move, not a copy, so the append peephole of §3 keeps its
amortised O(1) append and gains an O(1) copy at the end of it.

The tempting alternative was to promote lazily when a large inline string is first *copied*, which
would catch every case with no threshold decision at construction. **It is not safe here.** `sua`
runs each connection's Bantu handler on its own detached thread (numba `DECISIONS` N18), so two
threads can evaluate the same global string variable at the same instant — and under lazy promotion
*reading* a variable writes to it. Both threads would construct a `shared_ptr` into the same slot and
both would move out of the same buffer. Promotion on write has no such problem: writing to a `Value`
two threads share was already undefined, because a write was always a memcpy into its buffer.

One consequence is worth stating plainly: `BantuStr` is 40 bytes where `std::string` was 24, so
`Value` grows from 208 to 224. §1 measured zeroing a `Value` at 1.8 % of a bare arithmetic loop, so
that is ~0.14 % — paid back many times over by the rows in §8.1.

### 8.3.3 The one mutation mechanism

One mechanism in the tree writes through a non-const reference to `stringVal`: the in-place append
peephole of §3, reached from four call sites — `appendChain` and the inline plain-variable block of
`evalAssign`, each with a one-operand and a multi-operand shape. Every other use of `.stringVal`, in
the evaluator and in all six native layers, is a read. That is what makes copy-on-write a contained
change here rather than an audit of every mutation in the interpreter, and it is a direct
consequence of §3 having already centralised string mutation into one place.

That site did need reordering, and the reason is the sharpest illustration of what changed.
`appendChain` used to take the accumulator's buffer as a `std::string&` **before** evaluating the
operands. With a shared payload, an operand that evaluates to the same string now *shares that
buffer* — so `$s = $s + $s` would have appended into the very buffer it was reading. It now takes
the slot instead and calls `mut()` after the operands are in hand, at which point the shared buffer
is detached and the append lands somewhere the operands cannot see.
`tests/lang_string_cow_test.b` pins that case at five lengths either side of the threshold.

### 8.4 Why not a rope, again

§3 considered and rejected ropes for `$s = $s + $part`. The same answer holds here for the same
reason — a rope changes the complexity of concatenation and the *constant* of everything else, and
every native in the tree would need a flatten before it could read a byte. Copy-on-write changes the
complexity of **copying**, which is the operation this section measured, and leaves reading at one
pointer dereference.

### 8.5 What this does not fix

**`std::vector<Value> listVal` has exactly the same shape and is not addressed here.** A list is
copied on every read of the variable that holds it, so a 1M-element list costs ~8 MB of memcpy per
mention.

Two reasons to separate them, and only the second is about difficulty:

- **The hot data path for machine learning is not a Bantu list.** It is a numba array, which is a
  `NATIVE_HANDLE` — a `shared_ptr` — and has therefore always been free to copy. `nd_*` arrays,
  arctic columns, bkit trees and btorch tensors all travel that way. The large *list* cases that
  remain are real (`nd_to_list` of a big array, a parsed JSON document, `readfile_bytes`) but they
  are the boundary rather than the loop, which is why §3's `len($var)` and `$a[$i]` fast paths were
  enough to make lists usable where strings needed this.
- **Lists are mutated through references all over the interpreter.** `resolveLValue` hands out a
  `Value*` and the caller writes into `listVal` in place, so copy-on-write for lists means auditing
  every one of those sites to detach first — and getting one wrong is a silent wrong answer rather
  than a crash. Strings had exactly one such site, which is what made this phase contained.

Lists get their own phase, with their own measurement, and `benchmarks/bigstring.b` gains a list
column when it does.

Two further costs stay measured-but-open:

- `NativeFn` is `std::function<Value(std::vector<Value>)>` — **by value**, so the argument vector is
  copied into every builtin call. With strings shared this is now cheap for strings and still a deep
  copy for lists, which is the list phase's problem.
- `Value::toString()` returns by value, so `a[0].toString()` on a large string still copies it. Call
  sites that already know the value is a string read `.stringVal` instead and now pay nothing.

### 8.6 Results

`benchmarks/bigstring.b`, same machine, the pre-change binary and the post-change one run back
to back. 20,000 iterations for the 4 KB column, 2,000 for the 16 MB one.

| operation | 4 KB | 16 MB before | 16 MB after | |
|---|---:|---:|---:|---|
| `$z = $buf` | 0.6 µs | 7,201 µs | **0.5 µs** | **flat** |
| `ord(substr($buf, $i, 1))` | 2.0 µs | 4,623 µs | **2.5 µs** | **flat** |
| `f($buf)`, body only `len($s)` | 1.9 µs | 13,858 µs | **2 µs** | **flat** |
| `len($buf)` — the control | 0.75 µs | 0.5 µs | 0.5 µs | was already flat |

The ratio column of that benchmark is the real result: 12,002×, 2,719× and 7,699× against a
4,096× difference in size, all three now between 0.8× and 1.2×. The operations stopped scaling
with the buffer.

Short strings, interleaved A/B, best of two rounds each, 300,000 iterations:

| operation | before | after | |
|---|---:|---:|---|
| `$z = $i + 1` — the control, no strings at all | 210 ms | 214 ms | 1.02× |
| `$z = $k` | 188 ms | 193 ms | 1.03× |
| `$z = str($i)` | 334 ms | 326 ms | 0.98× |
| `$z = $k + "b"` | 244 ms | 249 ms | 1.02× |
| `$z = len($k)` | 255 ms | 268 ms | 1.05× |
| `$z = ($k == "abc")` | 229 ms | 240 ms | 1.05× |
| `substr($k, 0, 2)` | 562 ms | 546 ms | 0.97× |
| `$z = $long40 + "b"` — 40 bytes, above the threshold | 435 ms | 466 ms | 1.07× |

Every row is within the control's own margin but the last, which is the only one that crosses
the threshold and therefore the only one paying for sharing — 7 %, against the three orders of
magnitude the first table recovers.

**What it unblocked.** `bonnx` phase O1, the protobuf wire reader, which could not have been
written in Bantu at all: a 100 MB ONNX model's first byte cost ~29 ms to read. It now parses and
loads 100 MB of weights in 493 ms. See `bonnx-suite/DECISIONS.md` O6 — including the part where
the architecture's prediction about *where* that time would go turned out to be inverted.

### 8.7 The six questions

**Scalable?** Yes, in the dimension that was failing: holding a large string stops costing its
size per access. The dimension left failing is `listVal`, named in §8.5.

**Maintainable, long-term?** `BantuStr` is one class in `types.hpp` with a documented
two-representation rule and one escape hatch, `mut()`. The compiler enforces the boundary:
`.stringVal` is read-only unless you call `mut()`, and the conversion operator keeps every
read-only use compiling unchanged. The 12 sites that needed an explicit `.str()` are all
ternaries where both arms had to agree on a type.

**Easy, and the Bantu way?** Invisible to users. No syntax, no builtin, no behaviour change —
which is the right shape for a performance fix, and `tests/lang_string_cow_test.b` is the
evidence rather than the claim.

**Documentable and testable?** 73 assertions over value semantics at four lengths either side
of the threshold, through dicts, lists and function parameters; four complexity assertions
written as ratios rather than times, so the suite does not go red on a busy machine; and the
whole file fails exactly 4 of 73 on the pre-change binary and 0 after.

**Efficient?** §8.6. Three orders of magnitude on the rows that were broken, within noise on
the rows that were not, and ~0.14 % for `Value` growing from 208 bytes to 224.

**Secure?** The one new hazard is a shared buffer written through a stale reference, and it has
one possible source: `mut()`. It detaches on `use_count() != 1` before returning, so a
reference it hands out is to a buffer nobody else holds. The thread question is answered in
§8.3.2 — promotion is a write, so two threads reading a shared string never race, which is the
property the lazy-promotion design would have lost. No new allocation is reachable from
attacker-controlled length (`nd_frombytes` borrows rather than copies now), and no path can
observe a partially-promoted string, because promotion is a single pointer assignment after the
move completes.

---

## 9. Phase 4 — a dict key cost more than a function call

Found the same way as phase 3: by profiling something that is *supposed* to be slow and discovering
the slowness was underneath it. bonnx's ONNX reader builds one dict per protobuf message, and the
profile said the schema layer was only **1.35×** the bare wire walk it sits on. That is the wrong
shape for "my code is slow" and the right shape for "the primitive is slow", so the primitives got
measured instead.

### 9.1 The measurement

`benchmarks/dictcost.b`, 100,000 iterations a row, each row isolating one cost more than the one
above it. The function-call row is there as the unit to compare against — and it is what made the
fix obvious:

| operation | cost |
|---|---:|
| an interpreted function call | **0.49 µs** |
| reading a dict field | 0.09 µs |
| `{}` | 0.40 µs |
| `{"a": 1}` | 0.98 µs |
| `{"field": 1, "wire": 2}` — a protobuf tag | 1.49 µs |
| `{"buf":…, "pos":…, "end":…}` — a cursor | 2.23 µs |
| eight keys — an ONNX node, a sua request | **4.70 µs** |

**One key cost ~0.55 µs — more than a whole interpreted function call.** At 2.6 GHz that is ~1,400
cycles to put one short string and one number into a hash map, which no hash map does.

### 9.2 Two causes, both of them visible in the source

**(a) The hash index was built from the first key.** `BantuOrderedMap` is a vector of entries in
insertion order plus an `unordered_map<string, size_t>` from key to position (§ `ordered_map.hpp`,
written to fix a *correctness* bug — platform-dependent iteration order — and never profiled). Every
insertion did:

```cpp
index_.find(key);                      // hash the key
index_.emplace(key, items_.size());    // a node allocation + a SECOND heap copy of the key
items_.emplace_back(key, T());         // the entry itself
```

So a three-key cursor allocated six times. Bantu dicts are overwhelmingly small, and for a small map
a linear scan over a contiguous vector beats hashing and allocates nothing at all.

**(b) Every dict literal in the language was built twice.** `evalDict` has always ended:

```cpp
return Value(std::move(obj));
```

and the only constructor that could bind to it was

```cpp
explicit Value(const ObjectMap& obj) : objectVal(std::make_shared<ObjectMap>(obj)) {}
```

An rvalue binds happily to a const reference, so the `std::move` **moved nothing**: the map was
copied whole — every key string and every 208-byte `Value`, plus the hash index — and the original
was then destroyed. The call read as if it did the right thing, which is exactly why it survived
three performance phases. It is the same class of defect as phase 3's: not a line anyone would flag
in review, because it looks like the optimisation it fails to be.

### 9.3 The fix

1. **The index is lazy.** It is built the moment a map passes `kIndexAbove` entries and maintained
   from then on, so a genuinely large dict — a word-frequency table, a JSON string pool — keeps O(1)
   lookup. Below it, `findPos()` scans. `index_.empty()` *is* the flag, so there is no separate bool
   to fall out of step with it, and a map erased back down to a small size returns to the cheap form.
2. **`Value(ObjectMap&&)`.** An rvalue-reference parameter has the same completeness requirement as
   the const reference beside it — a reference parameter needs `ObjectMap` *declared*, not complete —
   so the GCC 11 problem recorded in that constructor's comment does not come back.
3. **`evalDict` reserves.** A dict literal knows its key count before it evaluates a single value,
   so the vector's 1→2→4→8 regrowth, which copies every entry built so far, is skipped.

### 9.3.1 Where the threshold goes, and why it is 16

The threshold does not remove the cliff, it moves it: whichever map crosses it pays for the index
for every key it already holds, at once. With `kIndexAbove = 8`, a nine-key dict cost **6.04 µs**
against **1.70 µs** for eight — a 3.5× cliff one key past the commonest size there is.

So it is placed where the scan it replaces is still cheaper than the interpreter overhead around it.
A dict field read costs ~0.68 µs in *either* form — measured both ways, and dominated by the
interpreter, not the lookup. A scan of sixteen short keys is ~0.13 µs, a fifth of that, and
invisible. Sixteen also spans the sizes real Bantu dicts come in: a cursor at three, an ONNX node at
eight, a sua request or a fitted bkit estimator in the low teens. `benchmarks/dictcost.b` asserts the
reads both ways, including a **miss** in a 16-key dict (the scan's worst case: every key compared,
none matched) and the last key of a 200-key dict (which must stay O(1)).

### 9.4 Results

Interleaved against the previous binary — old, new, old, new — because this machine's load moves the
absolute numbers by 2–3× between runs and the ratio is the only thing that survives it.

**Dict construction**, normalised to the function-call row measured in the same process, since that
row moved too:

| | before | after |
|---|---:|---:|
| one key | 1.31 µs | **0.14 µs** |
| two keys — a tag | 3.26 µs | **1.02 µs** |
| three keys — a cursor | 4.85 µs | **1.24 µs** |
| eight keys — an ONNX node | 10.84 µs | **1.70 µs** |
| eight keys, assigned one at a time | 10.50 µs | **6.46 µs** |
| in function-calls' worth (8 keys) | 8.3 | **1.2** |

**The ONNX schema walk** — 2,000 nodes, 20 tensors, 28,104 fields — three interleaved rounds:

| | ms |
|---|---:|
| before, three rounds | 1,086 / 1,040 / 969 |
| after, three rounds | 758 / 733 / 689 |
| | **1.41×** |

Of which **1.21×** is this phase (measured old binary against new with the *same* Bantu sources) and
**1.21–1.25×** is bonnx's own two changes on top, measured on one binary with the modules staged both
ways.

This is not a bonnx result. It is every dict in every package: arctic's column maps, bkit's fitted
estimator state, btorch's `state_dict`, sua's request and response objects, and the JSON parser two
rows above `evalDict` in the same file.

### 9.5 What this does not fix

**The remaining per-field cost is the interpreted call itself.** After the dict fix, a protobuf field
costs ~28 µs in the reader, and the profile attributes it to calls and statements, not allocation. §2
deferred a bytecode VM; this is the second phase to end by naming it. Until then a reader of hot
Bantu code buys its speed by making *fewer calls*, which is what bonnx's `lenbytes`/`region` fast
paths do — and there is a limit to how far that is worth taking before it damages the code that has
to be read against a specification.

**Lists are still copied by value on every read**, the sibling of §8's string problem and §8.5's
open item. `listVal` is a `std::vector<Value>`, so binding `$nodes = $model.graph.node` copies 2,000
elements. They are handles, so it is 2,000 refcount bumps rather than 2,000 deep copies, but it is
not free and it has no copy-on-write yet.

### 9.6 The six questions

1. **Is it the real problem?** Yes, and twice over: measured per key, and visible in the source as a
   `std::move` that moves nothing.
2. **Is it the best fix, or the easiest?** The easiest was to shrink bonnx's dicts. That would have
   left every other package paying, and bonnx's dicts are its product.
3. **Does it break anything?** Iteration order, the reason `BantuOrderedMap` exists, is unchanged:
   `items_` is still the insertion-ordered vector and is still what iteration walks. The index was
   only ever a lookup accelerator.
4. **Is it measured?** Interleaved, three rounds, with the function-call row normalising for load.
5. **Is it recorded?** Here, in the header of `ordered_map.hpp`, and in the comment on the new
   constructor — next to the old one, so the next reader sees why both exist.
6. **What did it cost?** One constant, one `findPos()`, one constructor and one `reserve()`.

## Sources

- Itanium C++ ABI §2.9.5 and §15.3, *RTTI Layout* and *`__dynamic_cast`* — why a failing cast is a
  hierarchy walk rather than a comparison. <https://itanium-cxx-abi.github.io/cxx-abi/abi.html>
- LLVM `libcxxabi/src/private_typeinfo.cpp` — `search_above_dst` / `search_below_dst`, the functions
  the profile names.
- CPython, `Python/ceval.c`, `unicode_concatenate` and `PyUnicode_Append` — in-place append when the
  target is about to be overwritten; the design taken here.
- Lua 5.4 `lvm.c`, CPython `ceval.c`, Ruby `vm_insnhelper.c` — production interpreters dispatching on
  an integer tag, not on RTTI.
- Boehm, Atkinson and Plass, *Ropes: an Alternative to Strings*, Software — Practice and Experience
  25(12), 1995 — the alternative considered and rejected in §3.
- Nystrom, *Crafting Interpreters*, ch. 14 — "A Virtual Machine"; the bytecode step recorded as
  deferred in §2.
