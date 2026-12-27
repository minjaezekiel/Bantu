# Changelog

All notable changes to the Bantu programming language are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/), and this project adheres to [Semantic Versioning](https://semver.org/).

> **Searchable tags:** every entry below is prefixed with `[feature]`, `[bug fix]`, or
> `[patch]` so you can grep the log, e.g. `grep '\[bug fix\]' CHANGELOG.md`.

## [Unreleased]

### Added

- **[feature] `bonnx` phase O2 — the ONNX schema subset (`bonnx/schema.b`).** `ModelProto`,
  `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto` and `ValueInfoProto`,
  hand-written against O1's wire reader with the field numbers as literals so they can be
  checked against `onnx.proto3` by eye. `onnx.load(path)` returns a model of plain dicts and
  lists with its weights already f32 and already shaped. Four properties it gets right on
  purpose: **fields may arrive in any order**, so a tensor's payload is decoded after the
  message loop rather than inside it — `raw_data` cannot be read without `data_type` and
  `dims`, and protobuf does not promise those came first; **packed is a hint**, so every
  repeated numeric field reads the packed form, the scalar form and a packed field split
  across several occurrences of its tag; **`AttributeProto.type` is advisory** and presence
  decides, because exporters have shipped files that leave it unset; and **what cannot be
  represented refuses by name** — float16 does not silently widen, external data does not
  become zeros, and the message says which file it wanted. `graph.input` is what the caller
  must feed, with IR≤3's initializer-shadowed entries removed, and `graph.input_all` is the
  file verbatim. A duplicate initializer name raises rather than letting one layer take
  another's weights. 156 feature and refusal assertions in `tests/bonnx_schema_test.b`, plus
  a tier-4 `tests/bonnx_schema_stress.b` covering a ~100 MB model, a 1,000-node graph, every
  truncation of a model, and 200 random byte strings.

- **[feature] `bonnx` phase O1 — the protobuf wire reader (`bonnx/wire.b`).** The first
  piece of ONNX import: varints, tags, wire types 0/1/2/5, length-delimited regions and
  weight payloads. It knows nothing about ONNX — no field numbers, no message names — which
  is what lets O2's schema be hand-written against a reader whose own tests are exhaustive.
  87 feature assertions in `tests/bonnx_wire_test.b`, 20 more in
  `tests/bonnx_wire_stress.b`.

  Three things it does that a weekend protobuf reader does not:

  - **A 64-bit varint is decoded in two 32-bit halves**, because a Bantu number is a double
    and only its low 53 bits are exact. Values that do not fit are **refused by name**, not
    rounded. A negative `int64` arrives as a ten-byte varint and its two's complement is
    undone in those halves, so `-1` reads back as `-1` rather than as 2⁶⁴−1 rounded.
  - **Unknown fields are skipped by wire type, and a skipped varint is never decoded.**
    ONNX gains fields with every opset; a reader that fails on an unrecognised field number
    breaks on next year's exports. Refusing to *skip* a field because its value would not
    fit in a Bantu number would be the same bug wearing a different hat. The test injects a
    field of every wire type — including a varint above 2⁵³ — and asserts the message parses
    identically.
  - **A region is containment, not advice.** A length-delimited field yields a sub-cursor
    that shares the buffer and narrows its own end, so a malformed length is caught rather
    than trusted, and entering a nested message costs nothing.

  Measured on an i7-9750H (`tests/bonnx_wire_stress.b`):

  | | |
  |---|---|
  | 10M-parameter tensor, parsed and loaded | **46 ms**, 870 MB/s, 40 MB resident as f32 |
  | 100 MB model — 160 tensors, 2,000 nodes, 12,802 fields | **493 ms** |
  | of which header work / weights | 450 ms / 43 ms |

  **So no `pb_` native family** (`bonnx-suite/DECISIONS.md` O6) — but the architecture doc's
  reason for expecting that is *wrong*, and that is the more useful half. It predicted the
  per-field Bantu work would be trivial next to the blobs; the field work is **~91 %** of the
  load. The decision stands on "half a second for 100 MB is fast enough", not on the
  prediction. Within the module, one-byte fast paths in `varint()`, `tag()` and `skip()`
  (under 128 is most of a protobuf file) plus inline byte reads took it from 110 µs a field
  to 35 µs — **3×, with nothing native.**

### Fixed

- **[patch] A test suite passed six assertions against a stranger's server.**
  `sua_udp_server_test.sh` started its server and slept, without checking that it
  had bound. A stale server left on port 39261 by an earlier run answered every
  datagram, six functional assertions passed against someone else's process, and
  only the log check failed — which reads exactly like a defect in sua's UDP
  handler-error reporting, and is not one: that reporting works, at
  `evaluator.hpp:4450`. It now waits for its own `[UDP] serving` line and, if it
  never comes, says the port is in use and prints the bind error. Its six sibling
  suites (`sua_memory_test.sh` and friends) have always had this guard; this was
  the one server-starting suite without it.

- **[patch] The two `one_taylor_*` shell suites failed instead of skipping on a
  build without libsodium.** The backend cannot start without
  `privacy.encryptField`, so every assertion failed for one reason. They now
  probe `sodium_available()` and skip with the rebuild command, in the same words
  `tests/one_taylor_privacy_test.b` already used for the same build fact. CI is
  unaffected: its `linux-sodium` job builds `BANTU_SODIUM=1`, where the probe
  returns true and the suites run.

- **[patch] A dict key cost more than a function call, and every dict literal was built
  twice.** Found by profiling bonnx's ONNX reader, where the schema layer measured only 1.35×
  the bare wire walk underneath it — the shape of "the primitive is slow". It was: one key in
  a dict literal cost ~0.55 µs against 0.49 µs for a whole interpreted function call, so an
  eight-key dict cost 4.7 µs to build. Two causes. `BantuOrderedMap` built its hash index
  **from the first key**, paying an `unordered_map` node allocation and a second heap copy of
  the key string on every insertion — so a three-key cursor allocated six times; the index is
  now built only once a map passes 16 entries, and below that a linear scan over the
  contiguous vector is both faster and allocation-free, with iteration order (the reason the
  type exists) untouched. And `evalDict` ended `return Value(std::move(obj));` where the only
  constructor that could bind to it took `const ObjectMap&`, so **the move moved nothing and
  the whole map was copied** — every key string and every 208-byte `Value` — and then
  destroyed; there is now a `Value(ObjectMap&&)` overload, and `evalDict` reserves the key
  count it already knows. Interleaved against the previous binary: an eight-key dict 10.84 µs
  → **1.70 µs**, a two-key protobuf tag 3.26 → **1.02 µs**, a three-key cursor 4.85 →
  **1.24 µs**, and the ONNX schema walk over 28,104 fields **1.41× faster** end to end. This
  is every dict in every package: arctic's column maps, bkit's estimator state, btorch's
  `state_dict`, sua's request and response objects. `benchmarks/dictcost.b` and
  `docs/interpreter-performance.md` §9.

- **[patch] A string was copied every time it was read, so holding a large one was
  quadratic.** `Value` carried its string payload by value and `evalVariable` returns a
  `Value` copy, so **every mention of a string variable deep-copied the whole string**. Any
  program holding a model file, an image, an HTTP body or a checkpoint paid the buffer's
  size per access. `benchmarks/bigstring.b`, the same operations against a 4 KB buffer and
  a 16 MB one — 4,096× the bytes:

  | operation | 4 KB | 16 MB before | 16 MB after |
  |---|---:|---:|---:|
  | `$z = $buf` | 0.6 µs | 7,201 µs | **0.5 µs** |
  | `ord(substr($buf, $i, 1))` | 2.0 µs | 4,623 µs | **2.5 µs** |
  | `f($buf)`, body only `len($s)` | 1.9 µs | 13,858 µs | **2 µs** |
  | `len($buf)` — the control, already no-copy | 0.75 µs | 0.5 µs | 0.5 µs |

  Reading one byte out of a 16 MB buffer cost **4.6 ms**; out of a 100 MB model it would
  have been ~29 ms, which is what made `bonnx` O1 impossible to write in Bantu. The payload
  is now **copy-on-write**: strings over 32 bytes share a buffer and duplicate only when
  written to, and strings at or below 32 stay inline exactly as before.

  **The threshold is not decoration.** A first version shared unconditionally and made every
  short string ~230 ns dearer, because small-string optimisation stores up to 22 bytes
  inside the string object — so copying `"abc"` allocated nothing while sharing it allocated
  a control block. `$z = $k + "b"` went 232 ms → 381 ms. The guard rows of
  `benchmarks/bigstring.b` exist for that and caught it; with the threshold every
  short-string row is within ±7 % of the arithmetic control.

  **Promotion happens on write, never on read**, which is a correctness requirement and not
  a preference: `sua` runs each connection's handler on its own detached thread, so two
  threads can read the same global string at once, and a version that promoted on first copy
  would have had both of them move out of the same buffer. A string built by appending
  promotes when it outgrows the threshold, by *moving* its bytes.

  Semantics are unchanged and `tests/lang_string_cow_test.b` (73 assertions) is what says
  so — value semantics at four lengths either side of the threshold, through dicts, lists
  and function parameters, plus `$s = $s + $s`, which is the case that pins the one
  reordering the fix needed: the in-place append peephole now detaches *after* reading its
  operands. On the old binary that file fails 4 of its complexity assertions and passes all
  69 semantics ones.

  Full account, including what it deliberately does not fix (`listVal` has the same shape):
  `docs/interpreter-performance.md` §8.

- **[patch] `nd_frombytes` no longer copies the buffer it was handed.** It did
  `buf = a[0].stringVal`, so loading a 40 MB tensor moved it twice before a single element
  was decoded. With the payload copy-on-write the argument is free to pass, and this was the
  only remaining copy on that path.

- **[patch] `TCP_NODELAY` is now set on every accepted connection.** It was set in exactly
  one place in the tree — the event loop's internal wakeup socketpair — and never on a socket
  either server accepts. Both accept paths now set it: the sua server's in `evaluator.hpp`
  and the relay/signalling server's in `server.hpp`. `<netinet/tcp.h>` is included explicitly
  rather than arriving transitively through `<sys/socket.h>`, which is not guaranteed.

  **This is defensive, not a speedup, and the measurements say so.** A minimal C control
  server on an Android device, same generator, same device, back to back, 8 keep-alive
  connections:

  | Control server | req/s | p50 | p90 |
  |---|---:|---:|---:|
  | Two writes per response, Nagle on | 9–49 | 124–853 ms | 344–4107 ms |
  | Two writes per response, `TCP_NODELAY` | 1,713–2,221 | 1.43–1.90 ms | 3.21–5.84 ms |
  | One write per response, Nagle on | 2,856–5,507 | 0.89–1.29 ms | 1.43–1.90 ms |

  Nagle is catastrophic for a server that writes a response in two pieces, and costs nothing
  for one that writes it in a single piece. **Bantu already writes it in a single piece.**
  Every byte a handler produces — HTTP response or `sua.ws.send` frame — goes through
  `bantuConnWriteN`, which appends to the connection's `out` buffer; the event loop drains
  that buffer with one `send()` on the next writable event. Two `sua.ws.send` calls in one
  handler become one write, not two. So there was no stall to remove.

  Measured against Bantu itself, stock versus fixed, interleaved across three rounds, both
  for plain keep-alive HTTP and for a WebSocket handler deliberately sending two frames per
  message: the difference is within run-to-run noise (roughly 4–6%, with the sign changing
  between rounds). An earlier measurement that appeared to show 1.5–2.2x was drift on an
  emulator that was degrading under host load, and it did not survive being re-run on a
  healthy one.

  Keeping the change anyway: it costs one `setsockopt` per connection, and it means the next
  person who adds a second `send()` somewhere in the write path does not silently reintroduce
  a 40 ms stall. The reason to document it is that the obvious conclusion — "no `TCP_NODELAY`
  means Nagle is hurting us" — is wrong here, and the next person to find the missing option
  deserves to know why it was not the win it looked like.

- **[bug fix] A syntax error inside an included module was not reported at all.** This is the worst
  one in this release, and it was found by tripping over it. `resolveAndParse` wrapped the parse in
  a `try`/`catch` — but **the Bantu parser does not throw on a syntax error.** It recovers and
  accumulates, which is what lets one run report several mistakes, and it is why that `catch` never
  fired for the commonest failure there is. A module with a syntax error came back `ok = true` with
  an AST full of holes, and the module then ran.

  What a library author saw:

  ```
  // mod.b
  def good($a) { return $a + 1; }
  def case($pairs, $d) { return $pairs; }     // `case` is a reserved word
  ```
  ```
  [FATAL] [REFERENCE ERROR] Undefined variable: pairs (line 2, col 38)
  ```

  A variable the line plainly declares, reported against a file nobody names, while `good()` — valid,
  defined above it, and the function actually being called — never ran. The top-level script path
  has always refused this correctly, through the lint gate in `runCode()`; **included modules skipped
  that gate entirely**, so every mistake in every library produced the mystery instead of the
  message. Now:

  ```
  [INCLUDE ERROR] Parse error in '/path/to/mod.b':
                  line 2, col 5: Expected '(' after function name (got: 'case')
                  line 2, col 45: Unexpected token: '}'
  ```

  The file is named, up to five errors are listed (the point of accumulating them is to show more
  than one), and the half-parsed AST is discarded rather than executed.

- **[bug fix] A builtin the engine floor table did not know was skipped, not reported.** `bantu
  engine <dir>` derives the interpreter version a package needs from the builtins its sources call.
  The scan asked `familyFor(word)` which release first provided a name and, on `nullptr`, moved on
  — but `nullptr` means two unrelated things: a name that needs no floor because v1.3.2 already
  shipped it (`print`, `abs`, `len`), and a name that needs one that nobody wrote down. It could
  not tell them apart, so the second kind was treated as the first.

  What that cost: `bantu engine bkit` printed `floor implied: 1.4.0 (by nd)` and `[OK]` while
  listing 69 of the builtins bkit calls and **none of the eight `tree_*` kernels** its decision
  trees are built on — 41 call sites across `tree.b` and `ensemble.b`, invisible. The number was
  right by coincidence: `tree_*` first shipped in the same release as `nd`, so the maximum came out
  the same. Had those kernels landed in 1.5.0, bkit would have declared `>=1.4.0`, installed on a
  1.4.0 binary and died inside `tree.b` on `Undefined variable: tree_hist` — the exact failure the
  engine field exists to abolish.

  Fixed at the root rather than by filling in the table: the v1.3.2 baseline is now embedded in
  `engine_req.hpp` (a frozen historical fact, and an installed binary has no repository to read it
  from), the scan takes the set of builtins the running binary registers, and a called name the
  binary provides that the table cannot place lands in `SourceFloor::unplaced`. `bantu engine
  <dir>` fails on a non-empty one and says plainly that the **interpreter's** table is incomplete,
  not the package — because the package author cannot fix it. `--check-table` now also compares the
  embedded list against `builtins_v1.3.2.txt`, so the two copies cannot drift in silence. Verified
  by deleting the `tree_` entry and rebuilding: the same command that printed `[OK]` refuses and
  names all eight. Full account:
  [`docs/ecosystem-architecture.md`](docs/ecosystem-architecture.md) E26.

- **[bug fix] The package scan read one directory and stopped.** `bantu engine <dir>` derived a
  package's floor from the `.b` files at its top level only. pillow keeps six of its thirty-four
  sources in `pillow/codecs/`, so **18% of the package was never scanned** — and `codecs/png.b` is
  where the only calls to `bp_crc32` and `bp_zlib` live. pillow depends on **bplot's** native raster
  family and the tool whose whole job is to find a package's dependencies reported neither. The one
  place those names appear at the top level is three comments in `deflate.b`, which the scan
  correctly ignores, so there was no second source of evidence. Right floor, wrong reason: `bp_` is
  1.4.0 as well. `bantu engine pillow` now sees 95 builtins where it saw 91 — the two above plus
  `has_native` and `nd_all`. The walk now recurses, and deliberately does **not** descend
  into `bantu_modules` (installed dependencies, whose calls belong to them — attributing numba's
  `nd_*` to pillow would be a floor derived from someone else's code) or dot-directories, with depth
  bounded at 8 so a symlink loop cannot turn a version check into a hang. See E26 part 4.

- **[bug fix] Eleven builtins had no stated floor.** `format` and the ten `tree_*` kernels. A
  package calling one had no version it could require. Added to `families()` in
  `src/engine_req.hpp` at 1.4.0, which is where they first ship.

- **[bug fix] Two gates were written and nothing ran them.** `tests/engine_field_test.sh` and
  `tests/numba_surface_test.sh` both existed to catch exactly the two defects above, both
  reproduced in under a second, and **neither was a step in CI** — the macOS job runs a
  hand-maintained list of 25 shell suites that does not include them, and the linux job ran no
  shell suite at all. Both are now steps in both jobs (`zsh` joins the linux apt line; they are zsh
  scripts, and bash produces fake syntax errors for them rather than results). They run on both
  platforms deliberately: the two builds do not register the same set of builtins, so one behind an
  `#ifdef` or gated on libsodium is invisible to a gate that runs on one OS. See E27.

- **[bug fix] `engine_field_test.sh` checked eleven packages by name and bkit was not one of
  them** — the single package whose builtins were missing from the table. The list is now derived:
  every top-level directory holding a `package.json` whose `main` is a `.b` file, with an assertion
  that the discovery found at least ten, because a derived list that comes out empty passes every
  check after it. Twelve packages, bkit included. Its failure message also now distinguishes "the
  table is incomplete" (the interpreter's fault, which the author cannot fix) from "the declared
  floor is too low" (the author's), having previously reported the first as the second.

- **[bug fix] A C-style `for` loop silently stopped after 100,000 iterations.** `evalFor` carried
  `int safety = 0;` and looped only while `cond && safety < 100000`. There was no error, no
  warning and no diagnostic of any kind: the loop simply ended and the program carried on with
  whatever partial result it had built. `for ($i = 0; $i < 250000; $i = $i + 1)` ran 100,000 times
  and reported nothing.

  Nothing else in the language did this — `while` has no cap, `each` has no cap, and a runaway
  loop in either is the programmer's to notice, which is the only contract that can be explained.
  A silent cap is worse than no cap **and** worse than an error, because it converts an infinite
  loop, which is obvious, into a wrong answer, which is not: on a pass over a million training
  rows it would quietly drop nine tenths of the data and report success. The cap is gone;
  `tests/lang_control_flow_test.b` gained four assertions that fail on the previous binary
  (`got 100000, wanted 250000`) and pass now. Full account:
  [`docs/interpreter-performance.md`](docs/interpreter-performance.md) §7.7.

- **[bug fix] `nd_frombytes` read float32 as float64, doubling every model it loaded.** The byte
  readers were written before numba had an f32 dtype and were never revisited when it arrived, so
  the mapping table gave `"f32"` four bytes on the wire and eight in memory. The values were exact;
  the size was not. Measured on a 10M-parameter f32 payload — the shape of an ONNX initializer — a
  40 MB wire arrived as an **80 MB** array in **148 ms**, and the caller had to spend an `nd_astype`
  and a second allocation to get back the 40 MB that is the entire reason for choosing f32. It now
  arrives as **40 MB in 47 ms**: half the memory and 3.1× the speed, on a path every model load
  crosses.

  No value changes, and the test proves that rather than claiming it: `float → double` is exact and
  `double → float` of a value that came from a float returns the same float, so
  `tests/numba_bytes_test.b` reads the same payload both ways and compares `nd_tobytes` output byte
  for byte. btorch's loader already carried `if (nd_dtype($arr) != $dt) { nd_astype(...) }` as a
  guard; that cast is now a no-op instead of a doubling. **i32 still reads as i64 and must** — numba
  has no i32 dtype — and f64 is untouched; both have guard assertions. This was the real blocker
  behind `bonnx-suite/ROADMAP.md`'s "blocked on stage 1 item D2 (f32)", which had been stale since
  f32 shipped. Full account: [`numba-suite/DECISIONS.md`](numba-suite/DECISIONS.md) N47.

- **[bug fix] pillow depended on that defect in four places, and the corpus caught all four.**
  Worth recording as the other half of the fix above. pillow narrows to float32 in three helpers,
  because C Pillow computes F-mode arithmetic in `float` where we compute in f64 — and all three
  did it by writing four bytes and reading them straight back, which worked precisely *because*
  `nd_frombytes(.., "f32le")` returned f64. The byte trip was the rounding and the widening in one
  step, and the helpers' own comments said so ("as f64", "as a Bantu number"). The idiom did not
  break when f32 became a storage dtype; it silently became a **different computation**, in which
  every later `nd_*` op stores its intermediate at float width and re-rounds, where Pillow rounds
  once.

  The fourth was the same shape with a different cause: `Image.frombytes` read pixel data with
  `mode.wire_elem($m)`, whose header says *"the suffix describes the FILE, not the store — in
  memory they are all i64"*. Mode F is the one mode whose file width is not its store width, and
  **nothing enforced that sentence**, so an F-mode image's entire buffer came back narrow.

  Cost, all four found in one differential run: **4** conversions that must be exact against
  Pillow, **81 of 190** filter outputs, **55** resample jobs, 17,355 differing bytes. Fixed by
  narrowing with `nd_astype(nd_astype(x, "f32"), "f64")` — which is what the comments always said,
  is **1.30× faster** (155 ms vs 202 ms at 512×512×3, having dropped a 3 MB string and a
  reshape), and is bit-identical on every value — and by materialising `frombytes` to
  `mode.dtype($m)`. All three suites are green and still byte-exact against Python Pillow's own
  corpus, which is the point: verified against the reference rather than by re-calibrating it.

  `tests/pillow_f32_round_test.b` (22 assertions, new) now asserts both invariants directly, so
  the next change to the byte readers fails with a sentence rather than 17,355 differing bytes.
  **The general lesson** ([`pillow-suite/DECISIONS.md`](pillow-suite/DECISIONS.md) PW23): an idiom
  whose correctness rests on a side effect of someone else's implementation is a dependency that
  no dependency list records and no type checker sees. It survives review because the code is
  right and the comment is right, and it breaks when the thing underneath becomes *more* correct.

### Added

- **[feature] arctic reaches three capabilities it was built on and could not use.**
  `arctic.case_when(pairs, otherwise)` is vectorised `if / else if / else` per row (pandas 2.2's
  name for it; **not** `case`, which is a reserved word). `Series.where(mask, other)` is the
  two-branch form — `Series` previously had **no conditional of any kind**. `GroupBy.ngroup()` says
  which group each row is in, one value per row, numbered by first appearance.

  `col_case` and `col_group_ids` were registered, tested and documented, and reachable from nowhere
  in `arctic.b`. `col_where` was the near-miss: it *is* mentioned, by `Series.clip`, which uses it
  internally — so a name diff called it covered. For an object API a mention is not reachability,
  and measuring mentions would have closed the audit with the most-used conditional in any dataframe
  library still unreachable. `tests/arctic_surface_test.b` **23/23**, every assertion through the
  package rather than the kernel. See [`arctic-suite/DECISIONS.md`](arctic-suite/DECISIONS.md) A9.

- **[feature] `tests/package_surface_test.sh` — arctic, bkit and bplot get the gate numba has.**
  Exemptions are data with a reason each, so adding one is a deliberate edit rather than a side
  effect of adding a kernel. Its header states plainly what it cannot do: it diffs kernels against
  names a package mentions, which catches a kernel nobody mentions at all and is **not** a
  reachability check. Of the eleven kernels it found, arctic's two needed API (above), and nine are
  exempt for four distinct reasons — test oracles in bkit and bplot, `bp_crc32`/`bp_zlib` which are
  production code **in pillow**, and `bp_png_save`, a redundant path measured at 433 ms against
  `bp_png` + `writefile`'s 433 ms rather than assumed. Both failure directions were verified by
  breaking the exemption list on purpose. [K92], [BP39]

- **[feature] `np.conv2d`, `np.conv2d_dw`, `np.conv2d_dx` — the direct convolution reaches the
  package surface.** The three kernels had no wrapper in `numba.b`, so the fastest convolution in
  the repository (forward **3.65x** over `im2col` + `matmul`, `dw` **7.95x**, `dx` **5.08x** at
  G2's shape on 12 threads, and bit-identical to it) could only be called by naming the raw
  builtin and bypassing the package. Each wrapper defaults stride to 1, padding to 0 and dilation
  to 1, so `np.conv2d($x, $w)` is the common call where the builtin takes eight arguments — which
  is the whole reason the façade is Bantu rather than a table of aliases.
  `tests/numba_conv2d_test.b` 109 → **114**, the new assertions bit-comparing each wrapper against
  the raw builtin and against its own defaults. See
  [`numba-suite/DECISIONS.md`](numba-suite/DECISIONS.md) N46 and the new *Convolution* section of
  [`docs/numba.md`](docs/numba.md).

- **[feature] `tools/differential_regression.sh` — does the new interpreter still answer what the
  old one answered?** A suite says the new build passes its own assertions; it does not say that a
  program written against an *older* interpreter still behaves the same, because a suite only
  checks what somebody thought to assert. This runs the same programs under two interpreters and
  compares their output byte for byte, with wall-clock timings, throughput figures, temp-directory
  names and the invoked path normalised away and nothing else. **The baseline comes out of git** —
  `bantu` is tracked, so every commit carries the interpreter that shipped with it and there is no
  old source to rebuild. Its exit status is the number of programs whose output changed, so it can
  gate a commit. Over 161 programs the interpreter work below left **151 byte-identical and changed
  10**, every one of them accounted for in
  [`docs/interpreter-performance.md`](docs/interpreter-performance.md) §7.8 — including one that is
  a limit of the method rather than a change: a sample that resumes from its own checkpoint cannot
  be compared by running it twice.

### Performance

- **[patch] The interpreter is 1.33×–1.93× faster, across every hot path there is a benchmark
  for.** `docs/interpreter-performance.md` §4 left two costs unfixed and set one condition —
  *"only on a concrete measured wall"*. A `sample` profile of a bare arithmetic loop supplied it:
  the single largest non-idle leaf in the whole interpreter was `std::__murmur2_or_cityhash`,
  ahead of `Value`'s copy constructor, ahead of `evalNode`, ahead of the allocator. Second, and
  never previously called out, was a `shared_ptr` allocation per turn of a loop whose body
  declares nothing.

  - **Names are interned to a dense `uint32` by the parser**, and an `Environment` is keyed on
    that instead of on `std::string` (`names.hpp`). Nothing hashes a string at run time;
    `std::hash<uint32_t>` is the identity function, so a lookup is a mask and a pointer chase and
    the comparison on the hit is an integer compare. Every operation keeps a string form that
    interns and delegates, so the ~200 native-builtin registration sites are unchanged and the two
    forms cannot drift — there is one implementation.
  - **Scopes come from a pool.** Every `if` body, loop body and function call used to be a
    `make_shared<Environment>`: a control block, two containers and a cycle-collector
    registration, per block entered. A scope now returns to a `thread_local` pool when its
    `use_count()` is 1 — proof that no closure, object or bound method kept it — and comes back
    out emptied and re-parented, allocating nothing. Reuse is *safer* than what it replaces, which
    destroyed the scope every iteration and dangled any raw pointer into it.
  - **`Environment::get` returned a 208-byte `Value` by value** — a `std::string`, a
    `std::vector`, a `std::function` and four atomic refcount bumps, to read a number. It returns
    a pointer now. The function-call path also asked five scope-chain questions and made three
    such copies per call to decide whether to propagate `this`; it asks one per side and copies
    nothing until there is something to copy.

  - **`evalCall` asked three scope-chain questions before it called anything** — a walk to see
    whether the name shadowed one of six list mutators (the walk came *first*, the name test
    second, so every call in the language paid it), then `has()` followed by `get()` to see whether
    the name was a class, which is two more walks and a 208-byte copy to read one bit. The six
    integer compares come first now and one `findId` answers the class question. This is what lifts
    the call-heavy rows: `fib(24)` 1.30× → **1.64×** with nothing else changed.

  Paired and alternating, best-of-five, both binaries in the same run: 500k unary negation 232 →
  **120 ms** (1.93×), 1M arithmetic while loop 514 → **292 ms**, `fib(24)` 176 → **107 ms**, 200k
  list index read 118 → **73 ms**, 50k dict set 46 → **29 ms**, 100k string concat 41 → **25 ms**.
  The first attempt at this comparison ran while a test suite was going in the background and
  reported the new binary as *slower*, which is how the harness earned its pairing. §7.

- **[bug fix] `numba_conv2d_test.b`'s speed gates measured the machine, not the kernel.** A flat
  `> 2×` floor for the direct forward, written on a 12-thread machine, measured **1.748× on a
  4-core CI runner** and went red for a kernel working exactly as designed. The reason is in the
  win itself: the composed path is bound by `im2col`'s 151 MB of write-then-read-back, so the more
  bandwidth there is to waste the more there is to save — **1.27× at one thread, ~1.75× at four,
  4.95× at twelve.** The floors are now thread-aware: one that holds at any thread count (1.1× for
  the forward, 1.4× for each gradient, all well under the single-thread measurements) plus the
  strong ones (2.5× / 4× / 3×) only where there are ≥8 threads to show them. Still decisive — the
  regressions these exist to catch are 0.27×, 0.70× and 0.50×, not marginal.

- **[bug fix] CI was red on Linux and macOS, in six places, none of which were the thing under
  test.** `gh` could not read the job logs (they need admin auth), so each was reproduced locally
  from the annotations.

  **1. `pillow/resample.b` ran the resize passes in the wrong order, and the comment explaining why
  was wrong too.** Each pass rounds to the mode's precision, so which runs first is part of the
  answer. The code chose, attributing the rule to Pillow:

  ```
  horizFirst = !((inH - outH) > 0 && (inH - outH) > (inW - outW) * 2)
  ```

  Pillow has no such rule — `ImagingResample` resizes width into a `[outW, inH]` intermediate and
  then resizes that vertically, unconditionally. The predicate only fires when one axis shrinks
  while the other grows, and the differential corpus has exactly one such geometry — **7×5 → 13×3**,
  the height losing 2 rows while the width gains 6 — so it broke that one job and left the other
  350 alone: **28 red assertions** (4 convolution filters × 7 modes, identical in every mode
  including `I` and `F`). Now unconditionally horizontal-first: **378 of 378 byte-identical**, and
  the `thumbnail` differential in `pillow_geometry_test.b` goes green with it. The fixtures were the
  ground truth the whole time — re-generated under Pillow 12.3.0, all 378 reproduce exactly.
  Horizontal-first is also *not* the cheaper order when an axis grows; it is the order Pillow uses,
  and byte-identity with Pillow is the package's contract.

  **2. `tests/pillow_jpeg_test.b` assumed a scratch directory existed.** `/tmp/pillow-jpeg-test/`
  read as a constant for as long as the author's machine happened to have it lying around; on any
  fresh checkout the first `Image.save` threw `Cannot write file` and took the suite down. Now
  created with `sua.fs.mkdirp`.

  **3. `tests/one_taylor_privacy_test.b` hard-failed on a binary without libsodium.**
  `privacy.encryptField` is XChaCha20-Poly1305 and `crypto.b` fails closed — correctly — but a
  throw at the top level produced `[FATAL] crypto: encryption not available` on both jobs that
  build the default binary. The encryption-dependent suites are now wrapped and skipped there (8
  assertions instead of 39), and the `linux-sodium` job names this file so the other 31 **still run
  on every push**. A skip that no job un-skips is a fake-green, which is the trap that job already
  exists to avoid.

  **4. `tests/sua_workers_test.sh` asserted a Linux kernel guarantee on macOS.** On Linux each
  worker has its own `SO_REUSEPORT` listener and the kernel load-balances accepts, so ">1 worker" is
  a promise. On macOS the workers share one listening socket and all block in `accept`, so which
  wins is a thundering-herd race. Opening the 16 WebSocket clients concurrently makes spreading
  likely on a many-core machine — but a 3-core runner cannot put 16 connects in flight, the race
  stays uncontended, one worker takes all 16, and two assertions went red for a property macOS never
  offered. Now asserted on Linux, reported elsewhere, and the dependent "broadcast crossed the
  worker boundary" is skipped when there is no boundary to cross. Unchanged: every client must still
  receive the broadcast, and ids must still be unique across workers. Also fixed
  `expect = max(2, min(WANT, cores))`, which demanded two workers even when one was asked for.

  **5. `tests/webrtc_chat_stress.sh` assumed a generous descriptor limit.** Each of 300 peers costs
  one fd in the server and one in the driver, both inheriting the shell's soft limit — 1,048,576 on
  a dev machine, **256** on a macOS runner, so peer ~250 got `ECONNREFUSED` and "every peer was
  accepted" blamed the room code. It now raises the soft limit toward the hard one and **scales the
  peer count to what it actually got**, printing what it chose (96 peers under a 256-fd limit). It
  also refuses to run when the port is already listening, because the health probe cannot tell a
  fresh server from a stale one and would otherwise drive the wrong process.

  **6. `docs/numba.md`'s file-I/O example could not run.** `run_doc_examples.sh` executes a doc's
  `bantu` blocks in reading order as one program; this one wrote a 2×2 `$a` to `weights.bin` and
  read it back as `[3, 4]` — 32 bytes against 96 — and referenced a `model.btw` that never exists.
  The block is now self-contained and demonstrates `byteOffset` against a file it writes itself.

- **[patch] CI could not report a `[FATAL]`, so three of the failures above were undiagnosable from
  the API.** The suite steps ran each failing test a *second* time to collect lines matching `FAIL`
  — which meant a non-deterministic failure could pass on the re-run and report no reason at all,
  and a crash, which prints no such line, produced nothing but `did not report ALL GREEN`. Job logs
  need admin auth to download, so annotations are the only channel that works from the API and they
  have to carry the cause. Each test now runs **once**, and the annotation falls back through
  assertions → `[FATAL]`/`[RUNTIME ERROR]`/`[FILE ERROR]`/`[PARSE ERROR]` → the output tail, so a
  red build is never bare.

  The first cut of that was **worse than what it replaced**, and the fix is the interesting part:
  GitHub runs `run:` steps with **`bash -e`**, a crashing suite exits non-zero, and an empty `grep`
  returns 1 — which `diag="$(grep …)"` propagates. So the step *died at the first non-green test
  before emitting a single annotation*, and run 56 reported nothing but `Process completed with
  exit code 1`. The original code was accidentally safe because every such command sat inside an
  `if` condition, where `-e` is suspended. Now explicit: `|| true` on each tolerated failure, `if`
  blocks instead of `[ -z … ] && x="$(…)"` (where the assignment *is* the command after the final
  `&&`, so `-e` applies), and both step bodies extracted from the YAML and run under `bash -e`
  against deliberately broken suites — one asserting, one crashing, one silent — before pushing.

### Added

- **[feature] `nd_conv2d_dw` / `nd_conv2d_dx` — the two backward convolutions, and the routing
  they delete.** `nd_conv2d` made the forward direct, but a training step still paid `im2col`'s
  full cost, because the composed backward needs the `cols` a direct forward skips: `dW = Gᵀ·cols`
  rebuilds it. So `bt.conv2d` had to **route around its own forward kernel** whenever a gradient
  was wanted. **That branch is gone.**

  | 32→32 conv, 64×64, batch 16 | 1 thread | 12 threads |
  |---|---|---|
  | `dW` composed (`Gᵀ·cols`) | 340 ms | 316 ms |
  | `dW` direct | **178 ms (1.91×)** | **28 ms (43.1 GFLOP/s, 11.3×)** |
  | `dX` composed (`col2im(G·Wmat)`) | 364 ms | 219 ms |
  | `dX` direct | **178 ms (2.04×)** | **34 ms (35.5 GFLOP/s, 6.4×)** |
  | a full training step | — | 512 → **184 ms (2.78×)** |

  **Bit-identity is again the gate, and unlike the forward's it is not free.** The forward got the
  summation order for nothing: `im2col`+GEMM sums over `k = ci·KH·KW + kh·KW + kw` ascending, which
  is what `ci`/`kh`/`kw` loops do anyway. The backward's order had to be read off the code. `dW`
  agrees — `Gᵀ·cols` contracts over `(n, oh, ow)` ascending and `(kh, kw)` indexes *different*
  accumulators that never interact. `dX` **disagrees**: `G·Wᵀ` completes an inner sum over `co`
  before `col2im` adds it to the pixel, while a fast kernel wants `co` outermost. So
  `nd_conv2d_dx` runs its kernel taps **backwards** — `kh`, `kw` descending, which makes `oh`, `ow`
  ascend, exactly `col2im`'s order — and recovers the `co` sum in a 4.6 KB L1 accumulator.

  Gated by `nd_tobytes` equality against `nd_matmul` + `nd_col2im`/`nd_im2col` over ten geometries
  at every thread count, **including a gradient that has been through a `relu`**, because a
  post-ReLU gradient is full of exact zeros and that is where the three signed-zero skip deviations
  live. `tests/numba_conv2d_test.b` 49 → **102** assertions; `tests/btorch_conv_test.b` asserts both
  gradients bit-equal to the composition they replaced.

  **`dW` took three loop orders, and the first two were slower than the path they replaced** (430 ms
  = 0.70×, then 679 ms = 0.50×). `ow` innermost is a *reduction into a scalar*, which cannot be
  vectorised or even pipelined without reassociating it — and reassociation is what bit-identity
  forbids. Putting the nine taps innermost gave nine independent chains but moved the accumulators
  out of registers into L1. What works is unrolling over `co`: four accumulators in named scalars,
  four independent chains, one load of the `x` row feeding all four. The sharper lesson:
  **bit-identity costs no performance, but it dictates which axis you may unroll** — reassociation
  is forbidden, interleaving independent *outputs* is free. Design: `docs/generative-architecture.md`
  §G2b, written before the code.

- **[feature] `nd_conv2d` — a direct convolution that never builds the column matrix, and is
  bit-identical to the one that did.** Convolution is every layer of a generator and of a
  discriminator, and it ran at **6.2 GFLOP/s where plain GEMM did 31.6**. The cause was never the
  arithmetic but manufacturing its operand: `im2col` writes and reads back **151 MB** to perform
  1.21 GFLOP at a 32→32 64×64 batch-16 layer.

  | | 1 thread | 12 threads |
  |---|---|---|
  | `im2col` + GEMM | 362 ms (3.3 GFLOP/s) | 218 ms (5.5 GFLOP/s) |
  | `nd_conv2d` | 286 ms (4.2 GFLOP/s) | **44 ms (27.5 GFLOP/s)** |

  Convolution now runs at **87% of GEMM's rate** on the same threads, against 18% before.

  **It is bit-identical to `im2col` + `matmul`, by design rather than by luck.** `im2col`+GEMM sums
  each output over `k = ci·KH·KW + kh·KW + kw` monotonically ascending, and the kernel's loops are
  `ci`, then `kh`, then `kw` — so only *whether the operand is materialised* changes, not the order
  it is summed in. The gate is therefore an exact byte comparison over ten geometries (padding,
  stride, dilation, 1×1, asymmetric in every axis, kernel-equals-input, stride-past-kernel) and at
  every thread count. No trained number moves: the MNIST CNN's **98.98%** stands without retraining
  and a saved checkpoint still predicts bit-identically. A tolerance loose enough to pass would have
  been loose enough to hide a transposed weight.

  **The first implementation was 3.7× SLOWER than the path it replaced**, which is the finding worth
  keeping. Written output-stationary — one accumulator per output, walking `Cin·KH·KW` taps inside —
  it measured 403 → 1509 ms: each output touches `Cin` channel planes 32 KB apart, so every tap is a
  fresh cache line and nothing vectorises. **Avoiding the 151 MB bought less than the locality it
  cost.** Putting the taps outside and the spatial sweep inside makes the inner loop
  `y[oh][ow] += wk · x[ih][iw]` over a contiguous span — an AXPY — and leaves the summation order
  untouched, because `k` becomes the outer loop. *"Direct convolution" is not the design; the loop
  order is.*

  Threaded over `(n, co)` planes, each writing output no other touches, with the plane count a
  function of the shape alone — so the answer does not move with the thread count, the standard
  `nd_matmul` is held to. The output is `[N, Cout, OH, OW]` written directly, which also removes the
  closing `permute` (a 16 MB copy at that shape).

- **[feature] `btorch.conv2d` routes to the direct kernel when no gradient is needed.** Because a
  training step got *slower*: the composed path's `cols` is an autograd node, so the forward
  materialises it and **the backward reuses it** — skip it in the forward and `dW = Gᵀ·cols` rebuilds
  it, paying `im2col`'s full cost plus the direct forward (513 → 603 ms). So the direct kernel serves
  the no-gradient case (**4.6×**: 212 → 46 ms) and the composed path serves training (unchanged:
  523 vs 525 ms/step, interleaved). Inference, `no_grad` and a frozen generator sampling images take
  the fast path; nothing regresses.

  Routing is safe *because* the two paths are bit-identical in the output **and in both gradients** —
  it cannot change an answer, only a cost. `conv2d_direct` and `conv2d_im2col` are both public so the
  gates compare them without going through the routing, and `conv2d_direct`'s hand-written backward —
  the one `conv2d` deliberately did not have while it was a composition — is gradchecked against
  central differences and asserted bit-equal to the composition it replaced. The two **backward**
  convolutions are the next step; until they land, the routing is what keeps training honest.

  `tests/numba_conv2d_test.b` (**49 assertions**) and `tests/btorch_conv_test.b` 119 → **133**.

---

## [1.4.0] — 2026-10-17

The **"Systems & Data" release**: a complete filesystem namespace, Python-style string
formatting, and the formal publication of the "Phase 6" body of work — a cycle collector,
refcounted class instances, a from-scratch raster backend that produces byte-identical PNGs
on Linux/macOS/Windows, `numba` (native n-d arrays), `arctic` (DataFrames), and `bplot`
(matplotlib-style charts). v1.4.0 promotes the long `## [Unreleased]` section below to a
numbered release and ships two new headline features on top of it.

### Added — NEW in v1.4.0

- **[feature] `sua.fs` — a complete filesystem namespace.** Twenty-six native builtins for
  path and directory work, complementing the v1.3.0 file I/O (`open`/`read`/`write`):

  ```bantu
  sua.fs.mkdir("/tmp/app/data")            // or mkdirp for recursive
  sua.fs.writefile("/tmp/app/data/cfg.json", "{...}")
  $files = sua.fs.readdir("/tmp/app/data") // list of names
  $info = sua.fs.stat("/tmp/app/data/cfg.json")
  print($info.type)                        // "file"
  print(str($info.size))                   // byte count
  sua.fs.copy_rec("./site", "./backup")    // recursive copy
  sua.fs.rmdir_rec("/tmp/app/data")        // rm -rf
  print(sua.fs.join("var", "log", "app.log"))
  print(sua.fs.abspath("../x.b"))
  ```

  Full method list: `exists`, `stat`, `mkdir`, `mkdirp`, `rmdir`, `remove`, `rmdir_rec`,
  `rename`, `copy`, `copy_rec`, `readdir`, `listdir`, `cwd`, `chdir`, `tempdir`,
  `abspath`, `basename`, `dirname`, `join`, `split`, `readfile`, `writefile`,
  `appendfile`, `readfile_bytes`, `writefile_bytes`, `chmod`. Cross-platform (POSIX +
  Windows). Covered by `tests/fs_test.b` (61 assertions, ALL GREEN).

- **[feature] `format()` — Python-style string formatting.** A new builtin with positional,
  auto-positional, and keyed placeholders, plus `{{`/`}}` escapes:

  ```bantu
  format("Hello, {}!", "World")                          // "Hello, World!"
  format("{0} + {0} = {1}", "1", "2")                    // "1 + 1 = 2"
  format("{name} is {age}", {"name": "Ada", "age": 36})  // "Ada is 36"
  format("literal {{braces}} here")                      // "literal {braces} here"
  ```

  Bad formats (unbalanced braces, missing keys, out-of-range indices) raise a clear
  `RUNTIME_ERROR`. Covered by `tests/format_test.b` (21 assertions, ALL GREEN).

### Added — Phase 6 body of work (formally released in v1.4.0)

The features below were developed on the `main` branch since v1.3.2 and are now formally
published as part of v1.4.0. They were previously documented under `## [Unreleased]`.

- **[feature] Deterministic threading for the array kernels — `nd_set_threads(n)`, opt-in, default 1.**
  The whole value rests on one property: the answer does not depend on how many threads computed it.
  Not "agrees to a tolerance" — **bit-identical**, asserted with exact equality at 1, 2, 3, 4, 8 and
  16 threads. Floating-point addition is not associative, so chunk *boundaries* are a function of
  the data's shape alone and never of the thread count, and each chunk writes output no other chunk
  touches. Also `nd_get_threads()` and `nd_hardware_threads()`; `nd_set_threads(0)` adopts the
  hardware count.

  Measured, 10-core machine: **`nd_matmul` 1024³ f64 5.95 → 30.25 GFLOP/s (5.09×)**; `nd_exp` at 1M
  elements 4.8×, `nd_log` 5.5×, `nd_power` 5.1×, `nd_tanh` 4.5×; the MNIST MLP epoch 18.3 → 11.7 s
  (1.56×, because matmul is only ~35–40% of it).

  **Only the ops with work to share are threaded.** `nd_add` is 0.83× on six threads at a million
  elements — one core already saturates the memory bus, so the handshake is pure cost — and `sqrt`
  and `divide` win only inside a band whose edges are one machine's cache sizes. The cost class is
  declared next to each functor and defaults to CHEAP, so a new ufunc is sequential until somebody
  measures it: the failure mode of forgetting the tag is "no speed-up", never "slower".

  A caller that finds the pool busy **runs the region itself** rather than blocking, which is what
  makes this safe under `sua` (every connection's handler is its own thread). Nesting does the same,
  so a threaded kernel calling another cannot deadlock or oversubscribe.
- **[feature] `bantu engine`** — what this binary provides, the native-family floor table, and the
  grammar an older parser rejects. `bantu engine <dir>` computes the floor a package needs from its
  own sources; `--check-table` asserts every builtin has a stated floor.
- **[feature] `bkit`, classical machine learning in scikit-learn's shape** — in progress, written
  in Bantu on numba's kernels. So far: the estimator protocol
  (`fit`/`predict`/`transform`/`get_params`/`set_params`/`clone`, with `fit_transform`, `score` and
  `_check_fitted` provided), `Pipeline` with `step__param` addressing and a deep `clone()`, and
  eleven preprocessing transformers — `StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `MaxAbsScaler`, `OrdinalEncoder`, `OneHotEncoder`, `LabelEncoder`, `SimpleImputer`,
  `PolynomialFeatures`, `Normalizer`, `Binarizer`; model selection: `train_test_split`,
  `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, `cross_val_score`,
  `cross_validate`, `GridSearchCV` and `RandomizedSearchCV`; and metrics: the classification set
  from one confusion matrix (`accuracy`, `precision`, `recall`, `f1` per class and
  micro/macro/weighted, `classification_report`), tie-handled `roc_curve`/`roc_auc_score`/
  `precision_recall_curve`/`average_precision_score`, a clipped `log_loss` and `brier_score_loss`,
  the regression set (`MSE`, `RMSE`, `MAE`, `R²`, `MAPE`, explained variance), and `ndcg_score`
  and `mrr_score`; and linear models: `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`,
  `LogisticRegression` (binary IRLS, multiclass one-vs-rest) and mini-batch `SGDRegressor`/
  `SGDClassifier`.

  `metrics.b` depends on nothing but numba, so a user who wants `f1_score` does not import a
  gradient booster to get it. **No linear model forms `XᵀX`**: the Gram matrix squares the
  condition number, and on a degree-9 polynomial design the normal equations came out a million
  times less accurate than `lstsq` on the design matrix — 2.8e-3 of coefficient error against
  1.2e-9 — for 34 ms saved once per fit. A 20,000 × 20 least-squares fit takes 31 ms.

  A 100,000 × 20 `fit_transform` takes 75 ms; a 50,000-row shuffled 5-fold split takes 13 ms.
  Reproducibility comes from `nd_seed` alone — no estimator or splitter carries its own RNG state —
  and splitters return index arrays rather than copies, so a 5-fold split of a large matrix copies
  nothing and its invariants ("no group in two folds", "every row tested once") are checkable.
  Every estimator's conformance to the protocol is asserted in one table-driven test, because a
  protocol with eleven implementers fragments silently.

### Deprecated

- **[patch] `btorch.datasets.accuracy` is deprecated** in favour of
  `bkit.metrics.accuracy_score`. It still works and is **not** delegated: btorch is 1.0.0 and
  gated on MNIST accuracy, bkit is 0.x and changes every phase, so delegating would let a bkit
  release break a btorch install. A differential test asserts the two agree on the same inputs —
  that, rather than a shared implementation, is what keeps them from drifting.

### Added

- **[feature] A new native family: `tree_*`, ten builtins for histogram-based decision trees.**
  `tree_bin`, `tree_hist`, `tree_best_split`, `tree_partition`, `tree_predict`, plus five
  accessors onto the opaque binned matrix. These are not an optimisation: a Bantu function call
  costs 1.78 µs, and `tree_hist` on a 1M × 100 dataset touches 10⁸ cells per tree level — four
  orders of magnitude outside what the evaluator can do per element.

  **The binned matrix is an opaque handle owning a `uint8_t` buffer**, like the existing `col_*`
  and `bp_*` handles. numba's dtypes have no `u8`, and `i64` bins would cost 8 bytes a cell —
  800 MB for 1M × 100, which defeats the entire point of binning. Asserted directly rather than
  claimed: 200000×50 binned is exactly **10,000,000 bytes**. Adding a real `u8` dtype was
  rejected as scope creep — it would need the full ufunc, reduction and linalg surface for a
  dtype nobody does arithmetic in.

  `tree_` is registered in `kNativeFamilies`, so an unbound `tree_*` says it is probably a stale
  binary instead of a bare `Undefined variable`. (bkit `DECISIONS` K1, K42-K48.)

### Fixed

- **[bug fix] `json.stringify` destroyed numbers in three ways, and `json.parse` in a fourth.**
  Found while designing `bkit`'s persistence, whose container is a JSON header over a binary
  payload: the first question was whether a double survives `stringify` → `parse`. It did not.

  | | before | after |
  |---|---|---|
  | `1/3` | `0.333333` — **six significant digits** | `0.3333333333333333` |
  | `DBL_MAX` | `-9223372036854775808` | `1.7976931348623157e+308` |
  | `1e19` | `-9223372036854775808` | `1e+19` |
  | `2.2250738585072014e-308` | parsed back as **`null`** | exact |
  | `inf` | `inf` — **not JSON**, the document would not reparse | `null` |

  Each has its own cause. **Non-integral doubles** went through `ostringstream <<`, whose default
  precision is six significant digits — so a serializer was *lossy*, which is a contradiction in
  terms, and every ORM row, HTTP body and PWA payload was paying it. **Integral doubles** took a
  `(long long)` cast guarded only by `floor(x) == x`, which every integral double above 2^63
  satisfies; the cast is **undefined behaviour** there and on x86 yields `INT64_MIN`, so a positive
  double serialized as a negative integer with no error. **NaN and infinity** were emitted as the
  platform's `nan`/`inf`, which JSON has no syntax for — one non-finite value made the whole
  document unparseable, so it now serializes as `null`, as JavaScript's `JSON.stringify` does.
  And on the parse side, **`std::stod` throws `out_of_range` whenever `strtod` sets `ERANGE`** —
  which `strtod` does for a *subnormal* result, not only for overflow — so an ordinary double just
  below the smallest normal was caught and returned as `null`: a number went in and nothing came
  out.

  Serialization now uses the standard **shortest-round-trip** search — print at 15, 16 then 17
  significant digits and take the first that `strtod` maps back to the same bits, which terminates
  because 17 always round-trips for IEEE-754 double, and starting at 15 keeps `0.1` printing as
  `0.1` rather than `0.10000000000000001`. Integers still print as integers, within an explicit and
  exactly-representable int64 range test. Parsing uses `strtod` directly, accepting underflow at
  whatever precision the platform gives it and failing only on a genuine overflow to infinity.

  **The gate is a round trip, not a string comparison**: asserting on the text would pin an
  incidental formatting choice, where asserting the value comes back *equal* is the property that
  was false. And it cannot be checked by printing, because `str()` gives six significant digits
  too — `str(1/3)` is `0.333333` whether the round trip worked or not, which is this project's
  test rule 1 in its original habitat. Regression test: `tests/lang_json_test.b`, **34
  assertions**, including eight magnitudes from 1e-300 to 1e300 each perturbed in its last bit,
  both sides of the 2^63 boundary, the smallest subnormal there is, and that the fields *after* a
  non-finite one survive it.

- **[bug fix] A broadcast operand had no fast tier, and cost 3.4× the same-shape one.**
  `nd_add`, `nd_subtract`, `nd_multiply` and the rest had a vectorized path for two same-shape
  arrays and another for an array against a single value — and nothing for an array against a
  broadcast **vector**, which fell to a per-element odometer. Measured on `[16,32,64,64]` f64,
  the shape every normalization layer uses:

  | | before | after |
  |---|---|---|
  | `x * y` same shape | 5.3 ms | — |
  | `x - [1,C,1,1]` | **18.0 ms** | **4.9 ms** |
  | `[65536,32] - [1,32]` | 17.8 ms | ~6 ms |

  Strictly less memory traffic than the same-shape case and 3.4× the time. **3.7× faster now, and
  faster than the same-shape case**, which is correct: it reads 16.8 MB plus 32 elements instead
  of 33.6 MB. After coalescing, the innermost run of any broadcast is one of three shapes, and each
  already had a vectorized kernel — so only the *walk* changed. Each run goes to the identical
  kernel on the identical values in the identical order, and the result is **bit-for-bit** what the
  generic path produced, asserted at 1, 3 and 8 threads rather than assumed. BOOL results
  (comparisons) deliberately stay on the generic path. This sat underneath every per-channel
  bias, scale and normalization in the ML stack. (numba `DECISIONS` N40.)

- **[bug fix] The fast-path tests could not fail, and four of five mutations proved it.**
  `same()` — the helper whose only job is bit-for-bit comparison — wrote
  `ok(nd_all(...), $name)`. A full reduction returns a **0-d ndarray handle**, and every handle is
  truthy, so the assertion was unconditionally true. Every `same()` in `numba_fastpath_test.b` and
  `numba_splat_test.b` — the two files that exist to prove optimized paths agree bit for bit — had
  been unable to fail, plus three sites in the f32 tests. Found only because a new fast path was
  broken on purpose five ways and four breakages passed, one of them an operand swap in `a - b`.

  Repairing it exposed **three assertions that had never been meaningful**: they called
  `nd_random_normal(...)` twice, once per side, so they compared products of *different* random
  matrices. Fixed by extracting the reduction (`sc(nd_all(...)) == true`) and drawing each random
  operand once. (numba `DECISIONS` N41.)

- **[patch] `nd_set_threads`' documented rationale was wrong.** The comment and `DECISIONS` N25
  justified the default of 1 by saying a library's numeric results change on a machine with more
  cores. **They do not** — the fixed partition gives bit-identical results at every thread count,
  verified byte-for-byte at 1, 3, 7, 8 and 12 threads over a 1,000,003-element `sum`/`mean` and a
  997×1013×601 `matmul`. The default stays at 1 for the reason that survives measurement:
  this interpreter is embedded in `sua`, and a request handler must not silently take twelve cores.
  That matters because the two reasons point at different people — under the real one, opting in is
  **free** for anything not serving concurrent requests, which is most numeric code, and the ML
  packages had consequently been running at a fifth of the machine for no reason at all.

- **[bug fix] `--quiet` did not silence the `[class] X extends Y` line.** It went to **stdout**,
  once per class per included file — thirteen lines for a script that includes `bkit`. `--quiet`
  exists to suppress exactly these informational lines and the neighbouring `[class] Defined:`
  already honoured it. A library's internals are not its caller's data, and for a `sua` handler or
  anything emitting JSON they were landing in the output stream. The companion
  `WARNING: parent class not found` is deliberately **not** silenced: it now goes to stderr and
  states the consequence, because execution continues with no parent and the first symptom is
  "X.fit is not implemented" from a class that plainly implements `fit`.
- **[bug fix] Thirteen array kernels had no wrapper in the `numba` package.** `numba.b` is the
  public API and its rule is that every builtin gets one, because a wrapper can have optional
  arguments and a builtin cannot. Missing: `nd_concat`, `nd_stack`, `nd_split`, `nd_tile`,
  `nd_repeat`, `nd_pad`, the six bitwise operations and two shifts, `nd_tobytes`/`nd_frombytes`,
  `nd_index_add`, and `nd_set_threads`/`nd_get_threads`/`nd_hardware_threads` — the whole threading
  knob above. A user of the *package* could not turn threading on at all. The gap was invisible from
  either side: the kernels had tests and the existing wrappers had tests, and nothing compared the
  two sets. `tests/numba_surface_test.sh` now does.
- **[bug fix] A class from an included file could be inherited from but not instantiated.**
  `extends` resolves a parent name against the global class registry; `new X()` resolved it against
  the **scope**, and a class declaration binds its name in the environment where the declaration
  appears — which for an included file is that file's own. So this worked:

  ```bantu
  include "bkit/base.b" as base;
  class Ridge extends Estimator { ... }     // fine
  $e = new Estimator();                     // Undefined variable: Estimator
  ```

  A class visible enough to inherit from, and not visible enough to build. A name written after
  `new` now resolves against the class registry as well as the scope. **Gated on the keyword**, so a
  bare `X()` still resolves through the scope alone and the factory pattern — `def Linear()`
  shadowing `class Linear`, which every package uses — behaves exactly as before. Found while
  writing `bkit`'s estimator protocol, where a user is expected to do both.

- **[bug fix] The thread pool returned while a worker was still inside the caller's body** — a
  use-after-free, plus the next region claiming chunk indices while a straggler ran the previous
  one's body. A worker started with `seen = 0`, so a worker created *during* a region consumed the
  generation of the region that had already finished and decremented the completion counter for the
  region being set up. **Found by ThreadSanitizer on the integrated interpreter in under two
  minutes**; the determinism suite was green throughout, because it compares answers and the
  answers were right. The standalone pool stress test was clean too — it warmed the pool before
  measuring, so it never created a worker inside a region under test.
- **[bug fix] [perf] Axis reductions were nested the wrong way round: a 27× asymmetry.**
  `nd_sum($m, 0, null, null)` on a 2048×2048 f64 array took 66 ms where axis 1 took 2.4 ms — same
  data, same number of adds — because the loops walked one strided column per output, so every load
  was its own cache line and the array was re-streamed once per output. Inverted to stream the
  input in memory order with one accumulator per output, which is **bit-identical** because each
  output still sees its elements in the same order. 2048×2048 f64, axis 0, 20 reps:

  | | before | after | |
  |---|---|---|---|
  | `nd_sum` | 1328 ms | 100 ms | **13.3×** |
  | `nd_max` | 1350 ms | 84 ms | **16.1×** |
  | `nd_min` | 1572 ms | 92 ms | **17.1×** |
  | `nd_var` | 1571 ms | 122 ms | **12.9×** |
  | `nd_std` | 1674 ms | 121 ms | **13.8×** |
  | `nd_argmax` | 1578 ms | 129 ms | **12.2×** |
  | `nd_ptp` | 1544 ms | 103 ms | **15.0×** |
  | `nd_count_nonzero` | 1357 ms | 99 ms | **13.7×** |

  Also `nd_mean`, `nd_prod`, `nd_any` and `nd_all`, for f64, f32, i64 and bool. **The plan had been
  to thread the reductions**; measuring first found the loop order instead, and after the fix the
  sum runs at the memory bus (12.46 GB/s), where threading measures 0.83×.
- **[bug fix] [perf] `nd_max` over a contiguous axis was slower than over a strided one** once the
  strided path was blocked — the inversion that says a fast path is not fast. Its NaN early
  `return` is a loop-carried control dependency, so nothing vectorised: 5.2 GB/s beside a summation
  loop doing 12.4. Now eight independent extremum accumulators (a NaN can never enter one — every
  comparison against NaN is false) plus one branchless `x != x` flag, with a scalar rescan for the
  first NaN only when the flag is set. 130 → 71 ms, and the first-NaN-wins rule is untouched.
- **[bug fix] [perf] `any`, `all`, `count_nonzero` and `argmin`/`argmax` over a contiguous run were
  paying a dtype switch and a lambda call per element.** `nd_count_nonzero` over a 4M-element bool
  array 412 → 35 ms (11.8×). `any`/`all` now also stop at the first element that settles the
  answer, which the old path did not: 2.2× in the worst case where the answer is only known at the
  last element, and effectively instant on data that decides early.
- **[bug fix] `nd_std` nearly shipped without the reduction fix.** `nd_var` got the hook at its
  call site; `nd_std`, registered separately against the same Welford helper, did not, and measured
  1674 ms while `nd_var` had gone to 122. An optimisation applied at the call site instead of in the
  shared helper gets applied to *some* of the callers.

- **[feature] `package.json` gains a `"bantu"` engine field, and the version number moves again.**
  A Bantu package does not only depend on other packages — it depends on the *interpreter*, because
  its libraries are written on native builtins: `numba` on `nd_*`, `pillow` on `bp_*`, `arctic` on
  `col_*`. Nothing in a manifest could say so, and the failure mode was the worst kind: the package
  installs happily and then a program using it dies on `Undefined variable: nd_zeros`, with nothing
  pointing at the binary.

  **The problem was not in the future tense.** The last release is **v1.3.2 (2026-09-06)**, and
  `git ls-tree` at that tag lists 22 files in `compiler/src` — no `ndarray_native.cpp`, no
  `raster_native.cpp`, no `dataframe_native.hpp`. It registered **49 builtins** (`abs`, `ceil`,
  `len`, `open`, `read`, `str`, `sua` and the like); `sort`, `PI` and `mkdir` did not exist. Of the
  456 builtins registered today, **409 arrived after that release**. Every package in the registry —
  `hash`, `crypto`, `uuid`, `numba`, `arctic`, `pillow`, `btorch`, `bplot`, `orm`, `lugha` —
  required a binary that had never been released.

  So the in-development version is now **1.4.0**, defined in one place (`src/bantu_version.hpp`)
  with the rule written next to it: *a new native family or builtin bumps the minor*. A floor table
  is worthless if every floor it can honestly state names a version that does not exist.

  - `"bantu": ">=1.4.0"` is parsed, and `>=`, `>`, `^`, `~`, a bare version (a floor, not a pin)
    and `*` are understood. Compound ranges, `||` alternatives, upper bounds and prerelease
    metadata are **refused by name**, quoting the token that lost — a range nobody can parse must
    not quietly become "any version", because that is the same silence the field replaced.
  - `bantu install` / `bantu add` **refuse before writing anything**, naming the requirement, the
    running version and the build id. Nothing lands in `bantu_modules/`.
  - **`bantu engine`** reports what this binary provides and the family→floor table.
    **`bantu engine <dir>`** computes the floor a package needs *from the native builtins its
    sources actually call* and compares it with what the manifest declares — so the number is
    derived rather than remembered, and a declaration lower than the implication is a failure.
    **`bantu engine --check-table`** asserts every registered builtin is either in the released
    baseline or has a stated floor.
  - All 11 packages in this repository backfilled. `random` declares nothing, because it calls no
    native builtin at all.
- **[bug fix]** `bantu add` in a directory without a manifest wrote `"bantuVersion": "1.1.0"` — a
  literal three releases stale — into the manifest it created. It now writes the running version,
  and an engine floor to match.
- **[bug fix]** An install refused for any reason printed `[ERROR] No package name provided.`
  underneath the real explanation, contradicting the command the user had just typed. "No name
  given" and "nothing installed" are now different messages.

- **[feature] `pillow` — imaging for Bantu, in the shape of Python's Pillow.** Phases P0–P4 of
  nine. The Image object (`open new convert copy crop paste split merge point histogram getbbox
  getextrema getcolors blend composite alpha_composite tobytes save`), all 20 Pillow modes, the
  conversion matrix, `ImageColor` with the 148 CSS names, `ImagePalette` and the web colour cube,
  the six resampling filters with `resize rotate transpose thumbnail reduce transform`,
  `ImageTransform`, `ImagePath`, the plugin registry, and **PNG, BMP, TGA and PPM** read and write.
  Written entirely in Bantu over numba's arrays, so no loop is proportional to the pixel count: a
  full-frame 1080p `convert("L")` is 108 ms and a crop or a transpose is free, where an interpreted
  per-pixel pass over the same image is 4.1 s. A 60,000-pixel PNG writes in 13 ms and reads in 8 ms.

  Fidelity is **differential, not aspirational** — checked against Pillow 13 rather than against its
  documentation. **177 of 191** conversion pairs and **all 378** `resize` reference images are
  byte-identical; `RGB → L` is verified over **all 16,777,216** RGB triples; Floyd–Steinberg over
  **9,154 of 9,154** pixels; and **PngSuite**, the canonical 176-file PNG conformance corpus,
  decodes **162 of 162** readable files pixel-identically with all 14 corrupt files refused. The
  remaining gaps are stated, not hidden: `RGBA → P` needs `quantize()` (P6), `LAB` goes through
  littleCMS in Pillow and cannot be matched without shipping an ICC engine, and `reduce` in mode F
  differs by one float32 ULP on about one pixel in forty.

  Four upstream defects are **fixed rather than reproduced**, each with a test bounding the
  difference: the dithered palette writer discarding two of its three error accumulators, two
  `(UINT8)` casts that wrap an out-of-range value instead of saturating, and PNG IDAT checksums
  going unverified. See [docs/pillow.md](docs/pillow.md) and
  [docs/pillow-architecture.md](docs/pillow-architecture.md).

- **[feature] `inflate(src, maxOut?)` and `gunzip(src, maxOut?)` — the decompressor the interpreter
  never had.** `bp_zlib` has shipped a zlib *compressor* since bplot's PNG writer landed, and
  nothing could decompress: Bantu could write a PNG, a gzip body or a ZIP member and could not read
  one back, which made every compressed format write-only. DEFLATE (RFC 1951), zlib (RFC 1950) and
  gzip (RFC 1952), with the container sniffed. `maxOut` is checked **before each append**, so an
  inflate bomb is refused rather than allocated — a 975:1 stream is rejected at the first byte over
  the limit. Verified against 40 vectors from Python's `zlib`/`gzip` at levels 0, 1, 6 and 9, and
  cross-checked against an independent pure-Bantu decoder on 3,596 hostile inputs with zero
  disagreements.

- **[feature] `nd_frombytes(src, elem?, shape?)` and `nd_tobytes(array, elem?)` — the bridge between
  a byte buffer and an array.** `nd_fromfile` could only read 8-byte elements, so a *byte* buffer had
  no way into an array at all: the only route was `readfile → bytes() → nd(list)`, measured at
  **479 ms and a ~100 MB transient per megabyte**, which made an 8 MB image impossible rather than
  slow. Now **6 ms per megabyte**. Element types `u8 i8 u16 i16 u32 i32 f32 f64`, each with an
  explicit `le`/`be` suffix, because every format that matters specifies a byte order and the
  machine's is not it. A view is written in *logical* order, so a flipped or transposed array
  round-trips to what it looks like.

- **[feature] Filesystem and base64 builtins**: `exists`, `isfile`, `isdir`, `listdir`, `mkdir`,
  `mkdirs`, `unlink`, `filesize`, `b64encode`, `b64decode`.

- **[feature] `\xNN` escapes in string literals.** Bantu had **no way to write a non-printable byte
  in a literal**, so a byte-oriented language with binary-safe strings, `bytes()`, `frombytes()` and
  a working inflate still could not spell the eight bytes that begin a PNG — `chr(137) + "PNG"` was
  the only route, and the same went for a gzip member's `\x1f\x8b` and a JPEG's `\xff\xd8`.

- **[feature] `numba` can read and write raw binary arrays: `np.fromfile` and `np.tofile`.**
  There was no way to get a large array of numbers into Bantu. Decoding one IEEE-754 double from
  eight bytes in the interpreter is a dozen float operations, and a Bantu list of a million numbers
  is a million ~190-byte `Value`s — roughly 190 MB to hold what an array stores in 8 MB. Loading a
  model's weights was not slow, it was impossible. Measured: **1.5M f64 written in 33 ms and read
  back in 10 ms**, bit-identical. A strided or flipped array writes in logical order, so
  `np.tofile(np.transpose($a, null), …)` round-trips; a `bool` array is normalised to 0/1 on read;
  byte order is the machine's, which is little-endian everywhere Bantu builds. The usual live-memory
  ceiling applies, so `fromfile` cannot allocate past `np.max_bytes`. See
  [docs/numba.md](docs/numba.md#raw-binary-file-io).

- **[feature] `lugha` — NLP for Bantu**: text normalisation, a WordPiece tokenizer, and a
  transformer encoder with a multi-label classification head, written in Bantu over numba's kernels.
  Normalises the whole family of evasions (Unicode confusables, zero-width insertions, leetspeak,
  masked and stretched letters, separator-spelled words) to one canonical form, then scores seven
  harm labels in about 10 ms. Multi-head attention without `concatenate`, by summing per-head
  projections. Every gradient in the hand-written backward pass is checked against central finite
  differences. See [docs/lugha.md](docs/lugha.md) and
  [docs/lugha-architecture.md](docs/lugha-architecture.md).

- **[feature] `samples/one-taylor`** — an age-safe social feed and dating app, backend in Bantu
  (sua + orm + lugha), frontend in Next.js/TypeScript. Its defining property is that accounts under
  18 and accounts over 18 cannot observe or reach each other at all; the rule lives in one module
  and `tests/one_taylor_safety_test.b` checks it against every ordered pair of ages from 13 to 80.
  See [docs/one-taylor-architecture.md](docs/one-taylor-architecture.md).

### Fixed

- **[bug fix] An unrecognised string escape silently lost its backslash.** `"C:\path"` became
  `C:path` and a string holding a regex lost every escape in it — data loss with no diagnostic,
  because the lexer's `default` case appended the escaped character and dropped the backslash. An
  unknown escape now keeps both characters, so it is visible instead of lossy. Verified against the
  whole tree first: every existing use was either an escaped `\\` or text inside a comment, so
  nothing relied on the old behaviour.

- **[bug fix] `indexOf` silently returned `-1` for any list.** `contains($L, $x)` answered `true`
  while `indexOf($L, $x)` answered `-1` for the same pair — a wrong answer rather than an error, and
  the opposite of what the name promises, since `indexOf` is the position-returning twin of
  `contains`. It now accepts a list and uses the same element equality `contains` does; strings
  behave exactly as before.

- **[bug fix] The SQL query trace is opt-in, and now honours `bantu -q`.** `sua.sqlite` printed two
  lines to stdout for every statement, unconditionally, and `sua.postgres` and `sua.mysql` did the
  same. For a script that is a useful log; for a server it is a defect. A Bantu web application
  doing a handful of queries per request wrote a **45 MB log over a 600-request load test**, and the
  write amplification dominated its throughput — 4 requests per second, most of it spent describing
  itself to a file nobody was reading. It also ignored `-q`, the flag that exists to silence
  diagnostics. Now off by default, on with `BANTU_SQL_DEBUG=1`, and silenced by `-q` either way,
  mirroring `BANTU_HTTP_DEBUG=1` for the HTTP client trace. **Errors still print unconditionally**:
  hiding a failed write is how it comes to look like a successful one.

- **[bug fix] A third device could not open `samples/webrtc-chat` at all: the TLS front end ran its
  handshake on the accept thread.** `tls-dev-proxy.py` called `ctx.wrap_socket()` inside the accept
  loop, on a socket with no timeout, so one client that opened a TCP connection and sent nothing
  stopped the proxy accepting *any* further connection for as long as that socket stayed open.
  Connections already running were unaffected, because each has its own pump threads — so the
  symptom was "my phone and laptop are fine, but a third device cannot load the page", which is how
  it was reported. Browsers open exactly such sockets: Safari and Chrome both preconnect
  speculatively and may never send bytes on the spare. Reproduced with a single silent socket: every
  later request timed out after **6,002 ms**, every time, and the proxy recovered the instant that
  socket closed. The handshake now runs on the connection's own thread with a 15 s timeout, so a
  slow or silent client delays only itself — the same request takes **3–5 ms** with six silent
  sockets open. Each connection also costs one thread instead of two, and the total is bounded by a
  `BoundedSemaphore`, so a flood costs a refused connection rather than the process. Regression test:
  `tests/webrtc_tls_proxy_test.sh`, which fails against the previous version.

- **[bug fix] `samples/webrtc-chat` collapsed at a few hundred peers: presence was broadcast as the
  whole roster.** Every join and every leave sent the complete peer list to every peer — O(n²) bytes
  per presence change, O(n³) for a room filling up. It does not degrade gracefully. Measured on one
  laptop: 400 peers held **254 MB**, which is 635 KB of *queued roster frames per connection*; at
  800 peers each roster frame is ~27 KB, so 800 joins queue ~21 MB per connection, far past sua's
  4 MB per-connection backpressure cap — at which point sua closes sockets to defend itself. **519
  of 800 peers were dropped** and p99 `hello`→`welcome` reached 1.9 s. From a browser that is "it
  connects, then everyone keeps going offline". Presence is now a delta — `join` carries one peer,
  `leave` one id, ~50 bytes regardless of room size — and the full roster is sent once, in the
  `welcome`, which is the only moment a client has nothing to patch. Same laptop, after: **3,200
  peers, 203 MB, not one dropped**, p50 ping RTT 141 ms. At 300 peers the old code held 154.7 MB and
  dropped 29; the new code holds 10.1 MB and drops none. Stress test: `tests/webrtc_chat_stress.sh`.

- **[bug fix] Reserved WebSocket opcodes were silently ignored.** Opcodes `0x3`–`0x7` (data) and
  `0xB`–`0xF` (control) are reserved; RFC 6455 §5.2 requires *failing* the connection, because no
  extension negotiated them and skipping the frame leaves the two ends disagreeing about where the
  next frame starts. They now close with `1002`, like the RSV-bit and masking checks beside them.

### Security

- **[bug fix] The WebSocket origin check could be satisfied by the client alone, and
  `allowed_hosts` now closes it.** The Cross-Site WebSocket Hijacking defence compared `Origin`
  against the request's own `Host` header — and the client sends both. A page on a domain the
  attacker owns, pointed by DNS at this server's address (DNS rebinding), sends
  `Origin: http://evil.example` with `Host: evil.example`: they match, and the upgrade is accepted.
  Against the chat sample the hostile page became a full participant — it could read the roster and
  every message in the room, and place calls. Verified against a running server: accepted before,
  `400` after. `sua.server.limits({"allowed_hosts": [...]})` states the names the server answers
  for, is checked once for *every* request so HTTP routes and static files are covered too, and
  accepts `example.com` as cover for `example.com:8080`. It is empty by default, so nothing that
  worked before stops working; `docs/sua.md` says when to set it. The sample reads it from
  `ALLOWED_HOSTS` and prints a warning when it is unset.

- **[patch] `samples/webrtc-chat` now ships with the caps it was measured against.** It ran on
  sua's defaults — 10,000 connections, no per-address cap — and one machine opened 300 sockets to it
  in a test with nothing to stop it. It now sets `max_connections` (1,000), `max_connections_per_ip`
  (256, loose enough that every device behind the TLS front end shares that one address) and 256 KB
  WebSocket frame and message caps, all overridable by environment variable.

### Added

- **[feature] `samples/webrtc-chat` places real calls: messaging, voice and video.** The sample
  claimed all three and did none of them — `server.b` had four parse errors and had therefore
  never executed once; the browser never created an `RTCPeerConnection`; and "messaging" POSTed
  to `/send` and then printed the sender's own text into the sender's own log, so the other
  browser received nothing. It also signalled over `POST`, which cannot push, so there was no
  path by which one browser could learn a call was incoming. Rewritten around what WebRTC
  actually is: the **browsers** are the peers, and the Bantu server is a signalling relay over
  one `sua.ws` WebSocket that never touches a frame of media. `sua.webrtc.*` is deliberately
  unused — it makes a *server-side* peer, which this has no use for. Chat rides the signalling
  socket rather than a data channel, so a message works when no call is up. Trickle ICE that
  arrives before the remote description is queued and flushed (the defect that only appears once
  the two browsers are on different machines), tracks are stopped explicitly on hangup so the
  camera light goes out, the local preview is hard-muted against feedback, every media element is
  `playsinline` for iOS, and autoplay refusal surfaces as a tap-to-listen control instead of a
  silent call. The interface is dark-first with a light theme, tokens defined once as custom
  properties, a system font stack, responsive to one column under 760px with
  `env(safe-area-inset-bottom)` and `100dvh` so a phone's URL bar and home indicator do not crop
  the composer, and every foreground/background pair **computed** against WCAG AA rather than
  eyeballed — which caught a "dim" text colour sitting at 4.37:1. Design in
  `docs/webrtc-chat-design.md`; 35 assertions in `tests/webrtc_chat_test.sh` drive the protocol
  with two real WebSocket clients.
- **[feature] A TLS front end, so a phone can actually be tested.** `getUserMedia` is only
  available in a secure context: `http://localhost` is one, `http://192.168.x.x` is not, so on a
  phone `navigator.mediaDevices` is `undefined` and no microphone can be opened. sua cannot serve
  HTTPS. `samples/webrtc-chat/tls-dev-proxy.py` terminates TLS in front of it using only the
  Python standard library — it generates a self-signed certificate whose `subjectAltName` carries
  the machine's LAN IP and proxies raw TCP, so the WebSocket upgrade and the `Host` header that
  sua's same-origin check reads both pass through untouched. Verified end to end: `wss://` through
  the proxy completes the handshake and two peers see each other. The app also detects the
  insecure origin and names the two routes that work rather than failing as a null dereference.
- **[feature] A UDP server is two lines, and multicast works.** `sua.udp.bind(port, def($packet) {
  ... })` registers a handler; `$packet` carries `from`, `data` and `reply(bytes)`. `sua.udp.listen()`
  serves them for a UDP-only program, and `sua.server.listen(port)` serves them alongside HTTP on the
  same loop — one process for a signaling server and a TURN relay, which is what the original feature
  request described. `join_group`/`leave_group` cover IPv4 and IPv6, and the portability traps are
  refused with messages that name the fix: joining an unbound socket, and mismatching the group's
  family against the socket's. Design in `docs/sua-udp-server-design.md`; 17 assertions in
  `tests/sua_udp_server_test.sh`, including real multicast delivery.
- **[feature] The sua server keeps connections open.** HTTP/1.1 reuses a connection unless the
  request says `Connection: close`; HTTP/1.0 closes unless it asks to keep. Every response now states
  which it did — the missing header was its own defect, since a client following the spec reused a
  connection the server was about to close. Pipelined requests are answered in order, and a
  suspended handler holds the next one back rather than letting it overtake. Idle connections that
  have already answered get their own timeout class, `keep_alive_timeout_ms` (default 65 s), so the
  10 s slowloris window for connections that have sent nothing is unchanged. Measured on one worker:
  **35,000 req/s against 18–24k**, a small static file 17.9k → 31.5k, and a 2 MB file 79 → 520 req/s
  (162 MB/s → 1.07 GB/s). Design in `docs/sua-http11-design.md`; 32 assertions in
  `tests/sua_http11_test.sh`.
- **[feature] Static files are cacheable and seekable.** Every file carries an `ETag` and
  `Last-Modified` from its size and modification time, so `If-None-Match` and `If-Modified-Since` are
  answered `304` with no body. `Range` requests are answered `206` and impossible ones `416`, which
  is what video seeking and resumable downloads need. Files up to 1 MB are cached in memory, up to
  16 MB in total, revalidated against size and mtime on every hit so an edited file is never stale.
  The body no longer passes through a stringstream on its way out: four copies became one.
- **[feature] Chunked request bodies are decoded.** `Transfer-Encoding: chunked` used to reach the
  handler as `null`, with no error — a silent loss of any streamed upload. The chunk framing is
  walked rather than searched for its terminator, because a chunk's own payload can contain
  `0\r\n\r\n`, and the decoded size is checked against `max_body_bytes` as it grows.

- **[feature] bplot's generators are Bantu, not Python.** `scripts/gen_circle_tables.b` and
  `scripts/gen_font_tables.b`, a TrueType reader, replace the Python scripts that wrote
  `raster_tables.hpp` and `raster_font.hpp`. Each regenerates its header byte for byte, and on all
  twelve DejaVu faces matplotlib ships the font reader's output matches the fontTools original.
  `tests/gen_tables_test.sh` holds them to the committed bytes. bplot's PNG corpus is also now
  **observed byte-identical in CI on Linux (GCC), Windows (MSVC) and macOS (arm64)**.
- **[feature] A cycle collector, so objects that refer to each other are freed too.** Reference
  counting frees a Bantu object the moment its last reference drops, but it cannot free a **cycle**
  — and three ordinary things made one, two of which the user never wrote:

  ```bantu
  $a.peer = $b; $b.peer = $a;          // a tree node and its parent
  $a.callback = $a.someMethod;         // a handler stored on its own object
  def outer() { def helper() { … } }   // a private helper inside a function
  ```

  The second is the interpreter's doing: binding a method builds a scope holding `this` and a
  function closing over it. The third is too: a nested `def` is stored into the very scope it
  captured, so **every call leaked its whole call frame**. Measured over 400,000 iterations each, the
  mutual pair reached **502 MB**, the stored method **558 MB**, and 20,000 nested-`def` calls held
  **20,001 scopes**. A `sua` handler doing any of these grew until the worker was OOM-killed, with no
  error and no log line — reachable by anyone who could send requests.

  Bantu now runs a cycle collector alongside reference counting, as CPython and PHP do. The same runs
  are **flat at 17–20 MB**, and ten times the run length costs under twice the memory. It infers its
  roots from reference counts rather than scanning a root set, so no C++ temporary can be missed; and
  it never frees anything itself — it clears a dead cycle's fields and lets reference counting do the
  freeing, so a logic error could not corrupt memory.

  **A program with no cycles never pays for it**: one million acyclic objects trigger **zero**
  collections, and the interpreter benchmark is **−0.85%** against the build before it existed,
  inside the ±2% gate. Three builtins make it observable:

  ```bantu
  gc_stats()         // {"live", "collections", "freed", "threshold", "enabled"}
  gc_collect()       // collect now; returns how many objects were freed
  gc_enable(false)   // stop the automatic one; returns the previous setting
  ```

  `BANTU_GC=0` disables automatic collection for the process; `gc_collect()` still works when it is
  off. Design, measurements and the rejected alternatives:
  [`docs/object-lifetime-architecture.md`](docs/object-lifetime-architecture.md). Tests:
  `tests/lang_gc_test.b` (55 assertions) and `tests/gc_stress.sh` (19 checks).

- **[feature] The same bplot figure is the same PNG file on every platform — gated in CI.**
  `tests/bplot_png_corpus_test.b` renders eight PNGs (every primitive, text in every anchor and
  rotation, far-off coordinates, whole figures at three dpi values) and checks each SHA-256 against a
  recorded literal; Linux and macOS run it with every suite, and the Windows job runs it explicitly.
  A 4000×3000 dashboard at 300 dpi renders in 2.2 s at a 220 MB peak, gated in
  `tests/bplot_stress.sh` — it took 51.6 s before B6f.

- **[patch] The rasteriser keeps an active edge table**, so its cost follows the crossings rather
  than every edge on every sub-scanline; and **bplot's heatmap encoder runs natively**
  (`bp_grid_paths`), byte-identical to the pure-Bantu path it replaces, which stays as the oracle.
  A 500×500 heatmap of real data went from 7 s to 0.2 s as SVG.

- **[feature] bplot writes PNG.** `savefig("chart.png", {"dpi": 150})` and `to_png(dpi)` draw any
  figure through the native raster backend — the same figure is the same file on Linux, macOS and
  Windows — and `samples/bplot/server.b` serves `/chart.png` beside `/chart.svg`. Text is measured by
  the backend doing the drawing, so a PNG's gutters fit its own font, and an SVG and a PNG rendered at
  once on two sua threads are each byte-identical to a lone render.

- **[bug fix] bplot pie slices were drawn as their mirror image.** Slices run counter-clockwise on
  screen, but each arc was emitted with SVG's clockwise sweep flag, so every slice bulged the wrong
  way about its chord — in the SVG as well as the PNG. Found the first time a pie was rasterised.

- **[bug fix] bplot twin axes drew their data in the wrong rectangle under `tight_layout`.** Each axes
  was measured for its own labels and the twin kept the box it measured, so a `twinx` line sat
  shifted by about a category and escaped the frame. Host and twin now share one rectangle with room
  for both sets of labels.

- **[feature] Text on the raster canvas, in an embedded font.** `bp_text` and `bp_text_width` draw
  and measure DejaVu Sans (210 glyphs: ASCII, Latin-1 and the symbols charts use) from integer outline
  tables, with no hinting and no system font, so a label is the same pixels on every platform. Anchors
  and rotation take the same arguments as the SVG backend's `text()`; invalid UTF-8 and missing
  characters draw as `U+FFFD`.

- **[bug fix] Raster coordinates far outside the canvas overflowed 64-bit arithmetic.** A point up to
  10⁸ units away reached ~2⁴⁰ in fixed point, and the clip crossing and a stroke's squared length
  multiplied two such values. Crossings now bisect when the exact product would not fit, and strokes are
  clipped to a guard box before any length is squared. Output for ordinary figures is unchanged.

- **[feature] The rasteriser: polygons, strokes and SVG path data, all in integers.**
  `bp_fill_polygon`, `bp_stroke_polyline` (caps, joins, dashes) and `bp_fill_path` draw with sixteen
  sub-scanlines of anti-aliasing and exact coverage along x. Circles and arcs step around **embedded
  integer tables** rather than calling `cos`, `sin` or `atan2`, which differ in the last bit between
  platforms and would break byte-identical output. Coverage was checked against analytic areas: a
  rectangle, a triangle and a clipped shape come out exact — and that check found a real defect, in
  which every stroke had a hole at its caps and joins because its pieces wound in opposite directions.

- **[feature] A raster canvas and a PNG encoder, written from scratch.** `bp_canvas_new`,
  `bp_fill_rect`, `bp_png` and `bp_png_save` draw into an RGB canvas and encode it — including a
  deflate implementation (LZ77 with dynamic Huffman codes), CRC-32, Adler-32 and adaptive PNG row
  filtering. Nothing is linked: the system zlib does not promise identical output across versions,
  and bplot's PNGs must be byte-identical on Linux, macOS and Windows. Checked against decoders we
  did not write — Python's `zlib` and Pillow — and the same canvas rendered twice in separate
  processes is byte-identical. This is the second step of the raster backend
  ([`docs/bplot-raster-architecture.md`](docs/bplot-raster-architecture.md)); the rasteriser and text
  follow.

- **[bug fix] `read($f)` could not be called.** `read`, `await`, `private`, `public`, `calc`,
  `import` and `export` were lexed as keywords that no grammar rule ever accepted, so the documented
  `read()` builtin failed to parse in every position — `$rest = read($f);` included — and no function
  could take one of those names. They are ordinary identifiers now. Found when the tests for binary
  file modes called `read()`.

- **[bug fix] Binary files could not be written, and an unknown file mode opened the file for
  reading.** `open($path, "wb")` — and `"w+"`, `"r+"`, `"x"` — fell through to read mode, so every
  write failed silently; and no file builtin set `std::ios::binary`, so on Windows every `\n` in a
  binary file became `\r\n`. `open`, `readfile`, `writefile` and `appendfile` now take `"rb"`, `"wb"` and
  `"ab"`; an unknown mode raises, naming the ones that exist; and a failed write raises instead of
  reporting success. The defaults remain text. This is the first step of bplot's PNG backend; its
  design is [`docs/bplot-raster-architecture.md`](docs/bplot-raster-architecture.md).

- **[feature] bplot 1.1.0 — a user guide whose every example runs, a served chart, and a clean-install
  gate.** [`docs/bplot.md`](docs/bplot.md) covers every chart family, tables from arctic, styles,
  serving from sua and the SVG security rules, with measured numbers. Three new gates make "finished"
  checkable: `tests/run_doc_examples.sh` executes every example in `docs/bplot.md`, `docs/numba.md`
  and `docs/arctic.md`, each doc as one program in reading order; `tests/bplot_package_test.sh`
  publishes, runs `bantu add` in an empty directory and draws, including a DataFrame through arctic's
  lazy include; and `samples/bplot/server.b` serves a chart per request, which
  `tests/bplot_sua_test.sh` holds to a Content-Security-Policy, an escaped hostile title and forty
  concurrent requests that each receive only their own chart.

- **[bug fix] numba's documented examples had never been run.** Its roadmap recorded "every
  documented example executed by CI"; nothing executed them, and two of nine were broken — a
  reduction over an axis the array did not have, and a loop over arrays its block never defined.
  Both fixed, and the doc runner now executes them in CI.

- **[bug fix] `num()` read a prefix, swallowed overflow and ignored bools.** `num("12abc")` was
  `12`, `num("1e999")` was `0` and `num(true)` was `0` — plausible wrong numbers in exactly the code
  that parses input it did not write. The whole string must now be a decimal number (surrounding
  whitespace allowed), overflow is infinity, and a bool is 1 or 0. Unparsable input still reads `0`,
  so existing handlers keep working; `num($s, $default)` returns `$default` instead, so a caller can
  tell a real zero from no number at all.

- **[feature] bplot draws arctic and numba data directly, and fast.** `plot`, `scatter`, `hist`,
  `boxplot` and `violin` accept a Bantu list, a numba ndarray, an arctic column or a `Series`, and
  produce **byte-identical documents** from all four. Numeric data now stays native until it becomes
  pixels: one 1,000,000-row column drawn as a line went from **~20 s and 3.1 GB** to **under a
  second**, because a Bantu list of a million 190-byte values was being copied on every function
  call. A null is a gap, a datetime column makes a date axis on its own, and
  `$df.plot({"kind": "bar", "x": "month", "y": ["rain", "temp"]})` draws a whole table — arctic
  includes bplot lazily, only when you plot. See `docs/bplot-architecture.md` §13.

- **[bug fix] `include "name"` no longer binds an empty module when a folder of that name exists.**
  The resolver accepted a directory as a module and parsed it as an empty file, with no error. A
  module must now be a regular file, and a bare name naming a directory resolves inside it
  (`package.json` `main`, `<name>.b`, `index.b`).

- **[bug fix] `len()` of a dict, an ndarray or a column returned 0**, so a loop bounded by it never
  ran. A dict counts its entries, an ndarray reports its first axis (a 0-d array raises), a column
  its rows.

- **[bug fix] `contains(list, value)` returned false for every list.** It now tests membership with
  the same equality as `==`.

- **[bug fix] bplot date axes at hour and minute resolution showed no date.** A four-day axis read
  `00:00 12:00 00:00 …`. Labels now follow matplotlib's defaults, `MM-DD HH` and `DD HH:MM`.

- **[feature] `sort` by a key, not just a comparator.** A comparator is called O(n log n) times; a
  key is called n times, and the ordering then happens in C++ on the keys alone.

  ```bantu
  def byAge($r) { return $r["age"]; }
  sort($rows, {"key": byAge})                  // youngest first
  sort($rows, {"key": byAge, "desc": true})    // oldest first
  ```

  On 100,000 rows, with the cost of building the list subtracted from both: **13,331 ms with a
  comparator against 764 ms with a key — 17× faster**, identical result. Python replaced `cmp=` with
  `key=` in 3.0 for the same reason. The key must return the same type for every element, `NaN` keys
  sort last in both directions, and passing both `"key"` and `"cmp"` raises rather than silently
  ignoring one.

- **[feature] `sort(list)` and `reverse(list)`** — the language had `push`, `pop`, `insert`,
  `extend` and `slice` and **no way to order a list**, so every median, quantile, boxplot, ranking
  and "top N" in every Bantu program was an interpreted sort. Both return a new list; the argument is
  untouched.

  ```bantu
  sort([3, 1, 2])                    // [1, 2, 3]
  sort([5, 2, 9], "desc")            // [9, 5, 2]
  sort(["aaa", "b", "cc"], byLength) // a comparator: negative, zero or positive
  reverse([1, 2, 3])                 // [3, 2, 1]
  reverse("abc")                     // "cba"
  ```

  `NaN` sorts **last in both directions** — a comparator that answers false to every `NaN`
  comparison is not a strict weak ordering, and `std::sort` given one reads past the end of its
  range. A mixed list of numbers and strings **raises**: ordering them has no correct answer, and
  picking one silently is how a sort quietly produces garbage that still looks sorted. A
  user-supplied comparator gets a merge sort, which cannot leave its range however badly the
  comparator behaves. See [`docs/language-features.md`](docs/language-features.md).

- **[feature] bplot grew its chart types, its scales and its layout engine** — `hist` `boxplot`
  `violin` `errorbar` `fill_between` `step` `stem` `pie`; `log` and `symlog` scales; calendar-aware
  date axes; annotations and arrows; categorical axes; `subplots`, twin and shared axes,
  `tight_layout`; `imshow` `heatmap` `pcolormesh` `contour` with colormaps and colorbars; and style
  sheets. Tick locations, the symlog transform, quantiles, boxplot statistics and histogram bins are
  all checked against matplotlib's and numpy's own answers, with the reference values embedded as
  literals — **nothing at run time depends on Python**. Details in
  [`bplot-suite/CHANGELOG.md`](bplot-suite/CHANGELOG.md).

### Fixed

- **[patch] The WebSocket handshake digest is now asserted against a third implementation.**
  `tests/sua_ws_security_test.sh` only ever checked that the upgrade answered `101`, which cannot
  see a wrong `Sec-WebSocket-Accept`: the server reports a connected client while every browser
  hangs up, because RFC 6455 §4.1 requires a client with a mismatched digest to fail the
  connection. It now recomputes `SHA1(key + GUID)` and compares, and `tests/webrtc_chat_test.sh`
  does the same from its own client. The GUID literal in RFC 6455 §1.3 is
  `258EAFA5-E914-47DA-95CA-C5AB0DC85B11`; `…-95CA-5AB0DC85B11F` is a plausible-looking
  transposition of it and is wrong, so both the server and the tests carry a note saying so. Note
  that a test which duplicates the server's constant agrees with the server even when both are
  wrong — the check that actually bites is the one against an independent implementation.
- **[bug fix] A disconnecting peer could stay connected for five minutes.** A connection whose
  `send()` failed permanently was marked closing and then never reaped, because the reap test
  required its output queue to have **drained** — which a socket that cannot be written never
  does. So `on("disconnect")` did not fire, and the fd, its buffers and its slot against
  `max_connections` stayed held until the 5-minute WebSocket idle timeout. It needs two things at
  once to show: several sockets closing in the same event-loop pass, **and** frames queued that
  the client never read, because closing with unread data makes the kernel send RST. That is
  precisely what a browser tab does when it closes or reloads. Measured: six WebSocket clients
  closing back-to-back leaked **four of six**; two at a time, or after draining, leaked none,
  which is why casual testing never saw it. In a chat app the visible symptom is a roster filling
  with ghosts of peers who have left; the real cost is a leaked descriptor per lost client, and
  enough of them refuse new connections outright. The undeliverable queue is now discarded and
  the connection dropped on the same pass. Only a genuine `send()` failure discards — `EV_EOF`
  also sets the error flag, and a client that half-closes with `shutdown(WR)` is still waiting to
  read its response. Four new assertions in `tests/sua_ws_security_test.sh` open 6 and then 12
  sockets, leave replies unread, close them back-to-back and require the live count to return to
  zero.
- **[bug fix] JSON `\uXXXX` escapes were dropped, and they desynchronised the parser.** The
  escape was skipped rather than decoded — the comment said so: *"Just skip unicode escapes for
  simplicity"* — and the position advanced **seven** characters for a **six**-character escape, so
  it also ate the character after it. `"\u0041\u0042"` came out as `"u0042"` because the second
  backslash had been eaten, and `{"a":"caf\u00e9","b":"second"}` had `a` swallow its own closing
  quote and read on into the object. A string could therefore corrupt the structure around it, not
  just itself. This reached far past Bantu's own code: an ASCII-safe JSON encoder escapes every
  non-ASCII character, and **Python's `json.dumps` does that by default**, so any client posting
  `{"name": "café"}` to a Bantu server had the character silently deleted and the object
  potentially misparsed. It affects `json.parse`, `$req.body` and a WebSocket frame's `$msg.json`
  alike, since all three share one implementation. Escapes are now decoded to UTF-8 with
  surrogate pairs handled, so an escaped emoji survives a round trip, and a lone surrogate becomes
  U+FFFD so the result stays valid UTF-8 — which matters because a WebSocket text frame built from
  it is validated before it is sent. Nine assertions in `tests/lang_test.b`.
- **[bug fix] Two strings compared as numbers, so nothing could be ordered alphabetically.**
  `<`, `<=`, `>` and `>=` read `numberVal` from both operands unconditionally, and `numberVal` is
  `0` for any string. Every `<` and `>` between strings therefore answered **false** and every
  `<=` and `>=` answered **true**: `"a" < "b"` was false, `"b" > "a"` was false,
  `"apple" < "banana"` was false. Sorting strings was impossible, and a range check on a
  character silently admitted everything — `if ($ch >= " ")`, the ordinary way to drop control
  characters, kept every one of them, which is how it was found. `==` and `!=` were never
  affected, because they go through a type-aware path, which is why this survived. Two strings now
  compare lexicographically by byte, which for UTF-8 is also code-point order; a mixed
  string/number comparison keeps the old numeric coercion rather than inventing a rule. 17
  assertions in `tests/lang_test.b`.
- **[bug fix] An `include` meant different things depending on where you ran it from.** A bare
  `include "bplot" as plt;` was searched beside the importing file and under the working directory,
  and nowhere else. So every example in `samples/bplot/` ran from the repo root and died for anybody
  who did the obvious thing first:

  ```
  $ cd samples/bplot && bantu run 01_quickstart.b
    [INCLUDE ERROR] Module not found: ./bplot/bplot.b (imported from 01_quickstart.b)
    [FATAL] [REFERENCE ERROR] Undefined variable: plt (line 8, col 1)
  ```

  The message named the module, which was present, rather than the working directory, which was the
  cause. A bare name is now looked for in the importing file's directory **and in every directory
  above it**, nearest first, then the same walk up from the working directory — as `node_modules` is
  searched up the tree, and Python's parent packages, and Cargo's workspace root. An explicit `./`
  or `../` path is untouched and gains no walk; precedence is unchanged, so an installed
  `bantu_modules/` package still beats a same-named folder, even a nearer one; a name that is
  genuinely absent is still reported. The candidate list is de-duplicated before any `stat()`,
  because the two walks overlap almost entirely inside a project. `realpath()` collapses the path
  before the climb starts, so a symlink pointing back at its own ancestor terminates.
  `tests/lang_module_cwd_test.sh` runs the module suite from six working directories and requires
  the same result from each; `tests/lang_module_stress.sh` covers 30 levels of distance, the
  64-level cap, the symlink cycle, both precedence rules and the cost of 200 deep resolutions.
- **[bug fix] The samples gate only ever tested the one directory that could not fail.**
  `tests/run_samples.sh` ran every sample from the repo root — the exact cwd that made the broken
  include above resolve — so CI was green the whole time the gallery was unusable. Each sample now
  runs twice, once from the root and once from its own directory, which is what a reader does. The
  second pass was confirmed against the original text: green from the root, `FAIL` from
  `samples/bplot`. Two further holes in that script are closed: it now `cd`s to the repo root and
  fails loudly if `samples/` is missing, instead of matching an empty glob and reporting
  "0 passed, 0 failed" with exit 0; and the second pass iterates the glob directly rather than
  through a pipe, since a `... | while` body runs in a subshell and would have discarded every
  failure it counted.
- **[bug fix] `make build` could not build on macOS, and the README's macOS steps named the Linux
  script.** Both ran `build.sh`, which links libcurl by its Linux soname, so the build compiled
  every translation unit and then died at the link step with
  `ld: library ':libcurl.so.4' not found`. `make build` now picks `build-mac.sh` on Darwin by
  `uname`, the README's step 3 names `build-mac.sh`, and that linker error is listed in the macOS
  troubleshooting table.
- **[bug fix] SECURITY: a 20 KB request body could kill the sua server.** `json.parse` recursed once
  per `{` or `[` with no depth limit, so a body of nothing but `[[[[...` walked off the native stack.
  Against the shipped v1.3.0 build, a 200 KB `POST` to a route whose handler only reads `$req.body`
  ended the process with **SIGSEGV (exit 139)** — an empty reply to that request and connection
  refused to every request after it. No handshake, no credentials, no route logic: any client could
  do it, and a reverse proxy would not see it coming. Nesting is now capped at 256 levels, which is
  far past any real document, and exceeding it raises a catchable Bantu error naming the limit and
  the fix. The sua request-body parse and the Web Push keypair read catch it internally — hostile
  input is not a server fault, so the handler simply sees `$req.body` as null and answers for itself.
  Verified end to end: the same bomb now returns normally and the next request is served.
- **[bug fix] Runaway recursion raises instead of crashing.** No call-depth guard existed anywhere in
  the evaluator, so every Bantu call being a real C++ recursion meant `def f($n) { return 1 + f($n - 1); }`
  survived 3,000 frames and died at 3,200 with **SIGSEGV (exit 139)** — no message, and no `try` that
  could catch it. From a sua handler it took the worker with it, and Windows was far worse: a 1 MB
  default thread stack against 8 MB on macOS puts the cliff near 400 frames. Calls are now capped at
  1,000 deep — a number chosen to hold on the smallest platform stack rather than one the stack
  imposes — and the limit raises an ordinary catchable error, so a recursive descent can be wrapped
  in `try` and recovered from. Functions, methods, constructors and mutually recursive pairs all
  count against the same limit. 21 assertions in `tests/lang_depth_test.b`.
- **[bug fix] `HEAD` no longer returns a body**, which RFC 7231 §4.3.2 forbids and which, on a reused
  connection, would be read as the start of the next response. It is served by the matching `GET`
  route unless a `HEAD` route was registered for that path, and `$req.method` still reports `HEAD`.
- **[bug fix] A known path with an unregistered method answers `405`** with an `Allow` header, not
  `404` — the path was right, only the verb was wrong.
- **[bug fix] Path parameters are percent-decoded.** `/user/a%20b` handed the handler the literal
  `a%20b`. Static file names are decoded too, and the traversal check now runs after decoding, where
  `%2e%2e` is visible as `..`.
- **[bug fix] Absolute-form request targets route correctly.** `GET http://host/path`, which RFC 7230
  §5.3.2 requires every server to accept, answered `404`.
- **[bug fix] A request with both `Content-Length` and `Transfer-Encoding` is refused with `400`.**
  It used to hang until the connection timed out. The two headers disagree about where the body
  ends, which is the shape of a request-smuggling attempt against a proxy in front, so the
  connection closes rather than guessing.
- **[bug fix] `+` on two lists concatenates them.** It read the numeric value of both lists and
  silently answered `0`. `[1, 2] + [3]` is now `[1, 2, 3]`, a new list with neither operand
  touched, as in Python. Only list `+` list changed. The branch sits in the existing non-number path,
  so number arithmetic is untouched. See `docs/language-features.md`; 13 assertions in
  `tests/lang_list_test.b`.
- **[bug fix] The Windows build compiles again.** Three branch hints on the interpreter's hot path used
  `__builtin_expect`, which MSVC does not have (C3861). They now go through `BANTU_UNLIKELY` in
  `platform_compat.hpp`, which is the same builtin on GCC and Clang and no hint on MSVC. The MSVC
  fallback for `mulOverflows` multiplied first and checked after — itself the signed overflow it
  guards against — and now checks before multiplying; it agrees with `__builtin_mul_overflow` on 676
  edge pairs under UBSan. CI's AST tag check globs `src/*.cpp` instead of a hand-kept list that had
  missed `raster_native.cpp`.
- **[bug fix] CI and release workflows run on supported runners and actions.** `actions/checkout@v4`,
  `upload-artifact@v4`, `download-artifact@v4` and `action-gh-release@v2` target the deprecated
  Node 20; they are now v7, v7, v8 and v3, all Node 24. The release job's `macos-13` Intel runner is
  retired, so a version tag could not build the x64 macOS package; it is `macos-15-intel` now, and
  `macos-14` (deprecated) is `macos-15`. `ubuntu-latest` is pinned to `ubuntu-24.04`, so the move to
  Ubuntu 26 (from 2026-10-19) happens as a deliberate change, not mid-release.
- **[bug fix] `return`, `break` and `continue` no longer cost a C++ exception.** They were thrown
  and caught, and a throw walks the stack with the unwinder: **8.9 µs per `return`** against 1.2 µs
  for the whole rest of a call, and the same again for every `continue`. They are now a pending signal
  that each statement list checks between statements, and that loops and calls consume. A call that
  returns costs what one that does not costs: 100,000 returning calls **891 → 145 ms**, 100,000
  continued iterations **887 → 71 ms**, `benchmarks/bench.b` **35.7 → 6.7 s**. No syntax or semantics
  change — `tests/lang_control_flow_test.b` (35 assertions, every construct) passes before and after,
  and so does every suite. Found by bplot's 4000×3000 stress figure, whose profile was dominated by the
  unwinder. Design: [`docs/control-flow-architecture.md`](docs/control-flow-architecture.md).

- **[bug fix] Every object a Bantu program created leaked.** `new ClassName()` allocated an instance
  that **nothing ever deleted**, so instances accumulated for the life of the process — measured at
  ~300 bytes each, and a program building 20,000 plotting figures reached **372 MB** of resident
  memory and was still climbing. A `sua` handler creating objects per request grew without bound
  until the worker was killed. Instances are refcounted now, like every other Bantu value: 20,000
  instances is **flat at 4.9 MB**.

  Refcounting does not collect **reference cycles** — two objects that point at each other keep each
  other alive, as in Swift or any other refcounted runtime without a cycle collector. If you build a
  graph with back-references, break the cycle when you are done or hold the back-reference as an
  index. This is documented in [`docs/language-features.md`](docs/language-features.md).

- **[bug fix] `&&` and `||` now short-circuit.** They evaluated the right-hand side
  unconditionally, so the universal guard idiom

  ```bantu
  if ($i < len($a) && $a[$i] == 9) { ... }    // died with "Index out of bounds"
  if ($d != null && $d["k"] == 1) { ... }     // indexed a null
  ```

  failed on exactly the boundary it was written to prevent — and any side effect on the right ran
  even when the left had already decided the answer. The result is still a boolean, so nothing that
  already worked changes value. A/B'd on a 1M-iteration arithmetic loop containing no logical
  operators at all, best-of-5 in both orderings: **540/541 ms before against 535/533 ms after**.


- **[feature] bplot — data visualisation, in the shape of matplotlib** — 100% pure Bantu, emitting
  SVG. A chart is three lines:

  ```bantu
  include "bplot" as plt;
  plt.plot([1, 2, 3], [2, 4, 9]);
  plt.savefig("chart.svg");
  ```

  `plot` `scatter` `bar` `barh`; `title` `xlabel` `ylabel` `legend` `grid` `xlim` `ylim`; `savefig`
  `show` `to_svg` `clf` `help`. Underneath is a Figure/Axes/Artist model over a swappable backend —
  matplotlib's own layering, which is what let it change output targets for twenty years without
  breaking its API — and the objects appear nowhere in the quickstart. `x` and `y` accept a Bantu
  list, a numba ndarray or an arctic column.

  **Ticking matches matplotlib's `MaxNLocator`**, verified against its own choices on twelve ranges
  including negatives, `1e-9` and `1e9`. **NaN breaks a line into segments** rather than emitting
  `points="NaN,12 …"`, which every browser renders as nothing at all with no error anywhere. **Path
  simplification** bounds the output by the canvas rather than the data: a 100,000-point line is one
  polyline of 26 KB against 1.4 MB unsimplified, a 54× reduction, rendered in 1.1 s.

  **Security.** SVG is not an image format the way PNG is — it is XML that browsers execute, and
  `sua` already serves `image/svg+xml`, so a chart title taken from a request parameter is a stored
  XSS. Every text node and attribute value is escaped at the point of emission, with **no opt-out and
  no raw-SVG hatch**; control bytes are stripped rather than escaped, because they are not
  representable in XML 1.0 at all and one of them turns the chart into a blank page; and colours are
  validated against a shape rather than interpolated into an attribute. That makes injection
  *through bplot* impossible, but it cannot make SVG stop being executable — if you serve charts
  built from untrusted data, serve them from a separate origin or under a strict CSP.

### Changed

- **[perf] The interpreter is 4–6× faster** — and not for the reason anyone expected. A profile of a
  20-million-iteration arithmetic loop put **`dynamic_cast` at 79.6 % of all interpreter time**:
  `evalNode` dispatched by trying each of 38 node types in turn, in the order they had been added, so
  every function call paid for nineteen failed hierarchy searches before reaching its own arm. `Value`'s
  192-byte size, the allocator and the environment's string hashing — the costs previously blamed for
  Bantu's speed — came to 20 % between them.

  Dispatch is now a tag on the node and a `switch`: O(1), and the same cost for the 39th node type as
  for the 1st.

  | | before | after | |
  |---|---|---|---|
  | 1M arithmetic while loop | 2,574 ms | **448 ms** | **5.7×** |
  | 1M comparison loop | 2,436 ms | **539 ms** | **4.5×** |
  | 500k unary negation | 1,171 ms | **200 ms** | **5.9×** |
  | 200k list index read | 575 ms | **101 ms** | **5.7×** |
  | 100k list index write | 213 ms | **41 ms** | **5.2×** |
  | 50k dict set | 178 ms | **45 ms** | **4.0×** |
  | `fib(24)` recursive | 1,910 ms | **1,535 ms** | 1.24× |

  Recursion gains least because a call is dominated by building an environment and copying arguments,
  not by dispatch. Measured on an i7-9750H, best-of across both A/B orderings. The full profile, the
  alternatives considered, and how a wrong tag is made a *compile* error rather than undefined
  behaviour are in [`docs/interpreter-performance.md`](docs/interpreter-performance.md).

- **[perf] `$s = $s + $part` and `$s += $part` are linear** — they were O(n²), because every `+` built
  a fresh string holding a copy of everything accumulated so far. Assembling 1.16 MB out of 40,000
  pieces moved ~23 GB and took **6,752 ms**; it now takes **23 ms**, and 200,000 appends take 112 ms.

  When the result of `x + y` is assigned straight back to `x`, `x`'s old value is dead the moment the
  assignment lands, so it is appended to rather than copied — the same fix CPython has had since 2.4.
  `join()` is still the right idiom when the pieces are already a list; the difference is that
  reaching for the obvious `+=` no longer falls off a cliff.

  This covers fields and elements too — `$fig.parts += $x`, `$a[$i] += $x`, `$this.buf = $this.buf +
  $x` — which matters because accumulating through a field is what object-oriented code actually
  does. Left out, it would have been **64× slower than the identical code accumulating into a local**
  (1,413 ms against 22 ms for 40,000 appends); it now matches at 18 ms.

  Semantics are unchanged, and `tests/lang_perf_test.b` is mostly about proving it: an assignment
  inside a function still creates a local rather than mutating a global, `$t = $s` still keeps its own
  copy, `$s = $s + $s` still reads the old value, `const` still raises, and numbers, lists, dicts and
  native handles still take the ordinary operator path. A field target is held to a stricter rule
  than a local — no operand may run code at all — because a callee holding the same dict can replace
  the string being appended to, where Bantu's function-local assignment makes that impossible for a
  plain variable.

### Added

- **[feature] Scalar maths** — the language had `abs ceil cos floor log max min pow round sin sqrt
  tan random` and nothing else. It now also has the constants `PI TAU E INF NAN` and the functions
  `exp expm1 log1p log2 log10 cbrt asin acos atan atan2 hypot sinh cosh tanh asinh acosh atanh trunc
  sign fmod copysign degrees radians clamp isnan isinf isfinite`. Domain behaviour is IEEE 754's —
  `acos(2)` is `NaN` rather than an error, `log(0)` is `-inf`, NaN propagates — and a non-number
  argument raises a catchable error naming the argument and its type.

  `isnan`, `isinf` and `isfinite` close a real gap: these values were always *producible* — `log(0)`
  is `-inf`, `sqrt(-1)` is `nan`, `pow(10, 400)` is `inf` — and there was no way to test for one.

- **[feature] `join(list [, sep])`** — the inverse of `split()`, which has existed since v1.0 while
  its counterpart never did. That mattered more than it sounds: without `join`, the only way to build
  a string in a loop was `$s = $s + $part`, and that is **O(n²)** — every `+` copies the whole
  accumulated string. Forty thousand appends took **6,752 ms**; collecting the same parts with `push`
  and joining once takes **147 ms + 7 ms**, and is linear rather than quadratic.

### Fixed

- **[bug fix] `benchmarks/bench.b` called `sua.clock()`, which does not exist** — so it raised on its
  first benchmark, `benchmarks/run.sh` has been failing, and the numbers published in
  `benchmarks/results.md` and `benchmarks/README.md` came from a script that no longer ran. It now
  uses the global `clock()`, which already returns milliseconds — the `* 1000.0` it applied was wrong
  as well.

- **[bug fix] `max(1, 2, 9)` answered 2** — `max` and `min` read only their first two arguments and
  silently ignored the rest, in every shipped build. Both are now variadic, and a single list
  argument is reduced over it, so `max($points)` takes the range of a 100,000-element list in 13 ms
  instead of a 100,000-iteration loop. The two-argument form is unchanged. NaN propagates
  (`max(1, NAN, 3)` is `NaN`), matching NumPy's `max` as against its separate `nanmax`, because a
  primitive should not silently discard a value it was handed.

- **[bug fix] `$a[$i]` copied the entire list to read one element** — evaluation returns values by
  value and a list owns its elements inline, so reading one element out of a 20,000-element list
  deep-copied all 20,000, each a ~190-byte struct carrying a string, a vector, a `std::function` and
  three `shared_ptr`s. **Every loop over a list in every Bantu program was quadratic.** Indexing now
  borrows a pointer to the live container instead.

  | | before | after |
  |---|---|---|
  | 10,000 reads | 1,919 ms | **26 ms** |
  | 20,000 reads | 8,093 ms | **52 ms** |
  | 100,000 reads | ~3.4 min (extrapolated) | **282 ms** |

  Nothing about list semantics changed — `$b = $a;` is still a copy — and a read of a missing dict
  key still does not create it. Dicts and class instances never had this problem: they hold a
  `shared_ptr`, which is also why they have reference semantics and lists do not.

- **[bug fix] `str(1e21)` answered `"-9223372036854775808"`** — any integral double was cast to
  `long long`, and converting a floating-point value outside the destination integer range is
  undefined behaviour; it saturates to `INT64_MIN` on x86-64 and ARM64. Reachable from
  `pow(10, 21)`, and from any numba reduction whose total exceeds 2⁶³. It now prints `1e+21`, and
  `num(str($x))` round-trips at every magnitude.

### Added

- **[feature] arctic frames and series convert to numba arrays** — `$series.to_ndarray()` hands the
  column's own memory to numba without copying it, and `$frame.to_ndarray()` builds a matrix ready
  for `solve` or `lstsq`, optionally choosing and ordering the columns. Going the other way,
  `arctic.from_columns({...})` and `arctic.from_column(name, col)` build a frame or a series from
  native columns directly, so data coming back from numba does not have to be turned into a Bantu
  list first. `Series` also gained 21 maths methods — `.sqrt()`, `.exp()`, `.log()` and the rest —
  which work without numba and keep nulls as nulls.

- **[feature] arctic columns and numba arrays convert between each other** — `nd_from_column($c)`
  hands a column's data to numba **without copying it**, so a million-row column becomes an array in
  a millisecond; `nd_to_column($a)` copies back; and `nd_from_frame([$c1, $c2])` turns a set of
  columns into a matrix ready for `nd_solve` or `nd_lstsq`. A column with nulls is refused rather
  than quietly turned into NaN — arctic distinguishes "no value" from "not a number" and an array
  cannot — and converting NaN back into null is something you ask for explicitly.

- **[feature] arctic gained 21 maths functions** — `col_sqrt`, `col_exp`, `col_log`, `col_sin` and
  the rest. Nulls pass through as nulls. A domain error such as `col_sqrt(-1)` gives NaN and stays
  non-null, because the value was there; the function simply has no real answer for it.

- **[feature] numba is installable** — `bantu add numba`, then `include "numba" as np;`.
  `numba/numba.b` is the public API in plain Bantu, with sensible defaults the raw builtins cannot
  have (`np.arange(0, 10)` rather than `nd_arange(0, 10, null)`), plus composed helpers built from
  the same pieces: `polyfit`, `polyval`, `interp`, `gradient`, `cov`, `corrcoef`, `meshgrid`,
  `moving_average` and `trapz`. `np.help()` lists the API and `np.info($a)` describes an array.
  Documented in `docs/numba.md`, with four runnable programs in `samples/numba/`.

- **[feature] Samples are executed by CI** — `tests/run_samples.sh` runs every program under
  `samples/` and every package smoke test, and fails the build if one errors. Documentation rots
  silently: an example that stopped working still looks right in the docs, and the first person to
  find out is a new user in their first five minutes.

- **[feature] numba does linear algebra** — `matmul`, `solve`, `inv`, `det`, `cholesky`, `qr`,
  `lstsq`, `eigh`, `svd`, `pinv`, `norm`, `matrix_rank` and `cond`, all written from scratch with no
  external library. A 500×500 system solves in 23 ms to a residual of 1e-14; a 1000×1000 matrix
  multiply runs at 7.8 GFLOP/s.

  Degenerate input raises rather than returning something that looks like an answer: a singular
  matrix points you at `lstsq` or `pinv`, a matrix that is not positive definite says so and suggests
  `solve`, and `eigh` on a non-symmetric matrix names the element that broke the symmetry instead of
  quietly symmetrising it and answering a different question.

  Not included, deliberately: eigenvalues of a general non-symmetric matrix. Doing it properly needs
  complex arithmetic the language does not have, and a fragile version is worse than none — `eigh`
  already covers covariance matrices, PCA and graph Laplacians.

- **[feature] Arrays work with the ordinary operators** — `$a + $b`, `2 * $a`, `-$a`, `$a > 0.5`,
  `$m[1]`, `$m[1][2] = 99` and `$vals[$vals > 20] = 0` now mean what they look like on a numba array.
  Every one of these paths was previously dead: `$array + 1` read a number field that is always 0 for
  a handle and silently produced `1`, indexing returned null, and index assignment threw. Methods are
  available too — `$x.multiply($x).add($x).sum()` — bound to the same functions the `nd_*` builtins
  use, so the two spellings cannot drift apart.

  Two deliberate choices. `$m[1]` on a 2-D array is a **view**, so writing to it changes the
  original — the opposite of a nested list, and worth knowing. And `==` stays an identity comparison
  rather than becoming element-wise, so `if ($a == $b)` keeps meaning what it says; `nd_array_equal`
  and `nd_allclose` are the element-wise forms.

  Nothing else moved: strings still concatenate, `==` on lists and dicts is still structural, `&&`
  and `||` are unchanged, and the interpreter's hot paths measured within the noise floor.

- **[feature] numba summarises data** — 20 reductions (`sum`, `mean`, `std`, `var`, `min`, `max`,
  `median`, `quantile`, `argmin`, `argmax`, `any`, `all`, the `nan*` forms and more), each taking an
  axis — one, several, or all — and an optional `keepdims` that leaves the reduced axis as length 1
  so the result broadcasts straight back against the input. Plus running totals (`cumsum`,
  `cumprod`, `cummax`, `cummin`, `diff`), sorting (`sort`, `argsort`, `searchsorted`, `unique`,
  `bincount`, `histogram`) and indexing (`take`, `put`, `compress`, `nonzero`).

  Summing is accurate, not merely fast: adding ten million copies of `0.1` comes out with a relative
  error of 2e-16, where an ordinary running total would drift by about 2e-12. Empty input returns the
  operation's identity where there is one — nothing sums to 0 and nothing multiplies to 1 — while
  `min` of nothing raises, because any answer would be a wrong one.

- **[feature] numba can do arithmetic** — element-wise operations across ~55 functions: arithmetic,
  29 transcendentals, comparisons, boolean logic, `nd_where`, `nd_clip`, `nd_isclose` and
  `nd_allclose`. Shapes broadcast the way NumPy's do, so a `(2,3)` array and a `(3,)` row combine
  without copying anything, and a mismatch names the axis and both extents rather than saying only
  "shape mismatch". Scalars and ordinary Bantu lists work as operands directly — `nd_add($a, 2)`.
  Every function takes an optional destination, which is what lets a loop over large arrays run in
  constant memory instead of allocating a new 80 MB result each iteration.

- **[feature] numba's allocation limit is enforceable by whoever runs the process** —
  `BANTU_ND_MAX_BYTES` sets a hard ceiling on the memory numba may hold, read once at startup.
  `nd_max_bytes(n)` can lower a program's own limit but never raise it past that, so an operator
  running untrusted Bantu can cap it and a script cannot opt out. The limit now bounds **total live
  bytes**, not one allocation at a time, because a loop is how a request handler actually exhausts a
  server. `nd_live_bytes()` reports what is currently held. A malformed env value keeps the default
  rather than silently disabling the limit.

- **[feature] `nd_shares_memory(a, b)`** — whether two arrays address any of the same memory, the
  question you need before writing into one while reading the other. Conservative in the same way as
  NumPy's `may_share_memory`: overlapping extents count as sharing even where the stride patterns
  would never actually collide.

- **[feature] `include "<package>"` resolves installed packages** — `bantu add <pkg>` installs into
  `./bantu_modules/<pkg>/`, but the module resolver had no rule for that directory, so an installed
  package could only be reached by writing out its full path
  (`include "./bantu_modules/numba/numba.b" as np;`). A **bare** name now searches
  `bantu_modules/<name>/` beside the importing file and under the working directory, honouring the
  package's `package.json` `"main"` and falling back to `<name>.b`, `index.b`, `main.b`. Explicit
  relative paths are unaffected, so `./x.b` still means exactly what it says.

- **[feature] `print()` shows what a native handle contains** — a `NATIVE_HANDLE` stringified to
  `"<column>"`, which named the type and nothing else, so the only way to look at an arctic column
  was to materialize it into a Bantu list first. `Value::toString` now consults a registry of
  renderers keyed by handle tag, and each native layer registers one for the type it owns.
  Summarization follows NumPy's convention — every element up to 1000, then three from each end —
  so printing a five-million-row column is O(1):
  `print($c)` → `[1, 2, 3]  (len=3, dtype=f64)`.

- **[feature] Progressive Web Apps in `sua` (`sua.pwa`)** — any Bantu web app becomes installable and
  offline-capable from one config call. Modelled on Python's **django-pwa**; the research and design
  notes are in [docs/pwa-research.md](docs/pwa-research.md).
  `sua.pwa.configure({...})` takes one flat dict (the `PWA_APP_*` settings minus the prefix) and
  auto-registers **`/manifest.json`**, `/manifest.webmanifest`, **`/serviceworker.js`**,
  **`/offline`** and **`/pwa.js`**. The worker is served from the ROOT so its scope covers the whole
  origin — the single most common PWA bug. The generated worker precaches assets, serves navigations
  network-first with a cache and offline-page fallback, cleans up old cache versions, and handles
  `push`/`notificationclick`. `sua.pwa.meta()` renders the `<head>` block (django-pwa's
  `{% progressive_web_app_meta %}`); with `auto_inject` on it is patched into served HTML
  automatically, so an existing app becomes installable without touching a template.
  `window.BantuPWA` (from `/pwa.js`) exposes registration, `beforeinstallprompt` capture,
  `promptInstall()` and push subscription. Tests: `tests/sua_pwa_test.b` (101) and
  `tests/sua_pwa_http_test.sh` (32, boots a real server and curls it).
- **[feature] Web Push notifications (`sua.push`)** — real RFC 8291 (`aes128gcm`) payload encryption
  and RFC 8292 (VAPID) signing, which django-pwa does *not* provide (that is `django-webpush`).
  `sua.push.keys(path)` generates the VAPID keypair once and reuses it; `configure()` registers the
  subscribe endpoint; `send()`/`send_all()` deliver, and `send_all` **prunes subscriptions the push
  service reports as gone** (404/410). Subscriptions live in their own sqlite store and can be
  grouped by `tag`. Payloads are capped at 3993 octets and rejected before any network call.
- **[feature] P-256 and AES-128-GCM (`p256.hpp`, `aes_gcm.hpp`)** — self-contained, no new
  dependency, compiled unconditionally. Needed because Web Push mandates P-256, which libsodium does
  not provide; see **DECISIONS D14** for why this is a documented exception to "never hand-roll
  crypto" and the mitigations that make it acceptable (complete exception-free point formulas,
  no secret-dependent branches or memory indices, deterministic RFC 6979 nonces, computed rather
  than transcribed constants, validated public-key import). A known-answer selftest
  (FIPS 197, NIST GCM, RFC 5869, RFC 6979 §A.2.5, RFC 5903 — 52 checks) runs once on first use and
  **fails closed**: on any failure `has_native("webpush")` is false and every entry point returns
  `null`. Atoms are exposed as `webpush_*` plus `b64url_encode`/`b64url_decode`.
  Tests: `tests/webpush_test.b` (53).
- **[feature] `sua.http.request(opts)`** — the general HTTP client form, with arbitrary request
  headers and binary-safe bodies (string, byte-list, or object auto-serialised to JSON).
  The convenience helpers could not set an `Authorization` header at all.
- **[feature] `bantu init --pwa <name>`** — scaffolds an installable app: server with PWA and push
  wired up, offline page, placeholder icons, and a README explaining installability and key handling.
- **[feature] `file_exists(path)`** — `readfile()`/`open()` raise on a missing file, so there was no
  way to write a "create it if absent" flow in Bantu.
- **[feature] `docs/sua.md`** — the first reference for the sua framework: routing, `$req`/`$res`,
  static files, PWA, push, the HTTP client, and an honest list of known limitations.
- **[feature] ChatBantu is now a PWA** — installable, offline-capable, and pushes notifications while
  closed. Every existing route is untouched; `notify()` additionally sends a Web Push tagged to the
  recipient, and degrades to in-app-only when push is unavailable.

### Fixed

- **[bug fix] Least squares on tall data killed the process** — fitting 200,000 rows by 3 columns
  tried to allocate an intermediate matrix of 200,000 by 200,000, which is 320 GB, and the process
  was killed outright. Tall data is the normal case for a regression. The same fit now takes 9 ms.

- **[bug fix] numba's linear algebra could allocate past its own memory limit** — the working
  storage for `solve`, `qr` and the rest allocated directly rather than through the accounting that
  bounds every other numba allocation, so the limit that exists to stop the process being killed
  could be reached around. It now raises, naming the matrix size it wanted and the limit it broke.

- **[bug fix] "Cannot call non-function value" now says what went wrong** — it names the thing you
  tried to call and what it actually holds, and mentions the usual cause: Bantu keeps variables and
  functions in one namespace, so `$len = 3` replaces the `len()` function for the rest of the scope
  and every later `len(...)` fails.

- **[bug fix] Keywords could not be used as property names** — `$d.number`, `$d.string`,
  `$d.delete` and `$a.any()` all failed with "Expected property name after '.'", because the parser
  kept a hand-written list of which keywords were allowed after a dot and it was incomplete. Any
  word now works there, which is safe because a property name can only follow a dot. Latent for
  anyone whose dict happened to use one of those keys.

- **[bug fix] `samples/blogsite` called a database method that does not exist** — `sua.sqlite.open`
  is the API; the sample said `connect`. Broken for long enough that the shipped release reproduces
  it.

- **[bug fix] An array combined with null or a dict silently produced 0** — falling through to
  numeric addition of two non-numbers. It now raises and says what arrived.

- **[bug fix] Storing NaN or infinity in an integer array corrupted it silently** — writing NaN into
  an `i64` numba array stored `-9223372036854775808`, and writing infinity stored `0`, which is worse
  because it looks like a real answer. Neither has an integer representation, and nothing said so. It
  now raises and names the fix. Note that Bantu has a single number type, so `nd([1.0, 2.0])` creates
  an **integer** array — `1.0` and `1` are the same value — which is why this was reachable from
  ordinary-looking code. Ask for `"f64"` explicitly when an array needs to hold NaN.

- **[bug fix] Bantu could not read the numbers it prints** — `str(0.000012345678)` produces
  `"1.23457e-05"`, but writing that back into a program failed with `Undefined variable: e`, because
  the lexer stopped at the `e` and read the rest as an identifier. Scientific notation now lexes
  (`1e3`, `1E3`, `2.5e2`, `1e-3`, `1e+3`), so anything `str()` emits can be read back. The JSON
  parser accepted exponents all along, so the two halves of the language had disagreed about what a
  number is. A variable named `e` still works, and `2.5.round()` still parses — the exponent is only
  consumed when digits actually follow.

- **[bug fix] numba array slicing accepted arguments that were not numbers** — `nd_slice` read the
  numeric field of whatever `Value` it was given, which is `0` for a list, a string or null, so
  `nd_slice($m, [[[1,2], null, null], null])` was silently treated as index `0` instead of being
  rejected. Very large bounds were then converted in a way that is undefined outside the integer
  range, so a start of `1e300` quietly produced an empty array rather than an error. Every argument
  is now type-checked and bounded, and the message names the axis and which part was wrong.

- **[bug fix] A slice step could corrupt an array's strides through signed overflow** — on an array
  whose axis stride was 8, a step near `-2^62` overflowed `stride * step` and wrapped it to **0**,
  producing an array with a zero stride that was still marked writable. That is the exact state
  broadcast views are made read-only to prevent, and signed overflow is undefined behaviour rather
  than merely a wrong number. Both products are now checked.

- **[bug fix] numba's random stream and memory limit were shared across sua requests** — sua runs
  each connection's handler on its own thread, and both were process-wide. `nd_seed()` in one
  request therefore changed the random numbers every other in-flight request received — the same
  problem numba carries its own generator to avoid — and concurrent updates to the limit were a data
  race. The generator is now per-thread and the counters are atomic. Each thread seeds its own
  stream.

- **[bug fix] numba error messages repeated the builtin's name** — errors read
  `nd_slice: nd_slice: step cannot be zero on axis 0`, because the wrapper prefixed the name onto
  messages that already carried it.

- **[patch] Appending to a list was O(n²); it is now O(1)** — two independent causes, both
  pre-existing and both reproducible on the shipped release binary.
  `push` returned the mutated list, and a Bantu list is a `std::vector<Value>` with value semantics
  where each `Value` is ~190 bytes carrying a string, a vector, a `std::function` and three
  `shared_ptr`s — so every append deep-copied the whole list. **20,000 pushes took 9,616 ms; they
  now take 70 ms.** 100,000 went from roughly four minutes to 271 ms — `bantu bench`'s own
  "list push 100k" could not finish in ten minutes on the release binary and now runs at
  250 ms/iter. Separately, `len($var)` copied its argument, which made the common
  `$out[len($out)] = $v` idiom quadratic: **7,027 ms → 58 ms** at 20,000 items. That idiom is used
  throughout `hash.b` and `crypto.b`, whose pure-Bantu paths were therefore quadratic in input
  length.
  Semantics are preserved: `$x = push($x, v)` still returns the list (the parser now records that a
  call's result is discarded, so only the throwaway case skips the copy), `$l.push(x)` returns the
  new length as in JavaScript, and every `len()` answer is unchanged including a user-defined `len`
  shadowing the builtin. Hot paths unmoved — 1M-iteration arithmetic loop 2,336 → 2,186 ms,
  `fib(24)` 1,906 → 1,941 ms, 50k dict set 171 → 178 ms. Gate:
  [`tests/lang_list_test.b`](tests/lang_list_test.b).

- **[bug fix] Including the same module twice bound nothing** — the cycle guard returned before the
  alias was defined, so if two of your files both did `include "arctic" as arctic;`, whichever
  loaded second was left with an undefined `arctic` and the only clue was a line on stderr. Any
  application with more than one module hit this. Modules are now cached by canonical path and every
  later include binds that same namespace object, so one module means one namespace — as in Node. A
  genuine circular include is reported by name and skipped. `sua.include()` had the same defect in a
  different shape (a second call returned `{"_cached": true}` instead of the module) and now shares
  the cache. Gate: [`tests/lang_module_test.b`](tests/lang_module_test.b).

- **[bug fix] Outbound HTTP truncated binary bodies at the first NUL byte** — `CURLOPT_POSTFIELDS`
  was set without `CURLOPT_POSTFIELDSIZE`, so libcurl called `strlen()` on the buffer. An
  `aes128gcm` push body starts with 16 random octets, so roughly two in five would have been
  silently truncated. Bodies are now length-explicit.
- **[bug fix] TLS certificates were never verified** — `CURLOPT_SSL_VERIFYPEER` was hard-coded to 0,
  making every outbound HTTPS request unauthenticated. Verification is now **on by default**, with an
  explicit per-request `"insecure": true` escape hatch (**DECISIONS D15**).
- **[bug fix] `sua.http.*` logged every request URL to stdout** — unconditionally, which would have
  written subscriber push endpoints into application output. The trace is now opt-in and goes to
  stderr.
- **[bug fix] Static file MIME types** — the table covered nine extensions and lacked
  `.webmanifest` (required for a manifest served as a file), fonts, WebP/AVIF, WASM, and media.
  Now ~28 types. HTML and manifests are also served `no-cache` so a stale shell cannot pin itself.

- **[feature] Native digest accelerators (hash performance)** — byte-identical C++ fast paths for
  MD5/SHA-1/SHA-224/SHA-256/HMAC-SHA256 (`crypto_native.hpp`), which the `hash` module transparently
  delegates to via a new `has_native(name)` feature check, falling back to the pure-Bantu reference
  when absent. Throughput goes from ~3 KB/s to **hundreds of MB/s**; `hash_file` now reads+digests a
  file entirely in C++ (a 5 MB file hashes in ~0.15 s, matching `shasum`). A differential test
  (`tests/crypto_differential_test.b`, 69 assertions) asserts native == pure at every block boundary.
- **[feature] SHA-512 / SHA-384** — `hash.sha512`/`hash.sha384` (+`_hex`/`_bytes`). Native-only
  (64-bit words can't be represented exactly by Bantu's float64); return `null` on a build without
  the accelerator. Validated against the official vectors.
- **[feature] Authenticated encryption + password hashing (libsodium, opt-in)** — `crypto.encrypt`/
  `decrypt` (XChaCha20-Poly1305-IETF, random per-message nonce, constant-time tag; `null` on
  tamper/wrong-key) and `crypto.hash_password`/`verify_password` (argon2id). Backed by libsodium via
  `crypto_sodium.hpp`; **compiled only with `BANTU_SODIUM=1`** (statically linked), so the default
  build gains no runtime dependency. Guard with `crypto.encryption_available()`. Covered by
  `crypto/crypto_encrypt_test.b` (skips cleanly when not built in).
- **[feature] `eprint(...)` builtin** — writes to stderr (diagnostics/warnings without corrupting
  stdout).

### Changed

- **[feature] Transitive dependency resolution** — `bantu add <pkg>` now installs the package's
  declared `dependencies` recursively (cycle-safe), so e.g. `bantu add crypto` auto-pulls `hash`.
  `crypto`/`uuid` manifests declare their `hash` dependency. No-dependency packages behave as before.
- **[patch] MD5/SHA-1 misuse guard** — `md5(...)`/`sha1(...)` full digests now emit a one-time
  stderr notice steering to SHA-256/HMAC (silence with `hash.allow_insecure(true)`); the `*_bytes`
  cores used by UUID v3/v5 stay silent.

### Fixed

- **[bug fix] CSPRNG portability + fail-closed** — `randbytes`/all secret material now sources OS
  entropy on Windows (`BCryptGenRandom`) and Linux (`getrandom(2)` → `/dev/urandom`) as well as
  Apple/BSD, and **fails closed** (errors rather than ever falling back to a predictable PRNG).

- **[bug fix] Function-local variable scoping** — a plain assignment `$x = v` inside a function used
  to walk the whole scope chain and mutate a caller's or a global variable of the same name. A
  callee reusing a caller's loop counter (e.g. `$i`) would reset it, causing infinite loops. Plain
  assignment is now **function-local** (Python-style): it resolves only up to the enclosing function
  boundary and otherwise defines a local; reads still fall through to enclosing scopes so functions
  can read globals. Module top-level `$vars` now correctly stay in the module (and are exposed as
  namespace members) instead of leaking into global. Implemented via an `Environment::assign()` with
  a `functionScope` boundary flag on function-call envs, module envs, and the global root. OOP
  dispatch/inheritance untouched. Guarded by `tests/scope_test.b`; no regressions (lang/classes,
  ORM, Sua, random all green). This is what let the hash/HMAC/UUID functions be called in loops.

### Added

- **[feature] Native crypto primitives** — additive builtins in the interpreter enabling
  production-grade cryptography written in pure Bantu: 32-bit bitwise/modular ops
  (`band/bor/bxor/bnot/shl/shr/rotl/rotr/add32/mul32`), byte/hex conversion (`bytes/frombytes/ord/
  tohex/fromhex`, with `chr` extended 0–127 → 0–255), an OS CSPRNG (`randbytes`), and constant-time
  `ct_equal`. Bytes are represented as a Bantu list of 0–255. Covered by
  `tests/crypto_primitives_test.b` (40 assertions).
- **[feature] `hash` package** — MD5, SHA-1, SHA-224, SHA-256 and HMAC-SHA256, written in pure
  Bantu on the primitives above and **bit-exact to the RFC/NIST test vectors** (cross-checked vs
  `shasum`/`md5`/`openssl`), plus non-crypto `djb2`/`fnv1a` and `hash_file`. MD5/SHA-1 documented as
  non-secure (checksums/UUID-namespace only). `hash/hash_test.b` (25 vectors). Docs `docs/hash.md`.
- **[feature] `crypto` package** — OS-CSPRNG secure random (`random_bytes`, `token_hex`,
  `token_urlsafe`, unbiased `random_int`), HMAC-SHA256 with constant-time `verify_hmac`,
  HKDF-SHA256 (RFC 5869), and base64/base64url/hex (RFC 4648). AES and password-KDFs are
  intentionally out of scope (a future vetted native layer). `crypto/crypto_test.b` (31 tests).
  Docs `docs/crypto.md`.
- **[feature] `uuid` package** — RFC 4122 / RFC 9562 `uuid4` (CSPRNG), `uuid7` (time-ordered),
  `uuid3`/`uuid5` (name-based, bit-exact to RFC vectors), namespaces, and
  `parse/format/is_valid/version_of`. `uuid/uuid_test.b` (17 tests). Docs `docs/uuid.md`.
- **[feature] `random` standard-library package** — a Python-style random-number module written
  entirely in Bantu (`random/random.b`), with a **seedable** pure-Bantu generator so
  `random.seed(n)` reproduces sequences exactly (Bantu's built-in `random()` is a
  Mersenne-Twister that cannot be seeded). API: `seed`/`getstate`/`setstate`, `random`, `uniform`,
  `randint`, `randbelow`, `randrange`, `randrangeStep`, `randbool`, `choice`, `choices`,
  `choicesUniform`, `sample`, `shuffle` (returns a copy — Bantu lists are pass-by-value),
  `gauss`/`normalvariate`, `expovariate`, `triangular`, and `getrandbits`. Engine is a 32-bit LCG
  whose arithmetic stays exact in doubles; documented as non-cryptographic. Include with
  `include "./random.b" as random;`. Covered by `random/random_test.b`; docs at `docs/random.md`.

## [1.3.2] — 2026-09-06

WebSocket + voice release: real-time bidirectional communication via
`sua.ws` namespace with binary frame support for voice/audio data.
Also includes a collaborative IDE demo with chat, voice, and live code
editing.

### Added

- **[feature] WebSocket support (`sua.ws` namespace)** — Bantu now has
  true real-time bidirectional communication via WebSockets (RFC 6455).
  No more HTTP long-polling — this is Socket.IO-speed (sub-50ms latency).
  New builtins: `sua.ws.on`, `sua.ws.send`, `sua.ws.broadcast`,
  `sua.ws.clients`, `sua.ws.send_binary`, `sua.ws.broadcast_binary`,
  `sua.ws.send_to`.
- **[feature] Binary WebSocket frames** — voice/audio data can be
  transmitted as binary frames (opcode 0x02). The on(message) handler
  receives `{data, bytes, binary, client, json}` where `bytes` is
  a list of 0-255 integers and `binary` is true.
- **[feature] Collaborative IDE** — chat + voice + real-time code
  editing demo using CodeMirror, all powered by Bantu WebSocket.
- **[feature] SHA-1 + Base64** — inline implementations for the
  RFC 6455 WebSocket handshake.
- **[feature] Wildcard /* route matching** — enables SPA fallback
  for `bantu-auto-frontend`.

### Changed

- Bumped version constant in `main.cpp`: `1.3.1` → `1.3.2`.

## [1.3.1] — 2026-09-06

Installer + tooling release: real Windows installer with brand icon, live linting in
VS Code that shows red squiggles on syntax errors as you type, and a new `sua.udp`
namespace for native UDP networking. **No language semantics changed** — every v1.3.0
program runs unchanged.

### Added

- **[feature] Native UDP networking (`sua.udp` namespace)** — Bantu can now open raw UDP
  sockets and speak UDP-only protocols directly. Seven new builtins:
  `sua.udp.socket`, `sua.udp.bind`, `sua.udp.send_to`, `sua.udp.recvfrom`,
  `sua.udp.send` (one-shot), `sua.udp.close`, `sua.udp.getsockname`. Verified against
  real DNS (8.8.8.8), STUN (stun.l.google.com), and self-echo. Enables STUN/TURN servers,
  DNS clients, IoT relays, real-time games, all in pure Bantu.
- **[feature] Windows installer with brand icon** — the NSIS installer now embeds the
  official Bantu icon (multi-resolution .ico, 16/32/48/64/128/256 px). Shows in the
  installer wizard, Add/Remove Programs, file associations, and Start Menu shortcuts.
- **[feature] Live linting in VS Code** — the Bantu VS Code extension's
  `diagnosticsProvider.ts` runs `bantu lint --json` on the current buffer every
  300 ms (debounced). Syntax errors show as red squiggles as you type, not only on save.
  The interpreter's compile gate refuses to `run`/`build` files that still contain
  errors, so the editor and the toolchain agree.
- **[feature] VS Code extension icon** — replaced the placeholder blue-B with the
  official Bantu icon at 256×256 px (extension-icon.png) and 64×64 px (file icons).

### Changed

- Bumped version constant in `main.cpp`: `1.3.0` → `1.3.1`.
- VS Code extension package version: `1.3.0` → `1.3.1`.

### Compatibility

- v1.3.1 is a drop-in replacement for v1.3.0. No language changes, no breaking API
  changes. All v1.3.0 programs run unchanged.

## [1.3.0] — 2026-07-10

Core-language correctness release: the features that were advertised via keywords but silently
failed now work, the parser can no longer spin on a bad token, and several requested capabilities
(dict iteration, file I/O, FFI, parameterized SQL) land. **Object-oriented features were not
touched.**

### Fixed

- **[bug fix] Compound assignment** — `+=`, `-=`, `*=`, `/=` now apply the base arithmetic
  operator (the parser had passed the compound token `PLUS_EQUALS` straight into the evaluator,
  which rejected it as "Unknown operator"). This also removes an infinite loop where a `for`
  counter using `i += 1` never advanced. (`parser.hpp` `parseAssignment`)
- **[bug fix] `break` / `continue`** — were inert no-op nodes; they now compile to real AST nodes
  and throw the loop-control signals that `while`/`for`/`each` already caught.
- **[bug fix] `try` / `catch`** — runtime errors are now actually catchable. `ErrorHandler` throws
  a `BantuError` instead of merely printing, so `catch ($e)` receives a structured
  `{message, type, line}` (or the thrown value for `throw`).
- **[bug fix] Deterministic parser recovery** — a syntax error is reported once and the parser
  synchronizes to the next statement instead of re-reading the stuck token forever. `bantu run`
  now prints all diagnostics and refuses to execute (compile gate).
- **[bug fix] `$`-prefixed reserved words** — `$db`, `$create`, `$list`, `$switch`, … are valid
  variable names again; the `$` sigil forces the following word to be an identifier.
- **[bug fix] Bare `return;`** — returning with no value (or at the end of a block) yields null
  instead of a parse error.
- **[bug fix] `push()`, `$l.push()` and `$l.pop()` now mutate** — all three captured the list by
  value and were silent no-ops. They are resolved against the real storage now. `push()` returns
  the mutated list, so the older `$l = push($l, x)` idiom works correctly too.
- **[bug fix] ORM binds values instead of escaping them** — `orm/orm.b` now emits placeholders and
  collects bound parameters (SQLite `?`, PostgreSQL `$1…$n`), retiring string interpolation as the
  injection boundary. `_escape()` remains only for identifiers/DDL defaults and dialects without a
  parameter path. Covered by injection tests in `orm/orm_test.b` (61 assertions).
- **[patch] `sua.mysql.*` documented as a simulation** — `HAS_MYSQL` is defined by CMake but never
  referenced by the evaluator, so MySQL returns canned rows regardless of build flags, and
  `drivers/mysql_driver.hpp` / `drivers/postgres_driver.hpp` are included by nothing. The README's
  "real with `-DBANTU_MYSQL=ON`" claim is corrected; see `docs/v1.3.0-status.md`.

### Added

- **[feature] `switch` / `case` / `default`** — `switch ($x) { case 1 { … } default { … } }`,
  braces required, no fallthrough (first match wins).
- **[feature] `throw`** — `throw <value>;` raises any value; caught by `try/catch`.
- **[feature] `const` is truly constant** — reassigning a `const` binding is now an error (like
  Java `final`), enforced at runtime and flagged by the linter. The referenced object may still
  be mutated.
- **[feature] Anonymous functions** — `def($a, $b) { … }` is a first-class value (usable as a
  dict entry, argument, etc.).
- **[feature] Python-style `for … in …`** — `for $x in $list { }` and
  `for $key, $value in $dict.items() { }`; `each` also accepts a second variable.
- **[feature] Dict iteration & methods** — `$d.items()`, `$d.keys()`, `$d.values()`,
  `$d.size()`, plus `keys()`/`values()`/`entries()` builtins; `.size()` on lists/strings.
- **[feature] In-place list mutators** — `append(l, x)`, `pop(l)`, `insert(l, i, x)`,
  `remove(l, i)`, `extend(l, l2)`.
- **[feature] Python-style file I/O** — `open(path, mode)` (`"r"`/`"w"`/`"a"`),
  `read`, `readline`, `readlines`, `write`, `close`, plus one-shot `readfile`, `writefile`,
  `appendfile`.
- **[feature] FFI via libffi** — `loadlib("libm.dylib")` + `func(lib, "sqrt", "double",
  ["double"])` returns a callable that invokes the C symbol. Types: `int`, `double`, `string`,
  `pointer`, `void`. Built in on Linux/macOS (`-DBANTU_FFI -lffi -ldl`).
- **[feature] Parameterized SQL** — `sua.sqlite.exec/query(sql, [params])` binds `?` placeholders
  via prepared statements, and `sua.postgres.exec/query(sql, [params])` binds `$1…$n` via
  `PQexecParams` (both injection-safe). The ORM now uses this path for every value.
- **[feature] Linter + compile gate** — `bantu lint <file> [--json]` reports syntax errors and
  const/type issues (error = red, warning = yellow). `run`/`build` refuse to execute on errors
  (`--no-lint` opts out). The VS Code extension shows these live as you type.

### Notes

- **[patch]** Deferred to future releases: a bytecode VM (performance), `async`/`await`, and
  native binary compilation.
- **[patch]** Windows FFI is stubbed for now (the builtins raise a clear "not available" error);
  Linux/macOS ship it enabled.

## [1.2.2] — 2026-06-20

### Fixed

- **Module path canonicalization** — `include` now resolves through `realpath()` (POSIX) / `GetFullPathName` (Windows) so the same file reached via different relative paths (`./pkg/x.b`, `../pkg/x.b`, `pkg/x.b`) collapses to a single canonical key. This prevents the cycle guard from accidentally executing a module twice when it is reached via two different paths in the same project.
- **Cycle-guard diagnostic** — Previously, a circular include was silently skipped with no message. It now prints `[INCLUDE] Skipping already-loaded module: <path>` so users can see what was elided. The depth limit also surfaces a clear `[INCLUDE ERROR] Maximum include depth (64) exceeded` if a generated or pathological include chain escapes the cycle guard.
- **Depth limit** — A new `kMaxIncludeDepth = 64` guard prevents stack-exhaustion crashes on pathological include chains (e.g. self-generating scripts).
- **Error attribution** — `Module not found` errors now include the importing file path so the user knows which file made the bad `include` call:
  ```
  [INCLUDE ERROR] Module not found: ./missing.b (imported from /app/routes.b)
  ```
- **`[INCLUDE]` log channel** — Errors now go to `stderr` with the `[INCLUDE ERROR]` tag (was previously mixed into `stdout` as `[INCLUDE]`), so users can filter them separately from informational messages.

### Added

- **`--quiet` / `-q` global flag** — Suppresses informational `[INCLUDE] Loaded …` and `[Executed in … us]` lines. Useful for production server logs and benchmark harnesses. Errors still print to `stderr`.
  ```bash
  bantu --quiet run server.b
  bantu -q run server.b
  bantu run server.b --quiet   # also accepted
  ```
- **`$BANTU_PATH` module search path** — When `include` cannot find a module via the standard resolution order (absolute → importing-file dir → cwd → with `.b` appended), it now falls back to each directory listed in the `BANTU_PATH` environment variable (POSIX `:`-separated, Windows `;`-separated). Lets users install shared module libraries outside their project tree:
  ```bash
  export BANTU_PATH=/opt/bantu/lib:~/bantu-modules
  bantu run app.b   # can `include "auth.b";` from either dir
  ```
- **`bantu installer --platform android`** — Cross-platform desktop installer generator now also produces a complete Android Studio project (Gradle, Kotlin, WebView-based launcher) ready to build into a sideloadable APK. Bundles `.b` sources in `app/src/main/assets/bantu/`, looks for a pre-built arm64 `libbantu.so` in `./android/`, `~/.bantu/android/arm64-v8a/`, or `$BANTU_ANDROID_ARM64`, and ships a `build-apk.sh` wrapper plus `BUILD-ANDROID.md` with full NDK cross-compile instructions. The resulting APK runs fully offline on Android 7.0+ phones with no Bantu installed on the device.

### Changed

- Bumped version constant in `main.cpp`: `1.2.1` → `1.2.2`.
- VSCode extension package version: `1.2.1` → `1.2.2` (re-packaged as `bantu-vscode-1.2.2.vsix`).
- Sample app `bantu.json` versions bumped to `1.2.2`.
- Benchmark script header updated to `Bantu v1.2.2 Benchmark Suite`.

### Compatibility

- v1.2.2 is a drop-in replacement for v1.2.1. No language changes, no breaking API changes. All v1.2.1 programs run unchanged.
- Optional real-driver glue (`-DBANTU_POSTGRES`, `-DBANTU_MYSQL`, `-DBANTU_WEBRTC`) unchanged.

## [1.2.1] — 2026-06-20

### Added

- **`include` keyword** — language-level module imports with two forms:
  - `include "./routes.b";` — direct: symbols flow into the importer's scope
  - `include "./ctrl.b" as ctrl;` — namespaced: symbols bound under an alias
  - Path resolution: relative to importing file → relative to cwd → with `.b` appended
  - Idempotent: a module is executed only once per execution
  - Cycle guard: circular includes are detected and broken silently
- **`sua.include(path)` runtime function** — load a module dynamically, returns it as a dict (does not pollute scope)
- **`sua.webrtc.*` namespace** (v1.2.2) — explicit WebRTC peer / data-channel API:
  - `sua.webrtc.peer(id)`
  - `sua.webrtc.createOffer(peerId)` / `createAnswer(peerId)`
  - `sua.webrtc.addIceCandidate(peerId, candidate)`
  - `sua.webrtc.dataChannel(label)`
  - `sua.webrtc.send(channel, msg)`
  - `sua.webrtc.close(peerId)`
- **`bantu build-windows` command** — generates an NSIS `.exe` installer from any Bantu project
  - Bundles interpreter, source files, manifest, launcher, Start Menu shortcuts, uninstaller
  - `--name <Name>` and `--version <x.y.z>` flags
  - No admin rights required (uses `RequestExecutionLevel user`)
- **`bantu bench` command** — built-in micro-benchmark suite
- **VSCode extension** (`vscode-extension/`) — first-class editor support:
  - TextMate grammar for syntax highlighting
  - Context-aware autocomplete (keywords, types, `sua.*` namespaces & methods, `$variable` hints)
  - Hover hints for every keyword and `sua.*` method
  - Go-to-Symbol (`Ctrl+Shift+O`) for `def`, `class`, `include`, top-level `$var`
  - 20+ snippets (def, class, if, each, include, sua.server, etc.)
  - **Blue-B file icon** for `*.b` files (light + dark variants)
  - Commands: Run File (F5), Initialize Project, Initialize Sua Web Project, Build Windows Installer, Run Benchmarks
- **Three sample apps** in `samples/`:
  - `blogsite/` — modular blog backend (Sua + SQLite, uses `include` keyword across 5 files)
  - `webrtc-chat/` — WebRTC signaling server + browser chat UI
  - `pg-dashboard/` — analytics dashboard backed by PostgreSQL
- **Optional real-driver glue** (`drivers/`) for compile-time linking:
  - `postgres_driver.hpp` (libpq, `-DBANTU_POSTGRES=ON`)
  - `mysql_driver.hpp` (mysqlclient, `-DBANTU_MYSQL=ON`)
  - `webrtc_engine.hpp` (libdatachannel, `-DBANTU_WEBRTC=ON`)
- **Module resolver** (`bantu-src/compiler/src/module_resolver.hpp`) — handles path resolution + lex/parse of included files
- **30-page official PDF guide** at `docs/Bantu-Programming-Language-v1.2.2.pdf`

### Changed

- Bumped version: `1.2.0` → `1.2.1`
- `CMakeLists.txt` now declares `project(bantu VERSION 1.2.2)` and adds three CMake options (`BANTU_POSTGRES`, `BANTU_MYSQL`, `BANTU_WEBRTC`) with `find_path` / `find_library` detection
- `runCode()` in `main.cpp` now calls `evaluator.setEntryPoint(filename)` so that `include` statements resolve relative to the file being run
- `sua.webrtc.peer()` returns a `platform` field indicating whether libdatachannel or the stub is in use

### Documentation

- New 30-page PDF: `docs/Bantu-Programming-Language-v1.2.2.pdf`
- Updated `README.md` to reflect v1.2.2 features
- New `CHANGELOG.md` (this file)
- New `benchmarks/README.md` and `benchmarks/results.md`
- New `vscode-extension/README.md`
- New `samples/blogsite/README.md`, `samples/webrtc-chat/README.md`, `samples/pg-dashboard/README.md`

## [1.2.0] — Earlier

- PATH integration (`bantu setup`, `bantu setup --system`, `bantu setup --seed`)
- Offline package manager (`bantu install / add / remove / update / list / search / publish`)
- `bantu init` and `bantu init --web` scaffolders
- `bantu doctor` diagnostics
- `bantu.json` project manifest
- Local package registry at `~/.bantu/registry/`

## [1.1.0] — Earlier

- Sua HTTP framework (`sua.server.get/post/put/delete/patch/head/options/use/static/listen`)
- Sua HTTP client (`sua.http.get/post/put/delete/patch/head`) backed by libcurl
- Sua JSON helpers (`sua.json.parse/stringify`)
- Sua SQLite driver (`sua.sqlite.connect/exec/query/close`)
- Sua PostgreSQL stub (`sua.postgres.connect/query/close`)
- Sua MySQL stub (`sua.mysql.connect/query/close`)
- Real-time primitives: `sua.channel/signal/stun/broadcast/relay/stream/connect`
- Classes with `extends`, `super`, `public`/`private` visibility
- `try`/`catch`, `switch`/`case`, `each` loop
- Type annotations: `number`, `string`, `bool`, `list`, `dict`, `any`, `func`

## [1.0.0] — Initial Release

- Lexer, parser, tree-walking evaluator
- Variables (`$name = value`), numbers, strings, booleans, lists, dicts
- Control flow: `if`/`else`, `while`, `for`, `break`, `continue`, `return`
- Functions (`def`), closures, higher-order functions
- Built-in `print`, `read`, `clock`, `sleep`, `len`, `keys`, `values`
- REPL
- `bantu run <file.b>` and `bantu build <file.b>` commands
