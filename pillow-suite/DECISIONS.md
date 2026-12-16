# pillow — Decisions

The choices that shaped the package, each with the alternative it beat. Referenced by number from
[`docs/pillow-architecture.md`](../docs/pillow-architecture.md) and [`ROADMAP.md`](ROADMAP.md).

---

### PW1 — The pixel store is one numba array of shape `(h, w, bands)`

**Alternative:** a Bantu list of rows of pixels, or a flat byte-list.

Measured: a list index is 587 ns, so one pass over a 1080p RGBA image is 4.9 s as a list and
**0 to 150 ms as an array**. A list store of 8.3 M values also costs ~100 bytes per value in `Value`
overhead — roughly 830 MB for one 1080p image.

The trailing band axis is kept even for one-band modes (`L`, `1`, `P`, `I`, `F`) so that every
operator is written once instead of twice with a rank test, and so that broadcasting a per-band
constant is the natural expression.

### PW2 — No loop in the package may be proportional to the pixel count

This is the rule the whole design exists to satisfy, and it is enforced by a *test*, not by review:
tier 3 asserts the timing curve is linear in pixel count across five sizes. A pixel loop shows up as
a 500×-slower constant, which no eye has to catch.

Explicitly permitted loops: bands (≤4), kernel taps (≤25), palette entries (≤256), output columns in
a resize pass (hundreds), **scanlines** (thousands), and bytes of a *compressed* stream in a codec.

### PW3 — Two interpreter atoms, no more; and the package ships a Bantu twin of one of them

The instruction is a package written entirely in Bantu. It is, and this is what that means precisely:
every codec, operator, filter, rasteriser and font reader is `.b`. The interpreter supplies two
**generic byte atoms** — the same arrangement `hash` has with `band`/`rotr`/`add32` and `numba` has
with `nd_*`, where the package is the implementation and the interpreter supplies arithmetic.

Both atoms are halves of primitives the interpreter already ships, and both absences are defects
that cost every Bantu program:

- `bp_zlib` compresses; **nothing decompresses**. Bantu can write a PNG, a gzip body or a ZIP member
  and cannot read one back.
- `nd_fromfile` exists but its dtypes are all 8 bytes wide, so **no byte buffer can reach an array**
  except through a `Value` list costing 479 ms and a ~100 MB transient per megabyte.

**And `pillow/inflate.b` ships anyway** — a DEFLATE decoder in Bantu. It is not dead code: it
differential-tests the atom on every run (two independent implementations agreeing is the strongest
cheap evidence either is right, and a decompressor is a parser of hostile input), and it is the
fallback, selected by `has_native("inflate")`, so the package is complete in Bantu alone on any
build. Slowly — ~7 µs per output byte, 1.9 s for a 256×256 RGBA PNG — but completely.

### PW4 — Match Pillow's arithmetic, not the textbook's

`RGB→L` is `(R×299 + G×587 + B×114) / 1000`, integer, truncated. Not the ITU-R BT.601 float
luminance, not BT.709, not a gamma-correct luminance. Pillow's answer is the contract: a user porting
a script wants the same pixels, and a "better" greyscale is a silent behaviour change in their
output.

The same applies to `GaussianBlur` (Pillow's three-box-pass approximation, not a true Gaussian),
`RGB→CMYK` (Pillow's naive `K = 255 − max`, not a colour-managed conversion), and resize weights
(Pillow's 1/2048 fixed point, not float). Where Pillow is arguably wrong, `pillow` is wrong the same
way and says so in the docs.

### PW5 — Separable resampling, with the coefficients precomputed per output column

A `k×k` kernel is `2k` taps when separated. More important: the per-pass work becomes *one array
operation per tap* — a bicubic 1080p horizontal pass is **4 array calls**, not 2 M pixel visits. The
coefficient loop is over output columns (hundreds to thousands), which PW2 permits.

`NEAREST` is a strided `nd_slice`, which is a view, which is free.

### PW6 — `Image.open` is lazy, and the pixel budget is checked from the header

A 4-byte PNG header can declare 60,000×60,000. The check has to happen **before** any allocation, so
`open` reads only enough to answer `mode`, `size` and `info`, and `MAX_IMAGE_PIXELS` (default
89,478,485 — Pillow's number) is enforced there. Decoding happens on `load()`, on first pixel access,
or on the first operation that needs pixels. That is Pillow's own design, and it is a security
property, not an optimisation.

### PW7 — `i64` for the pixel store now; a `u8` dtype in numba later, measured

8 bytes per channel value where Pillow uses 1: a 1080p RGBA image is 66 MB instead of 8.3 MB, and a
4000×3000 RGBA is 384 MB. **Comfortable to ~16 megapixels, heavy above it.**

Adding `DType::U8` to numba is the right long-term fix and it is a change to `ndarray_native` that
every `nd_*` kernel, reduction and ufunc would have to learn — a large, separable piece of work in a
package with its own five-tier gate. Doing it inside `pillow`'s phases would mean shipping neither on
time and risking a package many things already depend on.

So: `i64` now, the limit documented in the architecture rather than discovered by a user, and P9
measures the gain on a 4000×3000 RGBA workload and decides. `pillow` picks up the dtype with **no API
change** — `mode.b` is the one file that names a store dtype.

### PW8 — `ImageDraw` fills by scanline span, and does not anti-alias

Per output row, the edge crossings are sorted and each span is a slice assignment: the loop is over
rows and spans, never pixels. A filled 1080p polygon is ~1,080 iterations.

No anti-aliasing, because **Pillow's `ImageDraw` has none**. Pillow's documented idiom — draw at 4×
and `resize` down — works here and works well, because `resize` is fast. Adding anti-aliasing would
make `pillow`'s output differ from Pillow's on every drawn edge, which fails tier 2 for a feature
nobody asked for.

### PW9 — The JPEG entropy scan stays in Bantu until measurement says otherwise

The Huffman walk is ~8 interpreted operations per coefficient, so a 12 MP JPEG's full scan is ~48 s.
Everything after it is array work and costs a fraction of that.

**What this paragraph used to say was wrong, and P5 is what showed it.** It said `draft()` "decodes a
1/2, 1/4 or 1/8 image without the full scan, which makes a thumbnail of a 12 MP JPEG a ~0.8 s
operation". Reading `jdhuff.c` and then measuring both say otherwise: scaling happens in the **IDCT**,
and the entropy-coded scan is parsed in full at every scale, because the amplitude bits of every
coefficient are interleaved into the bitstream and nothing says where the next block starts until the
current one is decoded. libjpeg does exactly the same amount of Huffman work for a 1/8 decode as for
a full one.

Measured in P5, Darwin/Apple silicon, a photographic 4:2:0 file:

| image | full decode | `draft` 1/8 | saving |
|---|---|---|---|
| 320×240 | 0.80 s | 0.73 s | 9 % |
| 640×480 | 3.06 s | 2.89 s | 6 % |
| 1024×768 | 7.77 s | 7.21 s | 7 % |

So `draft()` shrinks the IDCT, the upsampling, the colour transform and the output buffer — the cheap
stages — and the cost of reading a JPEG is the scan at every scale. It is still worth having (it is
also the only way to get libjpeg's *exact* scaled pixels), and `thumbnail()` still calls it the way
Pillow does; it is just not the answer to the scan's cost.

**Trigger for a third atom**, recorded so the decision is not re-argued from scratch: ~10 µs per
pixel means a 12 MP JPEG is about two minutes, so if full-size decoding of large JPEGs is a thing
users actually do, the fix is one *generic* atom — a canonical-prefix-code scanner, which is to
`jpeg.b` what `band` is to `hash.b` — and not a native JPEG decoder. It is not added speculatively,
and P5 ships without it.

### PW10 — `ImageTk`, `ImageQt`, `ImageWin`, `ImageShow`, `ImageGrab` and `ImageCms` are declined, loudly

The first five bind a GUI toolkit or an OS screen-capture API that Bantu has no binding to. There is
nothing to implement; a stub that raised would be worse than an absence, because it would look like a
bug rather than a boundary.

`ImageCms` is different and worth being explicit about: ICC colour management is a library-sized
problem, and a half-implementation would silently produce wrong colour — the worst failure mode
available. So ICC profiles are **preserved** in `info["icc_profile"]` and round-trip through `save`
unchanged; they are simply not *applied*. `show()` writes the file and prints the path, the same
accommodation `bplot.show()` makes for the same reason.

All six exclusions are stated in `docs/pillow.md` beside the modules that do exist.

### PW11 — Match Pillow's arithmetic; fix Pillow's bugs

PW4 says to match Pillow's arithmetic rather than the textbook's, because a user porting a script
wants the same pixels. That stands. It is **not** a licence to reproduce upstream defects, and the
line between the two is drawn here so it is not re-argued case by case:

| | treatment |
|---|---|
| a **deliberate choice** — a legacy formula, a fixed-point scale, a rounding mode, a tie-break rule, an odd-looking default | **match it exactly.** It is the contract. `RGB→L`'s `L24`, the per-channel-rounded YCbCr tables, `getcolor`'s three-value CMYK, `convert("1")`'s `/1000` luminance where `convert("L")` rounds — all matched, all with a named test so a later "cleanup" cannot quietly drop them |
| a **defect** — code wrong by its own logic, a value computed and then discarded, a buffer read past its meaning, an overflow that wraps | **fix it**, state the deviation in the module header, and assert the *containment* of the difference rather than the difference itself |

Two fixes exist under this rule so far:

- **`Convert.c`'s dithered `topalette` ends each row with `e[0]=b0; e[1]=b1; e[2]=b2`** — blue's three
  error accumulators written into all three channel slots. Red's and green's are computed and thrown
  away, and the next row's last column is fed blue's error as if it were red's. Nothing downstream
  depends on it; it simply corrupts the final column of every row after the first. `palette.b` writes
  `r0, g0, b0`. Measured consequence, asserted by `tests/pillow_convert_test.b`: row 0 is identical to
  Pillow everywhere, and the difference is confined to a wedge **at most 4 columns** in from the right
  edge (Floyd–Steinberg sends 3/16 down-and-left, so a corrected last column necessarily changes a few
  pixels inward on later rows). 793 of 815 corpus pixels are still identical.
- **`ImagingConvertRGB2YCbCr` casts with `(UINT8)` and does not clip.** For every real RGB input the
  sums land in 0–255, so clipping and casting agree everywhere it matters — but a hand-made
  out-of-range buffer would *wrap*, turning 256 into 0, a silent corruption that propagates into
  whatever reads the image next. `convert.b` clamps: identical on all valid input, saturating rather
  than wrapping on invalid input.

**The test is the record.** A deviation that is not asserted is indistinguishable from a bug of our
own, so each one gets a test that states the property it preserves, and the differential tier counts
the affected pixels rather than excusing them.

### PW12 — Bantu keeps variables and functions in one namespace

This is a language property with teeth, and it bit twice before being written down: a parameter named
`$grey` replaced `palette.grey()` for the rest of the call, and a parameter named `$palette` replaced
the `palette` module alias, each failing with *"it holds null/a value that is not callable, not a
function"* at a call site nowhere near the cause.

Two rules follow, applied throughout the package:

1. **A module alias is never a word that could be a parameter.** `palette.b` is included as `pal`.
2. **An exported function is never a bare noun a caller would reach for as a local.** `grey()` became
   `grey_ramp()`; a `$grey` parameter became `$lum`.

The interpreter's error message already names the cause, which is why both were quick to find — but
the cure is naming, not vigilance.

### PW13 — A progressive JPEG's coefficients live in a Bantu list, and so there is a budget

**Alternative:** hold them in a numba array for every file, as the baseline decoder does.

A baseline scan is decoded once, in order, and never read back, so the decoder emits the indices and
values of the non-zero coefficients and `nd_put` scatters them into a zeroed array in 64 K chunks —
memory proportional to the chunk, not to the image.

A progressive scan cannot. Successive-approximation refinement *reads each coefficient back* to
decide whether to consume a correction bit, and `nd_get` at ~2.5 µs would cost more than the whole
scan. So progressive decoding holds the coefficients in a flat Bantu list, which costs a `Value`
each — about 100 bytes:

| progressive image | coefficients | list |
|---|---|---|
| 640×480 RGB 4:2:0 | 0.46 M | ~46 MB |
| 1600×1200 RGB 4:2:0 | 2.9 M | ~290 MB |
| 4000×3000 RGB 4:2:0 | 18 M | ~1.8 GB |

`jpeg.b` therefore checks a **coefficient budget from the frame header**, before a byte of scan is
read — the same shape as PW6's pixel budget — and refuses the third row by name, with the limit, the
arithmetic and the two ways out (re-save as baseline, or raise the budget) in the message. Baseline
files of any size are unaffected, and PW7's `u8` dtype does not fix this: a Bantu *list* is the cost,
not the array.

### PW14 — A Bantu list is copied when it crosses a function boundary or comes out of a dict

This is a language property with the same teeth as PW12, and it decides the shape of every hot loop
in `jpeg.b`. Measured on this build:

| | cost |
|---|---|
| `$local[$i]` — a list read | ~0.5 µs |
| `$state.table[$i]` — a list read **through a dict field** | ~25 µs on a 1,000-entry list, ~500 µs on a 20,000-entry one |
| `f($bigList, $i)` — a user function taking a list | the same, per call |
| `push($state.list, $v)`, `$state.list[$i] = $v` | ~0.5 µs — the *write* paths are in-place |
| `ord($s[$i])` — a string index | ~1 µs, and O(1) in the string's length |

A dict-field list read and a user-function argument both **copy the whole list**. So the entropy
coder is one long function with every table it touches flattened into a *local* list with
per-component base offsets, the byte source arrives as one local copy per scan, and no helper is
called per byte, per coefficient or per block. The alternative measured 100× slower, which is the
difference between a JPEG decoder and a demonstration of one.

Written down because the natural, readable arrangement — a `$state` dict of tables, small helpers
taking it — is the slow one, and nothing about the code says so.

### PW15 — The encoder writes libjpeg's bytes where libjpeg's choices are published, and says where it does not

The decoder can be bit-exact because every stage of a decode is spec- or table-determined. An encoder
has freedom: which quantisation tables, which Huffman tables, which scan script. So `jpeg.b` copies
libjpeg's *published* choices — Annex K's tables scaled by `jpeg_quality_scaling`, the `islow`
forward DCT, `jcsample`'s downsamplers with their alternating rounding bias, `jccolor`'s RGB→YCbCr
tables, `jcmarker`'s segment order — and the result is **byte-identical to Pillow** for every
baseline case in the test corpus: all three subsamplings, quality 1/25/75/90/100, `optimize`,
restart markers by block and by row, `dpi`, greyscale, CMYK, YCbCr and the named presets. That is a
stronger result than the P5 gate asked for (a PSNR floor), so the test asserts the stronger one.

Two places deliberately differ, both visible only in file size, both stated in the module header:

1. **`progressive` writes a spectral-selection script** — one DC scan, then one AC scan per component
   — rather than libjpeg's successive-approximation script. The file is a valid progressive JPEG and
   decodes to identical pixels (asserted); it is a few per cent larger. Successive approximation on
   the *encode* side is the upgrade path, and the decoder already implements all four of its
   refinement cases because Pillow's own files need them.
2. **End-of-band runs are emitted one at a time.** The standard Annex K AC tables contain `EOB` but
   no `EOBn` symbol, so a run longer than one cannot be spelled with them at all; accumulating runs
   is only reachable with `optimize`, for a few per cent.

### PW16 — `draft()` re-decodes, because an `Image` here is never lazy

In Pillow, `Image.open` reads only the header, so `draft()` merely tells libjpeg which scale to use
when `load()` finally runs. `pillow`'s `Image` is eager by PW1's design — `load()` is a no-op — so
`draft()` has nothing left to configure.

Rather than make the object model lazy for one format, the JPEG decoder keeps the file bytes in
`info["jpeg_src"]` and `draft()` decodes them again at the smaller scale. The *result* is identical to
Pillow's, including the mode change to `L` or `YCbCr`; the *saving* is not, because the first decode
already happened. A caller who wants the saving asks for the scale at open time:
`pillow.decode_jpeg($data, 8, null)`. The cost is the file's own size held per open JPEG, which is
stated in the docs rather than hidden.

### PW17 — `quantize` has an error bound, not byte equality, and says so

**Alternative:** reproduce `Quant.c` exactly, or decline adaptive palettes.

Median cut as an algorithm is reproducible and is reproduced: the luminance-weighted split axis
(77, 150, 29), the count median rather than the midpoint, equal axis values never separated, a box of
volume 1 discarded rather than split, the pixel-weighted mean rounded half up, and an exact
nearest-entry mapping in squared RGB. What is *not* reproducible is the bookkeeping around it:
`Quant.c` hashes colours into a 65,536-entry table and **merges colours whose hashes collide**,
coarsening the whole colour space with a right shift when the table overflows. Matching that means
matching a hash function and a table size, which is matching an implementation detail rather than an
algorithm.

So this works from the **exact distinct colours**, and the gate is an error bound: our mean squared
error against the source, against Pillow's. Measured on a 16×16 photograph:

| colours | median cut (ours / Pillow) | fast octree (ours / Pillow) |
|---|---|---|
| 4 | 2749 / 2745 | 5392 / 8263 |
| 16 | 1677 / 1845 | 1122 / 6166 |
| 64 | 396 / 390 | 261 / 273 |

Median cut is a wash and the octree is better, by 5× at 16 colours. `MAXCOVERAGE` is median cut with
a coverage-weighted box selection rather than Pillow's own `quantize2`, which is a different
algorithm; it is within 2× and that is published rather than papered over. `LIBIMAGEQUANT` is
declined for PW10's reason: it is someone else's C library, and half of it would be worse than none.

Two things make the honest version worth more than a closer one would be: the mapping is an *exact*
nearest-neighbour search, so no pixel is further from its palette entry than it has to be; and the
whole thing is array work, so it costs 0.3 s on a 160×120 image rather than the 48 s the first
transcription took.

### PW18 — The operation surface is where Pillow's own bugs become contracts, and four were found

P6 is ninety calls that are each three lines once the layer underneath is right. The content is in
the places where the obvious implementation is subtly not Pillow's, and the 65,536-pair chops corpus
plus 294 whole-image comparisons found four defects in code that had been green for two phases:

* **`Image.blend` rounded where `ImagingBlend` truncates**, and accepted I and F where Pillow
  refuses them. Off by one on half of all inputs, and `ImageEnhance` is built on `blend`, so the
  error reached four modules.
* **Mode 1 packed a bit only for the value 255**, where `Pack.c` packs any non-zero value. Invisible
  until a mode-1 image went through a filter and its interior held 0..255.
* **`ModeFilter` had been given `RankFilter`'s border.** RankFilter expands with edge replication;
  ModeFilter clips the window instead. Two neighbouring filters, two different edge rules, and
  nothing in either name says so.
* **`ImageMorph`'s change count included the border** that `_imagingmorph.c` never writes.

The lesson is the one PW4 states and this phase paid for again: *fit against the reference, do not
reason from the formula.* Each of these four is a defensible reading of the documentation and wrong
against the code. An exhaustive corpus — all 65,536 input pairs, not twelve probe pixels — is what
turns "looks right" into "is right", and it costs seconds to run.

### PW19 — `ImageDraw` is ported from `Draw.c`, and the five places it is not

P7's 694-image corpus started at 673 and the 21 that differed were not twenty-one bugs. They were
five upstream defects and one of ours, and separating the two is the whole content of the phase.

**Ours was a Bantu defect, three times over.** A list handed to a function is copied, a list read
out of a dict is copied, and a list read out of a dict is copied *on every member access*. So:

* `_cornerJoin($xx, …)` adjusted a crossing in a copy of the crossings list and threw it away. One
  pixel, on one row, of one ten-pointed star — which is exactly what a corner-join fix-up is for.
* the polygon builder's merge of consecutive horizontal edges widened `$edges[n−1]`, read out of the
  list, and dropped it.
* moving the edge table into a dict to make it mutable made `$T.t[$i]` quadratic, and a
  30,000-element probe did not finish in two minutes.

The rule that came out of it is in §8.1 of the architecture: **mutable state crosses a call boundary
in a dict, never in a list; and a list that is read in a hot loop stays a local.** The corner-join
fix-up is inlined into the row loop for that reason and no other.

**The five upstream ones are PW11 cases, every one of them a value computed and discarded or a
buffer read past its meaning**, and each is published in `docs/pillow.md` beside the call with a
test asserting what the fix preserves:

1. `ImagingOutlineTransform` frees the edges it has just transformed and zeroes the count, so
   `shape()` afterwards draws one closing edge. The C says `/* FIXME: ugly! */`.
2. `fill_mask_L` has no 4-byte or 2-byte case, so a `bitmap` matte on `I`, `F` or `I;16` blends the
   *representation*; `fill_mask_1` has no 16-bit case at all. Paste.c: "FIXME: fix Fill2 to properly
   support matte for I+F images."
3. `DIV255`'s shift form is exact only to `a ≤ 65,025`, which is every product of two bytes and not
   a 16-bit value. Written as `round(a / 255)` it is the same number on every 8-bit input — checked
   over the whole range — and right past it.
4. `point8` ignores the mode's byte order and `hline8` honours it, so Pillow's own `I;16B` rectangle
   outline is big-endian along the horizontals and host-order along the verticals.
5. a wide polygon outline is masked by its own fill, and the mask's ink is taken in the *target's*
   mode — on `F`, the float32 bits of 1.0, low byte zero, so the mask is empty and the outline
   silently vanishes.

**And one defect of our own, older than this phase.** `LAB`'s rawmode is packed with an offset —
`Pack.c` writes `a + 128`, `Unpack.c` takes it off — and `tobytes`/`frombytes` did not. It had been
green for five phases because nothing compared `LAB` bytes with Pillow's; one line of a drawing
corpus does. The fix is at the wire, where the offset belongs, and
`tests/pillow_core_test.b` now pins all three numbers.

The lesson is PW18's, again, and it is cheap to state and expensive to learn: *fit against the
reference, do not reason from the formula.* Every one of these is a defensible reading of the
documentation and wrong against the code.

### PW20 — Text has two gates, because it has two kinds of font

P7-NOTES §3 said text cannot be pixel-exact and would need a measured gate. That was right about
TrueType and wrong about the shape of the phase, because it missed two things that only measurement
finds.

**A bitmap font can be exact, and that is worth building for.** A PILfont is a glyph sheet plus a
256-entry metric table, and Pillow's renderer (`_font_getmask` in `_imaging.c`) is forty lines of
`ImagingPaste`: no scaling, no hinting, no rasteriser. So `load_default()` text is held to **byte
equality**, like every other image in this suite — 71 of 71 drawings, every anchor, every alignment,
every mode a stencil can reach. The font is Pillow's own embedded courB08 sheet, carried here as
base64 with its HPND notice, so the comparison is against Pillow's
`load_default_imagefont()` and the package needs no font file to render text at all.

Pillow's own `load_default()` returns something else when FreeType is present — an embedded Aileron,
which is **CFF**. This reader reads `glyf`. So `load_default()` here returns the font Pillow falls
back to without FreeType, and says so.

**For TrueType, the advances ARE exact — and that was not obvious.** §3 assumed the metrics come
from `hmtx` and so would be exact, and the bounding boxes with them. Both halves of that were wrong:

* Pillow's default layout engine is **libraqm**, not its own fallback. libraqm asks HarfBuzz, which
  loads glyphs **unhinted**, so an advance is `FT_MulFix(hmtx, x_scale)` and nothing else. Exact.
  Pillow's *fallback* engine, by contrast, uses hinted advances and adds its kerning with
  `PIXEL(delta)` — a whole-pixel count added to a 26.6 value, so 64× too small — and is the one path
  that cannot be matched. We target the default.
* The GPOS pair adjustment is scaled by **HarfBuzz's `em_scale`**, which is a different rounding
  from `FT_MulFix`: `floor((v·size₆₄ + upem/2) / upem)`, so a tie goes toward positive infinity
  rather than away from zero. The two halves of one advance come from two libraries. Eight of
  DejaVu's seventy kern pairs land on a tie, and the first draft was wrong by 1/64 of a pixel in
  exactly those eight. Found by comparing every pair at every size, not by reading either library.
* **Bounding boxes are not exact**, because `FT_Glyph_Get_CBox` reads the *hinted* outline. At 24 px
  Pillow's "Hello, world!" is 21 pixels tall where the unhinted control box is 22: vertical hinting
  pulls `l` and `d` onto the cap-height grid. Measured instead: mean edge error 0.18 px, worst 1 px.

**So the gate is three-part**, and each part is held to the strongest claim that is true of it:
byte equality for the bitmap font, exact arithmetic for TrueType advances, and PW17's measured
bound for TrueType boxes and pixels — inked IoU, coverage-weighted agreement, and the fraction
within a tolerance, all published in `docs/pillow.md` beside the call.

The published bounds sit under the measured numbers with room to spare, and that is deliberate. The
residual is FreeType's grid fitting, so a FreeType release that changes its hinting moves these
numbers; a test tightened onto them would be measuring Pillow's version rather than this package's
correctness. A regression of our own blows straight through them — the draft without kerning scored
0.28 where the finished one scores 0.88.

**One number settled a design question rather than being argued about.** The rasteriser uses sixteen
sub-scanlines per pixel row. Thirty-two were tried: the agreement moved by 0.0003. The residual is
grid fitting, not quantisation, so the extra work buys nothing and the cheaper number is the right
one. The comment in `font.b` records the measurement, so the next person does not re-run it.

### PW21 — The fixture corpus has one owner, and it refuses a name it cannot keep distinct

`tools/gen_pillow_reference.py` is not test scaffolding. It is where every differential expectation
in this package comes from, so a defect in it is a defect in every assertion downstream — and three
shipped at once, all because fifty-odd call sites each did their own
`open(os.path.join(out, name), "wb").write(data)` and **nothing owned the concept of a fixture
file.**

The one that drew blood: Pillow's premultiplied modes are spelled `La` and `RGBa`, differing from
`LA` and `RGBA` only in case, and the generator puts the mode in the filename. On the macOS APFS it
ran on, `MD_rect_La.exp` and `MD_rect_LA.exp` are **one file**; on Linux ext4 they are two. Ten
fixtures were therefore never created, and every `La` assertion read the `LA` file and passed — on
the only machine where the file existed at all. `git ls-files` holds no case-colliding path, because
the second file was never born to be committed. On Linux the suite simply died:
`Cannot read file '.../MD_rect_La.exp'`.

**The decision is that the generator refuses, rather than that the files are renamed.** A rename
fixes the ten names we know about; `plan()` raising on any two intended paths that differ only in
case fixes the class. It fires on *every* filesystem, which is the point — on a case-sensitive one
the collision was already loud, and the case-insensitive one is exactly where it was invisible. A
future `Pa`/`PA` pair now fails the generator with the remedy in the message instead of silently
deleting a fixture.

The names are then disambiguated **in the filename only** — `La` → `Lpm`, `RGBa` → `RGBpm`, for
*premultiplied*. A manifest row carries the filename in field 2 and the mode in field 3, and the
Bantu suite reads both from the row, so the mode stays spelled `La` where it is a mode and
`pillow_draw_test.b` needed no edit whatsoever. `emit()` **returns** the name it used and every
manifest row takes the name from that return value, so a row and the file on disk cannot disagree
about a name `fs_safe()` rewrote. A corpus whose index names its own files is a corpus whose file
naming can be fixed without touching an assertion; that is worth more than the tidier name.

The same owner closes the two defects that had kept the first one invisible. `--check` **wrote the
files it claimed to be verifying**, because the `gen_*` functions wrote their payloads in both
modes — so the documented way to ask "is the corpus still right?" replaced it with the installed
Pillow's answers, and the version guard could not see it, since that guard reads an index file's
`# generated by … Pillow x.y.z` header and a `.raw`/`.dst`/`.exp` payload has none. That is how 31
fixtures recorded from 12.3.0 were rewritten by a bare `--check` under 13.0.0. And `--check` had
**never verified a payload at all** — sixteen index texts out of two and a half thousand files,
which is how a missing `.exp` survived a verification run reporting `ok` sixteen times.

So `--check` now compares the whole corpus byte for byte and cannot modify what it inspects: 2,579
payloads, where it used to check 16 texts. Four separate routes to the disk were closed —
`open().write()`, `Image.save()`, `cjpeg -outfile`, and one scratch `.ppm` that was never a fixture
and had been sitting in the corpus directory.

**The second line of defence is cheaper than the first, so it runs more often.** The generator's
guard needs Python and the right Pillow, so it runs on one developer's machine.
`tests/pillow_corpus_test.b` needs neither: it asserts that every file named by every manifest
exists and is non-empty, and that no two fixtures differ only in case. That runs on every platform
in CI — which is precisely where the missing file turned up. Its collision scan takes a *list* of
names rather than reading a directory, because the machine that generates the corpus cannot
reproduce the condition: on a case-insensitive filesystem the two colliding files **are** one file,
so the broken state cannot be laid out and watched. Proved the hard way — an `rm MD_RECT_la.exp`
while probing this deleted `MD_rect_LA.exp`, which is the bug happening live. Taking a list makes
the comparison testable everywhere, and a planted `LA`/`La` pair is the only evidence that the
check works at all.

---

### PW22 — The corpus is verified before every run, and measuring it is why it is still in git

Eleven suites compare against `tests/fixtures/pillow/reference/`, and until now nothing checked
that the corpus a run was reading was the corpus the manifest describes. PW21 closed the hole where
`--check` wrote what it inspected; this closes the one where nothing called `--check` at all. CI now
runs `tools/get_pillow_reference.sh` before the suites in both the Linux and the macOS job, and the
job fails on a mismatch instead of handing the suites a corpus that is 90% present — which is worse
than one that is absent, because the suites read what is there and compare against it. Verification
is one `shasum -c -` pass over 2,911 files: **0.21 s**, no network, no per-file fork. The first
draft forked `shasum` 2,911 times and took the better part of a minute.

**The script was written to take the corpus out of git, and the measurement said not to.** The
model was `samples/bkit/get_datasets.sh` (79 MB) and `get_mnist.sh` (54 MB), which fetch and verify
rather than track, and `du` says the corpus is 14 MB, which is squarely in that band. But `du`
reports blocks, not bytes, and 2,911 files averaging 1.7 KB each pay a 4 KB block apiece: the
corpus is **4.72 MB of actual data**, and every version of every file across the seven commits that
built it comes to **4.5 MB of git objects in total** — the fixtures are PNG and JPEG payloads that
were already compressed before git saw them, so the pack is close to the bytes. Five megabytes,
once, against a network dependency on every CI run and a test suite that cannot run offline, is not
a trade worth making. The corpus stays tracked.

So the fetch path, which is built and proven, is the *recovery* path rather than the normal one: a
partial clone, a sparse checkout, a blob filter, or a corpus someone deleted. It is a sparse partial
fetch of one pinned commit of this same repository — `git init`, `sparse-checkout set --no-cone`,
`fetch --depth 1 --filter=blob:none origin <sha>` — so there is no release asset to maintain and no
second host to trust, and it downloads the blobs under one directory and nothing else: **8 s**, and
the result is byte-identical to the tree it replaced (proved by moving the corpus aside, fetching,
and `diff -r` finding nothing). The pin defaults to `e4fe68d`, the commit that last regenerated the
corpus, and `PILLOW_REF_COMMIT` overrides it. The first version used a full `clone --filter` with
cone mode and took 72 s behind a wall of sparse-checkout warnings.

`--regenerate` stays the third path and stays deliberately hard to reach, because reproducing these
bytes needs the exact Pillow that produced them — 13.0.0 for everything but `reference/jpeg/`, which
is 12.3.0 — and PW21's version guard refuses to overwrite one release's answers with another's. The
machine this was built on has 12.3.0 installed, so `--regenerate` is refused here by design. That
refusal is the feature: a corpus is a record of what another implementation said, and the only
honest ways to get it back are to copy it or to install the implementation that said it.

### PW23 — An idiom that meant two things at once, and the day one of them moved

**Decision:** pillow narrows to float32 with `nd_astype(nd_astype(x, "f32"), "f64")`, and
`Image.frombytes` materialises to the mode's **store** dtype rather than trusting what the
byte reader returns.

**What happened.** Three places in pillow round to float32, because C Pillow computes F-mode
arithmetic in `float` where we compute in `f64`: `pxbuf.to_f32`, `filter._f32a` and
`filter._f32`. All three did it by writing four bytes and reading them straight back:

```bantu
$flat = nd_frombytes(nd_tobytes($px, "f32le"), "f32le", null);
```

That worked because `nd_frombytes(.., "f32le")` **returned an f64 array**. The byte trip was
the rounding *and* the widening back, in one step, and the helpers' own doc comments said so
— "as f64", "as a Bantu number". numba [N47] made f32 a real storage dtype on that path, and
the same call began returning f32. The idiom did not break; it silently became a *different
computation*, in which every later `nd_*` op stores its intermediate at float width and
re-rounds, where Pillow rounds here and nowhere else.

The cost, all three found by the corpus suites in one regression run: **4 conversions** that
are supposed to be exact against Pillow (`RGB>HSV`, `RGBA>HSV`, `CMYK>HSV`, `YCbCr>HSV`),
**81 of 190 filter outputs**, and **55 resample jobs** — 17,355 differing bytes.

**And a fourth, with a different cause.** `Image.frombytes` read pixel data with
`mode.wire_elem($m)`, whose own header says *"the suffix describes the FILE, not the store —
in memory they are all i64"*. Mode F is the one mode whose file width (4 bytes) is not its
store width (8), its wire code is `"f32le"`, and **nothing enforced the sentence**. So an
F-mode image's entire pixel buffer came back f32 and every operation on it re-rounded. The
invariant was documented, relied on everywhere, and checked nowhere.

**Why `nd_astype` and not a cast kept at the byte trip.** The byte round-trip was a workaround
from a time when f32 was only a wire format and there was no other way to reach float
precision. Now there is one, and it says what it means. Measured on a 512×512×3 buffer, both
paths ending at f64, best of five: **155 ms against 202 ms, 1.30× faster**, having dropped a
3 MB string allocation and a flatten/reshape — and bit-identical on every value, asserted
rather than assumed.

**Rejected:** leaving the buffers f32 and re-calibrating the corpus. The corpus is Python
Pillow's own output; moving our expectations to match a change we made is how a reference test
stops being a reference. Also rejected: pinning `nd_frombytes` back to f64 for pillow's sake —
the numba behaviour is correct and the rest of the ecosystem needs it (an ONNX loader reads
float32 weights), so the package that documented a store invariant is the one that should
enforce it.

**Implication.** `tests/pillow_f32_round_test.b` (22 assertions) now states both invariants
directly: that a pillow buffer is i64 — or f64 for F — and never the wire width, across nine
modes; and that narrowing through `nd_astype` is bit-identical to narrowing through four
bytes, on twelve awkward values including 2²⁴+1, the smallest integer float32 cannot hold.
The corpus suites found this as a byte diff, which says *something changed*; these assertions
say *which* thing, so the next change to the byte readers fails with a sentence instead of
17,355 differing bytes.

**The general lesson, which is why this is a decision and not a changelog line:** an idiom
whose correctness depends on a *side effect* of someone else's implementation — here, that a
four-byte read happened to widen — is a dependency that no dependency list records and no
type checker sees. It survives review because the code is right and the comment is right. It
breaks when the thing underneath becomes *more* correct. The defence is not care; it is an
assertion of the invariant on this side of the boundary, which is what the new suite is.
