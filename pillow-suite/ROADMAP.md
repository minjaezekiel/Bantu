# pillow — Roadmap

Pillow's API, in Bantu. Every line of the package is Bantu; the interpreter supplies two generic byte
atoms (P1), the same arrangement `hash` has with `band` and `numba` has with `nd_*`. Design and
rationale: [`docs/pillow-architecture.md`](../docs/pillow-architecture.md) and
[`DECISIONS.md`](DECISIONS.md).

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done (feature **and** stress tests green)

**Every phase is gated by five tiers, all green before it advances:**

| tier | proves | form |
|---|---|---|
| 1. feature | every call does what it claims, including its failure modes | `tests/pillow_*_test.b`, ending `RESULT: ALL GREEN` |
| 2. differential | the output is *right* — byte-identical to Python Pillow | `tests/pillow_differential.sh`, or checked-in goldens generated from Pillow |
| 3. stress | survives size, repetition, abuse — and the **timing curve is asserted linear** | scale · degenerate · hostile/fuzz · memory |
| 4. regression | nothing else broke | the whole existing suite on the same build |
| 5. sanitizers | no latent memory defect | ASan + UBSan over P1's two native atoms |

**Five rules that apply to every phase.**
1. **No loop proportional to the pixel count.** Loops over bands (≤4), kernel taps (≤25), palette
   entries (≤256) or scanlines are fine. A pixel loop is a defect; tier 3's timing curve catches it.
2. Never use the C-style `for` above 100,000 iterations — `evaluator.hpp` caps it at
   `safety < 100000` and exits **silently**. Use `while`. Everywhere.
3. Never build output with `$s = $s + …` — it is O(n²). Push onto a list, `join` once.
4. Never assert on a stringified number — `str()` gives six significant digits.
5. Every codec read is bounds-checked against the buffer length before it happens, and every failure
   is a catchable Bantu error naming the format and the byte offset. No read ever runs off the end.

**Rule 6, added 2026-12-08: the corpus is pinned to one Pillow, and the generator owns its
filenames.** Tier 2 rests on ~2,900 checked-in files, so `tools/gen_pillow_reference.py` is not
scaffolding — it is where the expectations come from. Everything it writes goes through `emit()`,
which refuses two filenames that differ only in case and, under `--check`, compares instead of
writing. Before regenerating anything, run `--check` under the Pillow the corpus records
(**13.0.0**, except the JPEG corpus at 12.3.0) and expect `0 differing, 0 missing`; a version
mismatch is refused unless you pass `--force`, and `--force` across versions rewrites every suite's
expectations. `tests/pillow_corpus_test.b` re-checks the corpus with no Python at all, on every
platform. Full account: `docs/pillow-architecture.md` §10.1–10.2, decision **PW21**.

**Rule 7, added 2026-12-16: no suite reads the corpus until the corpus has been verified.** CI runs
`tools/get_pillow_reference.sh` ahead of the suites in both the Linux and the macOS job. With the
corpus present — the normal case, since it is tracked — that is one `shasum -c -` pass over 2,911
files in **0.21 s** with no network, and a mismatch fails the job instead of handing eleven suites
a corpus that is 90% present. With it absent, the same command fetches it from a pinned commit of
this repository (sparse, `--depth 1 --filter=blob:none`, **8 s**, byte-identical) and verifies
that. The corpus is **tracked rather than fetched** because it was measured: `du`'s 14 MB is block
overhead on 2,911 small files, the data is 4.72 MB, and every version of it ever committed comes to
4.5 MB of git objects. Decision **PW22**.

**Rule 8, added 2026-12-17: a pillow pixel buffer is i64, or f64 for mode F, and never the wire
width.** `mode.wire_elem` names the *file's* encoding; `mode.dtype` names the store. That
distinction was documented above `wire_elem` and enforced nowhere, and the day numba made `f32` a
real storage dtype ([N47]) it cost four defects: an F-mode buffer that arrived narrow, and three
float32-rounding helpers whose byte-trip idiom was simultaneously the rounding and the widening
back. The corpus suites caught every one (4 exact conversions, 81 of 190 filter outputs, 55
resample jobs, 17,355 bytes) -- as a byte diff, which says *something changed*, not *which thing*.
`tests/pillow_f32_round_test.b` now asserts both invariants directly, across nine modes. Decision
**PW23**.

**Known latent, deliberately left:** `gen_geometry` still runs one `random.seed(60606)` stream
across all of its sections, so adding a case there rewrites every fixture after it. `gen_resample`
was fixed (keyed on `(mode, shape)`; an added job now touches only what it adds). Geometry was
left because nothing needed adding to it — this line is the record that it is known, not an
oversight.

---

## Phase P0 — Design of record ✅

- [x] `docs/pillow-architecture.md` — the load-bearing measurements, the pixel store, the mode table,
      the two atoms, the codec table, the security model, the five-tier gate
- [x] `pillow-suite/ROADMAP.md`, `DECISIONS.md`, `CHANGELOG.md`
- [x] `pillow/package.json`

**Two defects found in the interpreter during design**, both general, both recorded for P1:

| found | why it is a defect | fix |
|---|---|---|
| **`bp_zlib` compresses and nothing decompresses** | Bantu can *write* a PNG, a gzip body or a ZIP member and cannot *read* one back. A one-way primitive. `grep -ri inflate bantu-src/` finds only a GC comment | `inflate(s[,maxOut])` / `gunzip(s[,maxOut])` |
| **no byte buffer can reach an ndarray** | `nd_fromfile`'s dtypes are `f64`/`i64`/`bool`, all 8 bytes wide. The only route is `readfile → bytes() → nd(list)`: **479 ms and a ~100 MB transient per megabyte** | `nd_frombytes(s, elem?, shape?)` / `nd_tobytes(a, elem?)` with `u8 u16be u16le i32 f32` |

---

## Phase P1 — The two atoms, and the Bantu twin that checks them ✅

- [x] `inflate(src, maxOut?)` — container sniffed (gzip / zlib / raw DEFLATE); `maxOut` refuses an
      inflate bomb before the memory is committed
- [x] `gunzip(src, maxOut?)`
- [x] `nd_frombytes(src, elem?, shape?)` / `nd_tobytes(array, elem?)` — `u8 i8 u16 i16 u32 i32 f32
      f64`, each with an explicit `le`/`be` suffix
- [x] `pillow/inflate.b` — DEFLATE decoder **in Bantu**: stored, fixed and dynamic blocks, the full
      length/distance alphabets, back-references into the 32 KB window, zlib and gzip containers,
      Adler-32 verified
- [x] `pillow/deflate.b` — DEFLATE encoder **in Bantu**: stored (level 0) and fixed-Huffman with
      LZ77 and lazy matching (levels 1–9), zlib and gzip containers, CRC-32 and Adler-32 in Bantu
- [x] `pillow/bitio.b` — one bit reader / writer, both bit orders (`lsb` DEFLATE, `msb` JPEG)
- [x] `has_native("inflate")` / `has_native("ndbytes")` routing

| gate | result |
|---|---|
| feature | ✅ `tests/pillow_inflate_test.b` **131**, `tests/pillow_deflate_test.b` **237**, `tests/numba_bytes_test.b` **58** — all ALL GREEN |
| differential | ✅ **40 vectors from Python's `zlib`/`gzip`** at levels 0, 1, 6, 9 (`tests/fixtures/pillow/deflate`) decode byte-identically through *both* decoders |
| differential | ✅ the write side too: **66 streams** written by `pillow/deflate.b` at every level, read back correctly by Python's `zlib` and `gzip` (`tests/pillow_deflate_differential.sh`) |
| differential | ✅ every length 0–300 round-trips through `bp_zlib` → both decoders; every length 0–200 × all 10 levels through `deflate.b` → both decoders |
| differential | ✅ `deflate.b`'s `crc32`/`adler32` equal `bp_crc32`/`bp_adler32` over all 256 byte values |
| stress | ✅ `tests/pillow_fuzz_test.b` — **3,596 hostile candidates**: random bytes, valid headers over noise, all 256 block headers, 1,200 single-byte and 400 multi-byte mutations, truncation at every length, trailing garbage, hostile gzip extras, declared lengths at every magnitude. 3,583 rejected with catchable errors, **0 crashes, 0 hangs, 0 disagreements between the two decoders** |
| stress | ✅ an inflate bomb (975:1) refused at every `maxOut` boundary, including exactly-right and one-byte-under |
| regression | ✅ **38 existing suites** green on the same build (lang, numba, arctic, bplot, crypto, hash, uuid, random, orm) |
| sanitizers | ✅ ASan + UBSan over `inflate.hpp` and `nd_frombytes`/`nd_tobytes`: all three suites green, no reports |

**Measured** (the figures `docs/pillow-architecture.md` §4.1 cites):

| | pure Bantu | native |
|---|---|---|
| inflate, dynamic Huffman (PNG's path) | 3.1 µs/byte | ~0.008 µs/byte |
| inflate, fixed Huffman | 3.6 µs/byte | — |
| inflate, stored | 5.6 µs/byte | — |
| `nd_frombytes`, 1 MiB | — | **6 ms** (was 479 ms via `bytes()` + `nd()`) |
| `nd_frombytes`, 8 MiB shaped | — | **53 ms** |

`deflate.b`'s fixed-Huffman output is ~38% larger than `bp_zlib`'s dynamic Huffman on text, which is
the documented trade (decision PW3) and still an ordinary zlib stream every decoder reads.

**One defect found and fixed in the pure-Bantu decoder**, recorded because of how it hid:
the canonical Huffman walk shifted `code` twice per iteration — once folded into the bit append at
the top, again in the `else`. zlib's `puff.c` shifts once. It was invisible across 35 corpus vectors
because the 9-bit fast table answers almost every symbol; the first stream containing a **distance**
code longer than 9 bits found it instantly. That is the differential corpus earning its place, and
the fix carries a comment saying so.

---

## Phase P2 — The core: modes, the image object, conversion, colour ✅

**Done and gated** (feature + differential + stress green; the two open items are listed after):

- [x] `pillow/mode.b` — the 20-mode table, **matched against Pillow's own** `ImageMode.getmode` and
      `Image.new`: bands, band names (including the lowercase `a` of `La`/`RGBa`), `basemode`,
      `basetype` and the default fill. Plus our own `family()`, because Pillow's `basemode` calls
      RGB, CMYK, YCbCr, LAB and HSV all "RGB" and the conversion matrix has to tell them apart
- [x] `pillow/pxbuf.b` — the array layer: band views, band assembly, broadcast splat, clamp, crop
      views, LUT gather, float32 quantisation, 0-d reduction unwrap. Nothing here loops over pixels
- [x] `pillow/color.b` — `getrgb`, `getcolor`, `colormap`: the 148 CSS names, `#rgb`, `#rgba`,
      `#rrggbb`, `#rrggbbaa`, `rgb()`, `rgb(%)`, `rgba()`, `hsl()`, `hsv()`/`hsb()`, with
      `colorsys` ported exactly
- [x] `pillow/convert.b` — the matrix, **177 of 191 pairs exact against Pillow**
- [x] `pillow/ycbcr_tables.b` + `tools/gen_ycbcr_tables.py` — Pillow's own 13 YCbCr lookup tables,
      generated from `ConvertYCbCr.c` rather than fitted
- [x] `pillow/palette.b` — `ImagePalette`, the web colour cube, the grey ramp, nearest-colour
      mapping (closed form for the cube, general search for a custom palette), Floyd–Steinberg into
      a palette
- [x] `pillow/image.b` — `PillowImage` plus `new frombytes frombuffer fromarray merge blend
      composite alpha_composite eval`; `mode size width height info palette getbands load close`;
      `copy crop paste split getchannel putalpha getpixel putpixel getdata putdata point histogram
      getbbox getextrema getcolors convert tobytes save show`
- [x] `pillow/codecs/registry.b` — `register`, magic-byte sniffing then extension, `identify`,
      `UnidentifiedImageError`, `registered_extensions`
- [x] `pillow/codecs/ppm.b` — all seven Netpbm formats (P1–P6), 8- and 16-bit, read and write
- [x] `pillow/pillow.b` — the umbrella, with Pillow's spellings `pillow.new/open/eval` restored by
      binding anonymous functions to `$new`/`$open`/`$eval` (a `def new(...)` cannot parse: `new` is
      a keyword and `open` a builtin, but a member access spells them fine)

| gate | result |
|---|---|
| feature | ✅ `tests/pillow_core_test.b` **168**, `tests/pillow_convert_test.b` **93**, `tests/pillow_color_test.b` **38** — all ALL GREEN |
| differential | ✅ all **20 modes** against `tests/fixtures/pillow/reference/modes.txt`: bands, names, basemode, basetype, default fill |
| differential | ✅ all **148 named colours**, **29 colour-spec forms** and **120 `getcolor` results** across every mode |
| differential | ✅ **111 of 111** verifiable conversion pairs byte-identical to Pillow; `RGB → L` additionally over **all 16,777,216 RGB triples** |
| differential | ✅ **live, against Pillow itself** (`tests/pillow_differential.sh`): a 23×17 RGB pattern written by `pillow` and read by Pillow — **all 391 pixels identical**; `convert("L")` and `convert("1", NONE)` equal Pillow's pixel for pixel; a 9-wide 1-bit image (row padding) and a 16-bit greymap (big-endian wire) both exact |
| stress | ✅ 0×0, 1×1, 1×1000, 1000×1; `MAX_IMAGE_PIXELS` enforced before allocation (a 60000×60000 PPM header refused); paste at every boundary and fully outside; crop fully outside |
| stress | ✅ hostile PPM: 12 malformed headers, every truncation of a valid file, every single-byte corruption — **no crash, no hang**, every failure catchable |
| stress | ✅ **rule PW2 asserted**: 4× the pixels costs 3× the time (22,500 px → 7 ms, 90,000 px → 21 ms), and a crop of a 480,000-pixel image is 19 ms |
| regression | ✅ **56 of 56** `.b` suites green (the binary is now built with `BANTU_SODIUM=1`, so the privacy suite runs too) |

**Verified facts this phase recovered, each of which the design had wrong:**

| the design said | Pillow actually does | how it was caught |
|---|---|---|
| `L = (R×299 + G×587 + B×114)/1000`, truncated | `L = (R×19595 + G×38470 + B×7471 + 32768) >> 16` — the `L24` macro, which **rounds** | the truncating form differs on **1,101 of 2,197** sampled triples |
| `Image.new("RGBA", …)` fills alpha opaque | fills **zero**, so a new RGBA image is transparent black | the mode reference's default-fill column |
| `convert("1")` is not dithered by default | **is** Floyd–Steinberg by default | `RGB → 1` gave results no threshold could explain |
| the dithered and plain thresholds are the same | dithered is `v > 128`, `dither=NONE` is `v ≥ 128` | a flat 50% grey dithered to the inverse checkerboard |
| `RGB → RGBX` pads with 0 | pads with **255** | 12 of 12 probe values wrong |
| grey → CMYK goes through RGB | goes straight to the black plate: `K = 255 − L`, `C=M=Y=0` | 44 of 48 probe values wrong |
| `getcolor(c, "CMYK")` returns 4 values | returns **3** — it switches on `basemode`, and is not a colour-space conversion | the `getcolor` reference |

### Still open, and moved to the phase that owns it

- [ ] **`quantize()`** — an adaptive palette by median cut / fast octree, which is what Pillow uses
      for `RGBA → P` (4 matrix pairs). `convert()` raises an error naming it rather than returning
      fixed-cube indices that would look almost right. Moved to **P6**, with `remap_palette` and
      `putpalette`.
- [ ] **`LAB` bit-exactness** is not open work — it is declined. Pillow has no LAB row in
      `Convert.c`; `Image.convert` routes LAB through **ImageCms (littleCMS)**, and matching an ICC
      engine bit for bit is the problem decision PW10 declines. `pillow` ships a correct standard
      D65 sRGB ↔ L\*a\*b\* conversion, `convert.unverified()` says so, and
      `convert.why_unverified()` explains it. Closing it would mean shipping littleCMS.
- [ ] Instance methods belonging to later phases are *not* stubbed: `resize`, `rotate`, `transpose`,
      `thumbnail`, `reduce`, `transform`, `filter`, `quantize`, `seek`, `tell`, `entropy`, `verify`,
      `effect_spread`, `draft`, `remap_palette`, `apply_transparency`

### What reading Pillow's C source settled

Three conversions were fitted against Pillow as a black box and reached ±1 on 8–25% of inputs. None
would have closed by further fitting, because in each case the *structure* differed — recorded here
because the lesson generalises to every remaining codec phase:

| | the structure, not the constants |
|---|---|
| **YCbCr** | sums three **pre-rounded** table lookups at 6 fractional bits; the ±1 was the discarded per-channel rounding residues |
| **HSV** | computes in C `float` (24-bit), and folds the hue as `fmod(h/6 + 1, 1)` — adding one *before* the fold |
| **the dither** | carries the error **undivided**, dividing by 16 once at the point of use, and uses the truncated `/1000` luminance where `convert("L")` rounds |

**Rule for the remaining phases: read the source before fitting.** `tools/` now holds two generators
that pull constants straight from Pillow (`gen_ycbcr_tables.py`, `gen_pillow_reference.py`).

### Deliberate deviations (decision PW11)

Two upstream defects are **fixed, not reproduced**, each stated in its module header with a test
asserting the containment of the difference:

- `Convert.c`'s dithered `topalette` writes blue's error accumulators into all three channel slots at
  each row's end, discarding red's and green's. Fixed; row 0 is identical to Pillow and the
  difference is confined to ≤4 columns from the right edge.
- `ImagingConvertRGB2YCbCr` casts with `(UINT8)`, wrapping an out-of-range input. Clamped instead.

### Measured

| operation, 120,000-pixel RGB | cost |
|---|---|
| `convert("L")` | 7 ms |
| `convert("P", dither="NONE")` | 34 ms |
| `convert("YCbCr")` | 32 ms |
| `convert("HSV")` | 40 ms |
| `convert("1")` dithered | 766 ms |
| `convert("P")` dithered | 2,260 ms |

The two dithered paths are the documented exception to rule PW2: error diffusion is sequential by
nature, so they are the one place the package loops over pixels. Both hot loops are inlined (no
per-pixel function calls, no `nd_get`), which bought 13% and 26% respectively; `dither="NONE"` is the
vectorised alternative and is ~70× faster. **If dithered output at photographic sizes turns out to be
something users do, this is where a generic native atom would pay** — the same trigger PW9 records
for JPEG's entropy scan, and not added speculatively.

---

## Phase P3 — Geometry: resampling, transpose, rotate, reduce, thumbnail ✅

- [x] `pillow/resample.b` — `NEAREST BOX BILINEAR HAMMING BICUBIC LANCZOS`, two separable passes,
      Pillow's `precompute_coeffs` including `filterscale`, the 1/2048 fixed-point weights and the
      PASS ORDER (see below)
- [x] `resize` with a box and the `LA`/`RGBA` premultiply dance; `transpose` (all 8);
      `rotate` (right-angle fast paths, arbitrary angles, `expand`, `center`, `translate`, `fillcolor`);
      `reduce`; `thumbnail` with Pillow's `round_aspect`; `transform`
- [x] `pillow/transform.b` — `AffineTransform ExtentTransform PerspectiveTransform QuadTransform
      MeshTransform`, the three transform filters, and `reduce`'s three numeric paths
- [x] `pillow/path.b` — `ImagePath.Path`: `getbbox tolist transform map compact`

| gate | result |
|---|---|
| feature | ✅ `tests/pillow_resample_test.b` **69**, `tests/pillow_geometry_test.b` **71** |
| differential | ✅ **378 of 378** `resize` images byte-identical: 9 modes × 7 shape pairs × 6 filters |
| differential | ✅ **49 of 49** transpose, **45 of 45** transform, **32 of 32** rotate, **30 of 30** thumbnail |
| differential | ✅ `reduce`: **84 of 84** for every integer mode (L, RGB, RGBA, I); mode F has a bounded residual, below |
| stress | ✅ 1 px → 10,000 px and back; 1×200 and 200×1 strips; a 640,000-pixel upscale in 1.4 s; `MAX_IMAGE_PIXELS` enforced |
| stress | ✅ **rule PW2 asserted**: 4× the pixels costs 3× the time; NEAREST (1 gather) ≤ BILINEAR (4) ≤ BICUBIC (16); a 240,000-pixel `ROTATE_90` is 19 ms and `reduce /4` is 20 ms |

**Four facts that only the C source gave up.** Each was fitted as a black box first and reached
within ±1 on a slice of the inputs; none would have closed by more fitting.

| | the structure, not the constants |
|---|---|
| **the pass order** | Pillow 13 chooses horizontal-vs-vertical first BY COST — `!((inH-outH) > 0 && (inH-outH) > (inW-outW)*2)` — and since each pass rounds to the mode's precision, **the order is part of the answer**. Every single pass matched exactly; only the combination did not |
| **NEAREST** | `ImagingScaleAffine` *accumulates* the source coordinate (`xo += scale`) rather than computing it. The drift is real: where the closed form says 5.999999999999999 the accumulation says 6.0000000000001 — one whole source row |
| **the transform cast** | Pillow stores an interpolated sample with `(UINT8)v`, which **truncates**. Rounding instead differs on ~half of all interpolated pixels |
| **`FIX`** | `Geometry.c`'s `FLOOR` macro is plain `floor()` in *both* branches, so the 16.16 fixed-point `FIX(v)` rounds DOWN, not toward zero |

**Also matched:** modes `1` and `P` force NEAREST (an index cannot be interpolated); `LA` and `RGBA`
are premultiplied before any interpolating `resize`, `reduce` or `transform`; `EXTENT` is rewritten to
an AFFINE *before* dispatch, so it inherits the integer NEAREST path; `reduce` refuses `P`, `1` and
`I;16` as `ImagingReduce` does; mode `I` rounds with `ROUND_UP` where the 8-bit path shifts a
fixed-point accumulator.

### The one bounded residual: `reduce` in mode F

`Reduce.c` does not use its general kernel for the common factors — it dispatches to **eleven
hand-unrolled kernels** (1x2, 2x1, 2x2, 1x3, 3x1, 3x3, 4x4, 5x5, 1xN, Nx1) whose float addition order
differs from the general one. For `u8` and `I` that is invisible, because integer addition is
associative. For **F** it moves the last float32 step on 10 of 105 corpus images, each by one or two
values of a single ULP (asserted: the largest relative difference is under 5e-7).

Reproducing eleven unrolled summation orders to chase one ULP in a mode that is rarely reduced is a
poor trade — eleven more paths to keep correct for a difference no viewer can see. The general kernel
is used for every factor, the gap is **bounded and asserted per mode** rather than hidden, and the
integer modes stay exact. The per-channel float32 grouping *is* reproduced (`double ss = 0; ss +=
a + b + c + d` adds the four floats in float32 and only then widens), which took mode F from 85 to 95
exact on its own.

---

## Phase P4 — PNG, BMP, TGA ✅

- [x] `pillow/codecs/png.b` — colour types 0/2/3/4/6, bit depths 1/2/4/8/16, **Adam7 interlace**, all
      five scanline filters, `PLTE tRNS gAMA pHYs sRGB bKGD tEXt zTXt iTXt`, **every chunk CRC
      verified**, `LOAD_TRUNCATED_IMAGES` as the opt-out; writes 1, L, LA, P, RGB, RGBA, I;16 with a
      chosen filter and compression level
- [x] `pillow/codecs/bmp.b` — 1/4/8/16/24/32-bit, `BITMAPCOREHEADER` and `BITMAPINFOHEADER` and the
      V2–V5 extensions, uncompressed, **RLE4, RLE8 and BITFIELDS**, bottom-up and top-down; writes
      1, L, P, RGB
- [x] `pillow/codecs/tga.b` — types 1/2/3 and their RLE forms 9/10/11, 1/8/15/16/24/32-bit, both
      origins, colour maps; writes 1, L, P, RGB, RGBA, optionally RLE

| gate | result |
|---|---|
| feature | ✅ `tests/pillow_codec_test.b` **131** checks |
| differential | ✅ **PngSuite**, the canonical 176-file conformance corpus: **162 of 162** readable files pixel-identical to Pillow, same mode and size; **all 14** intentionally-corrupt `x*` files refused |
| differential | ✅ **238 images written by Pillow itself** at every option: PNG **147/147**, BMP **28/28**, TGA **63/63** — all byte-identical |
| differential | ✅ **live, against Pillow** (`tests/pillow_differential.sh`): Pillow reads 11 PNG/BMP/TGA files this codec wrote, all 391 pixels identical each, plus all five PNG scanline filters |
| stress | ✅ every writable mode round-trips at six sizes including 1×1, 1×9 and 9×1 (the row-padding cases); all five PNG filters; palettes through PNG, BMP and TGA; a TGA RLE run crossing a row boundary |
| stress | ✅ hostile: truncation at many lengths, 64 header-byte corruptions, a 65535×65535 TGA refused from its header, nonsense DIB headers — no crash, no hang, every failure catchable |
| cost | 60,000-pixel RGB PNG: **write 13 ms, read 8 ms**; the same as BMP, 17 ms |

**A language defect this phase had to fix first.** Bantu had **no way to write a non-printable byte
in a string literal** — and silently *dropped the backslash* on any unrecognised escape, so
`"\x89PNG"` became `x89PNG` and `"C:\path"` became `C:path`. A byte-oriented language with
binary-safe strings could not spell a single file signature. `\xNN` now works, and an unknown escape
keeps its backslash instead of losing data without a diagnostic.

**One deliberate deviation (PW11).** Pillow verifies the CRC of metadata chunks but **not of IDAT**,
so it accepts PngSuite's `xcsn0g01.png` (a deliberately corrupted IDAT checksum). This codec verifies
every chunk's CRC and refuses it: a checksum mismatch means the data cannot be trusted, and accepting
it turns a corrupt file into a plausible image. `png.allow_truncated(true)` is the documented way
through, and it recovers Pillow's exact pixels — asserted, so the escape hatch is proved rather than
promised.

---

## Phase P5 — JPEG and EXIF ✅

- [x] `pillow/codecs/jpeg.b` — baseline **and progressive** (all four successive-approximation
      paths); every subsampling, including the five only `cjpeg` writes (4:1:1, 2x1, 1x2, 4x2, 3x1
      and a mixed 1x1,2x2,2x2); restart markers; the array-side pipeline (dequantise → IDCT →
      upsample → YCbCr→RGB, ~70 array operations per component whatever the size); CMYK, YCCK and
      Adobe APP14 inversion; ICC profiles reassembled from numbered APP2 segments; `draft()`
- [x] JPEG encode — quality 1–100 with Annex K's tables scaled by `jpeg_quality_scaling`,
      `optimize`, `progressive`, `subsampling`, `qtables`, Pillow's named presets, `quality="keep"`,
      `restart_marker_blocks` and `restart_marker_rows`, and `dpi`/`exif`/`icc_profile`/`comment`
- [x] `pillow/exif.b` — `ExifTags.TAGS/GPSTAGS/IFD/Base/GPS/Interop` generated from Pillow's own
      dictionaries, both byte orders, all twelve TIFF types plus BigTIFF's three, the four sub-IFDs,
      the thumbnail IFD, read **and** write, and `exif_transpose` over all eight orientations

| gate | form | result |
|---|---|---|
| differential | a corpus spanning every subsampling and both scan types | **54 of 54 byte-identical** to Pillow — no tolerance needed anywhere, including the three scaled IDCTs behind `draft` |
| differential | encode compared to Pillow at a **PSNR floor**, since quantisation choices are the encoder's | **stronger than asked: 17 of 17 baseline cases byte-identical to libjpeg**, and the 2 progressive ones pixel-identical (PW15 says where the bytes differ and why) |
| differential | EXIF written here, read by Python Pillow | every tag in all four IFDs comes back, `tests/pillow_differential.sh` |
| stress | truncated scans; poisoned length fields; a flipped bit in every header byte; the frame-header guards | 1,076 truncations (621 refused, 455 decoded from a partial scan), 4 poison values × every segment length, 200 bit flips — no crash, no hang |
| stress | `draft` at 1/2, 1/4, 1/8 | works and is bit-exact, but it does **not** skip the scan — measured 6–9 % saving, not 90 %. §6.4.6 and PW9 corrected |

**The one claim this phase falsified.** `draft()` was supposed to make a 12 MP thumbnail a ~0.8 s
operation by never decoding the full scan. Scaling happens in the IDCT; the scan is parsed in full at
every scale. The measured cost of reading a JPEG is ~10 µs per pixel at *any* scale, published in
[`docs/pillow.md`](../docs/pillow.md) beside `open` rather than left to be discovered, and PW9 now
records the trigger for the one atom that would change it.

---

## Phase P6 — The operation surface ✅

- [x] `pillow/filter.b` — `BLUR CONTOUR DETAIL EDGE_ENHANCE EDGE_ENHANCE_MORE EMBOSS FIND_EDGES
      SHARPEN SMOOTH SMOOTH_MORE`, `GaussianBlur BoxBlur UnsharpMask Kernel`, `RankFilter
      MedianFilter MinFilter MaxFilter ModeFilter`, `Color3DLUT`
- [x] `pillow/chops.b` — all 24 channel operations
- [x] `pillow/enhance.b` — `Color Contrast Brightness Sharpness`
- [x] `pillow/ops.b` — `autocontrast colorize contain cover crop deform equalize expand fit flip
      grayscale invert mirror pad posterize scale solarize exif_transpose`
- [x] `pillow/stat.b`, `pillow/math.b`, `pillow/morph.b`
- [x] `pillow/quantize.b` — median cut, max coverage and fast octree, which is what `convert("P")`
      needed for a source with alpha; `remap_palette`, `putpalette`, `getpalette`,
      `apply_transparency`
- [x] the Image methods that were waiting on this phase: `filter quantize entropy point histogram`
      with a mask, `convert` with a **matrix**, `tobitmap`, `effect_spread`, `getim`, and
      `Image.linear_gradient` / `radial_gradient` / `effect_noise`

| gate | form | result |
|---|---|---|
| differential | every filter, every chop, every op × every applicable mode | **294 whole images byte-identical** to Pillow: 190 filter results over seven modes, 38 ImageOps, 60 enhancements (four classes × three modes × five factors), the convert matrix, both gradients |
| differential | the channel operations | **all 26 exact over every one of the 65,536 input pairs**, which is what proves Chops.c's two rounding regimes rather than sampling them |
| differential | the numbers | ImageStat's nine properties over four modes, `entropy`, **30 ImageMath expressions**, nine ImageMorph operators (table, change count, matches and image), all exact |
| differential | `GaussianBlur` against Pillow's three-box-pass approximation | exact, including the Gwosdek radius transform in float32 |
| stress | a 25-tap kernel, a rank filter at 1080p, a hostile `ImageMath` expression | the 5×5 kernel and `RankFilter(5, 7)` are in the corpus; the grammar refuses what it does not parse, naming the token |
| stress | the timing curve | `GaussianBlur(1)` and `GaussianBlur(10)` cost the same (22 ms on 160×120), which is what a prefix-sum blur means and is asserted |

**quantize is the one call with an error bound rather than byte equality**, because an adaptive
palette is a heuristic: Quant.c hashes colours into a 65,536-entry table and merges hash collisions,
while this works from the exact distinct colours. The gate is that our mean squared error against the
source is no worse than Pillow's, measured per method and colour count — and median cut and the
octree are usually *better* (the octree by 5× at 16 colours). `MAXCOVERAGE` is median cut with a
coverage-weighted selection rather than Pillow's own `quantize2`, which is a different algorithm;
its bound is 2× and the deviation is published. `LIBIMAGEQUANT` is declined by name, for PW10's
reason.

---

## Phase P7 — Drawing and text ✅

**Done. The research that preceded it is written down in [`P7-NOTES.md`](P7-NOTES.md)**: the prior art in this repository (`scripts/gen_font_tables.b` is
already a TrueType reader in Bantu), every rasterisation rule `draw.b` has to match from `Draw.c`
(the endpoint a line never draws, the rectangle that does not normalise x, the polygon's float32
crossings and corner joins, the ellipse quarter-tracer and its unrefreshed third candidate), and why
**text cannot be pixel-exact** — Pillow hands outlines to FreeType — so its gate is a measured one in
PW17's shape rather than byte equality.

- [x] `pillow/draw.b` — `Draw getdraw floodfill Outline`; `arc bitmap chord circle ellipse line
      pieslice point polygon rectangle regular_polygon rounded_rectangle shape`; `width=`,
      `joint="curve"`, `corners=`, RGBA-on-RGB blending
- [x] `pillow/font.b` — `load_default` (the embedded bitmap font, no file needed), `truetype` (a
      **TrueType reader in Bantu**: `cmap` 0/4/6/12, `glyf`/`loca`, `hmtx`, `kern` + GPOS pair
      kerning, composite glyphs with scale and point matching, `fvar` introspection),
      `load`/`load_path`; `getbbox getlength getmask getmask2 getmetrics getname font_variant`;
      glyph cache
- [x] `text multiline_text textbbox multiline_textbbox textlength`
- [x] `anchor spacing align stroke_width stroke_fill` — `direction`, `features`, `language` and
      `embedded_color` raise, naming what each would take (a shaping engine; a colour font)

| gate | form | result |
|---|---|---|
| differential | every primitive at every `width` compared to Pillow pixel for pixel | **694 whole images byte-identical**: 52 line slopes and signs, 56 wide lines, 3 curve joints, 56 polygons over nine shapes, 70 ellipses over ten bounding-box parities, 234 arcs, chords and pieslices over eighteen angle pairs, 30 rounded rectangles plus six corner masks and three degenerate forms, 18 regular polygons, 30 bitmaps, 30 blended RGBA-on-RGB, 17 floodfills, and one composite scene in each of the twenty modes |
| differential | live, against the installed Pillow | `tests/pillow_differential.sh` draws the same composite scene on both sides and compares it, plus a floodfill and the LAB wire packing |
| stress | a 100,000-point polygon; a self-intersecting polygon; degenerate ellipses; coordinates 100,000 outside the image; a comb of 100 one-pixel channels flood-filled | all green |
| stress | the timing curve | a 1600×100 filled polygon costs 12 ms and a 100×1600 one 140 ms — the cost follows the **height**, not the area, which is what PW8 claims and is asserted |
| differential | bitmap-font text | **71 of 71 drawings byte-identical**: every string, every mode a stencil can reach, all 18 anchors, four alignments, the multiline spacing, the blended path, both edges |
| differential | TrueType advances with DejaVu at 8/9/12/17/24/33/72 px | **665 of 665 single-glyph advances and 70 of 70 kerned pairs exact**, and 44 of 44 whole-string lengths — to the last 1/64 of a pixel |
| differential | TrueType boxes and pixels | **measured**, in PW17's shape: bounding-box mean edge error 0.18 px (worst 1 px); inked IoU mean 0.88, worst 0.71; coverage-weighted mean 0.85; within 64/255 on 90% of pixels at worst; never more than 1 px of offset. The residual is FreeType's grid fitting — 32 sub-scanlines instead of 16 moved it by 0.0003 |
| stress | a 2,000-character string; a 4,500-character measurement; sizes 6 to 48 and 400; a hostile/truncated font file | all green |

**Five deviations, all under PW11, all asserted**: `Outline.transform` discarding the edges it just
computed; `fill_mask_L`/`fill_mask_1` blending the *bytes* of an `I`, `F` or `I;16` pixel rather than
its value; `DIV255`'s shift form overflowing past 16 bits; `point8` and `hline8` disagreeing about
`I;16B`'s byte order; and the wide-outline mask built with the target mode's ink for 1, which is
zero on `F`. Each is in `docs/pillow.md` beside the call. P7 also found and fixed a **pre-existing
defect**: `LAB`'s wire packing was missing Pillow's `+128` offset on `a` and `b`.

---

## Phase P8 — The rest of the formats

- [ ] `pillow/codecs/gif.b` + `pillow/sequence.b` — LZW read/write, all frames, local palettes,
      transparency, interlace, the four disposal methods, `save_all` animation
- [ ] `pillow/codecs/tiff.b` — both byte orders, strips and tiles, `NONE PACKBITS LZW DEFLATE
      CCITT G3/G4`, all photometrics, multi-page
- [ ] `pillow/codecs/ico.b` (+CUR), `pcx.b` (+DCX), `xbm.b`, `xpm.b`
- [ ] `pillow/codecs/webp.b` — VP8L lossless read/write, VP8 still read
- [ ] PDF write; read-only long tail: `eps psd dds sgi sun im msp fits blp palm`

| gate | form |
|---|---|
| differential | per format, against Pillow; GIF animations frame by frame including disposal; `libtiff`'s own test corpus; `libwebp`'s conformance vectors |
| stress | the fuzz tier per format; a 1,000-frame GIF; a TIFF IFD chain pointing at itself; an ICO pointing at itself |

---

## Phase P9 — Ship

- [ ] `docs/pillow.md` — the full API reference, with the performance envelope published beside the
      calls that are slow (JPEG full scan, Floyd–Steinberg dither) rather than left to be discovered
- [ ] `samples/pillow/` — thumbnailer, watermarker, contact sheet, format converter
- [ ] registry publication; `README.md` and `CHANGELOG.md` entries
- [ ] **PW7 measurement**: a `u8` dtype in numba would cut the pixel store 8×. Measure the gain on a
      4000×3000 RGBA workload and decide; it is a separable change this package picks up with no API
      change
