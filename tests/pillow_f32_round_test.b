// ════════════════════════════════════════════════════════════════════════
//  tests/pillow_f32_round_test.b — pillow's float32 rounding, pinned.
//
//  WHY THIS FILE EXISTS. pillow rounds to float32 in three places, because
//  C Pillow does its F-mode arithmetic in `float` and we do ours in f64:
//  pxbuf.to_f32, filter._f32a and filter._f32. All three used to narrow by
//  writing four bytes and reading them straight back, an idiom that worked
//  because `nd_frombytes(.., "f32le")` RETURNED AN f64 ARRAY -- the byte trip
//  was the rounding and the widening in a single step.
//
//  numba N47 made f32 a real storage dtype on that path, so the same call now
//  returns f32, and the idiom silently became a different computation: every
//  later nd_* op stored its intermediate at float width and re-rounded, where
//  Pillow rounds once. It cost 4 exact conversions, 81 filter outputs and 55
//  resample jobs, and the three corpus suites caught all of it.
//
//  They caught it as a byte diff against a reference corpus, which says
//  "something changed" and not "the store dtype is wrong". This file asserts
//  the two invariants directly, so the next change to the byte readers fails
//  with a sentence instead of 17,355 differing bytes:
//
//    1. a pillow pixel buffer is i64, or f64 for mode F -- NEVER the wire
//       width. mode.b states this above `wire_elem`; nothing enforced it.
//    2. narrowing through nd_astype is bit-identical to narrowing through
//       four bytes, which is what makes the rewrite a free change.
//
//  Run:  bantu run tests/pillow_f32_round_test.b
// ════════════════════════════════════════════════════════════════════════

include "./pillow/pillow.b" as pillow;
include "./pillow/pxbuf.b" as pxbuf;
include "./pillow/mode.b" as mode;
include "./pillow/filter.b" as filter;

$R = {"p": 0, "f": 0};
def eq($got, $want, $name) {
    if (str($got) == str($want)) { $R.p = $R.p + 1; }
    else {
        $R.f = $R.f + 1;
        print("  FAIL  " + $name);
        print("          got:  " + str($got));
        print("          want: " + str($want));
    }
}
def ok($cond, $name) {
    if ($cond) { $R.p = $R.p + 1; }
    else { $R.f = $R.f + 1; print("  FAIL  " + $name); }
}

print("");
print("── 1. the store dtype is never the wire width ──");

// Mode F is the only mode whose file width (4 bytes) differs from its store
// width (8). Every other mode's wire code already read as i64.
$fbytes = nd_tobytes(nd([1.5, -2.25, 0.5, 76.245, 0.0, 1e20], "f64"), "f32le");
$fimg = pillow.frombytes("F", [3, 2], $fbytes);
eq(nd_dtype($fimg.px), "f64", "an F-mode buffer is f64, not the f32 it arrived as");
eq(mode.wire_elem("F"), "f32le", "while its WIRE code is still f32le");
eq(mode.dtype("F"), "f64", "and mode.dtype is the function that knows the difference");

// The values are the float32-rounded ones -- that part was always right, and
// must stay right: 76.245 does not survive a float32 round trip.
$vals = nd_to_list(nd_reshape($fimg.px, [6]));
eq($vals[0], 1.5, "an exactly-representable value is unchanged");
ok($vals[3] != 76.245, "76.245 is NOT representable in float32 and did not come back");
ok($vals[3] > 76.244 && $vals[3] < 76.246, "but it came back as the float32 beside it");

// Out and back is still a round trip.
ok($fimg.tobytes() == $fbytes, "F-mode bytes out equal the bytes that went in");

// Every other mode is i64, as before.
each ($m in ["L", "RGB", "RGBA", "I", "I;16", "CMYK", "YCbCr", "LAB", "HSV"]) {
    // 4 pixels, each band as wide as the FILE makes it -- I is 4 bytes a band
    // and I;16 is 2, which is the whole point of the distinction being tested.
    $n = mode.bands($m);
    $bytesPerBand = mode.bits_per_band($m) / 8;
    $raw = "";
    each ($k in range(0, 4 * $n * $bytesPerBand)) { $raw = $raw + chr(17); }
    $img = pillow.frombytes($m, [2, 2], $raw);
    eq(nd_dtype($img.px), "i64", "a " + $m + " buffer is i64");
}

print("");
print("── 2. nd_astype narrowing == the four-byte narrowing it replaced ──");

// The old idiom, written out, against the new one. If these ever disagree the
// rewrite was not free and the corpus suites are about to say so.
def oldWay($a) {
    $s = nd_shape($a);
    return nd_astype(nd_reshape(nd_frombytes(nd_tobytes($a, "f32le"), "f32le", null), $s), "f64");
}

$hard = nd([76.245, 0.1, 0.3333333333333333, 1.0e-45, 3.4e38, -2.718281828459045,
            1234567.891, 0.0, -0.0, 65504.0, 1.0e-38, 16777217.0], "f64");
$old = oldWay($hard);
$new = pxbuf.to_f32(nd_reshape($hard, [1, 12, 1]));
ok(nd_tobytes($old, "f64le") == nd_tobytes(nd_reshape($new, [12]), "f64le"),
   "pxbuf.to_f32 matches the byte trip on 12 awkward values, bit for bit");
eq(nd_dtype($new), "f64", "and carries f64, not f32");

$newf = filter._f32a(nd_reshape($hard, [1, 12, 1]));
ok(nd_tobytes($old, "f64le") == nd_tobytes(nd_reshape($newf, [12]), "f64le"),
   "filter._f32a matches it too");
eq(nd_dtype($newf), "f64", "and also carries f64");

// 16777217 is 2^24+1: the smallest integer float32 cannot represent, so it is
// the one value here that proves a narrowing actually happened.
eq(nd_to_list(nd_reshape($new, [12]))[11], 16777216, "2^24+1 narrows to 2^24");

// The scalar form agrees with the array form on every one of them.
$i = 0;
$scalarOk = true;
$arrVals = nd_to_list(nd_reshape($new, [12]));
$srcVals = nd_to_list($hard);
while ($i < 12) {
    if (filter._f32($srcVals[$i]) != $arrVals[$i]) { $scalarOk = false; }
    $i = $i + 1;
}
ok($scalarOk, "filter._f32 (scalar) agrees with _f32a (array) on all 12");

print("");
print("checks: " + str($R.p + $R.f) + "  passed: " + str($R.p) + "  failed: " + str($R.f));
if ($R.f == 0) { print("RESULT: ALL GREEN"); } else { print("RESULT: FAILED"); }
