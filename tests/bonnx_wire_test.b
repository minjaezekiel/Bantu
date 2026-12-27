// ════════════════════════════════════════════════════════════════════════
//  tests/bonnx_wire_test.b — bonnx phase O1, the protobuf wire reader.
//
//  Tier 1 (feature) for bonnx/wire.b. The reader knows nothing about ONNX,
//  so neither does this file: every fixture is hand-encoded here, from the
//  wire format's own rules, and the encoder is deliberately written out
//  rather than imported -- a round trip against a shared implementation of
//  both halves proves only that they agree with each other.
//
//  The two properties that matter most are not "it decodes a varint":
//
//    * UNKNOWN FIELDS ARE SKIPPED BY WIRE TYPE. ONNX gains fields with every
//      opset, so a reader that fails on an unrecognised field number breaks
//      on next year's exports. The test for it injects a field of every wire
//      type into a message and asserts the message parses IDENTICALLY.
//    * TRUNCATION RAISES. A reader that returns 0 past the end turns a
//      half-downloaded model into a plausible-looking parse.
//
//  Run:  bantu run tests/bonnx_wire_test.b
// ════════════════════════════════════════════════════════════════════════

include "../bonnx/wire.b" as wire;

$R = {"p": 0, "f": 0};
def eq($got, $want, $name) {
    if ($got == $want) { $R.p = $R.p + 1; }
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
def throws($fn, $name) {
    $caught = false;
    try { $fn(); } catch ($e) { $caught = true; }
    if ($caught) { $R.p = $R.p + 1; }
    else { $R.f = $R.f + 1; print("  FAIL  (expected an error) " + $name); }
}

// ════════════════════════════════════════════════════════════════════════
//  An encoder, written out from the spec. Only the test has one.
// ════════════════════════════════════════════════════════════════════════

// Base 128, low group first, high bit set on all but the last byte.
// Built for values below 2^53, which is every value these fixtures use
// except the ten-byte ones, which are written out by hand.
def eVarint($n) {
    $out = [];
    $v = $n;
    while (true) {
        $g = $v - floor($v / 128) * 128;
        $v = floor($v / 128);
        if ($v > 0) { append($out, $g + 128); }
        else { append($out, $g); break; }
    }
    return $out;
}
def eTag($field, $wire) { return eVarint($field * 8 + $wire); }
def eFixed32($n) {
    $v = $n; $out = [];
    $i = 0;
    while ($i < 4) {
        append($out, $v - floor($v / 256) * 256);
        $v = floor($v / 256);
        $i = $i + 1;
    }
    return $out;
}
def eFixed64($n) {
    $lo = $n - floor($n / 4294967296) * 4294967296;
    $hi = floor($n / 4294967296);
    $out = eFixed32($lo);
    $i = 0; $h = eFixed32($hi);
    while ($i < 4) { append($out, $h[$i]); $i = $i + 1; }
    return $out;
}
def cat($a, $b) {
    $out = [];
    $i = 0; while ($i < len($a)) { append($out, $a[$i]); $i = $i + 1; }
    $i = 0; while ($i < len($b)) { append($out, $b[$i]); $i = $i + 1; }
    return $out;
}
def eBytes($field, $byteList) {
    return cat(cat(eTag($field, 2), eVarint(len($byteList))), $byteList);
}
def strBytes($s) { return bytes($s); }

// ════════════════════════════════════════════════════════════════════════
print("── varints ──");
// ════════════════════════════════════════════════════════════════════════

def readVarint($byteList) { return wire.varint(wire.cursor(frombytes($byteList))); }

eq(readVarint([0]), 0, "varint 0");
eq(readVarint([1]), 1, "varint 1");
eq(readVarint([127]), 127, "varint 127 is one byte");
eq(readVarint([128, 1]), 128, "varint 128 is two");
eq(readVarint([172, 2]), 300, "varint 300 (the spec's own example)");
eq(readVarint([255, 255, 255, 255, 15]), 4294967295, "varint 2^32-1");
eq(readVarint([128, 128, 128, 128, 16]), 4294967296, "varint 2^32 straddles the halves");

// Every value the encoder can build, read back. The straddling groups (bit 32
// falls inside the fifth group) are where an accumulator written in one
// 53-bit number instead of two 32-bit halves starts losing bits.
$probe = [0, 1, 2, 127, 128, 129, 255, 256, 16383, 16384, 2097151, 2097152,
          268435455, 268435456, 4294967295, 4294967296, 4294967297,
          549755813887, 549755813888, 9007199254740991];
$i = 0;
$allBack = true;
while ($i < len($probe)) {
    if (readVarint(eVarint($probe[$i])) != $probe[$i]) {
        $allBack = false;
        print("          round trip lost " + str($probe[$i]));
    }
    $i = $i + 1;
}
ok($allBack, "all 20 probe values round-trip, 2^53-1 included");

// The encoder's own output must be minimal, or the round trip above proves
// nothing about length.
eq(len(eVarint(127)), 1, "127 encodes in one byte");
eq(len(eVarint(128)), 2, "128 in two");
eq(len(eVarint(9007199254740991)), 8, "2^53-1 in eight");

// ── ten-byte varints ────────────────────────────────────────────────────
// A negative int64 is always ten bytes: the value is sign-extended to 64 bits
// and every group is full. -1 is 0xFFFFFFFFFFFFFFFF.
$minus1 = [255, 255, 255, 255, 255, 255, 255, 255, 255, 1];
def readI64($byteList) { return wire.varint_i64(wire.cursor(frombytes($byteList))); }
eq(readI64($minus1), -1, "ten-byte varint: -1");
eq(readI64([254, 255, 255, 255, 255, 255, 255, 255, 255, 1]), -2, "and -2");
// -2^35 is 0xFFFFFFF800000000: bits 0..34 clear, 35..63 set, so the first
// five groups are empty continuations and the rest are full.
eq(readI64([128, 128, 128, 128, 128, 255, 255, 255, 255, 1]), -34359738368, "and -2^35");
eq(readI64([1]), 1, "a short varint is still a positive int64");
eq(readI64([172, 2]), 300, "and 300");

// The tenth byte carries bit 63 alone, so a tenth byte above 1 is a value
// that does not fit in 64 bits at all.
throws(def() { readVarint([255, 255, 255, 255, 255, 255, 255, 255, 255, 2]); },
       "a tenth byte above 1 is refused");
throws(def() { readVarint([128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1]); },
       "an eleven-byte varint is refused");

// Above 2^53 a Bantu number cannot hold the value, and the reader says so
// rather than rounding.
throws(def() { readVarint([255, 255, 255, 255, 255, 255, 255, 255, 127]); },
       "a varint above 2^53 raises rather than rounding");

eq(wire.varint_zigzag(wire.cursor(frombytes([0]))), 0, "zigzag 0");
eq(wire.varint_zigzag(wire.cursor(frombytes([1]))), -1, "zigzag 1 -> -1");
eq(wire.varint_zigzag(wire.cursor(frombytes([2]))), 1, "zigzag 2 -> 1");
eq(wire.varint_zigzag(wire.cursor(frombytes([3]))), -2, "zigzag 3 -> -2");
eq(wire.varint_zigzag(wire.cursor(frombytes([254, 255, 255, 255, 15]))), 2147483647,
   "zigzag of the largest int32");

// ════════════════════════════════════════════════════════════════════════
print("── tags and wire types ──");
// ════════════════════════════════════════════════════════════════════════

def readTag($byteList) { return wire.tag(wire.cursor(frombytes($byteList))); }
eq(readTag([8]).field, 1, "tag 8 is field 1");
eq(readTag([8]).wire, 0, "          wire type 0");
eq(readTag([10]).field, 1, "tag 10 is field 1");
eq(readTag([10]).wire, 2, "          wire type 2");
eq(readTag([13]).wire, 5, "wire type 5 (32-bit)");
eq(readTag([9]).wire, 1, "wire type 1 (64-bit)");
eq(readTag(eTag(1000, 2)).field, 1000, "a two-byte tag carries field 1000");
eq(readTag(eTag(1000, 2)).wire, 2, "          with its wire type intact");
throws(def() { readTag([0]); }, "field number 0 is refused");

eq(wire.fixed32(wire.cursor(frombytes([1, 0, 0, 0]))), 1, "fixed32 is little-endian");
eq(wire.fixed32(wire.cursor(frombytes([255, 255, 255, 255]))), 4294967295, "fixed32 full range");
eq(wire.fixed64(wire.cursor(frombytes(eFixed64(1099511627776)))), 1099511627776, "fixed64 2^40");
eq(wire.f32(wire.cursor(nd_tobytes(nd([1.5], "f32"), "f32"))), 1.5, "f32 reads a float");
eq(wire.f64(wire.cursor(nd_tobytes(nd([0.1], "f64"), "f64"))), 0.1, "f64 reads a double");

// ════════════════════════════════════════════════════════════════════════
print("── truncation ──");
// ════════════════════════════════════════════════════════════════════════

throws(def() { wire.u8(wire.cursor("")); }, "u8 past the end raises");
throws(def() { readVarint([128]); }, "a varint with the continuation bit set and nothing after it");
throws(def() { readVarint([128, 128, 128]); }, "and one truncated three bytes in");
throws(def() { wire.fixed32(wire.cursor(frombytes([1, 2, 3]))); }, "fixed32 with three bytes");
throws(def() { wire.fixed64(wire.cursor(frombytes([1, 2, 3, 4, 5, 6, 7]))); }, "fixed64 with seven");
throws(def() { wire.take(wire.cursor("abc"), 4); }, "take() past the end");
throws(def() { wire.advance(wire.cursor("abc"), 4); }, "advance() past the end");
throws(def() { wire.take(wire.cursor("abc"), -1); }, "take() of a negative length");
throws(def() { wire.region(wire.cursor(frombytes([5, 1, 2]))); },
       "a length-delimited field that claims more bytes than remain");
throws(def() { wire.skip(wire.cursor(frombytes([])), 0); }, "skipping a varint that is not there");
throws(def() { wire.skip(wire.cursor(frombytes([1, 2])), 1); }, "skipping a fixed64 that is not there");
throws(def() { wire.skip(wire.cursor(frombytes([9])), 2); }, "skipping a region that is not there");
throws(def() { wire.skip(wire.cursor(frombytes([])), 3); }, "wire type 3 (start group) is refused by name");
throws(def() { wire.skip(wire.cursor(frombytes([])), 4); }, "wire type 4 (end group) too");
throws(def() { wire.skip(wire.cursor(frombytes([])), 6); }, "wire type 6 does not exist");
throws(def() { wire.skip(wire.cursor(frombytes([])), 7); }, "nor does 7");

// ════════════════════════════════════════════════════════════════════════
print("── regions are containment, not advice ──");
// ════════════════════════════════════════════════════════════════════════

// field 1, length 3, "abc", then a trailing byte that is NOT part of it.
$msg = cat(eBytes(1, strBytes("abc")), [42]);
$c = wire.cursor(frombytes($msg));
$t = wire.tag($c);
eq($t.field, 1, "the region's own tag");
$r = wire.region($c);
eq(wire.remaining($r), 3, "the sub-cursor spans exactly the region");
eq(wire.take($r, 3), "abc", "and yields its bytes");
ok(wire.eof($r), "after which the sub-cursor is at ITS end");
throws(def() { wire.u8($r); }, "and cannot read the byte after the region");
eq(wire.u8($c), 42, "while the parent cursor is positioned just past it");
ok(wire.eof($c), "and is now done");

// A sub-cursor over a region may not be built past the parent's end.
throws(def() { wire.sub(wire.cursor("abc"), 1, 5); }, "sub() past the parent's end");
throws(def() { wire.sub(wire.cursor("abc"), -1, 1); }, "sub() at a negative offset");

// ════════════════════════════════════════════════════════════════════════
print("── unknown fields are skipped by wire type ──");
// ════════════════════════════════════════════════════════════════════════
//
// The property this reader's lifespan rests on. A parser is written for three
// known fields; the same parser then reads a message with a field of EVERY
// wire type injected between them, and must produce the same answer.

// The message under test: field 1 varint, field 2 bytes, field 5 fixed32.
def parseThree($buf) {
    $c = wire.cursor($buf);
    $out = {"one": null, "two": null, "five": null, "unknown": 0};
    while (!wire.eof($c)) {
        $t = wire.tag($c);
        if      ($t.field == 1 && $t.wire == 0) { $out.one  = wire.varint_i64($c); }
        else if ($t.field == 2 && $t.wire == 2) { $out.two  = wire.lenbytes($c); }
        else if ($t.field == 5 && $t.wire == 5) { $out.five = wire.fixed32($c); }
        else { $out.unknown = $out.unknown + 1; wire.skip($c, $t.wire); }
    }
    return $out;
}

$known = cat(cat(cat(eTag(1, 0), eVarint(300)),
                 eBytes(2, strBytes("hello"))),
             cat(eTag(5, 5), eFixed32(66051)));
$plain = parseThree(frombytes($known));
eq($plain.one, 300, "the known message: field 1");
eq($plain.two, "hello", "                  field 2");
eq($plain.five, 66051, "                  field 5");
eq($plain.unknown, 0, "                  and no unknown fields");

// Now inject one field of each wire type, at field numbers this parser has
// never heard of -- including a varint above 2^53, which skip() must step
// over WITHOUT decoding, and a nested message.
$unknownVarint  = cat(eTag(3, 0), [255, 255, 255, 255, 255, 255, 255, 255, 127]);
$unknown64      = cat(eTag(4, 1), eFixed64(1234567890));
$unknownLen     = eBytes(6, strBytes("a nested message would go here"));
$unknown32      = cat(eTag(7, 5), eFixed32(4294967295));
$unknownBigTag  = cat(eTag(70000, 0), eVarint(1));

$padded = cat(cat(eTag(1, 0), eVarint(300)), $unknownVarint);
$padded = cat($padded, $unknown64);
$padded = cat($padded, eBytes(2, strBytes("hello")));
$padded = cat($padded, $unknownLen);
$padded = cat($padded, $unknown32);
$padded = cat($padded, cat(eTag(5, 5), eFixed32(66051)));
$padded = cat($padded, $unknownBigTag);

$with = parseThree(frombytes($padded));
eq($with.one, $plain.one, "with five unknown fields injected: field 1 is unchanged");
eq($with.two, $plain.two, "                                  field 2 is unchanged");
eq($with.five, $plain.five, "                                  field 5 is unchanged");
eq($with.unknown, 5, "                                  and all five were skipped");
ok(len(frombytes($padded)) > len(frombytes($known)),
   "the padded message really is longer than the plain one");

// ════════════════════════════════════════════════════════════════════════
print("── packed repeated fields ──");
// ════════════════════════════════════════════════════════════════════════

$dims = cat(eVarint(1), cat(eVarint(3), cat(eVarint(224), eVarint(224))));
$packed = cat(eTag(1, 2), cat(eVarint(len($dims)), $dims));
$c = wire.cursor(frombytes($packed));
$t = wire.tag($c);
eq($t.wire, 2, "a packed repeated field arrives as wire type 2");
eq(wire.packed_varints(wire.region($c)), [1, 3, 224, 224], "and holds its values back to back");

$negs = cat([255, 255, 255, 255, 255, 255, 255, 255, 255, 1], eVarint(7));
eq(wire.packed_varints(wire.cursor(frombytes($negs))), [-1, 7],
   "a packed int64 field may hold negatives");

// ════════════════════════════════════════════════════════════════════════
print("── weight payloads: one nd_frombytes call per tensor ──");
// ════════════════════════════════════════════════════════════════════════

// The shape of TensorProto.raw_data: a length-delimited field whose bytes are
// handed straight to nd_frombytes. 4,096 f32 values here; the 10M-parameter
// case is tests/bonnx_wire_stress.b.
$weights = nd_tobytes(nd_reshape(nd_arange(0, 4096, 1), [64, 64]), "f32");
eq(len($weights), 16384, "4,096 f32 values is 16,384 bytes");

$tensorMsg = frombytes(cat(eTag(9, 2), eVarint(len($weights)))) + $weights;
$c = wire.cursor($tensorMsg);
$t = wire.tag($c);
eq($t.field, 9, "raw_data is field 9");
$r = wire.region($c);
eq(wire.remaining($r), 16384, "the region is the whole payload");

$arr = wire.array($r, "f32", [64, 64]);
eq(nd_dtype($arr), "f32", "and it loads AS f32, not widened to f64");
eq(nd_shape($arr), [64, 64], "with the shape it was given");
eq(nd_to_list(nd_reshape($arr, [4096]))[0], 0, "first value");
eq(nd_to_list(nd_reshape($arr, [4096]))[4095], 4095, "last value");
ok(nd_tobytes($arr, "f32") == $weights, "and the bytes back out are the bytes that went in");

// A region that is not a whole number of elements is nd_frombytes's error to
// raise, and it does.
throws(def() { wire.array(wire.sub(wire.cursor($tensorMsg), 0, 7), "f32", null); },
       "seven bytes is not a whole number of f32 elements");

// ════════════════════════════════════════════════════════════════════════
print("── cursors share the buffer ──");
// ════════════════════════════════════════════════════════════════════════

// Not a performance assertion -- bonnx_wire_stress.b makes those -- but a
// correctness one: sub-cursors must see the SAME bytes, not a snapshot.
$shared = wire.cursor("0123456789");
$a = wire.sub($shared, 0, 5);
$b = wire.sub($shared, 5, 5);
eq(wire.take($a, 5), "01234", "the first half");
eq(wire.take($b, 5), "56789", "the second half");
eq(wire.pos($shared), 0, "and neither moved the cursor they came from");

// ════════════════════════════════════════════════════════════════════════
if ($R.f == 0) { print("RESULT: ALL GREEN — " + str($R.p) + " checks"); }
else { print("RESULT: FAILED — " + str($R.p) + " passed, " + str($R.f) + " failed"); }
