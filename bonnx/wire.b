// ════════════════════════════════════════════════════════════════════════
//  bonnx/wire.b — the protobuf wire format, and nothing else.
//
//  Phase O1. This module knows about varints, tags, wire types and
//  length-delimited regions. It knows NOTHING about ONNX: no field numbers,
//  no message names, no schema. That separation is what lets O2's schema be
//  hand-written against a reader whose own tests are exhaustive.
//
//      include "./wire.b" as wire;
//      $c = wire.cursor(readfile($path, "rb"));
//      $t = wire.tag($c);                  // {"field": 7, "wire": 2}
//      if ($t.field == 7) { $r = wire.region($c); }
//      else               { wire.skip($c, $t.wire); }
//
//  Decision [E9]/[O1]: no general protobuf package. ONNX has a fixed schema
//  and a general protobuf library is a year of work for a feature nobody
//  asked for.
//
//  ── WHY THIS CAN BE WRITTEN IN BANTU AT ALL ──────────────────────────────
//
//  It could not be, until 2026-12-27. Value carried its string payload by
//  value, so every mention of the buffer deep-copied it: reading one byte
//  out of a 16 MB string cost 4.6 ms and out of a 100 MB model ~29 ms, which
//  makes any reader over a model file quadratic in the model.
//  interpreter-performance.md §8 has the measurement and the fix (the payload
//  is copy-on-write now). A reader written before that fix would have
//  "proved" that protobuf needs a native pb_ family, and the conclusion would
//  have been wrong -- the language was at fault, not the loop.
//
//  ── WHAT A CURSOR IS ─────────────────────────────────────────────────────
//
//  A dict, because Bantu dicts are REFERENCE values -- `$c.pos = $c.pos + 1`
//  inside a function is visible to the caller, which is what makes a reader
//  built out of small functions possible. (Lists are value semantics and a
//  list cursor would not work. See docs/language-features.md.)
//
//      buf   the whole buffer, shared by every cursor over it
//      pos   the next byte to read
//      end   one past the last byte this cursor may read
//
//  A sub-cursor over a length-delimited region SHARES `buf` and narrows
//  `end`, so entering a nested message costs nothing and cannot read past
//  its own region -- a malformed length is contained rather than trusted.
// ════════════════════════════════════════════════════════════════════════

// ─── Wire types (protobuf §"Message Structure") ─────────────────────────
$VARINT = 0;      // int32 int64 uint32 uint64 sint32 sint64 bool enum
$I64    = 1;      // fixed64 sfixed64 double
$LEN    = 2;      // string bytes, embedded messages, packed repeated fields
$SGROUP = 3;      // start group  -- deprecated in proto2, absent from ONNX
$EGROUP = 4;      // end group    -- likewise
$I32    = 5;      // fixed32 sfixed32 float

// 2^32 and 2^53, written out because they appear in the exactness arguments
// below and a reader of this file should be able to see which is which.
$TWO32 = 4294967296;
$TWO53 = 9007199254740992;
$MAXHI = 2097152;       // 2^21: hi must stay below this for hi*2^32+lo < 2^53

def _fail($msg, $c) {
    throw "bonnx.wire: " + $msg + " (at byte " + str($c.pos) + " of " + str($c.end) + ")";
}

// ─── Cursors ────────────────────────────────────────────────────────────

def cursor($buf) {
    return {"buf": $buf, "pos": 0, "end": len($buf)};
}

// A cursor over [off, off+len) of the SAME buffer. No copy: `buf` is a
// copy-on-write payload, so this shares it.
def sub($c, $off, $n) {
    if ($off < 0 || $n < 0 || $off + $n > $c.end) {
        _fail("a region of " + str($n) + " bytes at " + str($off) + " runs past the end", $c);
    }
    return {"buf": $c.buf, "pos": $off, "end": $off + $n};
}

def remaining($c) { return $c.end - $c.pos; }
def eof($c)       { return $c.pos >= $c.end; }
def pos($c)       { return $c.pos; }
def seek($c, $p) {
    if ($p < 0 || $p > $c.end) { _fail("seek to " + str($p) + " is outside this cursor", $c); }
    $c.pos = $p;
    return $c;
}

// ─── Bytes ──────────────────────────────────────────────────────────────

// One byte, advancing. Truncation RAISES: a reader that returns 0 past the
// end turns a truncated file into a plausible-looking parse.
def u8($c) {
    if ($c.pos >= $c.end) { _fail("truncated: wanted one more byte", $c); }
    $b = ord($c.buf[$c.pos]);
    $c.pos = $c.pos + 1;
    return $b;
}

// Look at the next byte without advancing.
def peek($c) {
    if ($c.pos >= $c.end) { _fail("truncated: nothing to peek at", $c); }
    return ord($c.buf[$c.pos]);
}

// `n` bytes as a string, advancing. One substr, so one copy of n bytes --
// the only copy on the path, and the caller asked for the bytes.
def take($c, $n) {
    if ($n < 0) { _fail("take() of a negative length " + str($n), $c); }
    if ($c.pos + $n > $c.end) {
        _fail("truncated: wanted " + str($n) + " bytes, " + str($c.end - $c.pos) + " left", $c);
    }
    $s = substr($c.buf, $c.pos, $n);
    $c.pos = $c.pos + $n;
    return $s;
}

// Advance without reading.
def advance($c, $n) {
    if ($n < 0) { _fail("advance() by a negative " + str($n), $c); }
    if ($c.pos + $n > $c.end) {
        _fail("truncated: wanted to skip " + str($n) + " bytes, " + str($c.end - $c.pos) + " left", $c);
    }
    $c.pos = $c.pos + $n;
    return $c;
}

// ─── Varints ────────────────────────────────────────────────────────────
//
// Base 128, least significant group first, high bit set on every byte but
// the last. A 64-bit value takes up to TEN bytes, and the tenth carries only
// bit 63 -- so a tenth byte above 1 is a value that does not fit in 64 bits
// and is refused rather than silently truncated.
//
// Bantu numbers are IEEE doubles, so only the low 53 bits of a 64-bit varint
// are exactly representable. The decode therefore accumulates into two
// 32-bit halves, which ARE exact, and the conversion to one number is the
// only place that can fail -- with a message naming the halves, rather than
// an answer that is quietly wrong in its last bits.

// The raw decode: {"lo": <low 32 bits>, "hi": <high 32 bits>, "bytes": n}.
def varint_parts($c) {
    $lo = 0;
    $hi = 0;
    $i  = 0;
    while (true) {
        if ($i >= 10) { _fail("a varint longer than ten bytes", $c); }
        // The byte is read inline rather than through u8(), because this
        // loop runs once per byte of every multi-byte varint and an
        // interpreted call is the most expensive thing in it.
        $bp = $c.pos;
        if ($bp >= $c.end) { _fail("truncated: wanted one more varint byte", $c); }
        $b = ord($c.buf[$bp]);
        $c.pos = $bp + 1;
        $g = band($b, 127);
        $shift = 7 * $i;
        if ($shift >= 32) {
            // Wholly in the high half. At i = 9 the shift is 63, so only bit
            // 63 is addressable and $g must be 0 or 1.
            if ($shift >= 64 || ($shift == 63 && $g > 1)) {
                _fail("a varint whose value does not fit in 64 bits", $c);
            }
            $hi = $hi + $g * pow(2, $shift - 32);
        } else {
            if ($shift + 7 <= 32) {
                $lo = $lo + $g * pow(2, $shift);
            } else {
                // Straddles bit 32: the group splits between the halves.
                $room  = 32 - $shift;                       // 1..6 bits of room
                $split = pow(2, $room);
                $low   = $g - floor($g / $split) * $split;  // $g mod 2^room
                $lo = $lo + $low * pow(2, $shift);
                $hi = $hi + floor($g / $split);
            }
        }
        $i = $i + 1;
        if ($b < 128) { break; }
    }
    return {"lo": $lo, "hi": $hi, "bytes": $i};
}

// Unsigned. Raises if the value needs more than 53 bits, because the number
// it would return cannot hold it.
//
// ONE-BYTE FAST PATH, and it is not a micro-optimisation. Measured on the
// 100 MB fixture of tests/bonnx_wire_stress.b, a field cost 110 us to visit
// and skip, of which almost all was interpreted CALLS: tag -> varint ->
// varint_parts -> u8 per byte, plus a dict built and returned for every
// varint however short. Values below 128 -- every tag of a field under 16,
// every length under 128, nearly every enum and small int -- are the large
// majority of all varints in a protobuf file, and this reads them with no
// call, no dict and no loop at all.
def varint($c) {
    $p0 = $c.pos;
    if ($p0 < $c.end) {
        $b0 = ord($c.buf[$p0]);
        if ($b0 < 128) { $c.pos = $p0 + 1; return $b0; }
    }
    $p = varint_parts($c);
    if ($p.hi >= $MAXHI) {
        _fail("a varint of " + str($p.hi) + "*2^32 + " + str($p.lo) +
              " exceeds 2^53 and cannot be held exactly in a Bantu number", $c);
    }
    return $p.hi * $TWO32 + $p.lo;
}

// Signed, two's complement -- how protobuf encodes a negative int32/int64
// (always ten bytes, every high bit set). The magnitude is computed in the
// 32-bit halves so that -1 comes back as -1 rather than as 2^64 - 1 rounded.
def varint_i64($c) {
    $p = varint_parts($c);
    if ($p.hi < 2147483648) {                     // 2^31: non-negative
        if ($p.hi >= $MAXHI) {
            _fail("an int64 of " + str($p.hi) + "*2^32 + " + str($p.lo) +
                  " exceeds 2^53 and cannot be held exactly in a Bantu number", $c);
        }
        return $p.hi * $TWO32 + $p.lo;
    }
    // ~x + 1, carried between the halves.
    $nlo = bxor($p.lo, 4294967295) + 1;
    $carry = 0;
    if ($nlo >= $TWO32) { $nlo = 0; $carry = 1; }
    $nhi = bxor($p.hi, 4294967295) + $carry;
    if ($nhi >= $MAXHI) {
        _fail("an int64 of -" + str($nhi) + "*2^32 - " + str($nlo) +
              " exceeds 2^53 in magnitude and cannot be held exactly", $c);
    }
    return 0 - ($nhi * $TWO32 + $nlo);
}

// ZigZag, which is what sint32/sint64 use. ONNX does not, but a reader that
// cannot decode it would be wrong about any field that did.
def varint_zigzag($c) {
    $u = varint($c);
    $half = floor($u / 2);
    if ($u - $half * 2 == 0) { return $half; }
    return 0 - ($half + 1);
}

def varint_bool($c) { return varint($c) != 0; }

// ─── Tags ───────────────────────────────────────────────────────────────

// {"field": <number>, "wire": <type>}. Field number 0 does not exist, and a
// tag that claims it means the cursor is not where it thinks it is.
def tag($c) {
    // Fields 1..15 encode their tag in one byte, which is most of an ONNX
    // file: ModelProto, GraphProto, NodeProto and TensorProto all put their
    // frequent fields low. Same reasoning as varint() above.
    $p0 = $c.pos;
    if ($p0 < $c.end) {
        $b0 = ord($c.buf[$p0]);
        if ($b0 < 128) {
            $c.pos = $p0 + 1;
            $f0 = floor($b0 / 8);
            if ($f0 == 0) { _fail("field number 0 is not a valid tag", $c); }
            return {"field": $f0, "wire": $b0 - $f0 * 8};
        }
    }
    $t = varint($c);
    $w = band($t, 7);
    $f = floor($t / 8);
    if ($f == 0) { _fail("field number 0 is not a valid tag", $c); }
    return {"field": $f, "wire": $w};
}

// ─── Fixed width ────────────────────────────────────────────────────────

// The raw tag as ONE NUMBER -- (field << 3) | wire -- with no dict built.
//
// `tag()` above returns {"field", "wire"}, which is the readable form and
// what this module's own tests use. A schema reader visits tens of thousands
// of fields and pays an allocation for every one of them, so it gets this
// instead -- and dispatching on the whole tag is how a C protobuf reader is
// written anyway: comparing against the constant 34 ("field 4,
// length-delimited") checks the WIRE TYPE for free, where `$t.field == 4`
// does not.
//
//     $t = wire.tagnum($c);
//     if ($t == 34) { $s = wire.lenbytes($c); }
//     else          { wire.skip($c, wire.wtype($t)); }
def tagnum($c) {
    $p0 = $c.pos;
    if ($p0 < $c.end) {
        $b0 = ord($c.buf[$p0]);
        if ($b0 < 128) {
            if ($b0 < 8) { _fail("field number 0 is not a valid tag", $c); }
            $c.pos = $p0 + 1;
            return $b0;
        }
    }
    $t = varint($c);
    if ($t < 8) { _fail("field number 0 is not a valid tag", $c); }
    return $t;
}

// The two halves of a raw tag, for the paths that need them.
def wtype($t) { return $t - floor($t / 8) * 8; }
def fnum($t)  { return floor($t / 8); }

def fixed32($c) {
    $b0 = u8($c); $b1 = u8($c); $b2 = u8($c); $b3 = u8($c);
    return (($b3 * 256 + $b2) * 256 + $b1) * 256 + $b0;
}

def fixed64($c) {
    $lo = fixed32($c);
    $hi = fixed32($c);
    if ($hi >= $MAXHI) {
        _fail("a fixed64 of " + str($hi) + "*2^32 + " + str($lo) +
              " exceeds 2^53 and cannot be held exactly in a Bantu number", $c);
    }
    return $hi * $TWO32 + $lo;
}

// A float goes through nd_frombytes rather than through bit arithmetic,
// because that is the one decoder in the tree that is already differential-
// tested against every awkward value (tests/numba_bytes_test.b) -- and since
// 2026-12-17 it returns f32 as f32 instead of widening it on the way in.
def f32($c) { return nd_to_list(nd_frombytes(take($c, 4), "f32le", [1]))[0]; }
def f64($c) { return nd_to_list(nd_frombytes(take($c, 8), "f64le", [1]))[0]; }

// ─── Length-delimited regions ───────────────────────────────────────────

// Wire type 2. Returns a CURSOR over the region and advances past it, so a
// nested message is read by handing the sub-cursor to the next level down and
// a weight blob is read by taking its offset and length without copying.
def region($c) {
    // One-byte length first, as in varint()/tag()/skip(): a sub-message under
    // 128 bytes is every attribute, every ValueInfo and every dimension in a
    // model file, and this is the difference between one interpreted call and
    // three (region -> varint -> the dict varint_parts used to build).
    $p0 = $c.pos;
    if ($p0 < $c.end) {
        $b0 = ord($c.buf[$p0]);
        if ($b0 < 128) {
            $o = $p0 + 1;
            if ($o + $b0 > $c.end) {
                _fail("a length-delimited field claims " + str($b0) + " bytes with only " +
                      str($c.end - $o) + " left", $c);
            }
            $c.pos = $o + $b0;
            return {"buf": $c.buf, "pos": $o, "end": $o + $b0};
        }
    }
    $n = varint($c);
    $off = $c.pos;
    if ($off + $n > $c.end) {
        _fail("a length-delimited field claims " + str($n) + " bytes with only " +
              str($c.end - $off) + " left", $c);
    }
    $c.pos = $off + $n;
    return {"buf": $c.buf, "pos": $off, "end": $off + $n};
}

// The same, as bytes. Separate so that the common case -- a short string
// field like a node's op_type -- is one call.
def lenbytes($c) {
    // The same one-byte fast path. A node's op_type, a tensor's name and an
    // attribute's name are all well under 128 bytes, so this is the path a
    // model file actually takes -- and it replaces three interpreted calls
    // (lenbytes -> varint -> take) with none.
    $p0 = $c.pos;
    if ($p0 < $c.end) {
        $b0 = ord($c.buf[$p0]);
        if ($b0 < 128) {
            $o = $p0 + 1;
            if ($o + $b0 > $c.end) {
                _fail("truncated: wanted " + str($b0) + " bytes, " +
                      str($c.end - $o) + " left", $c);
            }
            $c.pos = $o + $b0;
            return substr($c.buf, $o, $b0);
        }
    }
    $n = varint($c);
    return take($c, $n);
}

// ─── Skipping, which is the part that gives this reader a lifespan ───────
//
// ONNX gains fields with every opset. A reader that errors on an
// unrecognised FIELD NUMBER breaks on next year's exports; one that skips it
// by WIRE TYPE keeps working, because the wire type says how long the field
// is without saying what it means. That is the whole argument for protobuf's
// design and the one property this module must not get wrong.
//
// Note what skipping a varint does NOT do: it does not decode it. An unknown
// field may hold a uint64 above 2^53, and refusing to skip a field we are not
// reading because we could not have represented its value would be exactly
// the breakage this exists to prevent.
def skip($c, $wire) {
    if ($wire == $VARINT) {
        $i = 0;
        while (true) {
            if ($i >= 10) { _fail("a varint longer than ten bytes", $c); }
            $bp = $c.pos;
            if ($bp >= $c.end) { _fail("truncated: wanted one more varint byte", $c); }
            $b = ord($c.buf[$bp]);
            $c.pos = $bp + 1;
            $i = $i + 1;
            if ($b < 128) { return $c; }
        }
    }
    if ($wire == $LEN) {
        // Tested before the two fixed widths: wire type 2 is the common one
        // in a model file, and the bounds check is advance()'s.
        $n = varint($c);
        $np = $c.pos + $n;
        if ($np > $c.end) {
            _fail("truncated: wanted to skip " + str($n) + " bytes, " +
                  str($c.end - $c.pos) + " left", $c);
        }
        $c.pos = $np;
        return $c;
    }
    if ($wire == $I64) { return advance($c, 8); }
    if ($wire == $I32) { return advance($c, 4); }
    if ($wire == $SGROUP || $wire == $EGROUP) {
        _fail("wire type " + str($wire) + " (groups) is deprecated in proto2 and " +
              "absent from ONNX; a file using it is not an ONNX model this reader " +
              "can skip safely", $c);
    }
    _fail("wire type " + str($wire) + " does not exist", $c);
}

// Skip the field a tag just introduced.
def skip_field($c, $t) { return skip($c, $t.wire); }

// ─── Packed repeated fields ─────────────────────────────────────────────

// A packed repeated varint field is a length-delimited region holding
// varints back to back. Returns a list.
def packed_varints($r) {
    $out = [];
    while (!eof($r)) { append($out, varint_i64($r)); }
    return $out;
}

// ─── Weight payloads ────────────────────────────────────────────────────
//
// ONNX stores a tensor's bytes in TensorProto.raw_data, a length-delimited
// field. This is the one call per tensor the phase is specified against: the
// region is handed straight to nd_frombytes, which decodes it in C++ with no
// element-by-element Bantu work at all.
//
// `shape` may be null, which gives a flat array of whatever the length
// divides into.
def array($r, $elem, $shape) {
    return nd_frombytes(substr($r.buf, $r.pos, $r.end - $r.pos), $elem, $shape);
}
