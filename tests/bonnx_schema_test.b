// ════════════════════════════════════════════════════════════════════════
//  tests/bonnx_schema_test.b — bonnx phase O2, the ONNX schema subset.
//
//  Tier 1 (feature) and tier 3 (refusal) for bonnx/schema.b.
//
//  Every fixture is encoded HERE, from the ONNX .proto's own field numbers,
//  with an encoder written out rather than imported: a round trip against a
//  shared implementation of both halves proves only that they agree with each
//  other. The field numbers are copied from onnx.proto3 and appear as literal
//  numbers in the builders below so that a reader can check them against the
//  spec without following an indirection.
//
//  The properties this file exists to pin, in order of how expensive they
//  would be to get wrong:
//
//    * DUPLICATE INITIALIZER NAMES RAISE. A dict would keep the last one, and
//      "the model loaded but one layer has another layer's weights" is the
//      worst bug this package could ship.
//    * FIELDS IN ANY ORDER. raw_data before data_type must still decode, so
//      the payload is decoded after the message loop and not inside it.
//    * UNKNOWN FIELDS SKIPPED AT EVERY LEVEL, including inside a tensor and
//      an attribute, not only at the top.
//    * PACKED AND UNPACKED read the same, and a packed field split across two
//      occurrences of its tag concatenates.
//    * FLOAT16 REFUSES BY NAME rather than widening. Widening would change
//      the bits the exporting framework computed.
//    * EXTERNAL DATA REFUSES, NAMING THE FILE, rather than becoming zeros.
//    * graph.input IS WHAT YOU MUST FEED, with IR<=3's initializer-shadowed
//      entries removed, and graph.input_all is the file verbatim.
//
//  Run:  bantu run tests/bonnx_schema_test.b
// ════════════════════════════════════════════════════════════════════════

include "../bonnx/wire.b" as wire;
include "../bonnx/schema.b" as onnx;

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
// A refusal is only useful if it says what went wrong, so the message is part
// of the contract and is asserted, not just the fact that something raised.
def raises_with($fn, $needle, $name) {
    $msg = "";
    $caught = false;
    try { $fn(); } catch ($e) { $caught = true; $msg = str($e); }
    if (!$caught) {
        $R.f = $R.f + 1;
        print("  FAIL  (expected an error) " + $name);
    } else if (!contains($msg, $needle)) {
        $R.f = $R.f + 1;
        print("  FAIL  " + $name);
        print("          message did not mention: " + $needle);
        print("          message was:             " + $msg);
    } else { $R.p = $R.p + 1; }
}

// ════════════════════════════════════════════════════════════════════════
//  An ONNX encoder, written out from onnx.proto3.
// ════════════════════════════════════════════════════════════════════════

def eVarint($n) {
    $out = []; $v = $n;
    while (true) {
        $g = $v - floor($v / 128) * 128;
        $v = floor($v / 128);
        if ($v > 0) { append($out, $g + 128); } else { append($out, $g); break; }
    }
    return $out;
}

// A negative int64 is a TEN-byte varint: its two's complement, which this
// builds in two 32-bit halves because a double cannot hold 2^64-1 exactly.
def eI64($n) {
    if ($n >= 0) { return eVarint($n); }
    $m = 0 - $n;
    $lo = $m - floor($m / 4294967296) * 4294967296;
    $hi = floor($m / 4294967296);
    $nlo = 4294967295 - $lo + 1;
    $nhi = 4294967295 - $hi;
    if ($nlo == 4294967296) { $nlo = 0; $nhi = $nhi + 1; }
    $out = []; $i = 0;
    while ($i < 10) {
        $g = $nlo - floor($nlo / 128) * 128;
        $carry = $nhi - floor($nhi / 128) * 128;        // the hi half's low 7 bits
        $nlo = floor($nlo / 128) + $carry * 33554432;   // which become lo's top 7
        $nhi = floor($nhi / 128);
        if ($i < 9) { append($out, $g + 128); } else { append($out, $g); }
        $i = $i + 1;
    }
    return $out;
}

def vb($n)  { return frombytes(eVarint($n)); }
def iv($n)  { return frombytes(eI64($n)); }
def tg($f, $w) { return vb($f * 8 + $w); }

def fV($f, $n) { return tg($f, 0) + iv($n); }
def fL($f, $s) { return tg($f, 2) + vb(len($s)) + $s; }
def b32($x) { return nd_tobytes(nd_full([1], $x, "f32"), "f32le"); }
def b64($x) { return nd_tobytes(nd_full([1], $x, "f64"), "f64le"); }
def fF($f, $x) { return tg($f, 5) + b32($x); }
def fD($f, $x) { return tg($f, 1) + b64($x); }

// Packed forms.
def packI($f, $xs) {
    $p = ""; $i = 0;
    while ($i < len($xs)) { $p = $p + iv($xs[$i]); $i = $i + 1; }
    return fL($f, $p);
}
def packF($f, $xs) {
    $p = ""; $i = 0;
    while ($i < len($xs)) { $p = $p + b32($xs[$i]); $i = $i + 1; }
    return fL($f, $p);
}
def packD($f, $xs) {
    $p = ""; $i = 0;
    while ($i < len($xs)) { $p = $p + b64($xs[$i]); $i = $i + 1; }
    return fL($f, $p);
}
// The unpacked form of the same repeated field: one tag per element.
def unpackI($f, $xs) {
    $p = ""; $i = 0;
    while ($i < len($xs)) { $p = $p + fV($f, $xs[$i]); $i = $i + 1; }
    return $p;
}
def unpackF($f, $xs) {
    $p = ""; $i = 0;
    while ($i < len($xs)) { $p = $p + fF($f, $xs[$i]); $i = $i + 1; }
    return $p;
}

def rawF32($xs) { return nd_tobytes(nd_astype(nd($xs), "f32"), "f32le"); }
def rawF64($xs) { return nd_tobytes(nd_astype(nd($xs), "f64"), "f64le"); }
def rawI64($xs) { return nd_tobytes(nd_astype(nd($xs), "i64"), "i64le"); }
def rawU8($xs)  { return frombytes($xs); }

// Unknown fields of every wire type, to be injected into any message. The
// varint one is above 2^53 on purpose: skipping must not decode it.
def unknowns() {
    $u = tg(100, 0) + frombytes([255, 255, 255, 255, 255, 255, 255, 255, 255, 1]);
    $u = $u + fL(101, "an unknown length-delimited field");
    $u = $u + tg(102, 5) + b32(1.5);
    $u = $u + tg(103, 1) + b64(2.5);
    $u = $u + fV(70000, 7);
    return $u;
}

// TensorProto builders.  dims 1  data_type 2  name 8  raw_data 9
def tRaw($name, $dims, $dt, $payload) {
    return packI(1, $dims) + fV(2, $dt) + fL(8, $name) + fL(9, $payload);
}
def T($s) { return onnx.tensor(wire.cursor($s)); }
def G($s) { return onnx.graph(wire.cursor($s), 1); }
def N($s) { return onnx.node(wire.cursor($s), 1); }
def A($s) { return onnx.attribute(wire.cursor($s), 1); }
def V($s) { return onnx.value_info(wire.cursor($s)); }

// ════════════════════════════════════════════════════════════════════════
print("── 1. TensorProto: raw_data ──");
// ════════════════════════════════════════════════════════════════════════

$w = T(tRaw("fc1.weight", [2, 3], 1, rawF32([1, 2, 3, 4, 5, 6])));
eq($w.name, "fc1.weight", "the tensor's name");
eq($w.dims, [2, 3], "dims, packed");
eq($w.data_type, 1, "data_type 1");
eq($w.type_name, "float32", "named float32 rather than 1");
eq($w.dtype, "f32", "and loaded AS f32, not widened to f64");
eq(nd_shape($w.data), [2, 3], "the array has the declared shape");
eq(nd_to_list(nd_flatten($w.data)), [1, 2, 3, 4, 5, 6], "every value intact");
eq(nd_nbytes($w.data), 24, "24 bytes resident for six float32, not 48");

// The field-order property. A conforming encoder may put raw_data first, and
// raw_data cannot be interpreted without data_type and dims -- so the decode
// happens after the message loop.
$rev = fL(9, rawF32([7, 8])) + fL(8, "backwards") + fV(2, 1) + packI(1, [2]);
$wr = T($rev);
eq($wr.name, "backwards", "a message in reverse field order: the name");
eq(nd_to_list($wr.data), [7, 8], "...and the payload decodes anyway");

// dims unpacked -- legal, and what a non-packing encoder emits.
$up = unpackI(1, [2, 3]) + fV(2, 1) + fL(9, rawF32([1, 2, 3, 4, 5, 6]));
eq(T($up).dims, [2, 3], "dims arriving unpacked, one tag each");

// A packed field split across two occurrences of its tag concatenates.
$split = packI(1, [2]) + packI(1, [3]) + fV(2, 1) + fL(9, rawF32([1, 2, 3, 4, 5, 6]));
eq(T($split).dims, [2, 3], "a packed field split across two tags concatenates");

// A scalar: no dims at all.
$sc = fV(2, 1) + fL(9, rawF32([3.5]));
$scT = T($sc);
eq(nd_shape($scT.data), [], "no dims is a 0-d array, not a 1-element one");
eq(nd_to_list(nd_reshape($scT.data, [1])), [3.5], "with its value");

// ════════════════════════════════════════════════════════════════════════
print("── 2. TensorProto: every other data_type ──");
// ════════════════════════════════════════════════════════════════════════

eq(T(tRaw("d", [2], 11, rawF64([1.25, 2.5]))).dtype, "f64", "DOUBLE loads as f64");
eq(nd_to_list(T(tRaw("d", [2], 11, rawF64([1.25, 2.5]))).data), [1.25, 2.5], "...with its values");

$u8 = T(tRaw("px", [4], 2, rawU8([0, 127, 128, 255])));
eq($u8.dtype, "i64", "UINT8 widens to i64, which is lossless");
eq(nd_to_list($u8.data), [0, 127, 128, 255], "...and 255 is 255, not -1");

$i8 = T(tRaw("s8", [3], 3, rawU8([0, 127, 255])));
eq(nd_to_list($i8.data), [0, 127, -1], "INT8 is signed: 0xFF is -1");

$i32 = T(tRaw("i", [2], 6, nd_tobytes(nd([-5, 70000]), "i32le")));
eq(nd_to_list($i32.data), [-5, 70000], "INT32, including a negative");

$i64 = T(tRaw("l", [2], 7, rawI64([-1, 4294967296])));
eq(nd_to_list($i64.data), [-1, 4294967296], "INT64 past 2^32, and -1");

$bl = T(tRaw("b", [3], 9, rawU8([1, 0, 1])));
eq($bl.dtype, "i64", "BOOL is i64 of 0 and 1");
eq(nd_to_list($bl.data), [1, 0, 1], "...with its values");

$u16 = T(tRaw("h", [2], 4, frombytes([255, 255, 0, 1])));
eq(nd_to_list($u16.data), [65535, 256], "UINT16 little-endian");

// ════════════════════════════════════════════════════════════════════════
print("── 3. TensorProto: the typed arrays, which PyTorch never writes ──");
// ════════════════════════════════════════════════════════════════════════
// onnx.helper.make_tensor(raw=False) and the TensorFlow converter write
// these. Supporting only raw_data passes every fixture generated from
// PyTorch and fails on half of what users bring.

$fd = T(packI(1, [2, 2]) + fV(2, 1) + fL(8, "fd") + packF(4, [1, 2, 3, 4]));
eq($fd.dtype, "f32", "float_data, packed: f32");
eq(nd_shape($fd.data), [2, 2], "...reshaped to dims");
eq(nd_to_list(nd_flatten($fd.data)), [1, 2, 3, 4], "...with its values");

$fu = T(packI(1, [3]) + fV(2, 1) + unpackF(4, [1.5, 2.5, 3.5]));
eq(nd_to_list($fu.data), [1.5, 2.5, 3.5], "float_data UNPACKED reads the same");

$fs = T(packI(1, [4]) + fV(2, 1) + packF(4, [1, 2]) + packF(4, [3, 4]));
eq(nd_to_list($fs.data), [1, 2, 3, 4], "float_data split across two packed tags");

$fm = T(packI(1, [3]) + fV(2, 1) + packF(4, [1, 2]) + fF(4, 3));
eq(nd_to_list($fm.data), [1, 2, 3], "a packed region followed by a scalar element");

$dd = T(packI(1, [2]) + fV(2, 11) + packD(10, [1.25, 2.5]));
eq($dd.dtype, "f64", "double_data: f64");
eq(nd_to_list($dd.data), [1.25, 2.5], "...with its values");

$i64d = T(packI(1, [3]) + fV(2, 7) + packI(7, [-1, 0, 4294967297]));
eq(nd_to_list($i64d.data), [-1, 0, 4294967297], "int64_data, packed, negative and > 2^32");

$i64u = T(packI(1, [2]) + fV(2, 7) + unpackI(7, [5, -5]));
eq(nd_to_list($i64u.data), [5, -5], "int64_data unpacked");

$i32d = T(packI(1, [2]) + fV(2, 6) + packI(5, [7, -7]));
eq(nd_to_list($i32d.data), [7, -7], "int32_data, ONNX's box for the narrow types");

$u64d = T(packI(1, [2]) + fV(2, 13) + packI(11, [1, 2]));
eq(nd_to_list($u64d.data), [1, 2], "uint64_data");

$sd = T(packI(1, [2]) + fV(2, 8) + fL(6, "alpha") + fL(6, "beta"));
eq($sd.dtype, "string", "string_data is a list of byte strings, not an array");
eq($sd.data, ["alpha", "beta"], "...with its values");

// A zero-element tensor is legal and is not an error.
$z = T(packI(1, [0]) + fV(2, 1) + fL(8, "empty"));
eq(nd_size($z.data), 0, "a zero-element tensor with no payload is legal");
eq($z.dtype, "f32", "...and keeps its declared dtype");

// ════════════════════════════════════════════════════════════════════════
print("── 4. TensorProto: the refusals ──");
// ════════════════════════════════════════════════════════════════════════

raises_with(def() { T(tRaw("half", [2], 10, frombytes([0, 60, 0, 64]))); },
            "float16", "float16 refuses BY NAME rather than widening");
raises_with(def() { T(tRaw("half", [2], 10, frombytes([0, 60, 0, 64]))); },
            "float32", "...and says what to do about it");
raises_with(def() { T(tRaw("bf", [2], 16, frombytes([0, 60, 0, 64]))); },
            "bfloat16", "bfloat16 likewise");
raises_with(def() { T(tRaw("cx", [2], 14, rawF32([1, 2, 3, 4]))); },
            "complex64", "complex64 refuses by name");
raises_with(def() { T(tRaw("f8", [2], 17, rawU8([0, 1]))); },
            "float8e4m3fn", "a float8 type refuses by name");
raises_with(def() { T(tRaw("nope", [2], 99, rawU8([0, 1]))); },
            "not in the ONNX enum", "a data_type outside the enum is named as such");

// External data must not become zeros, and the message must name the file.
$ext = packI(1, [2, 3]) + fV(2, 1) + fL(8, "big.weight")
     + fL(13, fL(1, "location") + fL(2, "model.onnx.data"))
     + fV(14, 1);
raises_with(def() { T($ext); }, "model.onnx.data",
            "external data refuses and NAMES THE FILE");
raises_with(def() { T($ext); }, "load_external_data",
            "...and says how to fix it");

raises_with(def() { T(packI(1, [2]) + fV(2, 1) + fL(3, fV(1, 0) + fV(2, 1))
                      + fL(9, rawF32([1, 2]))); },
            "segment", "a segmented tensor refuses");

raises_with(def() { T(packI(1, [2]) + fV(2, 1) + fL(9, rawF32([1, 2]))
                      + packF(4, [1, 2])); },
            "storage fields at once", "raw_data AND float_data is a corrupt file");

raises_with(def() { T(tRaw("short", [2, 3], 1, rawF32([1, 2]))); },
            "raw_data holds", "dims that disagree with raw_data's length");

raises_with(def() { T(packI(1, [2]) + fL(9, rawF32([1, 2]))); },
            "no data_type", "a tensor with no data_type");

raises_with(def() { T(packI(1, [-1]) + fV(2, 1) + fL(9, rawF32([1]))); },
            "negative extent", "a negative dim in a TENSOR (a ValueInfo may have one)");

raises_with(def() { T(packI(1, [2, 2]) + fV(2, 1) + fL(8, "nodata")); },
            "carries no data at all", "dims promising elements with no payload");

raises_with(def() { T(packI(1, [3]) + fV(2, 1) + packI(7, [1, 2, 3])); },
            "int64_data", "float32 data_type with int64_data in it");

raises_with(def() { T(packI(1, [2]) + fV(2, 1) + fL(4, "abc")); },
            "whole number of 4-byte elements",
            "a packed float region that is not a multiple of four bytes");

// ════════════════════════════════════════════════════════════════════════
print("── 5. AttributeProto: presence decides, not field 20 ──");
// ════════════════════════════════════════════════════════════════════════
// name 1  f 2  i 3  s 4  t 5  g 6  floats 7  ints 8  strings 9  tensors 10
// graphs 11  doc_string 13  type 20

$af = A(fL(1, "alpha") + fF(2, 0.25) + fV(20, 1));
eq($af.name, "alpha", "an attribute's name");
eq($af.kind, "f", "a float attribute");
eq($af.value, 0.25, "...its value");
eq($af.type, 1, "...and the declared type, kept for diagnostics");

$ai = A(fL(1, "axis") + fV(3, -1) + fV(20, 2));
eq($ai.kind, "i", "an int attribute");
eq($ai.value, -1, "a NEGATIVE int attribute, which axis= usually is");

eq(A(fL(1, "mode") + fL(4, "constant") + fV(20, 3)).value, "constant",
   "a string attribute");

// Field 20 absent. Exporters have shipped files like this, and a reader that
// switches on `type` returns nothing for them.
$noType = A(fL(1, "alpha") + fF(2, 0.5));
eq($noType.kind, "f", "an attribute with NO type field still reads");
eq($noType.value, 0.5, "...and keeps its value");
eq($noType.type, 0, "...with type reported as 0, so a caller can tell");

$ints = A(fL(1, "pads") + packI(8, [0, 1, 2, 3]) + fV(20, 7));
eq($ints.kind, "ints", "an ints attribute");
eq($ints.value, [0, 1, 2, 3], "...as a list, which is what pads= is used as");
eq(A(fL(1, "pads") + unpackI(8, [0, 1])).value, [0, 1], "ints unpacked");

$floats = A(fL(1, "scales") + packF(7, [1, 2.5]) + fV(20, 6));
eq($floats.kind, "floats", "a floats attribute");
eq($floats.value, [1, 2.5], "...as a list");

$strs = A(fL(1, "names") + fL(9, "a") + fL(9, "b") + fV(20, 8));
eq($strs.value, ["a", "b"], "a strings attribute");

$at = A(fL(1, "value") + fL(5, tRaw("c", [2], 1, rawF32([3, 4]))) + fV(20, 4));
eq($at.kind, "t", "a tensor attribute, which is how Constant carries its value");
eq(nd_to_list($at.value.data), [3, 4], "...and the tensor parsed");

$ats = A(fL(1, "vals") + fL(10, tRaw("c1", [1], 1, rawF32([1])))
                       + fL(10, tRaw("c2", [1], 1, rawF32([2]))));
eq($ats.kind, "tensors", "a repeated tensor attribute");
eq(len($ats.value), 2, "...with both of them");

$none = A(fL(1, "unset") + fV(20, 1));
eq($none.kind, "none", "a declared type with no value is 'none', not an error");
eq($none.type, 1, "...and the declared type survives");

raises_with(def() { A(fL(1, "both") + fF(2, 1) + fV(3, 2)); },
            "exactly one value", "two value fields in one attribute raise");
raises_with(def() { A(fL(1, "lying") + fF(2, 1) + fV(20, 2)); },
            "declares type", "a declared type that contradicts the value raises");

// Unknown fields inside an attribute.
$aUnk = A(fL(1, "alpha") + unknowns() + fF(2, 0.25) + fV(20, 1));
eq($aUnk.value, 0.25, "unknown fields INSIDE an attribute are skipped");

// ════════════════════════════════════════════════════════════════════════
print("── 6. NodeProto ──");
// ════════════════════════════════════════════════════════════════════════
// input 1  output 2  name 3  op_type 4  attribute 5  doc_string 6  domain 7

$nb = fL(1, "X") + fL(1, "W") + fL(1, "B") + fL(2, "Y") + fL(3, "fc1")
    + fL(4, "Gemm") + fL(5, fL(1, "alpha") + fF(2, 1) + fV(20, 1))
    + fL(5, fL(1, "transB") + fV(3, 1) + fV(20, 2));
$n = N($nb);
eq($n.op_type, "Gemm", "op_type");
eq($n.name, "fc1", "the node's name");
eq($n.input, ["X", "W", "B"], "inputs IN ORDER, which is how operands are bound");
eq($n.output, ["Y"], "outputs");
eq($n.domain, "", "the default domain is the empty string");
eq($n.attribute_order, ["alpha", "transB"], "attributes keep their file order too");
eq($n.attribute["transB"].value, 1, "and are reachable by name");
eq($n.attribute["nosuch"], null, "a missing attribute is null, not an error");

// An optional input is an EMPTY NAME, not an absent entry -- Conv without a
// bias is ["X", "W", ""], and dropping it shifts every later operand.
$opt = N(fL(1, "X") + fL(1, "W") + fL(1, "") + fL(4, "Conv"));
eq($opt.input, ["X", "W", ""], "an omitted optional input keeps its empty slot");
eq(len($opt.input), 3, "...so the operand positions do not shift");

eq(N(fL(4, "Gelu") + fL(7, "com.microsoft")).domain, "com.microsoft",
   "a custom domain");

raises_with(def() { N(fL(4, "Gemm") + fL(5, fL(1, "a") + fV(3, 1))
                                    + fL(5, fL(1, "a") + fV(3, 2))); },
            "two attributes", "two attributes of the same name raise");

$nUnk = N(unknowns() + $nb);
eq($nUnk.op_type, "Gemm", "unknown fields inside a node are skipped");
eq($nUnk.input, ["X", "W", "B"], "...leaving the inputs untouched");

// ════════════════════════════════════════════════════════════════════════
print("── 7. ValueInfoProto and shapes ──");
// ════════════════════════════════════════════════════════════════════════
// ValueInfo: name 1 type 2    Type: tensor_type 1    Tensor: elem_type 1 shape 2
// Shape: dim 1                Dimension: dim_value 1 dim_param 2

def dimV($n) { return fL(1, fV(1, $n)); }
def dimP($s) { return fL(1, fL(2, $s)); }
def vinfo($name, $elem, $dimsBytes) {
    return fL(1, $name) + fL(2, fL(1, fV(1, $elem) + fL(2, $dimsBytes)));
}

$vi = V(vinfo("X", 1, dimV(1) + dimV(3) + dimV(224) + dimV(224)));
eq($vi.name, "X", "a value_info's name");
eq($vi.kind, "tensor", "its type kind");
eq($vi.elem_type, 1, "its element type");
eq($vi.type_name, "float32", "named");
eq($vi.shape, [1, 3, 224, 224], "a fully numeric shape");

// A symbolic dimension keeps its NAME. Collapsing it to -1 throws away the
// one piece of information that makes a downstream shape error readable.
$dyn = V(vinfo("X", 1, dimP("batch_size") + dimV(3) + dimV(224) + dimV(224)));
eq($dyn.shape[0], "batch_size", "a symbolic dim keeps its parameter name");
eq($dyn.shape[1], 3, "...and the numeric dims stay numeric");

$unkDim = V(vinfo("X", 1, fL(1, "") + dimV(3)));
eq($unkDim.shape[0], null, "a dimension with neither value nor param is null");

$noShape = V(fL(1, "Y") + fL(2, fL(1, fV(1, 1))));
eq($noShape.shape, null, "a tensor type with no shape at all is null, not []");
eq($noShape.kind, "tensor", "...but still a tensor");

// A non-tensor type is RECORDED, not refused: a model with a sequence output
// is still worth loading in order to see what it is.
$seq = V(fL(1, "S") + fL(2, fL(4, fL(1, fL(1, fV(1, 1))))));
eq($seq.kind, "sequence", "a sequence type is recorded rather than refused");
eq($seq.shape, null, "...with no shape");

eq(V(fL(1, "M") + fL(2, fL(5, fV(1, 7)))).kind, "map", "a map type likewise");
eq(V(fL(1, "O") + fL(2, fL(9, fL(1, fL(1, fV(1, 1)))))).kind, "optional",
   "an optional type likewise");

// ════════════════════════════════════════════════════════════════════════
print("── 8. GraphProto, and the initializer partition ──");
// ════════════════════════════════════════════════════════════════════════
// node 1  name 2  initializer 5  doc_string 10  input 11  output 12
// value_info 13  sparse_initializer 15

$gb = fL(2, "mlp")
    + fL(1, fL(1, "X") + fL(1, "W") + fL(2, "H") + fL(3, "fc1") + fL(4, "Gemm"))
    + fL(1, fL(1, "H") + fL(2, "Y") + fL(3, "act") + fL(4, "Relu"))
    + fL(5, tRaw("W", [2, 2], 1, rawF32([1, 2, 3, 4])))
    + fL(11, vinfo("X", 1, dimV(1) + dimV(2)))
    + fL(12, vinfo("Y", 1, dimV(1) + dimV(2)))
    + fL(13, vinfo("H", 1, dimV(1) + dimV(2)));
$g = G($gb);
eq($g.name, "mlp", "the graph's name");
eq(len($g.node), 2, "two nodes");
eq($g.node[0].op_type, "Gemm", "in file order: Gemm first");
eq($g.node[1].op_type, "Relu", "...then Relu");
eq($g.initializer_order, ["W"], "the initializer's name");
eq(nd_to_list(nd_flatten($g.initializer["W"].data)), [1, 2, 3, 4],
   "an initializer is reachable BY NAME, which is how a node's input finds it");
eq(len($g.input), 1, "one real input");
eq($g.input[0].name, "X", "...X");
eq(len($g.value_info), 1, "one value_info");
eq($g.output[0].name, "Y", "the output");

// IR version 3 and earlier REQUIRED an initializer to also appear in
// graph.input. Reporting that verbatim tells the caller to feed it the
// weights.
$old = fL(2, "ir3")
     + fL(5, tRaw("W", [2], 1, rawF32([1, 2])))
     + fL(11, vinfo("X", 1, dimV(2)))
     + fL(11, vinfo("W", 1, dimV(2)));
$og = G($old);
eq(len($og.input_all), 2, "input_all is the file verbatim: X and W");
eq(len($og.input), 1, "input is what you must FEED: the initializer is removed");
eq($og.input[0].name, "X", "...X alone");
eq($og.input_all[1].name, "W", "...and W is still visible in input_all");

raises_with(def() { G(fL(5, tRaw("W", [1], 1, rawF32([1])))
                    + fL(5, tRaw("W", [1], 1, rawF32([2])))); },
            "two initializers are named", "a DUPLICATE initializer name raises");
raises_with(def() { G(fL(5, packI(1, [1]) + fV(2, 1) + fL(9, rawF32([1])))); },
            "no name", "an unnamed initializer raises: nothing could refer to it");
raises_with(def() { G(fL(15, fL(1, tRaw("s", [1], 1, rawF32([1]))))); },
            "sparse_initializer", "a sparse initializer refuses rather than dropping weights");

$gUnk = G(unknowns() + $gb);
eq(len($gUnk.node), 2, "unknown fields inside a graph are skipped");
eq($gUnk.initializer_order, ["W"], "...and the initializers survive");

// ════════════════════════════════════════════════════════════════════════
print("── 9. Subgraphs recurse, with a cap ──");
// ════════════════════════════════════════════════════════════════════════

$body = fL(2, "then_branch") + fL(1, fL(1, "a") + fL(2, "b") + fL(4, "Identity"));
$ifNode = fL(4, "If") + fL(1, "cond") + fL(2, "out")
        + fL(5, fL(1, "then_branch") + fL(6, $body) + fV(20, 5));
$gIf = G(fL(1, $ifNode));
eq($gIf.node[0].op_type, "If", "an If node");
eq($gIf.node[0].attribute["then_branch"].kind, "g", "...carries a GRAPH attribute");
eq($gIf.node[0].attribute["then_branch"].value.name, "then_branch", "...which parsed");
eq($gIf.node[0].attribute["then_branch"].value.node[0].op_type, "Identity",
   "...down to the node inside it");

// Recursion over a file is recursion over attacker-supplied input, so it is
// bounded. 40 levels is past the cap; no real model nests past three.
$deep = fL(1, fL(4, "Identity"));
$d = 0;
while ($d < 40) {
    $deep = fL(1, fL(4, "Loop") + fL(5, fL(1, "body") + fL(6, $deep)));
    $d = $d + 1;
}
raises_with(def() { G($deep); }, "nested more than",
            "40 nested subgraphs raise instead of exhausting the C++ stack");

// ════════════════════════════════════════════════════════════════════════
print("── 10. ModelProto ──");
// ════════════════════════════════════════════════════════════════════════
// ir_version 1  producer_name 2  producer_version 3  domain 4
// model_version 5  doc_string 6  graph 7  opset_import 8  metadata_props 14

$mb = fV(1, 8) + fL(2, "bantu-test") + fL(3, "0.1.0")
    + fL(8, fL(1, "") + fV(2, 17))
    + fL(8, fL(1, "com.microsoft") + fV(2, 1))
    + fL(14, fL(1, "author") + fL(2, "nobody"))
    + fL(7, $gb);
$m = onnx.model($mb);
eq($m.ir_version, 8, "ir_version");
eq($m.producer_name, "bantu-test", "producer_name");
eq($m.producer_version, "0.1.0", "producer_version");
eq($m.opset[""], 17, "the default domain's opset version, by domain name");
eq($m.opset["com.microsoft"], 1, "a second domain's");
eq(len($m.opset_import), 2, "both imports kept in order as well");
eq($m.opset_import[0].version, 17, "...the first by position");
eq($m.metadata["author"], "nobody", "metadata_props");
eq($m.graph.name, "mlp", "the graph came through");
eq($m.graph.node[0].op_type, "Gemm", "...and its nodes");

raises_with(def() { onnx.model(fV(1, 8) + fL(2, "no graph here")); },
            "no GraphProto", "a ModelProto with no graph refuses by name");

$mUnk = onnx.model(unknowns() + $mb);
eq($mUnk.ir_version, 8, "unknown fields at the model level are skipped");
eq($mUnk.graph.node[1].op_type, "Relu", "...all the way down");

// ════════════════════════════════════════════════════════════════════════
print("── 11. It is not an ONNX file at all ──");
// ════════════════════════════════════════════════════════════════════════
// Protobuf has no magic number, so the wrong file usually PARSES: 0x50 is
// "field 10, varint", ModelProto has no field 10, it is skipped as unknown,
// and the user gets "no GraphProto" for a PyTorch checkpoint.

raises_with(def() { onnx.model(frombytes([80, 75, 3, 4]) + "junk"); },
            "ZIP archive", "a .pt checkpoint is named as a ZIP, not 'no GraphProto'");
raises_with(def() { onnx.model(frombytes([80, 75, 3, 4]) + "junk"); },
            "torch.onnx.export", "...and the message says what to run instead");
raises_with(def() { onnx.model("{\"ir_version\": 8}"); }, "JSON",
            "a JSON file is named as JSON");
raises_with(def() { onnx.model("<html>404</html>"); }, "XML",
            "an HTML error page saved as .onnx is named");
raises_with(def() { onnx.model(frombytes([137, 80, 78, 71])); }, "PNG",
            "a PNG is named");
raises_with(def() { onnx.model(""); }, "empty", "an empty file is named");

// ════════════════════════════════════════════════════════════════════════
print("── 12. load(), off a real file ──");
// ════════════════════════════════════════════════════════════════════════

$path = "/tmp/bonnx_schema_fixture.onnx";
writefile($path, $mb);
eq(len(readfile($path, "rb")), len($mb), "the fixture survived a binary round trip to disk");
$lm = onnx.load($path);
eq($lm.producer_name, "bantu-test", "load() off disk: the producer");
eq(nd_to_list(nd_flatten($lm.graph.initializer["W"].data)), [1, 2, 3, 4],
   "...and the weights, read through nd_frombytes out of the file's own bytes");
eq($lm.graph.initializer["W"].dtype, "f32", "...as f32");

// ════════════════════════════════════════════════════════════════════════
print("");
print("========================================");
print("  PASS: " + str($R.p) + "   FAIL: " + str($R.f));
print("========================================");
if ($R.f > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.f == 0) { print("  RESULT: ALL GREEN"); }
