// ════════════════════════════════════════════════════════════════════════
//  bonnx/schema.b — the ONNX schema subset, hand-written against wire.b.
//
//  Phase O2. `wire.b` knows the protobuf wire format and nothing about ONNX;
//  this module knows the field numbers and nothing about operators. The next
//  phase up (O3) knows operators and nothing about bytes.
//
//      include "./schema.b" as onnx;
//      $m = onnx.load("resnet18.onnx");
//      print($m.graph.node[0].op_type);
//      $w = $m.graph.initializer["conv1.weight"];     // an f32 ndarray
//
//  Decision [E9]/[O1]: no general protobuf package and no generated code.
//  ONNX's schema is fixed and five messages of it are what an importer needs.
//
//  ── WHAT A PARSED MODEL IS ───────────────────────────────────────────────
//
//  Plain dicts and lists. Dicts because they are REFERENCE values, so handing
//  a sub-message down costs a pointer, and because a dict prints -- a failing
//  test shows the parse instead of a handle.
//
//  Lists are VALUE values, which is a trap worth stating once: binding
//  `$nodes = $m.graph.node` copies the list. The elements are dict handles so
//  it is a refcount bump each and not a deep copy, but a graph executor should
//  index `$m.graph.node[$i]` rather than bind the list.
//
//      model  {ir_version, producer_name, producer_version, domain,
//              model_version, doc_string, metadata {k -> v},
//              opset {domain -> version}, opset_import [{domain, version}],
//              graph}
//
//      graph  {name, doc_string, node [...],
//              initializer {name -> tensor}, initializer_order [names],
//              input [value_info], input_all [value_info],
//              output [value_info], value_info [value_info]}
//
//      node   {name, op_type, domain, input [names], output [names],
//              attribute {name -> attr}, attribute_order [names], doc_string}
//
//      attr   {name, kind, value, type}
//
//      tensor {name, dims [...], data_type, type_name, dtype, data,
//              doc_string}
//
//      vinfo  {name, kind, elem_type, type_name, shape, doc_string}
//
//  ── THE FOUR THINGS THIS MODULE GETS RIGHT ON PURPOSE ────────────────────
//
//   1. UNKNOWN FIELDS ARE SKIPPED, never refused. Every message loop ends in
//      `wire.skip($c, $t.wire)`. ONNX gains fields with every opset and a
//      reader that raises on a field number it does not know breaks on next
//      year's exports.
//
//   2. FIELDS MAY ARRIVE IN ANY ORDER, so a tensor's payload is DECODED AFTER
//      the message loop, not inside it. `raw_data` cannot be interpreted
//      without `data_type` and `dims`, and protobuf does not promise they came
//      first. A reader that decodes in the loop works on every file this
//      project generates and fails on a conforming one.
//
//   3. PACKED IS A HINT. `[packed = true]` tells an ENCODER what to prefer; a
//      conforming encoder may emit the scalar form. Every repeated numeric
//      field here reads both, dispatched on the wire type, and a packed field
//      SPLIT ACROSS SEVERAL OCCURRENCES of its tag concatenates, which
//      protobuf also permits.
//
//   4. WHAT IT CANNOT REPRESENT, IT REFUSES BY NAME. A float16 model does not
//      silently widen to f32 -- that would change the bits the exporting
//      framework computed, which is the entire reason stage 1 added f32 ([D2])
//      -- and an external-data tensor does not silently become zeros.
//
//  ── WHAT IS NOT CHECKED HERE ─────────────────────────────────────────────
//
//  Whether `op_type` exists, whether shapes agree, whether an attribute is the
//  one an operator wants. That is O3/O6, which hold the operator table. This
//  module's contract is "these bytes became a model, or you were told exactly
//  why not". A loader that refuses an unknown op_type cannot load a model in
//  order to INSPECT which operators it needs -- the first thing anyone does
//  with an import that failed.
//
//  docs/bonnx-architecture.md §2.3 has the reasoning; DECISIONS [O8]-[O13].
// ════════════════════════════════════════════════════════════════════════

include "./wire.b" as wire;

// Recursion bound. `If`, `Loop` and `Scan` carry whole GraphProtos in their
// attributes, so graph parsing recurses -- and recursion over a file is
// recursion over attacker-supplied input. A file can nest a graph attribute
// as deep as it has bytes for, and an interpreted recursion deep enough to
// exhaust the C++ stack is a crash rather than an error. No real model nests
// past three.
$MAXDEPTH = 32;

def _fail($msg) { throw "bonnx.schema: " + $msg; }

// ════════════════════════════════════════════════════════════════════════
//  TensorProto.DataType
// ════════════════════════════════════════════════════════════════════════

// The names, for messages. Numbers alone ("unsupported data_type 10") make a
// user go and look up the enum; this module has the table anyway.
def type_name($dt) {
    if ($dt == 1)  { return "float32"; }
    if ($dt == 2)  { return "uint8"; }
    if ($dt == 3)  { return "int8"; }
    if ($dt == 4)  { return "uint16"; }
    if ($dt == 5)  { return "int16"; }
    if ($dt == 6)  { return "int32"; }
    if ($dt == 7)  { return "int64"; }
    if ($dt == 8)  { return "string"; }
    if ($dt == 9)  { return "bool"; }
    if ($dt == 10) { return "float16"; }
    if ($dt == 11) { return "float64"; }
    if ($dt == 12) { return "uint32"; }
    if ($dt == 13) { return "uint64"; }
    if ($dt == 14) { return "complex64"; }
    if ($dt == 15) { return "complex128"; }
    if ($dt == 16) { return "bfloat16"; }
    if ($dt == 17) { return "float8e4m3fn"; }
    if ($dt == 18) { return "float8e4m3fnuz"; }
    if ($dt == 19) { return "float8e5m2"; }
    if ($dt == 20) { return "float8e5m2fnuz"; }
    if ($dt == 21) { return "uint4"; }
    if ($dt == 22) { return "int4"; }
    if ($dt == 23) { return "float4e2m1"; }
    if ($dt == 0)  { return "undefined"; }
    return "data_type " + str($dt);
}

// How the bytes of raw_data are laid out, as an nd_frombytes element name.
// ONNX raw_data is fixed-width little-endian, always.
//
// The integer widths all land in numba's i64 and BOOL in i64 of 0 and 1,
// which is lossless. float16 is not lossless in any dtype numba has, so it
// refuses here rather than widening quietly -- see the header's point 4.
def elem_of($dt, $who) {
    if ($dt == 1)  { return "f32le"; }
    if ($dt == 2)  { return "u8"; }
    if ($dt == 3)  { return "i8"; }
    if ($dt == 4)  { return "u16le"; }
    if ($dt == 5)  { return "i16le"; }
    if ($dt == 6)  { return "i32le"; }
    if ($dt == 7)  { return "i64le"; }
    if ($dt == 9)  { return "u8"; }
    if ($dt == 11) { return "f64le"; }
    if ($dt == 12) { return "u32le"; }
    if ($dt == 13) { return "u64le"; }
    if ($dt == 10 || $dt == 16) {
        _fail($who + " is " + type_name($dt) + ", which numba has no dtype for. " +
              "Half precision would have to widen to float32 on the way in, and that " +
              "changes the bits the exporting framework computed. Convert the model " +
              "to float32 first (onnxconverter_common.float16.convert_float_to_float32, " +
              "or export without --fp16)");
    }
    if ($dt == 14 || $dt == 15) {
        _fail($who + " is " + type_name($dt) + "; bonnx has no complex arrays");
    }
    if ($dt >= 17 && $dt <= 23) {
        _fail($who + " is " + type_name($dt) + ", a sub-byte or float8 type that " +
              "cannot be read into a numba array element by element");
    }
    if ($dt == 8) {
        _fail($who + " is string, which is read from string_data and is not an array; " +
              "this is a bonnx bug if you see it");
    }
    _fail($who + " has data_type " + str($dt) + ", which is not in the ONNX enum");
}

def itemsize_of($dt, $who) {
    if ($dt == 1 || $dt == 6 || $dt == 12) { return 4; }
    if ($dt == 2 || $dt == 3 || $dt == 9)  { return 1; }
    if ($dt == 4 || $dt == 5)              { return 2; }
    if ($dt == 7 || $dt == 11 || $dt == 13) { return 8; }
    elem_of($dt, $who);                 // raises with the type's own name
    return 0;                           // unreachable
}

// ════════════════════════════════════════════════════════════════════════
//  Repeated numeric fields: packed, unpacked, or split across both
// ════════════════════════════════════════════════════════════════════════

// Returns the values of one occurrence of a repeated varint field as a list.
// Wire type 2 is the packed region; the scalar wire type is one element.
// Anything else is a file whose tag disagrees with the schema.
def _varints($c, $t, $who) {
    if ($t.wire == 2) {
        $r = wire.region($c);
        $out = [];
        while ($r.pos < $r.end) { append($out, wire.varint_i64($r)); }
        return $out;
    }
    if ($t.wire == 0) { return [wire.varint_i64($c)]; }
    _fail($who + " arrived with wire type " + str($t.wire) +
          ", and an integer field can only be 0 (one value) or 2 (packed)");
}

// The same for a fixed-width float field, returned as RAW BYTES so that a
// packed region, an unpacked element and several of either concatenate by
// string append and decode in ONE nd_frombytes call at the end. The byte
// layout of a packed fixed32 region and of an unpacked fixed32's value are
// identical, which is what makes this work.
def _fixed_bytes($c, $t, $width, $who) {
    if ($t.wire == 2) {
        $r = wire.region($c);
        $n = $r.end - $r.pos;
        if ($n - floor($n / $width) * $width != 0) {
            _fail($who + " is a packed region of " + str($n) + " bytes, which is not a " +
                  "whole number of " + str($width) + "-byte elements");
        }
        return substr($r.buf, $r.pos, $n);
    }
    if (($width == 4 && $t.wire == 5) || ($width == 8 && $t.wire == 1)) {
        return wire.take($c, $width);
    }
    _fail($who + " arrived with wire type " + str($t.wire) + ", which is neither its " +
          "packed form (2) nor its scalar form (" + str(5 - floor($width / 8) * 4) + ")");
}

// ════════════════════════════════════════════════════════════════════════
//  TensorProto
//
//    dims 1   data_type 2   segment 3      float_data 4    int32_data 5
//    string_data 6          int64_data 7   name 8          raw_data 9
//    double_data 10         uint64_data 11 doc_string 12
//    external_data 13       data_location 14
// ════════════════════════════════════════════════════════════════════════

// Every message loop below tests `$c.pos < $c.end` rather than calling
// wire.eof($c). The cursor's three fields are part of wire.b's documented
// contract for exactly this reason ([O7]): the call is ~5-11% of the walk when
// it happens once per field, and there is no encapsulation here to protect --
// the position is the thing this reader is made of.
def tensor($c) {
    $m = {"name": "", "dims": [], "data_type": 0, "type_name": "undefined",
          "dtype": null, "data": null, "doc_string": ""};

    // Deferred payloads. The message loop records WHERE the bytes are; the
    // decode happens after it, because data_type and dims may legally arrive
    // after raw_data and a reader that decodes in the loop is wrong on a
    // conforming file it has simply never been handed.
    $raw      = null;       // a cursor over raw_data
    $fbytes   = "";         // float_data, as wire bytes
    $dbytes   = "";         // double_data, likewise
    $ints32   = [];
    $ints64   = [];
    $uints64  = [];
    $strings  = [];
    $haveF = false; $haveD = false; $haveI32 = false; $haveI64 = false;
    $haveU64 = false; $haveStr = false;
    $location = 0;
    $external = {};
    $extOrder = [];
    $segment  = null;

    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) {
            extend($m.dims, _varints($c, $t, "TensorProto.dims"));
        } else if ($t.field == 2) {
            $m.data_type = wire.varint($c);
        } else if ($t.field == 8) {
            $m.name = wire.lenbytes($c);
        } else if ($t.field == 9) {
            $raw = wire.region($c);
        } else if ($t.field == 4) {
            $fbytes = $fbytes + _fixed_bytes($c, $t, 4, "TensorProto.float_data");
            $haveF = true;
        } else if ($t.field == 10) {
            $dbytes = $dbytes + _fixed_bytes($c, $t, 8, "TensorProto.double_data");
            $haveD = true;
        } else if ($t.field == 5) {
            extend($ints32, _varints($c, $t, "TensorProto.int32_data"));
            $haveI32 = true;
        } else if ($t.field == 7) {
            extend($ints64, _varints($c, $t, "TensorProto.int64_data"));
            $haveI64 = true;
        } else if ($t.field == 11) {
            extend($uints64, _varints($c, $t, "TensorProto.uint64_data"));
            $haveU64 = true;
        } else if ($t.field == 6) {
            append($strings, wire.lenbytes($c));
            $haveStr = true;
        } else if ($t.field == 12) {
            $m.doc_string = wire.lenbytes($c);
        } else if ($t.field == 14) {
            $location = wire.varint($c);
        } else if ($t.field == 13) {
            $e = _string_entry(wire.region($c));
            $external[$e.key] = $e.value;
            append($extOrder, $e.key);
        } else if ($t.field == 3) {
            $segment = wire.region($c);
        } else {
            wire.skip($c, $t.wire);
        }
    }

    $who = "tensor '" + $m.name + "'";
    $m.type_name = type_name($m.data_type);

    // ONNX puts no limit on rank; numba arrays hold 32 dimensions. Refusing
    // here, by name, is the difference between "tensor 'w' has rank 5000"
    // and nd_frombytes' own message, which names neither the tensor nor the
    // file it came from.
    if (len($m.dims) > 32) {
        _fail($who + " has rank " + str(len($m.dims)) +
              "; a numba array holds at most 32 dimensions");
    }

    // ── the refusals, before any decode ─────────────────────────────────
    if ($location == 1) {
        $file = $external["location"];
        if ($file == null) { $file = "(no 'location' key in external_data)"; }
        _fail($who + " keeps its bytes outside the model file, in '" + $file + "'. " +
              "Models above protobuf's 2 GB limit are stored this way. bonnx does not " +
              "follow external data; re-save the model with onnx.load(path, " +
              "load_external_data=True) followed by onnx.save(model, path, " +
              "save_as_external_data=False)");
    }
    if ($location != 0) {
        _fail($who + " has data_location " + str($location) + ", which is not DEFAULT(0) " +
              "or EXTERNAL(1)");
    }
    if ($segment != null) {
        _fail($who + " is a segment of a larger tensor (TensorProto.segment is set). " +
              "bonnx does not reassemble segmented tensors");
    }

    // Exactly one storage form. Two is a corrupt file, and picking one would
    // load a model whose weights are half right.
    $forms = 0;
    if ($raw != null) { $forms = $forms + 1; }
    if ($haveF)   { $forms = $forms + 1; }
    if ($haveD)   { $forms = $forms + 1; }
    if ($haveI32) { $forms = $forms + 1; }
    if ($haveI64) { $forms = $forms + 1; }
    if ($haveU64) { $forms = $forms + 1; }
    if ($haveStr) { $forms = $forms + 1; }
    if ($forms > 1) {
        _fail($who + " carries its data in " + str($forms) + " storage fields at once " +
              "(raw_data and the typed arrays are alternatives, not layers)");
    }

    // ── string tensors are not arrays ───────────────────────────────────
    if ($m.data_type == 8 || $haveStr) {
        if ($m.data_type != 8 && $haveStr) {
            _fail($who + " has string_data but data_type " + $m.type_name);
        }
        $m.dtype = "string";
        $m.data = $strings;
        _check_count($who, $m.dims, len($strings), "string_data");
        return $m;
    }

    if ($m.data_type == 0) {
        _fail($who + " has no data_type. Every TensorProto must set field 2");
    }

    // ── raw_data: ONE call, whatever the size ───────────────────────────
    if ($raw != null) {
        $elem = elem_of($m.data_type, $who);
        $isz  = itemsize_of($m.data_type, $who);
        $nb   = $raw.end - $raw.pos;
        $want = _elem_count($m.dims) * $isz;
        if ($nb != $want) {
            _fail($who + " says dims " + str($m.dims) + " of " + $m.type_name +
                  " (" + str($want) + " bytes) but raw_data holds " + str($nb));
        }
        $m.data = wire.array($raw, $elem, $m.dims);
        $m.dtype = nd_dtype($m.data);
        return $m;
    }

    // ── the typed arrays ────────────────────────────────────────────────
    if ($haveF) {
        _require_type($who, $m.data_type, [1], "float_data");
        $m.data = _reshape(nd_frombytes($fbytes, "f32le", null), $m.dims, $who, "float_data");
    } else if ($haveD) {
        _require_type($who, $m.data_type, [11], "double_data");
        $m.data = _reshape(nd_frombytes($dbytes, "f64le", null), $m.dims, $who, "double_data");
    } else if ($haveI32) {
        // int32_data is ONNX's box for every narrow integer type, and for
        // float16's bits -- which elem_of refuses above, by name.
        _require_type($who, $m.data_type, [6, 2, 3, 4, 5, 9, 10], "int32_data");
        $m.data = _reshape(_ndints($ints32), $m.dims, $who, "int32_data");
    } else if ($haveI64) {
        _require_type($who, $m.data_type, [7], "int64_data");
        $m.data = _reshape(_ndints($ints64), $m.dims, $who, "int64_data");
    } else if ($haveU64) {
        _require_type($who, $m.data_type, [13, 12], "uint64_data");
        $m.data = _reshape(_ndints($uints64), $m.dims, $who, "uint64_data");
    } else {
        // No payload at all. Legal: a zero-element tensor, and an output
        // ValueInfo's type carries no data either. An EMPTY tensor is not an
        // error, but a tensor whose dims promise elements it does not have is.
        if (_elem_count($m.dims) != 0) {
            _fail($who + " declares dims " + str($m.dims) + " but carries no data at all " +
                  "(no raw_data and no typed array)");
        }
        $m.data = nd_zeros($m.dims, _dtype_for($m.data_type, $who));
    }
    $m.dtype = nd_dtype($m.data);
    return $m;
}

// The dtype an empty tensor of this ONNX type gets. Only f32/f64 differ from
// the integer default, and elem_of has already refused anything numba cannot
// hold by the time this is reached.
def _dtype_for($dt, $who) {
    elem_of($dt, $who);
    if ($dt == 1)  { return "f32"; }
    if ($dt == 11) { return "f64"; }
    return "i64";
}

// nd() of a list of integers gives i64, which is what every ONNX integer type
// widens to. An EMPTY list has no element to infer from, so it is spelled out
// -- a packed region of zero bytes is a legal encoding of a zero-element
// repeated field, and it arrives from onnx.helper for a shape of [0].
def _ndints($xs) {
    if (len($xs) == 0) { return nd_zeros([0], "i64"); }
    return nd($xs);
}

def _elem_count($dims) {
    $n = 1;
    $i = 0;
    while ($i < len($dims)) {
        if ($dims[$i] < 0) {
            _fail("a tensor's dims contain a negative extent " + str($dims[$i]) +
                  "; only a ValueInfo's shape may be unknown");
        }
        $n = $n * $dims[$i];
        $i = $i + 1;
    }
    return $n;
}

def _check_count($who, $dims, $got, $field) {
    $want = _elem_count($dims);
    if ($want != $got) {
        _fail($who + " says dims " + str($dims) + " (" + str($want) + " elements) but " +
              $field + " holds " + str($got));
    }
}

def _require_type($who, $dt, $allowed, $field) {
    $i = 0;
    while ($i < len($allowed)) {
        if ($dt == $allowed[$i]) { return true; }
        $i = $i + 1;
    }
    // elem_of first, so that float16-in-int32_data reports the float16
    // message rather than this one -- it is the more useful of the two.
    elem_of($dt, $who);
    _fail($who + " stores its data in " + $field + " but has data_type " + type_name($dt) +
          ", which ONNX does not put there");
}

def _reshape($arr, $dims, $who, $field) {
    _check_count($who, $dims, nd_size($arr), $field);
    if (len($dims) == 0) { return nd_reshape($arr, []); }
    return nd_reshape($arr, $dims);
}

// ════════════════════════════════════════════════════════════════════════
//  StringStringEntryProto:  key 1   value 2
// ════════════════════════════════════════════════════════════════════════

def _string_entry($c) {
    $e = {"key": "", "value": ""};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if      ($t.field == 1) { $e.key = wire.lenbytes($c); }
        else if ($t.field == 2) { $e.value = wire.lenbytes($c); }
        else                    { wire.skip($c, $t.wire); }
    }
    return $e;
}

// ════════════════════════════════════════════════════════════════════════
//  TensorShapeProto / TypeProto / ValueInfoProto
//
//    Dimension        dim_value 1 (int64)   dim_param 2 (string)
//    TensorShapeProto dim 1
//    TypeProto.Tensor elem_type 1           shape 2
//    TypeProto        tensor_type 1  sequence_type 4  map_type 5
//                     sparse_tensor_type 8  optional_type 9
//    ValueInfoProto   name 1  type 2  doc_string 3
// ════════════════════════════════════════════════════════════════════════

// A shape entry is a NUMBER when the file gives an extent, the PARAMETER NAME
// when the dimension is symbolic ("batch_size"), and null when the file gives
// neither. Collapsing the symbolic case to -1 or 0 throws away the one piece
// of information that makes a downstream shape error readable.
def _dimension($c) {
    $v = null;
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if      ($t.field == 1) { $v = wire.varint_i64($c); }
        else if ($t.field == 2) { $v = wire.lenbytes($c); }
        else                    { wire.skip($c, $t.wire); }
    }
    return $v;
}

def _shape($c) {
    $dims = [];
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) { append($dims, _dimension(wire.region($c))); }
        else               { wire.skip($c, $t.wire); }
    }
    return $dims;
}

def _tensor_type($c) {
    $r = {"elem_type": 0, "shape": null};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if      ($t.field == 1) { $r.elem_type = wire.varint($c); }
        else if ($t.field == 2) { $r.shape = _shape(wire.region($c)); }
        else                    { wire.skip($c, $t.wire); }
    }
    return $r;
}

// A non-tensor type is RECORDED, not refused. O2's contract is the bytes; a
// model with a sequence output is still a model worth loading in order to see
// what it is, and O6 is where running it fails by name.
def _type($c) {
    $r = {"kind": "undefined", "elem_type": 0, "shape": null};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) {
            $tt = _tensor_type(wire.region($c));
            $r.kind = "tensor";
            $r.elem_type = $tt.elem_type;
            $r.shape = $tt.shape;
        } else if ($t.field == 4) {
            $r.kind = "sequence";
            wire.skip($c, $t.wire);
        } else if ($t.field == 5) {
            $r.kind = "map";
            wire.skip($c, $t.wire);
        } else if ($t.field == 8) {
            $r.kind = "sparse_tensor";
            wire.skip($c, $t.wire);
        } else if ($t.field == 9) {
            $r.kind = "optional";
            wire.skip($c, $t.wire);
        } else {
            wire.skip($c, $t.wire);
        }
    }
    return $r;
}

def value_info($c) {
    $v = {"name": "", "kind": "undefined", "elem_type": 0,
          "type_name": "undefined", "shape": null, "doc_string": ""};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) {
            $v.name = wire.lenbytes($c);
        } else if ($t.field == 2) {
            $ty = _type(wire.region($c));
            $v.kind = $ty.kind;
            $v.elem_type = $ty.elem_type;
            $v.shape = $ty.shape;
        } else if ($t.field == 3) {
            $v.doc_string = wire.lenbytes($c);
        } else {
            wire.skip($c, $t.wire);
        }
    }
    $v.type_name = type_name($v.elem_type);
    return $v;
}

// ════════════════════════════════════════════════════════════════════════
//  AttributeProto
//
//    name 1   f 2    i 3     s 4      t 5      g 6
//    floats 7 ints 8 strings 9 tensors 10 graphs 11
//    doc_string 13   tp 14   type_protos 15   type 20
//
//  `type` (field 20) is ADVISORY. Exporters have shipped files that leave it
//  unset, and 0 is also what a reader sees for a field it skipped, so a reader
//  that switches on it returns an empty attribute for those files instead of
//  an error. PRESENCE DECIDES; the declared type is kept for diagnostics and
//  cross-checked only when both are there.
// ════════════════════════════════════════════════════════════════════════

$ATTR_KIND_OF_TYPE = {"1": "f", "2": "i", "3": "s", "4": "t", "5": "g",
                      "6": "floats", "7": "ints", "8": "strings",
                      "9": "tensors", "10": "graphs"};

def attribute($c, $depth) {
    $a = {"name": "", "kind": null, "value": null, "type": 0, "doc_string": ""};
    $fbytes = ""; $haveFloats = false;
    $ints = [];   $haveInts = false;
    $strs = [];   $haveStrs = false;
    $tens = [];   $haveTens = false;
    $graphs = []; $haveGraphs = false;

    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) {
            $a.name = wire.lenbytes($c);
        } else if ($t.field == 20) {
            $a.type = wire.varint($c);
        } else if ($t.field == 2) {
            _one($a, "f", wire.f32($c));
        } else if ($t.field == 3) {
            _one($a, "i", wire.varint_i64($c));
        } else if ($t.field == 4) {
            _one($a, "s", wire.lenbytes($c));
        } else if ($t.field == 5) {
            _one($a, "t", tensor(wire.region($c)));
        } else if ($t.field == 6) {
            _one($a, "g", graph(wire.region($c), $depth + 1));
        } else if ($t.field == 7) {
            $fbytes = $fbytes + _fixed_bytes($c, $t, 4, "AttributeProto.floats");
            $haveFloats = true;
        } else if ($t.field == 8) {
            extend($ints, _varints($c, $t, "AttributeProto.ints"));
            $haveInts = true;
        } else if ($t.field == 9) {
            append($strs, wire.lenbytes($c));
            $haveStrs = true;
        } else if ($t.field == 10) {
            append($tens, tensor(wire.region($c)));
            $haveTens = true;
        } else if ($t.field == 11) {
            append($graphs, graph(wire.region($c), $depth + 1));
            $haveGraphs = true;
        } else if ($t.field == 13) {
            $a.doc_string = wire.lenbytes($c);
        } else {
            wire.skip($c, $t.wire);
        }
    }

    // The repeated kinds settle after the loop, for the same reason tensors
    // do: a split packed field is several occurrences of one tag.
    if ($haveFloats) { _one($a, "floats",  nd_to_list(nd_frombytes($fbytes, "f32le", null))); }
    if ($haveInts)   { _one($a, "ints",    $ints); }
    if ($haveStrs)   { _one($a, "strings", $strs); }
    if ($haveTens)   { _one($a, "tensors", $tens); }
    if ($haveGraphs) { _one($a, "graphs",  $graphs); }

    if ($a.kind == null) {
        // An attribute with a declared type and no value is how ONNX writes a
        // function's unset parameter. Empty rather than an error, with the
        // declared type preserved so a caller can tell which it was.
        $a.kind = "none";
    } else if ($a.type != 0) {
        $expect = $ATTR_KIND_OF_TYPE[str($a.type)];
        if ($expect != null && $expect != $a.kind) {
            _fail("attribute '" + $a.name + "' declares type " + str($a.type) +
                  " (" + $expect + ") but carries a " + $a.kind);
        }
    }
    return $a;
}

// One value field per attribute. Two is a corrupt file -- AttributeProto's
// value fields are separate optional fields rather than a oneof, so protobuf
// itself does not catch this, and choosing one would silently give an
// operator the wrong argument.
def _one($a, $kind, $value) {
    if ($a.kind != null) {
        _fail("attribute '" + $a.name + "' carries both a " + $a.kind + " and a " +
              $kind + "; an AttributeProto holds exactly one value");
    }
    $a.kind = $kind;
    $a.value = $value;
    return $a;
}

// ════════════════════════════════════════════════════════════════════════
//  NodeProto
//
//    input 1  output 2  name 3  op_type 4  attribute 5  doc_string 6  domain 7
// ════════════════════════════════════════════════════════════════════════

def node($c, $depth) {
    $n = {"name": "", "op_type": "", "domain": "", "input": [], "output": [],
          "attribute": {}, "attribute_order": [], "doc_string": ""};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) {
            append($n.input, wire.lenbytes($c));
        } else if ($t.field == 2) {
            append($n.output, wire.lenbytes($c));
        } else if ($t.field == 4) {
            $n.op_type = wire.lenbytes($c);
        } else if ($t.field == 5) {
            $a = attribute(wire.region($c), $depth);
            if ($n.attribute[$a.name] != null) {
                _fail("node '" + $n.name + "' (" + $n.op_type + ") has two attributes " +
                      "named '" + $a.name + "'");
            }
            $n.attribute[$a.name] = $a;
            append($n.attribute_order, $a.name);
        } else if ($t.field == 3) {
            $n.name = wire.lenbytes($c);
        } else if ($t.field == 7) {
            $n.domain = wire.lenbytes($c);
        } else if ($t.field == 6) {
            $n.doc_string = wire.lenbytes($c);
        } else {
            wire.skip($c, $t.wire);
        }
    }
    return $n;
}

// ════════════════════════════════════════════════════════════════════════
//  GraphProto
//
//    node 1  name 2  initializer 5  doc_string 10  input 11  output 12
//    value_info 13   quantization_annotation 14   sparse_initializer 15
// ════════════════════════════════════════════════════════════════════════

def graph($c, $depth) {
    if ($depth > $MAXDEPTH) {
        _fail("graphs nested more than " + str($MAXDEPTH) + " deep. If/Loop/Scan carry " +
              "subgraphs in their attributes, and no real model nests past three; a file " +
              "that does is either corrupt or hostile");
    }
    $g = {"name": "", "doc_string": "", "node": [],
          "initializer": {}, "initializer_order": [],
          "input": [], "input_all": [], "output": [], "value_info": []};

    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 1) {
            append($g.node, node(wire.region($c), $depth));
        } else if ($t.field == 5) {
            $w = tensor(wire.region($c));
            // A dict keyed by name, because every consumer looks an
            // initializer up by the name a node's input gives. A DUPLICATE
            // NAME RAISES: a dict would keep the last one, and "the model
            // loaded but one layer has another layer's weights" is the worst
            // bug this package could ship.
            if ($g.initializer[$w.name] != null) {
                _fail("two initializers are named '" + $w.name + "'");
            }
            if ($w.name == "") {
                _fail("an initializer has no name, so nothing can refer to it");
            }
            $g.initializer[$w.name] = $w;
            append($g.initializer_order, $w.name);
        } else if ($t.field == 11) {
            append($g.input_all, value_info(wire.region($c)));
        } else if ($t.field == 12) {
            append($g.output, value_info(wire.region($c)));
        } else if ($t.field == 13) {
            append($g.value_info, value_info(wire.region($c)));
        } else if ($t.field == 2) {
            $g.name = wire.lenbytes($c);
        } else if ($t.field == 10) {
            $g.doc_string = wire.lenbytes($c);
        } else if ($t.field == 15) {
            _fail("graph '" + $g.name + "' has a sparse_initializer; bonnx has no sparse " +
                  "tensors, and loading the model without its sparse weights would be " +
                  "worse than refusing");
        } else {
            wire.skip($c, $t.wire);
        }
    }

    // ── the partition ───────────────────────────────────────────────────
    // Through IR version 3 an initializer was ALSO required to appear in
    // graph.input; from IR version 4 it must not. Both kinds of file exist.
    // `input` is what the caller must actually feed; `input_all` is what the
    // file said. Neither is recoverable from the other afterwards, so the
    // useful one gets the short name.
    $i = 0;
    while ($i < len($g.input_all)) {
        $vi = $g.input_all[$i];
        if ($g.initializer[$vi.name] == null) { append($g.input, $vi); }
        $i = $i + 1;
    }
    return $g;
}

// ════════════════════════════════════════════════════════════════════════
//  OperatorSetIdProto:  domain 1   version 2
//  ModelProto:  ir_version 1  producer_name 2  producer_version 3  domain 4
//               model_version 5  doc_string 6  graph 7  opset_import 8
//               metadata_props 14
// ════════════════════════════════════════════════════════════════════════

def _opset($c) {
    $o = {"domain": "", "version": 0};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if      ($t.field == 1) { $o.domain = wire.lenbytes($c); }
        else if ($t.field == 2) { $o.version = wire.varint_i64($c); }
        else                    { wire.skip($c, $t.wire); }
    }
    return $o;
}

def model($buf) {
    _sniff($buf);
    $c = wire.cursor($buf);
    $m = {"ir_version": 0, "producer_name": "", "producer_version": "", "domain": "",
          "model_version": 0, "doc_string": "", "opset": {}, "opset_import": [],
          "metadata": {}, "graph": null};
    while ($c.pos < $c.end) {
        $t = wire.tag($c);
        if ($t.field == 7) {
            $m.graph = graph(wire.region($c), 1);
        } else if ($t.field == 8) {
            $o = _opset(wire.region($c));
            append($m.opset_import, $o);
            // Last wins, as onnx's own checker does: a duplicated domain is a
            // malformed model but not one worth refusing, and the version a
            // consumer wants is the effective one.
            $m.opset[$o.domain] = $o.version;
        } else if ($t.field == 1) {
            $m.ir_version = wire.varint_i64($c);
        } else if ($t.field == 2) {
            $m.producer_name = wire.lenbytes($c);
        } else if ($t.field == 3) {
            $m.producer_version = wire.lenbytes($c);
        } else if ($t.field == 4) {
            $m.domain = wire.lenbytes($c);
        } else if ($t.field == 5) {
            $m.model_version = wire.varint_i64($c);
        } else if ($t.field == 6) {
            $m.doc_string = wire.lenbytes($c);
        } else if ($t.field == 14) {
            $e = _string_entry(wire.region($c));
            $m.metadata[$e.key] = $e.value;
        } else {
            wire.skip($c, $t.wire);
        }
    }
    if ($m.graph == null) {
        _fail("the file parsed as protobuf but has no GraphProto (ModelProto field 7). " +
              "That is either not an ONNX model or an ONNX file holding only metadata");
    }
    return $m;
}

def load($path) {
    return model(readfile($path, "rb"));
}

// ── Is this an ONNX file at all? ────────────────────────────────────────
//
// Protobuf has no magic number, which means the wrong file usually parses: a
// leading byte of 0x50 is "field 10, varint", ModelProto has no field 10, the
// field is skipped as an unknown one, and the user gets "no GraphProto" for a
// PyTorch checkpoint. Naming the format they actually handed over costs four
// comparisons once per load.
def _sniff($buf) {
    if (len($buf) == 0) { _fail("the file is empty"); }
    $b0 = ord($buf[0]);
    if (len($buf) >= 4 && $b0 == 80 && ord($buf[1]) == 75) {
        _fail("this is a ZIP archive, not an ONNX model -- a PyTorch .pt/.pth " +
              "checkpoint is one, and so is a .safetensors sidecar bundle. Export with " +
              "torch.onnx.export(model, example_input, 'model.onnx')");
    }
    if ($b0 == 123 || $b0 == 91) { _fail("this file starts with JSON, not protobuf"); }
    if ($b0 == 60)               { _fail("this file starts with '<' -- XML or an HTML " +
                                         "error page saved under a .onnx name"); }
    if ($b0 == 137 && len($buf) >= 4 && ord($buf[1]) == 80) {
        _fail("this is a PNG image, not an ONNX model");
    }
    return true;
}
