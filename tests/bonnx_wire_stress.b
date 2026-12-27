// ════════════════════════════════════════════════════════════════════════
//  tests/bonnx_wire_stress.b — bonnx phase O1, tiers 3 and 4.
//
//  Two questions this file exists to answer, both of them roadmap items:
//
//    1. "a 10M-parameter tensor loads in one call"  — O1, weight payloads
//    2. "profile on a 100 MB model: decides whether a pb_ native family is
//        needed"                                     — O1, and open item 1 of
//                                                      docs/bonnx-architecture.md
//
//  Decision [O1] says the reader is written in Bantu first and a native pb_
//  family is added ONLY if the measurement says it is the bottleneck. The
//  structural argument for expecting it not to be: a 100 MB model is a few
//  thousand protobuf MESSAGES wrapping a few hundred large tensor BLOBS, and
//  the blobs go through nd_frombytes one call each -- so the per-field Bantu
//  work may be trivial. This file is where that stops being an argument.
//
//  THE MODEL IS SYNTHETIC, and deliberately so. It is built here, from the
//  real ONNX field numbers, with the field-to-blob ratio of a convolutional
//  network -- not downloaded, because a test must not need the network, and
//  because what is being profiled is the READER, not any particular export.
//  O2's differential fixtures are where real exports arrive.
//
//  Run:  bantu run tests/bonnx_wire_stress.b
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

// ─── the encoder, as in bonnx_wire_test.b ───────────────────────────────
def eVarint($n) {
    $out = []; $v = $n;
    while (true) {
        $g = $v - floor($v / 128) * 128;
        $v = floor($v / 128);
        if ($v > 0) { append($out, $g + 128); } else { append($out, $g); break; }
    }
    return $out;
}
def eTag($field, $wire) { return eVarint($field * 8 + $wire); }
// A header as a STRING, so pieces can be joined without ever building a
// 100-million-element byte list.
def hdr($field, $wire, $payloadLen) {
    return frombytes(eTag($field, $wire)) + frombytes(eVarint($payloadLen));
}
def strField($field, $s) { return hdr($field, 2, len($s)) + $s; }
def varField($field, $n) { return frombytes(eTag($field, 0)) + frombytes(eVarint($n)); }

// ════════════════════════════════════════════════════════════════════════
print("── 1. a 10M-parameter tensor, in one call ──");
// ════════════════════════════════════════════════════════════════════════

$N = 10000000;
$t0 = clock();
$blob = nd_tobytes(nd_full([$N], 0.25, "f32"), "f32");
$tBuild = clock() - $t0;
eq(len($blob), 40000000, "10M f32 parameters is 40,000,000 bytes on the wire");

// Wrapped as TensorProto.raw_data (field 9, wire type 2) with a name in
// front of it, which is where a reader that mishandles the region would be
// caught by an off-by-one.
$tensorMsg = strField(8, "layer1.weight") + strField(9, $blob);

$t0 = clock();
$c = wire.cursor($tensorMsg);
$name = null;
$arr  = null;
while (!wire.eof($c)) {
    $t = wire.tag($c);
    if      ($t.field == 8) { $name = wire.lenbytes($c); }
    else if ($t.field == 9) { $arr = wire.array(wire.region($c), "f32", [$N]); }
    else                    { wire.skip($c, $t.wire); }
}
$tLoad = clock() - $t0;

eq($name, "layer1.weight", "the name field");
eq(nd_dtype($arr), "f32", "the payload loads AS f32");
eq(nd_shape($arr), [$N], "with 10,000,000 elements");
eq(nd_nbytes($arr), 40000000, "and 40 MB resident, not 80");
eq(nd_itemsize($arr), 4, "four bytes an element");
eq(nd_to_list(nd_slice($arr, [[0, 3, 1]])), [0.25, 0.25, 0.25], "values intact at the front");

print("    built the fixture in " + str($tBuild) + " ms");
print("    parsed + loaded in   " + str($tLoad) + " ms   ("
      + str(round(40 / ($tLoad / 1000))) + " MB/s)");

// The gate. Anything near a second here means the payload is being touched
// element by element somewhere, which is the thing nd_frombytes exists to
// avoid; 40 MB of memcpy is tens of milliseconds on any machine that can run
// this at all.
ok($tLoad < 2000, "a 10M-parameter tensor loads in under 2 s");

// ════════════════════════════════════════════════════════════════════════
print("── 2. a 100 MB model, profiled ──");
// ════════════════════════════════════════════════════════════════════════
//
// Shape: 160 initializers of ~625 KB each (100 MB of weights), and 2,000
// nodes carrying five short string fields and two attributes apiece -- about
// 20,000 protobuf messages and 120,000 fields of header work wrapped around
// the blobs. That ratio is the point: if the per-field Bantu work dominates,
// a pb_ native family is needed, and if the blobs dominate it is not.

$INIT_COUNT = 160;
$INIT_ELEMS = 156250;                 // 625,000 bytes of f32 each
$NODE_COUNT = 2000;

$t0 = clock();
$oneBlob = nd_tobytes(nd_full([$INIT_ELEMS], 0.5, "f32"), "f32");
$pieces = [];

// ModelProto.ir_version, producer_name, opset_import
append($pieces, varField(1, 9));
append($pieces, strField(2, "bantu-bonnx-stress"));

$i = 0;
while ($i < $INIT_COUNT) {
    // TensorProto: dims (packed int64), data_type = 1 (FLOAT), name, raw_data
    $dims = frombytes(eVarint($INIT_ELEMS));
    $tensor = hdr(1, 2, len($dims)) + $dims
            + varField(2, 1)
            + strField(8, "initializer_" + str($i))
            + strField(9, $oneBlob);
    // GraphProto.initializer is field 5
    append($pieces, hdr(5, 2, len($tensor)) + $tensor);
    $i = $i + 1;
}

$i = 0;
while ($i < $NODE_COUNT) {
    // AttributeProto: name (1), i (3), type (20)
    $attr = strField(1, "kernel_shape") + varField(3, 3) + varField(20, 7);
    // NodeProto: input (1), output (2), name (3), op_type (4), attribute (5)
    $node = strField(1, "x_" + str($i))
          + strField(2, "y_" + str($i))
          + strField(3, "node_" + str($i))
          + strField(4, "Conv")
          + hdr(5, 2, len($attr)) + $attr;
    // GraphProto.node is field 1
    append($pieces, hdr(1, 2, len($node)) + $node);
    $i = $i + 1;
}

$model = join($pieces, "");
$tBuild = clock() - $t0;
$MB = round(len($model) / 1048576);
print("    fixture: " + str(len($model)) + " bytes (" + str($MB) + " MB) built in "
      + str($tBuild) + " ms");
ok($MB >= 95, "the fixture really is ~100 MB");

// ── 2a. header scan only: every field visited, every blob SKIPPED ───────
//
// This is the per-field Bantu cost with the payload cost removed, which is
// exactly the quantity decision [O1] asks about.
$t0 = clock();
$c = wire.cursor($model);
$fields = 0;
$initializers = 0;
$nodes = 0;
while (!wire.eof($c)) {
    $t = wire.tag($c);
    $fields = $fields + 1;
    if ($t.field == 5 && $t.wire == 2) {
        $initializers = $initializers + 1;
        $r = wire.region($c);
        while (!wire.eof($r)) {
            $it = wire.tag($r);
            $fields = $fields + 1;
            wire.skip($r, $it.wire);
        }
    } else if ($t.field == 1 && $t.wire == 2) {
        $nodes = $nodes + 1;
        $r = wire.region($c);
        while (!wire.eof($r)) {
            $it = wire.tag($r);
            $fields = $fields + 1;
            wire.skip($r, $it.wire);
        }
    } else {
        wire.skip($c, $t.wire);
    }
}
$tScan = clock() - $t0;

eq($initializers, $INIT_COUNT, "every initializer was found");
eq($nodes, $NODE_COUNT, "every node was found");
print("    header scan: " + str($fields) + " fields in " + str($tScan) + " ms   ("
      + str(round($tScan * 1000000 / $fields) / 1000) + " us a field, "
      + str(round(len($model) / 1048576 / ($tScan / 1000))) + " MB/s)");

// ── 2b. the SAME walk, plus loading every tensor ────────────────────────
//
// Identical to 2a field for field -- it descends into the nodes too, which
// hold no payload -- so the difference between the two is exactly the cost
// of the weights. That is the comparison decision [O1] turns on, and it only
// means something if the two passes do the same header work.
$t0 = clock();
$c = wire.cursor($model);
$loaded = 0;
$elements = 0;
while (!wire.eof($c)) {
    $t = wire.tag($c);
    if ($t.wire == 2 && ($t.field == 5 || $t.field == 1)) {
        $r = wire.region($c);
        while (!wire.eof($r)) {
            $it = wire.tag($r);
            if ($it.field == 9 && $it.wire == 2) {
                $a = wire.array(wire.region($r), "f32", null);
                $loaded = $loaded + 1;
                $elements = $elements + nd_size($a);
            } else {
                wire.skip($r, $it.wire);
            }
        }
    } else {
        wire.skip($c, $t.wire);
    }
}
$tFull = clock() - $t0;

eq($loaded, $INIT_COUNT, "every tensor loaded");
ok($tFull >= $tScan, "the loading pass does at least the scanning pass's work");
eq($elements, $INIT_COUNT * $INIT_ELEMS, "25,000,000 parameters in total");
print("    full load:   " + str($loaded) + " tensors, " + str($elements)
      + " parameters in " + str($tFull) + " ms   ("
      + str(round(len($model) / 1048576 / ($tFull / 1000))) + " MB/s)");

// ── 2c. the verdict on open item 1 ─────────────────────────────────────
//
// 2b does 2a's work and then some, so the payload cost is the difference and
// the header cost is 2a. Decision [O1] says a pb_ native family is added only
// if the per-field Bantu work is the bottleneck; these two numbers are what
// that question reduces to, and whichever way they fall the answer is
// measured rather than assumed.
$tPayload = $tFull - $tScan;
if ($tPayload < 0) { $tPayload = 0; }
print("    headers " + str($tScan) + " ms, weights " + str($tPayload) + " ms  ("
      + str(round($tScan * 100 / $tFull)) + "% of the load is header work)");
ok($tScan < 30000, "the header scan of a 100 MB model stays under 30 s");
ok($tFull < 60000, "the full load of a 100 MB model stays under 60 s");

// ════════════════════════════════════════════════════════════════════════
print("── 3. adversarial input raises, never crashes ──");
// ════════════════════════════════════════════════════════════════════════

def raises($fn, $name) {
    $caught = false;
    try { $fn(); } catch ($e) { $caught = true; }
    if ($caught) { $R.p = $R.p + 1; }
    else { $R.f = $R.f + 1; print("  FAIL  (expected an error) " + $name); }
}

// A length prefix that claims nearly 2^53 bytes.
raises(def() {
    $c = wire.cursor(frombytes([10, 255, 255, 255, 255, 255, 255, 255, 15, 1, 2, 3]));
    wire.tag($c);
    wire.region($c);
}, "a length prefix of 2^53-ish bytes is refused, not allocated");

// A nested region whose length exceeds its parent's.
raises(def() {
    $inner = frombytes([10, 200, 1]);            // field 1, length 200
    $c = wire.cursor(frombytes([10, 3]) + $inner);
    wire.tag($c);
    $r = wire.region($c);
    wire.tag($r);
    wire.region($r);
}, "a nested region may not outgrow its parent");

// 100,000 tags and nothing else: a graph of empty messages must not be
// quadratic in the node count.
$manyPieces = [];
$i = 0;
while ($i < 100000) { append($manyPieces, varField(1, $i - floor($i / 128) * 128)); $i = $i + 1; }
$many = join($manyPieces, "");
$t0 = clock();
$c = wire.cursor($many);
$seen = 0;
while (!wire.eof($c)) { $t = wire.tag($c); wire.skip($c, $t.wire); $seen = $seen + 1; }
$tMany = clock() - $t0;
eq($seen, 100000, "100,000 varint fields all visited");
print("    100,000 tag+skip pairs in " + str($tMany) + " ms   ("
      + str(round($tMany * 1000000 / 100000) / 1000) + " us a field)");
// 30 s against 2.8 s measured here: these gates are sized so a CI runner
// three times slower than this machine is still comfortably green, because
// a timing gate that goes red on a busy machine teaches people to ignore it.
ok($tMany < 30000, "and in under 30 s, so the walk is linear");

// ════════════════════════════════════════════════════════════════════════
if ($R.f == 0) { print("RESULT: ALL GREEN — " + str($R.p) + " checks"); }
else { print("RESULT: FAILED — " + str($R.p) + " passed, " + str($R.f) + " failed"); }
