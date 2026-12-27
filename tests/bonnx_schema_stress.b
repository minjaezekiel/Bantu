// ════════════════════════════════════════════════════════════════════════
//  tests/bonnx_schema_stress.b — bonnx phase O2, tier 4.
//
//  Three things:
//
//    1. A ~100 MB model with 160 initializers and 2,000 nodes, parsed through
//       the SCHEMA this time rather than the bare wire reader, so the cost of
//       the schema layer is a measured number and not a guess. O1 measured
//       the wire walk at 450 ms of header work and 43 ms of weights; the
//       question this file answers is what the dicts cost on top.
//    2. A 1,000-node graph, which is the roadmap's tier-4 shape.
//    3. Adversarial input: truncation, lengths that overrun, a tensor that
//       claims gigabytes, a dims list that multiplies past any memory, and
//       garbage. Every one must RAISE. None may crash, and none may return a
//       plausible-looking model.
//
//  The timing gates are deliberately loose -- a CI runner three times slower
//  than this machine stays green. They exist to catch a REGRESSION of an
//  order of magnitude, which is what a reintroduced copy would be.
//
//  Run:  bantu run tests/bonnx_schema_stress.b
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

// ─── the encoder, as in bonnx_schema_test.b, string-shaped ──────────────
def eVarint($n) {
    $out = []; $v = $n;
    while (true) {
        $g = $v - floor($v / 128) * 128;
        $v = floor($v / 128);
        if ($v > 0) { append($out, $g + 128); } else { append($out, $g); break; }
    }
    return $out;
}
def vb($n) { return frombytes(eVarint($n)); }
def tg($f, $w) { return vb($f * 8 + $w); }
def fV($f, $n) { return tg($f, 0) + vb($n); }
def fL($f, $s) { return tg($f, 2) + vb(len($s)) + $s; }
def packI($f, $xs) {
    $p = ""; $i = 0;
    while ($i < len($xs)) { $p = $p + vb($xs[$i]); $i = $i + 1; }
    return fL($f, $p);
}

// ════════════════════════════════════════════════════════════════════════
print("── 1. a ~100 MB model, through the schema ──");
// ════════════════════════════════════════════════════════════════════════
// Real ONNX field numbers throughout, and a shape taken from a mid-sized
// CNN: 160 weight tensors of 156,250 float32 each is 25M parameters, which
// is 100 MB on the wire and must stay 100 MB -- not 200 -- in memory.

$PER   = 156250;
$NTENS = 160;
$NNODE = 2000;

$t0 = clock();
$blob = nd_tobytes(nd_full([$PER], 0.125, "f32"), "f32");
eq(len($blob), 625000, "one tensor is 625,000 bytes on the wire");

// One blob, reused: the fixture is about the READER's cost, and building 160
// distinct 625 KB payloads would spend more time in the encoder than the
// measurement spends in the thing being measured.
$tensors = "";
$i = 0;
while ($i < $NTENS) {
    $tensors = $tensors + fL(5, packI(1, [1250, 125]) + fV(2, 1)
                               + fL(8, "layer" + str($i) + ".weight")
                               + fL(9, $blob));
    $i = $i + 1;
}

// Nodes with the shape real exporters emit: two inputs, one output, a name,
// an op_type and two attributes.
$nodes = "";
$i = 0;
while ($i < $NNODE) {
    $nodes = $nodes + fL(1, fL(1, "t" + str($i)) + fL(1, "layer" + str($i) + ".weight")
                          + fL(2, "t" + str($i + 1)) + fL(3, "node" + str($i))
                          + fL(4, "Gemm")
                          + fL(5, fL(1, "transB") + fV(3, 1) + fV(20, 2))
                          + fL(5, fL(1, "alpha") + tg(2, 5)
                                + nd_tobytes(nd_full([1], 1, "f32"), "f32le") + fV(20, 1)));
    $i = $i + 1;
}

$graphBytes = fL(2, "big") + $nodes + $tensors
            + fL(11, fL(1, "t0") + fL(2, fL(1, fV(1, 1) + fL(2, fL(1, fV(1, 1))))))
            + fL(12, fL(1, "t" + str($NNODE)) + fL(2, fL(1, fV(1, 1))));
$modelBytes = fV(1, 8) + fL(2, "bantu-stress") + fL(8, fL(1, "") + fV(2, 17))
            + fL(7, $graphBytes);
$tBuild = clock() - $t0;

$MB = round(len($modelBytes) / 1048576);
print("    fixture: " + str(len($modelBytes)) + " bytes (" + str($MB) + " MB) built in "
      + str($tBuild) + " ms");
ok($MB >= 95, "the fixture really is ~100 MB");

// ── the measurement ─────────────────────────────────────────────────────
$t0 = clock();
$m = onnx.model($modelBytes);
$tParse = clock() - $t0;

eq($m.ir_version, 8, "ir_version survived 100 MB of model");
eq($m.producer_name, "bantu-stress", "and the producer");
eq($m.opset[""], 17, "and the opset");
eq(len($m.graph.node), $NNODE, "all 2,000 nodes");
eq(len($m.graph.initializer_order), $NTENS, "all 160 initializers");
eq($m.graph.node[1999].op_type, "Gemm", "the last node parsed, not just the first");
eq($m.graph.node[1999].attribute["transB"].value, 1, "...with its attributes");
eq($m.graph.initializer["layer159.weight"].dims, [1250, 125], "the last tensor's dims");

// The memory claim, which is the whole reason stage 1 added f32: 25M
// parameters is 100 MB as float32 and 200 MB as float64, and the one door a
// model comes through must not double it.
$resident = 0;
$i = 0;
while ($i < $NTENS) {
    $t = $m.graph.initializer["layer" + str($i) + ".weight"];
    $resident = $resident + nd_nbytes($t.data);
    $i = $i + 1;
}
eq($resident, 100000000, "25M parameters are 100 MB resident, not 200");
eq($m.graph.initializer["layer0.weight"].dtype, "f32", "every tensor is f32");

print("    parsed through the schema in " + str($tParse) + " ms   ("
      + str(round($MB / ($tParse / 1000))) + " MB/s, "
      + str(round($tParse / $NNODE * 1000)) + " us a node)");

// ── what the schema layer costs over the bare wire walk ─────────────────
// The same bytes through wire.b alone, descending the SAME tree the schema
// reader does -- into every node and every attribute, not only the
// initializers. A walk that skipped the node subtrees would visit 2,807
// fields against the schema's ~21,000 and the ratio would be meaningless; it
// said "10x" when the honest answer is a third of that.
$t0 = clock();
$c = wire.cursor($modelBytes);
$fields = 0;
$loaded = 0;
while ($c.pos < $c.end) {
    $t = wire.tag($c);
    $fields = $fields + 1;
    if ($t.field == 7) {
        $gc = wire.region($c);
        while ($gc.pos < $gc.end) {
            $gt = wire.tag($gc);
            $fields = $fields + 1;
            if ($gt.field == 1) {                       // a node
                $nc = wire.region($gc);
                while ($nc.pos < $nc.end) {
                    $nt = wire.tag($nc);
                    $fields = $fields + 1;
                    if ($nt.field == 5) {               // an attribute
                        $ac = wire.region($nc);
                        while ($ac.pos < $ac.end) {
                            $at = wire.tag($ac);
                            $fields = $fields + 1;
                            wire.skip($ac, $at.wire);
                        }
                    } else {
                        wire.skip($nc, $nt.wire);
                    }
                }
            } else if ($gt.field == 5) {                // an initializer
                $tc = wire.region($gc);
                while ($tc.pos < $tc.end) {
                    $tt = wire.tag($tc);
                    $fields = $fields + 1;
                    if ($tt.field == 9) {
                        $loaded = $loaded + nd_size(wire.array(wire.region($tc), "f32", null));
                    } else {
                        wire.skip($tc, $tt.wire);
                    }
                }
            } else {
                wire.skip($gc, $gt.wire);
            }
        }
    } else {
        wire.skip($c, $t.wire);
    }
}
$tWire = clock() - $t0;
eq($loaded, 25000000, "the wire-only walk loaded the same 25M parameters");
ok($fields > 20000, "and visited the same ~21,000 fields, not just the top level");
print("    the same bytes and the same " + str($fields) + " fields through wire.b alone: "
      + str($tWire) + " ms (" + str(round($tWire / $fields * 1000)) + " us a field)");
if ($tWire > 0) {
    print("    the schema's dicts cost " + str(round($tParse / $tWire * 100) / 100)
          + "x the bare walk");
}

// The gate. Three times this machine must still pass, so it is loose; an
// order of magnitude -- a reintroduced copy, a per-element decode -- is what
// it is here to catch.
ok($tParse < 30000, "a 100 MB model parses through the schema in under 30 s");

// ════════════════════════════════════════════════════════════════════════
print("── 2. a 1,000-node graph on its own ──");
// ════════════════════════════════════════════════════════════════════════

$small = "";
$i = 0;
while ($i < 1000) {
    $small = $small + fL(1, fL(1, "t" + str($i)) + fL(2, "t" + str($i + 1))
                           + fL(3, "n" + str($i)) + fL(4, "Relu"));
    $i = $i + 1;
}
$t0 = clock();
$g = onnx.graph(wire.cursor(fL(2, "thin") + $small), 1);
$tG = clock() - $t0;
eq(len($g.node), 1000, "1,000 nodes");
eq($g.node[999].name, "n999", "the last one by name");
eq($g.node[500].op_type, "Relu", "and one in the middle");
print("    1,000 weightless nodes in " + str($tG) + " ms ("
      + str(round($tG / 1000 * 1000)) + " us a node)");
ok($tG < 10000, "a 1,000-node graph parses in under 10 s");

// ════════════════════════════════════════════════════════════════════════
print("── 3. adversarial input ──");
// ════════════════════════════════════════════════════════════════════════
// Every one of these must raise. A reader that returns a plausible-looking
// model from a corrupt file is worse than one that crashes, because the
// wrong answer travels.

$good = fV(1, 8) + fL(7, fL(2, "g") + fL(5, packI(1, [2]) + fV(2, 1)
                                        + fL(8, "w") + fL(9, nd_tobytes(nd_full([2], 1, "f32"), "f32"))));
// It parses when whole, so the truncations below are testing truncation and
// not a broken fixture.
eq(onnx.model($good).graph.initializer["w"].dims, [2], "the intact fixture parses");

// Every prefix of it. A half-downloaded model must never look like a model.
$cut = 1;
$allRaise = true;
$plausible = 0;
while ($cut < len($good)) {
    $failed = false;
    try {
        $p = onnx.model(substr($good, 0, $cut));
        // Parsing a PREFIX is allowed only when the prefix happens to be a
        // complete message -- it cannot be here, because the graph is the
        // last field and its own length is checked.
        $plausible = $plausible + 1;
    } catch ($e) { $failed = true; }
    if (!$failed) { $allRaise = false; }
    $cut = $cut + 1;
}
ok($allRaise, "every one of the " + str(len($good) - 1) + " truncations of a model raises");
eq($plausible, 0, "none of them returns a model");

// A length that claims more than the file holds, at each level.
throws(def() { onnx.model(fV(1, 8) + tg(7, 2) + vb(1000000)); },
       "a graph claiming a megabyte in a ten-byte file");
throws(def() { onnx.model(fV(1, 8) + fL(7, fL(2, "g") + tg(5, 2) + vb(999999))); },
       "an initializer claiming more bytes than the graph holds");
throws(def() { onnx.tensor(wire.cursor(packI(1, [2]) + fV(2, 1) + tg(9, 2) + vb(4294967295))); },
       "a raw_data claiming 4 GB");

// dims that multiply past any memory. This must be caught by the byte-count
// check BEFORE anything tries to allocate it.
throws(def() { onnx.tensor(wire.cursor(packI(1, [1000000, 1000000, 1000000]) + fV(2, 1)
                                       + fL(9, "abcd"))); },
       "dims multiplying to 10^18 against four bytes of payload");

// A tensor whose dims list is itself enormous. ONNX puts no limit on rank
// and numba holds 32 dimensions, so this must refuse by NAME rather than
// surfacing nd_frombytes' message, which names neither the tensor nor the
// file.
$manyDims = [];
$i = 0;
while ($i < 5000) { append($manyDims, 1); $i = $i + 1; }
$deepRank = packI(1, $manyDims) + fV(2, 1) + fL(8, "wide")
          + fL(9, nd_tobytes(nd_full([1], 1, "f32"), "f32"));
$rankMsg = "";
try { onnx.tensor(wire.cursor($deepRank)); } catch ($e) { $rankMsg = str($e); }
ok(contains($rankMsg, "rank 5000"), "a 5,000-dimension tensor refuses, naming the rank");
ok(contains($rankMsg, "wide"), "...and the tensor");

// 32 is the limit, so 32 must still work.
$d32 = [];
$i = 0;
while ($i < 32) { append($d32, 1); $i = $i + 1; }
$ok32 = onnx.tensor(wire.cursor(packI(1, $d32) + fV(2, 1) + fL(8, "narrow")
                                + fL(9, nd_tobytes(nd_full([1], 1, "f32"), "f32"))));
eq(nd_size($ok32.data), 1, "32 dimensions is the limit and still parses");

// Garbage. Not every random byte string is invalid protobuf -- some of it
// decodes as unknown fields and skips -- but none of it may produce a graph.
$garbage = 0;
$graphs = 0;
$seed = 12345;
$k = 0;
while ($k < 200) {
    $s = "";
    $j = 0;
    while ($j < 24) {
        $seed = ($seed * 1103515245 + 12345) - floor(($seed * 1103515245 + 12345) / 2147483648) * 2147483648;
        $s = $s + frombytes([floor($seed / 65536) - floor($seed / 16777216) * 256]);
        $j = $j + 1;
    }
    $gotGraph = false;
    try {
        $p = onnx.model($s);
        if ($p.graph != null) { $gotGraph = true; }
    } catch ($e) { $garbage = $garbage + 1; }
    if ($gotGraph) { $graphs = $graphs + 1; }
    $k = $k + 1;
}
ok($graphs == 0, "none of 200 random 24-byte strings parses to a graph ("
                 + str($garbage) + " raised, the rest had no GraphProto)");

// A valid model with a trailing byte. Protobuf has no terminator, so the
// extra byte is read as a tag -- and an incomplete one must raise rather
// than be ignored.
throws(def() { onnx.model($good + frombytes([200])); },
       "a trailing partial tag raises instead of being ignored");

// ════════════════════════════════════════════════════════════════════════
print("");
print("========================================");
print("  PASS: " + str($R.p) + "   FAIL: " + str($R.f));
print("========================================");
if ($R.f > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.f == 0) { print("  RESULT: ALL GREEN"); }
