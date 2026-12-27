// ════════════════════════════════════════════════════════════════════════
//  benchmarks/onnx_schema.b — what the O2 schema layer costs per field.
//
//  bonnx_schema_stress.b measures a 100 MB model end to end, which takes
//  minutes to build and is the wrong shape for iterating on the reader. This
//  is the same work at 1/50th the size, split so that the three costs are
//  separable:
//
//      the bare wire walk   every field visited and skipped, no dicts
//      the schema walk      the same fields, built into the model dicts
//      the weights          one nd_frombytes per tensor
//
//  Run:  bantu run benchmarks/onnx_schema.b
// ════════════════════════════════════════════════════════════════════════

include "../bonnx/wire.b" as wire;
include "../bonnx/schema.b" as onnx;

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

$NNODE = 2000;
$NTENS = 20;
$PER   = 25000;

$blob = nd_tobytes(nd_full([$PER], 0.125, "f32"), "f32");
$tensors = "";
$i = 0;
while ($i < $NTENS) {
    $tensors = $tensors + fL(5, packI(1, [100, 250]) + fV(2, 1)
                               + fL(8, "layer" + str($i) + ".weight") + fL(9, $blob));
    $i = $i + 1;
}
$nodes = "";
$i = 0;
while ($i < $NNODE) {
    $nodes = $nodes + fL(1, fL(1, "t" + str($i)) + fL(1, "layer0.weight")
                          + fL(2, "t" + str($i + 1)) + fL(3, "node" + str($i))
                          + fL(4, "Gemm")
                          + fL(5, fL(1, "transB") + fV(3, 1) + fV(20, 2))
                          + fL(5, fL(1, "alpha") + tg(2, 5)
                                + nd_tobytes(nd_full([1], 1, "f32"), "f32le") + fV(20, 1)));
    $i = $i + 1;
}
$graphBytes = fL(2, "bench") + $nodes + $tensors;
$modelBytes = fV(1, 8) + fL(2, "bench") + fL(7, $graphBytes);

print("fixture " + str(len($modelBytes)) + " bytes, " + str($NNODE) + " nodes, "
      + str($NTENS) + " tensors");

// ── the bare wire walk: every field, descending everywhere, nothing kept ──
def walk($c) {
    $n = 0;
    while (!wire.eof($c)) {
        $t = wire.tag($c);
        $n = $n + 1;
        if ($t.wire == 2) {
            $r = wire.region($c);
            // Only descend where a message actually is; a string field would
            // decode as garbage fields otherwise.
            $n = $n + 0;
            wire.seek($r, $r.pos);
        } else {
            wire.skip($c, $t.wire);
        }
    }
    return $n;
}

// A faithful walk of the real nesting, so the comparison is like for like.
def walkModel($buf) {
    $n = 0;
    $c = wire.cursor($buf);
    while (!wire.eof($c)) {
        $t = wire.tag($c); $n = $n + 1;
        if ($t.field == 7) {
            $gc = wire.region($c);
            while (!wire.eof($gc)) {
                $gt = wire.tag($gc); $n = $n + 1;
                if ($gt.field == 1) {
                    $nc = wire.region($gc);
                    while (!wire.eof($nc)) {
                        $nt = wire.tag($nc); $n = $n + 1;
                        if ($nt.field == 5) {
                            $ac = wire.region($nc);
                            while (!wire.eof($ac)) {
                                $at = wire.tag($ac); $n = $n + 1;
                                wire.skip($ac, $at.wire);
                            }
                        } else {
                            wire.skip($nc, $nt.wire);
                        }
                    }
                } else if ($gt.field == 5) {
                    $tc = wire.region($gc);
                    while (!wire.eof($tc)) {
                        $tt = wire.tag($tc); $n = $n + 1;
                        if ($tt.field == 9) {
                            wire.array(wire.region($tc), "f32", null);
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
    return $n;
}

// The same walk with the two candidate savings: no wire.eof() call per
// field, and the raw tag instead of a {field, wire} dict.
def walkModelNum($buf) {
    $n = 0;
    $c = wire.cursor($buf);
    while ($c.pos < $c.end) {
        $t = wire.tagnum($c); $n = $n + 1;
        if ($t == 58) {                             // field 7, LEN
            $gc = wire.region($c);
            while ($gc.pos < $gc.end) {
                $gt = wire.tagnum($gc); $n = $n + 1;
                if ($gt == 10) {                    // field 1, LEN
                    $nc = wire.region($gc);
                    while ($nc.pos < $nc.end) {
                        $nt = wire.tagnum($nc); $n = $n + 1;
                        if ($nt == 42) {            // field 5, LEN
                            $ac = wire.region($nc);
                            while ($ac.pos < $ac.end) {
                                $at = wire.tagnum($ac); $n = $n + 1;
                                wire.skip($ac, $at - floor($at / 8) * 8);
                            }
                        } else {
                            wire.skip($nc, $nt - floor($nt / 8) * 8);
                        }
                    }
                } else if ($gt == 42) {             // field 5, LEN
                    $tc = wire.region($gc);
                    while ($tc.pos < $tc.end) {
                        $tt = wire.tagnum($tc); $n = $n + 1;
                        if ($tt == 74) {            // field 9, LEN
                            wire.array(wire.region($tc), "f32", null);
                        } else {
                            wire.skip($tc, $tt - floor($tt / 8) * 8);
                        }
                    }
                } else {
                    wire.skip($gc, $gt - floor($gt / 8) * 8);
                }
            }
        } else {
            wire.skip($c, $t - floor($t / 8) * 8);
        }
    }
    return $n;
}

$t0 = clock();
$fields = walkModel($modelBytes);
$tWire = clock() - $t0;
print("wire walk      " + str($tWire) + " ms over " + str($fields) + " fields   ("
      + str(round($tWire / $fields * 1000)) + " us a field)");

// And the same again with ONLY the inlined eof -- the readable {field, wire}
// tag kept. The difference between this and walkModelNum is what the tag dict
// costs; the difference between this and walkModel is what wire.eof() costs.
def walkModelEof($buf) {
    $n = 0;
    $c = wire.cursor($buf);
    while ($c.pos < $c.end) {
        $t = wire.tag($c); $n = $n + 1;
        if ($t.field == 7) {
            $gc = wire.region($c);
            while ($gc.pos < $gc.end) {
                $gt = wire.tag($gc); $n = $n + 1;
                if ($gt.field == 1) {
                    $nc = wire.region($gc);
                    while ($nc.pos < $nc.end) {
                        $nt = wire.tag($nc); $n = $n + 1;
                        if ($nt.field == 5) {
                            $ac = wire.region($nc);
                            while ($ac.pos < $ac.end) {
                                $at = wire.tag($ac); $n = $n + 1;
                                wire.skip($ac, $at.wire);
                            }
                        } else {
                            wire.skip($nc, $nt.wire);
                        }
                    }
                } else if ($gt.field == 5) {
                    $tc = wire.region($gc);
                    while ($tc.pos < $tc.end) {
                        $tt = wire.tag($tc); $n = $n + 1;
                        if ($tt.field == 9) {
                            wire.array(wire.region($tc), "f32", null);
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
    return $n;
}

$t0 = clock();
$f3 = walkModelEof($modelBytes);
$tEof = clock() - $t0;
print("wire, inline eof " + str($tEof) + " ms   ("
      + str(round($tEof / $f3 * 1000)) + " us a field)   "
      + str(round($tWire / $tEof * 100) / 100) + "x faster than the plain walk");

$t0 = clock();
$f2 = walkModelNum($modelBytes);
$tNum = clock() - $t0;
print("wire, raw tag  " + str($tNum) + " ms over " + str($f2) + " fields   ("
      + str(round($tNum / $f2 * 1000)) + " us a field)   "
      + str(round($tWire / $tNum * 100) / 100) + "x faster than the plain walk, "
      + str(round($tEof / $tNum * 100) / 100) + "x faster than inline-eof alone");

$t0 = clock();
$m = onnx.model($modelBytes);
$tSchema = clock() - $t0;
print("schema walk    " + str($tSchema) + " ms over the same " + str($fields) + " fields   ("
      + str(round($tSchema / $fields * 1000)) + " us a field)");
print("               " + str(round($tSchema / $tWire * 100) / 100) + "x the bare walk, "
      + str(round($tSchema / $NNODE * 1000)) + " us a node");
print("checks: " + str(len($m.graph.node)) + " nodes, "
      + str(len($m.graph.initializer_order)) + " tensors");
