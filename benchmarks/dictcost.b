// ════════════════════════════════════════════════════════════════════════
//  benchmarks/dictcost.b — what a dict costs to build, and to read.
//
//  Written while profiling bonnx's ONNX reader, which builds one dict per
//  protobuf message and visits tens of thousands of them. The finding that
//  came out of it is the reason ordered_map.hpp's hash index is lazy and
//  Value has an ObjectMap move constructor: a dict literal cost ~0.55 us PER
//  KEY, which is more than a whole interpreted function call, and every dict
//  literal in the language was then COPIED on the way out of evalDict.
//
//  The rows are ordered so that each one isolates one more cost than the one
//  above it. The function-call rows are there as the unit to compare against:
//  "a key costs more than a call" is the sentence that made the fix obvious.
//
//  Run:  bantu run benchmarks/dictcost.b
// ════════════════════════════════════════════════════════════════════════

$N = 100000;
def localId($x) { return $x; }

$t0 = clock(); $i = 0; while ($i < $N) { $i = $i + 1; } $tBase = clock() - $t0;
def us($ms) { return round(($ms - $tBase) / $N * 1000 * 100) / 100; }

print("loop baseline      " + str($tBase) + " ms for " + str($N) + " iterations");
print("");
print("-- the unit of comparison --");

$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $s = $s + localId(1); $i = $i + 1; }
print("  function call      " + str(us(clock() - $t0)) + " us");

$d0 = {"pos": 1};
$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $s = $s + $d0.pos; $i = $i + 1; }
print("  dict field read    " + str(us(clock() - $t0)) + " us");

print("");
print("-- building a dict, by key count --");

$t0 = clock(); $i = 0; while ($i < $N) { $d = {}; $i = $i + 1; }
print("  {}                 " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0; while ($i < $N) { $d = {"a": 1}; $i = $i + 1; }
print("  1 key              " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0; while ($i < $N) { $d = {"field": 1, "wire": 2}; $i = $i + 1; }
print("  2 keys  (a tag)    " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0;
while ($i < $N) { $d = {"buf": "x", "pos": 0, "end": 1}; $i = $i + 1; }
print("  3 keys  (a cursor) " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0;
while ($i < $N) {
    $d = {"name": "", "op_type": "", "domain": "", "a": 0, "b": 0, "c": 0, "d": 0, "e": 0};
    $i = $i + 1;
}
print("  8 keys, scalars    " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0;
while ($i < $N) {
    $d = {"name": "", "op_type": "", "domain": "", "input": [], "output": [],
          "attribute": {}, "attribute_order": [], "doc_string": ""};
    $i = $i + 1;
}
print("  8 keys (an ONNX node, 3 lists and a dict inside)  "
      + str(us(clock() - $t0)) + " us");

// Past eight keys the hash index is built, so this row is where the two
// representations meet. A jump here that is much larger than the per-key cost
// above means the threshold is in the wrong place.
$t0 = clock(); $i = 0;
while ($i < $N) {
    $d = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8, "i": 9};
    $i = $i + 1;
}
print("  9 keys (the index) " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0;
while ($i < $N) {
    $d = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8,
          "i": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14, "o": 15, "p": 16};
    $i = $i + 1;
}
print("  16 keys            " + str(us(clock() - $t0)) + " us");

print("");
print("-- reading, small form against indexed form --");

$small = {"a": 1, "b": 2, "c": 3};
$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $s = $s + $small["c"]; $i = $i + 1; }
print("  last of 3          " + str(us(clock() - $t0)) + " us");

$big = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8,
        "i": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14, "o": 15, "p": 16};
$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $s = $s + $big["p"]; $i = $i + 1; }
print("  last of 16         " + str(us(clock() - $t0)) + " us");

$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $s = $s + $big["a"]; $i = $i + 1; }
print("  FIRST of 16        " + str(us(clock() - $t0)) + " us");

// A MISS is the linear scan's worst case: every key compared, none matched.
$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $v = $big["zzz"]; $i = $i + 1; }
print("  a miss in 16       " + str(us(clock() - $t0)) + " us   <- the scan's worst case");

$huge = {};
$i = 0;
while ($i < 200) { $huge["k" + str($i)] = $i; $i = $i + 1; }
$t0 = clock(); $i = 0; $s = 0;
while ($i < $N) { $s = $s + $huge["k199"]; $i = $i + 1; }
print("  last of 200        " + str(us(clock() - $t0)) + " us   <- indexed, must not be O(n)");

print("");
print("-- growing a dict one key at a time (no literal, no reserve) --");

$t0 = clock(); $i = 0;
while ($i < $N) {
    $d = {};
    $d["a"] = 1; $d["b"] = 2; $d["c"] = 3; $d["d"] = 4;
    $d["e"] = 5; $d["f"] = 6; $d["g"] = 7; $d["h"] = 8;
    $i = $i + 1;
}
print("  8 assignments      " + str(us(clock() - $t0)) + " us");
