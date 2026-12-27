// ════════════════════════════════════════════════════════════════════════
//  tests/lang_string_cow_test.b — strings have value semantics, and now
//  share their payload underneath.
//
//  Value's string payload became copy-on-write (interpreter-performance.md
//  §8): up to 32 bytes it is still stored inline, above that it is shared
//  between copies and duplicated only when one of them is written to. That
//  is supposed to be INVISIBLE, and this file is what says it is.
//
//  Two halves:
//
//    1. SEMANTICS. Every way one binding can be written to while another
//       holds "the same" string. If sharing ever leaked, one of these shows
//       it as a value changing behind the program's back -- the worst class
//       of bug this change could have introduced.
//    2. COMPLEXITY. Reading a byte out of a 16 MB buffer used to cost 4.6 ms
//       because the whole buffer was copied to get at it. The assertion is
//       not a time but a RATIO: the same operation against buffers 4,096x
//       apart in size must cost about the same.
//
//  The in-place append peephole is the subtle interaction, and `$s = $s + $s`
//  is the case that pins it: the operand shares the accumulator's buffer, so
//  the peephole must detach BEFORE it appends and AFTER it has read.
//
//  Run:  bantu run tests/lang_string_cow_test.b
// ════════════════════════════════════════════════════════════════════════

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

// A callee appending to its parameter must not reach the caller's string.
def takesAndAppends($s) {
    $s = $s + "xyz";
    return $s;
}

def rep($unit, $times) {
    $p = []; $i = 0;
    while ($i < $times) { append($p, $unit); $i = $i + 1; }
    return join($p, "");
}

// ════════════════════════════════════════════════════════════════════════
print("── 1. value semantics, at every length ──");
// ════════════════════════════════════════════════════════════════════════
//
// 8 bytes is inline on any implementation, 24 is above libstdc++'s inline
// capacity and below libc++'s, 40 and 4,096 are above the sharing threshold.
// A bug in the threshold logic shows up as exactly one of these four failing.

$LENS = [8, 24, 40, 4096];
$li = 0;
while ($li < len($LENS)) {
    $n = $LENS[$li];
    $tag = "len " + str($n) + ": ";
    $orig = rep("a", $n);

    // plain copy, then append to the copy
    $a = $orig;
    $a = $a + "Z";
    eq(len($orig), $n, $tag + "appending to a copy leaves the original's length");
    eq($orig, rep("a", $n), $tag + "and its contents");
    eq(len($a), $n + 1, $tag + "while the copy grew");

    // append to the ORIGINAL while a copy is held
    $b = $orig;
    $orig2 = $orig + "Y";
    eq($b, rep("a", $n), $tag + "appending to the original leaves the copy alone");
    eq(len($orig2), $n + 1, $tag + "and produces the longer string");

    // through a dict field
    $d = {"s": $orig};
    $c = $d.s;
    $d.s = $d.s + "W";
    eq($c, rep("a", $n), $tag + "a dict field's old value survives the field being appended to");
    eq(len($d.s), $n + 1, $tag + "and the field grew");

    // through a list element
    $l = [$orig];
    $e = $l[0];
    $l[0] = $l[0] + "V";
    eq($e, rep("a", $n), $tag + "a list element's old value survives too");
    eq(len($l[0]), $n + 1, $tag + "and the element grew");

    // through a function parameter -- Bantu strings are values, so a callee
    // appending to its parameter must not reach the caller's string.
    $f = $orig;
    eq(len(takesAndAppends($f)), $n + 3, $tag + "a callee can append to its parameter");
    eq($f, rep("a", $n), $tag + "without the caller's string changing");

    $li = $li + 1;
}


// ════════════════════════════════════════════════════════════════════════
print("── 2. $s = $s + $s, which reads the buffer it writes ──");
// ════════════════════════════════════════════════════════════════════════
//
// The append peephole writes into the accumulator's own buffer rather than
// building a new string. With a shared payload the right-hand $s shares that
// buffer, so the peephole has to detach after evaluating its operands and
// before appending. Get the order wrong and this doubles wrongly or loops.

$s = rep("ab", 40);                       // 80 bytes: above the threshold
$s = $s + $s;
eq(len($s), 160, "$s = $s + $s doubles the length");
eq($s, rep("ab", 80), "and the result is the string twice over");

$s2 = "abc";                              // and below it
$s2 = $s2 + $s2;
eq($s2, "abcabc", "the same below the sharing threshold");

$s3 = rep("xy", 30);                      // 60 bytes
$s3 = $s3 + $s3 + $s3;
eq(len($s3), 180, "three operands, one of them the accumulator");
eq($s3, rep("xy", 90), "and in the order written");

// The same, with a copy held across the doubling.
$s4 = rep("q", 100);
$held = $s4;
$s4 = $s4 + $s4;
eq(len($s4), 200, "doubling with a copy outstanding");
eq($held, rep("q", 100), "leaves the copy at its old length");

// += desugars to the same shape.
$s5 = rep("m", 50);
$s5 += $s5;
eq(len($s5), 100, "+= doubles too");

// ════════════════════════════════════════════════════════════════════════
print("── 3. building a large string a piece at a time ──");
// ════════════════════════════════════════════════════════════════════════
//
// The accumulator starts inline and promotes to a shared buffer once it
// outgrows the threshold, by MOVING the bytes rather than copying them. The
// append has to stay amortised O(1) across that transition, and the result
// has to be cheap to read afterwards.

$t0 = clock();
$doc = "";
$i = 0;
while ($i < 20000) { $doc = $doc + "0123456789"; $i = $i + 1; }
$tBuild = clock() - $t0;
eq(len($doc), 200000, "20,000 appends of ten bytes");

$t0 = clock();
$i = 0;
$sum = 0;
while ($i < 20000) { $sum = $sum + len($doc); $i = $i + 1; }
$tRead = clock() - $t0;
eq($sum, 200000 * 20000, "and 20,000 reads of its length");

$t0 = clock();
$i = 0;
while ($i < 20000) { $z = $doc; $i = $i + 1; }
$tCopy = clock() - $t0;
print("    build " + str($tBuild) + " ms, 20k len() " + str($tRead)
      + " ms, 20k copies " + str($tCopy) + " ms");
// 20,000 copies of a 200 KB string is 4 GB of memcpy if a copy is a copy.
ok($tCopy < 500, "20,000 copies of a 200 KB string cost well under half a second");

// ════════════════════════════════════════════════════════════════════════
print("── 4. reading a byte costs the same at 4 KB and 16 MB ──");
// ════════════════════════════════════════════════════════════════════════
//
// The complexity assertion. These buffers are 4,096x apart in size; if any
// of these operations still copies, the ratio follows the size.

$small = rep("0123456789abcdef", 256);           // 4 KB
$big   = rep("0123456789abcdef", 1048576);       // 16 MB
eq(len($small), 4096, "the small buffer is 4 KB");
eq(len($big), 16777216, "the big buffer is 16 MB");

$N = 2000;

$t0 = clock(); $i = 0;
while ($i < $N) { $z = ord($small[$i]); $i = $i + 1; }
$aByte = clock() - $t0;
$t0 = clock(); $i = 0;
while ($i < $N) { $z = ord($big[$i]); $i = $i + 1; }
$bByte = clock() - $t0;

$t0 = clock(); $i = 0;
while ($i < $N) { $z = $small; $i = $i + 1; }
$aCopy = clock() - $t0;
$t0 = clock(); $i = 0;
while ($i < $N) { $z = $big; $i = $i + 1; }
$bCopy = clock() - $t0;

def takesLen($s) { return len($s); }
$t0 = clock(); $i = 0;
while ($i < $N) { $z = takesLen($small); $i = $i + 1; }
$aPass = clock() - $t0;
$t0 = clock(); $i = 0;
while ($i < $N) { $z = takesLen($big); $i = $i + 1; }
$bPass = clock() - $t0;

print("    ord($b[$i]):  4 KB " + str($aByte) + " ms   16 MB " + str($bByte) + " ms");
print("    $z = $b:      4 KB " + str($aCopy) + " ms   16 MB " + str($bCopy) + " ms");
print("    f($b):        4 KB " + str($aPass) + " ms   16 MB " + str($bPass) + " ms");

// The gate is generous -- 50x against a 4,096x size difference -- because the
// point is the SHAPE, and a tight bound would turn a busy machine into a red
// suite. Before copy-on-write these ratios were 2,719x, 12,002x and 7,699x.
ok($bByte <= $aByte * 50 + 50, "reading a byte is flat in the buffer's size");
ok($bCopy <= $aCopy * 50 + 50, "copying the binding is flat in the buffer's size");
ok($bPass <= $aPass * 50 + 50, "passing it to a function is flat in the buffer's size");

// substr out of a 16 MB buffer: the result is 16 bytes, and the cost should
// be the result's, not the buffer's.
$t0 = clock(); $i = 0;
while ($i < $N) { $z = substr($big, $i, 16); $i = $i + 1; }
$bSub = clock() - $t0;
$t0 = clock(); $i = 0;
while ($i < $N) { $z = substr($small, $i, 16); $i = $i + 1; }
$aSub = clock() - $t0;
print("    substr 16B:   4 KB " + str($aSub) + " ms   16 MB " + str($bSub) + " ms");
ok($bSub <= $aSub * 50 + 50, "a 16-byte substr is flat in the buffer's size");

// ════════════════════════════════════════════════════════════════════════
print("── 5. the bytes themselves are intact ──");
// ════════════════════════════════════════════════════════════════════════
//
// Sharing a buffer is only free if it is the RIGHT buffer. Binary data,
// embedded NULs included, has to survive every path above.

$bin = frombytes([0, 1, 2, 253, 254, 255, 0, 0, 65, 66, 67]);
eq(len($bin), 11, "a byte string with embedded NULs keeps its length");
$binCopy = $bin;
eq(bytes($binCopy), [0, 1, 2, 253, 254, 255, 0, 0, 65, 66, 67], "and its bytes, through a copy");
$binGrown = $bin + frombytes([9]);
eq(len($binGrown), 12, "appending to it works");
eq(len($bin), 11, "without disturbing the original");
eq(bytes($bin)[7], 0, "whose NUL is still there");

// A long binary payload, above the sharing threshold, round-tripped through
// a dict, a list and a function.
$blob = nd_tobytes(nd_arange(0, 1000, 1), "f64");
eq(len($blob), 8000, "8,000 bytes of f64");
$viaDict = {"b": $blob}.b;
$viaList = [$blob][0];
$viaFunc = takesLen($blob);
eq(len($viaDict), 8000, "through a dict");
eq(len($viaList), 8000, "through a list");
eq($viaFunc, 8000, "through a function");
eq(nd_to_list(nd_frombytes($viaDict, "f64", [1000]))[999], 999,
   "and the array decodes back out of the dict's copy");
ok($viaDict == $blob, "every byte of the dict's copy matches");
ok($viaList == $blob, "and of the list's");

// ════════════════════════════════════════════════════════════════════════
if ($R.f == 0) { print("RESULT: ALL GREEN — " + str($R.p) + " checks"); }
else { print("RESULT: FAILED — " + str($R.p) + " passed, " + str($R.f) + " failed"); }
