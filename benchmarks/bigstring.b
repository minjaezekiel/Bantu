// ════════════════════════════════════════════════════════════════════════
//  bigstring.b — what it costs to hold a large string and look at it.
//
//  Written for the copy-on-write string phase (interpreter-performance §8).
//  Every Bantu value has value semantics, and a Value used to carry its
//  string BY VALUE -- so reading `$buf` anywhere copied the whole buffer.
//  A program that holds a model file, an image, an HTTP body or a
//  checkpoint and reads bytes out of it was therefore quadratic in the
//  size of the thing it was reading.
//
//  The shape of the result is what matters, not the absolute numbers: the
//  same operation is timed against a 4 KB buffer and a 16 MB one. If the
//  two columns differ by anything like the 4,096x the buffers do, the
//  operation is copying.
//
//  Run:  bantu run benchmarks/bigstring.b
// ════════════════════════════════════════════════════════════════════════

def mkbuf($n) {
    $parts = [];
    $chunk = "0123456789abcdef";
    $i = 0;
    while ($i < $n / 16) { append($parts, $chunk); $i = $i + 1; }
    return join($parts, "");
}

// The 16 MB column is deliberately given FEWER iterations than the 4 KB one
// would need for a stable reading: before the fix a single iteration of some
// of these costs milliseconds, and 20,000 of them took 140 seconds.
$N_SMALL = 20000;
$N_BIG   = 2000;

def pad($s, $w) {
    $out = $s;
    while (len($out) < $w) { $out = $out + " "; }
    return $out;
}

def per($ms, $n) {
    // microseconds per operation, to three decimals
    return str(round($ms * 1000000 / $n) / 1000) + " us";
}

$small = mkbuf(4096);
$big   = mkbuf(16777216);

print("buffers: " + str(len($small)) + " bytes and " + str(len($big)) + " bytes ("
      + str(round(len($big) / len($small))) + "x)");
print("");
print(pad("operation", 26) + pad("4 KB", 16) + pad("16 MB", 16) + "ratio");

def row($name, $msSmall, $msBig) {
    $a = $msSmall * 1000000 / $N_SMALL;
    $b = $msBig   * 1000000 / $N_BIG;
    $r = "n/a";
    if ($a > 0) { $r = str(round($b / $a * 10) / 10) + "x"; }
    print(pad($name, 26) + pad(str(round($a) / 1000 + 0) + " us", 16)
          + pad(str(round($b) / 1000 + 0) + " us", 16) + $r);
}

// ── 1. read a variable holding the buffer ──────────────────────────────
$t = clock(); $i = 0;
while ($i < $N_SMALL) { $z = $small; $i = $i + 1; }
$a1 = clock() - $t;
$t = clock(); $i = 0;
while ($i < $N_BIG) { $z = $big; $i = $i + 1; }
$b1 = clock() - $t;

// ── 2. one byte out of the middle ──────────────────────────────────────
$t = clock(); $i = 0;
while ($i < $N_SMALL) { $z = ord(substr($small, $i, 1)); $i = $i + 1; }
$a2 = clock() - $t;
$t = clock(); $i = 0;
while ($i < $N_BIG) { $z = ord(substr($big, $i, 1)); $i = $i + 1; }
$b2 = clock() - $t;

// ── 3. pass it to a user function that only measures it ────────────────
def takes($s) { return len($s); }
$t = clock(); $i = 0;
while ($i < $N_SMALL) { $z = takes($small); $i = $i + 1; }
$a3 = clock() - $t;
$t = clock(); $i = 0;
while ($i < $N_BIG) { $z = takes($big); $i = $i + 1; }
$b3 = clock() - $t;

// ── 4. len() -- already has a no-copy fast path, so it is the control ──
$t = clock(); $i = 0;
while ($i < $N_SMALL) { $z = len($small); $i = $i + 1; }
$a4 = clock() - $t;
$t = clock(); $i = 0;
while ($i < $N_BIG) { $z = len($big); $i = $i + 1; }
$b4 = clock() - $t;

row("$z = $buf", $a1, $b1);
row("ord(substr($buf,$i,1))", $a2, $b2);
row("f($buf) -> len($s)", $a3, $b3);
row("len($buf)  [control]", $a4, $b4);

// ════════════════════════════════════════════════════════════════════════
//  The other half: SHORT strings, which must not get slower.
//
//  Sharing a payload costs an allocation that std::string's small-string
//  optimisation does not: a 3-character string fits inside the string
//  object itself, so copying it allocates nothing at all, while sharing it
//  allocates a control block. Short strings are the common case -- dict
//  keys, one-character indexing, every piece of every concatenation -- so
//  a copy-on-write payload that pays for large buffers with a slower
//  hash.b is not a trade worth making, and these rows are what says
//  whether it is one.
// ════════════════════════════════════════════════════════════════════════
print("");
print("short strings (the regression guard)");

$NS = 200000;

$t = clock(); $i = 0; $k = "abc";
while ($i < $NS) { $z = $k; $i = $i + 1; }
print(pad("  $z = \"abc\"", 26) + per(clock() - $t, $NS));

$t = clock(); $i = 0;
while ($i < $NS) { $z = $small[$i]; $i = $i + 1; }
print(pad("  $buf[$i]", 26) + per(clock() - $t, $NS));

$t = clock(); $i = 0;
while ($i < $NS) { $z = ord($small[$i]); $i = $i + 1; }
print(pad("  ord($buf[$i])", 26) + per(clock() - $t, $NS));

def idf($s) { return $s; }
$t = clock(); $i = 0;
while ($i < $NS) { $z = idf($k); $i = $i + 1; }
print(pad("  f(\"abc\") -> $s", 26) + per(clock() - $t, $NS));

$t = clock(); $i = 0; $acc = "";
while ($i < $NS) { $acc = $acc + "x"; $i = $i + 1; }
print(pad("  $acc = $acc + \"x\"", 26) + per(clock() - $t, $NS) + "   (len " + str(len($acc)) + ")");

$t = clock(); $i = 0; $d = {};
while ($i < $NS) { $d["k"] = $i; $z = $d["k"]; $i = $i + 1; }
print(pad("  dict set+get by key", 26) + per(clock() - $t, $NS));
