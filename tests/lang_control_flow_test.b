// ════════════════════════════════════════════════════════════════════════
//  lang_control_flow_test.b — return, break and continue through every
//  construct that can hold them.
//
//  These used to be C++ exceptions and are now a pending signal checked
//  between statements (docs/control-flow-architecture.md). The failure mode
//  that design has to rule out is a signal left pending, which would silently
//  stop LATER statements -- so nearly every case below also checks that the
//  code after it still runs.
// ════════════════════════════════════════════════════════════════════════

$R = {"pass": 0, "fail": 0};
def eq($got, $want, $what) {
    if ($got == $want) { $R["pass"] = $R["pass"] + 1; }
    else { $R["fail"] = $R["fail"] + 1; print("  FAIL: " + $what + " -- got " + str($got) + ", wanted " + str($want)); }
}

print("── return ────────────────────────────────────────────────────────");

def early($x) {
    if ($x > 0) { return "positive"; }
    return "not positive";
}
eq(early(1), "positive", "return inside if");
eq(early(0 - 1), "not positive", "return after an if that did not return");

def elseReturn($x) {
    if ($x > 0) { $y = 1; } else { return "else"; }
    return "after";
}
eq(elseReturn(0), "else", "return inside else");
eq(elseReturn(1), "after", "and past it when else is not taken");

def implicit($x) { $y = $x * 2; $y + 1; }
eq(implicit(5), 11, "no return: the last statement's value, as before");
def emptyReturn() { return; }
eq(emptyReturn(), null, "a bare return is null");
def noBody() { }
eq(noBody(), null, "an empty body is null");

def fromWhile() {
    $i = 0;
    while (true) { $i = $i + 1; if ($i == 7) { return $i; } }
    return 0 - 1;
}
eq(fromWhile(), 7, "return from inside a while");

def fromFor() {
    for ($i = 0; $i < 100; $i = $i + 1) { if ($i == 4) { return $i * 10; } }
    return 0 - 1;
}
eq(fromFor(), 40, "return from inside a C-style for");

def fromEach($xs) {
    each ($x in $xs) { if ($x > 2) { return $x; } }
    return null;
}
eq(fromEach([1, 2, 3, 4]), 3, "return from inside each");
eq(fromEach([1]), null, "and past it when nothing matched");

def fromDictEach($d) {
    each ($k, $v in $d) { if ($v == 2) { return $k; } }
    return null;
}
eq(fromDictEach({"a": 1, "b": 2}), "b", "return from inside each over a dict");

def fromNested() {
    $i = 0;
    while ($i < 5) {
        $j = 0;
        while ($j < 5) {
            if ($i * $j == 6) { return [$i, $j]; }
            $j = $j + 1;
        }
        $i = $i + 1;
    }
    return null;
}
eq(fromNested(), [2, 3], "return from two loops deep");

def fromSwitch($x) {
    switch ($x) {
        case 1 { return "one"; }
        case 2 { return "two"; }
        default { return "many"; }
    }
    return "unreachable";
}
eq(fromSwitch(2), "two", "return from a switch case");
eq(fromSwitch(9), "many", "and from its default");

def fromTry() {
    try { return "try"; } catch ($e) { return "catch"; }
    return "after";
}
eq(fromTry(), "try", "return inside try is not caught");
def fromCatch() {
    try { throw "boom"; } catch ($e) { return "caught " + $e; }
    return "after";
}
eq(fromCatch(), "caught boom", "return inside catch");
def afterTry() {
    try { $x = 1; } catch ($e) { return "catch"; }
    return "after";
}
eq(afterTry(), "after", "a try that did not return leaves nothing pending");

def recurse($n) { if ($n <= 1) { return 1; } return $n * recurse($n - 1); }
eq(recurse(10), 3628800, "recursion returns through every frame");

def outer() {
    $inner = def($x) { return $x + 1; };
    $a = $inner(1);
    $b = $inner(10);
    return $a + $b;
}
eq(outer(), 13, "a closure's return is consumed by its own call");

def twoCalls() { return early(1) + " and " + early(0); }
eq(twoCalls(), "positive and not positive", "two returning calls in one expression");

class CfBox {
    def init($v) { $this.v = $v; }
    def get() { if ($this.v == null) { return "none"; } return $this.v; }
    def loop() { $i = 0; while (true) { $i = $i + 1; if ($i == 3) { return $i; } } }
}
$box = new CfBox(5);
eq($box.get(), 5, "return from a method");
eq($box.loop(), 3, "return from a loop in a method");
eq(new CfBox(null).get(), "none", "an early return in a method");

print("── break and continue ────────────────────────────────────────────");

$out = [];
$i = 0;
while ($i < 10) {
    $i = $i + 1;
    if ($i % 2 == 0) { continue; }
    if ($i > 7) { break; }
    push($out, $i);
}
eq($out, [1, 3, 5, 7], "continue and break in a while");
eq($i, 9, "and the loop stopped where break said");

$out = [];
for ($k = 0; $k < 10; $k = $k + 1) {
    if ($k % 3 != 0) { continue; }
    push($out, $k);
}
eq($out, [0, 3, 6, 9], "continue in a for still runs the update");

$out = [];
each ($v in [1, 2, 3, 4, 5, 6]) {
    if ($v == 2) { continue; }
    if ($v == 5) { break; }
    push($out, $v);
}
eq($out, [1, 3, 4], "continue and break in each");

$out = [];
$i = 0;
while ($i < 3) {
    $i = $i + 1;
    $j = 0;
    while ($j < 3) {
        $j = $j + 1;
        if ($j == 2) { break; }
        push($out, [$i, $j]);
    }
}
eq($out, [[1, 1], [2, 1], [3, 1]], "break leaves only the inner loop");

$out = [];
$i = 0;
while ($i < 5) {
    $i = $i + 1;
    switch ($i) {
        case 2 { continue; }
        case 4 { break; }
        default { push($out, $i); }
    }
}
eq($out, [1, 3], "continue and break inside a switch act on the loop around it");

$out = [];
$i = 0;
while ($i < 5) {
    $i = $i + 1;
    try {
        if ($i == 2) { continue; }
        if ($i == 4) { break; }
        push($out, $i);
    } catch ($e) { push($out, "caught"); }
}
eq($out, [1, 3], "continue and break inside try are not caught");

$n = 0;
$i = 0;
while ($i < 1000) { $i = $i + 1; if ($i % 2 == 0) { continue; } $n = $n + 1; }
eq($n, 500, "a thousand iterations, half of them continued");

// Legacy behaviour, kept on purpose: a break in a function but outside any
// loop in it acts on the CALLER's loop (docs/control-flow-architecture.md).
def breaker() { break; }
$i = 0;
while ($i < 10) { $i = $i + 1; if ($i == 3) { breaker(); } }
eq($i, 3, "a break escaping a function still ends the caller's loop");

print("── nothing is left pending ───────────────────────────────────────");

// After each construct above, the statements that follow ran -- that is what
// every "after" and every second assertion checks. These check it at the top
// level and across calls in one statement.
$after = 0;
early(1);
$after = $after + 1;
fromWhile();
$after = $after + 1;
fromSwitch(1);
$after = $after + 1;
eq($after, 3, "top-level statements after returning calls all run");
eq([early(1), early(0), fromEach([5])], ["positive", "not positive", 5], "returning calls inside a list literal");

print("── a `for` loop runs as long as its condition does ───────────────");

// [found] evalFor carried `int safety = 0;` and looped only while
// `cond && safety < 100000`, so a C-style `for` STOPPED after 100,000
// iterations -- with no error, no warning and no diagnostic of any kind. The
// loop simply ended and the program carried on with a partial result. Nothing
// else in the language does this: `while` has no cap and `each` has no cap.
//
// A silent cap is worse than no cap AND worse than an error, because it turns
// an infinite loop -- which is obvious -- into a wrong answer, which is not.
// On a pass over a million training rows it would quietly drop nine tenths of
// the data and report success.
//
// 250,000 is deliberately just over twice the old limit, so the assertion
// fails loudly at exactly 100000 if the cap ever comes back.
$n = 0;
for ($i = 0; $i < 250000; $i = $i + 1) { $n = $n + 1; }
eq($n, 250000, "a for loop past 100,000 iterations runs every one of them");

// The same count through `while`, which never had the cap: the two forms must
// agree, which is the property the cap broke.
$m = 0;
$j = 0;
while ($j < 250000) { $m = $m + 1; $j = $j + 1; }
eq($m, $n, "for and while agree on the iteration count");

// break and continue still work past the old limit, so removing the cap did
// not remove the ways a for loop is SUPPOSED to end early.
$k = 0;
for ($i = 0; $i < 250000; $i = $i + 1) { if ($i == 120000) { break; } $k = $k + 1; }
eq($k, 120000, "break still ends a for loop past the old cap");

$c = 0;
for ($i = 0; $i < 150000; $i = $i + 1) { if ($i < 100000) { continue; } $c = $c + 1; }
eq($c, 50000, "continue still skips, and the iterations past the old cap happen");

print("── a reused loop scope is still a fresh binding each turn ────────");

// The loop body scope is now REUSED across iterations instead of being
// allocated afresh (Environment::resetScope, docs/interpreter-performance.md
// §7.2). That is only correct if two things hold, and these are them:
//   1. a declaration in the body does not survive into the next iteration;
//   2. a closure made in the body captures ITS OWN binding, not one shared
//      with every other iteration -- which is why reuse is conditional on
//      use_count() == 1, so a captured scope is never recycled.
$seen = [];
$iter = 0;
while ($iter < 3) {
    number $fresh = $iter * 10;
    append($seen, $fresh);
    $iter = $iter + 1;
}
eq($seen, [0, 10, 20], "a body-local declaration is fresh on every iteration");

// Closures. If a captured scope were recycled, all three would report the
// value the last iteration left behind.
$fns = [];
$q = 0;
while ($q < 3) {
    number $captured = $q;
    append($fns, def() { return $captured; });
    $q = $q + 1;
}
eq([$fns[0](), $fns[1](), $fns[2]()], [0, 1, 2], "while: a closure per iteration keeps its own binding");

$gns = [];
for ($g = 0; $g < 3; $g = $g + 1) {
    number $cg = $g * 2;
    append($gns, def() { return $cg; });
}
eq([$gns[0](), $gns[1](), $gns[2]()], [0, 2, 4], "for: a closure per iteration keeps its own binding");

$hns = [];
each ($h in [7, 8, 9]) {
    number $ch = $h;
    append($hns, def() { return $ch; });
}
eq([$hns[0](), $hns[1](), $hns[2]()], [7, 8, 9], "each: a closure per iteration keeps its own binding");

// A body-local must not be visible after the loop: an emptied scope is the
// whole point, and a reused one that kept its bindings would leak them.
$leaked = "still unset";
try { $leaked = $inner; } catch ($e) { $leaked = "gone"; }
$z = 0;
while ($z < 2) { number $inner = 5; $z = $z + 1; }
$after_loop = "still unset";
try { $after_loop = $inner; } catch ($e) { $after_loop = "gone"; }
eq($after_loop, "gone", "a body-local does not leak out of the loop");

// Nesting: an inner loop's scope and an outer loop's scope are different
// objects even though both come from the same pool.
$pairs = [];
$a = 0;
while ($a < 2) {
    number $outer = $a;
    $b = 0;
    while ($b < 2) {
        number $inner2 = $b;
        append($pairs, $outer * 10 + $inner2);
        $b = $b + 1;
    }
    $a = $a + 1;
}
eq($pairs, [0, 1, 10, 11], "a nested loop does not share its parent's body scope");

// An `if` body is a pooled scope too, and recursion means several of them are
// live at once. fib() both recurses and branches, so a pool that handed the
// same scope to two live frames would corrupt this immediately.
def fibc($n) { if ($n < 2) { return $n; } return fibc($n - 1) + fibc($n - 2); }
eq(fibc(15), 610, "recursion through pooled if-scopes is correct");

print("");
print("Passed: " + str($R["pass"]) + "   Failed: " + str($R["fail"]));
if ($R["fail"] == 0) { print("RESULT: ALL GREEN"); } else { print("RESULT: FAILURES"); }
