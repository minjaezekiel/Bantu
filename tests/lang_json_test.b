// ════════════════════════════════════════════════════════════════════════
//  lang_json_test.b — json.stringify / json.parse, and the three ways a
//  number used to be destroyed on the way through them.
//
//  Found while designing bkit's K11 persistence, whose container is a JSON
//  header over a binary payload. The header was going to hold float
//  parameters, so the first question was whether a double survives
//  stringify -> parse. It did not, in three separate ways:
//
//    1. NaN and infinity were serialized as the platform's `nan` / `inf`,
//       which is NOT JSON -- the output did not even reparse.
//    2. The integral fast path cast to `long long` after testing only
//       `floor(x) == x`. Every integral double above 2^63 passes that, and
//       the cast is UNDEFINED BEHAVIOUR there: DBL_MAX came out as
//       -9223372036854775808, a NEGATIVE integer for a positive double.
//    3. Non-integral doubles went through `ostringstream <<`, whose default
//       precision is SIX SIGNIFICANT DIGITS. 1/3 serialized as 0.333333.
//       A lossy serializer is a contradiction in terms, and every ORM row,
//       HTTP body and PWA payload was paying it.
//
//  And on the parse side, a fourth: `std::stod` throws out_of_range whenever
//  strtod sets ERANGE -- which it does for a SUBNORMAL result, not only for
//  overflow. So 2.2250738585072014e-308, an ordinary double just below the
//  smallest normal, parsed as `null`. A number went in and nothing came out.
//
//  THE GATE IS A ROUND TRIP, not a string comparison. Asserting on the text
//  would pin an incidental formatting choice; asserting that the value comes
//  back EQUAL is the property that actually matters, and it is the one that
//  was false.
//
//  Run:  bantu run tests/lang_json_test.b
// ════════════════════════════════════════════════════════════════════════

$R = {"pass": 0, "fail": 0};
def ok($cond, $name) {
    if ($cond) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else { $R.fail = $R.fail + 1; print("  FAIL  " + $name); }
}
def eq($got, $want, $name) {
    if (str($got) == str($want)) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name + "  (got " + str($got) + ", want " + str($want) + ")");
    }
}
def section_threw($name, $e) {
    $R.fail = $R.fail + 1;
    print("  FAIL  SECTION THREW: " + $name + " -- " + str($e));
}
// The round trip, as a function, so every case is gated the same way.
def trip($v) { return json.parse(json.stringify({"v": $v})).v; }

print("========================================");
print("  json.stringify / json.parse");
print("========================================");

print("");
print("== a double survives the round trip EXACTLY ==");
try {
// Note that these cannot be checked by printing them: str() gives six
// significant digits, so str(1/3) is "0.333333" whether the round trip worked
// or not. Equality is the only honest test, which is also rule 1 of this
// project's test guidance.
$third = 1.0 / 3.0;
ok(trip($third) == $third, "1/3 comes back bit-equal (str() shows only "
                           + str($third) + ", which is why this asserts "
                           + "equality and not text)");
ok(trip(0.1) == 0.1, "0.1 comes back bit-equal");
ok(trip(1.0 / 7.0) == 1.0 / 7.0, "1/7 comes back bit-equal");
ok(trip(123456789.123456789) == 123456789.123456789,
   "a value with digits on both sides of the point comes back bit-equal");
ok(trip(0.0 - 2.5e-17) == 0.0 - 2.5e-17, "and a small negative one");
// A spread of magnitudes, because a formatter can be right in one decade and
// wrong in another.
$vals = [1.0e-300, 1.0e-100, 1.0e-10, 0.5, 1.5, 1.0e10, 1.0e100, 1.0e300];
$i = 0;
$all = true;
while ($i < len($vals)) {
    if (trip($vals[$i] * 1.0000000000000002) != $vals[$i] * 1.0000000000000002) {
        $all = false;
    }
    $i = $i + 1;
}
ok($all, "eight magnitudes from 1e-300 to 1e300, each perturbed in its last "
         + "bit, all come back bit-equal");
} catch ($e) { section_threw("the round trip", $e); }

print("");
print("== the integral fast path, and where it used to be UNDEFINED ==");
try {
// Small integers still print as integers -- that is the readable form and the
// reason the fast path exists at all.
eq(json.stringify({"i": 42}), "{\"i\":42}", "42 serializes as 42, not 42.0");
eq(json.stringify({"i": 0.0 - 7.0}), "{\"i\":-7}", "and -7 as -7");
eq(json.stringify({"i": 0.0}), "{\"i\":0}", "and zero as 0");
ok(trip(9007199254740992.0) == 9007199254740992.0,
   "2^53, the largest exactly-representable consecutive integer, round-trips");
// THE BUG. These are integral doubles above 2^63, so `floor(x) == x` is true
// and the old code cast them to long long -- undefined behaviour, which on
// x86 gives INT64_MIN. DBL_MAX came back as -9223372036854775808: a negative
// integer, from a positive double, with no error.
$dmax = 1.7976931348623157e308;
ok(trip($dmax) == $dmax,
   "DBL_MAX round-trips -- it used to serialize as -9223372036854775808, a "
   + "NEGATIVE integer for a positive double");
ok(trip(1.0e19) == 1.0e19,
   "1e19 round-trips: just above 2^63, which is exactly where the cast became "
   + "undefined");
ok(trip(1.0e25) == 1.0e25, "and 1e25");
ok(trip(0.0 - 1.0e19) == 0.0 - 1.0e19, "and -1e19");
// The boundary itself, from both sides.
ok(trip(9223372036854775000.0) == 9223372036854775000.0,
   "a value just below 2^63 round-trips");
ok(trip(18446744073709551616.0) == 18446744073709551616.0,
   "and 2^64 does too");
} catch ($e) { section_threw("the integral fast path", $e); }

print("");
print("== subnormals parse, where they used to become null ==");
try {
// std::stod throws out_of_range when strtod sets ERANGE, and strtod sets
// ERANGE for a SUBNORMAL result. The old parser caught that and returned null,
// so a perfectly ordinary small double disappeared.
$dmin = 2.2250738585072014e-308;      // the smallest NORMAL double
ok(trip($dmin) == $dmin,
   "the smallest normal double round-trips -- it used to parse as null");
ok(type(trip($dmin)) == "number", "and comes back a number, not null");
$sub = 1.0e-310;                       // genuinely subnormal
ok(type(trip($sub)) == "number",
   "a subnormal (1e-310) parses as a number rather than null");
ok(trip($sub) == $sub, "and round-trips to the same value");
ok(type(json.parse("{\"v\":5e-324}").v) == "number",
   "and so does the smallest subnormal there is, 5e-324");
} catch ($e) { section_threw("subnormals", $e); }

print("");
print("== NaN and infinity become null, which is what JSON has ==");
try {
// JSON has no syntax for either. Emitting the platform's `inf` produced output
// that was not JSON and would not reparse; `null` is what JavaScript's
// JSON.stringify does and the only conforming option. The point is that the
// output REPARSES -- a serializer whose result is unreadable is worse than one
// that loses a value, because the loss takes the whole document with it.
$inf = 1.0e308 * 10.0;
eq(json.stringify({"v": $inf}), "{\"v\":null}", "infinity serializes as null");
eq(json.stringify({"v": 0.0 - $inf}), "{\"v\":null}", "and negative infinity");
ok(type(json.parse(json.stringify({"v": $inf}))) == "dict",
   "and the result still PARSES as an object -- `inf` did not, so one "
   + "non-finite value used to destroy the entire document");
ok(json.parse(json.stringify({"a": 1, "b": $inf, "c": 2.5})).c == 2.5,
   "the fields after a non-finite one survive it");
} catch ($e) { section_threw("NaN and infinity", $e); }

print("");
print("== everything else still works ==");
try {
$s = json.stringify({"b": true, "n": null, "l": [1, 2.5, "x"], "s": "hi"});
$p = json.parse($s);
ok($p.b == true && type($p.b) == "bool", "bool round-trips as a bool");
ok(type($p.n) == "null", "null round-trips as null");
eq($p.l, [1, 2.5, "x"], "a mixed list round-trips");
eq($p.s, "hi", "and a string");
eq(json.stringify([1, 2.5, 1.0 / 3.0]), "[1,2.5,0.3333333333333333]",
   "a bare list serializes as a list");
// Nesting, and the escapes, which the number change must not have touched.
$nested = json.parse(json.stringify({"a": {"b": [0.1, 1.0 / 7.0]}}));
ok($nested.a.b[1] == 1.0 / 7.0, "a nested float survives two levels");
$esc = json.parse(json.stringify({"s": "a\"b\\c\nd\te"}));
eq($esc.s, "a\"b\\c\nd\te", "quotes, backslashes, newlines and tabs still escape");
// Malformed input still returns rather than raising -- the existing contract,
// which the parser change must not have altered.
ok(json.parse("not json") == null, "malformed input still returns null");
ok(json.parse("") == null, "and so does empty input");
} catch ($e) { section_threw("everything else", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
