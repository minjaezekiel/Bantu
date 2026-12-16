// ════════════════════════════════════════════════════════════════════════
//  arctic_surface_test.b — the three capabilities arctic could not reach.
//
//  WHY A SEPARATE SUITE, AND WHY A BANTU ONE. The shell gate
//  (tests/package_surface_test.sh) diffs the kernels a binary registers
//  against the names arctic.b mentions. That catches a kernel nobody mentions
//  at all, which is how col_case and col_group_ids were found -- and it is NOT
//  reachability. arctic is a Series/DataFrame API, so a mention can be an
//  internal use that exposes nothing: `col_where` is mentioned by Series.clip,
//  which pins values to bounds with it, so the name diff called it covered
//  while `Series` had no conditional method of any kind.
//
//  A name diff cannot tell those apart. Only calling the public API can. So
//  the gate checks that nothing is forgotten and this suite checks that what
//  is there WORKS, through the package, the way a caller reaches it.
//
//  arctic-suite/DECISIONS.md A9.
//  Run:  build/bantu run tests/arctic_surface_test.b
// ════════════════════════════════════════════════════════════════════════

include "../arctic/arctic.b" as pd;

$R = {"pass": 0, "fail": 0};
def eq($got, $want, $name) {
    if (str($got) == str($want)) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $name);
        print("          got:  " + str($got));
        print("          want: " + str($want));
    }
}
def ok($cond, $name) {
    if ($cond) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
    else { $R.fail = $R.fail + 1; print("  FAIL  " + $name); }
}
def raises($fn, $name) {
    try { $fn(); $R.fail = $R.fail + 1; print("  FAIL  " + $name + " (did not raise)"); }
    catch ($e) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
}

print("========================================");
print("  arctic - the public surface over col_case, col_where, col_group_ids");
print("========================================");

$df = pd.dataframe({
    "region": ["east", "west", "east", "north", "west"],
    "score":  [90, 85, 72, 50, 95],
    "amount": [10.0, 20.0, 30.0, 40.0, 50.0]
}, null);
$score = $df.get("score");

// ── case_when: if / else if / else, per row ─────────────────────────────────
print("");
print("== case_when ==");
$grade = pd.case_when([
    $score.ge(90), "A",
    $score.ge(80), "B",
    $score.ge(70), "C"
], "F");
eq($grade.to_list(), "[A, B, C, F, A]", "three branches and an else, in order");
eq($grade.len(), 5, "one value per row, not one per branch");
ok($grade.dtype() != null, "the result is a real column with a dtype (" + str($grade.dtype()) + ")");
eq($grade.alias("grade").name, "grade", "and it can be renamed for attaching");
eq($df.with_column("grade", $grade).columns(), "[region, score, amount, grade]",
   "a case_when result goes back on the frame as a column");

// The FIRST matching branch wins, which is what makes it else-if and not a
// set of independent masks. Overlapping branches prove the order matters.
eq(pd.case_when([$score.ge(70), "pass", $score.ge(90), "top"], "fail").to_list(),
   "[pass, pass, pass, fail, pass]",
   "the FIRST matching branch wins, so an overlapped later branch never fires");

// Values may be columns, not only scalars: the branch can select per row.
eq(pd.case_when([$score.ge(90), $df.get("amount"), $score.ge(80), 0.0], 0.0 - 1.0).to_list(),
   "[10, 0, -1, -1, 50]",
   "a branch VALUE may itself be a Series, chosen per row");

// A null condition is not a satisfied condition (A9). This is the decision,
// asserted rather than inherited.
$withNull = pd.series("s", [90, null, 72], "i64");
eq(pd.case_when([$withNull.ge(80), "A"], "F").to_list(), "[A, F, F]",
   "a NULL in the mask takes the otherwise branch -- not A, and not null");

raises(def() { return pd.case_when([$score.ge(90), "A", $score.ge(80)], "F"); },
       "an odd number of entries is refused by name");
raises(def() { return pd.case_when([], "F"); }, "an empty pair list is refused");
raises(def() { return pd.case_when(null, "F"); }, "a null pair list is refused");

// ── Series.where ────────────────────────────────────────────────────────────
print("");
print("== Series.where ==");
eq($score.where($score.gt(80), 0).to_list(), "[90, 85, 0, 0, 95]",
   "keep mine where the mask is true, take theirs where it is false");
eq($score.where($score.gt(80), 0).name, "score", "and the name is preserved");
eq($score.where($score.gt(1000), 7).to_list(), "[7, 7, 7, 7, 7]",
   "an all-false mask takes the other value everywhere");
eq($score.where($score.gt(0), 7).to_list(), "[90, 85, 72, 50, 95]",
   "an all-true mask changes nothing");
// $other may be a Series, so where() composes two columns row by row.
eq($score.where($score.ge(85), $df.get("amount")).to_list(), "[90, 85, 30, 40, 95]",
   "the other side may be a Series, chosen per row");

// where() is the two-branch case of case_when, and the two must agree.
eq($score.where($score.gt(80), 0).to_list(),
   pd.case_when([$score.gt(80), $score], 0).to_list(),
   "where is exactly the two-branch case_when");

// ── GroupBy.ngroup ──────────────────────────────────────────────────────────
print("");
print("== GroupBy.ngroup ==");
$g = $df.groupby(["region"]).ngroup();
eq($g.to_list(), "[0, 1, 0, 2, 1]", "a group number per ROW, numbered by first appearance");
eq($g.len(), $df.height(), "one value per row of the frame, not one per group");
eq($df.with_column("g", $g).columns(), "[region, score, amount, g]",
   "and it lines up with the frame, so it attaches as a column");

// Several key columns make a composite group.
$df2 = pd.dataframe({
    "a": ["x", "x", "y", "y", "x"],
    "b": [1, 1, 2, 3, 2]
}, null);
eq($df2.groupby(["a", "b"]).ngroup().to_list(), "[0, 0, 1, 2, 3]",
   "two key columns group on the PAIR, not on either alone");
eq($df2.groupby(["a"]).ngroup().to_list(), "[0, 0, 1, 1, 0]",
   "and one key column groups on it alone");

// The group count agrees with what size() reports, which is the cross-check
// that ngroup is numbering the same grouping the aggregations use.
$sizes = $df.groupby(["region"]).size();
$maxId = 0;
each ($v in $g.to_list()) { if ($v > $maxId) { $maxId = $v; } }
eq($maxId + 1, $sizes.height(),
   "the highest group number plus one equals the number of groups size() finds");

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
