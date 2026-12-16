// ════════════════════════════════════════════════════════════════════════
//  numba_reduce_axis_test.b — reducing a STRIDED axis gives the same answer
//  as reducing a contiguous one, after the loop inversion that made it 13-17x
//  faster.
//
//  `nd_sum($m, 0)` on a 2048x2048 array took 66 ms while axis 1 took 2.4 ms --
//  a 27x asymmetry for the same data and the same number of adds, because the
//  loops were nested the wrong way round: one output at a time, each walking a
//  column with stride 2048, so every load was its own cache line and the array
//  was re-streamed once per output. The fix streams the input in memory order
//  with one accumulator per output.
//
//  THE WHOLE POINT IS THAT NOTHING CHANGED. Each output still sees its
//  elements in the same order, so:
//
//    * `Pairwise` builds the same tree with the same roundings (sum, mean);
//    * a running product multiplies in the same order (prod);
//    * first-NaN-wins still returns the same NaN (min, max).
//
//  So every assertion here is EXACT equality against the old code path -- and
//  the old path is still reachable, which is what makes that testable: the
//  inverted loops need the innermost REMAINING axis to have stride 1, so a
//  STEP-2 column slice of the same array takes the old path while the full
//  array takes the new one. Same data, same order, two implementations.
//
//  It used to be a narrow slice rather than a strided one -- the inverted loops
//  also demanded at least 8 outputs, so seven columns fell back. That width
//  guard was the defect [D3d] removed: it cost 8.4x on every array whose
//  innermost axis is narrower than eight (bkit's [features, bins, 3] histogram,
//  among others) to avoid a tiling cost that never existed. Had these
//  assertions been left as they were they would all still PASS and none of them
//  would still compare two paths -- the same tautology [K89] found in bkit's
//  PCA gate, and the reason the probe here is structural: a strided innermost
//  axis cannot be fused by construction, whatever a threshold says.
//
//  Run:  bantu run tests/numba_reduce_axis_test.b
// ════════════════════════════════════════════════════════════════════════

$R = {"pass": 0, "fail": 0};
def ok($c, $n) {
    if ($c) { $R.pass = $R.pass + 1; print("  ok    " + $n); }
    else    { $R.fail = $R.fail + 1; print("  FAIL  " + $n); }
}
// Exact, and NaN-aware: nd_equal says false for NaN == NaN, and a propagated
// NaN is exactly what several of these assertions are about.
def same($x, $y, $n) {
    if (nd_shape($x) != nd_shape($y)) {
        $R.fail = $R.fail + 1;
        print("  FAIL  " + $n + "  shape " + str(nd_shape($x)) + " vs " + str(nd_shape($y)));
        return null;
    }
    ok(nd_get(nd_all(nd_logical_or(nd_equal($x, $y, null),
        nd_logical_and(nd_isnan($x, null), nd_isnan($y, null), null), null), null, null), 0), $n);
    return null;
}

print("");
print("  numba strided-axis reductions (D3c)");
print("  ════════════════════════════════════════");
nd_seed(9091);
$nan = nd_get(nd_divide(nd_zeros([1], "f64"), 0.0, null), 0);
$inf = nd_get(nd_divide(nd_ones([1], "f64"), 0.0, null), 0);

// ── 1. sum and mean, against the old path ───────────────────────────────────
// Shapes chosen around the group-of-eight the sum path injects at level 3:
// 2048 rows is 256 whole groups, 2047 leaves a ragged tail of seven, 129 is
// sixteen groups plus one, and 13 has no whole group at all.
print("");
print("-- sum and mean: new path == old path, bit for bit --");
$shapes = [[2048, 2048], [2047, 2048], [129, 64], [128, 32], [13, 2048], [1000, 1000]];
$si = 0;
while ($si < len($shapes)) {
    $sh = $shapes[$si];
    $m  = nd_random_uniform($sh, -1.0, 1.0);
    $tag = str($sh);
    // Every other column: 7 outputs whose stride is 2, so the fused path cannot
    // take it and the generic one does. The same 7 columns of the full
    // reduction took the fused path, and each output saw its elements in the
    // same order, so the two must agree to the bit.
    $narrow = nd_slice($m, [null, [0, 14, 2]]);           // strided: old path
    same(nd_slice(nd_sum($m, 0, null, null), [[0, 14, 2]]),
         nd_sum($narrow, 0, null, null), "sum axis 0 " + $tag);
    same(nd_slice(nd_mean($m, 0, null), [[0, 14, 2]]),
         nd_mean($narrow, 0, null), "mean axis 0 " + $tag);
    // a single strided column also takes the old path, element for element
    $one = nd_sum(nd_slice($m, [null, [5, 7, 2]]), 0, null, null);
    ok(nd_get($one, 0) == nd_get(nd_sum($m, 0, null, null), 5), "sum column 5 " + $tag);
    ok(nd_shape(nd_sum($m, 0, null, null)) == [$sh[1]], "sum axis 0 shape " + $tag);
    ok(nd_shape(nd_sum($m, 0, true, null)) == [1, $sh[1]], "keepdims " + $tag);
    $si = $si + 1;
}

// ── 2. the simple accumulators ──────────────────────────────────────────────
print("");
print("-- min, max, prod, any, all: new path == old path, every dtype --");
$dts = ["f64", "f32", "i64"];
$di = 0;
while ($di < len($dts)) {
    $dt = $dts[$di];
    $m   = nd_astype(nd_multiply(nd_random_uniform([300, 97], -1.0, 1.0), 100.0, null), $dt);
    $nar = nd_slice($m, [null, [0, 14, 2]]);   // strided: the generic path
    same(nd_slice(nd_max($m, 0, null), [[0, 14, 2]]),  nd_max($nar, 0, null),  "max " + $dt);
    same(nd_slice(nd_min($m, 0, null), [[0, 14, 2]]),  nd_min($nar, 0, null),  "min " + $dt);
    same(nd_slice(nd_prod($m, 0, null, null), [[0, 14, 2]]),
         nd_prod($nar, 0, null, null), "prod " + $dt);
    same(nd_slice(nd_any($m, 0, null), [[0, 14, 2]]),  nd_any($nar, 0, null),  "any " + $dt);
    same(nd_slice(nd_all($m, 0, null), [[0, 14, 2]]),  nd_all($nar, 0, null),  "all " + $dt);
    ok(nd_dtype(nd_max($m, 0, null)) == nd_dtype(nd_max($nar, 0, null)), "max dtype " + $dt);
    ok(nd_dtype(nd_any($m, 0, null)) == "bool", "any is bool " + $dt);
    $di = $di + 1;
}
$b = nd_greater(nd_random_uniform([200, 50], -1.0, 1.0), 0.0, null);
same(nd_slice(nd_any($b, 0, null), [[0, 14, 2]]),
     nd_any(nd_slice($b, [null, [0, 14, 2]]), 0, null), "any on a bool array");
same(nd_slice(nd_all($b, 0, null), [[0, 14, 2]]),
     nd_all(nd_slice($b, [null, [0, 14, 2]]), 0, null), "all on a bool array");

// ── 3. NaN, inf and the first-NaN-wins rule ─────────────────────────────────
// The rule is "the first NaN in index order wins, with its payload". Inverting
// the loops must not turn that into "whichever NaN the tile saw first", so the
// NaNs here sit in the first row, in the middle, and in the last row.
print("");
print("-- NaN placement survives the inversion --");
$z = nd_full([40, 24], 2.0, "f64");
nd_set($z, [0, 3], $nan);
nd_set($z, [17, 5], $nan);
nd_set($z, [39, 7], $nan);
nd_set($z, [12, 9], $inf);
nd_set($z, [4, 11], 0.0 - $inf);
same(nd_slice(nd_max($z, 0, null), [[0, 14, 2]]),
     nd_max(nd_slice($z, [null, [0, 14, 2]]), 0, null), "max with NaNs in rows 0, 17 and 39");
same(nd_slice(nd_min($z, 0, null), [[0, 14, 2]]),
     nd_min(nd_slice($z, [null, [0, 14, 2]]), 0, null), "min with the same NaNs");
ok(nd_get(nd_isnan(nd_max($z, 0, null), null), 3), "a NaN in the FIRST row propagates");
ok(nd_get(nd_isnan(nd_max($z, 0, null), null), 5), "a NaN in the middle propagates");
ok(nd_get(nd_isnan(nd_max($z, 0, null), null), 7), "a NaN in the LAST row propagates");
ok(nd_get(nd_max($z, 0, null), 9) == $inf, "inf is the max");
ok(nd_get(nd_min($z, 0, null), 11) == 0.0 - $inf, "-inf is the min");
// and the contiguous extreme path, which was rewritten in the same increment:
// eight accumulators plus a NaN flag, with a rescan for the first NaN.
$cz = nd_full([24, 1000], 2.0, "f64");
nd_set($cz, [3, 0], $nan);              // first element of the row
nd_set($cz, [5, 999], $nan);            // last element
nd_set($cz, [7, 517], $nan);            // in the middle, past the blocked part
nd_set($cz, [9, 3], $inf);
$cm = nd_max($cz, 1, null);
ok(nd_get(nd_isnan($cm, null), 3), "contiguous max: a NaN at the start propagates");
ok(nd_get(nd_isnan($cm, null), 5), "contiguous max: a NaN at the end propagates");
ok(nd_get(nd_isnan($cm, null), 7), "contiguous max: a NaN in the middle propagates");
ok(nd_get($cm, 9) == $inf, "contiguous max: inf wins");
ok(nd_get($cm, 0) == 2.0, "contiguous max: a row with no NaN is unaffected");
ok(nd_get(nd_min($cz, 1, null), 0) == 2.0, "contiguous min agrees");
// every length around the block of eight, so the tail is covered
$k = 1;
$tailok = 1;
while ($k <= 20) {
    $row = nd_random_uniform([3, $k], -1.0, 1.0);
    if (nd_get(nd_max($row, 1, null), 0) != nd_get(nd_max(nd_slice($row, [[0, 1, 1], null]), null, null), 0)) {
        $tailok = 0;
    }
    $k = $k + 1;
}
ok($tailok == 1, "contiguous max agrees with the full reduction for every length 1..20");

// ── 4. more than two dimensions, and strided views ──────────────────────────
print("");
print("-- 3-D, strided views, reversed axes --");
$c = nd_random_uniform([9, 11, 37], -1.0, 1.0);
for $ax in [0, 1] {
    same(nd_slice(nd_sum($c, $ax, null, null), [null, [0, 8, 2]]),
         nd_sum(nd_slice($c, [null, null, [0, 8, 2]]), $ax, null, null),
         "3-D sum axis " + str($ax));
    same(nd_slice(nd_max($c, $ax, null), [null, [0, 8, 2]]),
         nd_max(nd_slice($c, [null, null, [0, 8, 2]]), $ax, null),
         "3-D max axis " + str($ax));
}
$v = nd_slice(nd_random_uniform([400, 400], -1.0, 1.0), [[10, 300, 3], [5, 390, 2]]);
same(nd_slice(nd_sum($v, 0, null, null), [[0, 14, 2]]),
     nd_sum(nd_slice($v, [null, [0, 14, 2]]), 0, null, null), "a strided view's sum");
same(nd_slice(nd_max($v, 0, null), [[0, 14, 2]]),
     nd_max(nd_slice($v, [null, [0, 14, 2]]), 0, null), "a strided view's max");
same(nd_slice(nd_prod($v, 0, null, null), [[0, 14, 2]]),
     nd_prod(nd_slice($v, [null, [0, 14, 2]]), 0, null, null), "a strided view's prod");
// a reversed axis has a negative stride, which the new path declines; it must
// still produce the old answer through the old code.
$rev = nd_slice(nd_random_uniform([100, 40], -1.0, 1.0), [[99, 0 - 1, 0 - 1], null]);
same(nd_slice(nd_sum($rev, 0, null, null), [[0, 14, 2]]),
     nd_sum(nd_slice($rev, [null, [0, 14, 2]]), 0, null, null), "a reversed axis still agrees");

// ── 4b. the accumulators that carry more than one number ────────────────────
// var and std (Welford's mean and m2), argmin/argmax (the extremum and its
// index), ptp (the low and the high) and count_nonzero went down the same
// inverted loops. Welford's count is not per-output state -- every accumulator
// in a tile has been fed the same number of elements -- which is the same
// observation the sum path's shared carry depth rests on.
print("");
print("-- var, std, argmin, argmax, ptp, count_nonzero --");
$dts2 = ["f64", "f32", "i64"];
$dj = 0;
while ($dj < len($dts2)) {
    $dt = $dts2[$dj];
    $m   = nd_astype(nd_multiply(nd_random_uniform([300, 97], -1.0, 1.0), 100.0, null), $dt);
    $nar = nd_slice($m, [null, [0, 14, 2]]);   // strided: the generic path
    same(nd_slice(nd_var($m, 0, null, null), [[0, 14, 2]]), nd_var($nar, 0, null, null), "var " + $dt);
    same(nd_slice(nd_var($m, 0, null, 1.0), [[0, 14, 2]]), nd_var($nar, 0, null, 1.0), "var ddof=1 " + $dt);
    same(nd_slice(nd_std($m, 0, null, null), [[0, 14, 2]]), nd_std($nar, 0, null, null), "std " + $dt);
    same(nd_slice(nd_argmax($m, 0, null), [[0, 14, 2]]), nd_argmax($nar, 0, null), "argmax " + $dt);
    same(nd_slice(nd_argmin($m, 0, null), [[0, 14, 2]]), nd_argmin($nar, 0, null), "argmin " + $dt);
    same(nd_slice(nd_ptp($m, 0, null), [[0, 14, 2]]), nd_ptp($nar, 0, null), "ptp " + $dt);
    same(nd_slice(nd_count_nonzero($m, 0, null), [[0, 14, 2]]),
         nd_count_nonzero($nar, 0, null), "count_nonzero " + $dt);
    ok(nd_dtype(nd_argmax($m, 0, null)) == "i64", "argmax is i64 " + $dt);
    $dj = $dj + 1;
}
// The two rules argmax must keep: a tie goes to the LOWEST index, and a NaN
// wins while keeping its own index -- even over a larger value further on.
$ti = nd_full([30, 20], 5.0, "f64");
nd_set($ti, [7, 1], 9.0);
nd_set($ti, [19, 1], 9.0);
nd_set($ti, [11, 2], $nan);
nd_set($ti, [3, 3], $nan);
nd_set($ti, [25, 3], 100.0);
same(nd_slice(nd_argmax($ti, 0, null), [[0, 14, 2]]),
     nd_argmax(nd_slice($ti, [null, [0, 14, 2]]), 0, null), "argmax ties and NaNs vs the old path");
ok(nd_get(nd_argmax($ti, 0, null), 1) == 7, "a tie goes to the lowest index");
ok(nd_get(nd_argmax($ti, 0, null), 2) == 11, "a NaN takes the index where it sits");
ok(nd_get(nd_argmax($ti, 0, null), 3) == 3, "a NaN beats a later maximum");
$c2 = nd_random_uniform([9, 11, 37], -1.0, 1.0);
same(nd_slice(nd_var($c2, 1, null, null), [null, [0, 8, 2]]),
     nd_var(nd_slice($c2, [null, null, [0, 8, 2]]), 1, null, null), "3-D var axis 1");
same(nd_slice(nd_argmax($c2, 0, null), [null, [0, 8, 2]]),
     nd_argmax(nd_slice($c2, [null, null, [0, 8, 2]]), 0, null), "3-D argmax axis 0");
$v2 = nd_slice(nd_random_uniform([300, 300], -1.0, 1.0), [[3, 290, 4], [1, 290, 3]]);
same(nd_slice(nd_var($v2, 0, null, null), [[0, 14, 2]]),
     nd_var(nd_slice($v2, [null, [0, 14, 2]]), 0, null, null), "a strided view's var");

// ── 4c. the contiguous inner loops, written over the stored type ─────────────
// any, all, count_nonzero and argmin/argmax over a contiguous run used to go
// through a dtype switch and a lambda call per element. Now they are plain
// loops over T -- and any/all stop at the first element that settles the
// answer, which the old path did not.
//
// There is no narrow-slice trick here, because the contiguous path is chosen
// by the axis rather than by the width. The reference is the OTHER new path:
// reducing axis 1 of an array must equal reducing axis 0 of its transposed
// copy, which goes through the blocked driver instead. Two implementations,
// same visit order per output -- including for argmax, whose index depends on
// that order.
print("");
print("-- the contiguous any/all/count/argmax loops --");
$q  = nd_random_uniform([97, 300], -1.0, 1.0);
$qt = nd_copy(nd_transpose($q, null), null);
same(nd_argmax($q, 1, null), nd_argmax($qt, 0, null), "contiguous argmax == blocked argmax");
same(nd_argmin($q, 1, null), nd_argmin($qt, 0, null), "contiguous argmin == blocked argmin");
same(nd_count_nonzero($q, 1, null), nd_count_nonzero($qt, 0, null), "contiguous count_nonzero");
$qb  = nd_greater($q, 0.3, null);
$qbt = nd_copy(nd_transpose($qb, null), null);
same(nd_any($qb, 1, null), nd_any($qbt, 0, null), "contiguous any == blocked any");
same(nd_all($qb, 1, null), nd_all($qbt, 0, null), "contiguous all == blocked all");
// the early exit must not change an answer that is only settled at the end
$af = nd_zeros([40, 500], "bool");
$at = nd_greater(nd_ones([40, 500], "f64"), 0.0, null);
ok(nd_get(nd_any($af, 1, null), 0) == false, "any on all-false is false (nothing to exit on)");
ok(nd_get(nd_all($at, 1, null), 0) == true, "all on all-true is true");
nd_set($af, [0, 499], true);
ok(nd_get(nd_any($af, 1, null), 0) == true, "any finds a true in the LAST element");
nd_set($at, [0, 499], false);
ok(nd_get(nd_all($at, 1, null), 0) == false, "all finds a false in the LAST element");
// argmax with the NaN in each position, over a contiguous axis
$an = nd_full([5, 64], 1.0, "f64");
nd_set($an, [0, 0], $nan);
nd_set($an, [1, 63], $nan);
nd_set($an, [2, 31], $nan);
nd_set($an, [3, 7], 9.0);
ok(nd_get(nd_argmax($an, 1, null), 0) == 0, "contiguous argmax: NaN at index 0");
ok(nd_get(nd_argmax($an, 1, null), 1) == 63, "contiguous argmax: NaN at the end");
ok(nd_get(nd_argmax($an, 1, null), 2) == 31, "contiguous argmax: NaN in the middle");
ok(nd_get(nd_argmax($an, 1, null), 3) == 7, "contiguous argmax: no NaN, the max wins");
ok(nd_get(nd_argmax($an, 1, null), 4) == 0, "contiguous argmax: all equal -> index 0");
// every length 1..20, so the tail of the unrolled count loop is covered
$ci = 1;
$cok = 1;
while ($ci <= 20) {
    $row = nd_greater(nd_random_uniform([1, $ci], -1.0, 1.0), 0.0, null);
    $n1 = nd_get(nd_count_nonzero($row, 1, null), 0);
    $n2 = nd_get(nd_count_nonzero($row, null, null), 0);
    if ($n1 != $n2) { $cok = 0; }
    $ci = $ci + 1;
}
ok($cok == 1, "count_nonzero agrees with the flat count for every length 1..20");

// ── 4d. every innermost width, across the guard that was removed ([D3d]) ────
// The inverted loops used to demand an innermost remaining axis of 8 or more.
// Below that the reduction fell back to one output at a time, which is the 27x
// asymmetry this whole section exists to remove -- so the guard cost 8.4x on a
// [features, bins, 3] histogram to save a tiling cost that was never there.
// Measured on [R, 257, W] f64 over axis 1, ~41,600 elements at every width:
// 272 us at W=7 and 32 us at W=8 before; 37 and 32 after.
//
// Removing a guard is removing a code path, so each width is asserted against
// the generic one on the same data: a step-2 slice of the last axis cannot be
// fused (its innermost remaining stride is 2) whatever the width, so the two
// are reachable side by side at W = 1 as well as W = 9.
print("");
print("-- the fused path at every innermost width 1..9 --");
$wi = 1;
while ($wi <= 9) {
    // 2W channels, of which every other one is the comparison's subject.
    $a3 = nd_divide(nd_random_uniform([13, 257, 2 * $wi], 0.0 - 4.0, 4.0), 7.0, null);
    $pickSpec = [null, null, [0, 2 * $wi, 2]];
    $gen = nd_slice($a3, $pickSpec);                  // stride 2: the old path
    same(nd_slice(nd_sum($a3, 1, null, null), [null, [0, 2 * $wi, 2]]),
         nd_sum($gen, 1, null, null), "sum axis 1, innermost width " + str($wi));
    same(nd_slice(nd_mean($a3, 1, null), [null, [0, 2 * $wi, 2]]),
         nd_mean($gen, 1, null), "mean axis 1, innermost width " + str($wi));
    same(nd_slice(nd_max($a3, 1, null), [null, [0, 2 * $wi, 2]]),
         nd_max($gen, 1, null), "max axis 1, innermost width " + str($wi));
    same(nd_slice(nd_min($a3, 1, null), [null, [0, 2 * $wi, 2]]),
         nd_min($gen, 1, null), "min axis 1, innermost width " + str($wi));
    same(nd_slice(nd_count_nonzero($a3, 1, null), [null, [0, 2 * $wi, 2]]),
         nd_count_nonzero($gen, 1, null),
         "count_nonzero axis 1, innermost width " + str($wi));
    // The shape bkit's constancy test actually reduces: the count channel of a
    // [features, bins, 3] histogram is 3 wide and 257 bins deep (§17.3).
    $wi = $wi + 1;
}
// A ragged reduced axis at a narrow width -- 13 bins is no whole group of
// eight, so the sum path's tail runs with a 3-wide tile.
$rg = nd_divide(nd_random_uniform([7, 13, 6], 0.0 - 1.0, 1.0), 3.0, null);
same(nd_slice(nd_sum($rg, 1, null, null), [null, [0, 6, 2]]),
     nd_sum(nd_slice($rg, [null, null, [0, 6, 2]]), 1, null, null),
     "a ragged 13-deep reduce at width 3");

// ── 5. reducing everything, and the degenerate shapes ───────────────────────
print("");
print("-- whole-array and degenerate shapes --");
$w = nd_random_uniform([64, 64], -1.0, 1.0);
ok(nd_get(nd_sum($w, null, null, null), 0) == nd_get(nd_sum(nd_reshape($w, [4096]), null, null, null), 0),
   "reducing every axis is the flat sum");
ok(nd_shape(nd_sum(nd_random_uniform([1, 50], -1.0, 1.0), 0, null, null)) == [50],
   "one row");
ok(nd_shape(nd_sum(nd_random_uniform([50, 1], -1.0, 1.0), 0, null, null)) == [1],
   "one column");
ok(nd_get(nd_sum(nd_zeros([0, 9], "f64"), 0, null, null), 0) == 0.0,
   "an empty axis sums to the identity");

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
