// ════════════════════════════════════════════════════════════════════════
//  numba_conv2d_test.b — the direct convolution kernel.
//
//  Design: docs/generative-architecture.md G2a, written before the code.
//
//  THE CENTRAL CLAIM IS BIT-IDENTITY, not a tolerance. `nd_conv2d` never
//  materialises im2col's [N·OH·OW, Cin·kh·kw] column matrix -- 151 MB written
//  and read back to perform 1.21 GFLOP at a 32→32 64×64 batch-16 layer -- and
//  it is nevertheless expected to produce the SAME BYTES as
//  im2col + matmul + reshape + permute.
//
//  That is possible because im2col+GEMM sums each output over
//  k = ci·KH·KW + kh·KW + kw monotonically ascending, and the kernel's loops
//  are ci, then kh, then kw. So the only thing that changes is whether the
//  operand is materialised, not the order it is summed in.
//
//  Why it matters that this is exact rather than close:
//
//    * no trained number moves. The MNIST CNN's 98.98% stands without
//      retraining, and a saved checkpoint still predicts bit-identically;
//    * a tolerance loose enough to pass is loose enough to hide a transposed
//      weight. K69 and K70 are both cases where a plausible wrong answer
//      passed a tolerance;
//    * it is checked against something that already exists and is already
//      gated, rather than against a second implementation written for the test.
//
//  Run:  bantu run tests/numba_conv2d_test.b
// ════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;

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
def raises($fn, $name) {
    try { $fn(); $R.fail = $R.fail + 1; print("  FAIL  " + $name + " (did not raise)"); }
    catch ($e) { $R.pass = $R.pass + 1; print("  ok    " + $name); }
}
def section_threw($name, $e) {
    $R.fail = $R.fail + 1;
    print("  FAIL  SECTION THREW: " + $name + " -- " + str($e));
}
def sc($x) { return np.get(np.reshape($x, [1]), [0]); }
def bits($a) { return nd_tobytes(np.ascontiguous($a), "f64"); }

// A BIT-EQUALITY ASSERTION THAT SAYS WHY IT FAILED, because a bare
// "not bit-identical" is nearly useless when the failure only happens on
// another machine. The macOS CI runner failed exactly one of these while all
// 360 local variations passed, and with no detail in the annotation there was
// nothing to reason from.
//
// The discriminator that matters is in the first branch: if every value
// compares EQUAL yet the bytes differ, the only possible difference is the
// sign of a zero -- which would mean the signed-zero argument the kernels rest
// on (an accumulator initialised to +0.0 can never become -0.0) is wrong.
// If instead values differ by ~1 ULP it is a rounding or contraction
// difference; if they differ grossly it is a logic bug. One line tells those
// three apart, and the CI annotation carries it because it is on the FAIL line.
def bitEq($a, $b, $name) {
    if (bits($a) == bits($b)) { $R.pass = $R.pass + 1; print("  ok    " + $name); return true; }
    $R.fail = $R.fail + 1;
    $d = np.subtract($a, $b, null);
    $nne = sc(np.sum(np.not_equal($a, $b, null), null, null));
    $why = "";
    if ($nne == 0.0) {
        $why = "every value compares EQUAL but the bytes differ -- signed zeros, "
             + "so the +0.0 accumulator argument is wrong";
    }
    if ($nne != 0.0) {
        $why = str($nne) + " values differ, max |diff| " + str(sc(np.max(np.abs($d), null, null)))
             + ", max |a| " + str(sc(np.max(np.abs($a), null, null)));
    }
    print("  FAIL  " + $name + " -- " + $why);
    return false;
}

// ── the reference: the composed path, exactly as btorch's conv2d used to ────
// im2col, matmul against the reshaped weight, reshape, permute. This is not a
// reimplementation written for the test -- it is the path that shipped, whose
// every piece is gated elsewhere (nd_im2col and nd_col2im in
// numba_manip_test.b, nd_matmul in numba_linalg_test.b).
def composed($x, $w, $g) {
    $xs = np.shape($x);
    $ws = np.shape($w);
    $o = np.to_list(nd_conv_outsize($xs[2], $xs[3], $ws[2], $ws[3],
                                    $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]));
    $cols = nd_im2col($x, $ws[2], $ws[3], $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]);
    $wmat = np.reshape($w, [$ws[0], $ws[1] * $ws[2] * $ws[3]]);
    $out = np.matmul($cols, np.transpose($wmat, null));
    $out = np.reshape($out, [$xs[0], $o[0], $o[1], $ws[0]]);
    return np.ascontiguous(np.transpose($out, [0, 3, 1, 2]));
}
def direct($x, $w, $g) {
    return nd_conv2d($x, $w, $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]);
}

// ── the backward references, equally not written for the test ───────────────
// These two ARE the path btorch's conv2d backward used until G2b: dW = Gᵀ·cols
// and dX = col2im(G·Wmat), with G laid out [N·OH·OW, Cout]. Every piece is
// gated elsewhere, and nd_col2im's adjointness to nd_im2col is asserted over
// eight geometries in numba_manip_test.b.
def _gmat($gr, $ws) {
    $gs = np.shape($gr);
    return np.reshape(np.ascontiguous(np.transpose($gr, [0, 2, 3, 1])),
                      [$gs[0] * $gs[2] * $gs[3], $ws[0]]);
}
def comp_dw($x, $w, $gr, $g) {
    $ws = np.shape($w);
    $cols = nd_im2col($x, $ws[2], $ws[3], $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]);
    return np.reshape(np.matmul(np.transpose(_gmat($gr, $ws), null), $cols), $ws);
}
def comp_dx($x, $w, $gr, $g) {
    $xs = np.shape($x);
    $ws = np.shape($w);
    $wmat = np.reshape($w, [$ws[0], $ws[1] * $ws[2] * $ws[3]]);
    return nd_col2im(np.matmul(_gmat($gr, $ws), $wmat), $xs, $ws[2], $ws[3],
                     $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]);
}
def dirw($x, $w, $gr, $g) {
    $ws = np.shape($w);
    return nd_conv2d_dw($gr, $x, $ws[2], $ws[3],
                        $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]);
}
def dirx($x, $w, $gr, $g) {
    return nd_conv2d_dx($gr, $w, np.shape($x),
                        $g[0], $g[1], $g[2], $g[3], $g[4], $g[5]);
}

print("========================================");
print("  numba — nd_conv2d, the direct convolution");
print("========================================");

print("");
print("== BIT-IDENTICAL to im2col + matmul, over every geometry ==");
try {
np.seed(3);
// [name, x shape, w shape, [sh, sw, ph, pw, dh, dw]]
$cases = [
    ["3x3 stride 1, no padding", [2, 3, 8, 8],   [4, 3, 3, 3], [1, 1, 0, 0, 1, 1]],
    // PADDING IS THE CASE THAT MATTERS MOST for the one documented deviation:
    // gemmContigT skips a multiply when the left operand is exactly 0.0, which
    // is every padded position, and the kernel skips the out-of-range READ
    // instead. Identical unless an operand is inf or NaN, and this is where
    // those zeros live.
    ["3x3 stride 1, padding 1", [2, 3, 8, 8],    [4, 3, 3, 3], [1, 1, 1, 1, 1, 1]],
    ["5x5 stride 2, padding 2", [2, 3, 9, 9],    [5, 3, 5, 5], [2, 2, 2, 2, 1, 1]],
    ["3x3 dilation 2",          [1, 2, 10, 10],  [3, 2, 3, 3], [1, 1, 0, 0, 2, 2]],
    ["1x1 (a channel mix)",     [2, 6, 5, 5],    [7, 6, 1, 1], [1, 1, 0, 0, 1, 1]],
    // Asymmetric in every axis at once, because a kernel that transposed one
    // pair of them would still pass every square case above.
    ["2x3, stride 1x2, pad 1x0", [2, 3, 7, 9],   [4, 3, 2, 3], [1, 2, 1, 0, 1, 1]],
    ["3x3 pad 1, dilation 2",   [2, 3, 11, 11],  [4, 3, 3, 3], [1, 1, 1, 1, 2, 2]],
    ["7x7 stride 3, pad 3",     [2, 4, 15, 15],  [6, 4, 7, 7], [3, 3, 3, 3, 1, 1]],
    // A single output pixel: the degenerate case where OH = OW = 1.
    ["kernel == input",         [2, 3, 5, 5],    [4, 3, 5, 5], [1, 1, 0, 0, 1, 1]],
    // Stride larger than the kernel, so some input columns are read by no
    // output at all -- which a bounds bug would either skip or double-count.
    ["2x2 stride 3",            [2, 3, 12, 12],  [3, 3, 2, 2], [3, 3, 0, 0, 1, 1]]
];
$i = 0;
while ($i < len($cases)) {
    $c = $cases[$i];
    $x = np.randn($c[1], 0.0, 1.0);
    $w = np.randn($c[2], 0.0, 1.0);
    $a = composed($x, $w, $c[3]);
    $b = direct($x, $w, $c[3]);
    eq(np.shape($b), np.shape($a), $c[0] + ": the shape matches");
    ok(bits($a) == bits($b), $c[0] + ": BIT-IDENTICAL");
    $i = $i + 1;
}
} catch ($e) { section_threw("bit-identity", $e); }

print("");
print("== the answer does not move with the thread count ==");
try {
// parallel.hpp's contract: the partition is a function of the SHAPE alone, and
// each (n, co) plane writes output no other plane touches. So the result must be
// byte-identical at every thread count -- not merely close, which is the same
// standard nd_matmul is held to.
np.seed(17);
$x = np.randn([6, 8, 20, 20], 0.0, 1.0);
$w = np.randn([8, 8, 3, 3], 0.0, 1.0);
$g = [1, 1, 1, 1, 1, 1];
$ref = null;
$counts = [1, 2, 3, 4, 8, nd_hardware_threads()];
$i = 0;
while ($i < len($counts)) {
    nd_set_threads($counts[$i]);
    $got = bits(direct($x, $w, $g));
    if ($ref == null) { $ref = $got; }
    else {
        ok($got == $ref, str($counts[$i]) + " threads gives byte-identical output");
    }
    $i = $i + 1;
}
nd_set_threads(1);
ok(bits(direct($x, $w, $g)) == $ref,
   "and back at one thread it is still the same bytes");
// And it still equals the composed path at every count, which is the stronger
// statement: threading did not move it away from the reference either.
nd_set_threads(nd_hardware_threads());
ok(bits(direct($x, $w, $g)) == bits(composed($x, $w, $g)),
   "threaded, it still matches im2col + matmul bit for bit");
nd_set_threads(1);
} catch ($e) { section_threw("thread invariance", $e); }

print("");
print("== hand-computable cases ==");
try {
// A reference that shares nothing with either implementation: a 2x2 kernel of
// ones over a 3x3 ramp is the sum of each 2x2 window.
$x = np.reshape(np.arange(1.0, 10.0, 1.0), [1, 1, 3, 3]);   // 1..9
$w = np.ones([1, 1, 2, 2], "f64");
$y = nd_conv2d($x, $w, 1, 1, 0, 0, 1, 1);
eq(np.to_list($y), [[[[12, 16], [24, 28]]]],
   "a 2x2 box filter over 1..9 is the four window sums, by hand");
// A 1x1 kernel is a scalar multiply, so the whole output is checkable at once.
$x2 = np.reshape(np.arange(0.0, 8.0, 1.0), [1, 2, 2, 2]);
$w2 = np.reshape(nd([3.0, 0.0 - 1.0], "f64"), [1, 2, 1, 1]);
eq(np.to_list(nd_conv2d($x2, $w2, 1, 1, 0, 0, 1, 1)),
   [[[[0 - 4, 0 - 2], [0, 2]]]],
   "a 1x1 kernel is a per-channel weighted sum: 3*ch0 - ch1");
// Padding, where the border output must see the zeros and nothing else.
$x3 = np.ones([1, 1, 2, 2], "f64");
$y3 = nd_conv2d($x3, np.ones([1, 1, 3, 3], "f64"), 1, 1, 1, 1, 1, 1);
eq(np.to_list($y3), [[[[4, 4], [4, 4]]]],
   "a 3x3 box over a padded 2x2 of ones sees exactly the four real cells");
eq(np.shape($y3), [1, 1, 2, 2], "and padding 1 with a 3x3 keeps the size");
} catch ($e) { section_threw("hand-computable cases", $e); }

print("");
print("== the output layout is [N, Cout, OH, OW], written directly ==");
try {
// The composed path ends in permute(out, [0,3,1,2]) -- a 16 MB copy at G2's
// shape. The kernel writes the final layout, so the copy stops existing; this
// asserts the layout rather than the saving.
np.seed(5);
$x = np.randn([3, 2, 6, 7], 0.0, 1.0);
$w = np.randn([5, 2, 3, 3], 0.0, 1.0);
$y = nd_conv2d($x, $w, 1, 1, 0, 0, 1, 1);
eq(np.shape($y), [3, 5, 4, 5], "N, Cout, OH, OW in that order");
ok(np.is_contiguous($y),
   "and the result is C-contiguous, so nothing downstream has to copy it");
// Channel co of the output depends only on weight row co -- which a layout
// mix-up between Cout and the spatial axes would break.
$one = nd_conv2d($x, np.reshape(np.take($w, np.astype(nd([2.0], "f64"), "i64"), 0),
                                [1, 2, 3, 3]), 1, 1, 0, 0, 1, 1);
ok(bits(np.slice($y, [[0, 3, 1], [2, 3, 1], [0, 4, 1], [0, 5, 1]])) == bits($one),
   "output channel 2 equals the convolution with weight row 2 alone");
} catch ($e) { section_threw("the output layout", $e); }

print("");
print("== what it refuses ==");
try {
$x = np.randn([2, 3, 8, 8], 0.0, 1.0);
$w = np.randn([4, 3, 3, 3], 0.0, 1.0);
raises(def() { return nd_conv2d($x); }, "a missing weight is refused");
raises(def() { return nd_conv2d(np.randn([3, 8, 8], 0.0, 1.0), $w); },
       "a 3-d input is refused by name");
raises(def() { return nd_conv2d($x, np.randn([4, 3, 3], 0.0, 1.0)); },
       "a 3-d weight is refused");
raises(def() { return nd_conv2d($x, np.randn([4, 5, 3, 3], 0.0, 1.0)); },
       "a channel-count mismatch is refused, naming both counts");
raises(def() { return nd_conv2d($x, $w, 0.0 - 1.0, 1, 0, 0, 1, 1); },
       "a negative stride is refused");
raises(def() { return nd_conv2d($x, $w, 1.5, 1, 0, 0, 1, 1); },
       "a fractional stride is refused");
raises(def() { return nd_conv2d($x, $w, 1, 1, 0, 0, 1, 99); },
       "a kernel dilated beyond the padded input is refused rather than "
       + "returning an empty array -- and the message is convGeom's, so it is "
       + "the same refusal nd_im2col gives");
// Recorded rather than discovered: a ninth argument is IGNORED, which is the
// arity convention nd_im2col already has (it takes up to nine and ignores a
// tenth). Writing it down here means the next person to pass one too many
// learns it from a test rather than from a wrong answer.
ok(bits(nd_conv2d($x, $w, 1, 1, 0, 0, 1, 1, 99)) == bits(nd_conv2d($x, $w, 1, 1, 0, 0, 1, 1)),
   "an extra argument past dw is ignored, as nd_im2col ignores one past its own "
   + "last -- lenient, and the same leniency rather than a new asymmetry");
} catch ($e) { section_threw("what it refuses", $e); }

print("");
print("== non-contiguous and f32 inputs still match ==");
try {
// The kernel normalises a non-contiguous or non-f64 operand to contiguous f64,
// which is what nd_im2col does too -- it always writes an f64 column matrix, so
// an f32 input is widened there before it is multiplied. Same arithmetic, so
// still bit-identical.
np.seed(23);
$big = np.randn([4, 6, 10, 12], 0.0, 1.0);
// Slicing the LAST axis is what makes a view non-contiguous: taking whole
// trailing rows off the front of axis 0 leaves the block contiguous, which is
// how this fixture was wrong the first time.
$x = np.slice($big, [[1, 3, 1], [0, 6, 1], [0, 10, 1], [0, 10, 1]]);
$w = np.randn([5, 6, 3, 3], 0.0, 1.0);
$g = [1, 1, 1, 1, 1, 1];
ok(!np.is_contiguous($x), "the sliced input really is non-contiguous");
ok(bits(direct($x, $w, $g)) == bits(composed($x, $w, $g)),
   "a non-contiguous input gives the same bytes as the composed path");
$xf = np.astype($x, "f32");
$wf = np.astype($w, "f32");
eq(np.dtype(nd_conv2d($xf, $wf, 1, 1, 1, 1, 1, 1)), "f64",
   "an f32 input produces an f64 result, as im2col's f64 column matrix does");
ok(bits(direct($xf, $wf, $g)) == bits(composed($xf, $wf, $g)),
   "and f32 operands agree with the composed path bit for bit");
} catch ($e) { section_threw("non-contiguous and f32", $e); }

print("");
print("== tier 4: G2's own shape, measured ==");
try {
// The layer generative-architecture.md G2 measured: one 32→32 convolution at
// 64x64, batch 16. Its numbers were 194 ms for 1.21 GFLOP = 6.2 GFLOP/s on 8
// threads, against plain GEMM's 31.6 on the same threads -- the gap this kernel
// exists to close.
np.seed(11);
$x = np.randn([16, 32, 64, 64], 0.0, 1.0);
$w = np.randn([32, 32, 3, 3], 0.0, 1.0);
$g = [1, 1, 1, 1, 1, 1];
$gflop = 2.0 * 16.0 * 32.0 * 64.0 * 64.0 * 32.0 * 9.0 / 1000000000.0;
nd_set_threads(nd_hardware_threads());
composed($x, $w, $g);
direct($x, $w, $g);
$t0 = clock();  $a = composed($x, $w, $g);  $tc = clock() - $t0;
$t0 = clock();  $b = direct($x, $w, $g);    $td = clock() - $t0;
print("        " + str($gflop) + " GFLOP on " + str(nd_hardware_threads())
      + " threads:  im2col+GEMM " + str($tc) + " ms (" + str($gflop / ($tc / 1000.0))
      + " GFLOP/s)   direct " + str($td) + " ms (" + str($gflop / ($td / 1000.0))
      + " GFLOP/s)   speedup " + str(1.0 * $tc / (1.0 * $td)) + "x");
ok(bits($a) == bits($b),
   "at the real shape it is still BIT-IDENTICAL, which is the point: the win is "
   + "free of any numerical cost");
ok($td < $tc,
   "and it is faster: " + str($td) + " ms against " + str($tc));
// THE SIZE OF THE WIN SCALES WITH THE THREAD COUNT, so the floor has to as
// well. A flat "> 2x" written on a 12-thread machine measured 1.748x on a
// 4-core CI runner and went red for a kernel that was working exactly as
// designed. The reason is in the win itself: the composed path is bound by
// im2col's 151 MB of write-then-read-back, so the more bandwidth there is to
// waste the more there is to save -- 1.27x at one thread, ~1.75x at four,
// 4.95x at twelve. A floor that does not know the thread count is measuring
// the machine, not the kernel.
//
// So: a floor that holds at ANY thread count, plus the strong one where there
// are enough cores to show it. Both are floors well under what was measured,
// so they report a REGRESSION rather than tracking hardware.
$T = nd_hardware_threads();
$sp = 1.0 * $tc / (1.0 * $td);
// 1.1x, not 1.2x: the single-thread figure is 1.27x, and a floor 6% under the
// measurement is a flake waiting to happen. It is still a decisive gate,
// because the regressions it has to catch are not marginal -- the first
// forward loop order was 0.27x and the two rejected dW orders were 0.70x and
// 0.50x. `$td < $tc` is asserted separately, just above.
ok($sp > 1.1,
   "by more than 1.1x at any thread count (" + str($sp) + "x on " + str($T)
   + " threads) -- the 151 MB of column matrix that is no longer written and "
   + "read back");
if ($T >= 8) {
    ok($sp > 2.5, "and by more than 2.5x on " + str($T) + " threads (" + str($sp) + "x)");
}
nd_set_threads(1);
} catch ($e) { section_threw("tier 4", $e); }

print("");
print("== nd_conv2d_dw / nd_conv2d_dx: the two BACKWARD convolutions ==");
// Design: docs/generative-architecture.md G2b, written before the code.
//
// BIT-IDENTITY IS AGAIN THE GATE, and for the backward it is NOT FREE. The
// forward got it for nothing: im2col+GEMM sums over k = ci·KH·KW + kh·KW + kw
// ascending, which is just what ci/kh/kw loops do. The backward's composed order
// had to be read off the code instead:
//
//   * dW = Gᵀ · cols contracts over row = (n, oh, ow) ascending, and (kh, kw)
//     indexes DIFFERENT accumulators which never interact -- so (kh,kw) may sit
//     anywhere in the loop nest. That free hand is what makes dW the easy one.
//   * dX does NOT agree. dcols = G · Wᵀ fixes an inner sum over `co`, and
//     col2im then adds those per-(oh,ow) results to the pixel in (oh,ow)
//     ascending order -- the co sum COMPLETED FIRST. A fast kernel wants co
//     outermost so G[n,co] streams once, and swapping those two loops changes
//     the bits. So nd_conv2d_dx runs its taps BACKWARDS (kh, kw descending,
//     which makes oh, ow ascend) and recovers the co sum in a small L1
//     accumulator.
//
// If either of those orderings is wrong the assertions below go red, which is
// the only reason to prefer a byte comparison over a tolerance here: a gradient
// that is close but regrouped is indistinguishable from one that is close but
// WRONG, and K69 and K70 are both cases where that passed.
try {
np.seed(23);
$i = 0;
while ($i < len($cases)) {
    $c = $cases[$i];
    $x  = np.randn($c[1], 0.0, 1.0);
    $w  = np.randn($c[2], 0.0, 1.0);
    $o  = np.to_list(nd_conv_outsize($c[1][2], $c[1][3], $c[2][2], $c[2][3],
                                     $c[3][0], $c[3][1], $c[3][2], $c[3][3],
                                     $c[3][4], $c[3][5]));
    $gr = np.randn([$c[1][0], $c[2][0], $o[0], $o[1]], 0.0, 1.0);
    $g  = $c[3];
    bitEq(comp_dw($x, $w, $gr, $g), dirw($x, $w, $gr, $g),
          $c[0] + ": dW BIT-IDENTICAL to matmul(Gᵀ, im2col(x))");
    bitEq(comp_dx($x, $w, $gr, $g), dirx($x, $w, $gr, $g),
          $c[0] + ": dX BIT-IDENTICAL to col2im(matmul(G, Wmat))");
    $i = $i + 1;
}
} catch ($e) { section_threw("backward bit-identity", $e); }

print("");
print("== and with the exact zeros a ReLU backward produces ==");
try {
// THIS MATTERS MORE THAN THE FORWARD'S EQUIVALENT CASE. Both gemms skip the
// multiply when the LEFT operand is exactly 0.0, and these kernels do not
// branch on it. Not skipping 0·b is bit-identical to skipping it unless b is
// inf or NaN -- the subtlety being that adding ±0.0 can only change an
// accumulator that is -0.0, and an accumulator starting at +0.0 can never
// BECOME -0.0. All four code paths start at +0.0.
//
// A post-ReLU gradient is FULL of exact zeros, so this is the common case
// rather than an edge, and a dense random gradient would never have reached it.
np.seed(29);
$x  = np.randn([3, 4, 9, 9], 0.0, 1.0);
$w  = np.randn([5, 4, 3, 3], 0.0, 1.0);
$g  = [1, 1, 1, 1, 1, 1];
$raw = np.randn([3, 5, 9, 9], 0.0, 1.0);
$gr  = np.maximum($raw, 0.0, null);           // roughly half of it exactly 0.0
// Assert the FIXTURE's own precondition first -- a gradient that turned out to
// be dense would make both assertions below pass while proving nothing (the
// standing lesson from K11's mutation batteries).
$zeros = np.sum(np.equal($gr, 0.0, null), null, null);
ok(sc($zeros) > 400.0,
   "the fixture really is mostly zeros (" + str(sc($zeros)) + " of 1215)");
bitEq(comp_dw($x, $w, $gr, $g), dirw($x, $w, $gr, $g),
      "dW is bit-identical on a relu'd gradient");
bitEq(comp_dx($x, $w, $gr, $g), dirx($x, $w, $gr, $g),
      "dX is bit-identical on a relu'd gradient");
// And with zeros in the WEIGHT too, which is the other operand nd_conv2d_dx
// skips on.
$wz = np.multiply($w, np.greater(np.randn([5, 4, 3, 3], 0.0, 1.0), 0.0, null), null);
bitEq(comp_dx($x, $wz, $gr, $g), dirx($x, $wz, $gr, $g),
      "and with half the weight exactly zero as well");
} catch ($e) { section_threw("relu zeros", $e); }

print("");
print("== the backward answers do not move with the thread count ==");
try {
// dW parallelises over (co-block, ci) and dX over (n, ci); both counts are
// functions of the shape alone, and neither touches another unit's output. dX
// specifically CANNOT go over (n, co) -- every co contributes to every ci -- so
// this is the assertion that would catch that mistake.
np.seed(31);
$x  = np.randn([6, 8, 20, 20], 0.0, 1.0);
$w  = np.randn([8, 8, 3, 3], 0.0, 1.0);
$g  = [1, 1, 1, 1, 1, 1];
$gr = np.randn([6, 8, 20, 20], 0.0, 1.0);
$rw = null; $rx = null;
$counts = [1, 2, 3, 4, 8, nd_hardware_threads()];
$i = 0;
while ($i < len($counts)) {
    nd_set_threads($counts[$i]);
    $bw = bits(dirw($x, $w, $gr, $g));
    $bx = bits(dirx($x, $w, $gr, $g));
    if ($rw == null) { $rw = $bw; $rx = $bx; }
    else {
        ok($bw == $rw, "dW: " + str($counts[$i]) + " threads, byte-identical");
        ok($bx == $rx, "dX: " + str($counts[$i]) + " threads, byte-identical");
    }
    $i = $i + 1;
}
nd_set_threads(nd_hardware_threads());
ok(bits(dirw($x, $w, $gr, $g)) == bits(comp_dw($x, $w, $gr, $g)),
   "threaded, dW still matches the composed path bit for bit");
ok(bits(dirx($x, $w, $gr, $g)) == bits(comp_dx($x, $w, $gr, $g)),
   "threaded, dX still matches the composed path bit for bit");
nd_set_threads(1);
} catch ($e) { section_threw("backward thread invariance", $e); }

print("");
print("== the backward kernels reject what they cannot do ==");
try {
$x  = np.randn([2, 3, 8, 8], 0.0, 1.0);
$w  = np.randn([4, 3, 3, 3], 0.0, 1.0);
$gr = np.randn([2, 4, 8, 8], 0.0, 1.0);
raises(def() { return nd_conv2d_dw($gr, $x, 3, 3); },
       "dw without padding: the gradient shape then disagrees");
raises(def() { return nd_conv2d_dw(np.randn([2, 4, 3, 3], 0.0, 1.0), $x, 3, 3, 1,1,1,1,1,1); },
       "dw with a gradient of the wrong OH/OW");
raises(def() { return nd_conv2d_dw(np.randn([3, 4, 8, 8], 0.0, 1.0), $x, 3, 3, 1,1,1,1,1,1); },
       "dw with a gradient of the wrong batch");
raises(def() { return nd_conv2d_dw(np.reshape($gr, [2, 4, 64]), $x, 3, 3, 1,1,1,1,1,1); },
       "dw with a 3-d gradient");
raises(def() { return nd_conv2d_dx($gr, $w, [2, 3, 8, 8]); },
       "dx without padding: the gradient shape then disagrees");
raises(def() { return nd_conv2d_dx($gr, $w, [2, 5, 8, 8], 1,1,1,1,1,1); },
       "dx where the weight's Cin disagrees with the shape");
raises(def() { return nd_conv2d_dx($gr, $w, [2, 3, 8], 1,1,1,1,1,1); },
       "dx with a 3-element shape");
raises(def() { return nd_conv2d_dx($gr, $w, "nope", 1,1,1,1,1,1); },
       "dx with a shape that is not a list");
raises(def() { return nd_conv2d_dx(np.randn([2, 9, 8, 8], 0.0, 1.0), $w, [2,3,8,8], 1,1,1,1,1,1); },
       "dx where the gradient's Cout disagrees with the weight");
raises(def() { return nd_conv2d_dw($gr, $x, 0, 3, 1,1,1,1,1,1); },
       "dw with a zero kernel height");
raises(def() { return nd_conv2d_dx($gr, $w, [2,3,8,8], 0,1,1,1,1,1); },
       "dx with a zero stride");
} catch ($e) { section_threw("backward validation", $e); }

print("");
print("== tier 4: the backward at the real shape ==");
try {
// The same layer G2 measured, now in the direction that made G2a route around
// its own forward kernel: the composed backward rebuilds `cols`, so a training
// step paid im2col's full cost anyway.
np.seed(11);
$x  = np.randn([16, 32, 64, 64], 0.0, 1.0);
$w  = np.randn([32, 32, 3, 3], 0.0, 1.0);
$gr = np.randn([16, 32, 64, 64], 0.0, 1.0);
$g  = [1, 1, 1, 1, 1, 1];
$gflop = 2.0 * 16.0 * 32.0 * 64.0 * 64.0 * 32.0 * 9.0 / 1000000000.0;
nd_set_threads(nd_hardware_threads());
comp_dw($x, $w, $gr, $g); dirw($x, $w, $gr, $g);
comp_dx($x, $w, $gr, $g); dirx($x, $w, $gr, $g);
$t0 = clock(); $a = comp_dw($x, $w, $gr, $g); $tcw = clock() - $t0;
$t0 = clock(); $b = dirw($x, $w, $gr, $g);    $tdw = clock() - $t0;
$t0 = clock(); $c = comp_dx($x, $w, $gr, $g); $tcx = clock() - $t0;
$t0 = clock(); $d = dirx($x, $w, $gr, $g);    $tdx = clock() - $t0;
print("        dW  composed " + str($tcw) + " ms (" + str($gflop / ($tcw / 1000.0))
      + " GFLOP/s)   direct " + str($tdw) + " ms (" + str($gflop / ($tdw / 1000.0))
      + " GFLOP/s)   " + str(1.0 * $tcw / (1.0 * $tdw)) + "x");
print("        dX  composed " + str($tcx) + " ms (" + str($gflop / ($tcx / 1000.0))
      + " GFLOP/s)   direct " + str($tdx) + " ms (" + str($gflop / ($tdx / 1000.0))
      + " GFLOP/s)   " + str(1.0 * $tcx / (1.0 * $tdx)) + "x");
ok(bits($a) == bits($b), "dW at the real shape is still BIT-IDENTICAL");
ok(bits($c) == bits($d), "dX at the real shape is still BIT-IDENTICAL");
ok($tdw < $tcw, "dW is faster: " + str($tdw) + " ms against " + str($tcw));
ok($tdx < $tcx, "dX is faster: " + str($tdx) + " ms against " + str($tcx));
// Floors rather than the measured figures, so these report a REGRESSION rather
// than tracking the machine -- and thread-aware, for the reason spelled out in
// the forward's gate above. Measured 11.3x and 6.4x at 12 threads; at ONE
// thread they are 1.91x and 2.04x, so 1.4x holds anywhere.
$T = nd_hardware_threads();
$spw = 1.0 * $tcw / (1.0 * $tdw);
$spx = 1.0 * $tcx / (1.0 * $tdx);
ok($spw > 1.4, "dW by more than 1.4x at any thread count (" + str($spw)
   + "x on " + str($T) + " threads)");
ok($spx > 1.4, "dX by more than 1.4x at any thread count (" + str($spx)
   + "x on " + str($T) + " threads)");
if ($T >= 8) {
    ok($spw > 4.0, "dW by more than 4x on " + str($T) + " threads (" + str($spw) + "x)");
    ok($spx > 3.0, "dX by more than 3x on " + str($T) + " threads (" + str($spx) + "x)");
}
nd_set_threads(1);
} catch ($e) { section_threw("tier 4 backward", $e); }

print("");
print("== the PACKAGE surface, not just the builtin ==");
// numba_surface_test.sh proves a wrapper is WRITTEN. It diffs names; it cannot
// tell a correct wrapper from one that drops an argument or reorders two.
// These assertions prove the wrappers are CALLABLE and that they pass what
// they were given through unchanged -- and, more importantly, that the
// defaults they exist for are the right defaults (numba-suite N46).
try {
np.seed(11);
$x = np.randn([2, 3, 8, 8], 0.0, 1.0);
$w = np.randn([4, 3, 3, 3], 0.0, 1.0);

// 1. the wrapper is the builtin, argument for argument
bitEq(np.conv2d($x, $w, 1, 1, 0, 0, 1, 1), nd_conv2d($x, $w, 1, 1, 0, 0, 1, 1),
      "np.conv2d with all eight arguments is nd_conv2d");
bitEq(np.conv2d($x, $w, 2, 2, 1, 1, 1, 1), nd_conv2d($x, $w, 2, 2, 1, 1, 1, 1),
      "np.conv2d strided and padded is nd_conv2d");

// 2. THE DEFAULTS, which are the whole reason the wrapper exists: a two-
//    argument call must mean stride 1, no padding, no dilation.
bitEq(np.conv2d($x, $w), nd_conv2d($x, $w, 1, 1, 0, 0, 1, 1),
      "np.conv2d(x, w) defaults to stride 1, pad 0, dilation 1");
bitEq(np.conv2d($x, $w, 2, 2, 1, 1), nd_conv2d($x, $w, 2, 2, 1, 1, 1, 1),
      "np.conv2d stops after padding and dilation still defaults to 1");

// 3. both backward wrappers, against the builtin and against their defaults
$y  = np.conv2d($x, $w);
$gr = np.randn(np.shape($y), 0.0, 1.0);
bitEq(np.conv2d_dw($gr, $x, 3, 3, 1, 1, 0, 0, 1, 1),
      nd_conv2d_dw($gr, $x, 3, 3, 1, 1, 0, 0, 1, 1),
      "np.conv2d_dw with every argument is nd_conv2d_dw");
bitEq(np.conv2d_dw($gr, $x, 3, 3), nd_conv2d_dw($gr, $x, 3, 3, 1, 1, 0, 0, 1, 1),
      "np.conv2d_dw(g, x, kh, kw) takes the same defaults");
bitEq(np.conv2d_dx($gr, $w, np.shape($x), 1, 1, 0, 0, 1, 1),
      nd_conv2d_dx($gr, $w, np.shape($x), 1, 1, 0, 0, 1, 1),
      "np.conv2d_dx with every argument is nd_conv2d_dx");
bitEq(np.conv2d_dx($gr, $w, np.shape($x)),
      nd_conv2d_dx($gr, $w, np.shape($x), 1, 1, 0, 0, 1, 1),
      "np.conv2d_dx(g, w, shape) takes the same defaults");

// 4. and the wrapper does not swallow the kernel's diagnosis. A layer that
//    turns "expected a 4-d input, got [3, 8, 8]" into a bare failure is worse
//    than no layer, because the caller now has to go and find the builtin.
$threw = "";
try { np.conv2d(np.randn([3, 8, 8], 0.0, 1.0), $w); }
catch ($e) { $threw = str($e); }
ok(contains($threw, "nd_conv2d") && contains($threw, "4-d"),
   "a bad shape through the wrapper still names the kernel and the reason");
} catch ($e) { section_threw("the package surface", $e); }

print("");
print("========================================");
print("  PASS: " + str($R.pass) + "   FAIL: " + str($R.fail));
print("========================================");
if ($R.fail > 0) { print("  RESULT: FAILURES PRESENT"); }
if ($R.fail == 0) { print("  RESULT: ALL GREEN"); }
