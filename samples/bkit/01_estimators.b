// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/01_estimators.b — the protocol every estimator satisfies.
//
//      bantu run samples/bkit/01_estimators.b
//
//  Needs no dataset: the data is three lines of arithmetic, because what this
//  sample is about is the SHAPE of an estimator, not what it can learn.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/base.b" as base;
include "../../bkit/linear.b" as lin;
include "../../bkit/metrics.b" as metrics;

print("");
print("  1. fit, predict, score");
print("  ──────────────────────");

// y = 3*x0 - 2*x1 + 5, exactly.
nd_seed(1);
$X = nd_random_uniform([200, 2], 0.0 - 1.0, 1.0);
$y = nd_add(nd_subtract(nd_multiply(nd_ravel(nd_slice($X, [null, [0, 1, 1]])), 3.0, null),
                        nd_multiply(nd_ravel(nd_slice($X, [null, [1, 2, 1]])), 2.0, null), null),
            5.0, null);

$m = lin.LinearRegression(true);
$m.fit($X, $y);
print("  coef        " + str(nd_to_list($m.coef())));
print("  intercept   " + str($m.intercept()));
print("  R^2         " + str($m.score($X, $y)));
print("  RMSE        " + str(metrics.root_mean_squared_error($y, $m.predict($X))));

print("");
print("  2. parameters are data, and set_params validates them");
print("  ────────────────────────────────────────────────────");
$r = lin.Ridge(1.0, true);
print("  get_params  " + str($r.get_params()));
$r.set_params({"alpha": 0.25});
print("  after set   " + str($r.get_params()));
// A bad VALUE is refused, not just a bad key -- GridSearchCV never calls a
// constructor, so this is the only place a candidate can be checked.
try {
    $r.set_params({"alpha": 0.0 - 1.0});
    print("  FAIL: a negative alpha was accepted");
} catch ($e) {
    print("  refused     " + str($e));
}
try {
    $r.set_params({"alfa": 0.5});
    print("  FAIL: a misspelled key was accepted");
} catch ($e) {
    print("  refused     " + str($e));
}

print("");
print("  3. clone() shares nothing");
print("  ─────────────────────────");
$a = lin.Ridge(0.5, true);
$a.fit($X, $y);
$b = $a.clone();
print("  original fitted " + str($a.fitted()) + ", clone fitted " + str($b.fitted()));
// Fitting the clone on different data must not touch the original.
$before = nd_tobytes($a.coef());
$b.fit($X, nd_multiply($y, 10.0, null));
print("  original coef unchanged after the clone was fitted: "
      + str($before == nd_tobytes($a.coef())));

print("");
print("  4. using an unfitted estimator raises, by name");
print("  ─────────────────────────────────────────────");
try {
    lin.Ridge(1.0, true).predict($X);
    print("  FAIL: an unfitted model predicted");
} catch ($e) { print("  " + str($e)); }

print("");
print("  5. protocol_check asserts the whole contract at once");
print("  ───────────────────────────────────────────────────");
$rep = base.protocol_check(lin.Ridge(1.0, true), $X, $y);
print("  " + str($rep));
print("");
