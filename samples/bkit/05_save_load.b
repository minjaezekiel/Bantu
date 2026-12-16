// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/05_save_load.b — saving a fitted model, and the only test of a
//  round trip worth running.
//
//      bantu run samples/bkit/05_save_load.b
//
//  The gate is BIT-IDENTITY, not closeness. A tolerance would pass a model
//  whose coefficients reloaded to six significant digits, which is the failure
//  mode worth catching: it looks right for months and then disagrees with the
//  model that produced the numbers you published.
// ════════════════════════════════════════════════════════════════════════════

include "../../bkit/base.b" as base;
include "../../bkit/preprocess.b" as pre;
include "../../bkit/linear.b" as lin;
include "../../bkit/ensemble.b" as ens;
include "../../bkit/cluster.b" as cluster;
include "../../bkit/persist.b" as persist;

$DIR = env("HOME") + "/.bantu/datasets";
nd_seed(13);
$X = nd_random_uniform([500, 6], 0.0 - 1.0, 1.0);
$y = nd_add(nd_matmul($X, nd([1.0, 0.0 - 2.0, 0.5, 0.0, 0.25, 1.5], "f64")),
            nd_multiply(nd_random_normal([500], 0.0, 1.0, null), 0.1, null), null);
$cls = nd_astype(nd_greater($y, 0.0, null), "f64");

print("");
print("  1. save, load, and compare as BYTES");
print("  ──────────────────────────────────");
$m = lin.Ridge(0.3, true);
$m.fit($X, $y);
$path = $DIR + "/sample_ridge.btsd";
persist.save($m, $path);
$back = persist.load($path);
print("  coefficients identical: "
      + str(nd_tobytes($m.coef()) == nd_tobytes($back.coef())));
print("  predictions identical:  "
      + str(nd_tobytes($m.predict($X)) == nd_tobytes($back.predict($X))));
print("  parameters came back:   " + str($back.get_params()));
print("  and it is FITTED on arrival: " + str($back.fitted()));

print("");
print("  2. peek: what is in the file, without rebuilding it");
print("  ──────────────────────────────────────────────────");
$info = persist.peek($path);
print("  kind       " + str($info.kind));
print("  estimator  " + str($info.estimator) + " (" + str($info.task) + ")");
print("  arrays     " + str($info.entries));
print("  spec v     " + str($info.spec_version));

print("");
print("  3. a composite persists recursively");
print("  ──────────────────────────────────");
$pipe = base.Pipeline([["scale", pre.StandardScaler(true, true)],
                       ["clf",   lin.LogisticRegression(2.0, true, 200, 1.0e-8)]]);
$pipe.fit($X, $cls);
$ppath = $DIR + "/sample_pipeline.btsd";
persist.save($pipe, $ppath);
$pback = persist.load($ppath);
print("  arrays in the file: " + str(persist.peek($ppath).entries));
print("  the scaler's mean survived: "
      + str(nd_tobytes($pipe.get_step("scale").center())
            == nd_tobytes($pback.get_step("scale").center())));
print("  probabilities identical:    "
      + str(nd_tobytes($pipe.predict_proba($X)) == nd_tobytes($pback.predict_proba($X))));

print("");
print("  4. a booster: 200 rounds in one file");
print("  ───────────────────────────────────");
nd_seed(4);
$gb = ens.GradientBoostingRegressor({"n_estimators": 200, "max_depth": 6,
                                     "learning_rate": 0.1});
$gb.fit($X, $y);
$gpath = $DIR + "/sample_booster.btsd";
$t = clock();
persist.save($gb, $gpath);
$saveMs = clock() - $t;
$t = clock();
$gback = persist.load($gpath);
$loadMs = clock() - $t;
print("  " + str(len(persist.peek($gpath).entries)) + " arrays, "
      + str(filesize($gpath) / 1048576.0) + " MiB, saved in " + str($saveMs)
      + " ms, loaded in " + str($loadMs) + " ms");
print("  predictions identical: "
      + str(nd_tobytes($gb.predict($X)) == nd_tobytes($gback.predict($X))));
print("  and so are the importances: "
      + str(nd_tobytes($gb.feature_importances_(null))
            == nd_tobytes($gback.feature_importances_(null))));

print("");
print("  5. an estimator with no predict at all");
print("  ─────────────────────────────────────");
// DBSCAN labels the rows it saw and builds no model to apply to new ones, so
// its round trip is gated on the labels and the core mask instead.
$db = cluster.DBSCAN({"eps": 0.6, "min_samples": 5});
$db.fit($X, null);
$dpath = $DIR + "/sample_dbscan.btsd";
persist.save($db, $dpath);
$dback = persist.load($dpath);
print("  " + str($db.n_clusters()) + " clusters, " + str($db.n_noise()) + " noise points");
print("  labels identical:    " + str(nd_tobytes($db.labels()) == nd_tobytes($dback.labels())));
print("  core mask identical: " + str(nd_tobytes($db.core_mask()) == nd_tobytes($dback.core_mask())));

print("");
print("  6. the failure modes say what went wrong");
print("  ───────────────────────────────────────");
try {
    persist.save(lin.Ridge(1.0, true), $DIR + "/never_written.btsd");
    print("  FAIL: an unfitted estimator was saved");
} catch ($e) { print("  " + str($e)); }
try {
    persist.load($DIR + "/no_such_file.btsd");
    print("  FAIL: a missing file loaded");
} catch ($e) { print("  " + str($e)); }
print("");
