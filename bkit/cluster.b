// ════════════════════════════════════════════════════════════════════════════
//  bkit/cluster.b — KMeans, DBSCAN, GaussianMixture.
//
//      include "bkit/cluster.b" as cl;
//      $k = cl.KMeans({"n_clusters": 3});  $k.fit($X, null);  $k.labels();
//      $d = cl.DBSCAN({"eps": 0.5, "min_samples": 5});
//      $g = cl.GaussianMixture({"n_components": 3});
//
//  ── one GEMM per assignment step ──────────────────────────────────────────
//  ‖x − c‖² = ‖x‖² − 2 x·c + ‖c‖², so a whole assignment step is ONE matmul
//  plus two broadcasts. That is what makes k-means viable in Bantu at all: the
//  per-element work is native and the loop body is a handful of nd_* calls per
//  ITERATION rather than per point.
//
//  ‖x‖² does not depend on c, so it is dropped from the argmin entirely and
//  added back only when the inertia itself is wanted -- once per run, not once
//  per iteration.
//
//  ── seeded, and nothing carries RNG state ─────────────────────────────────
//  k-means++ and DBSCAN's tie-breaks draw from nd_seed's stream ([C4]), so a
//  fit is reproducible from the seed alone and no estimator holds a generator.
//
//  ── the quadratic form goes through the Cholesky, never Σ⁻¹ ───────────────
//  GaussianMixture needs (x−μ)ᵀ Σ⁻¹ (x−μ) and log det Σ. Both come from the
//  Cholesky factor: the form is ‖L⁻¹(x−μ)‖² and the log-determinant is twice
//  the sum of the log diagonal. Forming Σ⁻¹ costs accuracy for no gain -- the
//  same mistake as forming the Gram matrix in §6.
//
//  numba exposes no triangular solve (`nd_solve_triangular` is listed in its
//  architecture doc and does not exist -- numba N42), so this uses `nd_solve`
//  on the triangular factor: more flops than back-substitution, exact to the
//  same precision, and it still never forms the inverse, which is the property
//  that matters.
// ════════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "./base.b" as base;

// A full reduction returns a 0-d ndarray HANDLE and every handle is truthy
// (numba N41), so it has to be read out rather than used as a number.
def _scalar($x) {
    return np.get(np.reshape($x, [1]), [0]);
}

def _num($v, $name, $who) {
    if (type($v) != "number") {
        throw $who + ": " + $name + " must be a number, got " + type($v)
              + " (" + str($v) + ")";
    }
    return $v;
}

def _whole($v, $lo, $name, $who) {
    _num($v, $name, $who);
    if ($v != floor($v) || $v < $lo) {
        throw $who + ": " + $name + " must be a whole number >= " + str($lo)
              + ", got " + str($v);
    }
    return $v;
}

// `_dist2` and `_rowSq` moved to `base.b` when `neighbors.b` needed the same
// squared-distance identity ([§11.1]): one definition, and the brute-force gate
// below in `tests/bkit_cluster_test.b` now covers both callers. The names stay
// here because every call site in this file -- and the test -- uses them.
def _rowSq($A)      { return base.rowsq($A); }
def _dist2($A, $C)  { return base.sqdist($A, $C); }

// ── k-means++ ───────────────────────────────────────────────────────────────
// The first centre uniformly at random, each subsequent one with probability
// proportional to D(x)² -- the squared distance to the nearest centre already
// chosen. That is what makes k-means++ a better start than a uniform draw, and
// it is why the draw must be WEIGHTED rather than uniform over the remaining
// points.
//
// The weighted draw is cumsum-and-search, which is two native calls and no
// Bantu loop over points. A row of all-zero weights (every point already a
// centre, i.e. fewer distinct points than clusters) falls back to a uniform
// draw instead of dividing by zero.
def _weightedDraw($w) {
    $n = np.size($w);
    $tot = _scalar(np.sum($w, null, false));
    if (!($tot > 0.0)) {
        return floor(_scalar(np.random([1], 0.0, 1.0)) * (1.0 * $n - 1.0e-12));
    }
    $cum = np.cumsum($w, 0);
    $u = _scalar(np.random([1], 0.0, 1.0)) * $tot;
    // How many cumulative entries are strictly below u: that index is the draw.
    $at = _scalar(np.sum(np.astype(np.less($cum, $u, null), "f64"), null, false));
    if ($at >= 1.0 * $n) { $at = 1.0 * $n - 1.0; }
    return $at;
}

def _kmeanspp($A, $k, $who) {
    $n = np.shape($A)[0];
    $rows = [];
    $first = floor(_scalar(np.random([1], 0.0, 1.0)) * (1.0 * $n - 1.0e-12));
    append($rows, $first);
    $C = np.take($A, np.astype(np.array([1.0 * $first], "f64"), "i64"), 0);
    $i = 1;
    while ($i < $k) {
        // D² to the NEAREST chosen centre, per point.
        $d2 = np.reshape(np.min(_dist2($A, $C), 1, false), [$n]);
        $pick = _weightedDraw($d2);
        append($rows, $pick);
        $C = np.take($A, np.astype(np.array($rows, "f64"), "i64"), 0);
        $i = $i + 1;
    }
    return $C;
}

// ── KMeans ──────────────────────────────────────────────────────────────────
def _kmeansDefaults() {
    return {
        "n_clusters": 8,
        "n_init":     10,
        "max_iter":   300,
        "tol":        0.0001
    };
}

class _KMeans extends Estimator {
    def init($params) {
        super();
        this.name_   = "KMeans";
        this.task_   = "clusterer";
        this.params_ = _kmeansDefaults();
        this.set_params($params);
        this.fitted_ = false;
        this._validateParams();
        this.centers_ = null;   // [k, f]
        this.labels_  = null;   // [n] i64
        this.inertia_ = 0.0;
        this.iters_   = 0;
        this.n_feat_  = 0;
    }

    // [K68]: set_params checks the value, not only the key.
    def _validateParams() {
        $p = this.params_;
        _whole($p.n_clusters, 1, "n_clusters", "KMeans");
        _whole($p.n_init, 1, "n_init", "KMeans");
        _whole($p.max_iter, 1, "max_iter", "KMeans");
        _num($p.tol, "tol", "KMeans");
        if ($p.tol < 0.0) {
            throw "KMeans: tol must be >= 0, got " + str($p.tol);
        }
        return null;
    }

    // One Lloyd run from one start. Returns [centers, labels, inertia, iters].
    def _lloyd($A, $k, $n) {
        $C = _kmeanspp($A, $k, "KMeans.fit");
        $lab = null;
        $it = 0;
        while ($it < this.params_.max_iter) {
            $D = _dist2($A, $C);
            $lab = np.reshape(np.astype(np.argmin($D, 1, false), "i64"), [$n]);
            // The update: one mean per cluster. A cluster's rows are selected
            // by a mask rather than by an index list, so the whole step is
            // vectorised per cluster instead of per point.
            $newRows = [];
            $empty = [];
            $j = 0;
            while ($j < $k) {
                $m = np.astype(np.equal($lab, 1.0 * $j, null), "f64");
                $cnt = _scalar(np.sum($m, null, false));
                if ($cnt > 0.0) {
                    $sum = np.sum(np.multiply($A, np.reshape($m, [$n, 1]), null),
                                  0, false);
                    append($newRows, np.to_list(np.divide($sum, $cnt, null)));
                } else {
                    // AN EMPTY CLUSTER IS RELOCATED, NOT DROPPED. Dropping it
                    // silently returns fewer clusters than were asked for --
                    // a wrong answer that looks right, and a later predict
                    // would index a centre that does not exist. Relocation to
                    // the point farthest from its own centre keeps k an
                    // invariant, and is what scikit-learn does.
                    append($empty, $j);
                    // Reshaped to [f] before to_list: np.take along axis 0
                    // returns [1, f], and a list of [1, f] lists mixed with a
                    // list of [f] lists is ragged -- nd refuses it, loudly,
                    // which is the right behaviour and was the first thing
                    // this hit.
                    append($newRows, np.to_list(np.reshape(np.take($C,
                        np.astype(np.array([1.0 * $j], "f64"), "i64"), 0),
                        [np.shape($A)[1]])));
                }
                $j = $j + 1;
            }
            $Cnew = np.array($newRows, "f64");
            if (len($empty) > 0) {
                // Farthest-first, recomputed once per relocation rather than
                // once per empty cluster, so k relocations cost one scan.
                $far = np.reshape(np.min(_dist2($A, $Cnew), 1, false), [$n]);
                $ord = np.argsort(np.multiply($far, 0.0 - 1.0, null), null);
                // Patched in the ROW LIST and the array rebuilt once.
                // nd_set writes a scalar at an index, not a row, so there is no
                // in-place row assignment to reach for -- and rebuilding costs
                // one allocation on a path that fires only when a cluster
                // actually empties.
                $e = 0;
                while ($e < len($empty)) {
                    $row = np.get(np.astype($ord, "i64"), [$e]);
                    $newRows[$empty[$e]] = np.to_list(np.reshape(np.take($A,
                        np.astype(np.array([1.0 * $row], "f64"), "i64"), 0),
                        [np.shape($A)[1]]));
                    $e = $e + 1;
                }
                $Cnew = np.array($newRows, "f64");
            }
            // Convergence on centre movement, which is what Lloyd's iteration
            // actually makes monotone -- label churn can be zero while centres
            // still move on a tie.
            $shift = _scalar(np.max(np.abs(np.subtract($Cnew, $C, null), null),
                                    null, false));
            $C = $Cnew;
            $it = $it + 1;
            if ($shift <= this.params_.tol) { break; }
        }
        $D = _dist2($A, $C);
        $lab = np.reshape(np.astype(np.argmin($D, 1, false), "i64"), [$n]);
        $inertia = _scalar(np.sum(np.min($D, 1, false), null, false));
        return [$C, $lab, $inertia, $it];
    }

    def fit($X, $y) {
        $who = "KMeans.fit";
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2) {
            throw $who + ": X must be 2-d [n_samples, n_features], got shape "
                  + str(np.shape($A));
        }
        $n = np.shape($A)[0];
        $k = this.params_.n_clusters;
        if ($n < $k) {
            throw $who + ": " + str($n) + " rows cannot be split into "
                  + str($k) + " clusters";
        }
        this._validateParams();
        this.n_feat_ = np.shape($A)[1];

        // n_init restarts, keeping the lowest INERTIA -- the objective Lloyd's
        // algorithm descends. Keeping the best by anything else would be
        // choosing a run by a criterion it was not optimising.
        $best = null;
        $r = 0;
        while ($r < this.params_.n_init) {
            $run = this._lloyd($A, $k, $n);
            if ($best == null || $run[2] < $best[2]) { $best = $run; }
            $r = $r + 1;
        }
        this.centers_ = $best[0];
        this.labels_  = $best[1];
        this.inertia_ = $best[2];
        this.iters_   = $best[3];
        this.fitted_  = true;
        return this;
    }

    // ── persistence ([§12]) ─────────────────────────────────────────────────
    // `labels_` and `inertia_` are the fit's OUTPUT rather than the model --
    // `predict` needs only `centers_` -- and they are saved because a reloaded
    // KMeans has to report the same inertia and the same labelling ([K79]).
    def _state() {
        return {"arrays": {"centers": this.centers_, "labels": this.labels_},
                "spec":   {"inertia": this.inertia_, "iters": this.iters_,
                           "n_feat": this.n_feat_}};
    }
    def _restore($arrays, $spec) {
        this.centers_ = $arrays["centers"];
        this.labels_  = $arrays["labels"];
        this.inertia_ = $spec.inertia;
        this.iters_   = $spec.iters;
        this.n_feat_  = $spec.n_feat;
        this.fitted_  = true;
        return this;
    }

    def predict($X) {
        $who = "KMeans.predict";
        this._check_fitted($who);
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2 || np.shape($A)[1] != this.n_feat_) {
            throw $who + ": X must have " + str(this.n_feat_) + " features, got "
                  + "shape " + str(np.shape($A));
        }
        return np.reshape(np.astype(np.argmin(_dist2($A, this.centers_), 1, false),
                                    "i64"), [np.shape($A)[0]]);
    }

    // The distance to every centre, which is what a caller wants for a soft
    // assignment or an outlier score.
    def transform($X) {
        $who = "KMeans.transform";
        this._check_fitted($who);
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2 || np.shape($A)[1] != this.n_feat_) {
            throw $who + ": X must have " + str(this.n_feat_) + " features, got "
                  + "shape " + str(np.shape($A));
        }
        return np.sqrt(_dist2($A, this.centers_), null);
    }

    def cluster_centers() { this._check_fitted("cluster_centers"); return this.centers_; }
    def labels()          { this._check_fitted("labels");          return this.labels_; }
    def inertia()         { this._check_fitted("inertia");         return this.inertia_; }
    def n_iter()          { this._check_fitted("n_iter");          return this.iters_; }

    // A clusterer has no y, so base.b's score() has nothing to dispatch on.
    // The inertia NEGATED is the convention scikit-learn uses, so that higher
    // is better and a grid search over n_clusters is not inverted.
    def score($X, $y) {
        $who = "KMeans.score";
        this._check_fitted($who);
        $A = base._asarray($X);
        return 0.0 - _scalar(np.sum(np.min(_dist2($A, this.centers_), 1, false),
                                    null, false));
    }

    def _paramsCopy() {
        $d = {};
        for $kk, $vv in this.params_.items() { $d[$kk] = $vv; }
        return $d;
    }
    def clone() { return KMeans(this._paramsCopy()); }
}
def KMeans($params) { return new _KMeans($params); }

// ── DBSCAN ──────────────────────────────────────────────────────────────────
// §10.6. The constraint here is MEMORY, not speed: a full pairwise distance
// matrix for n = 10,000 is 800 MB. So every distance pass is CHUNKED -- one
// GEMM per chunk of rows -- and the peak is the chunk rather than the matrix.
// The chunk size is a parameter with a documented default rather than a
// constant, because the right value depends on f as well as n.
//
// Expansion is LEVEL-SYNCHRONOUS and iterative. Two reasons, and the first is
// the one §8 already settled for trees: Bantu's call depth is capped at 1000
// and a cluster is easily longer than that, so a recursive flood fill would
// fail on exactly the inputs DBSCAN is for. The second is speed -- walking
// neighbours one at a time would be O(sum of neighbour counts) INTERPRETER
// operations, while a whole frontier's reach is one chunked distance pass:
//
//     reach = min over the frontier of d2(., ·) <= eps^2
//
// so the inner loop runs once per BFS level (a cluster's hop diameter), not
// once per point and not once per edge.
//
// Border points are assigned to the FIRST core point that reaches them, which
// is order-dependent. scikit-learn has the same property; stating it is the
// difference between a documented behaviour and a surprise.
def _dbscanDefaults() {
    return {
        "eps":         0.5,
        "min_samples": 5,
        // 512 rows x n columns of f64: 4 MB at n = 1,000 and 40 MB at n =
        // 10,000, which is the point -- it does not grow with n^2.
        "chunk":       512
    };
}

// Neighbour counts within eps, chunked. Counts INCLUDE the point itself, which
// is scikit-learn's convention for min_samples and is why a min_samples of 1
// makes every point a core point.
def _nbrCounts($A, $eps2, $chunk) {
    $n = np.shape($A)[0];
    $out = [];
    $lo = 0;
    while ($lo < $n) {
        $hi = $lo + $chunk;
        if ($hi > $n) { $hi = $n; }
        $rows = np.astype(np.arange(1.0 * $lo, 1.0 * $hi, 1.0), "i64");
        $blk = _dist2(np.take($A, $rows, 0), $A);
        $cnt = np.sum(np.astype(np.less_equal($blk, $eps2, null), "f64"), 1, false);
        $i = 0;
        while ($i < $hi - $lo) { append($out, np.get($cnt, [$i])); $i = $i + 1; }
        $lo = $hi;
    }
    return np.array($out, "f64");
}

// Which points are within eps of ANY row of the frontier, as a [n] boolean.
// One chunked pass over the frontier, so the cost is |frontier| x n distances
// and the memory is the chunk.
def _reach($A, $F, $eps2, $chunk) {
    $m = np.shape($F)[0];
    $n = np.shape($A)[0];
    $acc = null;
    $lo = 0;
    while ($lo < $m) {
        $hi = $lo + $chunk;
        if ($hi > $m) { $hi = $m; }
        $rows = np.astype(np.arange(1.0 * $lo, 1.0 * $hi, 1.0), "i64");
        $blk = _dist2(np.take($F, $rows, 0), $A);
        // The minimum over this chunk's rows: a point is reached if ANY
        // frontier row is within eps, and min-then-compare is one reduction
        // instead of an or-fold over rows.
        $mn = np.reshape(np.min($blk, 0, false), [$n]);
        if ($acc == null) { $acc = $mn; }
        else { $acc = np.minimum($acc, $mn, null); }
        $lo = $hi;
    }
    return np.less_equal($acc, $eps2, null);
}

class _DBSCAN extends Estimator {
    def init($params) {
        super();
        this.name_   = "DBSCAN";
        this.task_   = "clusterer";
        this.params_ = _dbscanDefaults();
        this.set_params($params);
        this.fitted_ = false;
        this._validateParams();
        this.labels_ = null;    // [n] i64, -1 for noise
        this.core_   = null;    // [n] bool
        this.nclust_ = 0;
        this.n_feat_ = 0;
    }

    def _validateParams() {
        $p = this.params_;
        _num($p.eps, "eps", "DBSCAN");
        if (!($p.eps > 0.0)) {
            throw "DBSCAN: eps must be > 0, got " + str($p.eps);
        }
        _whole($p.min_samples, 1, "min_samples", "DBSCAN");
        _whole($p.chunk, 1, "chunk", "DBSCAN");
        return null;
    }

    def fit($X, $y) {
        $who = "DBSCAN.fit";
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2) {
            throw $who + ": X must be 2-d [n_samples, n_features], got shape "
                  + str(np.shape($A));
        }
        this._validateParams();
        $n = np.shape($A)[0];
        if ($n < 1) { throw $who + ": X has no rows"; }
        this.n_feat_ = np.shape($A)[1];
        $eps2 = this.params_.eps * this.params_.eps;
        $chunk = this.params_.chunk;

        $counts = _nbrCounts($A, $eps2, $chunk);
        $core = np.greater_equal($counts, 1.0 * this.params_.min_samples, null);
        // -1 is noise until something claims the point.
        $lab = np.full([$n], 0.0 - 1.0, "f64");
        $cid = 0;
        $i = 0;
        while ($i < $n) {
            // Seeds are CORE points only. A border point never starts a
            // cluster, which is what keeps the label count equal to the number
            // of dense regions rather than to the number of points.
            if (np.get($lab, [$i]) < 0.0 && np.get(np.astype($core, "f64"), [$i]) != 0.0) {
                $lab = np.set($lab, [$i], 1.0 * $cid);
                // The frontier as an index array; one BFS level per pass.
                $front = np.astype(np.array([1.0 * $i], "f64"), "i64");
                while (np.size($front) > 0) {
                    $r = _reach($A, np.take($A, $front, 0), $eps2, $chunk);
                    // Newly claimed: reached AND STILL UNLABELLED, and the
                    // second half is load-bearing twice over. It is what makes
                    // a border point belong to the FIRST cluster that reaches
                    // it -- without it, np.where would overwrite a label an
                    // earlier cluster had already set. And it is what makes
                    // this loop TERMINATE: _reach reports the frontier's own
                    // rows as reached, at a distance of exactly zero, so a
                    // frontier of core points that is not filtered by "new"
                    // regenerates itself unchanged, for ever.
                    $unlab = np.less($lab, 0.0, null);
                    $new = np.logical_and($r, $unlab, null);
                    $lab = np.where($new, 1.0 * $cid, $lab);
                    // Only CORE points expand further; a border point is
                    // claimed but is not a frontier.
                    $nextMask = np.logical_and($new, $core, null);
                    // nd_nonzero returns the INDEX ARRAY itself, already i64 --
                    // not a tuple of one array per axis the way NumPy does, so
                    // there is no [0] to take and no astype to apply. An empty
                    // result is a length-0 i64 array, which is what ends the
                    // loop.
                    $front = np.nonzero($nextMask);
                }
                $cid = $cid + 1;
            }
            $i = $i + 1;
        }
        this.labels_ = np.astype($lab, "i64");
        this.core_   = $core;
        this.nclust_ = $cid;
        this.fitted_ = true;
        return this;
    }

    // ── persistence ([§12]) ─────────────────────────────────────────────────
    // DBSCAN HAS NO MODEL TO SAVE, only a labelling -- `predict` refuses by
    // name ([§11.5]) because the estimator builds nothing to apply to new data.
    // So its entire state is what it reported, which makes it the one estimator
    // whose round trip CANNOT be gated on a prediction: the test compares
    // `labels()`, `core_mask()`, `n_clusters()` and `n_noise()` instead.
    def _state() {
        return {"arrays": {"labels": this.labels_,
                           "core": np.astype(this.core_, "f64")},
                "spec":   {"nclust": this.nclust_, "n_feat": this.n_feat_}};
    }
    def _restore($arrays, $spec) {
        this.labels_ = $arrays["labels"];
        // core_ is a BOOLEAN mask, and the container writes bool as u8 and
        // reads it back as the dtype the header recorded -- so it is stored as
        // f64 and compared back to a bool here, rather than relying on a
        // round trip through a dtype the payload codec treats specially.
        this.core_   = np.not_equal($arrays["core"], 0.0, null);
        this.nclust_ = $spec.nclust;
        this.n_feat_ = $spec.n_feat;
        this.fitted_ = true;
        return this;
    }

    // DBSCAN assigns no label to unseen data -- there is no model to apply, only
    // a labelling of the rows it was fitted on. scikit-learn makes the same
    // choice, and saying so by name is better than inventing a nearest-core
    // rule nobody asked for.
    def predict($X) {
        throw "DBSCAN.predict is not defined: DBSCAN labels the rows it was "
              + "fitted on and builds no model to apply to new data. Use "
              + "labels() for the training labelling, or KMeans if you need to "
              + "assign unseen points.";
    }

    def labels()      { this._check_fitted("labels");      return this.labels_; }
    def core_mask()   { this._check_fitted("core_mask");   return this.core_; }
    def n_clusters()  { this._check_fitted("n_clusters");  return this.nclust_; }
    def n_noise() {
        this._check_fitted("n_noise");
        return _scalar(np.sum(np.astype(np.less(np.astype(this.labels_, "f64"),
                                                0.0, null), "f64"), null, false));
    }

    def _paramsCopy() {
        $d = {};
        for $kk, $vv in this.params_.items() { $d[$kk] = $vv; }
        return $d;
    }
    def clone() { return DBSCAN(this._paramsCopy()); }
}
def DBSCAN($params) { return new _DBSCAN($params); }

// ── GaussianMixture ─────────────────────────────────────────────────────────
// §10.7. EM over full covariances, and the two numerical decisions are the
// whole of the design:
//
// THE QUADRATIC FORM GOES THROUGH THE CHOLESKY, NEVER Σ⁻¹. EM wants
// (x−μ)ᵀΣ⁻¹(x−μ) and log det Σ. With L = chol(Σ) the first is ‖L⁻¹(x−μ)‖² and
// the second is 2·Σ log Lᵢᵢ, so neither needs the inverse -- and forming the
// inverse costs accuracy for nothing, the same mistake as forming the Gram
// matrix in §6. Verified against the forbidden route: both agree to every
// printed digit.
//
// numba exposes no triangular solve (its architecture doc listed one and it
// does not exist -- numba N42), so this uses nd_solve on the triangular factor.
// More flops than back-substitution, exact to the same precision, and it still
// never forms the inverse, which is the property that matters.
//
// THE RESPONSIBILITIES GO THROUGH LOG-SUM-EXP WITH THE ROW MAXIMUM SUBTRACTED,
// not through a ratio of exponentials. exp(−800) is zero and exp(800) is
// infinity, and both occur on ordinary data once the dimension is more than a
// handful -- a mixture that divides raw densities produces NaN responsibilities
// and then NaN means, from data that was perfectly well behaved.
def _gmmDefaults() {
    return {
        "n_components": 1,
        "max_iter":     100,
        "tol":          0.001,
        // NOT optional, and not cosmetic. A component that collapses onto a
        // single point has a singular covariance and a likelihood that diverges
        // to +inf, which EM will happily walk towards: it is the mixture-model
        // form of K45's +inf gain, an unbounded objective reached by a
        // degenerate solution.
        "reg_covar":    0.000001,
        "n_init":       1
    };
}

// Moved to `base.b` alongside the distance identity ([§11.7]): the naive Bayes
// models need the same three lines, and a log-sum-exp with two implementations
// is a log-sum-exp with one of them missing the row maximum.
def _logSumExpRows($M) { return base.logsumexp_rows($M); }

class _GaussianMixture extends Estimator {
    def init($params) {
        super();
        this.name_   = "GaussianMixture";
        this.task_   = "clusterer";
        this.params_ = _gmmDefaults();
        this.set_params($params);
        this.fitted_ = false;
        this._validateParams();
        this.weights_ = null;   // [k]
        this.means_   = null;   // [k, f]
        this.covs_    = null;   // list of k [f, f]
        this.lower_   = 0.0;
        this.iters_   = 0;
        this.conv_    = false;
        this.n_feat_  = 0;
    }

    def _validateParams() {
        $p = this.params_;
        _whole($p.n_components, 1, "n_components", "GaussianMixture");
        _whole($p.max_iter, 1, "max_iter", "GaussianMixture");
        _whole($p.n_init, 1, "n_init", "GaussianMixture");
        _num($p.tol, "tol", "GaussianMixture");
        if ($p.tol < 0.0) {
            throw "GaussianMixture: tol must be >= 0, got " + str($p.tol);
        }
        _num($p.reg_covar, "reg_covar", "GaussianMixture");
        if ($p.reg_covar < 0.0) {
            throw "GaussianMixture: reg_covar must be >= 0, got "
                  + str($p.reg_covar);
        }
        return null;
    }

    // log N(x | mu_j, Sigma_j) for every row and every component, as [n, k].
    def _logProb($A, $means, $covs) {
        $n = np.shape($A)[0];
        $f = np.shape($A)[1];
        $k = len($covs);
        $cols = [];
        $j = 0;
        while ($j < $k) {
            $mu = np.reshape(np.take($means,
                      np.astype(np.array([1.0 * $j], "f64"), "i64"), 0), [$f]);
            $L  = np.cholesky($covs[$j]);
            // Y solves L Y = (X - mu)^T, so column i of Y is L^-1 (x_i - mu)
            // and the quadratic form is its squared norm. No inverse anywhere.
            $D  = np.transpose(np.subtract($A, $mu, null), null);
            $Y  = np.solve($L, $D);
            $q  = np.reshape(np.sum(np.multiply($Y, $Y, null), 0, false), [$n, 1]);
            // log det Sigma = 2 sum log L_ii, read off the factor rather than
            // computed by a determinant.
            $ld = 0.0;
            $d  = 0;
            while ($d < $f) { $ld = $ld + log(np.get($L, [$d, $d])); $d = $d + 1; }
            $ld = 2.0 * $ld;
            $const = 0.0 - 0.5 * (1.0 * $f * log(2.0 * 3.14159265358979323846)
                                  + $ld);
            append($cols, np.add(np.multiply($q, 0.0 - 0.5, null), $const, null));
            $j = $j + 1;
        }
        return np.concat($cols, 1);
    }

    // One EM run. Returns [weights, means, covs, lower_bound, iters, converged].
    def _em($A, $k, $n, $f) {
        // Initialised from KMeans, which is what scikit-learn does: a random
        // start wastes iterations rediscovering structure k-means++ finds in
        // one pass, and a mixture started on top of itself is prone to
        // collapsing two components onto one cluster.
        $km = KMeans({"n_clusters": $k, "n_init": 1});
        $km.fit($A, null);
        $lab = np.astype($km.labels(), "f64");
        $means = $km.cluster_centers();
        $weights = np.divide(np.bincount(np.astype($lab, "i64"), $k), 1.0 * $n, null);
        // ── each component starts from ITS OWN cluster's covariance ([K87]) ──
        // Every component used to start from the data's GLOBAL covariance, on
        // the grounds that a per-cluster one is singular when a cluster has
        // fewer rows than features. That is what `reg_covar` is for -- it is
        // added to the diagonal here exactly as scikit-learn's `_initialize`
        // does -- and the global covariance is not a conservative choice, it is
        // a wrong one: for three blobs of sigma 0.6 standing 8 apart it is
        // ~20 times too wide, so the first E step gives almost uniform
        // responsibilities and EM converges in a handful of iterations onto a
        // partition that merges two blobs and splits a third. Measured on
        // samples/bkit/06_unsupervised.b: weights (0.667, 0.201, 0.133) where
        // the truth is a third each, and a mean responsibility of 0.88.
        //
        // The fallback for a cluster with no rows at all is the global
        // covariance -- KMeans relocates empty clusters, so it should be
        // unreachable, but a zero matrix plus reg_covar*I is a component with
        // no width rather than an error.
        $ctrAll = np.subtract($A, np.reshape(np.mean($A, 0, false), [$f]), null);
        $reg = np.multiply(np.identity($f), this.params_.reg_covar, null);
        $global0 = np.add(np.divide(np.matmul(np.transpose($ctrAll, null), $ctrAll),
                                    1.0 * $n, null), $reg, null);
        $covs = [];
        $j = 0;
        while ($j < $k) {
            // nd_compress with no axis FLATTENS, so the rows are selected by
            // index: compress the row numbers, then take.
            $rows = np.astype(np.compress(np.equal($lab, 1.0 * $j, null),
                                          np.arange(0.0, 1.0 * $n, 1.0)), "i64");
            $mine = np.take($A, $rows, 0);
            $nj = np.shape($mine)[0];
            if ($nj < 1) { append($covs, $global0); }
            else {
                $cj = np.subtract($mine,
                                  np.reshape(np.mean($mine, 0, false), [$f]), null);
                append($covs, np.add(np.divide(np.matmul(np.transpose($cj, null), $cj),
                                               1.0 * $nj, null), $reg, null));
            }
            $j = $j + 1;
        }

        $prev = null;
        $lb = 0.0;
        $it = 0;
        $conv = false;
        while ($it < this.params_.max_iter) {
            // ── E step ──
            $lp = np.add(this._logProb($A, $means, $covs),
                         np.reshape(np.log($weights, null), [1, $k]), null);
            $ls = _logSumExpRows($lp);
            $resp = np.exp(np.subtract($lp, $ls, null), null);
            $lb = _scalar(np.mean($ls, null, false));

            // ── M step ──
            $Nk = np.reshape(np.sum($resp, 0, false), [$k]);
            // A component can lose all its weight. Floored rather than divided
            // by zero: the component then keeps its parameters instead of
            // becoming NaN, and the next E step gives it another chance.
            $NkSafe = np.maximum($Nk, 1.0e-300, null);
            $weights = np.divide($NkSafe, 1.0 * $n, null);
            $means = np.divide(np.matmul(np.transpose($resp, null), $A),
                               np.reshape($NkSafe, [$k, 1]), null);
            $covs = [];
            $j = 0;
            while ($j < $k) {
                $mu = np.reshape(np.take($means,
                          np.astype(np.array([1.0 * $j], "f64"), "i64"), 0), [$f]);
                $dv = np.subtract($A, $mu, null);
                $rj = np.reshape(np.take($resp,
                          np.astype(np.array([1.0 * $j], "f64"), "i64"), 1), [$n, 1]);
                // The weighted scatter as one GEMM: (r*dv)^T dv.
                $sc2 = np.matmul(np.transpose(np.multiply($dv, $rj, null), null), $dv);
                append($covs, np.add(np.divide($sc2, np.get($NkSafe, [$j]), null),
                                     np.multiply(np.identity($f),
                                                 this.params_.reg_covar, null),
                                     null));
                $j = $j + 1;
            }
            $it = $it + 1;
            // The lower bound is non-decreasing for EM, so the stopping test is
            // on its INCREASE rather than on a parameter shift.
            if ($prev != null) {
                if (abs($lb - $prev) <= this.params_.tol) { $conv = true; }
            }
            $prev = $lb;
            if ($conv) { break; }
        }
        return [$weights, $means, $covs, $lb, $it, $conv];
    }

    def fit($X, $y) {
        $who = "GaussianMixture.fit";
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2) {
            throw $who + ": X must be 2-d [n_samples, n_features], got shape "
                  + str(np.shape($A));
        }
        this._validateParams();
        $n = np.shape($A)[0];
        $f = np.shape($A)[1];
        $k = this.params_.n_components;
        if ($n < $k) {
            throw $who + ": " + str($n) + " rows cannot support " + str($k)
                  + " components";
        }
        this.n_feat_ = $f;
        // n_init restarts, keeping the HIGHEST lower bound -- the quantity EM
        // ascends. Keeping the best by anything else would be choosing a run by
        // a criterion it was not optimising ([K70]).
        $best = null;
        $r = 0;
        while ($r < this.params_.n_init) {
            $run = this._em($A, $k, $n, $f);
            if ($best == null || $run[3] > $best[3]) { $best = $run; }
            $r = $r + 1;
        }
        this.weights_ = $best[0];
        this.means_   = $best[1];
        this.covs_    = $best[2];
        this.lower_   = $best[3];
        this.iters_   = $best[4];
        this.conv_    = $best[5];
        this.fitted_  = true;
        return this;
    }

    // ── persistence ([§12]) ─────────────────────────────────────────────────
    // `covs_` is a LIST of [f, f] matrices, one per component, so it uses the
    // shared `pack_list` -- the same flattening the encoders' categories and a
    // multiclass tree's one-vs-rest nodes use. The count is `n_components`,
    // which is a parameter, but it is written to the spec anyway: the unpacker
    // must not have to trust that the parameter dict and the payload agree.
    def _state() {
        return {"arrays": base.merge_arrays([
                    {"weights": this.weights_, "means": this.means_},
                    base.pack_list("cov", this.covs_)
                ]),
                "spec": {"ncov": len(this.covs_), "lower": this.lower_,
                         "iters": this.iters_, "conv": this.conv_,
                         "n_feat": this.n_feat_}};
    }
    def _restore($arrays, $spec) {
        $who = "GaussianMixture._restore";
        this.weights_ = $arrays["weights"];
        this.means_   = $arrays["means"];
        this.covs_    = base.unpack_list($arrays, "cov", $spec.ncov, $who);
        this.lower_   = $spec.lower;
        this.iters_   = $spec.iters;
        this.conv_    = $spec.conv;
        this.n_feat_  = $spec.n_feat;
        this.fitted_  = true;
        return this;
    }

    def _check2d($X, $who) {
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2 || np.shape($A)[1] != this.n_feat_) {
            throw $who + ": X must have " + str(this.n_feat_) + " features, got "
                  + "shape " + str(np.shape($A));
        }
        return $A;
    }

    def predict_proba($X) {
        $who = "GaussianMixture.predict_proba";
        this._check_fitted($who);
        $A = this._check2d($X, $who);
        $lp = np.add(this._logProb($A, this.means_, this.covs_),
                     np.reshape(np.log(this.weights_, null),
                                [1, np.size(this.weights_)]), null);
        return np.exp(np.subtract($lp, _logSumExpRows($lp), null), null);
    }

    def predict($X) {
        $who = "GaussianMixture.predict";
        this._check_fitted($who);
        $A = this._check2d($X, $who);
        return np.reshape(np.astype(np.argmax(this.predict_proba($A), 1, false),
                                    "i64"), [np.shape($A)[0]]);
    }

    // The per-row log likelihood of the mixture, which is what the lower bound
    // averages.
    def score_samples($X) {
        $who = "GaussianMixture.score_samples";
        this._check_fitted($who);
        $A = this._check2d($X, $who);
        $lp = np.add(this._logProb($A, this.means_, this.covs_),
                     np.reshape(np.log(this.weights_, null),
                                [1, np.size(this.weights_)]), null);
        return np.reshape(_logSumExpRows($lp), [np.shape($A)[0]]);
    }

    // Higher is better, as the protocol requires.
    def score($X, $y) {
        return _scalar(np.mean(this.score_samples($X), null, false));
    }

    def weights()      { this._check_fitted("weights");      return this.weights_; }
    def means()        { this._check_fitted("means");        return this.means_; }
    def covariances()  { this._check_fitted("covariances");  return this.covs_; }
    def lower_bound()  { this._check_fitted("lower_bound");  return this.lower_; }
    def n_iter()       { this._check_fitted("n_iter");       return this.iters_; }
    def converged()    { this._check_fitted("converged");    return this.conv_; }

    def _paramsCopy() {
        $d = {};
        for $kk, $vv in this.params_.items() { $d[$kk] = $vv; }
        return $d;
    }
    def clone() { return GaussianMixture(this._paramsCopy()); }
}
def GaussianMixture($params) { return new _GaussianMixture($params); }

def version() { return "bkit.cluster 1.2.0 (KMeans, DBSCAN and GaussianMixture)"; }
