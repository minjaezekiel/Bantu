// ════════════════════════════════════════════════════════════════════════════
//  bkit/neighbors.b — k-nearest neighbours, naive Bayes, linear SVM.
//
//  Design: docs/bkit-architecture.md §11, written before any of this.
//
//  THE SEARCH IS A CHUNKED GEMM, NOT A TREE. It reuses base.sqdist -- ‖a‖² −
//  2a·b + ‖b‖² with the cross term as one matmul, already gated against a
//  brute-force double loop (K70) -- and chunks over QUERY rows for the reason
//  DBSCAN chunks over rows: an [m, n] distance block at m = n = 10,000 is
//  800 MB, and the peak must be the chunk rather than the matrix.
//
//  WHERE THE TIME ACTUALLY GOES, measured at n = 4,000, f = 10, in blocks of
//  256 queries (K73), because the first version of this comment guessed and was
//  wrong by 7x:
//
//      base.sqdist  (GEMM + two broadcasts)     129 us/query     13%
//      nd_argsort   (the k smallest)            848 us/query     87%
//      predict, end to end                      961 us/query
//
//  So THE SELECTION DOMINATES, NOT THE DISTANCE. The estimate it replaced --
//  17 us, from GEMM peak -- ignored that this GEMM has K = 10 and is therefore
//  MEMORY-BOUND: the output block alone is 8.2 MB and the two norm broadcasts
//  walk it again.
//
//  The no-tree decision survives that correction but not for the reason first
//  written down. It is not that a tree loses by two orders of magnitude; it is
//  that brute force's fit is O(1) where building a tree is O(n log n)
//  INTERPRETED operations -- for n = 100,000, a million interpreter passes
//  before one query is answered -- and that above f ~ 20 a KD-tree degenerates
//  to brute force anyway, so the build is paid for nothing.
//
//  THE REAL FIX IS nd_argpartition, with a number attached: ten nd_argmin
//  passes over the same block, a crude stand-in for a partial selection, cost
//  145 us/query against argsort's 848. A proper O(n + k log k) partition beats
//  that. Until it exists, the full sort is the only NATIVE option, and a
//  selection loop written in Bantu would be interpreted and far worse.
//
//  Run the gates:  bantu run tests/bkit_neighbors_test.b
// ════════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "./base.b" as base;
// For `_weighted_ridge_solve` and `_with_ones` (§11.8). A deliberate
// intra-package dependency, the same shape as `ensemble.b` including `tree.b`
// and `selection.b`: the alternative, moving the ridge solve into `base.b`, is
// rejected because §1 keeps `base.b` to the protocol alone so `btext` can
// depend on it ([E12]) without pulling in a solver.
include "./linear.b" as lin;

// 0-D reductions come back as handles, and a handle passed to a scalar builtin
// silently reads as zero. Reshape to [1] and index, always.
def _scalar($x) {
    if (type($x) == "ndarray") { return np.get(np.reshape($x, [1]), [0]); }
    return $x;
}

def _num($v, $name, $who) {
    if (type($v) != "number") {
        throw $who + ": " + $name + " must be a number, got " + type($v);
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

// NaN *and* inf are refused, and the inf half is the one worth explaining.
// A NaN coordinate makes every distance NaN, and NaN's place in a sort is not
// defined. An inf coordinate is worse, because it looks survivable: every
// distance becomes inf, so they all TIE, and a stable argsort then returns
// rows 0..k-1 -- k arbitrary neighbours, in order, with no indication that the
// query meant nothing. Both produce a confident answer from an input that
// cannot have one, so both are refused by name.
def _finite($A, $who, $what) {
    if (_scalar(np.sum(np.astype(np.logical_not(np.isfinite($A, null), null),
                                 "f64"), null, false)) > 0.0) {
        throw $who + ": " + $what + " contains NaN or infinity. Every distance "
              + "to such a row is non-finite -- NaN sorts unpredictably and inf "
              + "ties with every other inf, so the neighbours would be "
              + "arbitrary. Impute or clip first.";
    }
    return $A;
}

// ── the neighbour query ─────────────────────────────────────────────────────
// Returns [dist, idx], both [m, k]: Euclidean distances and training-row
// indices, nearest first.
//
// THE SQUARE ROOT IS TAKEN ON THE k SELECTED COLUMNS, NOT ON THE BLOCK. sqrt is
// monotone, so the selection runs on squared distances and only the returned
// values need the root -- m x k roots instead of m x n.
//
// TIES: nd_argsort is STABLE (measured -- four tied values come back in index
// order), so the k-th neighbour under a tie is the LOWEST TRAINING INDEX. That
// makes the neighbour set reproducible and matches the lowest-index rule [K62]
// already uses for splits.
def _query($Qa, $Tr, $k, $chunk) {
    $m  = np.shape($Qa)[0];
    $nT = np.shape($Tr)[0];
    $dparts = [];
    $iparts = [];
    $lo = 0;
    while ($lo < $m) {
        $hi = $lo + $chunk;
        if ($hi > $m) { $hi = $m; }
        $c    = $hi - $lo;
        $rows = np.astype(np.arange(1.0 * $lo, 1.0 * $hi, 1.0), "i64");
        $blk  = base.sqdist(np.take($Qa, $rows, 0), $Tr);          // [c, nT]
        $idxk = np.slice(np.argsort($blk, 1), [[0, $c, 1], [0, $k, 1]]);
        // The distances AT those indices, gathered by flat index rather than
        // re-sorted: a second nd_sort of the whole block would double the one
        // cost this file already admits to. row*nT + idx, over a ravelled
        // block. Every value here is a whole number well inside f64's exact
        // range, so the round trip through f64 is exact.
        $off  = np.multiply(np.reshape(np.arange(0.0, 1.0 * $c, 1.0), [$c, 1]),
                            1.0 * $nT, null);
        $flat = np.astype(np.add(np.astype($idxk, "f64"), $off, null), "i64");
        $vals = np.reshape(np.take(np.ravel($blk),
                                   np.reshape($flat, [$c * $k]), 0), [$c, $k]);
        append($dparts, $vals);
        append($iparts, $idxk);
        $lo = $hi;
    }
    return [np.sqrt(np.concat($dparts, 0), null), np.concat($iparts, 0)];
}

// ── the weights ─────────────────────────────────────────────────────────────
// "uniform" is ones. "distance" is 1/d, and it HAS TO SPECIAL-CASE A ZERO
// DISTANCE: nd_divide by zero returns inf SILENTLY -- it is only scalar
// division that raises in Bantu -- so a query coinciding with a training point
// gives inf, and normalising a row containing one gives inf/inf = NaN. From the
// easiest input there is.
//
// The rule is scikit-learn's, and is the only sensible limit of 1/d as d -> 0:
// A ROW CONTAINING ANY ZERO DISTANCE GIVES WEIGHT 1 TO THE ZEROS AND 0 TO
// EVERYTHING ELSE. Which makes `predict` on the training data with
// weights = "distance" return each row's own label exactly, whatever k is --
// a closed form, and the gate.
def _weights($dist, $mode) {
    if ($mode == "uniform") { return np.ones(np.shape($dist), "f64"); }
    $zero = np.astype(np.equal($dist, 0.0, null), "f64");            // [m, k]
    $anyZ = np.greater(np.sum($zero, 1, true), 0.0, null);           // [m, 1]
    // 1 substituted where d == 0 so the reciprocal is finite; those rows are
    // then overwritten wholesale, so the substituted value never survives.
    $recip = np.reciprocal(np.where(np.equal($dist, 0.0, null), 1.0, $dist), null);
    return np.where($anyZ, $zero, $recip);
}

// ── a shared base ───────────────────────────────────────────────────────────
def _knnDefaults() {
    return {
        "n_neighbors": 5,
        "weights":     "uniform",
        // Chunked over queries for the memory reason, not a speed one: the
        // default is 512 query rows, which is 512 x n x 8 bytes of block --
        // 40 MB at n = 10,000, where the full matrix would be 800 MB.
        "chunk":       512
    };
}

class _KNNBase extends Estimator {
    // The name and task arrive as constructor arguments rather than being set
    // by the subclass after `super()`, which is the pattern the rest of this
    // package uses. The reason is that `_validateParams` puts `this.name_` in
    // its messages and runs from inside this constructor via `set_params`: a
    // subclass assigning the name afterwards would have every refusal in its
    // own constructor say "Estimator".
    def init($name, $task, $params) {
        super();
        this.name_   = $name;
        this.task_   = $task;
        this.params_ = _knnDefaults();
        this.set_params($params);
        this.fitted_ = false;
        this._validateParams();
        this.X_      = null;
        this.y_      = null;
        this.ycode_  = null;
        this.n_feat_ = 0;
    }

    // [K68]: set_params checks the value, not only the key.
    def _validateParams() {
        $p = this.params_;
        _whole($p.n_neighbors, 1, "n_neighbors", this.name_);
        _whole($p.chunk, 1, "chunk", this.name_);
        if ($p.weights != "uniform" && $p.weights != "distance") {
            throw this.name_ + ": weights must be \"uniform\" or \"distance\", "
                  + "got " + str($p.weights);
        }
        return null;
    }

    def _fitCommon($X, $y, $who) {
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2) {
            throw $who + ": X must be 2-d [n_samples, n_features], got shape "
                  + str(np.shape($A));
        }
        if ($y == null) { throw $who + ": y is required"; }
        $yv = np.reshape(base._asarray($y), [np.shape($A)[0]]);
        $n  = np.shape($A)[0];
        // n_neighbors > n_samples IS AN ERROR, NOT A CLAMP. Clamping answers a
        // question the caller did not ask and returns an answer that looks
        // right -- the [K70] shape. scikit-learn raises; so does this.
        if (this.params_.n_neighbors > $n) {
            throw $who + ": n_neighbors = " + str(this.params_.n_neighbors)
                  + " exceeds the " + str($n) + " training rows. Fit on more "
                  + "data or ask for fewer neighbours -- k is not clamped, "
                  + "because a clamped k answers a different question.";
        }
        _finite($A, $who, "X");
        this.X_      = np.astype($A, "f64");
        this.y_      = $yv;
        this.n_feat_ = np.shape($A)[1];
        this.fitted_ = true;
        return $A;
    }

    def _checkQuery($X, $who) {
        this._check_fitted($who);
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2 || np.shape($A)[1] != this.n_feat_) {
            throw $who + ": X must be 2-d with " + str(this.n_feat_)
                  + " features, got shape " + str(np.shape($A));
        }
        // THE QUERY IS CHECKED TOO, and it was not until a mutation battery
        // said so. `fit` guarded its X from the start; `predict` did not, so a
        // non-finite query produced non-finite distances and the caller got k
        // arbitrary neighbours with a confident answer. A guard on one side of
        // an estimator is not a guard.
        _finite($A, $who, "X");
        return np.astype($A, "f64");
    }

    // The k nearest training rows for every query row: [distances, indices],
    // both [m, k], nearest first. Public because it is the one thing a kNN
    // model has that no other estimator does.
    def kneighbors($X) {
        $A = this._checkQuery($X, this.name_ + ".kneighbors");
        return _query($A, this.X_, this.params_.n_neighbors, this.params_.chunk);
    }

    // ── persistence ([§12]) ─────────────────────────────────────────────────
    // kNN IS THE ONE ESTIMATOR WHOSE STATE IS THE TRAINING DATA. `fit` keeps
    // the matrix because the search is a chunked GEMM rather than a tree
    // ([§11.1]), so the saved payload is the DATASET's size, not the model's --
    // the only estimator in this package for which that is true, and worth
    // stating rather than discovering from a surprising file size.
    def _state() {
        return {"arrays": base.merge_arrays([
                    {"X": this.X_, "y": this.y_},
                    base.pack_opt("ycode", this.ycode_)
                ]),
                "spec": {"n_feat": this.n_feat_}};
    }
    def _restore($arrays, $spec) {
        $who = this.name_ + "._restore";
        this.X_ = $arrays["X"];
        this.y_ = $arrays["y"];
        if (this.X_ == null || this.y_ == null) {
            throw $who + ": the file has no training data, and kNN has nothing "
                  + "else to predict from";
        }
        this.ycode_  = $arrays["ycode"];
        this.n_feat_ = $spec.n_feat;
        this.fitted_ = true;
        return this;
    }

    def _paramsCopy() {
        $d = {};
        for $kk, $vv in this.params_.items() { $d[$kk] = $vv; }
        return $d;
    }
}

// ── KNeighborsClassifier ────────────────────────────────────────────────────
// THE VOTE IS ONE index_add. A weighted vote over C classes is an accumulation,
// not a reduction: for each query row, add each neighbour's weight to its
// class's slot. With an [m, C] accumulator and a flat index row*C + class that
// is ONE nd_index_add, where looping over classes is C passes and one-hotting
// materialises [m, k, C].
//
// nd_index_add MUTATES ITS FIRST ARGUMENT IN PLACE and also returns it --
// measured, and not what the name suggests -- so the accumulator is allocated
// at the call site and handed to nothing else.
//
// A TIE goes to nd_argmax, which takes the lowest index, so it resolves to the
// LOWEST CLASS LABEL. scikit-learn behaves the same way; a tie-break nobody
// wrote down is a difference between runs waiting to happen.
class _KNeighborsClassifier extends _KNNBase {
    def init($params) {
        super("KNeighborsClassifier", "classifier", $params);
        this.classes_ = null;
        this.nclass_  = 0;
    }

    def fit($X, $y) {
        $who = "KNeighborsClassifier.fit";
        this.fitted_ = false;
        this._validateParams();
        this._fitCommon($X, $y, $who);
        this.classes_ = np.unique(this.y_);
        this.nclass_  = np.size(this.classes_);
        // Labels map to 0..C-1 through searchsorted on the sorted class list,
        // not through a dict -- [K13]'s decision for the encoders, for the same
        // reason: one native call instead of n interpreter lookups.
        this.ycode_   = np.searchsorted(this.classes_, this.y_, "left");
        return this;
    }

    def predict_proba($X) {
        $who = "KNeighborsClassifier.predict_proba";
        $A   = this._checkQuery($X, $who);
        $q   = _query($A, this.X_, this.params_.n_neighbors, this.params_.chunk);
        $w   = _weights($q[0], this.params_.weights);
        $m   = np.shape($A)[0];
        $k   = this.params_.n_neighbors;
        $C   = this.nclass_;
        // The neighbours' class codes, gathered from the flat index array.
        $codes = np.reshape(np.take(np.astype(this.ycode_, "f64"),
                                    np.reshape($q[1], [$m * $k]), 0), [$m, $k]);
        // row*C + code, so one accumulator serves every row.
        $off  = np.multiply(np.reshape(np.arange(0.0, 1.0 * $m, 1.0), [$m, 1]),
                            1.0 * $C, null);
        $flat = np.astype(np.reshape(np.add($codes, $off, null), [$m * $k]), "i64");
        $acc  = np.zeros([$m * $C], "f64");
        np.index_add($acc, $flat, np.reshape($w, [$m * $k]), 0);
        $votes = np.reshape($acc, [$m, $C]);
        return np.divide($votes, np.sum($votes, 1, true), null);
    }

    def predict($X) {
        $P = this.predict_proba($X);
        $pick = np.astype(np.reshape(np.argmax($P, 1, false),
                                     [np.shape($P)[0]]), "i64");
        return np.take(this.classes_, $pick, 0);
    }

    // The label table, which `predict` maps codes back through. Overriding
    // rather than widening the shared pair, for the reason SGDClassifier does:
    // the regressor has no classes_, and a shared implementation would write a
    // null that the loader then has to interpret.
    def _state() {
        return {"arrays": {"X": this.X_, "y": this.y_,
                           "ycode": np.astype(this.ycode_, "f64"),
                           "classes": this.classes_},
                "spec":   {"n_feat": this.n_feat_, "nclass": this.nclass_}};
    }
    def _restore($arrays, $spec) {
        this.X_       = $arrays["X"];
        this.y_       = $arrays["y"];
        this.ycode_   = np.astype($arrays["ycode"], "i64");
        this.classes_ = $arrays["classes"];
        this.n_feat_  = $spec.n_feat;
        this.nclass_  = $spec.nclass;
        this.fitted_  = true;
        return this;
    }

    def classes()    { this._check_fitted("classes");    return this.classes_; }
    def n_classes()  { this._check_fitted("n_classes");  return this.nclass_; }
    def clone()      { return KNeighborsClassifier(this._paramsCopy()); }
}
def KNeighborsClassifier($params) { return new _KNeighborsClassifier($params); }

// ── KNeighborsRegressor ─────────────────────────────────────────────────────
// A weighted mean of the neighbours' targets. With uniform weights that is the
// plain mean, which is the closed form the test checks against.
class _KNeighborsRegressor extends _KNNBase {
    def init($params) {
        super("KNeighborsRegressor", "regressor", $params);
    }

    def fit($X, $y) {
        $who = "KNeighborsRegressor.fit";
        this.fitted_ = false;
        this._validateParams();
        this._fitCommon($X, $y, $who);
        return this;
    }

    def predict($X) {
        $who = "KNeighborsRegressor.predict";
        $A   = this._checkQuery($X, $who);
        $q   = _query($A, this.X_, this.params_.n_neighbors, this.params_.chunk);
        $w   = _weights($q[0], this.params_.weights);
        $m   = np.shape($A)[0];
        $k   = this.params_.n_neighbors;
        $vals = np.reshape(np.take(this.y_, np.reshape($q[1], [$m * $k]), 0),
                           [$m, $k]);
        return np.reshape(np.divide(np.sum(np.multiply($vals, $w, null), 1, true),
                                    np.sum($w, 1, true), null), [$m]);
    }

    def clone() { return KNeighborsRegressor(this._paramsCopy()); }
}
def KNeighborsRegressor($params) { return new _KNeighborsRegressor($params); }

// ── naive Bayes ─────────────────────────────────────────────────────────────
// §11.7. Three models, ONE log-posterior, and NEVER a product of
// probabilities. All three predict
//
//     argmax_c [ log P(c) + log P(x | c) ]
//
// computed in log space throughout. A product of a few hundred probabilities
// underflows to exactly zero, and an argmax over zeros returns class 0 for
// every row -- a wrong answer that looks like a working model, which is the
// only kind worth building machinery against.
//
// predict_proba goes through base.logsumexp_rows, the same row-maximum-
// subtracted log-sum-exp Gaussian mixtures needed (§10.7), so there is nothing
// numerically delicate written twice.
//
// THE SMOOTHING PARAMETERS ARE NOT OPTIONAL, and both are reg_covar's argument
// in a smaller costume:
//
//   * var_smoothing -- a feature constant WITHIN a class has zero variance, and
//     a Gaussian with zero variance is a division by zero and an unbounded
//     density;
//   * alpha -- with alpha = 0, a token never seen in class c makes log θ =
//     log 0 = −inf, and that one −inf makes the entire class impossible for
//     every row containing the token, including rows that are otherwise
//     overwhelmingly that class.
//
// Both are permitted at zero and documented as what that means, rather than
// being silently clamped.

// Priors are a LIST, not an array, because they are a constructor parameter and
// have to survive get_params/clone. Their LENGTH cannot be checked before the
// fit sees how many classes there are -- the same split §10.3 makes for PCA's
// fractional n_components -- so the type is checked in _validateParams and the
// length and sum at fit time.
def _checkPriorsShape($v, $who) {
    if ($v == null) { return null; }
    if (type($v) != "list") {
        throw $who + ": priors must be a list of per-class probabilities or "
              + "null to learn them from the data, got " + type($v);
    }
    $i = 0;
    while ($i < len($v)) {
        if (type($v[$i]) != "number") {
            throw $who + ": priors[" + str($i) + "] must be a number, got "
                  + type($v[$i]);
        }
        if ($v[$i] < 0.0) {
            throw $who + ": priors[" + str($i) + "] is negative (" + str($v[$i])
                  + "); a probability is not";
        }
        $i = $i + 1;
    }
    return $v;
}

// ── the shared naive Bayes state ───────────────────────────────────────────
// `super.method()` does not exist in Bantu, so the three models cannot extend a
// parent `_state`. The shared half is a function each calls, and each adds its
// own distribution's parameters on top.
//
// `ycode_` is NOT saved: it is the per-row label encoding, read only by
// `_classRows` during `fit`, and a saved model holds the fitted parameters
// rather than the rows they came from. (kNN is the opposite case and says so.)
def _nbStateShared($e) {
    return {"arrays": base.merge_arrays([
                {"classes": $e.classes_, "counts": $e.counts_,
                 "prior": $e.prior_}
            ]),
            "spec": {"nclass": $e.nclass_, "n_feat": $e.n_feat_}};
}
def _nbRestoreShared($e, $arrays, $spec) {
    $e.classes_  = $arrays["classes"];
    $e.counts_   = $arrays["counts"];
    $e.prior_    = $arrays["prior"];
    $e.nclass_   = $spec.nclass;
    $e.n_feat_   = $spec.n_feat;
    // logprior_ is derived rather than stored: it is log(prior_) and nothing
    // else, so storing it would be storing the same numbers twice and giving
    // them two chances to disagree.
    $e.logprior_ = np.reshape(np.log($e.prior_, null), [1, $e.nclass_]);
    $e.fitted_   = true;
    return $e;
}

class _NBBase extends Estimator {
    def init($name, $defaults, $params) {
        super();
        this.name_    = $name;
        this.task_    = "classifier";
        this.params_  = $defaults;
        this.set_params($params);
        this.fitted_  = false;
        this._validateParams();
        this.classes_ = null;
        this.nclass_  = 0;
        this.n_feat_  = 0;
        this.logprior_ = null;   // [1, C]
    }

    def _checkX($X, $who) {
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2) {
            throw $who + ": X must be 2-d [n_samples, n_features], got shape "
                  + str(np.shape($A));
        }
        // THE SAME GUARD ON BOTH SIDES, deliberately: [K74] was a guard that
        // existed only in `fit`, and a non-finite row reaching `predict`
        // propagates straight through a log-sum-exp into NaN posteriors. One
        // routine, called from both, so the two cannot drift apart.
        _finite($A, $who, "X");
        return np.astype($A, "f64");
    }

    def _fitShared($X, $y, $who) {
        this.fitted_ = false;
        this._validateParams();
        $A = this._checkX($X, $who);
        if ($y == null) { throw $who + ": y is required"; }
        $yv = np.reshape(base._asarray($y), [np.shape($A)[0]]);
        this.n_feat_  = np.shape($A)[1];
        this.classes_ = np.unique($yv);
        this.nclass_  = np.size(this.classes_);
        this.ycode_   = np.searchsorted(this.classes_, $yv, "left");
        $n = np.shape($A)[0];
        $counts = np.astype(np.bincount(this.ycode_, this.nclass_), "f64");
        // A class with no rows cannot happen -- classes_ comes from the labels
        // themselves -- so this is an invariant check rather than a guard.
        if (_scalar(np.min($counts, null, false)) <= 0.0) {
            throw $who + ": internal invariant -- a class from unique(y) has no "
                  + "rows, which cannot happen unless the encoding is wrong";
        }
        $pr = this.params_.priors;
        if ($pr == null) {
            $prior = np.divide($counts, 1.0 * $n, null);
        }
        if ($pr != null) {
            if (len($pr) != this.nclass_) {
                throw $who + ": priors has " + str(len($pr)) + " entries but y "
                      + "has " + str(this.nclass_) + " classes "
                      + str(np.to_list(this.classes_));
            }
            $prior = nd($pr, "f64");
            $tot = _scalar(np.sum($prior, null, false));
            if (abs($tot - 1.0) > 1.0e-9) {
                throw $who + ": priors sum to " + str($tot) + ", not 1";
            }
        }
        this.counts_   = $counts;
        this.prior_    = $prior;
        this.logprior_ = np.reshape(np.log($prior, null), [1, this.nclass_]);
        return [$A, $yv, $counts];
    }

    // Rows of X belonging to class j, as an [n_j, f] block. One nonzero and one
    // take per class, which is C native passes rather than n interpreted ones.
    def _classRows($A, $j) {
        $mask = np.equal(np.astype(this.ycode_, "f64"), 1.0 * $j, null);
        return np.take($A, np.nonzero($mask), 0);
    }

    // THE quantity: log P(c) + log P(x | c), as [n, C]. Public because it is
    // what the model actually computes, and because the gates check it against
    // an independent triple loop rather than against predict's argmax.
    def joint_log_likelihood($X) {
        $who = this.name_ + ".joint_log_likelihood";
        this._check_fitted($who);
        $A = this._checkX($X, $who);
        if (np.shape($A)[1] != this.n_feat_) {
            throw $who + ": X must have " + str(this.n_feat_) + " features, got "
                  + str(np.shape($A)[1]);
        }
        return np.add(this._logLikelihood($A), this.logprior_, null);
    }

    def predict_log_proba($X) {
        $jll = this.joint_log_likelihood($X);
        return np.subtract($jll, base.logsumexp_rows($jll), null);
    }

    def predict_proba($X) { return np.exp(this.predict_log_proba($X), null); }

    def predict($X) {
        $jll = this.joint_log_likelihood($X);
        // The argmax is taken on the JOINT, not on the normalised posterior:
        // the normaliser is constant along a row, so it cannot change the
        // argmax, and skipping it skips an exp that can only lose precision.
        // A tie goes to the lowest index and therefore the lowest class label,
        // as everywhere else in this package.
        $pick = np.astype(np.reshape(np.argmax($jll, 1, false),
                                     [np.shape($jll)[0]]), "i64");
        return np.take(this.classes_, $pick, 0);
    }

    def classes()      { this._check_fitted("classes");      return this.classes_; }
    def n_classes()    { this._check_fitted("n_classes");    return this.nclass_; }
    def class_prior()  { this._check_fitted("class_prior");  return this.prior_; }
    def class_count()  { this._check_fitted("class_count");  return this.counts_; }

    def _paramsCopy() {
        $d = {};
        for $kk, $vv in this.params_.items() { $d[$kk] = $vv; }
        return $d;
    }
}

// ── GaussianNB ──────────────────────────────────────────────────────────────
// log P(x | c) = −½ Σ_f [ log(2π σ²_cf) + (x_f − μ_cf)² / σ²_cf ]
//
// The variance is the MAXIMUM-LIKELIHOOD one (divided by n_c, not n_c − 1),
// which is scikit-learn's choice and the one the likelihood above is the
// likelihood of. Using the unbiased estimator here would be mixing an estimator
// from one model into the density of another.
class _GaussianNB extends _NBBase {
    def init($params) {
        // 1e-9 x the LARGEST feature variance, which is scikit-learn's rule and
        // is scale-relative on purpose: an absolute floor would be enormous for
        // data in millivolts and nothing at all for data in millions.
        super("GaussianNB", {"var_smoothing": 0.000000001, "priors": null},
              $params);
        this.means_ = null;    // [C, f]
        this.vars_  = null;    // [C, f]
        this.eps_   = 0.0;
    }

    def _validateParams() {
        $p = this.params_;
        _num($p.var_smoothing, "var_smoothing", "GaussianNB");
        if ($p.var_smoothing < 0.0) {
            throw "GaussianNB: var_smoothing must be >= 0, got "
                  + str($p.var_smoothing);
        }
        _checkPriorsShape($p.priors, "GaussianNB");
        return null;
    }

    def fit($X, $y) {
        $who = "GaussianNB.fit";
        $sh = this._fitShared($X, $y, $who);
        $A = $sh[0];
        $f = this.n_feat_;
        // The smoothing floor is computed from the WHOLE design matrix, once,
        // before any per-class split -- so a class with one row still gets a
        // floor that means something.
        this.eps_ = this.params_.var_smoothing
                    * _scalar(np.max(np.var($A, 0, false), null, false));
        $mu = [];
        $vr = [];
        $j = 0;
        while ($j < this.nclass_) {
            $rows = this._classRows($A, $j);
            append($mu, np.reshape(np.mean($rows, 0, false), [1, $f]));
            append($vr, np.reshape(np.add(np.var($rows, 0, false), this.eps_,
                                          null), [1, $f]));
            $j = $j + 1;
        }
        this.means_  = np.concat($mu, 0);
        this.vars_   = np.concat($vr, 0);
        this.fitted_ = true;
        return this;
    }

    // One pass per CLASS, not per row: C is small and f is wide, so C native
    // broadcasts beat anything shaped [n, C, f], which would be the memory of
    // the design matrix times the class count.
    def _logLikelihood($A) {
        $n = np.shape($A)[0];
        $f = this.n_feat_;
        $cols = [];
        $j = 0;
        while ($j < this.nclass_) {
            $one = np.astype(nd([1.0 * $j], "f64"), "i64");
            $mu  = np.reshape(np.take(this.means_, $one, 0), [$f]);
            $vv  = np.reshape(np.take(this.vars_, $one, 0), [$f]);
            $d   = np.subtract($A, $mu, null);
            $q   = np.sum(np.divide(np.multiply($d, $d, null), $vv, null), 1, true);
            // Σ_f log(2π σ²) read off the variances once per class, not per row.
            $ld  = _scalar(np.sum(np.log(np.multiply($vv,
                       2.0 * 3.14159265358979323846, null), null), null, false));
            append($cols, np.multiply(np.add($q, $ld, null), 0.0 - 0.5, null));
            $j = $j + 1;
        }
        return np.concat($cols, 1);
    }

    def _state() {
        $st = _nbStateShared(this);
        $st.arrays["means"] = this.means_;
        $st.arrays["vars"]  = this.vars_;
        $st.spec["eps"]     = this.eps_;
        return $st;
    }
    def _restore($arrays, $spec) {
        _nbRestoreShared(this, $arrays, $spec);
        this.means_ = $arrays["means"];
        this.vars_  = $arrays["vars"];
        this.eps_   = $spec.eps;
        return this;
    }

    def theta()    { this._check_fitted("theta");    return this.means_; }
    def var()      { this._check_fitted("var");      return this.vars_; }
    def epsilon()  { this._check_fitted("epsilon");  return this.eps_; }
    def clone()    { return GaussianNB(this._paramsCopy()); }
}
def GaussianNB($params) { return new _GaussianNB($params); }

// ── MultinomialNB ───────────────────────────────────────────────────────────
// θ_cf = (N_cf + α) / (Σ_f N_cf + α f),  log P(x | c) = x · log θ_c
//
// which makes the whole [n, C] log-likelihood ONE GEMM. Counts must be
// non-negative, and a negative entry is refused rather than fed to a model
// whose likelihood is a count distribution.
class _MultinomialNB extends _NBBase {
    def init($params) {
        super("MultinomialNB", {"alpha": 1.0, "priors": null}, $params);
        this.logtheta_ = null;   // [C, f]
        this.fcount_   = null;   // [C, f]
    }

    def _validateParams() {
        $p = this.params_;
        _num($p.alpha, "alpha", this.name_);
        if ($p.alpha < 0.0) {
            throw this.name_ + ": alpha must be >= 0, got " + str($p.alpha);
        }
        _checkPriorsShape($p.priors, this.name_);
        return null;
    }

    def _requireNonNegative($A, $who) {
        if (_scalar(np.min($A, null, false)) < 0.0) {
            throw $who + ": X has a negative entry ("
                  + str(_scalar(np.min($A, null, false))) + "). MultinomialNB's "
                  + "likelihood is a count distribution, so a negative feature "
                  + "has no meaning in it -- scale to counts, or use GaussianNB.";
        }
        return $A;
    }

    def fit($X, $y) {
        $who = "MultinomialNB.fit";
        $sh = this._fitShared($X, $y, $who);
        $A  = this._requireNonNegative($sh[0], $who);
        $f  = this.n_feat_;
        $rows = [];
        $j = 0;
        while ($j < this.nclass_) {
            append($rows, np.reshape(np.sum(this._classRows($A, $j), 0, false),
                                     [1, $f]));
            $j = $j + 1;
        }
        this.fcount_ = np.concat($rows, 0);                          // [C, f]
        $sm = np.add(this.fcount_, this.params_.alpha, null);
        this.logtheta_ = np.log(np.divide($sm, np.sum($sm, 1, true), null), null);
        this.fitted_ = true;
        return this;
    }

    def _logLikelihood($A) {
        this._requireNonNegative($A, this.name_ + ".predict");
        return np.matmul($A, np.transpose(this.logtheta_, null));
    }

    def _state() {
        $st = _nbStateShared(this);
        $st.arrays["fcount"]   = this.fcount_;
        $st.arrays["logtheta"] = this.logtheta_;
        return $st;
    }
    def _restore($arrays, $spec) {
        _nbRestoreShared(this, $arrays, $spec);
        this.fcount_   = $arrays["fcount"];
        this.logtheta_ = $arrays["logtheta"];
        return this;
    }

    def feature_log_prob() {
        this._check_fitted("feature_log_prob");
        return this.logtheta_;
    }
    def feature_count() {
        this._check_fitted("feature_count");
        return this.fcount_;
    }
    def clone() { return MultinomialNB(this._paramsCopy()); }
}
def MultinomialNB($params) { return new _MultinomialNB($params); }

// ── BernoulliNB ─────────────────────────────────────────────────────────────
// θ_cf = (N_cf + α) / (n_c + 2α),
//
//   log P(x | c) = Σ_f [ x_f log θ_cf + (1 − x_f) log(1 − θ_cf) ]
//                = x · (log θ_c − log(1 − θ_c)) + Σ_f log(1 − θ_cf)
//
// THE SECOND TERM IS THE WHOLE POINT, and it is the term implementations drop.
// It is the likelihood of the features that are ABSENT, and without it this is
// MultinomialNB on binary data with different smoothing. Note that it does not
// depend on x at all -- it is a per-class constant -- which is exactly why it
// looks droppable and is not: it shifts the classes relative to each other.
//
// At the ALL-ZERO row it is the entire likelihood, which is the closed form the
// gate uses: there, log P(x | c) must equal Σ_f log(1 − θ_cf) exactly, while
// MultinomialNB's is exactly 0.
class _BernoulliNB extends _NBBase {
    def init($params) {
        super("BernoulliNB",
              {"alpha": 1.0, "binarize": 0.0, "priors": null}, $params);
        this.logt_   = null;    // [C, f]  log θ
        this.log1mt_ = null;    // [C, f]  log(1 − θ)
        this.absent_ = null;    // [1, C]  Σ_f log(1 − θ_cf)
        this.fcount_ = null;
    }

    def _validateParams() {
        $p = this.params_;
        _num($p.alpha, "alpha", "BernoulliNB");
        if ($p.alpha < 0.0) {
            throw "BernoulliNB: alpha must be >= 0, got " + str($p.alpha);
        }
        // `binarize` may be null, which means "the input is already binary and
        // is to be used as given" -- scikit-learn's convention, and the only way
        // to pass {0,1} data through untouched when the threshold would other-
        // wise map 0 to false and everything else to true.
        if ($p.binarize != null) { _num($p.binarize, "binarize", "BernoulliNB"); }
        _checkPriorsShape($p.priors, "BernoulliNB");
        return null;
    }

    def _binarize($A, $who) {
        if (this.params_.binarize == null) {
            // Used as given, so it had BETTER be binary: anything else would be
            // silently reinterpreted by a likelihood that only has two outcomes.
            $bad = _scalar(np.sum(np.astype(np.logical_and(
                       np.not_equal($A, 0.0, null),
                       np.not_equal($A, 1.0, null), null), "f64"), null, false));
            if ($bad > 0.0) {
                throw $who + ": binarize = null means X is used as given, but X "
                      + "has " + str($bad) + " entries that are neither 0 nor 1. "
                      + "Set binarize to a threshold, or pass binary data.";
            }
            return $A;
        }
        return np.astype(np.greater($A, this.params_.binarize, null), "f64");
    }

    def fit($X, $y) {
        $who = "BernoulliNB.fit";
        $sh = this._fitShared($X, $y, $who);
        $A  = this._binarize($sh[0], $who);
        $f  = this.n_feat_;
        $rows = [];
        $j = 0;
        while ($j < this.nclass_) {
            append($rows, np.reshape(np.sum(this._classRows($A, $j), 0, false),
                                     [1, $f]));
            $j = $j + 1;
        }
        this.fcount_ = np.concat($rows, 0);                          // [C, f]
        $den = np.add(np.reshape(this.counts_, [this.nclass_, 1]),
                      2.0 * this.params_.alpha, null);
        $th  = np.divide(np.add(this.fcount_, this.params_.alpha, null), $den, null);
        this.logt_   = np.log($th, null);
        this.log1mt_ = np.log(np.subtract(1.0, $th, null), null);
        this.absent_ = np.reshape(np.sum(this.log1mt_, 1, false),
                                  [1, this.nclass_]);
        this.fitted_ = true;
        return this;
    }

    def _logLikelihood($A) {
        $B = this._binarize($A, this.name_ + ".predict");
        return np.add(np.matmul($B, np.transpose(
                          np.subtract(this.logt_, this.log1mt_, null), null)),
                      this.absent_, null);
    }

    // log(1 - theta) and the absent-feature sum are STORED, not recomputed from
    // logt_. Recomputing would be a second implementation of the term §11.7 is
    // entirely about -- and the one implementations drop -- so the two would get
    // a chance to disagree about the thing this model exists to get right.
    def _state() {
        $st = _nbStateShared(this);
        $st.arrays["fcount"] = this.fcount_;
        $st.arrays["logt"]   = this.logt_;
        $st.arrays["log1mt"] = this.log1mt_;
        $st.arrays["absent"] = this.absent_;
        return $st;
    }
    def _restore($arrays, $spec) {
        _nbRestoreShared(this, $arrays, $spec);
        this.fcount_ = $arrays["fcount"];
        this.logt_   = $arrays["logt"];
        this.log1mt_ = $arrays["log1mt"];
        this.absent_ = $arrays["absent"];
        return this;
    }

    def feature_log_prob() {
        this._check_fitted("feature_log_prob");
        return this.logt_;
    }
    def feature_count() {
        this._check_fitted("feature_count");
        return this.fcount_;
    }
    // Σ_f log(1 − θ_cf) per class: the absent-feature term, exposed because it
    // is the one piece of this model that distinguishes it from Multinomial,
    // and the gate compares it against an independent sum.
    def absent_log_prob() {
        this._check_fitted("absent_log_prob");
        return this.absent_;
    }
    def clone() { return BernoulliNB(this._paramsCopy()); }
}
def BernoulliNB($params) { return new _BernoulliNB($params); }

// ── LinearSVC ───────────────────────────────────────────────────────────────
// §11.8, and the one decision here is which problem to solve.
//
//   minimise  ½‖w‖² + C Σᵢ max(0, 1 − yᵢ xᵢᵀw)²
//
// THE L2-REGULARISED SQUARED HINGE, minimised by Newton's method over the
// active set. That is LinearSVC's default loss and liblinear's -s 2, so the
// answer is comparable to a reference rather than invented. Both options the
// design doc originally posed were rejected:
//
//   * FULL SMO updates two dual coefficients per step, so one pass is O(n)
//     INTERPRETER iterations and a solve is many passes -- K35's objection to
//     per-sample SGD at a larger constant. The only thing it buys that the
//     primal does not is KERNELS, and bkit has no kernel machinery to spend
//     that on. Revisit if a kernel SVM is actually asked for.
//   * HINGE-VIA-SGD has no stopping criterion beyond an epoch budget, and §6.6
//     already documents that the SGD path differs from the closed form. An
//     SVM's answer is a MARGIN; "approximately the max margin after 200
//     epochs" cannot be checked against anything.
//
// AND THE NEWTON STEP IS A WEIGHTED RIDGE SOLVE, which is why this is the
// cheap option as well as the right one. Squared hinge is C¹ where plain hinge
// is not, so Newton applies; on the active set A = { i : yᵢzᵢ < 1 } the local
// quadratic model is ½‖w‖² + C Σ_A (1 − yᵢ xᵢᵀw)², and because yᵢ ∈ {−1, +1}
// makes (1 − yᵢz)² = (yᵢ − z)², that is
//
//     C [ Σᵢ aᵢ (yᵢ − xᵢᵀw)² + (1/2C)‖P w‖² ],   aᵢ = 1 on the active set
//
// -- exactly lin._weighted_ridge_solve(Xd, y, a, 1/(2C), skip). The inner solve
// of IRLS, written for §6.5, already gated by K32, and going through lstsq so no
// Gram matrix is ever formed (K31). One lstsq per Newton iteration, everything
// native, and the intercept unpenalised by the construction §6.3 established
// rather than by a step somebody has to remember.
//
// THE LINE SEARCH IS NOT OPTIONAL, and the reason is a specific iterate. If an
// iterate's w is large enough that every point clears its margin, the active set
// is EMPTY, the model minimises ‖w‖² alone, and the solve returns w = 0 --
// whereupon every point is active again and the iteration can cycle. w = 0 has
// a worse objective than what came before, so Armijo backtracking rules it out,
// and monotone descent becomes a property the test asserts per iteration rather
// than a hope.
//
// Convergence is on the RELATIVE GRADIENT NORM, ‖∇f(w)‖ ≤ tol·‖∇f(0)‖, which is
// a real criterion. The active set no longer changing is reported alongside it
// but is not the test, because it can stall an iteration early.
def _svmDefaults() {
    return {
        "C":             1.0,
        "fit_intercept": true,
        "max_iter":      100,
        "tol":           0.000000001
    };
}

// The penalty mask: 0 on the unpenalised leading columns, 1 elsewhere. P from
// §6.3, as a vector, so `P w` is one multiply.
def _penMask($p, $skip) {
    return np.astype(np.greater_equal(np.arange(0.0, 1.0 * $p, 1.0),
                                      1.0 * $skip, null), "f64");
}

// ½‖P w‖² + C Σ max(0, 1 − y z)². The objective itself, so the line search and
// the tests measure the same number.
def _svmObjective($Xd, $ys, $w, $C, $mask) {
    $z = np.matmul($Xd, $w);
    $h = np.maximum(np.subtract(1.0, np.multiply($ys, $z, null), null), 0.0, null);
    $loss = _scalar(np.sum(np.multiply($h, $h, null), null, false));
    $wp = np.multiply($w, $mask, null);
    return 0.5 * _scalar(np.sum(np.multiply($wp, $wp, null), null, false))
           + $C * $loss;
}

// ∇f = P w − 2C Xᵀ[ a ⊙ y ⊙ (1 − y⊙z) ].
//
// The active-set predicate here is `1 − yz > 0`, and it MUST be the same
// predicate the Newton solve uses. If the two disagree on the boundary the step
// is not a Newton step for this gradient, and the line search would then be
// backtracking against a direction that is not a descent direction for the
// function being measured.
def _svmGradient($Xd, $ys, $w, $C, $mask) {
    $z = np.matmul($Xd, $w);
    $r = np.subtract(1.0, np.multiply($ys, $z, null), null);
    $a = np.astype(np.greater($r, 0.0, null), "f64");
    $g = np.multiply(np.multiply($a, $ys, null), $r, null);
    return np.add(np.multiply($w, $mask, null),
                  np.multiply(np.matmul(np.transpose($Xd, null), $g),
                              0.0 - 2.0 * $C, null), null);
}

// One binary fit. Returns [w, n_iter, converged, objective, history].
def _svmFitBinary($Xd, $ys, $C, $skip, $maxIter, $tol) {
    $p    = np.shape($Xd)[1];
    $mask = _penMask($p, $skip);
    $lam  = 1.0 / (2.0 * $C);
    $w    = np.zeros([$p], "f64");
    $g0   = _scalar(np.norm(_svmGradient($Xd, $ys, $w, $C, $mask), null));
    $hist = [_svmObjective($Xd, $ys, $w, $C, $mask)];
    $it   = 0;
    $conv = false;
    // A gradient of zero at w = 0 means there is nothing to do, and it happens:
    // with no active rows at all the problem is already solved. Guarding here
    // keeps the relative test below from dividing by zero.
    if ($g0 == 0.0) { $conv = true; }
    while ($it < $maxIter && !$conv) {
        $grad = _svmGradient($Xd, $ys, $w, $C, $mask);
        $gn   = _scalar(np.norm($grad, null));
        if ($gn <= $tol * $g0) { $conv = true; break; }
        $act  = np.astype(np.greater(
                    np.subtract(1.0, np.multiply($ys, np.matmul($Xd, $w), null),
                                null), 0.0, null), "f64");
        $wn = lin._weighted_ridge_solve($Xd, $ys, $act, $lam, $skip);
        $d  = np.subtract($wn, $w, null);
        $f0 = _svmObjective($Xd, $ys, $w, $C, $mask);
        $gd = _scalar(np.sum(np.multiply($grad, $d, null), null, false));
        // Armijo backtracking. 30 halvings is 1e-9 of the full step; past that
        // the iterate is at the optimum to the precision available and another
        // step would be noise.
        $t   = 1.0;
        $acc = false;
        $try = 0;
        while ($try < 30) {
            $wt = np.add($w, np.multiply($d, $t, null), null);
            $ft = _svmObjective($Xd, $ys, $wt, $C, $mask);
            if ($ft <= $f0 + 0.0001 * $t * $gd) {
                $w = $wt;
                append($hist, $ft);
                $acc = true;
                break;
            }
            $t = $t * 0.5;
            $try = $try + 1;
        }
        if (!$acc) { break; }
        $it = $it + 1;
    }
    return [$w, $it, $conv,
            _svmObjective($Xd, $ys, $w, $C, $mask), $hist];
}

class _LinearSVC extends Estimator {
    def init($params) {
        super();
        this.name_   = "LinearSVC";
        this.task_   = "classifier";
        this.params_ = _svmDefaults();
        this.set_params($params);
        this.fitted_ = false;
        this._validateParams();
        this.coef_      = null;   // [f] binary, [C, f] one-vs-rest
        this.intercept_ = null;   // scalar binary, [C] one-vs-rest
        this.classes_   = null;
        this.nclass_    = 0;
        this.n_feat_    = 0;
        this.iters_     = 0;
        this.conv_      = false;
        this.obj_       = 0.0;
        this.hist_      = [];
    }

    def _validateParams() {
        $p = this.params_;
        _num($p.C, "C", "LinearSVC");
        if ($p.C <= 0.0) {
            throw "LinearSVC: C must be > 0, got " + str($p.C);
        }
        if (type($p.fit_intercept) != "bool") {
            throw "LinearSVC: fit_intercept must be a bool, got "
                  + type($p.fit_intercept);
        }
        _whole($p.max_iter, 1, "max_iter", "LinearSVC");
        _num($p.tol, "tol", "LinearSVC");
        if ($p.tol <= 0.0) {
            throw "LinearSVC: tol must be > 0, got " + str($p.tol);
        }
        return null;
    }

    def _design($X, $who) {
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2) {
            throw $who + ": X must be 2-d [n_samples, n_features], got shape "
                  + str(np.shape($A));
        }
        _finite($A, $who, "X");
        $F = np.astype($A, "f64");
        if (this.params_.fit_intercept) { return lin._with_ones($F); }
        return $F;
    }

    def fit($X, $y) {
        $who = "LinearSVC.fit";
        this.fitted_ = false;
        this._validateParams();
        $Xd = this._design($X, $who);
        if ($y == null) { throw $who + ": y is required"; }
        $yv = np.reshape(base._asarray($y), [np.shape($Xd)[0]]);
        this.n_feat_  = np.shape($Xd)[1];
        if (this.params_.fit_intercept) { this.n_feat_ = this.n_feat_ - 1; }
        this.classes_ = np.unique($yv);
        this.nclass_  = np.size(this.classes_);
        if (this.nclass_ < 2) {
            throw $who + ": y has only " + str(this.nclass_) + " distinct "
                  + "label; a separating hyperplane needs two classes";
        }
        $skip = 0;
        if (this.params_.fit_intercept) { $skip = 1; }
        $C = this.params_.C;
        if (this.nclass_ == 2) {
            // ±1, with the LOWER class label as −1, so decision_function > 0
            // means classes_[1] and the sign convention is readable off
            // classes_ rather than remembered.
            $ys = np.subtract(np.multiply(np.astype(
                      np.equal($yv, np.get(this.classes_, [1]), null),
                      "f64"), 2.0, null), 1.0, null);
            $r = _svmFitBinary($Xd, $ys, $C, $skip, this.params_.max_iter,
                               this.params_.tol);
            this._storeOne($r, $skip);
        }
        if (this.nclass_ > 2) {
            // ONE-VS-REST, which is the choice §6.5 made for multiclass
            // logistic regression and is a documented difference from a true
            // multiclass SVM ([K34], [K43]) rather than a claimed match.
            $rows = [];
            $ints = [];
            $its  = 0;
            $conv = true;
            $obj  = 0.0;
            $j = 0;
            while ($j < this.nclass_) {
                $ys = np.subtract(np.multiply(np.astype(
                          np.equal($yv, np.get(this.classes_, [$j]), null),
                          "f64"), 2.0, null), 1.0, null);
                $r = _svmFitBinary($Xd, $ys, $C, $skip, this.params_.max_iter,
                                   this.params_.tol);
                $w = $r[0];
                append($rows, np.reshape(np.slice($w,
                          [[$skip, np.size($w), 1]]), [1, this.n_feat_]));
                $b = 0.0;
                if ($skip == 1) { $b = np.get($w, [0]); }
                append($ints, $b);
                if ($r[1] > $its) { $its = $r[1]; }
                if (!$r[2]) { $conv = false; }
                $obj = $obj + $r[3];
                $j = $j + 1;
            }
            this.coef_      = np.concat($rows, 0);
            this.intercept_ = nd($ints, "f64");
            this.iters_     = $its;
            this.conv_      = $conv;
            this.obj_       = $obj;
            this.hist_      = [];
        }
        this.fitted_ = true;
        return this;
    }

    def _storeOne($r, $skip) {
        $w = $r[0];
        this.coef_ = np.reshape(np.slice($w, [[$skip, np.size($w), 1]]),
                                [this.n_feat_]);
        this.intercept_ = 0.0;
        if ($skip == 1) { this.intercept_ = np.get($w, [0]); }
        this.iters_ = $r[1];
        this.conv_  = $r[2];
        this.obj_   = $r[3];
        this.hist_  = $r[4];
        return null;
    }

    def _checkQ($X, $who) {
        this._check_fitted($who);
        $A = base._asarray($X);
        if (len(np.shape($A)) != 2 || np.shape($A)[1] != this.n_feat_) {
            throw $who + ": X must be 2-d with " + str(this.n_feat_)
                  + " features, got shape " + str(np.shape($A));
        }
        _finite($A, $who, "X");
        return np.astype($A, "f64");
    }

    // wᵀx + b: [n] for two classes, [n, C] for one-vs-rest. Positive means
    // classes_[1] in the binary case.
    def decision_function($X) {
        $who = "LinearSVC.decision_function";
        $A = this._checkQ($X, $who);
        if (this.nclass_ == 2) {
            return np.add(np.matmul($A, this.coef_), this.intercept_, null);
        }
        return np.add(np.matmul($A, np.transpose(this.coef_, null)),
                      np.reshape(this.intercept_, [1, this.nclass_]), null);
    }

    def predict($X) {
        $d = this.decision_function($X);
        if (this.nclass_ == 2) {
            $pick = np.astype(np.greater($d, 0.0, null), "i64");
            return np.take(this.classes_, $pick, 0);
        }
        $pick = np.astype(np.reshape(np.argmax($d, 1, false),
                                     [np.shape($d)[0]]), "i64");
        return np.take(this.classes_, $pick, 0);
    }

    // The geometric margin 2/‖w‖, which is what an SVM is for -- and which only
    // means what it says for the binary case, so it refuses otherwise rather
    // than returning a number for one-vs-rest that nobody can interpret.
    def margin() {
        this._check_fitted("margin");
        if (this.nclass_ != 2) {
            throw "LinearSVC.margin: defined for two classes only; a "
                  + "one-vs-rest fit has " + str(this.nclass_)
                  + " hyperplanes and no single margin";
        }
        return 2.0 / _scalar(np.norm(this.coef_, null));
    }

    // ── persistence ([§12]) ─────────────────────────────────────────────────
    // `intercept_` CHANGES SHAPE WITH THE MODE: a scalar for two classes, an
    // [C] array for one-vs-rest. So it goes to the payload only when it is an
    // array, and the loader branches on `nclass`, which is saved. Writing a
    // one-element array for the binary case would have been simpler and would
    // have made `intercept()` return an array where it used to return a number
    // -- a reloaded model whose accessors have different TYPES is not the same
    // model ([K79]).
    def _state() {
        $arrays = {"coef": this.coef_, "classes": this.classes_};
        $spec   = {"nclass": this.nclass_, "n_feat": this.n_feat_,
                   "iters": this.iters_, "conv": this.conv_,
                   "obj": this.obj_, "hist": this.hist_,
                   "intercept": 0.0};
        if (this.nclass_ == 2) { $spec["intercept"] = this.intercept_; }
        if (this.nclass_ > 2)  { $arrays["intercept"] = this.intercept_; }
        return {"arrays": $arrays, "spec": $spec};
    }
    def _restore($arrays, $spec) {
        this.coef_    = $arrays["coef"];
        this.classes_ = $arrays["classes"];
        this.nclass_  = $spec.nclass;
        this.n_feat_  = $spec.n_feat;
        this.iters_   = $spec.iters;
        this.conv_    = $spec.conv;
        this.obj_     = $spec.obj;
        this.hist_    = $spec.hist;
        this.intercept_ = $spec.intercept;
        if (this.nclass_ > 2) { this.intercept_ = $arrays["intercept"]; }
        this.fitted_  = true;
        return this;
    }

    def coef()        { this._check_fitted("coef");        return this.coef_; }
    def intercept()   { this._check_fitted("intercept");   return this.intercept_; }
    def classes()     { this._check_fitted("classes");     return this.classes_; }
    def n_classes()   { this._check_fitted("n_classes");   return this.nclass_; }
    def n_iter()      { this._check_fitted("n_iter");      return this.iters_; }
    def converged()   { this._check_fitted("converged");   return this.conv_; }
    def objective()   { this._check_fitted("objective");   return this.obj_; }
    // The objective at every accepted iterate, so monotone descent -- the line
    // search's whole job -- is a property a test can assert rather than trust.
    // Empty for a one-vs-rest fit, which has one history per class.
    def objective_history() {
        this._check_fitted("objective_history");
        return this.hist_;
    }

    def _paramsCopy() {
        $d = {};
        for $kk, $vv in this.params_.items() { $d[$kk] = $vv; }
        return $d;
    }
    def clone() { return LinearSVC(this._paramsCopy()); }
}
def LinearSVC($params) { return new _LinearSVC($params); }

def version() {
    return "bkit.neighbors 1.2.0 (kNN over one GEMM per query chunk; "
           + "naive Bayes in log space; LinearSVC by Newton over the active set)";
}
