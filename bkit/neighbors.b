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

def version() { return "bkit.neighbors 1.0.0 (kNN over one GEMM per query chunk)"; }
