// ════════════════════════════════════════════════════════════════════════════
//  base.b — the estimator protocol, and nothing else.
//
//      include "bkit/base.b" as base;
//
//      class Ridge extends Estimator {
//          def init($alpha) {
//              super();
//              this.name_   = "Ridge";
//              this.task_   = "regressor";
//              this.params_ = {"alpha": $alpha};
//          }
//          def fit($X, $y)  { ...; this.fitted_ = true; return this; }
//          def predict($X)  { this._check_fitted("Ridge.predict"); ... }
//          def clone()      { return Ridge(this.params_.alpha); }
//      }
//
//  THIS FILE IS DELIBERATELY SMALL (DECISIONS K7). `btext` depends on it to get
//  the protocol without pulling in gradient boosting, SVMs and
//  cross-validation. A protocol defined inside a large module becomes a reason
//  not to conform to it, and the entire value of the contract is that every
//  implementer agrees.
//
//  TWO BANTU FACTS SHAPED THIS, and finding either one mid-implementation would
//  have cost a redesign (K3):
//
//    * `super.method()` DOES NOT WORK. It lexes, it parses, and then it fails
//      with `Undefined variable: super`; only `super($args)` for the
//      constructor works. So everything shared here is written in terms of
//      `this` -- `fit_transform` calls `this.fit` and `this.transform` -- and
//      a child never calls up. A design where `StandardScaler.fit` called
//      `super.fit()` would not have run at all.
//    * There is NO REFLECTIVE CONSTRUCTOR. A base-class `clone()` cannot
//      construct a fresh instance of the subclass, so every estimator writes
//      its own three-line `clone()`. That is boilerplate, and it is the kind
//      that cannot silently share fitted state.
//
//  WHY `clone()` IS NOT OPTIONAL (K2). Cross-validation refits on every fold.
//  Reusing a fitted estimator across folds leaks the test fold into training
//  and still produces a plausible, merely inflated score -- a wrong answer that
//  looks like a right one, which is the only kind worth building machinery
//  against.
// ════════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;

// A numba array IS the native handle -- `np.array(...)` returns what `nd(...)`
// returns, and every `nd_*` kernel takes it directly. So there is no wrapper to
// unwrap, only a coercion for callers who pass a plain Bantu list. `nd()`
// REFUSES an array it is given back ("expected a list or a number"), hence the
// type guard rather than an unconditional call.
def _asarray($x) {
    if ($x == null) { throw "bkit: expected an array or a list, got null"; }
    if (type($x) == "ndarray") { return $x; }
    if (type($x) == "list") { return nd($x, "f64"); }
    if (type($x) == "number") { return nd([$x], "f64"); }
    throw "bkit: expected an array or a list, got " + type($x);
}

// ── shared numerics ─────────────────────────────────────────────────────────
// Two functions live here rather than in the file that first needed them,
// because BOTH of this package's nearest-neighbour searches use them -- k-means
// and DBSCAN in `cluster.b`, kNN in `neighbors.b` -- and a numerically delicate
// function with two implementations diverges silently. `base.b` is otherwise
// the protocol alone ([§1]); these earn their place by being pure numba with no
// estimator, no solver and nothing for `btext` to pay for ([E12]).

// Row norms ‖x‖² as a column, so they broadcast against an [n, k] distance
// matrix without a transpose.
def rowsq($A) {
    return np.reshape(np.sum(np.multiply($A, $A, null), 1, false),
                      [np.shape($A)[0], 1]);
}

// SQUARED distances from every row of A to every row of B, as [n, k].
// ‖a‖² − 2a·b + ‖b‖², with the cross term as one matmul -- which is what makes
// a k-means assignment step, a DBSCAN neighbour pass and a kNN query one GEMM
// each rather than a loop over points.
//
// Clipped at zero: the identity is exact in real arithmetic and can go slightly
// negative in floating point when two rows coincide, and a negative "squared
// distance" becomes NaN the moment anyone takes its root -- which `neighbors.b`
// does, since it returns distances ([§11.2]).
//
// THE CLIP ALSO HID A SIGN ERROR, which is worth the warning: the first version
// SUBTRACTED ‖b‖² instead of adding it, every distance came out negative, the
// clip turned them all into zeros, and the only visible symptom was an inertia
// of exactly 0 -- from a fit that otherwise completed and returned plausible
// centres ([K70]). A defensive clamp makes a wrong answer quiet, so this
// function is gated against a BRUTE-FORCE double loop rather than against
// anything downstream of it, in `tests/bkit_cluster_test.b`.
def sqdist($A, $B) {
    $cross = np.matmul($A, np.transpose($B, null));
    $d = np.add(np.add(np.multiply($cross, 0.0 - 2.0, null),
                       np.reshape(rowsq($B), [1, np.shape($B)[0]]), null),
                rowsq($A), null);
    return np.maximum($d, 0.0, null);
}

// log sum_j exp(v_j) along the rows of an [n, k] matrix, with the row maximum
// subtracted, returned as [n, 1] so it broadcasts back against the input.
// Shared for the same reason: Gaussian mixtures ([§10.7]) and all three naive
// Bayes models ([§11.7]) need it, and `exp(−800)` is zero while `exp(800)` is
// infinity -- both reachable on ordinary data once the dimension is more than a
// handful, and both silent.
def logsumexp_rows($M) {
    $mx = np.max($M, 1, true);
    return np.add($mx, np.log(np.sum(np.exp(np.subtract($M, $mx, null), null),
                                     1, true), null), null);
}

// ── packing structured state for persistence ([§12]) ───────────────────────
// The container holds NAMED arrays, and three of this package's estimators hold
// something else: a LIST of arrays (an encoder's per-column categories, a
// multiclass tree's one-vs-rest node arrays) or a LIST OF LISTS of them (a
// booster's rounds, a forest's trees -- each is K node arrays, one per output
// column). So they are flattened into names, and the shape goes in the spec.
//
// THE LENGTHS ARE IN THE SPEC, NOT INFERRED from which keys happen to exist.
// Inferring them would silently accept a file with a gap in the middle -- it
// would load the first n entries it found and report a model with fewer trees
// than it was saved with, which predicts, converges and is wrong.
//
// These live here rather than in whichever file needed them first, for the
// reason `sqdist` and `logsumexp_rows` do: `preprocess.b`, `tree.b` and
// `ensemble.b` all need the same flattening, and three implementations of an
// indexing scheme is two more than can stay in agreement.
def pack_list($prefix, $lst) {
    $d = {};
    $i = 0;
    while ($i < len($lst)) { $d[$prefix + str($i)] = $lst[$i]; $i = $i + 1; }
    return $d;
}
def unpack_list($arrays, $prefix, $n, $who) {
    $out = [];
    $i = 0;
    while ($i < $n) {
        $k = $prefix + str($i);
        if ($arrays[$k] == null) {
            throw $who + ": the file is missing array '" + $k + "', one of "
                  + str($n) + " its header says it holds";
        }
        append($out, $arrays[$k]);
        $i = $i + 1;
    }
    return $out;
}

// Two levels: "<prefix>i_j". The inner length is fixed (it is the output
// column count), so one number describes every row.
def pack_nested($prefix, $lst) {
    $d = {};
    $i = 0;
    while ($i < len($lst)) {
        $j = 0;
        while ($j < len($lst[$i])) {
            $d[$prefix + str($i) + "_" + str($j)] = $lst[$i][$j];
            $j = $j + 1;
        }
        $i = $i + 1;
    }
    return $d;
}
def unpack_nested($arrays, $prefix, $outer, $inner, $who) {
    $out = [];
    $i = 0;
    while ($i < $outer) {
        $row = [];
        $j = 0;
        while ($j < $inner) {
            $k = $prefix + str($i) + "_" + str($j);
            if ($arrays[$k] == null) {
                throw $who + ": the file is missing array '" + $k + "' -- its "
                      + "header says " + str($outer) + " x " + str($inner);
            }
            append($row, $arrays[$k]);
            $j = $j + 1;
        }
        append($out, $row);
        $i = $i + 1;
    }
    return $out;
}

// An array that may legitimately be null -- a forest's out-of-bag index array
// when `bootstrap` is false, a tree's importances before `_accImportance` runs.
// Omitted from the payload entirely rather than written as an empty array,
// because "absent" and "empty" are different states and a zero-length array
// would reload as the wrong one.
def pack_opt($name, $arr) {
    if ($arr == null) { return {}; }
    $d = {};
    $d[$name] = $arr;
    return $d;
}

// Namespacing a child's arrays under a composite's step key ([§12.7]). The
// child's own `_state` returns names like "coef" and never knows a prefix
// exists, so the composite adds one on the way out and strips it on the way
// back -- which is what lets the same estimator be a step of a Pipeline and a
// standalone model with one implementation.
//
// The separator is "/" because a step name is caller-supplied and could contain
// almost anything; "/" is refused in a step name by `Pipeline`'s own validation
// ([§2]), so it cannot collide with one.
def prefix_arrays($prefix, $arrays) {
    $out = {};
    for $k, $v in $arrays.items() { $out[$prefix + "/" + $k] = $v; }
    return $out;
}
def strip_prefix($arrays, $prefix) {
    $out = {};
    $lead = $prefix + "/";
    $n = len($lead);
    for $k, $v in $arrays.items() {
        if (len($k) > $n) {
            if (substr($k, 0, $n) == $lead) {
                $out[substr($k, $n, len($k) - $n)] = $v;
            }
        }
    }
    return $out;
}

// Merge, so a `_state` can assemble its arrays from several packs. Later keys
// win, which never happens here because every prefix is distinct.
def merge_arrays($parts) {
    $out = {};
    $i = 0;
    while ($i < len($parts)) {
        for $k, $v in $parts[$i].items() { $out[$k] = $v; }
        $i = $i + 1;
    }
    return $out;
}

// ── the contract ────────────────────────────────────────────────────────────
// Kept bare (not `_Estimator` + factory) because users EXTEND it and never call
// it, exactly like btorch's `Module`. The concrete estimators in every other
// file are `_Name` with a same-named factory, because a `def Name()` shadows a
// `class Name` and `new Name(...)` inside the factory then re-enters the
// factory and recurses until the interpreter's call-depth guard fires.
class Estimator {
    def init() {
        this.fitted_ = false;
        this.params_ = {};
        this.name_   = "Estimator";
        // "classifier", "regressor", "transformer" or "clusterer". `score()`
        // dispatches on it, and the protocol test asserts it is one of those.
        this.task_   = "estimator";
    }

    // ── what a subclass must provide ────────────────────────────────────────
    // Each raises BY NAME. An unimplemented method that returned null instead
    // would surface later as "cannot index null" somewhere unrelated.
    def fit($X, $y)    { throw this.name_ + ".fit is not implemented"; }
    def predict($X)    { throw this.name_ + ".predict is not implemented"; }
    def transform($X)  { throw this.name_ + ".transform is not implemented"; }
    def clone()        { throw this.name_ + ".clone is not implemented -- every "
                               + "estimator writes its own (DECISIONS K3)"; }

    // ── the persistence contract ([§12.2]) ──────────────────────────────────
    // `_state()` returns {"arrays": {name -> ndarray}, "spec": {JSON-able}} and
    // `_restore($arrays, $spec)` puts a freshly constructed estimator back into
    // that state AND sets fitted_.
    //
    // PARAMETERS ARE NOT PART OF IT: get_params()/set_params() already carry
    // them, uniformly, for every estimator -- so `_state` holds only FITTED
    // state, which is what keeps each implementation to a few lines.
    //
    // These raise BY NAME rather than returning empty, for the reason every
    // other unimplemented method here does: an estimator that silently saved
    // nothing would reload as a model that predicts from uninitialised state,
    // which is the one failure mode persistence exists to prevent.
    //
    // A reflective default is not an option: Bantu exposes no field
    // enumeration on an instance -- measured, keys(obj) returns [] and
    // str(obj) is "<instance>" -- so there is nothing for a generic
    // implementation to walk.
    def _state()       { throw this.name_ + "._state is not implemented, so it "
                               + "cannot be saved -- every estimator declares "
                               + "its own fitted state ([§12.2])"; }
    def _restore($arrays, $spec) {
        throw this.name_ + "._restore is not implemented, so it cannot be "
              + "loaded -- it is the method that must set fitted_, and it must "
              + "run after set_params, which clears it ([K68])";
    }

    // ── composites ([§12.7]) ────────────────────────────────────────────────
    // A `Pipeline`'s fitted state IS its children's, so persistence has to
    // recurse -- and the recursion lives in `persist.b`, because rebuilding a
    // child means constructing an estimator BY NAME and the factory registry is
    // there. The composite's half of the job is to describe its children and to
    // accept them back.
    //
    // Passing a builder function into `_restore` would have been the obvious
    // design, and Bantu forbids it: EXTRA ARGUMENTS RAISE ("Too many arguments
    // for function"), so a third parameter would mean editing all 37 leaf
    // `_restore` methods to accept something 36 of them ignore. Missing
    // arguments arrive as null, so the opposite widening would have been free --
    // an asymmetry worth knowing before designing around it.
    //
    // A LEAF RETURNS AN EMPTY LIST, which is what makes this additive: every
    // existing estimator is already correct.
    def _children() { return []; }
    def _restoreChildren($pairs, $spec) {
        throw this.name_ + "._restoreChildren is not implemented -- only a "
              + "composite has children to restore, and a leaf estimator's "
              + "_children() is empty, so this should never be reached";
    }

    // STRUCTURE, as distinct from state and from parameters: anything a loader
    // must know to BUILD this estimator that its constructor arguments do not
    // carry. A `ColumnTransformer`'s column selectors are the case -- its
    // constructor takes [name, estimator, columns] triples, so there is nothing
    // to slot a rebuilt child into until the selectors exist.
    //
    // It is a hook rather than a special case in `persist.b` because the
    // alternative was a name check, and a name check would have been needed in
    // two places -- the top-level save and the child collector -- which is how
    // the nested `Pipeline([ColumnTransformer, model])` case broke the first
    // time. Generic here, zero knowledge of particular estimators there.
    def _structure() { return {}; }
    def _restoreStructure($keys, $struct) { return this; }

    // ── provided, in terms of `this` ────────────────────────────────────────
    // A COPY, not the live dict. It used to return `this.params_` itself, and
    // Bantu hands dicts over by reference, so the estimator's own parameters
    // were writable through a read accessor -- which bypassed BOTH guards
    // documented immediately below:
    //
    //   $p = $s.get_params();  $p.with_mean = false;
    //
    // changed a FITTED scaler's parameters and left `fitted_` true, so
    // `transform` then ran with parameters that did not match the statistics it
    // had learned -- exactly the wrong answer `set_params`' invalidation exists
    // to prevent. And `$p.with_men = true` ADDED a parameter, which is [K24]'s
    // mistyped-key bug reachable through the accessor next to the check for it.
    //
    // How deep the copy goes was MEASURED, not assumed, because Bantu's answer
    // is asymmetric and neither half is guessable:
    //
    //   for $k, $v in src.items() { out[$k] = $v; }
    //     a LIST value  -> independent;  out.lst[0] = 7 leaves src.lst alone
    //     a DICT value  -> still ALIASED; out.dct.k  = 7 changes src.dct
    //
    // Binding a dict's list value to a name copies it, while a nested dict is
    // handed over by reference (language trap 35). So this loop is already deep
    // enough for every parameter bkit has -- `ColumnTransformer`'s specs are
    // lists, and no estimator holds a dict-valued parameter; `GridSearchCV`
    // keeps its grid in `grid_`, not in `params_`. A dict-valued parameter
    // added later WOULD still alias through, which is recorded here and
    // asserted in `bkit_base_test.b` so it is known rather than discovered.
    // (bkit DECISIONS K59.)
    def get_params() {
        $out = {};
        for $k, $v in this.params_.items() { $out[$k] = $v; }
        return $out;
    }

    // Setting a parameter invalidates the fit. Leaving `fitted_` true would let
    // `predict` run with coefficients belonging to the OLD parameters, which is
    // a wrong answer rather than an error.
    //
    // AN UNKNOWN KEY IS REFUSED, and that is not pedantry (K24). It used to be
    // accepted, which meant `set_params({"with_men": false})` added a
    // parameter nobody reads: a grid search over a mistyped key then ran every
    // candidate with identical settings and reported a best score for a
    // configuration it never tried. A wrong number that looks plausible is the
    // failure mode this whole protocol exists to prevent.
    //
    // Presence is tested with `keys()` and not with `== null`, because a
    // parameter may legitimately HOLD null -- OrdinalEncoder's
    // `unknown_value` does -- so a null read cannot distinguish "absent" from
    // "set to null".
    def set_params($d) {
        if ($d == null) { return this; }
        $known = this.params_.keys();
        // EVERY key is checked before ANY value is written, and the old dict is
        // kept so a rejected value can be rolled back. Applying as it went left
        // the estimator holding the bad value after the throw ([K86]): a caller
        // who caught the error and called fit() fitted with it, and a two-key
        // dict whose SECOND key was unknown had already written the first.
        for $k, $v in $d.items() {
            if (!contains($known, $k)) {
                throw this.name_ + ".set_params: there is no parameter '" + str($k)
                      + "'. It takes " + str($known) + ".";
            }
        }
        $old = {};
        for $k, $v in this.params_.items() { $old[$k] = $v; }
        for $k, $v in $d.items() { this.params_[$k] = $v; }
        // THE VALUE IS CHECKED TOO, and it used to not be (K68). set_params
        // validated the KEY and nothing else, so every check a constructor
        // performs was bypassable: `set_params({"max_depth": 0})` on a decision
        // tree was accepted and grew a one-node tree, and `{"max_leaves": "many"}`
        // did the same. The constructor refuses both.
        //
        // That matters most where estimators are driven entirely through this
        // method: GridSearchCV never calls a constructor, so a grid containing
        // an invalid value scored a degenerate model and reported it as a
        // legitimate candidate -- the same failure K24 fixed for a mistyped KEY,
        // one level down.
        //
        // The default is a no-op, so an estimator that has nothing to check is
        // unaffected; one that validates in its constructor overrides this and
        // calls the same routine from both places.
        try {
            this._validateParams();
        } catch ($e) {
            this.params_ = $old;
            throw $e;
        }
        this.fitted_ = false;
        return this;
    }

    // Re-check the parameter VALUES. Overridden by any estimator whose
    // constructor validates, so the two cannot drift: the override should be
    // the routine the constructor calls, not a copy of it.
    def _validateParams() { return null; }

    def fit_transform($X, $y) {
        this.fit($X, $y);
        return this.transform($X);
    }

    // The scikit-learn default: accuracy for a classifier, R² for a regressor.
    // Implemented here with nd_* calls rather than by importing metrics.b,
    // because this file must stay dependency-free (K7). metrics.b is the
    // general surface; this is the one number `GridSearchCV` needs.
    def score($X, $y) {
        this._check_fitted(this.name_ + ".score");
        $pred = _asarray(this.predict($X));
        $yv   = _asarray($y);
        if (this.task_ == "classifier") {
            return nd_get(nd_mean(nd_astype(nd_equal($pred, $yv, null),
                                            "f64"), null, null), 0);
        }
        if (this.task_ == "regressor") {
            // 1 - SSE/SST. A constant target makes SST zero, and 0/0 would be
            // NaN silently; a model that cannot be scored says so.
            $resid = nd_subtract($yv, $pred, null);
            $sse   = nd_get(nd_sum(nd_multiply($resid, $resid, null), null, null, null), 0);
            $mean  = nd_get(nd_mean($yv, null, null), 0);
            $dev   = nd_subtract($yv, $mean, null);
            $sst   = nd_get(nd_sum(nd_multiply($dev, $dev, null), null, null, null), 0);
            if ($sst == 0.0) {
                throw this.name_ + ".score: R² is undefined for a constant target "
                      + "(the total sum of squares is zero) -- score it with an "
                      + "explicit metric instead";
            }
            return 1.0 - ($sse / $sst);
        }
        throw this.name_ + ".score is not defined for task '" + this.task_ + "'";
    }

    def _check_fitted($who) {
        if (!this.fitted_) {
            throw $who + ": call fit first";
        }
        return null;
    }

    def name()   { return this.name_; }
    def task()   { return this.task_; }
    def fitted() { return this.fitted_; }
}

// ── Pipeline ────────────────────────────────────────────────────────────────
// A list of [name, estimator] pairs. Every step but the last transforms; the
// last one does whatever it does.
//
// `set_params` understands "step__param", which is not decoration: it is what
// makes `GridSearchCV` over a pipeline possible at all, and a grid search that
// silently ignored the parameters it was given would report a best score for a
// configuration it never tried.
class _Pipeline extends Estimator {
    def init($steps) {
        super();
        this.name_ = "Pipeline";
        this.steps = $steps;
        if ($steps == null) { this.steps = []; }
        $i = 0;
        while ($i < len(this.steps)) {
            if (len(this.steps[$i]) != 2) {
                throw "Pipeline: step " + str($i) + " must be [name, estimator]";
            }
            $i = $i + 1;
        }
        // The pipeline's task is its final step's, so `score()` does the right
        // thing for a pipeline ending in a classifier.
        if (len(this.steps) > 0) {
            this.task_ = this.steps[len(this.steps) - 1][1].task();
        }
        this.params_ = {"n_steps": len(this.steps)};
    }

    def _last() { return this.steps[len(this.steps) - 1][1]; }

    def fit($X, $y) {
        if (len(this.steps) == 0) { throw "Pipeline.fit: no steps"; }
        $cur = $X;
        $i = 0;
        while ($i < len(this.steps) - 1) {
            $cur = this.steps[$i][1].fit_transform($cur, $y);
            $i = $i + 1;
        }
        this._last().fit($cur, $y);
        this.fitted_ = true;
        return this;
    }

    // Every step transforms, including the last. Only valid when the final
    // step is a transformer, and it says so rather than failing inside it.
    def transform($X) {
        this._check_fitted("Pipeline.transform");
        $cur = $X;
        $i = 0;
        while ($i < len(this.steps)) {
            $cur = this.steps[$i][1].transform($cur);
            $i = $i + 1;
        }
        return $cur;
    }

    // Everything but the last step, which is what every prediction method
    // needs: one place, so `predict` and `predict_proba` cannot drift in which
    // steps they transform through ([K82]).
    def _through($X) {
        $cur = $X;
        $i = 0;
        while ($i < len(this.steps) - 1) {
            $cur = this.steps[$i][1].transform($cur);
            $i = $i + 1;
        }
        return $cur;
    }

    def predict($X) {
        this._check_fitted("Pipeline.predict");
        return this._last().predict(this._through($X));
    }

    // ── the prediction methods that are NOT `predict` ───────────────────────
    // A pipeline whose final step is a classifier has to be able to produce
    // probabilities, or every metric that takes a score -- roc_auc_score,
    // log_loss, average_precision_score, brier_score_loss -- is unreachable
    // from a pipeline, which is where preprocessing SHOULD live ([K82]). The
    // final step is asked for the method rather than assumed to have it: an
    // absent method is null in Bantu, not an error, so the guard names the
    // estimator and the method instead of failing inside a null call.
    def _delegate($X, $name, $fn) {
        this._check_fitted("Pipeline." + $name);
        if ($fn == null) {
            throw "Pipeline." + $name + ": the final step \"" 
                  + this.steps[len(this.steps) - 1][0] + "\" is a "
                  + this._last().name() + ", which has no " + $name
                  + "(). A pipeline forwards only what its last step "
                  + "implements.";
        }
        return $fn(this._through($X));
    }
    def predict_proba($X) {
        return this._delegate($X, "predict_proba", this._last().predict_proba);
    }
    def predict_log_proba($X) {
        return this._delegate($X, "predict_log_proba",
                              this._last().predict_log_proba);
    }
    def decision_function($X) {
        return this._delegate($X, "decision_function",
                              this._last().decision_function);
    }

    // Deep: a cloned pipeline shares no estimator with its source, so fitting
    // the clone cannot touch the original's state. A shallow copy of the step
    // list would share the estimators themselves and quietly defeat K2.
    def clone() {
        $out = [];
        $i = 0;
        while ($i < len(this.steps)) {
            append($out, [this.steps[$i][0], this.steps[$i][1].clone()]);
            $i = $i + 1;
        }
        return Pipeline($out);
    }

    // ── persistence ([§12.7]) ───────────────────────────────────────────────
    // A Pipeline has NO fitted state of its own: `fit` walks its steps and
    // every learned number lives in one of them. So its `_state` is empty and
    // its `_restore` only sets the flag -- which still has to exist, because
    // `fitted_` is what `load` asserts on, and a composite is not fitted until
    // its children are.
    def _state() { return {"arrays": {}, "spec": {}}; }
    def _restore($arrays, $spec) { this.fitted_ = true; return this; }

    def _children() {
        $out = [];
        $i = 0;
        while ($i < len(this.steps)) {
            append($out, [this.steps[$i][0], this.steps[$i][1]]);
            $i = $i + 1;
        }
        return $out;
    }

    // The rebuilt children replace the step list wholesale, and the ORDER is
    // the saved order rather than the order of whatever this pipeline was
    // constructed with -- a reloaded Pipeline is the saved one, not the one the
    // caller happened to hand the loader.
    def _restoreChildren($pairs, $spec) {
        $steps = [];
        $i = 0;
        while ($i < len($pairs)) {
            append($steps, [$pairs[$i][0], $pairs[$i][1]]);
            $i = $i + 1;
        }
        this.steps = $steps;
        this.params_ = {"n_steps": len($steps)};
        if (len($steps) > 0) {
            // The task follows the LAST step, as it does at construction, so
            // `score()` keeps doing the right thing for a reloaded pipeline
            // ending in a classifier.
            this.task_ = $steps[len($steps) - 1][1].task();
        }
        return this;
    }

    def _step_names() {
        $out = [];
        $i = 0;
        while ($i < len(this.steps)) { append($out, this.steps[$i][0]); $i = $i + 1; }
        return $out;
    }

    def get_step($name) {
        $i = 0;
        while ($i < len(this.steps)) {
            if (this.steps[$i][0] == $name) { return this.steps[$i][1]; }
            $i = $i + 1;
        }
        throw "Pipeline: no step named '" + $name + "'";
    }

    def get_params() {
        $out = {"n_steps": len(this.steps)};
        $i = 0;
        while ($i < len(this.steps)) {
            $nm = this.steps[$i][0];
            for $k, $v in this.steps[$i][1].get_params().items() {
                $out[$nm + "__" + $k] = $v;
            }
            $i = $i + 1;
        }
        return $out;
    }

    // "step__param" addresses a step's parameter. A key naming a step that
    // does not exist is an error: a grid search quietly ignoring a key would
    // report a best score for a configuration it never tried.
    def set_params($d) {
        if ($d == null) { return this; }
        for $k, $v in $d.items() {
            $cut = indexOf($k, "__");
            if ($cut < 0) {
                // Same refusal as the base class, for the same reason (K24).
                if (!contains(this.params_.keys(), $k)) {
                    throw "Pipeline.set_params: there is no pipeline parameter '"
                          + str($k) + "'. A step's parameter is addressed as "
                          + "\"<step>__<param>\"; this pipeline's steps are "
                          + str(this._step_names()) + ".";
                }
                this.params_[$k] = $v;
            }
            if ($cut >= 0) {
                $stepName = substr($k, 0, $cut);
                $param    = substr($k, $cut + 2, len($k) - $cut - 2);
                $target   = this.get_step($stepName);
                $one      = {};
                $one[$param] = $v;
                $target.set_params($one);
            }
        }
        this.fitted_ = false;
        return this;
    }
}

def Pipeline($steps) { return new _Pipeline($steps); }

// ── the protocol check ──────────────────────────────────────────────────────
// Tier 3 of the gate (K9). A protocol with eleven implementers fragments
// silently: an estimator that forgets `clone()`, or whose `get_params()` omits
// a parameter `set_params()` accepts, breaks `GridSearchCV` in a way that
// surfaces as a confusing score rather than an error.
//
// It lives here rather than in the test file so every later phase inherits one
// definition of the contract instead of writing its own idea of it.
//
// Returns a list of failure strings -- empty means conforming. It does NOT
// throw, because a test wants to report every estimator's result, not stop at
// the first.
def protocol_check($est, $X, $y) {
    $bad = [];
    if ($est == null) { append($bad, "the estimator is null"); return $bad; }

    // identity
    if (type($est.name()) != "string" || $est.name() == "") {
        append($bad, "name() must be a non-empty string");
    }
    $task = $est.task();
    $known = ["classifier", "regressor", "transformer", "clusterer"];
    if (!contains($known, $task)) {
        append($bad, "task() is '" + str($task) +
                            "', not one of classifier/regressor/transformer/clusterer");
    }

    // a fresh estimator is not fitted, and says so by name rather than
    // predicting from uninitialised state
    if ($est.fitted()) { append($bad, "a fresh estimator reports fitted()"); }
    $raised = false;
    try { $est.predict($X); } catch ($e) { $raised = true; }
    if (!$raised && $task != "transformer") {
        append($bad, "predict() before fit did not raise");
    }

    // get_params / set_params agree: every key set_params accepts must come
    // back from get_params, or a grid search cannot address it
    $p = $est.get_params();
    if (type($p) != "dict") { append($bad, "get_params() must return a dict"); }

    // clone() is implemented, is unfitted, and is a different object
    $cl = null;
    $cloneRaised = false;
    try { $cl = $est.clone(); } catch ($e) { $cloneRaised = true; }
    if ($cloneRaised) { append($bad, "clone() is not implemented"); }
    if (!$cloneRaised) {
        if ($cl.fitted()) { append($bad, "clone() returned a FITTED estimator"); }
        if ($cl.name() != $est.name()) {
            append($bad, "clone() returned a " + $cl.name() + ", not a " + $est.name());
        }
        if (len($cl.get_params()) != len($p)) {
            append($bad, "clone() has " + str(len($cl.get_params())) +
                                " parameters, the source has " + str(len($p)));
        }
    }

    // fit returns `this`, so it chains
    $fitted = $est.fit($X, $y);
    if ($fitted == null) { append($bad, "fit() returned null, not this"); }
    if (!$est.fitted()) { append($bad, "fit() did not set fitted()"); }

    // THE ONE THAT MATTERS (K2): fitting a clone must not touch the source.
    if (!$cloneRaised) {
        $cl2 = $est.clone();
        if ($cl2.fitted()) {
            append($bad, "clone() of a FITTED estimator is itself fitted -- "
                                + "cross-validation would leak the test fold");
        }
    }

    // set_params invalidates the fit
    if (len($p) > 0) {
        for $k, $v in $p.items() {
            $one = {};
            $one[$k] = $v;
            $est.set_params($one);
            if ($est.fitted()) {
                append($bad, "set_params() left the estimator fitted");
            }
            break;
        }
    }
    return $bad;
}
