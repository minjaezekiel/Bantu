// ════════════════════════════════════════════════════════════════════════════
//  bkit/persist.b — saving and loading fitted estimators.
//
//  Design: docs/bkit-architecture.md §12, written before any of this.
//
//  THE CONTAINER IS btorch'S, EXTENDED -- NOT A SECOND ONE. [C3] is explicit
//  that the twelve load-failure messages already exist and should not be
//  written thrice, and btorch/serialize.b has them plus the magic, the version
//  gate, the length check and the SHA-256. It also already accepts a DICT OF
//  ARRAYS rather than only a Module, which is exactly the shape an estimator's
//  state reduces to. What it lacked was `kind`; it now takes an optional `kind`
//  and `spec`, and a file written without them reads as "btorch.module", so
//  every checkpoint written before that change stays loadable.
//
//  THIS IS THE ONLY FILE IN bkit THAT KNOWS btorch EXISTS, which is why btorch
//  is an optionalDependency rather than a dependency -- the same treatment
//  compose.b gets for arctic ([K37]). Includes are per-file, so a user who
//  never imports persist.b never loads an autograd engine.
//
//  THERE IS NO REFLECTION IN BANTU, so each estimator declares its own state.
//  That is measured, not assumed: keys(obj) on a class instance returns [] and
//  str(obj) is "<instance>". Which is the better outcome anyway -- a reflective
//  dump persists internal scratch along with real state and breaks silently on
//  a refactor that renames a field.
//
//      _state()                 -> {"arrays": {name -> ndarray},
//                                   "spec":   {JSON-able}}
//      _restore($arrays, $spec) -> puts a fresh estimator back in that state
//                                  and marks it fitted
//
//  PARAMETERS ARE NOT PART OF IT. Every estimator already exposes get_params()
//  and accepts set_params(), so the parameter dict comes free and uniformly;
//  _state() carries only FITTED state. That is what keeps each implementation
//  to a few lines.
//
//  AND A LOADED MODEL MUST NOT ARRIVE AT `fitted` THROUGH set_params, which
//  INVALIDATES THE FIT ([K68]). So the factory takes the parameter dict
//  directly and _restore is what sets fitted_: the one path through base.b that
//  would quietly undo a load is not on it.
//
//  Run the gates:  bantu run tests/bkit_persist_test.b
// ════════════════════════════════════════════════════════════════════════════

include "../numba/numba.b" as np;
include "./base.b" as base;
include "../btorch/serialize.b" as btsd;

include "./preprocess.b" as pre;
include "./linear.b" as lin;
include "./compose.b" as comp;
include "./tree.b" as tree;
include "./ensemble.b" as ens;
include "./decompose.b" as dec;
include "./cluster.b" as cl;
include "./neighbors.b" as nbr;

$KIND = "bkit.estimator";
$SPEC_VERSION = 1;

// ── the registry ────────────────────────────────────────────────────────────
// `load` has only a string from the header, so reconstruction goes through a
// table of factories. A name the table does not know is refused WITH the name
// it read and the list it knows -- not with a null dereference three frames
// later, which is what looking the factory up and calling it blind would give.
//
// EVERY FACTORY TAKES NO ARGUMENTS, and that is the whole trick. The
// thirty-seven constructors in this package disagree about their shape -- some take a dict,
// some take eight positional arguments, some take none -- so a table that
// matched each signature would be thirty-seven chances to transpose two
// parameters, silently, in the one code path whose job is fidelity.
//
// It does not need to. Missing arguments arrive as null in Bantu, so a bare
// call gives DEFAULTS; and the protocol already guarantees that every key
// set_params accepts comes back from get_params ([§2], asserted by
// protocol_check). So `load` constructs a default estimator and replays the
// saved parameter dict through set_params, which is one uniform path for all of
// them -- and which RE-VALIDATES every value on the way in ([K68]), so a
// tampered or hand-edited header meets the same checks a constructor applies.
// THIS TABLE IS THE COVERAGE LIST, NOT A WISH LIST. It names exactly the
// estimators that implement `_state`/`_restore`, and `tests/bkit_persist_test.b`
// asserts that EVERY name in it has a round-trip case -- so a new estimator
// registered without a test fails, rather than being registered, untested, and
// discovered by whoever first reloads one. `save` on an estimator that is not
// listed refuses by name and says what is.
//
// All 39 are here as of K11 part 4 -- the 37 leaf estimators plus the two
// COMPOSITES, whose state is their children's and whose recursion this file
// drives ([§12.7]): a composite describes its children and accepts them back,
// and the registry that turns a saved name into a fresh estimator is here.
def _registry() {
    return {
        // preprocess.b
        "StandardScaler":           def() { return pre.StandardScaler(); },
        "MinMaxScaler":             def() { return pre.MinMaxScaler(); },
        "RobustScaler":             def() { return pre.RobustScaler(); },
        "MaxAbsScaler":             def() { return pre.MaxAbsScaler(); },
        "Normalizer":               def() { return pre.Normalizer(); },
        "Binarizer":                def() { return pre.Binarizer(); },
        "SimpleImputer":            def() { return pre.SimpleImputer(); },
        "PolynomialFeatures":       def() { return pre.PolynomialFeatures(); },
        "LabelEncoder":             def() { return pre.LabelEncoder(); },
        "OrdinalEncoder":           def() { return pre.OrdinalEncoder(); },
        "OneHotEncoder":            def() { return pre.OneHotEncoder(); },
        // linear.b
        "LinearRegression":         def() { return lin.LinearRegression(); },
        "Ridge":                    def() { return lin.Ridge(); },
        "Lasso":                    def() { return lin.Lasso(); },
        "ElasticNet":               def() { return lin.ElasticNet(); },
        "LogisticRegression":       def() { return lin.LogisticRegression(); },
        "SGDRegressor":             def() { return lin.SGDRegressor(); },
        "SGDClassifier":            def() { return lin.SGDClassifier(); },
        // tree.b
        "DecisionTreeRegressor":  def() { return tree.DecisionTreeRegressor(); },
        "DecisionTreeClassifier": def() { return tree.DecisionTreeClassifier(); },
        // ensemble.b
        "GradientBoostingRegressor":  def() { return ens.GradientBoostingRegressor(); },
        "GradientBoostingClassifier": def() { return ens.GradientBoostingClassifier(); },
        "RandomForestRegressor":      def() { return ens.RandomForestRegressor(); },
        "RandomForestClassifier":     def() { return ens.RandomForestClassifier(); },
        "ExtraTreesRegressor":        def() { return ens.ExtraTreesRegressor(); },
        "ExtraTreesClassifier":       def() { return ens.ExtraTreesClassifier(); },
        // decompose.b
        "PCA":                   def() { return dec.PCA(); },
        "TruncatedSVD":          def() { return dec.TruncatedSVD(); },
        // cluster.b
        "KMeans":                def() { return cl.KMeans(); },
        "DBSCAN":                def() { return cl.DBSCAN(); },
        "GaussianMixture":       def() { return cl.GaussianMixture(); },
        // neighbors.b
        "KNeighborsClassifier":  def() { return nbr.KNeighborsClassifier(); },
        "KNeighborsRegressor":   def() { return nbr.KNeighborsRegressor(); },
        "GaussianNB":            def() { return nbr.GaussianNB(); },
        "MultinomialNB":         def() { return nbr.MultinomialNB(); },
        "BernoulliNB":           def() { return nbr.BernoulliNB(); },
        "LinearSVC":             def() { return nbr.LinearSVC(); },
        // The composites. Their factories take no steps, because the structure
        // comes from the saved spec rather than from the constructor ([§12.7]):
        // a two-step and a three-step Pipeline are the same call.
        "Pipeline":              def() { return base.Pipeline([]); },
        "ColumnTransformer":     def() { return comp.ColumnTransformer([], null); }
    };
}

def known() {
    $k = [];
    for $name, $f in _registry().items() { append($k, $name); }
    return $k;
}

// ── collecting an estimator's state, recursively ───────────────────────────
// A composite's state is its children's ([§12.7]), so this walks `_children()`
// and returns the arrays with each child's namespaced under its key, plus a
// list of child descriptors for the header. A leaf's `_children()` is empty, so
// the walk costs it one comparison and the recursion stops at depth 1 for
// everything but a nested composite -- and a Pipeline of Pipelines works by
// construction rather than by special case, because a child is collected by
// exactly this function.
def _collect($est, $who) {
    $name = $est.name();
    // Both checks are here rather than in `save`, and both apply at every depth.
    // A CHILD can be unfitted while its parent reports fitted: `set_params` on a
    // step clears that step's flag ([K68]) and nothing propagates to the
    // pipeline, so a half-fitted composite is reachable through the public API
    // and this is what refuses it -- naming the step.
    if (!contains(known(), $name)) {
        throw $who + ": '" + $name + "' is not in the estimator registry, so a "
              + "loader could not reconstruct it. Registered: " + str(known());
    }
    if (!$est.fitted()) {
        throw $who + ": " + $name + " is not fitted. There is no state to save "
              + "-- fit it first, or carry its parameters with get_params().";
    }
    $st = $est._state();
    if (type($st) != "dict" || type($st.arrays) != "dict" || type($st.spec) != "dict") {
        throw $who + ": " + $name + "._state() must return "
              + "{\"arrays\": dict, \"spec\": dict}";
    }
    $arrays   = $st.arrays;
    $children = [];
    $kids = $est._children();
    $i = 0;
    while ($i < len($kids)) {
        $key   = $kids[$i][0];
        $child = $kids[$i][1];
        if ($child == null) {
            throw $who + ": " + $name + "'s child '" + str($key) + "' is null";
        }
        $sub = _collect($child, $who + " -> " + str($key));
        $arrays = base.merge_arrays([$arrays,
                                     base.prefix_arrays($key, $sub.arrays)]);
        append($children, {"key": $key, "estimator": $child.name(),
                           "params": $child.get_params(), "state": $sub.spec,
                           "children": $sub.children,
                           "structure": $sub.structure});
        $i = $i + 1;
    }
    return {"arrays": $arrays, "spec": $st.spec, "children": $children,
            "structure": $est._structure()};
}

// The parameters an estimator OWNS, as opposed to the ones it forwards to a
// child: every key without "__" in it. A leaf has only these.
def _ownParams($params) {
    $out = {};
    for $k, $v in $params.items() {
        if (indexOf($k, "__") < 0) { $out[$k] = $v; }
    }
    return $out;
}

// Rebuild one estimator -- and, if the header says it has children, its whole
// subtree. THE ORDER HERE IS THE CONTRACT ([§12.5], one level up):
//
//   1. construct from defaults;
//   2. install the STRUCTURE, if the estimator declares any, because a
//      composite may have nowhere to put a child until it exists;
//   3. rebuild and restore every child, each from its own namespaced slice;
//   4. hand the children back;
//   5. replay the parameters through set_params, which also re-validates them
//      ([K68]);
//   6. restore this estimator's own state LAST, because that is what sets
//      fitted_ -- and a composite is not fitted until its children are.
//
// STEP 5 REPLAYS ONLY THE ESTIMATOR'S OWN PARAMETERS, and the two attempts
// before that one are worth recording, because both failed for reasons that are
// the rest of the package working correctly.
//
// A composite's `get_params()` carries `step__param` keys ([§2]) --
// "sc__with_mean", "ridge__alpha" -- that address through to its children.
//
//   * Replay them BEFORE the children exist and `set_params` refuses with "no
//     step named 'sc'": the right refusal to the wrong question, since
//     addressing resolves against the step list.
//   * Replay them AFTER, and each one calls `set_params` on the CHILD, which
//     CLEARS THAT CHILD'S fitted_ ([K68]) -- so a correctly restored
//     StandardScaler arrives at `transform` unfitted. K68 doing exactly its job,
//     one level down from where it was designed.
//
// And they are REDUNDANT either way: every child's own parameters are replayed
// during its own `_rebuild`, so a composite's addressed keys carry nothing that
// has not already been set. The only parameters a composite genuinely owns are
// the plain ones -- `n_steps`, `remainder` -- so the replay filters out any key
// containing "__". For a leaf that filter removes nothing, which is why there is
// one sequence here rather than a branch.
def _rebuild($reg, $name, $params, $node, $arrays, $who) {
    if (!contains(known(), $name)) {
        throw $who + ": the file holds a '" + $name + "', which is not in this "
              + "build's estimator registry. Registered: " + str(known());
    }
    if (type($params) != "dict") {
        throw $who + ": no parameter dict for " + $name;
    }
    $est = $reg[$name]();
    $kids = $node.children;
    if (type($kids) != "list") { $kids = []; }
    // The structure first, because a composite may need it before it has
    // anywhere to put a child. No estimator is named here: the hook is the
    // whole interface ([§12.7]).
    $struct = $node.structure;
    if (type($struct) == "dict" && len($struct) > 0) {
        $keys = [];
        $i = 0;
        while ($i < len($kids)) { append($keys, $kids[$i].key); $i = $i + 1; }
        $est._restoreStructure($keys, $struct);
    }
    if (len($kids) > 0) {
        $pairs = [];
        $i = 0;
        while ($i < len($kids)) {
            $k = $kids[$i];
            if (type($k) != "dict" || type($k.estimator) != "string") {
                throw $who + ": child " + str($i) + " of '" + $name
                      + "' has no estimator name";
            }
            append($pairs, [$k.key,
                            _rebuild($reg, $k.estimator, $k.params, $k,
                                     base.strip_prefix($arrays, $k.key),
                                     $who + " -> " + str($k.key))]);
            $i = $i + 1;
        }
        $est._restoreChildren($pairs, $node);
    }
    $est.set_params(_ownParams($params));
    $est._restore($arrays, $node.state);
    return $est;
}

// ── save ────────────────────────────────────────────────────────────────────
// The arrays go to the payload through nd_tobytes, which is exact by
// construction. Everything else -- the name, the parameters, resolved counts,
// an objective string, a boolean -- goes in the JSON header.
//
// WHICH TURNED OUT NOT TO BE EXACT, and fixing it was the first act of this
// phase: json.stringify serialized non-integral doubles at SIX SIGNIFICANT
// DIGITS, integral doubles above 2^63 through an undefined (long long) cast,
// and NaN/inf as text JSON has no syntax for -- while json.parse returned null
// for any subnormal, because std::stod throws on strtod's ERANGE. A tol of
// 1e-9 or an alpha of 1/3 would have come back as a DIFFERENT NUMBER, and
// `predict` would then have been bit-identical to nothing. See
// tests/lang_json_test.b.
def save($est, $path) {
    $who = "bkit.persist.save";
    if ($est == null) { throw $who + ": estimator is null"; }
    if (type($path) != "string") {
        throw $who + "(est, path): path must be a string, got " + type($path);
    }
    $name = $est.name();
    // The registry and fitted checks live in `_collect` alone, which `save`
    // calls on this estimator and then recursively on every child. They used to
    // be here as well, and the duplicate made the recursive copy dead for the
    // top level -- so a mutation removing it survived the whole suite ([K81]).
    // One implementation, and its message carries the path to whichever child
    // failed.
    $st = _collect($est, $who);
    $spec = {
        "spec_version": $SPEC_VERSION,
        "estimator":    $name,
        "task":         $est.task(),
        "params":       $est.get_params(),
        "state":        $st.spec,
        "children":     $st.children,
        "structure":    $st.structure
    };
    return btsd.save($st.arrays, $path, $KIND, $spec);
}

// ── load ────────────────────────────────────────────────────────────────────
def load($path) {
    $who = "bkit.persist.load";
    $file = btsd.load($path);
    // The kind check comes BEFORE anything is read out of the spec, because a
    // btorch checkpoint and a bkit estimator are both valid .btsd files and the
    // difference is exactly this field. Reading a Module's entries as an
    // estimator's would fail later and less clearly.
    if ($file.kind != $KIND) {
        throw $who + ": '" + $path + "' holds a '" + str($file.kind)
              + "', not a '" + $KIND + "'. One container serves every package "
              + "in this ecosystem ([C3]); load it with the one that wrote it.";
    }
    $spec = $file.spec;
    if (type($spec) != "dict") {
        throw $who + ": '" + $path + "' has no estimator spec in its header";
    }
    $sv = $spec.spec_version;
    if (type($sv) != "number") {
        throw $who + ": '" + $path + "' has no spec_version";
    }
    if ($sv > $SPEC_VERSION) {
        throw $who + ": '" + $path + "' was written with estimator spec v"
              + str($sv) + ", and this reader understands v" + str($SPEC_VERSION)
              + " -- refusing rather than reading it best-effort, because a "
              + "field this reader does not know about is a field it would "
              + "silently drop";
    }
    $name = $spec.estimator;
    if (type($name) != "string") {
        throw $who + ": '" + $path + "' does not say which estimator it holds";
    }
    $reg = _registry();
    if (!contains(known(), $name)) {
        throw $who + ": '" + $path + "' holds a '" + $name + "', which is not in "
              + "this build's estimator registry. Registered: " + str(known());
    }
    $params = $spec.params;
    if (type($params) != "dict") {
        throw $who + ": '" + $path + "' has no parameter dict for " + $name;
    }
    // `_rebuild` does the construct-validate-recurse-restore sequence, whose
    // ORDER is the contract: set_params deliberately CLEARS fitted_ ([K68]) and
    // _restore is what sets it, so a correctness that depends on statement
    // order needs an assertion rather than a comment. The one below is it: if a
    // future edit reorders them, or an estimator's _restore forgets the flag,
    // the load fails HERE instead of returning a model that silently refuses to
    // predict.
    $est = _rebuild($reg, $name, $params, $spec, $file.entries, $who);
    if (!$est.fitted()) {
        throw $who + ": " + $name + "._restore left the estimator UNFITTED, so "
              + "it would refuse to predict. _restore is what must set fitted_, "
              + "and it must run AFTER set_params, which clears it.";
    }
    return $est;
}

// What a file holds, without reconstructing it. For a caller deciding whether
// it wants the thing before paying to build it, and for `bantu inspect`-shaped
// tooling later.
def peek($path) {
    $file = btsd.load($path);
    $out = {"kind": $file.kind, "entries": $file.order};
    if (type($file.spec) == "dict") {
        $out["estimator"]    = $file.spec.estimator;
        $out["task"]         = $file.spec.task;
        $out["spec_version"] = $file.spec.spec_version;
        $out["params"]       = $file.spec.params;
    }
    return $out;
}

def version() { return "bkit.persist 1.0.0 (.btsd with kind: bkit.estimator)"; }
