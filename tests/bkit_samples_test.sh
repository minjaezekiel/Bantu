#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────
#  bkit_samples_test.sh — K12's CI gate for the examples and the docs.
#
#  Two jobs, the same two btorch's gate has:
#
#    1. Run every sample in samples/bkit/ and require "RESULT: ALL GREEN".
#       The six gates need datasets that are NOT in the repository, so they
#       are skipped unless get_datasets.sh has been run; the covertype gate
#       takes ~217 s even then, so it needs BKIT_RUN_GATES=1 as well.
#    2. EXTRACT every ```bantu block from docs/bkit.md and
#       docs/bkit-tutorial.md and run every one.
#
#  Job 2 exists because of numba's B5 correction: "documented examples run in
#  CI" was once claimed in that project and was false -- two of nine failed the
#  first time a runner was pointed at them. The claim is worth nothing unless
#  something executes it, so this does.
#
#  Doc blocks are SNIPPETS, not programs: they use names the prose introduced.
#  The runner prepends a preamble defining those names. A block that
#  demonstrates an ERROR is marked `// EXPECT-RAISES` in the doc and is
#  required to fail.
#
#  Usage:  BANTU=./bantu bash tests/bkit_samples_test.sh
#          BKIT_RUN_GATES=1 BANTU=./bantu bash tests/bkit_samples_test.sh
# ─────────────────────────────────────────────────────────────────────────
set -u

BANTU="${BANTU:-bantu}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Resolve BANTU to an ABSOLUTE path: the doc blocks run from a temp directory
# so that a block writing "model.btsd" does not drop a file in the repository,
# and a relative ./bantu stops resolving the moment we cd.
case "$BANTU" in
    /*) ;;
    */*) BANTU="$ROOT/$BANTU" ;;
    *)  BANTU="$(command -v "$BANTU" || echo "$BANTU")" ;;
esac
[ -x "$BANTU" ] || { echo "  [FAIL] no executable bantu at '$BANTU'"; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

pass=0; fail=0; skip=0
ok()      { pass=$((pass+1)); echo "  ok      $*"; }
bad()     { fail=$((fail+1)); echo "  FAIL    $*"; }
skipped() { skip=$((skip+1)); echo "  skip    $*"; }

echo "════════════════════════════════════════════════════════════════"
echo "  bkit samples and documented examples"
echo "  binary: $BANTU"
echo "════════════════════════════════════════════════════════════════"
echo
echo "── samples/bkit/*.b ──"

DATA_DIR="${BANTU_BKIT_DATA:-$HOME/.bantu/datasets/bkit}"
have() { [ -f "$DATA_DIR/$1" ]; }

for s in samples/bkit/*.b; do
    name="$(basename "$s")"
    case "$name" in
        datasets.b) continue ;;          # a library, not a program
        gate_adult.b)
            have adult.data || { skipped "$name (no adult.data in $DATA_DIR — run samples/bkit/get_datasets.sh)"; continue; } ;;
        gate_california.b)
            have cal_housing.data || { skipped "$name (no cal_housing.data in $DATA_DIR)"; continue; } ;;
        gate_cancer.b)
            have wdbc.data || { skipped "$name (no wdbc.data in $DATA_DIR)"; continue; } ;;
        gate_covertype.b)
            have covtype.data || { skipped "$name (no covtype.data in $DATA_DIR)"; continue; }
            # 209 s of fit. Run it only when asked.
            [ "${BKIT_RUN_GATES:-0}" = "1" ] || { skipped "$name (set BKIT_RUN_GATES=1 — it takes ~217 s)"; continue; } ;;
    esac
    out="$(cd "$WORK" && "$BANTU" --quiet run "$ROOT/$s" 2>&1)"; rc=$?
    # A gate ASSERTS, so it must say so; a demonstration program only has to
    # run clean. Requiring "ALL GREEN" from a program that checks nothing would
    # be a verdict nobody earned.
    case "$name" in
        gate_*) if echo "$out" | grep -q "RESULT: ALL GREEN"; then ok "$name"
                else bad "$name"; echo "$out" | tail -8 | sed 's/^/            /'; fi ;;
        *)      if [ "$rc" -eq 0 ] && ! echo "$out" | grep -qE "\[FATAL\]|\[error\]|RUNTIME ERROR|REFERENCE ERROR|SYNTAX ERROR"; then ok "$name"
                else bad "$name"; echo "$out" | grep -E "\[FATAL\]|\[error\]" | head -3 | sed 's/^/            /'; fi ;;
    esac
done

echo
echo "── documented examples ──"

# The preamble. Every name the docs' snippets rely on, defined once. The data
# is small on purpose: this gate checks that the documented CALLS are real,
# not that the models are any good.
cat > "$WORK/preamble.b" <<'PRE'
include "ROOT/bkit/base.b"       as base;
include "ROOT/bkit/preprocess.b" as pre;
include "ROOT/bkit/selection.b"  as sel;
include "ROOT/bkit/metrics.b"    as metrics;
include "ROOT/bkit/linear.b"     as lin;
include "ROOT/bkit/compose.b"    as compose;
include "ROOT/bkit/tree.b"       as tree;
include "ROOT/bkit/ensemble.b"   as ens;
include "ROOT/bkit/decompose.b"  as decompose;
include "ROOT/bkit/cluster.b"    as cluster;
include "ROOT/bkit/neighbors.b"  as nbr;
include "ROOT/bkit/persist.b"    as persist;
include "ROOT/bkit/compose.b"    as comp;
include "ROOT/arctic/arctic.b"   as arctic;
include "ROOT/samples/bkit/datasets.b" as ds;

nd_seed(1);

// A small regression problem, and a binary classification problem over the
// same rows, so one fixture serves both kinds of block. Six columns, because
// the ColumnTransformer block addresses columns 3 and 4.
$X  = nd_random_uniform([120, 6], 0.0 - 1.0, 1.0);
$y  = nd_add(nd_multiply(nd_ravel(nd_slice($X, [null, [0, 1, 1]])), 3.0, null),
             nd_multiply(nd_ravel(nd_slice($X, [null, [1, 2, 1]])), 0.0 - 2.0, null), null);
$yc = nd_astype(nd_greater($y, 0.0, null), "f64");

// The split every block that mentions $sp relies on.
$sp  = sel.train_test_split($X, $yc, 0.3, true, $yc);
$spr = sel.train_test_split($X, $y,  0.3, true, null);

$groups = nd_astype(nd_floor(nd_divide(nd_arange(0.0, 120.0, 1.0), 10.0, null)), "f64");

$est  = lin.Ridge(1.0, true);
$m    = lin.Ridge(1.0, true);
$m.fit($X, $y);
$clf  = lin.LogisticRegression(1.0, true, 200, 1.0e-8);
$clf.fit($X, $yc);

$pipe = base.Pipeline([["scale", pre.StandardScaler(true, true)],
                       ["clf",   lin.LogisticRegression(1.0, true, 200, 1.0e-8)]]);
$pipe.fit($X, $yc);

$scaler = pre.StandardScaler(true, true);
$Ztr = $scaler.fit_transform($X, null);
$Zte = $scaler.transform($X);
$Z   = $Ztr;

$y_true = $yc;
$y_pred = $clf.predict($X);
$y_score = nd_ravel(nd_slice($clf.predict_proba($X), [null, [1, 2, 1]]));
$y_prob  = $clf.predict_proba($X);

$X_test = $sp.X_test;  $y_test = $sp.y_test;
$X_train = $sp.X_train; $y_train = $sp.y_train;

$imp = pre.SimpleImputer("median", null);
$NAN = nd_get(nd_sqrt(nd([0.0 - 1.0], "f64"), null), 0);
$X_with_nan = nd_copy($X);
nd_set($X_with_nan, [3, 2], $NAN);

$usv = nd_svd(nd_subtract($X, nd_mean($X, 0, true), null), false);
$CKPT = "doc_model.btsd";

// Blocks that print a fitted linear model's parts want one that is fitted.
$lr = lin.LinearRegression(true);
$lr.fit($X, $y);

// `$labels` is what a block STRATIFIES on or fits a classifier to. A doc that
// stratified a continuous target would be documenting an error.
$labels = $yc;

// A reloaded model, for the bit-identity blocks.
persist.save($m, "preamble_model.btsd");
$back = persist.load("preamble_model.btsd");

$grid  = {"alpha": [0.01, 0.1, 1.0]};
$X_new = $X;
$dict  = {"alpha": 0.5};

// A three-column headerless CSV, for the arctic block: one text column and
// two numeric, which is the shape every loader in samples/bkit/ reads.
$path = "doc_fixture.csv";
writefile($path, "alpha, 1, 2\nbeta, 3, 4\nalpha, 5, 6\n");
PRE
sed -i.bak "s|ROOT|$ROOT|g" "$WORK/preamble.b" && rm -f "$WORK/preamble.b.bak"

# Extract the blocks. awk writes each ```bantu ... ``` body to its own file,
# tagged with the doc it came from so a failure says where to look.
for doc in docs/bkit.md docs/bkit-tutorial.md; do
    tag="$(basename "$doc" .md)"
    awk -v dir="$WORK" -v tag="$tag" '
      /^```bantu$/ { n++; inblk=1; f=sprintf("%s/%s__%02d.b", dir, tag, n); next }
      /^```$/      { inblk=0; next }
      inblk        { print > f }
    ' "$doc"
    echo "  $doc: $(ls "$WORK/$tag"__*.b 2>/dev/null | wc -l | tr -d ' ') blocks"
done

for blk in "$WORK"/*__*.b; do
    [ -f "$blk" ] || continue
    name="$(basename "$blk" .b)"
    expect_raises=0
    grep -q "EXPECT-RAISES" "$blk" && expect_raises=1

    # A block marked NEEDS-DATASETS reads a real dataset. It runs when
    # get_datasets.sh has been run and is skipped, loudly, when it has not --
    # the gate it mirrors (samples/bkit/gate_adult.b) is skipped on the same
    # condition a few lines above.
    if grep -q "NEEDS-DATASETS" "$blk" && ! have adult.data; then
        skipped "$name (NEEDS-DATASETS — run samples/bkit/get_datasets.sh)"
        continue
    fi

    # A block's own `include "bkit/..."` is written for a reader whose bkit
    # sits next to their code, so the path is rewritten to this tree's --
    # which also checks that it names a real file.
    sed "s|include \"bkit/|include \"$ROOT/bkit/|g" "$blk" > "$WORK/blk.b"
    cat "$WORK/preamble.b" "$WORK/blk.b" > "$WORK/run.b"

    out="$(cd "$WORK" && "$BANTU" --quiet run "$WORK/run.b" 2>&1)"
    rc=$?
    failed=0
    echo "$out" | grep -qE "\[FATAL\]|\[error\]|RUNTIME ERROR|REFERENCE ERROR|SYNTAX ERROR" && failed=1
    [ "$rc" -ne 0 ] && failed=1

    if [ "$expect_raises" = "1" ]; then
        if [ "$failed" = "1" ]; then ok "$name (raises, as documented)"
        else bad "$name — documented as raising, but it did not"; fi
    else
        if [ "$failed" = "0" ]; then ok "$name"
        else
            bad "$name"
            echo "$out" | grep -E "\[FATAL\]|\[error\]|ERROR" | head -3 | sed 's/^/            /'
        fi
    fi
done

echo
echo "════════════════════════════════════════════════════════════════"
echo "  PASS: $pass   FAIL: $fail   SKIP: $skip"
echo "════════════════════════════════════════════════════════════════"
if [ "$fail" -gt 0 ]; then echo "  RESULT: FAILURES PRESENT"; exit 1; fi
echo "  RESULT: ALL GREEN"
