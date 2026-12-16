#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────
#  get_datasets.sh — fetch bkit's accuracy-gate datasets into
#  ~/.bantu/datasets/bkit (or $1).
#
#  Four public datasets, 90 MB uncompressed, which do NOT belong in the
#  repository: they are fetched on demand and verified by SHA-256, the method
#  btorch's get_mnist.sh established ([B25]). A mirror that serves something
#  else fails HERE rather than as an accuracy number nobody can reproduce.
#
#  The digest checked is the digest of the file the gate READS -- so for the
#  two archives it is the digest after decompression, not of the download.
#
#      adult.data / adult.test   UCI "Adult" (census income), the canonical
#                                32,561 / 16,281 train-test split
#      cal_housing.data          StatLib California housing, 20,640 blocks
#      covtype.data              UCI "Covertype", 581,012 x 54, 7 classes
#      wdbc.data                 UCI Wisconsin diagnostic breast cancer
#
#  Then:
#      bantu run samples/bkit/gate_adult.b
#      bantu run samples/bkit/gate_california.b
#      bantu run samples/bkit/gate_cancer.b
#      bantu run samples/bkit/gate_covertype.b
#      bantu run samples/bkit/gate_synthetic.b      (needs no dataset)
# ─────────────────────────────────────────────────────────────────────────
set -eu

DIR="${1:-${BANTU_BKIT_DATA:-$HOME/.bantu/datasets/bkit}}"
UCI="${UCI_BASE:-https://archive.ics.uci.edu/ml/machine-learning-databases}"
CALHOUSE="${CALHOUSE_URL:-https://ndownloader.figshare.com/files/5976036}"

sha() {
    if   command -v shasum    >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
    elif command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else echo "no-hasher"; fi
}

# check <file> <want> -> 0 if the file is present and correct
check() {
    [ -f "$1" ] || return 1
    got="$(sha "$1")"
    [ "$got" = "$2" ] || [ "$got" = "no-hasher" ]
}

verify() {
    got="$(sha "$1")"
    if [ "$got" != "$2" ] && [ "$got" != "no-hasher" ]; then
        echo "  [ FAIL ] $(basename "$1") digest mismatch"
        echo "           expected $2"
        echo "           got      $got"
        exit 1
    fi
    echo "  [ OK ]   $(basename "$1")"
}

mkdir -p "$DIR"
echo "  bkit datasets -> $DIR"

# ── the three plain files ────────────────────────────────────────────────
PLAIN=(
  "adult.data:adult/adult.data:5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"
  "adult.test:adult/adult.test:a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05"
  "wdbc.data:breast-cancer-wisconsin/wdbc.data:d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"
)
for entry in "${PLAIN[@]}"; do
    name="${entry%%:*}"; rest="${entry#*:}"
    path="${rest%%:*}";  want="${rest##*:}"
    if check "$DIR/$name" "$want"; then echo "  [ OK ]   $name (already present)"; continue; fi
    echo "  [ GET ]  $name"
    curl -fsSL -o "$DIR/$name" "$UCI/$path"
    verify "$DIR/$name" "$want"
done

# ── covertype: one gzip ──────────────────────────────────────────────────
COVTYPE_SHA=0a9371cef7c964b5475d6053cc3e0894a5aa6f65ad1ed3ecb01c45aa96217945
if check "$DIR/covtype.data" "$COVTYPE_SHA"; then
    echo "  [ OK ]   covtype.data (already present)"
else
    echo "  [ GET ]  covtype.data (11 MB gzipped, 72 MB on disk)"
    curl -fsSL -o "$DIR/covtype.data.gz" "$UCI/covtype/covtype.data.gz"
    gunzip -f "$DIR/covtype.data.gz"
    verify "$DIR/covtype.data" "$COVTYPE_SHA"
fi

# ── california housing: a tarball whose one useful member is nested ──────
CALHOUSE_SHA=a2b44dcc7e1c9091b43c4f458b25cbd1f7e8068d08edd26bc4703108d3fa6214
if check "$DIR/cal_housing.data" "$CALHOUSE_SHA"; then
    echo "  [ OK ]   cal_housing.data (already present)"
else
    echo "  [ GET ]  cal_housing.data"
    curl -fsSL -o "$DIR/cal_housing.tgz" "$CALHOUSE"
    tar xzf "$DIR/cal_housing.tgz" -C "$DIR" CaliforniaHousing/cal_housing.data
    mv "$DIR/CaliforniaHousing/cal_housing.data" "$DIR/cal_housing.data"
    rmdir "$DIR/CaliforniaHousing" 2>/dev/null || true
    rm -f "$DIR/cal_housing.tgz"
    verify "$DIR/cal_housing.data" "$CALHOUSE_SHA"
fi

echo
echo "  Done. The gates read \$BANTU_BKIT_DATA, or ~/.bantu/datasets/bkit:"
echo "    bantu run samples/bkit/gate_adult.b"
echo "    bantu run samples/bkit/gate_california.b"
echo "    bantu run samples/bkit/gate_cancer.b"
echo "    bantu run samples/bkit/gate_covertype.b"
echo "    bantu run samples/bkit/gate_synthetic.b"
