#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  tools/get_pillow_reference.sh — the Pillow reference corpus, on demand.
#
#  pillow's central claim is that it answers what Python's Pillow answers, and
#  the only thing that makes that claim worth anything is the differential tier:
#  2,900-odd files under tests/fixtures/pillow/reference/ holding what Pillow
#  actually said, which eleven suites compare against byte for byte.
#
#  WHY THE CORPUS IS STILL IN GIT. This script was written to take it out, on
#  the model of samples/bkit/get_datasets.sh (79 MB) and get_mnist.sh (54 MB),
#  which fetch rather than track. Then the corpus was measured instead of
#  estimated: 2,911 files, 4.72 MB of actual bytes. The 14 MB that `du` reports
#  is filesystem block overhead on thousands of tiny files, not data -- and
#  every version of every file, across the seven commits that built the corpus,
#  comes to 4.5 MB of git objects in all. That is not worth trading for a
#  network dependency on every CI run and a test suite that cannot run on a
#  plane. So the corpus stays tracked, and this script changed job: it is the
#  integrity gate that runs before the suites, and the repair path for a corpus
#  that is missing, partial or wrong.
#
#  THREE WAYS TO GET IT, in the order this script tries them:
#
#    1. It is already there and intact      -> nothing to do (the common case).
#    2. Fetch it from a pinned commit of this repository, which is where it
#       already lives, so no release asset and no second host is needed. A
#       sparse partial clone downloads the blobs under one directory and
#       nothing else.
#    3. --regenerate: run tools/gen_pillow_reference.py, which needs Pillow
#       itself. This is how the corpus was made and how it should be remade
#       when a Pillow release changes an answer -- but it is NOT a way to repair
#       a missing corpus casually, because reproducing these bytes needs the
#       exact Pillow that produced them (13.0.0 for everything but the JPEG
#       corpus, which is 12.3.0).
#
#  EVERY PATH ENDS IN THE SAME VERIFICATION. reference.sha256 holds one SHA-256
#  per file, and nothing here reports success without matching it -- a corpus
#  that is 90% present is worse than one that is absent, because the suites read
#  what is there and compare against it.
#
#  Usage:
#      tools/get_pillow_reference.sh              # ensure present and verified
#      tools/get_pillow_reference.sh --check      # verify only, never fetch
#      tools/get_pillow_reference.sh --regenerate # rebuild from Pillow
#      tools/get_pillow_reference.sh --manifest   # rewrite reference.sha256
#
#  Environment:
#      PILLOW_REF_COMMIT   commit to fetch from (default: the pin below)
#      PILLOW_REF_REPO     repository URL       (default: this clone's origin)
# ─────────────────────────────────────────────────────────────────────────────
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIX="$ROOT/tests/fixtures/pillow"
REF="$FIX/reference"
MANIFEST="$FIX/reference.sha256"

# The commit the corpus is fetched from when it is missing. It is a pin and not
# a branch on purpose: a branch would hand a different corpus to a checkout of
# an older tree, and then the suites would report a difference in pillow that is
# really a difference in the fixtures.
PIN_DEFAULT="e4fe68d"
COMMIT="${PILLOW_REF_COMMIT:-$PIN_DEFAULT}"

say()  { printf '  %s\n' "$*"; }
die()  { printf '  [FAIL] %s\n' "$*" >&2; exit 1; }

# A COMMAND, not a shell function: `xargs` runs programs, and a function named
# here would send it looking for an executable called sha_tool. macOS ships
# shasum, most Linux images ship sha256sum, and both take the same manifest
# format -- "<hash>  <path>" -- in both directions.
if command -v shasum >/dev/null 2>&1; then
    SHA_CMD="shasum -a 256"
elif command -v sha256sum >/dev/null 2>&1; then
    SHA_CMD="sha256sum"
else
    printf '  [FAIL] neither shasum nor sha256sum is on PATH\n' >&2; exit 1
fi

write_manifest() {
    [ -d "$REF" ] || die "no corpus at $REF to take a manifest of"
    ( cd "$FIX" && find reference -type f | LC_ALL=C sort | xargs $SHA_CMD ) > "$MANIFEST.tmp" \
        || die "could not hash the corpus"
    mv "$MANIFEST.tmp" "$MANIFEST"
    say "wrote $(wc -l < "$MANIFEST" | tr -d ' ') entries to tests/fixtures/pillow/reference.sha256"
}

# Verify, and say WHICH files are wrong rather than only that something is -- a
# count alone sends the reader off to diff two trees by hand.
#
# ONE process, not 2,911 of them. The first version shelled out to shasum per
# file, which is 2,911 forks for a check that runs before every pillow suite;
# `shasum -c` reads the manifest and does the whole corpus in one pass.
verify() {
    [ -f "$MANIFEST" ] || die "no manifest at $MANIFEST; run --manifest from a good corpus"
    if [ ! -d "$REF" ]; then
        say "no corpus at tests/fixtures/pillow/reference/"
        return 1
    fi
    local out rc
    out="$(cd "$FIX" && $SHA_CMD -c - < "$MANIFEST" 2>&1)"; rc=$?
    if [ "$rc" -ne 0 ]; then
        printf '%s\n' "$out" | grep -v ': OK$' | head -5 | sed 's/^/  /'
        say "$(printf '%s\n' "$out" | grep -cv ': OK$') of \
$(wc -l < "$MANIFEST" | tr -d ' ') entries are missing or differ"
        return 1
    fi
    return 0
}

fetch() {
    local repo="${PILLOW_REF_REPO:-}"
    if [ -z "$repo" ]; then
        repo="$(git -C "$ROOT" remote get-url origin 2>/dev/null)" \
            || die "no origin remote; set PILLOW_REF_REPO"
    fi
    command -v git >/dev/null 2>&1 || die "git is needed to fetch the corpus"
    local tmp
    tmp="$(mktemp -d)" || die "could not make a scratch directory"
    trap 'rm -rf "$tmp"' RETURN
    say "fetching reference/ from $COMMIT"
    # Fetch ONE commit and only the blobs under one directory. `git clone` --
    # even with --filter=blob:none --sparse -- negotiates every ref in the
    # repository first, which took 72 s here against 20 for this; and
    # `git checkout <sha> -- <path>` then prints a wall of sparse-checkout
    # warnings about paths outside the cone, which reads like a failure and is
    # not one. Fetching the pinned commit directly needs
    # uploadpack.allowReachableSHA1InWant, which GitHub has on.
    git init -q "$tmp/src" || die "git init failed"
    git -C "$tmp/src" remote add origin "$repo" || die "could not set the remote"
    git -C "$tmp/src" sparse-checkout set --no-cone \
        tests/fixtures/pillow/reference >/dev/null 2>&1 \
        || die "this git is too old for sparse-checkout (needs 2.25 or newer)"
    if ! git -C "$tmp/src" fetch -q --depth 1 --filter=blob:none origin "$COMMIT" 2>/dev/null; then
        # An older pin on a server that will not serve a bare sha by want:
        # fall back to the branch and let the checkout find it.
        git -C "$tmp/src" fetch -q --filter=blob:none origin \
            || die "could not fetch from $repo"
    fi
    git -C "$tmp/src" -c advice.detachedHead=false checkout -q FETCH_HEAD 2>/dev/null \
        || git -C "$tmp/src" -c advice.detachedHead=false checkout -q "$COMMIT" \
        || die "could not check out $COMMIT"
    [ -d "$tmp/src/tests/fixtures/pillow/reference" ] \
        || die "$COMMIT has no tests/fixtures/pillow/reference"
    mkdir -p "$FIX"
    rm -rf "$REF"
    mv "$tmp/src/tests/fixtures/pillow/reference" "$REF" || die "could not move the corpus into place"
}

regenerate() {
    command -v python3 >/dev/null 2>&1 || die "python3 is needed to regenerate"
    python3 -c 'import PIL' 2>/dev/null || die "Pillow is not installed; pip install 'pillow==13.0.0'"
    local have
    have="$(python3 -c 'import PIL; print(PIL.__version__)')"
    say "regenerating with Pillow $have"
    say "note: the checked-in corpus is Pillow 13.0.0, and 12.3.0 for reference/jpeg/."
    say "gen_pillow_reference.py REFUSES to overwrite files a different Pillow produced,"
    say "which is the guard that stops one release's answers replacing another's."
    python3 "$ROOT/tools/gen_pillow_reference.py" || die "the generator failed"
}

case "${1:-}" in
    --manifest)  write_manifest; exit 0 ;;
    --check)
        if verify; then say "corpus verified: $(wc -l < "$MANIFEST" | tr -d ' ') files"; exit 0
        else
            say ""
            say "Run  tools/get_pillow_reference.sh  to fetch it ($(wc -l < "$MANIFEST" | tr -d ' ') files,"
            say "about 4.7 MB, roughly 8 seconds), or --regenerate to rebuild it from Pillow."
            die "the corpus does not match tests/fixtures/pillow/reference.sha256"
        fi ;;
    --regenerate) regenerate; verify || die "the regenerated corpus does not match reference.sha256"
                  say "corpus regenerated and verified"; exit 0 ;;
    "") : ;;
    *)  die "unknown option $1 (try --check, --regenerate, --manifest)" ;;
esac

if verify; then
    say "corpus already present and verified ($(wc -l < "$MANIFEST" | tr -d ' ') files)"
    exit 0
fi
fetch
verify || die "the fetched corpus does not match reference.sha256"
say "corpus fetched and verified ($(wc -l < "$MANIFEST" | tr -d ' ') files)"
