#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  tools/differential_regression.sh — does the new interpreter still answer
#  what the old one answered?
#
#  A test suite tells you the new build passes its own assertions. It does not
#  tell you that a program written against an OLDER interpreter still behaves
#  the same, because a suite only checks what somebody thought to assert. This
#  runs the same programs under two interpreters and compares their output byte
#  for byte. Anything that differs is a behaviour change, and every behaviour
#  change has to be one that was intended and is written down.
#
#  THE BASELINE COMES FROM GIT. `bantu` is tracked in this repository, so any
#  commit carries the exact interpreter that shipped with it -- no build of the
#  old source, no binary kept in a scratch directory that a reboot deletes.
#  The default baseline is HEAD~1; name any ref to compare further back.
#
#  WHAT IS STRIPPED before comparing: wall-clock timings, throughput figures,
#  temporary directory names, and the path the program was invoked from. Those
#  differ between any two runs of the SAME binary, so leaving them in would
#  report every program as changed. Everything else -- every printed value,
#  every error message, every warning, the order of all of it -- must match.
#
#  WHAT IS SKIPPED: servers. A program that calls listen() never returns, and
#  the suites already cover the server paths.
#
#  Usage:
#      tools/differential_regression.sh                 # HEAD~1 vs ./bantu
#      tools/differential_regression.sh v1.3.2          # a tag vs ./bantu
#      tools/differential_regression.sh HEAD~5 /tmp/b   # explicit new binary
#
#  Exit status is the number of programs whose output changed, so it can gate
#  a commit: 0 means nothing a program can observe is different.
# ─────────────────────────────────────────────────────────────────────────────
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

BASE_REF="${1:-HEAD~1}"
NEW="${2:-$ROOT/bantu}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bantu-diffreg.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

say() { printf '  %s\n' "$*"; }
die() { printf '  [differential] %s\n' "$*" >&2; exit 125; }

[ -x "$NEW" ] || die "no interpreter to test at $NEW"

OLD="$WORK/bantu_base"
git show "$BASE_REF:bantu" > "$OLD" 2>/dev/null || die \
    "$BASE_REF does not carry a tracked ./bantu -- name a commit that does"
chmod +x "$OLD"

# A timeout, written out rather than called, because macOS ships no
# `timeout(1)` -- and the first version of this script, which simply used it,
# prefixed EVERY program's output with `timeout: command not found` on both
# sides, so the comparison reported every program as unchanged for the wrong
# reason. Running the command directly in the background (not in a subshell)
# makes `$!` the interpreter's own pid, so the watchdog kills the thing that is
# actually hanging rather than a shell wrapped around it.
LIMIT="${BANTU_DIFF_TIMEOUT:-300}"
run_limited() {
    local out="$1"; shift
    "$@" > "$out" 2>&1 &
    local pid=$!
    ( sleep "$LIMIT"; kill -9 "$pid" ) >/dev/null 2>&1 &
    local dog=$!
    wait "$pid" >/dev/null 2>&1
    kill "$dog" >/dev/null 2>&1
    wait "$dog" >/dev/null 2>&1
    return 0
}

old_v="$("$OLD" --version 2>&1 | tr '\n' ' ')"
new_v="$("$NEW" --version 2>&1 | tr '\n' ' ')"
say "baseline $BASE_REF: $old_v"
say "candidate $NEW: $new_v"
if [ "$(git show "$BASE_REF:bantu" | cksum)" = "$(cksum < "$NEW")" ]; then
    say "the two binaries are byte-identical; nothing to compare"
    exit 0
fi

# Timings, throughput, temp paths and the invoked path all differ between two
# runs of one binary, so they are normalised away. Nothing else is.
# `[[:>:]]` is the end-of-word assertion, NOT `\b`. BSD sed -- which is the sed
# on macOS -- does not know `\b` and matches it as a literal backspace, so a
# pattern written with it silently never fires: every timing leaked through and
# every program in the corpus reported as changed. `[[:>:]]` works on BSD and is
# what keeps `a msg here` from being mangled into `a T sg here`.
norm() {
    sed -E -e 's/\[Executed in [0-9]+ us\]/[Executed in T us]/' \
           -e 's#/var/folders/[^ ]*##g' \
           -e 's#/private/tmp/[^ ]*##g' \
           -e 's#/tmp/[^ ]*##g' \
           -e 's/[0-9]+(\.[0-9]+)? ?(ms|us|GFLOP\/s|MB\/s|KB\/s)[[:>:]]/T \2/g' \
           -e 's#^( *Running: ).*/([^/]+)$#\1\2#'
}

# The server filter is awk, NOT grep, and that is not a style choice: a grep
# wrapper on the machine this was written on silently returned no match for a
# pattern that is plainly in the file, so `sua.server.listen(5000)` passed the
# filter and two sample servers ran for fifty minutes with nothing to stop
# them. awk is doing the same job with no wrapper in the way.
programs() {
    ls tests/*.b 2>/dev/null
    find samples -name '*.b' 2>/dev/null | sort | while read -r f; do
        awk '/\.listen\(|\.serve\(|start_server|sua\.ws\.on/ { found = 1 }
             END { exit found ? 0 : 1 }' "$f" || printf '%s\n' "$f"
    done
}

same=0; differ=0; empty=0
for t in $(programs); do
    [ -f "$t" ] || continue
    # const_bad.b is a negative fixture: it is MEANT to be refused.
    case "$t" in */const_bad.b) continue;; esac
    run_limited "$WORK/a.raw" "$OLD" run "$t"
    run_limited "$WORK/b.raw" "$NEW" run "$t"
    norm < "$WORK/a.raw" > "$WORK/a"
    norm < "$WORK/b.raw" > "$WORK/b"
    if [ ! -s "$WORK/a" ] && [ ! -s "$WORK/b" ]; then empty=$((empty+1)); continue; fi
    if cmp -s "$WORK/a" "$WORK/b"; then
        same=$((same+1))
    else
        differ=$((differ+1))
        say "CHANGED: $t"
        diff "$WORK/a" "$WORK/b" | head -14 | sed 's/^/          /'
    fi
done

say ""
say "identical $same   changed $differ   produced nothing $empty"
[ "$differ" -eq 0 ] && say "no program's observable behaviour changed"
exit "$differ"
