#!/bin/zsh
# ════════════════════════════════════════════════════════════════════════
#  package_surface_test.sh — arctic, bkit and bplot expose what they are
#  built on, or say in writing why they do not.
#
#  numba got this gate first (tests/numba_surface_test.sh) and it found three
#  conv2d kernels no wrapper reached. The same audit run by hand over the other
#  three packages found eleven more, so the gate is the thing that was missing,
#  not the wrappers: every one of them had been reachable from nowhere for as
#  long as it had existed, and no test could fail about it.
#
#  WHAT THIS CHECKS, AND WHAT IT CANNOT. It diffs the kernels the running
#  binary registers against the names the package's sources mention. That
#  catches a kernel nobody mentions AT ALL. It is **not** a reachability check,
#  and for an object API it must not be mistaken for one: arctic's `col_where`
#  is mentioned by Series.clip, which uses it internally to pin values to
#  bounds, so this gate calls it covered -- while `Series` had no conditional
#  method of any kind until arctic-suite A9 added one. A name diff cannot tell
#  an internal use from a public one.
#
#  So this is the necessary half. The sufficient half is a Bantu suite per
#  package that calls the capability the way a caller reaches it:
#  tests/arctic_surface_test.b, tests/bkit_tree_test.b, tests/bplot_raster_test.b.
#
#  EXEMPTIONS ARE DATA, with a reason each, so that adding one has to be a
#  deliberate edit of this file rather than a side effect of adding a kernel.
#  A kernel is exempt because something else is its public face, or because it
#  exists to let a test see inside -- never because wrapping it was forgotten.
#
#  It asks the BINARY what it registers rather than grepping the C++ for
#  registration calls, which is ecosystem E24's lesson: 26 builtins register
#  through a helper no source grep recognised.
#
#  Run:  tests/package_surface_test.sh
# ════════════════════════════════════════════════════════════════════════

ROOT="${0:A:h:h}"
cd "$ROOT" || exit 1
B="$ROOT/bantu-src/compiler/build/bantu"
[[ -x "$B" ]] || B="$(command -v bantu)"
if [[ ! -x "$B" ]]; then
  print "  [FATAL] no bantu binary found"
  exit 1
fi

pass=0
fail=0
ok()  { pass=$((pass+1)); print "  ok    $1" }
bad() { fail=$((fail+1)); print "  FAIL  $1" }

print ""
print "  package surfaces vs the kernels underneath"
print "  ════════════════════════════════════════"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$B" engine --builtins 2>/dev/null | tr -s ' \t,' '\n' | sort -u > "$TMP/all"
if [[ ! -s "$TMP/all" ]]; then
  print "  [FATAL] the binary listed no builtins at all"
  exit 1
fi

# ── the exemptions, per package, each with the reason it is one ──────────────
#
# arctic -- none. Every col_* kernel is mentioned by arctic.b, and the two that
# were not (col_case, col_group_ids) are now case_when() and GroupBy.ngroup()
# (arctic-suite A9).
EXEMPT_arctic=()
#
# bkit -- the two binning hooks K1 wrote down as existing "for the tests, not
# for callers". tree_bin_at lets the reference histogram be computed in Bantu
# from the same bins; tree_bin_bytes asserts K1's central memory claim, that
# 200000x50 is 10,000,000 bytes and not 80,000,000. (bkit-suite K92)
EXEMPT_bkit=(tree_bin_at tree_bin_bytes)
#
# bplot -- seven, for four different reasons (bplot-suite BP39):
#   canvas_info/pixel/raw  how a test sees inside a canvas; bp_canvas_pixel is
#                          the oracle for most of bplot_raster_test.b, and a
#                          chart library's surface is figures and files, not
#                          pixels
#   crc32/zlib             NOT test-only: pillow/codecs/png.b calls both in
#                          production for every PNG pillow writes, so they are
#                          reachable through pillow's public surface
#   adler32                genuinely test-only -- it asserts the zlib stream's
#                          checksum, which nothing in production recomputes
#   png_save               a redundant path, and measured: against
#                          writefile(path, bp_png(cv), "wb") it is 433 ms vs
#                          433 ms at 5000x3750, and 521 vs 519 on a 416 KB PNG.
#                          The cost is all in the deflate. savefig keeps the
#                          composed path, which works with any sink.
EXEMPT_bplot=(bp_canvas_info bp_canvas_pixel bp_canvas_raw bp_crc32 bp_zlib \
              bp_adler32 bp_png_save)

# package:prefix:minimum kernels expected
PACKAGES=(arctic:col_:90 bkit:tree_:10 bplot:bp_:20)

for entry in $PACKAGES; do
  pkg="${entry%%:*}"
  rest="${entry#*:}"
  pre="${rest%%:*}"
  floor="${rest##*:}"

  print ""
  print "  ── $pkg ($pre*) ──"

  if [[ ! -d "$pkg" ]]; then
    bad "$pkg: no such directory"
    continue
  fi

  awk -v p="^$pre" '$0 ~ p' "$TMP/all" | sort -u > "$TMP/k_$pkg"
  n=$(wc -l < "$TMP/k_$pkg" | tr -d ' ')
  if [[ "$n" -ge "$floor" ]]; then
    ok "the binary registers $n $pre* kernels"
  else
    bad "only $n $pre* kernels found, expected at least $floor -- wrong binary?"
  fi

  # Every .b file the package owns, at any depth: pillow keeps six of its
  # thirty-four one directory down, and a one-level walk is how the engine
  # scanner missed bp_* in pillow/codecs (ecosystem E26).
  #
  # Case matters and the match must start at an identifier boundary: a
  # lowercase-only pattern drops a capitalised kernel, and an unanchored one
  # finds "col_sum" inside a longer word and reports a kernel never called.
  find "$pkg" -name '*.b' -print0 2>/dev/null | xargs -0 cat 2>/dev/null \
    | awk -v p="$pre" '{
        while (match($0, "(^|[^A-Za-z_0-9])" p "[A-Za-z_0-9]+")) {
          t = substr($0, RSTART, RLENGTH); sub("^[^A-Za-z_]*", "", t); print t
          $0 = substr($0, RSTART + RLENGTH)
        }
      }' | sort -u > "$TMP/w_$pkg"

  eval "exempt=(\${EXEMPT_$pkg[@]})"
  if (( ${#exempt} )); then
    printf '%s\n' $exempt | sort -u > "$TMP/e_$pkg"
  else
    : > "$TMP/e_$pkg"
  fi

  # An exemption naming a kernel that no longer exists is a stale list, and a
  # stale list is how an exemption silently starts covering nothing.
  stale=$(comm -23 "$TMP/e_$pkg" "$TMP/k_$pkg")
  if [[ -z "$stale" ]]; then
    ok "all ${#exempt} documented exemptions name kernels that still exist"
  else
    bad "an exemption names a kernel the binary does not register:"
    print -r -- "$stale" | sed 's/^/          /'
  fi

  # The gate.
  comm -23 "$TMP/k_$pkg" "$TMP/w_$pkg" | sort -u > "$TMP/u_$pkg"
  comm -23 "$TMP/u_$pkg" "$TMP/e_$pkg" > "$TMP/m_$pkg"
  if [[ ! -s "$TMP/m_$pkg" ]]; then
    ok "every non-exempt $pre* kernel is reached by $pkg/"
  else
    bad "$(wc -l < "$TMP/m_$pkg" | tr -d ' ') kernels are unreachable from $pkg/:"
    sed 's/^/          /' "$TMP/m_$pkg"
    print "          Either wrap it, or add it to EXEMPT_$pkg above WITH A REASON."
  fi

  # And the other direction: a source naming a kernel the binary does not
  # register parses fine and dies at the call.
  comm -13 "$TMP/k_$pkg" "$TMP/w_$pkg" > "$TMP/p_$pkg"
  if [[ ! -s "$TMP/p_$pkg" ]]; then
    ok "no $pkg/ source names a $pre* kernel the binary does not register"
  else
    bad "$pkg/ calls a kernel that does not exist:"
    sed 's/^/          /' "$TMP/p_$pkg"
  fi
done

print ""
print "========================================"
print "  PASS: $pass   FAIL: $fail"
print "========================================"
if [[ $fail -gt 0 ]]; then print "  RESULT: FAILURES PRESENT"; exit 1; fi
print "  RESULT: ALL GREEN"
