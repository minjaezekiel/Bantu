// ════════════════════════════════════════════════════════════════════════
//  tests/pillow_corpus_test.b — the reference corpus is intact.
//
//  WHY THIS EXISTS. Every differential assertion in the pillow suites reads
//  a checked-in file under tests/fixtures/pillow/reference/, generated from
//  Python Pillow by tools/gen_pillow_reference.py. Those suites test the
//  package against the corpus; nothing tested the CORPUS, and it broke:
//
//    Pillow's premultiplied modes are spelled `La` and `RGBa`, which differ
//    from `LA` and `RGBA` only in case, and the generator puts the mode in
//    the filename. On the macOS APFS it ran on, MD_rect_La.exp and
//    MD_rect_LA.exp are ONE file; on Linux ext4 they are two. So one of each
//    pair was never created, ten fixtures were silently lost, and every `La`
//    assertion read the `LA` file and passed -- on the only machine where
//    the file existed. On Linux the suite died with
//    "Cannot read file '.../MD_rect_La.exp'".
//
//  The root cause is fixed in the generator, which now owns every filename
//  and REFUSES a case collision (docs/pillow-architecture.md §10.1). This
//  file is the second line of defence, and it earns its place by being
//  cheaper than the first: the generator's guard needs Python and the right
//  Pillow, so it runs on one developer's machine. This needs neither, so it
//  runs on every platform in CI -- which is precisely where the missing file
//  turned up.
//
//  Two claims:
//
//    1. EVERY FILE A MANIFEST NAMES EXISTS, and is not empty. This is the
//       exact failure above, caught without Pillow, on any filesystem.
//
//    2. NO TWO FIXTURES COLLIDE CASE-INSENSITIVELY. The mirror-image
//       failure: a corpus regenerated on Linux could legitimately hold both
//       MD_rect_LA.exp and MD_rect_La.exp, and then every macOS or Windows
//       clone would silently receive just one of them. git stores both
//       happily, so nothing else would notice.
//
//  Run:  bantu run tests/pillow_corpus_test.b
// ════════════════════════════════════════════════════════════════════════

$R = {"p": 0, "f": 0};
def ok($cond, $name) {
    if ($cond) { $R.p = $R.p + 1; print("  ok    " + $name); }
    else { $R.f = $R.f + 1; print("  FAIL  " + $name); }
}

$REF = "tests/fixtures/pillow/reference/";

// Extensions a manifest row can name. A token is treated as a filename only
// if it ends in one of these, so the mode names, sizes, call encodings and
// base64 payloads that share the row are left alone.
$EXTS = [".exp", ".raw", ".dst", ".src", ".bw", ".none", ".fs",
         ".png", ".bmp", ".tga", ".jpg", ".ppm", ".gif", ".webp"];

def isFixtureName($tok) {
    each ($e in $EXTS) {
        $n = len($tok) - len($e);
        if ($n > 0) {
            if (substr($tok, $n, len($e)) == $e) { return true; }
        }
    }
    return false;
}

// ── 1. every file a manifest names exists and is not empty ────────────
print("");
print("-- every file the manifests name --");

$dirs = listdir($REF);
$manifests = [];
each ($d in $dirs) {
    $p = $REF + $d;
    // listdir returns names; a reference subdirectory holds the payloads.
    each ($f in ["MANIFEST", "MANIFEST.enc"]) {
        if (file_exists($p + "/" + $f)) { push($manifests, $p + "/" + $f); }
    }
}

ok(len($manifests) >= 9,
   "found the corpus manifests (" + str(len($manifests)) + ")");

$named = 0;
$missing = [];
$empty = [];
each ($m in $manifests) {
    $dir = substr($m, 0, len($m) - len("/MANIFEST"));
    if (contains($m, "MANIFEST.enc")) {
        $dir = substr($m, 0, len($m) - len("/MANIFEST.enc"));
    }
    $rows = split(trim(readfile($m)), "\n");
    each ($L in $rows) {
        $t = trim($L);
        if (len($t) == 0) { continue; }
        each ($tok in split($t, " ")) {
            if (!isFixtureName($tok)) { continue; }
            $named = $named + 1;
            $path = $dir + "/" + $tok;
            if (!file_exists($path)) { push($missing, $path); continue; }
            if (filesize($path) == 0) { push($empty, $path); }
        }
    }
}

ok($named >= 1000,
   "the manifests name at least 1000 fixtures (" + str($named) + ")");

if (len($missing) > 0) {
    print("        the first few missing:");
    $i = 0;
    while ($i < len($missing) && $i < 10) { print("          " + $missing[$i]); $i = $i + 1; }
}
ok(len($missing) == 0,
   "every named fixture is on disk (" + str(len($missing)) + " missing)");
ok(len($empty) == 0,
   "no named fixture is empty (" + str(len($empty)) + " empty)");

// ── 2. no two fixtures differ only in case ────────────────────────────
//
// Checked across the whole corpus rather than per directory, because the
// collision is a property of the path: two files in the SAME directory are
// what APFS merges, and that is where every known case lives.
print("");
print("-- no two fixtures collide case-insensitively --");

// The scan takes a LIST of names rather than reading a directory, because
// this machine cannot reproduce the condition it looks for: on a
// case-insensitive filesystem the two colliding files ARE one file, so there
// is no way to lay out the broken state and watch the check fire. (Proved
// the hard way: `rm MD_RECT_la.exp` while probing this deleted
// MD_rect_LA.exp, which is the bug happening live.) Taking a list makes the
// comparison testable on every platform, and the synthetic case below is the
// only evidence that this check works at all.
def clashesIn($names) {
    $seen = {};
    $out = [];
    each ($f in $names) {
        $k = $f.lower();
        if ($seen[$k] != null) {
            if ($seen[$k] != $f) { push($out, $seen[$k] + " <-> " + $f); }
        }
        $seen[$k] = $f;
    }
    return $out;
}

// The check checks out: a synthetic pair that differs only in case is found,
// and names that merely share a prefix are not.
$synth = clashesIn(["MD_rect_LA.exp", "MD_rect_LAB.exp", "MD_rect_L.exp",
                    "MD_rect_La.exp", "MD_rect_Lpm.exp"]);
ok(len($synth) == 1,
   "the scan finds a planted LA/La collision and nothing else ("
   + str(len($synth)) + ")");

$files = 0;
$clashes = [];
each ($d in $dirs) {
    $sub = $REF + $d;
    if (!file_exists($sub + "/MANIFEST")) {
        if (!file_exists($sub + "/MANIFEST.enc")) { continue; }
    }
    $names = listdir($sub);
    $files = $files + len($names);
    each ($c in clashesIn($names)) { push($clashes, $d + "/" + $c); }
}

ok($files >= 1000,
   "walked the corpus (" + str($files) + " files)");
if (len($clashes) > 0) {
    each ($c in $clashes) { print("          " + $c); }
}
ok(len($clashes) == 0,
   "no two fixture names differ only in case (" + str(len($clashes)) + " pairs)");

// ── 3. the ten fixtures that were lost are present ────────────────────
//
// Named explicitly rather than left to claim 1, so a regression says WHICH
// bug came back rather than only that a count changed. These are the exact
// files the case collision destroyed.
print("");
print("-- the ten fixtures the case collision destroyed --");
$lost = 0;
each ($prim in ["rect", "ell", "line", "poly", "pie"]) {
    each ($m in ["Lpm", "RGBpm"]) {
        $p = $REF + "draw/MD_" + $prim + "_" + $m + ".exp";
        if (!file_exists($p)) { $lost = $lost + 1; print("          absent: " + $p); }
    }
}
ok($lost == 0,
   "all ten premultiplied-mode draw references exist (" + str(10 - $lost) + "/10)");

print("");
print("checks: " + str($R.p + $R.f) + "  passed: " + str($R.p) + "  failed: " + str($R.f));
if ($R.f == 0) { print("RESULT: ALL GREEN"); }
else { print("RESULT: FAILURES"); }
