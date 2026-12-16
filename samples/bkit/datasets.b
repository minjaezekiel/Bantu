// ════════════════════════════════════════════════════════════════════════════
//  samples/bkit/datasets.b — the four gate datasets, as arrays.
//
//  Fetch them first:
//      bash samples/bkit/get_datasets.sh
//
//  Every loader returns plain numba arrays, because that is what bkit eats
//  (architecture §9): dense, f64, NaN as the missing marker. The CSV parsing
//  itself goes through `arctic`, which is an OPTIONAL dependency of bkit and a
//  hard one of these samples -- a pure-Bantu CSV reader would be a second
//  implementation of something the ecosystem already has natively, and it
//  would read 48,842 rows in minutes rather than in 76 ms ([K83]).
//
//  The one rule worth stating: EVERY INTERPRETATION OF THE DATA LIVES HERE,
//  and the fetch script only fetches and verifies. No sed, no awk, no
//  "normalised" copy of a dataset whose digest nobody published.
// ════════════════════════════════════════════════════════════════════════════

include "../../arctic/arctic.b" as arctic;

// A NaN to mark missing with. Bantu raises on scalar 0.0/0.0, so it comes out
// of the array layer, where sqrt(-1) is quiet (numba N14).
$NAN = nd_get(nd_sqrt(nd([0.0 - 1.0], "f64"), null), 0);

def nan() { return $NAN; }

// The directory the fetch script wrote into. env() returns "" for an unset
// variable, not null.
def dir() {
    $e = env("BANTU_BKIT_DATA");
    if ($e != "") { return $e; }
    return env("HOME") + "/.bantu/datasets/bkit";
}

def _need($path, $who) {
    if (!file_exists($path)) {
        throw $who + ": " + $path + " is not there. Run\n"
              + "    bash samples/bkit/get_datasets.sh\n"
              + "which fetches it and verifies its SHA-256.";
    }
    return $path;
}

// ── column helpers ──────────────────────────────────────────────────────────
// A numeric column as an [n, 1] block. The cast from utf8 matters: one ragged
// line anywhere in a file types the whole column as text (adult.test opens
// with "|1x3 Cross validator"), and a leading space does too, since the UCI
// files are delimited by ", " and arctic splits on one character.
def numcol($df, $name) {
    $s = $df.get($name);
    if ($s.dtype() == "utf8") { $s = $s.strip(); }
    return nd_reshape($s.cast("f64").to_ndarray(), [$df.shape()[0], 1]);
}

// A categorical column as ordinal codes in an [n, 1] block, with `missing`
// mapped to NaN rather than to a code of its own.
//
// Codes come from arctic's categorical dictionary, which is built over the
// column it is given -- so the TRAIN AND TEST FRAMES MUST BE CODED TOGETHER or
// the same string gets different codes in the two files. Every loader here
// concatenates first and splits afterwards for exactly that reason.
def catcol($df, $name, $missing) {
    $s   = $df.get($name).strip();
    $cod = nd_astype($s.to_categorical().codes().to_ndarray(), "f64");
    if ($missing != null) {
        $miss = nd_astype($s.eq($missing).cast("i64").to_ndarray(), "f64");
        $cod  = nd_where(nd_equal($miss, 1.0, null),
                         nd_full(nd_shape($cod), $NAN, "f64"), $cod);
    }
    return nd_reshape($cod, [$df.shape()[0], 1]);
}

def _cols($df, $cont, $cat, $missing) {
    $parts = [];
    each ($c in $cont) { append($parts, numcol($df, $c)); }
    each ($c in $cat)  { append($parts, catcol($df, $c, $missing)); }
    return nd_concat($parts, 1);
}

def _rows($A, $lo, $hi) {
    if (nd_ndim($A) == 1) { return nd_slice($A, [[$lo, $hi, 1]]); }
    return nd_slice($A, [[$lo, $hi, 1], null]);
}

// ════════════════════════════════════════════════════════════════════════════
//  adult — census income, the canonical train/test split
//
//  32,561 train / 16,281 test, 14 features, "does this person earn > $50K".
//  Six continuous columns and eight categorical ones; " ?" is missing and
//  becomes NaN, which the booster sends to its own bin and learns a direction
//  for (§9.1) rather than having it imputed to a mean it never had.
//
//  Two things about adult.test that a loader has to know: its first line is
//  "|1x3 Cross validator" and its labels carry a trailing period. The junk line
//  is dropped by row, and the label is read as ">50K" being PRESENT in the
//  string rather than as an exact match, which is true of both files.
// ════════════════════════════════════════════════════════════════════════════
def adult() {
    $who  = "datasets.adult";
    $base = dir();
    $tr   = arctic.read_csv(_need($base + "/adult.data", $who), {"header": false});
    $raw  = arctic.read_csv(_need($base + "/adult.test", $who), {"header": false});
    $te   = $raw.slice(1, $raw.shape()[0] - 1);
    $ntr  = $tr.shape()[0];
    $nte  = $te.shape()[0];
    $all  = $tr.concat($te);
    $X = _cols($all,
               ["col0", "col2", "col4", "col10", "col11", "col12"],
               ["col1", "col3", "col5", "col6", "col7", "col8", "col9", "col13"],
               "?");
    $y = $all.get("col14").strip().contains(">50K").cast("f64").to_ndarray();
    return {"X_train": _rows($X, 0, $ntr),           "y_train": _rows($y, 0, $ntr),
            "X_test":  _rows($X, $ntr, $ntr + $nte), "y_test":  _rows($y, $ntr, $ntr + $nte),
            "features": ["age", "fnlwgt", "education_num", "capital_gain",
                         "capital_loss", "hours_per_week", "workclass",
                         "education", "marital_status", "occupation",
                         "relationship", "race", "sex", "native_country"]};
}

// ════════════════════════════════════════════════════════════════════════════
//  california housing — 20,640 block groups, median house value in $100,000s
//
//  The eight features are the ones everybody publishes against, and four of
//  them are RATIOS the raw file does not carry: rooms, bedrooms and occupancy
//  are totals per block group, and a block group with 7,099 rooms is large
//  rather than luxurious. Dividing by households is what makes them comparable.
// ════════════════════════════════════════════════════════════════════════════
def california() {
    $who = "datasets.california";
    $M   = arctic.read_csv(_need(dir() + "/cal_housing.data", $who),
                           {"header": false}).to_ndarray(null);
    $n   = nd_shape($M)[0];
    $c   = [];
    $j   = 0;
    while ($j < 9) {
        append($c, nd_ravel(nd_slice($M, [null, [$j, $j + 1, 1]])));
        $j = $j + 1;
    }
    $lon = $c[0]; $lat = $c[1]; $age = $c[2]; $rooms = $c[3];
    $beds = $c[4]; $pop = $c[5]; $hh = $c[6]; $inc = $c[7]; $val = $c[8];
    $feat = [$inc, $age, nd_divide($rooms, $hh, null), nd_divide($beds, $hh, null),
             $pop, nd_divide($pop, $hh, null), $lat, $lon];
    $blocks = [];
    each ($f in $feat) { append($blocks, nd_reshape($f, [$n, 1])); }
    return {"X": nd_concat($blocks, 1),
            "y": nd_divide($val, 100000.0, null),
            "features": ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                         "Population", "AveOccup", "Latitude", "Longitude"]};
}

// ════════════════════════════════════════════════════════════════════════════
//  covertype — 581,012 x 54, seven forest cover types
//
//  `n` rows of it, drawn as a SEEDED RANDOM SUBSET rather than as a prefix: the
//  file is ordered by cover type in long runs, so the first 50,000 rows are
//  three of the seven classes and a prefix would be a different problem with a
//  much higher score.
// ════════════════════════════════════════════════════════════════════════════
def covertype($n) {
    $who = "datasets.covertype";
    $M   = arctic.read_csv(_need(dir() + "/covtype.data", $who),
                           {"header": false}).to_ndarray(null);
    $N   = nd_shape($M)[0];
    $k   = $n;
    if ($k == null || $k > $N) { $k = $N; }
    $S = $M;
    if ($k < $N) {
        // The rank of a uniform draw is a uniform permutation (K18), so the
        // first k of it is a uniform subset without replacement.
        $perm = nd_argsort(nd_random_uniform([$N], 0.0, 1.0), null, null);
        $S = nd_take($M, nd_astype(nd_slice($perm, [[0, $k, 1]]), "i64"), 0);
    }
    return {"X": nd_slice($S, [null, [0, 54, 1]]),
            "y": nd_ravel(nd_slice($S, [null, [54, 55, 1]])),
            "n_total": $N};
}

// ════════════════════════════════════════════════════════════════════════════
//  wdbc — Wisconsin diagnostic breast cancer, 569 x 30, malignant = 1
//
//  Column 0 is a patient id and is NOT a feature: it is monotonic within each
//  diagnosis group in this file, so a model given it scores suspiciously well
//  on a random split and is reading the record number.
// ════════════════════════════════════════════════════════════════════════════
def wdbc() {
    $who = "datasets.wdbc";
    $df  = arctic.read_csv(_need(dir() + "/wdbc.data", $who), {"header": false});
    $names = [];
    $j = 2;
    while ($j < 32) { append($names, "col" + str($j)); $j = $j + 1; }
    return {"X": $df.to_ndarray($names),
            "y": $df.get("col1").eq("M").cast("f64").to_ndarray()};
}

def version() { return "bkit samples/datasets 1.0.0"; }
