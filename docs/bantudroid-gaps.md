# What BantuDroid needs from Bantu

Written 2026-12-21 against **Bantu 1.4.0** (`6b33ff244183`, built 2026-12-16),
while upgrading the BantuDroid Android app from the 1.2.2 runtime it shipped.

This is a requirements list, not a complaint list. The goal behind it is
BantuDroid's: a phone — and later a PC — that serves real applications to the
public internet, talks directly to other devices, and does so securely. Most of
what that needs, 1.4.0 already has. What follows is what it does not, ordered
by what blocks the most.

Everything here was verified against the binary or the source in
`bantu-src/compiler`, not inferred from documentation.

---

## 0. What already works (so nobody rebuilds it)

Confirmed present and working while writing this:

| Capability | Evidence |
|---|---|
| WebSocket server (`sua.ws.on/send/broadcast`) | handshake answered with the RFC 6455 vector: `Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=` |
| STUN server, TURN relay, ICE, SDP signalling | `bantu relay [port]`, relay ports 50000–60000 |
| UDP with multicast | `sua.udp.bind/send_to/recvfrom/join_group/leave_group` |
| Outbound HTTP with TLS verification on by default | `sua.http.request`, `sua.http.all` |
| Parameterised SQL | `sua.sqlite.exec(sql, params)` with `?` |
| `try`/`catch`/`throw`/`finally`, catchable runtime errors | 382 uses across `samples/` and `tests/` |
| Web Push, PWA manifest | `sua.push.*`, `sua.pwa.configure` |
| Cross-compiles to Android unchanged | all 10 translation units built for `aarch64-linux-android24` and `x86_64-linux-android24`, zero source edits |

That last row is the important one: **the language needed no Android port.** The
work was packaging its dependencies, not changing its code.

---

## 1. Blocking: the Android build is not part of the build system

`bantu-src/compiler/CMakeLists.txt` has branches for `WIN32`, `APPLE` and
`UNIX AND NOT APPLE`. Android matches the third, so CMake tries to link
`sqlite3`, `curl`, `dl` and the glibc `ios_stub` — none of which exist in the
NDK sysroot. There is no Android branch at all.

`BantuDroid/build-android.sh` drove `cmake "$BANTU_SRC"`, a directory with no
`CMakeLists.txt` in it, so it could never have configured.

**What the build actually needs**, now established empirically:

- `sqlite3` — the amalgamation compiles for any Android ABI with no changes
- a TLS backend — mbedTLS 3.6.0 cross-compiles cleanly; note that the GitHub
  **tag tarball omits the `framework` submodule** and CMake aborts, so it must
  be cloned with `--recurse-submodules`
- `curl` — builds against mbedTLS, but **must** be configured with
  `-DUSE_LIBIDN2=OFF`. Otherwise CMake finds the *host's* libidn2 and the link
  dies on `idn2_check_version`, `idn2_lookup_ul`, `idn2_free`
- nothing else: the result links only `libc`, `libdl`, `liblog`, `libm`, `libz`,
  all present on every Android device

A working script now lives at `BantuDroid/scripts/build-bantu-android.sh`
(`--abi arm64-v8a|x86_64|armeabi-v7a`). **Ask:** fold its logic into
`CMakeLists.txt` as an `if(ANDROID)` branch so `bantu` builds for Android from
the normal build, and the script becomes a thin wrapper.

Sizes, for planning: 9.5 MB stripped for arm64-v8a, 11.3 MB for x86_64.

---

## 2. Blocking the AI vision: no pretrained-model import

`btorch` is real — tensors with reverse-mode autograd, `nn.Module`, optimizers,
data loading, checkpointing, `lugha`'s transformer encoder on top. You can
**train** in Bantu.

`bonnx-suite/` contains `ROADMAP.md` and `DECISIONS.md` and no implementation,
so you cannot **load** anything trained elsewhere. The roadmap gates it on
ecosystem stage 1 item **D2 (`f32`)**, for the stated reason that ONNX models
are f32 and loading them into f64 doubles resident memory and breaks
differential testing against `onnxruntime`.

On a phone the memory argument is much sharper than on a server: f64 inference
doubles a budget that is already the binding constraint.

**Ask, in order:**

1. **`f32` (D2).** Blocks bonnx, and halves the memory of every `nd_*` array on
   a device that cannot spare it.
2. **bonnx import** for a useful operator subset — enough for a small
   classifier or an embedding model, not all of ONNX.
3. **Quantised weights (int8).** A 3B-parameter model at f32 is ~12 GB and will
   never load on a phone; at int8 it is ~3 GB and some devices can.

Until (1) and (2) land, "AI on the device" means models you trained in btorch
yourself. That is a real capability and worth saying plainly, but it is not
"run a pretrained model", and the roadmap should not be read as if it were.

**Not asked for:** splitting one model's layers across several phones. The
interconnect makes it pointless — activations would cross a 50–150 ms mobile
link at every layer boundary, where datacentres use 400 Gb/s fabrics. Federated
training (train locally, share gradients) and task-parallel inference (each
device runs a whole small model) both fit the network that actually exists.

---

## 3. Security gaps that BantuDroid has to work around today

The app holds a Render API key, a Cloudflare API token and a tunnel auth token
on a device that may be rooted, backed up, or shared. Three things would move
that problem into the language, where it belongs.

### 3.1 Postgres is unreachable on Android

`sua.postgres.*` exists but needs `-DBANTU_POSTGRES=ON`, which links `libpq`.
`libpq` has no Android build in this pipeline, so a Bantu program on a phone
cannot reach Postgres at all — only SQLite.

**Ask:** either cross-compile `libpq` as part of the Android build, or
implement the Postgres v3 wire protocol natively over `sua`'s existing socket
and TLS layers. The second is more work but removes a C dependency, and the
wire protocol is stable and well documented.

Whichever route: **TLS must be on by default and `sslmode` must be explicit.**
A phone connecting to a managed Postgres crosses the public internet every
time, and `sslmode=disable` sends credentials in the clear. `sua.http` already
verifies certificates by default and makes the caller opt out loudly per
request; Postgres should copy that design exactly.

### 3.2 No encryption at rest

`sua.sqlite.open(path)` writes a plaintext database file. On Android the file
sits in app-private storage, which protects it from other apps but not from a
root shell, a backup, or a stolen unlocked device.

**Ask:** an encrypted-at-rest option — SQLCipher is the usual answer, or an
`aead_*`-based page cipher given those primitives already exist. The key has to
come from outside Bantu (Android Keystore, a passphrase), so the API needs to
accept a key, not generate one.

### 3.3 No certificate pinning

`sua.http` verifies against the system CA store, which is right, and lets a
caller skip verification per request, which is honest. Neither covers the case
BantuDroid actually has: talking to *one known* endpoint — its own tunnel
server — where a user-installed proxy CA should not be enough.

**Ask:** `"pin": "sha256/..."` on `sua.http.request`, matching a certificate or
SPKI digest. Android's `network_security_config` can pin for the Java side, but
nothing can pin for a Bantu program making its own outbound calls.

---

## 4. Device-to-device: the client half is missing

`bantu relay` gives a rendezvous point and `sua.ws` accepts connections. For two
devices to talk, a Bantu program must also be able to **open** a WebSocket, and
there is no `sua.ws.connect` — the server side exists, the client side does not.

BantuDroid works around this with OkHttp on the Java side, which is exactly the
wrong place: it means the tunnel client cannot be written in Bantu, so the
phone's own relay logic lives in Java while the server's lives in Bantu.

**Ask:**

1. **`sua.ws.connect(url, handlers)`** — an outbound WebSocket client. This one
   change lets the tunnel client, the mesh peer and the relay all be the same
   language.
2. **A documented ICE/SDP API surface.** `bantu relay` prints that it gathers
   candidates and relays offers and answers, but no document says how a Bantu
   program drives it. `docs/webrtc-chat-design.md` explicitly leaves
   `sua.webrtc.*` unused and says it is a server-side peer API. Either document
   it or mark it internal.
3. **Local discovery over multicast.** `sua.udp.join_group` is the primitive;
   what is missing is the convention on top — a service-announce frame so two
   BantuDroid devices on the same Wi-Fi find each other with no server at all.
   This is the only genuinely infrastructure-free path, and it matters most
   where connectivity is worst.

---

## 5. Server-side gaps BantuDroid hit directly

- **No `Host` allow-list by default.** `sua.server.limits` has
  `allowed_hosts`, and with it unset the server accepts any `Host` header —
  the sample prints "Host check OFF" on boot. For a server reachable from the
  public internet via a tunnel, DNS rebinding is live. **Ask:** make
  `allowed_hosts` required, or default it to loopback plus whatever `listen()`
  was given.
- **No request-rate limiting.** A phone has one CPU budget and a battery. There
  is no `sua.server.limits` knob for requests per IP per second, so any visitor
  can flatten the device. **Ask:** a token-bucket limit keyed on client IP.
- **No timer / scheduled work.** There is no `setInterval`, no
  `sua.server.every(...)`, and `sua.server.listen()` owns the thread, so a
  Bantu program cannot do periodic work beside a listening server. BantuDroid's
  `bantuddns.b` is meant to re-check the device's public IP every 60 seconds;
  the previous version called its monitor loop *after* `listen()`, where it was
  unreachable, and `/api/status` reported `"monitoring"` while nothing polled.
  The work now has to be driven from Android instead. **Ask:** a timer that
  runs on the event loop, e.g. `sua.server.every(seconds, fn)`.
- **No graceful shutdown hook.** Android gives a process a few seconds' notice.
  There is no `sua.server.on("shutdown", ...)`, so a Bantu server cannot flush
  SQLite or close tunnels before it dies. **Ask:** a shutdown callback.

---

## 6. Breaking changes 1.2.2 → 1.4.0, for the migration note

These broke every one of BantuDroid's five bundled programs. None are wrong —
but nothing in `CHANGELOG.md` collects them where a migrating caller will look.

| 1.2.2 | 1.4.0 | Effect |
|---|---|---|
| `#` comment | `//` only | `Unrecognized character: #` on line 1 — total parse failure |
| `$res.html(body)` | `$res.type(...)` + `$res.send(...)` | route silently returned an empty body |
| `sua.sqlite.connect(path)` | `sua.sqlite.open(path)` | undefined function |
| `sua.sqlite.query(sql)` only | `exec`/`query` take `?` params | concatenated SQL kept working, so injection holes were never forced into the open |
| `sua.time.now()` | `clock()` | undefined function |
| `sua.http.get(url, headers)` | `sua.http.get(url)`, or `sua.http.request({...})` | the two-argument form no longer exists |

**Ask:** a `docs/migration-1.2-to-1.4.md` with exactly this table. A caller on
1.2.2 currently discovers each of these one parse error at a time.

Two more that cost real debugging time and are documented only in passing:

- **Dicts are references, lists are values.** A scalar assigned inside a
  function does not update the global of the same name. BantuDroid's `db.b` set
  a readiness flag in `db_init()` and every later check still saw `false`, so it
  logged nothing at all and reported zero visitors — silently, with no error.
  `language-features.md` states the rule; it deserves to be stated where state
  management is discussed, because the failure mode is silence.
- **No ternary operator.** `cond ? a : b` fails with
  `Unrecognized character: ?`, which does not suggest "use if/else".

---

## 6a. DONE, but not the win it looked like: TCP_NODELAY

`TCP_NODELAY` was set in exactly one place in the tree — `event_loop.hpp:133`, the internal
wakeup socketpair — and never on a socket either server accepts. **Now set on both accept
paths.** All nine sua server suites pass against the fixed build, as do both WebRTC suites.

It is documented here because the obvious inference from it is wrong, and someone will make
it again.

A minimal C control server on an Android device, written to write its response in two
pieces, same generator, same device, back to back:

| Control server | req/s | p50 |
|---|---:|---:|
| Two writes per response, Nagle on | 9–49 | 124–853 ms |
| Two writes per response, `TCP_NODELAY` | 1,713–2,221 | 1.43–1.90 ms |
| One write per response, Nagle on | 2,856–5,507 | 0.89–1.29 ms |

Nagle is ruinous for a server that writes twice per response and free for one that writes
once. **Bantu writes once.** `bantuConnWriteN` appends to `BantuConn::out` and the loop
drains it with a single `send()`; two `sua.ws.send` calls in one handler become one write.

Stock versus fixed, interleaved, three rounds each, on a healthy emulator: HTTP 659/771/748
vs 768/775/722 req/s, and WebSocket-with-two-frames-per-reply 722/800/836 vs 844/858/792.
Noise. An earlier run suggesting 1.5–2.2x was drift on an emulator that was degrading badly
— the unchanged C control fell from 2,221 to 343 req/s over the same hour.

Still worth keeping: one `setsockopt` per connection, and it stops the next person who adds
a second `send()` to the write path from reintroducing a 40 ms stall nobody will find.

The listen backlog remains worth making configurable. It is hard-coded to 512 at
`evaluator.hpp:5312`, and handshake p99 reaches 4–6 seconds when several thousand WebSocket
clients connect at once. Steady state is fine — 7,882 concurrent WebSocket connections held
on one process against a `max_connections` of 10,000 — so the backlog is the only part of
the connection path that does not scale with the configured limits.

## 7. Summary of asks

| # | Ask | Unblocks | Size |
|---|---|---|---|
| 1 | `if(ANDROID)` branch in `CMakeLists.txt` | Android builds from the normal build | small |
| 2 | `sua.ws.connect` | tunnel client, mesh peer, relay all in Bantu | medium |
| 3 | `allowed_hosts` required by default | DNS rebinding on every tunnelled server | small |
| 4 | Request rate limiting | battery and CPU exhaustion by any visitor | medium |
| 5 | `f32` (D2) | bonnx; halves array memory on-device | medium |
| 6 | bonnx operator subset | running any pretrained model | large |
| 7 | Postgres on Android, TLS-by-default | databases beyond SQLite | large |
| 8 | Encryption at rest | tokens and logs on a rooted or stolen device | medium |
| 9 | Certificate pinning in `sua.http` | tunnel traffic vs a user-installed proxy CA | small |
| 10 | Migration table 1.2 → 1.4 | every caller upgrading | small |
| 11 | Graceful shutdown callback | clean SQLite flush when Android stops the process | small |
| 12 | Multicast service-announce convention | server-free local mesh | medium |
| 13 | `sua.server.every(seconds, fn)` timer | periodic work beside a listening server | small |
| ~~14~~ | ~~`TCP_NODELAY` on accepted sockets~~ **done** | no measurable gain — Bantu already coalesces writes; kept as a guard | one line |
| 15 | Configurable listen backlog (now 512) | handshake p99 of 4–6 s under connection storms | small |

Item 14 is done, and measured out to be worth nothing on its own — see §6a
for why that is the interesting part. Items 1, 3, 9, 10, 11, 13 and 15 are
small and remove disproportionate pain. Item 2 is the one that changes the
architecture.
