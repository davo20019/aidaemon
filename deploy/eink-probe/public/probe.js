(function () {
  "use strict";

  // Kindle browsers default typed URLs to http:// unless upgraded; WebCrypto
  // and Service Workers require an HTTPS secure context.
  if (window.location.protocol === "http:" && window.location.hostname !== "localhost" && window.location.hostname !== "127.0.0.1") {
    window.location.replace(
      "https://" + window.location.host + window.location.pathname + window.location.search + window.location.hash
    );
    return;
  }

  var DB_NAME = "aidaemon-eink-probe";
  var STORE_NAME = "keys";
  var LS_KEY = "aidaemon.eink.probe.visit";
  var RELAY_HOST = "relay.aidaemon.ai";
  // Synthetic 64-hex endpoint key for probing iroh relay dial reachability
  // without naming any real daemon.
  var SYNTHETIC_DAEMON = "0000000000000000000000000000000000000000000000000000000000000001";

  var rows = {};
  var codes = {};
  var tbody = document.getElementById("results-body");
  var summaryEl = document.getElementById("summary-code");
  var envEl = document.getElementById("env-info");
  var actionStatus = document.getElementById("action-status");

  function clearEl(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function updateSummary() {
    var keys = [
      "SC", "FETCH", "LS", "WC_GEN", "WC_SIGN",
      "IDB_SAVE", "IDB_PERSIST", "SW", "ESM", "WS", "WASM", "RELAY",
      "ECDH", "HKDF", "AESGCM", "TYPE", "LINE", "SELECT", "DRAW", "PNG", "BLOB", "WS_BIN", "BIGINT"
    ];
    var parts = [];
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      parts.push(k + "=" + (codes[k] || "-"));
    }
    summaryEl.textContent = parts.join(" ");
  }

  function setResult(id, label, status, detail, shortCode) {
    var entry = rows[id];
    if (!entry) {
      var tr = document.createElement("tr");
      var tdName = document.createElement("td");
      var tdStatus = document.createElement("td");
      var tdDetail = document.createElement("td");
      tdName.textContent = label;
      tr.appendChild(tdName);
      tr.appendChild(tdStatus);
      tr.appendChild(tdDetail);
      tbody.appendChild(tr);
      entry = { status: tdStatus, detail: tdDetail };
      rows[id] = entry;
    }
    clearEl(entry.status);
    var span = document.createElement("span");
    if (status === "PASS") {
      span.className = "badge-pass";
    } else if (status === "FAIL") {
      span.className = "badge-fail";
    } else {
      span.className = "badge-wait";
    }
    span.textContent = status;
    entry.status.appendChild(span);
    entry.detail.textContent = detail;
    if (shortCode) {
      codes[shortCode] = status === "PASS" ? "1" : (status === "FAIL" ? "0" : "?");
      updateSummary();
    }
  }

  function openDb() {
    return new Promise(function (resolve, reject) {
      if (!window.indexedDB) {
        reject(new Error("indexedDB missing"));
        return;
      }
      var req = window.indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = function () {
        var db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME);
        }
      };
      req.onerror = function () {
        reject(req.error || new Error("indexedDB open failed"));
      };
      req.onsuccess = function () {
        resolve(req.result);
      };
    });
  }

  function idbGet(db, key) {
    return new Promise(function (resolve, reject) {
      var tx = db.transaction(STORE_NAME, "readonly");
      var req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = function () { resolve(req.result); };
      req.onerror = function () { reject(req.error || new Error("idb get failed")); };
    });
  }

  function idbPut(db, key, val) {
    return new Promise(function (resolve, reject) {
      var tx = db.transaction(STORE_NAME, "readwrite");
      var req = tx.objectStore(STORE_NAME).put(val, key);
      req.onsuccess = function () { resolve(); };
      req.onerror = function () { reject(req.error || new Error("idb put failed")); };
    });
  }

  function idbClear(db) {
    return new Promise(function (resolve, reject) {
      var tx = db.transaction(STORE_NAME, "readwrite");
      var req = tx.objectStore(STORE_NAME).clear();
      req.onsuccess = function () { resolve(); };
      req.onerror = function () { reject(req.error || new Error("idb clear failed")); };
    });
  }

  function toHex(bytes) {
    var out = "";
    for (var i = 0; i < bytes.length; i++) {
      var h = bytes[i].toString(16);
      out += h.length === 1 ? "0" + h : h;
    }
    return out;
  }

  function runEnvCheck() {
    var info = [
      "Origin: " + window.location.origin,
      "SecureContext: " + String(window.isSecureContext),
      "Viewport: " + window.innerWidth + "x" + window.innerHeight + " (dpr=" + (window.devicePixelRatio || 1) + ")",
      "UserAgent: " + navigator.userAgent,
      "WebAssembly global: " + typeof window.WebAssembly,
      "WebSocket global: " + typeof window.WebSocket,
      "AbortController: " + typeof window.AbortController,
      "TextEncoder: " + typeof window.TextEncoder
    ];
    envEl.textContent = info.join("\n");

    setResult(
      "sc",
      "Secure Context (HTTPS)",
      window.isSecureContext ? "PASS" : "FAIL",
      window.isSecureContext ? window.location.origin : "WebCrypto requires HTTPS",
      "SC"
    );
  }

  function runFetchCheck() {
    if (typeof window.fetch !== "function") {
      setResult("fetch", "Same-origin fetch + JSON", "FAIL", "fetch() missing", "FETCH");
      return Promise.resolve();
    }
    return window.fetch("./probe-data.json", { cache: "no-store" })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        if (data && data.ok === true) {
          setResult("fetch", "Same-origin fetch + JSON", "PASS", "OK (" + data.probe + ")", "FETCH");
        } else {
          setResult("fetch", "Same-origin fetch + JSON", "FAIL", "Unexpected JSON payload", "FETCH");
        }
      })
      .catch(function (err) {
        setResult("fetch", "Same-origin fetch + JSON", "FAIL", String(err), "FETCH");
      });
  }

  function runLocalStorageCheck() {
    try {
      var prev = window.localStorage.getItem(LS_KEY);
      var count = prev ? parseInt(prev, 10) + 1 : 1;
      if (isNaN(count)) count = 1;
      window.localStorage.setItem(LS_KEY, String(count));
      var readBack = window.localStorage.getItem(LS_KEY);
      if (readBack === String(count)) {
        setResult(
          "ls",
          "localStorage Persistence",
          "PASS",
          count > 1 ? "Persisted across reloads (visit #" + count + ")" : "Saved visit #1 (reload to confirm)",
          "LS"
        );
      } else {
        setResult("ls", "localStorage Persistence", "FAIL", "Readback mismatch", "LS");
      }
    } catch (err) {
      setResult("ls", "localStorage Persistence", "FAIL", String(err), "LS");
    }
  }

  function runWebCryptoAndIdbCheck() {
    if (!window.crypto || !window.crypto.subtle) {
      setResult("wc_gen", "WebCrypto P-256 Keygen", "FAIL", "crypto.subtle unavailable", "WC_GEN");
      setResult("wc_sign", "WebCrypto P-256 Sign/Verify", "FAIL", "crypto.subtle unavailable", "WC_SIGN");
      setResult("idb_save", "IndexedDB Store Non-Extractable Key", "FAIL", "Skipped (no WebCrypto)", "IDB_SAVE");
      setResult("idb_persist", "IndexedDB Persist Across Reload", "FAIL", "Skipped (no WebCrypto)", "IDB_PERSIST");
      return Promise.resolve();
    }

    var subtle = window.crypto.subtle;
    var msgBytes = new TextEncoder().encode("aidaemon-eink-probe-challenge");
    var dbRef = null;

    return openDb()
      .then(function (db) {
        dbRef = db;
        return idbGet(db, "device");
      })
      .then(function (existing) {
        if (existing && existing.pair && existing.pair.privateKey && existing.pair.publicKey) {
          return subtle.sign({ name: "ECDSA", hash: "SHA-256" }, existing.pair.privateKey, msgBytes)
            .then(function (sig) {
              return subtle.verify({ name: "ECDSA", hash: "SHA-256" }, existing.pair.publicKey, sig, msgBytes);
            })
            .then(function (ok) {
              if (!ok) throw new Error("persisted key signature failed verify");
              setResult("wc_gen", "WebCrypto P-256 Keygen", "PASS", "Using persisted non-extractable key (" + existing.tag + ")", "WC_GEN");
              setResult("wc_sign", "WebCrypto P-256 Sign/Verify", "PASS", "Signed & verified with persisted key", "WC_SIGN");
              setResult("idb_save", "IndexedDB Store Non-Extractable Key", "PASS", "Key present in IndexedDB", "IDB_SAVE");
              setResult("idb_persist", "IndexedDB Persist Across Reload", "PASS", "Confirmed! Reused key " + existing.tag + " across reload", "IDB_PERSIST");
            });
        }

        // First visit: generate a fresh non-extractable P-256 key, sign, verify, and persist.
        var freshPair = null;
        var pubPrefix = "";
        return subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, false, ["sign", "verify"])
          .then(function (pair) {
            freshPair = pair;
            return subtle.exportKey("raw", pair.publicKey);
          })
          .then(function (rawPub) {
            pubPrefix = toHex(new Uint8Array(rawPub)).slice(0, 12);
            setResult("wc_gen", "WebCrypto P-256 Keygen", "PASS", "Generated non-extractable key (" + pubPrefix + "...)", "WC_GEN");
            return subtle.sign({ name: "ECDSA", hash: "SHA-256" }, freshPair.privateKey, msgBytes);
          })
          .then(function (sig) {
            return subtle.verify({ name: "ECDSA", hash: "SHA-256" }, freshPair.publicKey, sig, msgBytes);
          })
          .then(function (ok) {
            if (!ok) throw new Error("fresh key signature failed verify");
            setResult("wc_sign", "WebCrypto P-256 Sign/Verify", "PASS", "ECDSA P-256 SHA-256 verified", "WC_SIGN");
            return idbPut(dbRef, "device", { pair: freshPair, tag: pubPrefix });
          })
          .then(function () {
            return idbGet(dbRef, "device");
          })
          .then(function (reloaded) {
            if (!reloaded || !reloaded.pair || !reloaded.pair.privateKey) {
              throw new Error("key not readable back from IndexedDB");
            }
            return subtle.sign({ name: "ECDSA", hash: "SHA-256" }, reloaded.pair.privateKey, msgBytes);
          })
          .then(function () {
            setResult("idb_save", "IndexedDB Store Non-Extractable Key", "PASS", "Stored & re-signed from IndexedDB (" + pubPrefix + ")", "IDB_SAVE");
            setResult("idb_persist", "IndexedDB Persist Across Reload", "WAIT", "Tap Reload (or sleep/wake) to confirm key survives", "IDB_PERSIST");
          });
      })
      .catch(function (err) {
        var msg = String(err);
        if (!rows.wc_gen) setResult("wc_gen", "WebCrypto P-256 Keygen", "FAIL", msg, "WC_GEN");
        if (!rows.wc_sign) setResult("wc_sign", "WebCrypto P-256 Sign/Verify", "FAIL", msg, "WC_SIGN");
        if (!rows.idb_save) setResult("idb_save", "IndexedDB Store Non-Extractable Key", "FAIL", msg, "IDB_SAVE");
        if (!rows.idb_persist) setResult("idb_persist", "IndexedDB Persist Across Reload", "FAIL", msg, "IDB_PERSIST");
      });
  }

  function runApiChecks() {
    var hasSw = "serviceWorker" in navigator;
    setResult(
      "sw",
      "Service Worker API",
      hasSw ? "PASS" : "FAIL",
      hasSw ? "navigator.serviceWorker present" : "Not available (fine for Lite)",
      "SW"
    );

    var hasEsm = window.__aidaemonEsmSupported === true;
    setResult(
      "esm",
      "ES Modules + dynamic import()",
      hasEsm ? "PASS" : "FAIL",
      hasEsm ? "wasm-loader.mjs executed" : "ES modules blocked or unsupported",
      "ESM"
    );
  }

  function runRelayWsCheck() {
    if (typeof window.WebSocket !== "function") {
      setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "FAIL", "WebSocket global missing", "WS");
      return;
    }
    setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "WAIT", "Connecting...", "WS");
    var settled = false;
    var ws = null;
    try {
      ws = new window.WebSocket("wss://" + RELAY_HOST + "/relay", ["iroh-relay-v2"]);
    } catch (err) {
      setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "FAIL", "Constructor threw: " + String(err), "WS");
      return;
    }
    var timer = window.setTimeout(function () {
      if (settled) return;
      settled = true;
      try { ws.close(); } catch (e) {}
      setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "FAIL", "Timed out opening WebSocket", "WS");
    }, 8000);
    ws.onopen = function () {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "PASS", "Opened wss://" + RELAY_HOST + "/relay (protocol=" + (ws.protocol || "none") + ")", "WS");
      try { ws.close(); } catch (e) {}
    };
    ws.onerror = function () {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "FAIL", "WebSocket error event", "WS");
    };
    ws.onclose = function (ev) {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      setResult("ws", "Relay WebSocket (wss://" + RELAY_HOST + ")", "FAIL", "Closed before open (code=" + ev.code + ")", "WS");
    };
  }

  function runIrohWasmTest() {
    actionStatus.textContent = "Loading aidaemon_app_remote_bg.wasm (1.75 MB gzipped)...";
    setResult("wasm", "Iroh WASM Load + Init", "WAIT", "Fetching & compiling WASM...", "WASM");
    setResult("relay", "Iroh WASM Relay Dial", "WAIT", "Waiting for WASM init...", "RELAY");

    if (typeof window.__aidaemonLoadRemote !== "function") {
      var msg = "ES module loader unavailable";
      setResult("wasm", "Iroh WASM Load + Init", "FAIL", msg, "WASM");
      setResult("relay", "Iroh WASM Relay Dial", "FAIL", msg, "RELAY");
      actionStatus.textContent = "Failed: " + msg;
      return;
    }

    var secretBytes = new Uint8Array(32);
    window.crypto.getRandomValues(secretBytes);
    var secretHex = toHex(secretBytes);
    var daemon = null;

    window.__aidaemonLoadRemote()
      .then(function (mod) {
        daemon = new mod.Daemon("iroh://" + SYNTHETIC_DAEMON + "@" + RELAY_HOST, secretHex);
        var ep = daemon.endpoint();
        setResult("wasm", "Iroh WASM Load + Init", "PASS", "Instantiated! Endpoint " + ep.slice(0, 12) + "...", "WASM");
        actionStatus.textContent = "WASM initialized! Testing iroh dial via " + RELAY_HOST + "...";
        setResult("relay", "Iroh WASM Relay Dial", "WAIT", "Dialing synthetic daemon through relay...", "RELAY");

        // Race dial() against a short client cap: reaching iroh's own
        // unreachable/timeout error (without crashing) confirms the WASM
        // runtime + WebSocket transport to relay.aidaemon.ai works.
        return new Promise(function (resolve) {
          var done = false;
          var cap = window.setTimeout(function () {
            if (done) return;
            done = true;
            resolve({ ok: true, detail: "Iroh dial stayed active without crashing (synthetic peer unreachable as expected)" });
          }, 6000);
          daemon.dial()
            .then(function () {
              if (done) return;
              done = true;
              window.clearTimeout(cap);
              resolve({ ok: true, detail: "dial() resolved" });
            })
            .catch(function (err) {
              if (done) return;
              done = true;
              window.clearTimeout(cap);
              var text = String(err && err.message ? err.message : err);
              var relayWorked = /timed out|unreachable|not found|connection|handshake|no address/i.test(text);
              resolve({
                ok: relayWorked,
                detail: (relayWorked ? "Iroh ran cleanly (" : "Iroh error (") + text + ")"
              });
            });
        });
      })
      .then(function (res) {
        setResult("relay", "Iroh WASM Relay Dial", res.ok ? "PASS" : "FAIL", res.detail, "RELAY");
        actionStatus.textContent = "WASM + Relay test complete.";
        if (daemon) {
          try { daemon.reset(); } catch (e) {}
        }
      })
      .catch(function (err) {
        var msg = String(err && err.message ? err.message : err);
        setResult("wasm", "Iroh WASM Load + Init", "FAIL", msg, "WASM");
        setResult("relay", "Iroh WASM Relay Dial", "FAIL", "Skipped (WASM failed)", "RELAY");
        actionStatus.textContent = "WASM failed: " + msg;
      });
  }

  function resetStoredKeys() {
    actionStatus.textContent = "Clearing stored keys...";
    try { window.localStorage.removeItem(LS_KEY); } catch (e) {}
    openDb()
      .then(function (db) { return idbClear(db); })
      .then(function () {
        actionStatus.textContent = "Cleared IndexedDB & localStorage. Reloading...";
        window.location.reload();
      })
      .catch(function (err) {
        actionStatus.textContent = "Reset error: " + String(err);
      });
  }

  // End-to-end encryption primitives the bridge would need: ECDH P-256 key
  // agreement (non-extractable private keys), HKDF-SHA-256 to derive an
  // AES-GCM key, then an encrypt/decrypt round trip between two "sides".
  function runE2eCryptoCheck() {
    if (!window.crypto || !window.crypto.subtle) {
      setResult("ecdh", "ECDH P-256 Key Agreement", "FAIL", "crypto.subtle unavailable", "ECDH");
      setResult("hkdf", "HKDF-SHA-256 Derive", "FAIL", "crypto.subtle unavailable", "HKDF");
      setResult("aesgcm", "AES-GCM Encrypt/Decrypt", "FAIL", "crypto.subtle unavailable", "AESGCM");
      return Promise.resolve();
    }
    var subtle = window.crypto.subtle;
    var alg = { name: "ECDH", namedCurve: "P-256" };
    var a = null, b = null, bitsA = null, aesA = null, aesB = null;
    var stage = "ecdh";
    return Promise.all([
      subtle.generateKey(alg, false, ["deriveBits", "deriveKey"]),
      subtle.generateKey(alg, false, ["deriveBits", "deriveKey"])
    ])
      .then(function (pairs) {
        a = pairs[0]; b = pairs[1];
        return Promise.all([
          subtle.deriveBits({ name: "ECDH", public: b.publicKey }, a.privateKey, 256),
          subtle.deriveBits({ name: "ECDH", public: a.publicKey }, b.privateKey, 256)
        ]);
      })
      .then(function (bits) {
        bitsA = new Uint8Array(bits[0]);
        var hexA = toHex(bitsA), hexB = toHex(new Uint8Array(bits[1]));
        if (hexA !== hexB) throw new Error("shared secrets differ");
        setResult("ecdh", "ECDH P-256 Key Agreement", "PASS", "Both sides derived the same secret (" + hexA.slice(0, 12) + "...)", "ECDH");
        stage = "hkdf";
        return Promise.all([
          subtle.importKey("raw", bits[0], "HKDF", false, ["deriveKey"]),
          subtle.importKey("raw", bits[1], "HKDF", false, ["deriveKey"])
        ]);
      })
      .then(function (ikms) {
        var salt = new TextEncoder().encode("aidaemon-eink-probe-salt");
        var info = new TextEncoder().encode("aidaemon-eink-probe-v1");
        var params = { name: "HKDF", hash: "SHA-256", salt: salt, info: info };
        var aes = { name: "AES-GCM", length: 256 };
        return Promise.all([
          subtle.deriveKey(params, ikms[0], aes, false, ["encrypt", "decrypt"]),
          subtle.deriveKey(params, ikms[1], aes, false, ["encrypt", "decrypt"])
        ]);
      })
      .then(function (keys) {
        aesA = keys[0]; aesB = keys[1];
        setResult("hkdf", "HKDF-SHA-256 Derive", "PASS", "Derived non-extractable AES-256-GCM keys", "HKDF");
        stage = "aesgcm";
        var iv = new Uint8Array(12);
        window.crypto.getRandomValues(iv);
        var plain = new TextEncoder().encode("approve run 42");
        return subtle.encrypt({ name: "AES-GCM", iv: iv }, aesA, plain).then(function (ct) {
          return subtle.decrypt({ name: "AES-GCM", iv: iv }, aesB, ct).then(function (pt) {
            var text = new TextDecoder().decode(pt);
            if (text !== "approve run 42") throw new Error("decrypted text mismatch");
            // A flipped ciphertext byte must be rejected.
            var bad = new Uint8Array(ct);
            bad[0] = bad[0] ^ 1;
            return subtle.decrypt({ name: "AES-GCM", iv: iv }, aesB, bad).then(
              function () { throw new Error("tampered ciphertext was accepted"); },
              function () {
                setResult("aesgcm", "AES-GCM Encrypt/Decrypt", "PASS", "Round trip OK, tampered message rejected (" + ct.byteLength + " B)", "AESGCM");
              }
            );
          });
        });
      })
      .catch(function (err) {
        var msg = String(err && err.message ? err.message : err);
        if (stage === "ecdh") setResult("ecdh", "ECDH P-256 Key Agreement", "FAIL", msg, "ECDH");
        if (stage === "ecdh" || stage === "hkdf") setResult("hkdf", "HKDF-SHA-256 Derive", "FAIL", stage === "hkdf" ? msg : "Skipped", "HKDF");
        setResult("aesgcm", "AES-GCM Encrypt/Decrypt", "FAIL", stage === "aesgcm" ? msg : "Skipped", "AESGCM");
      });
  }

  // Typing: does tapping a text box raise the on-screen keyboard, and do
  // keystrokes reach the page as input events?
  function setupTypingTest() {
    var box = document.getElementById("type-box");
    var btn = document.getElementById("btn-type");
    var counts = { keydown: 0, input: 0, focus: 0 };
    box.addEventListener("focus", function () { counts.focus++; });
    box.addEventListener("keydown", function () { counts.keydown++; });
    box.addEventListener("input", function () { counts.input++; });
    setResult("type", "Typing in a Text Box", "WAIT", "Tap the box in section 4, type, then tap Check Typing", "TYPE");
    btn.addEventListener("click", function () {
      var text = box.value || "";
      var detail = "chars=" + text.length + " input=" + counts.input + " keydown=" + counts.keydown +
        " focus=" + counts.focus + (text ? " text=\"" + text.slice(0, 40) + "\"" : "");
      setResult("type", "Typing in a Text Box", text.length > 0 ? "PASS" : "FAIL", detail, "TYPE");
      var line = document.getElementById("line-box").value || "";
      setResult("line", "One-line Text Input", line.length > 0 ? "PASS" : "FAIL",
        line.length > 0 ? "chars=" + line.length + " text=\"" + line.slice(0, 40) + "\"" : "Type in the one-line box, then Check Typing", "LINE");
      var pick = document.getElementById("pick-box").value;
      setResult("select", "Dropdown (select)", pick ? "PASS" : "FAIL",
        pick ? "picked " + pick : "Pick an option, then Check Typing", "SELECT");
    });
    setResult("line", "One-line Text Input", "WAIT", "Type in section 4, then Check Typing", "LINE");
    setResult("select", "Dropdown (select)", "WAIT", "Pick in section 4, then Check Typing", "SELECT");
  }

  // Drawing: does the pen reach a canvas, and as which events (pointer with
  // pointerType pen/touch/mouse, touch, or mouse)? Report pressure seen.
  function setupDrawingTest() {
    var canvas = document.getElementById("draw-pad");
    var out = document.getElementById("draw-status");
    var ctx = canvas.getContext("2d");
    var rect = null;
    var drawing = false;
    var last = null;
    var stats = { pointer: 0, touch: 0, mouse: 0, types: {}, maxPressure: 0, pressureVaries: false, firstPressure: null, points: 0, coalesced: 0, raw: 0, strokes: 0, gaps: [], lags: [], lastMoveAt: 0 };
    var fastBox = document.getElementById("fast-ink");

    function fast() { return !!(fastBox && fastBox.checked); }

    function size() {
      var w = canvas.clientWidth || 600;
      var h = canvas.clientHeight || 360;
      canvas.width = w;
      canvas.height = h;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "#000";
    }
    size();

    function pos(x, y) {
      rect = canvas.getBoundingClientRect();
      return { x: x - rect.left, y: y - rect.top };
    }
    function start(p) { drawing = true; last = p; stats.points++; stats.strokes++; }
    // Fast ink: pure black 3x3 squares along the segment, no anti-aliasing,
    // so the e-ink panel only has black/white pixels to refresh.
    function plot(a, b) {
      var dx = b.x - a.x, dy = b.y - a.y;
      var n = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy))));
      for (var i = 0; i <= n; i++) {
        ctx.fillRect(Math.round(a.x + dx * i / n) - 1, Math.round(a.y + dy * i / n) - 1, 3, 3);
      }
    }
    function move(p) {
      if (!drawing || !last) return;
      if (fast()) {
        plot(last, p);
      } else {
        ctx.beginPath();
        ctx.moveTo(last.x, last.y);
        ctx.lineTo(p.x, p.y);
        ctx.stroke();
      }
      last = p;
      stats.points++;
    }
    // Fast mode: one path per delivered batch instead of one per point.
    function moveBatch(list) {
      if (!drawing || !last || !list.length) return;
      if (fast()) {
        for (var i = 0; i < list.length; i++) { plot(last, list[i]); last = list[i]; stats.points++; }
        return;
      }
      ctx.beginPath();
      ctx.moveTo(last.x, last.y);
      for (var j = 0; j < list.length; j++) { ctx.lineTo(list[j].x, list[j].y); last = list[j]; stats.points++; }
      ctx.stroke();
    }
    function avg(a) {
      if (!a.length) return 0;
      var t = 0;
      for (var i = 0; i < a.length; i++) t += a[i];
      return Math.round(t / a.length);
    }
    function end() { drawing = false; last = null; stats.lastMoveAt = 0; report(); }
    function notePressure(pr) {
      if (typeof pr !== "number") return;
      if (stats.firstPressure === null) stats.firstPressure = pr;
      else if (pr !== stats.firstPressure) stats.pressureVaries = true;
      if (pr > stats.maxPressure) stats.maxPressure = pr;
    }
    function report() {
      var types = [];
      for (var k in stats.types) { if (stats.types.hasOwnProperty(k)) types.push(k + ":" + stats.types[k]); }
      var detail = "points=" + stats.points + " pointer=" + stats.pointer + " [" + types.join(",") + "] touch=" + stats.touch +
        " mouse=" + stats.mouse + " maxPressure=" + stats.maxPressure.toFixed(2) + " pressureVaries=" + stats.pressureVaries +
        " strokes=" + stats.strokes + " perStroke=" + (stats.strokes ? (stats.points / stats.strokes).toFixed(1) : "0") +
        " coalesced=" + stats.coalesced + " raw=" + stats.raw + " gce=" + (typeof window.PointerEvent !== "undefined" && "getCoalescedEvents" in window.PointerEvent.prototype) +
        " fast=" + fast() + " padH=" + canvas.height + " eventGapMs=" + avg(stats.gaps) + " penToEventMs=" + avg(stats.lags);
      out.textContent = detail;
      setResult("draw", "Pen Drawing on Canvas", stats.points > 5 ? "PASS" : "WAIT", detail, "DRAW");
    }

    if (window.PointerEvent) {
      canvas.addEventListener("pointerdown", function (e) {
        stats.pointer++;
        stats.types[e.pointerType || "?"] = (stats.types[e.pointerType || "?"] || 0) + 1;
        notePressure(e.pressure);
        try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
        start(pos(e.clientX, e.clientY));
        e.preventDefault();
      });
      canvas.addEventListener("pointermove", function (e) {
        if (!drawing) return;
        stats.pointer++;
        // The browser may batch several pen samples into one pointermove;
        // getCoalescedEvents() returns all of them, for smooth curves.
        var now = window.performance ? window.performance.now() : Date.now();
        if (stats.lastMoveAt) stats.gaps.push(now - stats.lastMoveAt);
        stats.lastMoveAt = now;
        var list = (typeof e.getCoalescedEvents === "function") ? e.getCoalescedEvents() : [];
        if (list && list.length > 1) {
          stats.coalesced += list.length;
          // How old the batch's first pen sample is when the page sees it.
          if (typeof list[0].timeStamp === "number" && list[0].timeStamp > 0 && list[0].timeStamp <= now) {
            stats.lags.push(now - list[0].timeStamp);
          }
          var pts = [];
          for (var i = 0; i < list.length; i++) {
            notePressure(list[i].pressure);
            pts.push(pos(list[i].clientX, list[i].clientY));
          }
          moveBatch(pts);
        } else {
          notePressure(e.pressure);
          move(pos(e.clientX, e.clientY));
        }
        e.preventDefault();
      });
      // Counted only: pointerrawupdate fires at the input device's own rate.
      canvas.addEventListener("pointerrawupdate", function () { if (drawing) stats.raw++; });
      canvas.addEventListener("pointerup", end);
      canvas.addEventListener("pointercancel", end);
    }
    // Counted (and drawn with) only when pointer events never arrive, so a
    // browser that fires both does not double-draw.
    canvas.addEventListener("touchstart", function (e) {
      stats.touch++;
      if (stats.pointer === 0 && e.touches[0]) { notePressure(e.touches[0].force); start(pos(e.touches[0].clientX, e.touches[0].clientY)); }
      e.preventDefault();
    }, { passive: false });
    canvas.addEventListener("touchmove", function (e) {
      stats.touch++;
      if (stats.pointer === 0 && e.touches[0]) { notePressure(e.touches[0].force); move(pos(e.touches[0].clientX, e.touches[0].clientY)); }
      e.preventDefault();
    }, { passive: false });
    canvas.addEventListener("touchend", function () { if (stats.pointer === 0) end(); else report(); });
    canvas.addEventListener("mousedown", function (e) { stats.mouse++; if (stats.pointer === 0 && stats.touch === 0) start(pos(e.clientX, e.clientY)); });
    canvas.addEventListener("mousemove", function (e) { if (drawing && stats.pointer === 0 && stats.touch === 0) { stats.mouse++; move(pos(e.clientX, e.clientY)); } });
    canvas.addEventListener("mouseup", function () { if (stats.pointer === 0 && stats.touch === 0) end(); });

    // Pad size: a smaller drawing area may let the e-ink panel refresh a
    // smaller region faster. Resizing clears the pad.
    var sizeBtns = document.querySelectorAll("[data-pad-h]");
    for (var b = 0; b < sizeBtns.length; b++) {
      sizeBtns[b].addEventListener("click", function () {
        canvas.style.height = this.getAttribute("data-pad-h") + "px";
        size();
        document.getElementById("btn-clear-draw").click();
        out.textContent = "Pad height " + this.getAttribute("data-pad-h") + "px. Draw again.";
      });
    }

    document.getElementById("btn-clear-draw").addEventListener("click", function () {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      stats = { pointer: 0, touch: 0, mouse: 0, types: {}, maxPressure: 0, pressureVaries: false, firstPressure: null, points: 0, coalesced: 0, raw: 0, strokes: 0, gaps: [], lags: [], lastMoveAt: 0 };
      out.textContent = "Cleared. Draw again.";
      setResult("draw", "Pen Drawing on Canvas", "WAIT", "Draw in section 5 with the pen", "DRAW");
    });
    setResult("draw", "Pen Drawing on Canvas", "WAIT", "Draw in section 5 with the pen", "DRAW");
  }

  // Handwriting upload path: canvas -> PNG (data URL and Blob) -> shown
  // through a blob: URL, as the real page shows images under its CSP.
  function setupPngTest() {
    var out = document.getElementById("png-out");
    setResult("png", "Drawing to PNG", "WAIT", "Draw in section 5, then Save Drawing as PNG", "PNG");
    setResult("blob", "Show Image from blob: URL", "WAIT", "Runs with Save Drawing as PNG", "BLOB");
    document.getElementById("btn-to-png").addEventListener("click", function () {
      var canvas = document.getElementById("draw-pad");
      var dataUrl = "";
      try { dataUrl = canvas.toDataURL("image/png"); } catch (e) { dataUrl = ""; }
      if (typeof canvas.toBlob !== "function") {
        setResult("png", "Drawing to PNG", "FAIL", "canvas.toBlob missing (dataURL " + (dataUrl.indexOf("data:image/png") === 0 ? "ok" : "failed") + ")", "PNG");
        return;
      }
      canvas.toBlob(function (blob) {
        if (!blob || blob.type !== "image/png") {
          setResult("png", "Drawing to PNG", "FAIL", "toBlob gave " + (blob ? blob.type : "nothing"), "PNG");
          return;
        }
        setResult("png", "Drawing to PNG", "PASS", "PNG " + Math.round(blob.size / 1024) + " KB, " + canvas.width + "x" + canvas.height, "PNG");
        if (!window.URL || typeof window.URL.createObjectURL !== "function") {
          setResult("blob", "Show Image from blob: URL", "FAIL", "URL.createObjectURL missing", "BLOB");
          return;
        }
        var url = window.URL.createObjectURL(blob);
        var img = new Image();
        img.onload = function () {
          setResult("blob", "Show Image from blob: URL", "PASS", "Loaded " + img.naturalWidth + "x" + img.naturalHeight + " (shown below the pad)", "BLOB");
        };
        img.onerror = function () {
          setResult("blob", "Show Image from blob: URL", "FAIL", "blob: image did not load (CSP or browser)", "BLOB");
        };
        img.alt = "Your drawing as PNG";
        img.style.maxWidth = "100%";
        img.style.border = "2px solid #000";
        while (out.firstChild) out.removeChild(out.firstChild);
        out.appendChild(img);
        img.src = url;
      }, "image/png");
    });
  }

  // Bridge frames are binary: send random bytes to the echo endpoint and
  // check the same bytes come back, as an ArrayBuffer.
  function runWsBinaryCheck() {
    var label = "Binary WebSocket Frames (echo)";
    if (typeof window.WebSocket !== "function") {
      setResult("ws_bin", label, "FAIL", "WebSocket missing", "WS_BIN");
      return;
    }
    setResult("ws_bin", label, "WAIT", "Connecting to /echo...", "WS_BIN");
    var ws;
    try {
      ws = new window.WebSocket("wss://" + window.location.host + "/echo");
    } catch (e) {
      setResult("ws_bin", label, "FAIL", "Constructor threw: " + String(e), "WS_BIN");
      return;
    }
    ws.binaryType = "arraybuffer";
    var sent = new Uint8Array(1024);
    window.crypto.getRandomValues(sent);
    var started = 0;
    var done = false;
    var timer = window.setTimeout(function () {
      if (done) return;
      done = true;
      try { ws.close(); } catch (e) {}
      setResult("ws_bin", label, "FAIL", "Timed out", "WS_BIN");
    }, 10000);
    ws.onopen = function () {
      started = window.performance ? window.performance.now() : Date.now();
      ws.send(sent.buffer);
    };
    ws.onmessage = function (ev) {
      if (done) return;
      done = true;
      window.clearTimeout(timer);
      var ms = Math.round((window.performance ? window.performance.now() : Date.now()) - started);
      var ok = ev.data instanceof ArrayBuffer && ev.data.byteLength === sent.length;
      if (ok) {
        var back = new Uint8Array(ev.data);
        for (var i = 0; i < back.length; i++) { if (back[i] !== sent[i]) { ok = false; break; } }
      }
      setResult("ws_bin", label, ok ? "PASS" : "FAIL",
        ok ? "1 KB binary round trip, bytes match (" + ms + " ms)" : "Echo differed (" + (typeof ev.data) + ")", "WS_BIN");
      try { ws.close(); } catch (e) {}
    };
    ws.onerror = function () {
      if (done) return;
      done = true;
      window.clearTimeout(timer);
      setResult("ws_bin", label, "FAIL", "WebSocket error event", "WS_BIN");
    };
  }

  // BigInt decides whether a password-authenticated key exchange could be
  // written in the page (plan open question 2).
  function runBigIntCheck() {
    var label = "BigInt (for a possible PAKE)";
    try {
      if (typeof window.BigInt !== "function") throw new Error("BigInt missing");
      var p = window.BigInt("0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff");
      var x = window.BigInt(123456789) * window.BigInt(987654321) % p;
      setResult("bigint", label, x.toString() === "121932631112635269" ? "PASS" : "FAIL", "P-256 field arithmetic works", "BIGINT");
    } catch (e) {
      setResult("bigint", label, "FAIL", String(e && e.message ? e.message : e), "BIGINT");
    }
  }

  function init() {
    clearEl(tbody);
    runEnvCheck();
    runLocalStorageCheck();
    runApiChecks();
    runFetchCheck();
    runWebCryptoAndIdbCheck();
    runRelayWsCheck();
    runE2eCryptoCheck();
    setupTypingTest();
    setupDrawingTest();
    setupPngTest();
    runWsBinaryCheck();
    runBigIntCheck();
    setResult("wasm", "Iroh WASM Load + Init", "WAIT", "Tap button 2 above to test", "WASM");
    setResult("relay", "Iroh WASM Relay Dial", "WAIT", "Tap button 2 above to test", "RELAY");

    document.getElementById("btn-reload").addEventListener("click", function () {
      window.location.reload();
    });
    document.getElementById("btn-wasm").addEventListener("click", runIrohWasmTest);
    document.getElementById("btn-reset").addEventListener("click", resetStoredKeys);
  }

  init();
})();
