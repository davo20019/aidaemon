// Tests for bridge-proto.js: `node js/test.js` (Node 22+, WebCrypto global).
// Checks every vector in ../vectors/v1.golden and ../vectors/v2.golden the
// page can reproduce (and ../vectors/mlkem768.golden for the vendored
// ML-KEM), verifies the Rust signatures, and runs full pairing + session
// handshakes in both versions against a daemon-side test double built from
// the same primitives.
'use strict';

var fs = require('fs');
var path = require('path');
require('./vendor/mlkem768.js'); // defines globalThis.AidaemonMlKem768, as the page's <script> does
var B = require('./bridge-proto.js');
var P = B.primitives;
var subtle = globalThis.crypto.subtle;

function golden(name) { return JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'vectors', name), 'utf8')); }
var V = golden('v1.golden');
var V2 = golden('v2.golden');
var KEM = golden('mlkem768.golden');
var hx = B.fromHex;
var toHex = B.toHex;
var V1N = B.VERSION_1;
var V2N = B.VERSION_2;

var passed = 0;
var failed = 0;
var tests = [];
function test(name, fn) { tests.push({ name: name, fn: fn }); }

function assert(cond, msg) { if (!cond) throw new Error('assertion failed: ' + msg); }
function eqHex(a, b, msg) {
  var x = typeof a === 'string' ? a : toHex(a);
  var y = typeof b === 'string' ? b : toHex(b);
  if (x !== y) throw new Error(msg + ': ' + x + ' != ' + y);
}
async function rejects(promiseOrFn, code, msg) {
  try {
    await (typeof promiseOrFn === 'function' ? promiseOrFn() : promiseOrFn);
  } catch (e) {
    if (code && e.code !== code) throw new Error(msg + ': expected ' + code + ', got ' + (e.code || e.message));
    return e;
  }
  throw new Error(msg + ': expected rejection ' + (code || ''));
}

function b64u(b) { return Buffer.from(b).toString('base64').replace(/=+$/, '').replace(/\+/g, '-').replace(/\//g, '_'); }

// Import a fixed scalar as a CryptoKeyPair (tests only; real keys are generated).
async function keyPair(dHex, pubHex, alg) {
  var pub = hx(pubHex);
  var jwk = { kty: 'EC', crv: 'P-256', d: b64u(hx(dHex)), x: b64u(pub.subarray(1, 33)), y: b64u(pub.subarray(33)), ext: true };
  var usages = alg === 'ECDSA' ? ['sign'] : ['deriveBits'];
  var privateKey = await subtle.importKey('jwk', jwk, { name: alg, namedCurve: 'P-256' }, false, usages);
  var publicKey = await subtle.importKey('raw', pub, { name: alg, namedCurve: 'P-256' }, true, alg === 'ECDSA' ? ['verify'] : []);
  return { privateKey: privateKey, publicKey: publicKey };
}

function lpFields(frame) {
  var r = new P.Reader(frame.subarray(B.HEADER_LEN));
  var out = [];
  while (r.off < r.b.length) out.push(r.lp());
  return out;
}

// The KEM fields of a vector section, or null for v1.
function kemOf(S) { return S.K_k ? { kK: hx(S.K_k), cD: hx(S.C_d) } : null; }

// ------------------------------------------------------------------ vectors

test('ML-KEM-768 interop vector', async function () {
  var kp = P.kemKeygen(hx(KEM.seed));
  eqHex(await P.sha256(kp.kK), KEM.ek_sha256, 'ek');
  var e = P.kemEncapsulate(kp.kK, hx(KEM.m));
  eqHex(await P.sha256(e.cD), KEM.ct_sha256, 'ct');
  eqHex(e.ss, KEM.shared_secret, 'ss (encapsulate)');
  eqHex(P.kemDecapsulate(e.cD, kp.secretKey), KEM.shared_secret, 'ss (decapsulate)');
});

test('ids', async function () {
  eqHex(await B.daemonId(hx(V.keys.identity_pub)), V.ids.daemon_id, 'daemon_id');
  eqHex(await B.deviceId(hx(V.keys.device_pub)), V.ids.device_id, 'device_id');
  eqHex(await B.routeId(hx(V.keys.login_pub)), V.ids.route_id, 'route_id');
  eqHex(B.abortFrame(V1N), V.abort, 'abort v1');
  eqHex(await B.daemonId(hx(V2.keys.identity_pub)), V2.ids.daemon_id, 'v2 daemon_id');
  eqHex(await B.deviceId(hx(V2.keys.device_pub)), V2.ids.device_id, 'v2 device_id');
  eqHex(B.abortFrame(V2N), V2.abort, 'abort v2');
});

test('login signature verifies', async function () {
  eqHex(P.concat([new TextEncoder().encode('aidaemon-bridge-auth-v1:'), hx(V.login.nonce)]), V.login.message, 'message');
  await P.verify(hx(V.keys.login_pub), hx(V.login.message), hx(V.login.sig));
});

async function vectorSession(G, version) {
  var S = G.session;
  var device = await keyPair(G.keys.device_private, G.keys.device_pub, 'ECDSA');
  var eph = await keyPair(S.page_ephemeral_private, S.E_k, 'ECDH');
  return new B.PageSession({
    deviceKey: device, identityPub: hx(G.keys.identity_pub), version: version,
    ephemeral: eph, nonce: hx(S.N_k), kemSeed: S.kem_seed ? hx(S.kem_seed) : null
  });
}

async function sessionVectors(G, version) {
  var S = G.session;
  var idp = hx(G.keys.identity_pub);
  var dp = hx(G.keys.device_pub);
  var l = P.labels(version);
  var kem = kemOf(S);
  if (kem) {
    var kp = P.kemKeygen(hx(S.kem_seed));
    eqHex(kp.kK, S.K_k, 'K_k from seed');
    var enc = P.kemEncapsulate(kp.kK, hx(S.kem_m));
    eqHex(enc.cD, S.C_d, 'C_d');
    eqHex(enc.ss, S.ss_kem, 'ss_kem (daemon)');
    eqHex(P.kemDecapsulate(hx(S.C_d), kp.secretKey), S.ss_kem, 'ss_kem (page)');
  }
  var t = P.sessionTranscript(idp, dp, hx(S.E_k), hx(S.E_d), hx(S.N_k), hx(S.N_d), kem);
  eqHex(t, S.transcript, 'transcript');
  var th = await P.sha256(t);
  eqHex(th, S.transcript_hash, 'H(T)');
  var mD = await P.signedMessage(l.sessionSig, 'daemon', t);
  var mK = await P.signedMessage(l.sessionSig, 'device', t);
  eqHex(mD, S.daemon_signed_message, 'daemon signed message');
  eqHex(mK, S.device_signed_message, 'device signed message');
  await P.verify(idp, mD, hx(S.sig_d));
  await P.verify(idp, mD, hx(S.sig_d_high_s));
  await P.verify(dp, mK, hx(S.sig_k));
  await rejects(P.verify(dp, mD, hx(S.sig_k)), 'BadSignature', 'role swap');
  var pageEph = await keyPair(S.page_ephemeral_private, S.E_k, 'ECDH');
  var daemonEph = await keyPair(S.daemon_ephemeral_private, S.E_d, 'ECDH');
  eqHex(await P.ecdh(pageEph, hx(S.E_d), 'E_d'), S.ecdh, 'ecdh page');
  eqHex(await P.ecdh(daemonEph, hx(S.E_k), 'E_k'), S.ecdh, 'ecdh daemon');
  var ikm = P.handshakeIkm(hx(S.ecdh), kem ? hx(S.ss_kem) : null, null);
  if (S.ikm) eqHex(ikm, S.ikm, 'ikm');
  var keys = await P.deriveDataKeys(version, th, ikm);
  eqHex(keys.d2p, S.key_d2p, 'k_d2p');
  eqHex(keys.p2d, S.key_p2d, 'k_p2d');

  var page = await vectorSession(G, version);
  eqHex(await page.hello(), S.hello, 'HELLO');
  var res = await page.onReply(hx(S.hello_reply));
  var f = lpFields(res.finish);
  assert(f.length === 1 && res.finish[0] === version, 'finish fields');
  await P.verify(dp, mK, f[0]);
  var data = S.data;
  assert(data[0].plaintext === toHex(B.encodeControl(S.ready_json)), 'ready plaintext');
  var ch = await page.onReady(hx(data[0].frame));
  eqHex(ch.transcriptHash, S.transcript_hash, 'channel H(T)');
  assert(ch.version === version, 'channel version');
  // Page → daemon request: AES-GCM is deterministic for a key and nonce.
  eqHex((await ch.sealer.sealFragment(hx(data[1].plaintext), true)), data[1].frame, 'p2d frame');
  eqHex(await ch.opener.open(hx(data[2].frame)), data[2].plaintext, 'd2p response');
  assert((await ch.opener.open(hx(data[3].frame))) === null, 'non-final fragment');
  eqHex(await ch.opener.open(hx(data[4].frame)), data[2].plaintext, 'reassembled');
}

test('session vectors v1', function () { return sessionVectors(V, V1N); });
test('session vectors v2', function () { return sessionVectors(V2, V2N); });

async function pairingVectors(G, version) {
  var S = G.pairing;
  var idp = hx(G.keys.identity_pub);
  var dp = hx(G.keys.device_pub);
  var l = P.labels(version);
  var kem = kemOf(S);
  var name = new TextEncoder().encode(S.device_name);
  eqHex(name, S.device_name_utf8, 'device name utf8');
  if (kem) {
    var kp = P.kemKeygen(hx(S.kem_seed));
    eqHex(kp.kK, S.K_k, 'K_k from seed');
    var enc = P.kemEncapsulate(kp.kK, hx(S.kem_m));
    eqHex(enc.cD, S.C_d, 'C_d');
    eqHex(P.kemDecapsulate(hx(S.C_d), kp.secretKey), S.ss_kem, 'ss_kem');
  }
  var t = P.pairingTranscript(dp, name, hx(S.E_k), hx(S.N_k), idp, hx(S.E_d), hx(S.N_d), hx(S.pairing_id), kem);
  eqHex(t, S.transcript, 'transcript');
  var th = await P.sha256(t);
  eqHex(th, S.transcript_hash, 'H(T)');
  var pageEph = await keyPair(S.page_ephemeral_private, S.E_k, 'ECDH');
  eqHex(await P.ecdh(pageEph, hx(S.E_d), 'E_d'), S.ecdh, 'ecdh');
  var ikm = P.handshakeIkm(hx(S.ecdh), kem ? hx(S.ss_kem) : null, new TextEncoder().encode(S.secret));
  eqHex(ikm, S.ikm, 'ikm');
  var confirm = await P.deriveConfirmKeys(version, th, ikm);
  eqHex(confirm.daemon, S.confirm_daemon, 'confirm_d');
  eqHex(confirm.device, S.confirm_device, 'confirm_k');
  eqHex(await P.hmac(confirm.daemon, th), S.mac_d, 'mac_d');
  eqHex(await P.hmac(confirm.device, th), S.mac_k, 'mac_k');
  var keys = await P.deriveDataKeys(version, th, ikm);
  eqHex(keys.d2p, S.key_d2p, 'k_d2p');
  eqHex(keys.p2d, S.key_p2d, 'k_p2d');
  var mD = await P.signedMessage(l.pairingSig, 'daemon', t);
  var mK = await P.signedMessage(l.pairingSig, 'device', t);
  eqHex(mD, S.daemon_signed_message, 'daemon signed message');
  eqHex(mK, S.device_signed_message, 'device signed message');
  await P.verify(idp, mD, hx(S.sig_d));
  await P.verify(dp, mK, hx(S.sig_k));
  assert(toHex(await B.deviceId(dp)).indexOf(S.device_key_hash) === 0, 'device_key_hash prefix');
  assert(B.isValidSecret(S.secret) && B.isValidNameplate(S.nameplate), 'codes');
  assert(!B.isValidNameplate(S.nameplate.toLowerCase()) && B.isValidNameplate(B.normalizeCode(' 4f-7q ')), 'nameplate case');

  var device = await keyPair(G.keys.device_private, G.keys.device_pub, 'ECDSA');
  var page = new B.PagePairing({
    deviceKey: device, deviceName: S.device_name, secret: S.secret, version: version,
    ephemeral: pageEph, nonce: hx(S.N_k), kemSeed: S.kem_seed ? hx(S.kem_seed) : null
  });
  eqHex(await page.hello(), S.hello, 'HELLO');
  var r = await page.onReply(hx(S.hello_reply));
  var f = lpFields(r.finish);
  eqHex(f[0], S.mac_k, 'FINISH mac_k');
  await P.verify(dp, mK, f[1]);
  eqHex(r.identityPub, G.keys.identity_pub, 'identity_pub');
  eqHex(r.daemonId, G.ids.daemon_id, 'daemon id');
  eqHex(r.pairingId, S.pairing_id, 'pairing id');
  assert(r.version === version, 'pairing version');
  var msg = await r.opener.open(hx(S.data[0].frame));
  eqHex(msg, S.data[0].plaintext, 'paired control');
  var paired = await B.parsePairedControl(msg, r.identityPub);
  assert(paired.routeId === G.ids.route_id && paired.daemonId === G.ids.daemon_id && paired.device === 'dv-0123456789abcdef0123', 'paired ids');
  eqHex(await r.sealer.sealFragment(hx(S.data[1].plaintext), true), S.data[1].frame, 'p2d frame');
}

test('pairing vectors v1', function () { return pairingVectors(V, V1N); });
test('pairing vectors v2', function () { return pairingVectors(V2, V2N); });

test('message codec vectors', async function () {
  var M = V.messages;
  var req = { requestId: M.request.request_id, method: M.request.method, pathAndQuery: M.request.path_and_query, headers: M.request.headers, body: hx(M.request.body) };
  eqHex(B.encodeRequest(req), M.request.encoded, 'request');
  var back = B.decodeRequest(hx(M.request.encoded));
  assert(back.requestId === req.requestId && back.pathAndQuery === req.pathAndQuery && back.headers.length === 3, 'request decode');
  assert(B.header(back, 'x-aidaemon-request-id') === 'req-1', 'header lookup');
  var resp = { requestId: M.response.request_id, status: M.response.status, headers: M.response.headers, body: hx(M.response.body) };
  eqHex(B.encodeResponse(resp), M.response.encoded, 'response');
  var d = B.decodeFromDaemon(hx(M.response.encoded));
  assert(d.type === 'response' && d.status === 201 && toHex(d.body) === M.response.body, 'response decode');
  eqHex(B.encodeControl(M.control.json), M.control.encoded, 'control');
  var c = B.decodeFromDaemon(hx(M.control.encoded));
  assert(c.type === 'control' && c.json === M.control.json, 'control decode');
});

// ---------------------------------------------------------- daemon double

async function daemonKeys() {
  var identity = await subtle.generateKey({ name: 'ECDSA', namedCurve: 'P-256' }, false, ['sign', 'verify']);
  return { key: identity, pub: await B.exportPoint(identity.publicKey) };
}

// The version a HELLO greets with, as the Rust daemon reads it.
function helloVersion(helloFrame) { return B.decodeFrame(helloFrame, B.MAX_HANDSHAKE_FRAME).version; }

// Session mode, daemon side, as the Rust crate does it (either version).
async function daemonSession(identity, helloFrame, devicePub) {
  var version = helloVersion(helloFrame);
  var l = P.labels(version);
  var r = new P.Reader(B.decodeHandshake(helloFrame, B.TYPE.HELLO, version));
  var mode = r.lpFixed(1, 'mode')[0];
  if (mode !== 1) throw new Error('mode');
  var eK = r.lpFixed(65, 'E_k');
  var kK = version === V2N ? r.lpFixed(B.KEM_EK_LEN, 'K_k') : null;
  var nK = r.lpFixed(32, 'N_k');
  var id = r.lpFixed(32, 'device_id');
  r.finish();
  var enc = kK ? P.kemEncapsulate(kK) : null; // BadKemKey on a bad K_k
  if (toHex(await B.deviceId(devicePub)) !== toHex(id)) throw new Error('unknown device');
  var eph = await P.generateEphemeral();
  var eD = await B.exportPoint(eph.publicKey);
  var nD = globalThis.crypto.getRandomValues(new Uint8Array(32));
  var t = P.sessionTranscript(identity.pub, devicePub, eK, eD, nK, nD, enc ? { kK: kK, cD: enc.cD } : null);
  var sigD = await P.sign(identity.key, await P.signedMessage(l.sessionSig, 'daemon', t));
  var ikm = P.handshakeIkm(await P.ecdh(eph, eK, 'E_k'), enc ? enc.ss : null, null);
  return {
    version: version,
    reply: P.handshakeFrame(version, B.TYPE.HELLO_REPLY, enc ? P.lp(eD, enc.cD, nD, sigD) : P.lp(eD, nD, sigD)),
    finish: async function (finishFrame) {
      var fr = new P.Reader(B.decodeHandshake(finishFrame, B.TYPE.FINISH, version));
      var sigK = fr.lpFixed(64, 'sig_k');
      fr.finish();
      await P.verify(devicePub, await P.signedMessage(l.sessionSig, 'device', t), sigK);
      var keys = await P.deriveDataKeys(version, await P.sha256(t), ikm);
      return { sealer: new B.Sealer(keys.d2p, version), opener: new B.Opener(keys.p2d, B.MAX_REQUEST, version) };
    }
  };
}

async function daemonPairing(identity, helloFrame, secret, keyHash) {
  var version = helloVersion(helloFrame);
  var l = P.labels(version);
  var r = new P.Reader(B.decodeHandshake(helloFrame, B.TYPE.HELLO, version));
  if (r.lpFixed(1, 'mode')[0] !== 2) throw new Error('mode');
  var eK = r.lpFixed(65, 'E_k');
  var kK = version === V2N ? r.lpFixed(B.KEM_EK_LEN, 'K_k') : null;
  var nK = r.lpFixed(32, 'N_k');
  var devicePub = r.lpFixed(65, 'device_pub');
  var name = r.lp();
  r.finish();
  var enc = kK ? P.kemEncapsulate(kK) : null;
  var id = await B.deviceId(devicePub);
  if (!P.ctEqual(id.subarray(0, keyHash.length), keyHash)) throw new Error('device key hash');
  var eph = await P.generateEphemeral();
  var eD = await B.exportPoint(eph.publicKey);
  var nD = globalThis.crypto.getRandomValues(new Uint8Array(32));
  var pid = globalThis.crypto.getRandomValues(new Uint8Array(16));
  var t = P.pairingTranscript(devicePub, name, eK, nK, identity.pub, eD, nD, pid, enc ? { kK: kK, cD: enc.cD } : null);
  var th = await P.sha256(t);
  var ikm = P.handshakeIkm(await P.ecdh(eph, eK, 'E_k'), enc ? enc.ss : null, new TextEncoder().encode(secret));
  var confirm = await P.deriveConfirmKeys(version, th, ikm);
  var macD = await P.hmac(confirm.daemon, th);
  var sigD = await P.sign(identity.key, await P.signedMessage(l.pairingSig, 'daemon', t));
  return {
    version: version,
    devicePub: devicePub,
    reply: P.handshakeFrame(version, B.TYPE.HELLO_REPLY, enc
      ? P.lp(eD, enc.cD, nD, identity.pub, pid, macD, sigD)
      : P.lp(eD, nD, identity.pub, pid, macD, sigD)),
    finish: async function (finishFrame) {
      var fr = new P.Reader(B.decodeHandshake(finishFrame, B.TYPE.FINISH, version));
      var macK = fr.lpFixed(32, 'mac_k');
      var sigK = fr.lpFixed(64, 'sig_k');
      fr.finish();
      if (!P.ctEqual(await P.hmac(confirm.device, th), macK)) throw new B.BridgeError('BadMac');
      await P.verify(devicePub, await P.signedMessage(l.pairingSig, 'device', t), sigK);
      var keys = await P.deriveDataKeys(version, th, ikm);
      return { sealer: new B.Sealer(keys.d2p, version), opener: new B.Opener(keys.p2d, B.MAX_REQUEST, version) };
    }
  };
}

async function fullPairingThenSession(version) {
  var identity = await daemonKeys();
  var deviceKey = await B.generateDeviceKey();
  var devicePub = await B.exportPoint(deviceKey.publicKey);
  var secret = B.generateSecret();
  assert(B.isValidSecret(secret) && B.isValidNameplate(B.generateNameplate()), 'generated codes');
  var routeId = await B.routeId((await daemonKeys()).pub);

  // Pairing.
  var page = new B.PagePairing({ deviceKey: deviceKey, deviceName: 'Synthetic Reader', secret: secret, version: version });
  var hello = await page.hello();
  assert(hello[0] === version && hello.length <= B.MAX_HANDSHAKE_FRAME, 'pairing HELLO version and size');
  var d = await daemonPairing(identity, hello, secret, (await B.deviceId(devicePub)).subarray(0, 8));
  assert(d.version === version, 'daemon answers in the HELLO version');
  var r = await page.onReply(d.reply);
  var dch = await d.finish(r.finish);
  var json = JSON.stringify({ type: 'paired', daemon_id: toHex(await B.daemonId(identity.pub)), route_id: toHex(routeId), device: 'dv-0123456789abcdef0123' });
  var frames = await dch.sealer.sealMessage(B.encodeControl(json));
  assert(frames[0][0] === version, 'DATA version');
  var paired = await B.parsePairedControl(await r.opener.open(frames[0]), r.identityPub);
  assert(paired.routeId === toHex(routeId), 'route id');

  // Session with the pinned identity.
  var s = new B.PageSession({ deviceKey: deviceKey, identityPub: r.identityPub, version: version });
  var sh = await s.hello();
  assert(sh[0] === version && sh.length <= B.MAX_HANDSHAKE_FRAME, 'session HELLO version and size');
  var ds = await daemonSession(identity, sh, devicePub);
  var fin = await s.onReply(ds.reply);
  var dsch = await ds.finish(fin.finish);
  var ready = (await dsch.sealer.sealMessage(B.encodeControl(B.READY_JSON)))[0];
  var ch = await s.onReady(ready);
  assert(ch.version === version, 'channel version');

  var body = new Uint8Array(200000);
  for (var i = 0; i < body.length; i++) body[i] = i & 0xff;
  var req = { requestId: 9, method: 'POST', pathAndQuery: '/client/v1/upload', headers: [['content-type', 'application/octet-stream']], body: body };
  var reqFrames = await ch.sealer.sealMessage(B.encodeRequest(req));
  assert(reqFrames.length === 4 && reqFrames[0].length === B.MAX_DATA_FRAME, 'fragmented');
  var got = null;
  for (i = 0; i < reqFrames.length; i++) got = await dsch.opener.open(reqFrames[i]);
  var back = B.decodeRequest(got);
  assert(back.body.length === body.length && back.body[199999] === body[199999], 'request round trip');
  var respFrames = await dsch.sealer.sealMessage(B.encodeResponse({ requestId: 9, status: 200, headers: [], body: new Uint8Array(0) }));
  var resp = B.decodeFromDaemon(await ch.opener.open(respFrames[0]));
  assert(resp.type === 'response' && resp.requestId === 9, 'response');
  // Parallel opens still apply in call order.
  var many = [];
  for (i = 0; i < 5; i++) many.push(dsch.sealer.sealFragment(new Uint8Array([i]), true));
  many = await Promise.all(many);
  var outs = await Promise.all(many.map(function (f) { return ch.opener.open(f); }));
  for (i = 0; i < 5; i++) assert(outs[i][0] === i, 'ordered ' + i);
}

test('full pairing then session, live, v2', function () { return fullPairingThenSession(V2N); });
test('full pairing then session, live, v1', function () { return fullPairingThenSession(V1N); });

test('pages speak v2 by default', async function () {
  var deviceKey = await B.generateDeviceKey();
  var s = new B.PageSession({ deviceKey: deviceKey, identityPub: (await daemonKeys()).pub });
  assert(s.version === 2 && B.VERSION === 2, 'default version');
  var h = await s.hello();
  assert(h[0] === 2 && lpFields(h)[2].length === B.KEM_EK_LEN, 'v2 HELLO carries K_k');
  var p = new B.PagePairing({ deviceKey: deviceKey, deviceName: new Array(61).join('a'), secret: B.generateSecret() });
  var ph = await p.hello();
  assert(ph[0] === 2 && ph.length === 1442, 'largest pairing HELLO is 1442 bytes');
  var somePub = (await daemonKeys()).pub;
  await rejects(function () { return new B.PageSession({ deviceKey: deviceKey, identityPub: somePub, version: 3 }); }, 'BadArgument', 'unknown version');
});

// ---------------------------------------------------------------- refusals

test('frame refusals', async function () {
  var key = new Uint8Array(32).fill(7);
  var s = new B.Sealer(key, V2N);
  var f0 = await s.sealFragment(new Uint8Array([1]), true);
  var f1 = await s.sealFragment(new Uint8Array([2]), true);
  assert(f0[0] === 2, 'sealer version');
  await rejects(new B.Opener(key, 100, V2N).open(f1), 'Counter', 'gap');
  var o = new B.Opener(key, 100, V2N);
  await o.open(f0);
  await rejects(o.open(f0), 'Counter', 'repeat');
  await rejects(o.open(f1), 'Closed', 'poisoned');
  for (var i = 0; i < f0.length; i++) {
    var bad = new Uint8Array(f0);
    bad[i] ^= 1;
    await rejects(new B.Opener(key, 100, V2N).open(bad), null, 'flip ' + i);
  }
  var bad2 = new Uint8Array(f0); bad2[2] = 0;
  await rejects(new B.Opener(key, 100, V2N).open(bad2), 'Decrypt', 'FINAL stripped');
  var v = new Uint8Array(f0); v[0] = 3;
  await rejects(new B.Opener(key, 100, V2N).open(v), 'Version', 'unknown version');
  var v1 = await new B.Sealer(key, V1N).sealFragment(new Uint8Array([1]), true);
  var e = await rejects(new B.Opener(key, 100, V2N).open(v1), 'Version', 'v1 frame on a v2 connection');
  assert(e.version === 1, 'error carries the version byte');
  var v1as2 = new Uint8Array(v1); v1as2[0] = 2;
  await rejects(new B.Opener(key, 100, V2N).open(v1as2), 'Decrypt', 'version byte is in the AAD');
  var t = new Uint8Array(f0); t[1] = 0x11;
  await rejects(new B.Opener(key, 100, V2N).open(t), 'UnknownType', 'type');
  var fl = new Uint8Array(f0); fl[2] = 3;
  await rejects(new B.Opener(key, 100, V2N).open(fl), 'Flags', 'flags');
  await rejects(new B.Opener(key, 100, V2N).open(B.encodeFrame(V2N, B.TYPE.HELLO, 0, 0, new Uint8Array(20))), 'UnexpectedFrame', 'handshake after handshake');
  await rejects(new B.Opener(key, 100, V2N).open(B.abortFrame(V2N)), 'Aborted', 'abort');
  await rejects(new B.Opener(key, 100, V2N).open(B.encodeFrame(V2N, B.TYPE.DATA, 1, 0, new Uint8Array(B.MAX_DATA_FRAME))), 'FrameTooLarge', 'oversize frame');
  var big = new B.Sealer(key, V2N);
  var a = await big.sealFragment(new Uint8Array(60), false);
  var b = await big.sealFragment(new Uint8Array(60), true);
  var lim = new B.Opener(key, 100, V2N);
  assert((await lim.open(a)) === null, 'first');
  await rejects(lim.open(b), 'MessageTooLarge', 'reassembly limit');
  await rejects(new B.Sealer(key, V2N).sealFragment(new Uint8Array(B.MAX_FRAGMENT + 1), true), 'FrameTooLarge', 'oversize seal');
  await rejects(function () { return new B.Sealer(key); }, 'BadArgument', 'sealer needs a version');
  await rejects(function () { return B.decodeFrame(B.encodeFrame(V2N, B.TYPE.FINISH, 0, 1, new Uint8Array(0)), 2048); }, 'HandshakeCounter', 'hs counter');
  await rejects(function () { return B.decodeFrame(B.encodeFrame(V2N, B.TYPE.ABORT, 0, 0, new Uint8Array(1)), 2048); }, 'TrailingBytes', 'abort body');
  await rejects(function () { return B.decodeHandshake(B.encodeFrame(V2N, B.TYPE.HELLO, 0, 0, new Uint8Array(B.MAX_HANDSHAKE_FRAME)), B.TYPE.HELLO, V2N); }, 'FrameTooLarge', 'hs oversize');
  B.decodeHandshake(B.encodeFrame(V2N, B.TYPE.HELLO, 0, 0, new Uint8Array(B.MAX_HANDSHAKE_FRAME - B.HEADER_LEN)), B.TYPE.HELLO, V2N);
  await rejects(function () { return B.decodeHandshake(B.encodeFrame(V1N, B.TYPE.HELLO, 0, 0, new Uint8Array(4)), B.TYPE.HELLO, V2N); }, 'Version', 'hs version');
});

async function sessionRefusals(G, version) {
  var S = G.session;
  // Tampered reply bytes.
  var reply = hx(S.hello_reply);
  var step = version === V2N ? 29 : 7;
  for (var i = 0; i < reply.length; i += step) {
    var page = await vectorSession(G, version);
    await page.hello();
    var bad = new Uint8Array(reply); bad[i] ^= 0x80;
    await rejects(page.onReply(bad), null, 'flip ' + i);
  }
  // Wrong pinned identity.
  var device = await keyPair(G.keys.device_private, G.keys.device_pub, 'ECDSA');
  var other = await daemonKeys();
  var wrong = new B.PageSession({ deviceKey: device, identityPub: other.pub, version: version, ephemeral: await keyPair(S.page_ephemeral_private, S.E_k, 'ECDH'), nonce: hx(S.N_k), kemSeed: S.kem_seed ? hx(S.kem_seed) : null });
  await wrong.hello();
  await rejects(wrong.onReply(reply), 'BadSignature', 'wrong identity');
  // Trailing bytes.
  page = await vectorSession(G, version); await page.hello();
  await rejects(page.onReply(P.handshakeFrame(version, B.TYPE.HELLO_REPLY, P.concat([reply.subarray(B.HEADER_LEN), new Uint8Array(4)]))), 'TrailingBytes', 'trailing');
  // Compressed E_d.
  var f = lpFields(reply);
  var rest = f.slice(1);
  page = await vectorSession(G, version); await page.hello();
  var comp = new Uint8Array(33); comp[0] = 2; comp.set(f[0].subarray(1, 33), 1);
  await rejects(page.onReply(P.handshakeFrame(version, B.TYPE.HELLO_REPLY, P.lp.apply(null, [comp].concat(rest)))), 'FieldLength', 'compressed point');
  page = await vectorSession(G, version); await page.hello();
  var off = new Uint8Array(f[0]); off[64] ^= 1;
  await rejects(page.onReply(P.handshakeFrame(version, B.TYPE.HELLO_REPLY, P.lp.apply(null, [off].concat(rest)))), 'BadPoint', 'off-curve point');
  // Pairing prefix instead of session prefix.
  page = await vectorSession(G, version); await page.hello();
  var identity = await keyPair(G.keys.identity_private, G.keys.identity_pub, 'ECDSA');
  var badSig = await P.sign(identity, await P.signedMessage(P.labels(version).pairingSig, 'daemon', hx(S.transcript)));
  await rejects(page.onReply(P.handshakeFrame(version, B.TYPE.HELLO_REPLY, P.lp.apply(null, f.slice(0, f.length - 1).concat([badSig])))), 'BadSignature', 'wrong prefix');
  // The other version's prefix over the right transcript.
  page = await vectorSession(G, version); await page.hello();
  var otherSig = await P.sign(identity, await P.signedMessage(P.labels(version === V2N ? V1N : V2N).sessionSig, 'daemon', hx(S.transcript)));
  await rejects(page.onReply(P.handshakeFrame(version, B.TYPE.HELLO_REPLY, P.lp.apply(null, f.slice(0, f.length - 1).concat([otherSig])))), 'BadSignature', 'other version prefix');
  // Not twice.
  page = await vectorSession(G, version); await page.hello();
  await page.onReply(reply);
  await rejects(page.onReply(reply), 'BadState', 'twice');
  // Ready refusals: the response frame (counter 1) and a bad control.
  page = await vectorSession(G, version); await page.hello(); await page.onReply(reply);
  await rejects(page.onReady(hx(S.data[2].frame)), 'Counter', 'ready at wrong counter');
  var k = await P.deriveDataKeys(version, hx(S.transcript_hash), P.handshakeIkm(hx(S.ecdh), S.ss_kem ? hx(S.ss_kem) : null, null));
  page = await vectorSession(G, version); await page.hello(); await page.onReply(reply);
  var notReady = await new B.Sealer(k.d2p, version).sealFragment(B.encodeControl('{"type":"ready","x":1}'), true);
  await rejects(page.onReady(notReady), 'BadMessage', 'wrong ready json');
  page = await vectorSession(G, version); await page.hello(); await page.onReply(reply);
  var partial = await new B.Sealer(k.d2p, version).sealFragment(B.encodeControl(B.READY_JSON), false);
  await rejects(page.onReady(partial), 'BadMessage', 'ready not final');
}

test('session handshake refusals v1', function () { return sessionRefusals(V, V1N); });
test('session handshake refusals v2', function () { return sessionRefusals(V2, V2N); });

test('v2 KEM tampering and version mismatches', async function () {
  var S = V2.session;
  var reply = hx(S.hello_reply);
  var f = lpFields(reply);
  // Every flipped C_d byte (sampled) fails the signature check.
  for (var i = 0; i < B.KEM_CT_LEN; i += 97) {
    var page = await vectorSession(V2, V2N); await page.hello();
    var cD = new Uint8Array(f[1]); cD[i] ^= 1;
    await rejects(page.onReply(P.handshakeFrame(V2N, B.TYPE.HELLO_REPLY, P.lp(f[0], cD, f[2], f[3]))), 'BadSignature', 'C_d byte ' + i);
  }
  // C_d of the wrong length; a v1-shaped reply under a v2 header.
  page = await vectorSession(V2, V2N); await page.hello();
  await rejects(page.onReply(P.handshakeFrame(V2N, B.TYPE.HELLO_REPLY, P.lp(f[0], f[1].subarray(1), f[2], f[3]))), 'FieldLength', 'short C_d');
  page = await vectorSession(V2, V2N); await page.hello();
  await rejects(page.onReply(P.handshakeFrame(V2N, B.TYPE.HELLO_REPLY, P.lp(f[0], f[2], f[3]))), 'FieldLength', 'missing C_d');
  // The v2 reply under a v1 header, and a v1 ABORT (a daemon from before
  // v2): 'Version' with error.version 1, the page's cue to fall back.
  page = await vectorSession(V2, V2N); await page.hello();
  var asV1 = new Uint8Array(reply); asV1[0] = 1;
  var e = await rejects(page.onReply(asV1), 'Version', 'v1 header');
  assert(e.version === 1, 'version on the error');
  page = await vectorSession(V2, V2N); await page.hello();
  e = await rejects(page.onReply(B.abortFrame(V1N)), 'Version', 'v1 abort');
  assert(e.version === 1, 'old daemon answer');
  page = await vectorSession(V2, V2N); await page.hello();
  await rejects(page.onReply(B.abortFrame(V2N)), 'Aborted', 'v2 abort');
  // A v1 page refuses a v2 reply.
  page = await vectorSession(V, V1N); await page.hello();
  await rejects(page.onReply(reply), 'Version', 'v2 reply to a v1 page');

  // Live: a relay swapping K_k for its own key, or flipping a K_k byte.
  var identity = await daemonKeys();
  var deviceKey = await B.generateDeviceKey();
  var devicePub = await B.exportPoint(deviceKey.publicKey);
  var s = new B.PageSession({ deviceKey: deviceKey, identityPub: identity.pub });
  var hf = lpFields(await s.hello());
  var swapped = P.handshakeFrame(V2N, B.TYPE.HELLO, P.lp(hf[0], hf[1], P.kemKeygen().kK, hf[3], hf[4]));
  var ds = await daemonSession(identity, swapped, devicePub);
  await rejects(s.onReply(ds.reply), 'BadSignature', 'swapped K_k');
  for (i = 0; i < B.KEM_EK_LEN; i += 101) {
    s = new B.PageSession({ deviceKey: deviceKey, identityPub: identity.pub });
    hf = lpFields(await s.hello());
    var kK = new Uint8Array(hf[2]); kK[i] ^= 0x80;
    var tampered = P.handshakeFrame(V2N, B.TYPE.HELLO, P.lp(hf[0], hf[1], kK, hf[3], hf[4]));
    try {
      ds = await daemonSession(identity, tampered, devicePub);
    } catch (err) {
      assert(err.code === 'BadKemKey', 'K_k byte ' + i + ' refused as ' + (err.code || err.message));
      continue;
    }
    await rejects(s.onReply(ds.reply), 'BadSignature', 'K_k byte ' + i);
  }
  // A K_k over the modulus is BadKemKey at the daemon.
  var over = new Uint8Array(hf[2]); over[0] = 0xff; over[1] = 0xff;
  await rejects(function () { return P.kemEncapsulate(over); }, 'BadKemKey', 'modulus check');
  await rejects(function () { return P.kemEncapsulate(over.subarray(1)); }, 'FieldLength', 'K_k length');
});

async function pairingRefusals(G, version) {
  var S = G.pairing;
  var device = await keyPair(G.keys.device_private, G.keys.device_pub, 'ECDSA');
  async function fresh(secret) {
    var p = new B.PagePairing({ deviceKey: device, deviceName: S.device_name, secret: secret || S.secret, version: version, ephemeral: await keyPair(S.page_ephemeral_private, S.E_k, 'ECDH'), nonce: hx(S.N_k), kemSeed: S.kem_seed ? hx(S.kem_seed) : null });
    await p.hello();
    return p;
  }
  function frame(fields) { return P.handshakeFrame(version, B.TYPE.HELLO_REPLY, P.lp.apply(null, fields)); }
  var reply = hx(S.hello_reply);
  await rejects((await fresh('7K3M9QXR2TVW5')).onReply(reply), 'BadMac', 'wrong secret');
  var f = lpFields(reply);
  var n = f.length;
  var mac = new Uint8Array(f[n - 2]); mac[0] ^= 1;
  await rejects((await fresh()).onReply(frame(f.slice(0, n - 2).concat([mac, f[n - 1]]))), 'BadMac', 'tampered mac');
  var sig = new Uint8Array(f[n - 1]); sig[63] ^= 1;
  await rejects((await fresh()).onReply(frame(f.slice(0, n - 1).concat([sig]))), 'BadSignature', 'tampered sig');
  await rejects((await fresh()).onReply(frame(f.slice(0, n - 1))), 'Short', 'missing sig');
  if (version === V2N) {
    var cD = new Uint8Array(f[1]); cD[500] ^= 1;
    await rejects((await fresh()).onReply(frame([f[0], cD].concat(f.slice(2)))), 'BadMac', 'tampered C_d');
  }
  await rejects((await fresh()).onReply(B.abortFrame(version)), 'Aborted', 'abort');
  await rejects((await fresh()).onReply(hx(S.finish)), 'UnexpectedFrame', 'wrong type');
  await rejects(function () { return new B.PagePairing({ deviceKey: device, deviceName: '', secret: S.secret }); }, 'BadDeviceName', 'empty name');
  await rejects(function () { return new B.PagePairing({ deviceKey: device, deviceName: new Array(62).join('a'), secret: S.secret }); }, 'BadDeviceName', 'long name');
  await rejects(function () { return new B.PagePairing({ deviceKey: device, deviceName: 'x', secret: '7k3m9qxr2tvw4' }); }, 'BadSecret', 'lowercase secret');
  // A paired control for another daemon.
  var r = await (await fresh()).onReply(reply);
  var msg = await r.opener.open(hx(S.data[0].frame));
  await rejects(B.parsePairedControl(msg, (await daemonKeys()).pub), 'BadMessage', 'paired for another daemon');
}

test('pairing handshake refusals v1', function () { return pairingRefusals(V, V1N); });
test('pairing handshake refusals v2', function () { return pairingRefusals(V2, V2N); });

test('v2 pairing with a swapped K_k fails the MAC', async function () {
  var identity = await daemonKeys();
  var deviceKey = await B.generateDeviceKey();
  var devicePub = await B.exportPoint(deviceKey.publicKey);
  var secret = B.generateSecret();
  var page = new B.PagePairing({ deviceKey: deviceKey, deviceName: 'Synthetic Reader', secret: secret });
  var hf = lpFields(await page.hello());
  var swapped = P.handshakeFrame(V2N, B.TYPE.HELLO, P.lp(hf[0], hf[1], P.kemKeygen().kK, hf[3], hf[4], hf[5]));
  var d = await daemonPairing(identity, swapped, secret, await B.deviceId(devicePub));
  await rejects(page.onReply(d.reply), 'BadMac', 'swapped K_k');
});

test('message refusals', async function () {
  var base = { requestId: 1, method: 'GET', pathAndQuery: '/x', headers: [], body: new Uint8Array(0) };
  function req(over) { var r = Object.assign({}, base); return Object.assign(r, over); }
  await rejects(function () { return B.encodeRequest(req({ headers: [['cookie', 'a']] })); }, 'HeaderNotAllowed', 'cookie');
  await rejects(function () { return B.encodeRequest(req({ headers: [['Content-Type', 'a']] })); }, 'BadMessage', 'uppercase header');
  await rejects(function () { return B.encodeRequest(req({ headers: [['content-type', 'a'], ['content-type', 'b']] })); }, 'BadMessage', 'repeat');
  await rejects(function () { return B.encodeRequest(req({ headers: [['content-type', 'a\r\nb']] })); }, 'BadMessage', 'crlf');
  await rejects(function () { return B.encodeRequest(req({ method: 'get' })); }, 'BadMessage', 'method');
  await rejects(function () { return B.encodeRequest(req({ pathAndQuery: '//evil.example/' })); }, 'BadMessage', 'path');
  await rejects(function () { return B.encodeResponse({ requestId: 1, status: 200, headers: [['authorization', 'x']], body: new Uint8Array(0) }); }, 'HeaderNotAllowed', 'response header');
  await rejects(function () { return B.encodeResponse({ requestId: 1, status: 600, headers: [], body: new Uint8Array(0) }); }, 'BadMessage', 'status');
  var enc = hx(V.messages.request.encoded);
  await rejects(function () { return B.decodeRequest(P.concat([enc, new Uint8Array([0])])); }, 'TrailingBytes', 'trailing');
  await rejects(function () { return B.decodeRequest(enc.subarray(0, enc.length - 1)); }, 'Short', 'short');
  await rejects(function () { return B.decodeFromDaemon(enc); }, 'BadMessage', 'request from daemon');
  await rejects(function () { return B.decodeFromDaemon(B.encodeControl(new Uint8Array([0xff]))); }, 'BadMessage', 'non-utf8 control');
  await rejects(function () { return B.decodeFromDaemon(new Uint8Array([2, 0, 0, 0, 1, 0, 200, 0xff, 0xff])); }, 'Short', 'header count');
});

(async function main() {
  for (var i = 0; i < tests.length; i++) {
    try {
      await tests[i].fn();
      passed++;
      console.log('ok   ' + tests[i].name);
    } catch (e) {
      failed++;
      console.log('FAIL ' + tests[i].name + '\n     ' + (e && e.stack ? e.stack : e));
    }
  }
  console.log(passed + ' passed, ' + failed + ' failed');
  process.exit(failed ? 1 : 0);
})();
