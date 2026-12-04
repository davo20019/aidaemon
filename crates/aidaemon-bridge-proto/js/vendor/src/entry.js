// ML-KEM-768 (FIPS 203) for the aidaemon pages, from @noble/post-quantum.
// Exposes only what the handshakes use, on globalThis.AidaemonMlKem768.
import { ml_kem768 } from '@noble/post-quantum/ml-kem.js';
globalThis.AidaemonMlKem768 = Object.freeze({
  // seed: optional 64 bytes (d ‖ z); a fresh random one when omitted.
  keygen: (seed) => ml_kem768.keygen(seed),
  // msg: optional 32 bytes, for test vectors only.
  encapsulate: (publicKey, msg) => ml_kem768.encapsulate(publicKey, msg),
  decapsulate: (cipherText, secretKey) => ml_kem768.decapsulate(cipherText, secretKey),
  lengths: Object.freeze({ publicKey: 1184, cipherText: 1088, sharedSecret: 32, seed: 64 }),
});
