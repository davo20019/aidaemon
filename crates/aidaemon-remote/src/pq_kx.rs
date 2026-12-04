//! The hybrid X25519MLKEM768 key exchange (IANA 0x11EC,
//! draft-ietf-tls-ecdhe-mlkem) for a rustls provider that lacks it.
//!
//! Native builds get the group from aws-lc. A browser build uses ring, which
//! has no ML-KEM, so without this a session recorded today could be opened by
//! a future quantum computer. ML-KEM-768 here is the pure-Rust `ml-kem`
//! crate; the X25519 half is the base provider's own group, and so is the
//! randomness. The wire format matches aws-lc's: shares and secrets put the
//! ML-KEM part first, then X25519.

use rustls::crypto::{
    ActiveKeyExchange, CompletedKeyExchange, CryptoProvider, SecureRandom, SharedSecret,
    SupportedKxGroup,
};
use rustls::{Error, NamedGroup, PeerMisbehaved, ProtocolVersion};

use ml_kem::array::Array;
use ml_kem::ml_kem_768::Ciphertext;
use ml_kem::{Decapsulate, DecapsulationKey768, EncapsulationKey768, KeyExport, Seed};
use zeroize::Zeroize;

/// ML-KEM-768 encapsulation key: the client's share.
const MLKEM768_ENCAP_LEN: usize = 1184;
/// ML-KEM-768 ciphertext: the server's share.
const MLKEM768_CIPHERTEXT_LEN: usize = 1088;
const X25519_LEN: usize = 32;

const INVALID_KEY_SHARE: Error = Error::PeerMisbehaved(PeerMisbehaved::InvalidKeyShare);

/// `base` with X25519MLKEM768 offered first, ahead of its own groups (its
/// X25519 stays, so a peer without ML-KEM still agrees on it). `base` must
/// have an X25519 group; it is returned unchanged if it has none, or already
/// has the hybrid.
pub(crate) fn with_x25519mlkem768(mut base: CryptoProvider) -> CryptoProvider {
    if base
        .kx_groups
        .iter()
        .any(|group| group.name() == NamedGroup::X25519MLKEM768)
    {
        return base;
    }
    let Some(classical) = base
        .kx_groups
        .iter()
        .copied()
        .find(|group| group.name() == NamedGroup::X25519)
    else {
        return base;
    };
    // The provider's group list holds `'static` groups; a caller builds
    // its provider once, so this is one small allocation per process.
    let hybrid: &'static X25519MlKem768 = Box::leak(Box::new(X25519MlKem768 {
        classical,
        rng: base.secure_random,
    }));
    base.kx_groups.insert(0, hybrid);
    base
}

/// X25519MLKEM768 over a provider's X25519 group and randomness.
#[derive(Debug)]
pub(crate) struct X25519MlKem768 {
    /// Must be X25519 (32-byte shares).
    pub(crate) classical: &'static dyn SupportedKxGroup,
    pub(crate) rng: &'static dyn SecureRandom,
}

impl X25519MlKem768 {
    fn random<const N: usize>(&self) -> Result<[u8; N], Error> {
        let mut bytes = [0u8; N];
        self.rng.fill(&mut bytes)?;
        Ok(bytes)
    }
}

impl SupportedKxGroup for X25519MlKem768 {
    /// The client's side: a fresh ML-KEM-768 key pair and X25519 share.
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        let mut seed: Seed = Array::from(self.random::<64>()?);
        let decaps = DecapsulationKey768::from_seed(seed);
        seed.as_mut_slice().zeroize();

        let classical = self.classical.start()?;
        let encaps = decaps.encapsulation_key().to_bytes();
        let pub_key = [encaps.as_slice(), classical.pub_key()].concat();
        Ok(Box::new(Active {
            decaps: Box::new(decaps),
            classical,
            pub_key,
        }))
    }

    /// The server's side: a KEM server encapsulates to the client's key
    /// instead of sending a key of its own.
    fn start_and_complete(&self, client_share: &[u8]) -> Result<CompletedKeyExchange, Error> {
        if client_share.len() != MLKEM768_ENCAP_LEN + X25519_LEN {
            return Err(INVALID_KEY_SHARE);
        }
        let (encaps, classical_share) = client_share.split_at(MLKEM768_ENCAP_LEN);
        let encaps = Array::try_from(encaps).map_err(|_| INVALID_KEY_SHARE)?;
        let encaps = EncapsulationKey768::new(&encaps).map_err(|_| INVALID_KEY_SHARE)?;

        let classical = self.classical.start_and_complete(classical_share)?;

        let mut m = Array::from(self.random::<32>()?);
        let (ciphertext, mut mlkem_secret) = encaps.encapsulate_deterministic(&m);
        m.as_mut_slice().zeroize();

        let pub_key = [ciphertext.as_slice(), &classical.pub_key].concat();
        let secret = [mlkem_secret.as_slice(), classical.secret.secret_bytes()].concat();
        mlkem_secret.as_mut_slice().zeroize();
        Ok(CompletedKeyExchange {
            group: self.name(),
            pub_key,
            secret: SharedSecret::from(secret),
        })
    }

    fn name(&self) -> NamedGroup {
        NamedGroup::X25519MLKEM768
    }

    fn usable_for_version(&self, version: ProtocolVersion) -> bool {
        version == ProtocolVersion::TLSv1_3
    }
}

/// A client's half-done exchange: its ML-KEM decapsulation key (zeroized
/// on drop) and the X25519 exchange.
struct Active {
    decaps: Box<DecapsulationKey768>,
    classical: Box<dyn ActiveKeyExchange>,
    pub_key: Vec<u8>,
}

impl ActiveKeyExchange for Active {
    /// The server's share is the ML-KEM ciphertext, then its X25519 share.
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        if peer_pub_key.len() != MLKEM768_CIPHERTEXT_LEN + X25519_LEN {
            return Err(INVALID_KEY_SHARE);
        }
        let (ciphertext, classical_share) = peer_pub_key.split_at(MLKEM768_CIPHERTEXT_LEN);
        let ciphertext = Ciphertext::try_from(ciphertext).map_err(|_| INVALID_KEY_SHARE)?;

        let classical = self.classical.complete(classical_share)?;
        let mut mlkem_secret = self.decaps.decapsulate(&ciphertext);
        let secret = [mlkem_secret.as_slice(), classical.secret_bytes()].concat();
        mlkem_secret.as_mut_slice().zeroize();
        Ok(SharedSecret::from(secret))
    }

    /// The X25519 share also goes out on its own, so a server that only
    /// speaks X25519 picks it without a HelloRetryRequest.
    fn hybrid_component(&self) -> Option<(NamedGroup, &[u8])> {
        Some((self.classical.group(), self.classical.pub_key()))
    }

    fn complete_hybrid_component(
        self: Box<Self>,
        peer_pub_key: &[u8],
    ) -> Result<SharedSecret, Error> {
        self.classical.complete(peer_pub_key)
    }

    fn pub_key(&self) -> &[u8] {
        &self.pub_key
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519MLKEM768
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rustls::crypto::{aws_lc_rs, ring};
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
    use rustls::{
        ClientConfig, ClientConnection, HandshakeKind, RootCertStore, ServerConfig,
        ServerConnection,
    };

    use super::*;

    fn ring_with_pq() -> CryptoProvider {
        with_x25519mlkem768(ring::default_provider())
    }

    fn aws_lc_pq_only() -> CryptoProvider {
        CryptoProvider {
            kx_groups: vec![aws_lc_rs::kx_group::X25519MLKEM768],
            ..aws_lc_rs::default_provider()
        }
    }

    fn cert() -> (CertificateDer<'static>, PrivateKeyDer<'static>) {
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        (
            cert.cert.der().clone(),
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der())),
        )
    }

    /// Pumps a TLS 1.3 handshake in memory and returns the group each end
    /// says it agreed on.
    fn handshake(
        client: CryptoProvider,
        server: CryptoProvider,
    ) -> Result<(NamedGroup, NamedGroup), Error> {
        let (cert, key) = cert();
        let server_config = ServerConfig::builder_with_provider(Arc::new(server))
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_no_client_auth()
            .with_single_cert(vec![cert.clone()], key)?;
        let mut roots = RootCertStore::empty();
        roots.add(cert).unwrap();
        let client_config = ClientConfig::builder_with_provider(Arc::new(client))
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_root_certificates(roots)
            .with_no_client_auth();

        let mut client = ClientConnection::new(
            Arc::new(client_config),
            ServerName::try_from("localhost").unwrap(),
        )?;
        let mut server = ServerConnection::new(Arc::new(server_config))?;
        let mut buf = Vec::new();
        for _ in 0..16 {
            if !client.is_handshaking() && !server.is_handshaking() {
                break;
            }
            buf.clear();
            while client.wants_write() {
                client.write_tls(&mut buf).unwrap();
            }
            let mut slice = &buf[..];
            while !slice.is_empty() {
                server.read_tls(&mut slice).unwrap();
            }
            server.process_new_packets()?;

            buf.clear();
            while server.wants_write() {
                server.write_tls(&mut buf).unwrap();
            }
            let mut slice = &buf[..];
            while !slice.is_empty() {
                client.read_tls(&mut slice).unwrap();
            }
            client.process_new_packets()?;
        }
        assert!(!client.is_handshaking() && !server.is_handshaking());
        // Every pairing here shares a group in the first flight: a
        // HelloRetryRequest would mean a share went missing.
        assert_eq!(client.handshake_kind(), Some(HandshakeKind::Full));
        Ok((
            client.negotiated_key_exchange_group().unwrap().name(),
            server.negotiated_key_exchange_group().unwrap().name(),
        ))
    }

    #[test]
    fn pq_kx_offered_first() {
        let provider = ring_with_pq();
        assert_eq!(provider.kx_groups[0].name(), NamedGroup::X25519MLKEM768);
        assert!(
            provider
                .kx_groups
                .iter()
                .any(|group| group.name() == NamedGroup::X25519)
        );
        // Idempotent: a second call adds nothing.
        let again = with_x25519mlkem768(provider);
        assert_eq!(
            again
                .kx_groups
                .iter()
                .filter(|group| group.name() == NamedGroup::X25519MLKEM768)
                .count(),
            1
        );
    }

    #[test]
    fn pq_kx_ring_client_aws_lc_server() {
        let groups = handshake(ring_with_pq(), aws_lc_pq_only()).unwrap();
        assert_eq!(
            groups,
            (NamedGroup::X25519MLKEM768, NamedGroup::X25519MLKEM768)
        );
        // The server's default provider prefers the hybrid too.
        let groups = handshake(
            ring_with_pq(),
            rustls::crypto::aws_lc_rs::default_provider(),
        )
        .unwrap();
        assert_eq!(groups.0, NamedGroup::X25519MLKEM768);
    }

    #[test]
    fn pq_kx_aws_lc_client_ring_server() {
        let groups = handshake(aws_lc_pq_only(), ring_with_pq()).unwrap();
        assert_eq!(
            groups,
            (NamedGroup::X25519MLKEM768, NamedGroup::X25519MLKEM768)
        );
    }

    #[test]
    fn pq_kx_both_sides_ours() {
        let groups = handshake(ring_with_pq(), ring_with_pq()).unwrap();
        assert_eq!(groups.0, NamedGroup::X25519MLKEM768);
    }

    #[test]
    fn pq_kx_classical_peer_falls_back_to_x25519() {
        // Our client against a ring-only server: it takes the separate
        // X25519 share.
        let groups = handshake(ring_with_pq(), ring::default_provider()).unwrap();
        assert_eq!(groups, (NamedGroup::X25519, NamedGroup::X25519));
        // A ring-only client against our server.
        let groups = handshake(ring::default_provider(), ring_with_pq()).unwrap();
        assert_eq!(groups, (NamedGroup::X25519, NamedGroup::X25519));
    }

    fn group() -> &'static dyn SupportedKxGroup {
        ring_with_pq().kx_groups[0]
    }

    #[test]
    fn pq_kx_share_layout_and_secret_agree() {
        let client = group().start().unwrap();
        assert_eq!(client.pub_key().len(), MLKEM768_ENCAP_LEN + X25519_LEN);
        let (_, x25519) = client.hybrid_component().unwrap();
        assert_eq!(x25519, &client.pub_key()[MLKEM768_ENCAP_LEN..]);

        let server = group().start_and_complete(client.pub_key()).unwrap();
        assert_eq!(server.pub_key.len(), MLKEM768_CIPHERTEXT_LEN + X25519_LEN);
        let secret = client.complete(&server.pub_key).unwrap();
        assert_eq!(secret.secret_bytes().len(), 64);
        assert_eq!(secret.secret_bytes(), server.secret.secret_bytes());
    }

    #[test]
    fn pq_kx_rejects_malformed_shares() {
        let client = group().start().unwrap();
        let share = client.pub_key().to_vec();
        let long = [share.as_slice(), &[0]].concat();
        for bad in [&share[..share.len() - 1], long.as_slice(), &[]] {
            assert_eq!(
                group().start_and_complete(bad).err(),
                Some(INVALID_KEY_SHARE)
            );
        }

        let server = group().start_and_complete(&share).unwrap();
        let short = &server.pub_key[..server.pub_key.len() - 1];
        assert_eq!(client.complete(short).err(), Some(INVALID_KEY_SHARE));
        // A client's share sent back as the server's is the wrong length.
        let client = group().start().unwrap();
        let echoed = client.pub_key().to_vec();
        assert_eq!(client.complete(&echoed).err(), Some(INVALID_KEY_SHARE));
    }

    #[test]
    fn pq_kx_rejects_all_zero_x25519() {
        // A small-order X25519 point (zero) makes an all-zero result.
        let client = group().start().unwrap();
        let mut share = client.pub_key().to_vec();
        share[MLKEM768_ENCAP_LEN..].fill(0);
        assert!(group().start_and_complete(&share).is_err());

        let server = group().start_and_complete(client.pub_key()).unwrap();
        let mut reply = server.pub_key.clone();
        reply[MLKEM768_CIPHERTEXT_LEN..].fill(0);
        assert!(client.complete(&reply).is_err());
    }
}
