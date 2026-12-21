//! The link's rules with no I/O: what to send when a socket opens, what a
//! frame changes, when to ping, when silence means the socket is dead, and
//! how long to wait before the next try. A transport (tokio's in
//! [`crate::link`], or a UI framework's own socket and timers) feeds it what
//! happened and does what it says, so every client keeps the same contract:
//! resume from the last durable `seq`, resend unanswered commands under
//! their own `request_id`, and tell "the daemon is not running" from "this
//! device was refused".
//!
//! Time is the caller's monotonic clock in milliseconds, so the machine runs
//! the same on a desktop, in a browser and in a test.

use std::time::Duration;

use aidaemon_client_protocol::{
    Capability, ClientFrame, ClientInfo, ClientKind, Command, ErrorCode, ProtocolVersion,
    ServerFrame,
};

/// How often a quiet socket is pinged.
pub const PING_EVERY: Duration = Duration::from_secs(25);
/// Two missed pongs: the socket is treated as dead.
pub const SILENT_LIMIT: Duration = Duration::from_secs(60);
/// The first wait before trying again.
pub const RETRY_MIN: Duration = Duration::from_millis(500);
/// The longest wait between tries.
pub const RETRY_MAX: Duration = Duration::from_secs(10);
/// The longest wait while the owner is looking at the app: a daemon
/// restart should be over in a second or two, not ten.
pub const RETRY_MAX_SEEN: Duration = Duration::from_secs(2);
/// A socket quiet this long when the device wakes is asked whether it is
/// still there.
pub const WAKE_QUIET: Duration = Duration::from_secs(3);
/// The longest a socket asked on waking has to answer before it is
/// dropped: for a link with no round trip measured yet, and the cap on one
/// with a slow one.
pub const WAKE_ANSWER: Duration = Duration::from_secs(4);
/// The shortest it has: a measured round trip of tens of milliseconds still
/// leaves room for a phone's radio waking up.
pub const WAKE_ANSWER_MIN: Duration = Duration::from_secs(1);
/// The longest a link waits between calls to [`LinkMachine::tick`]. The
/// links sleep until [`LinkMachine::next_tick`] instead, which is never
/// longer: a quiet link wakes for its ping, not four times a second.
pub const TICK_EVERY: Duration = Duration::from_millis(250);
/// How many measured round trips a socket asked on waking has to answer.
const WAKE_ANSWER_TRIPS: u64 = 4;

/// What the client says it is in `hello`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientIdentity {
    pub kind: ClientKind,
    /// The program's name (`aidaemon-app`).
    pub name: String,
    pub version: Option<String>,
}

/// Why a connection ended, as far as a client should tell the owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropKind {
    /// Nothing answered at the address: the daemon (or its gateway) is not
    /// running.
    DaemonNotRunning,
    /// The token or device was refused; retrying alone will not fix it.
    Unauthorized,
    /// The daemon speaks another major protocol version.
    VersionUnsupported,
    /// The connection was lost; it comes back by itself.
    Dropped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Disconnect {
    pub kind: DropKind,
    pub reason: String,
    /// When the link tries again.
    pub retry_in: Duration,
}

/// What the link tells the app.
#[allow(clippy::large_enum_variant)] // Frames dominate; boxing buys nothing here.
#[derive(Debug, Clone, PartialEq)]
pub enum Update {
    /// Signing in and opening the socket.
    Connecting,
    /// The socket is open and `hello` is sent.
    Connected,
    Disconnected(Disconnect),
    Frame(ServerFrame),
}

/// What a timer tick asks the transport to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Tick {
    /// Nothing yet.
    Wait,
    /// Send this ping.
    Ping(ClientFrame),
    /// The gateway has been silent too long: close the socket and report
    /// this.
    Dead(Disconnect),
}

/// The link's state between and across connections.
#[derive(Debug, Clone)]
pub struct LinkMachine {
    client: ClientIdentity,
    device: Option<String>,
    capabilities: Vec<Capability>,
    /// The last durable `seq` delivered to the app.
    cursor: Option<u64>,
    /// Commands sent but not answered, by request id.
    pending: Vec<(String, Command)>,
    /// The gateway refused the token on this socket.
    refused: Option<String>,
    /// The socket is open and `hello` was sent.
    open: bool,
    last_heard_ms: u64,
    last_ping_ms: u64,
    /// When the device woke and asked a quiet socket whether it is alive;
    /// cleared by anything heard.
    asked_ms: Option<u64>,
    /// When `hello` or a ping went out that its answer (`welcome`, `pong`)
    /// has not come back for: the start of a round trip being measured.
    timing_ms: Option<u64>,
    /// This link's round trip, smoothed over the ones measured (each
    /// `hello` → `welcome` and ping → `pong`); it sets how long a socket
    /// asked on waking has to answer.
    round_trip_ms: Option<u64>,
    /// The owner is looking at the app (a browser page shown).
    seen: bool,
    /// The wait before the next try.
    wait: Duration,
}

impl LinkMachine {
    pub fn new(
        client: ClientIdentity,
        device: Option<String>,
        capabilities: Vec<Capability>,
    ) -> Self {
        Self {
            client,
            device,
            capabilities,
            cursor: None,
            pending: Vec::new(),
            refused: None,
            open: false,
            last_heard_ms: 0,
            last_ping_ms: 0,
            asked_ms: None,
            timing_ms: None,
            round_trip_ms: None,
            seen: false,
            wait: RETRY_MIN,
        }
    }

    /// The last durable `seq` delivered.
    pub fn cursor(&self) -> Option<u64> {
        self.cursor
    }

    /// Whether a socket is open now.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Commands sent and not yet answered.
    pub fn pending(&self) -> impl Iterator<Item = (&String, &Command)> {
        self.pending.iter().map(|(id, cmd)| (id, cmd))
    }

    /// The socket opened at `now_ms`: send these frames, in order (`hello`,
    /// then every unanswered command again).
    pub fn opened(&mut self, now_ms: u64) -> Vec<ClientFrame> {
        self.opened_with_token(now_ms, None)
    }

    /// [`LinkMachine::opened`] for a socket that could not carry the token
    /// in a header (a browser's): `hello` carries it.
    pub fn opened_with_token(&mut self, now_ms: u64, token: Option<String>) -> Vec<ClientFrame> {
        self.open = true;
        self.refused = None;
        self.last_heard_ms = now_ms;
        self.last_ping_ms = now_ms;
        self.asked_ms = None;
        self.timing_ms = Some(now_ms);
        let mut frames = vec![ClientFrame::Hello {
            version: ProtocolVersion::CURRENT,
            client: ClientInfo {
                kind: self.client.kind,
                name: self.client.name.clone(),
                version: self.client.version.clone(),
                device: self.device.clone(),
            },
            capabilities: self.capabilities.clone(),
            resume_from: self.cursor,
            token,
        }];
        frames.extend(
            self.pending
                .iter()
                .map(|(request_id, command)| ClientFrame::Command {
                    request_id: request_id.clone(),
                    command: command.clone(),
                }),
        );
        frames
    }

    /// The app sends `command`. It is kept until answered; the frame to send
    /// now comes back while a socket is open (otherwise `opened` sends it).
    pub fn command(&mut self, request_id: String, command: Command) -> Option<ClientFrame> {
        // Request IDs are opaque. A reconnect must preserve issue order.
        if let Some((_, old)) = self.pending.iter_mut().find(|(id, _)| id == &request_id) {
            *old = command.clone();
        } else {
            self.pending.push((request_id.clone(), command.clone()));
        }
        self.open.then_some(ClientFrame::Command {
            request_id,
            command,
        })
    }

    /// A text message arrived at `now_ms`: the frame for the app, if it is
    /// one.
    pub fn received(&mut self, text: &str, now_ms: u64) -> Option<ServerFrame> {
        self.heard(now_ms);
        let frame = serde_json::from_str::<ServerFrame>(text).ok()?;
        if matches!(frame, ServerFrame::Pong | ServerFrame::Welcome { .. })
            && let Some(sent) = self.timing_ms.take()
        {
            self.measured(now_ms.saturating_sub(sent));
        }
        self.note(&frame);
        Some(frame)
    }

    /// One round trip took `trip_ms`: smoothed as TCP does (7/8 old, 1/8
    /// new), but a slower one counts at once, so a link that got slower is
    /// not dropped for it.
    fn measured(&mut self, trip_ms: u64) {
        self.round_trip_ms = Some(match self.round_trip_ms {
            Some(old) => trip_ms.max((old * 7 + trip_ms) / 8),
            None => trip_ms,
        });
    }

    /// How long a socket asked on waking has to answer: a few of this
    /// link's measured round trips, within [`WAKE_ANSWER_MIN`] and
    /// [`WAKE_ANSWER`]; [`WAKE_ANSWER`] before any is measured. Over a
    /// relay a healthy answer takes tens of milliseconds, so a socket the
    /// sleep or a network change killed is found out in about a second,
    /// not four.
    pub fn wake_answer(&self) -> Duration {
        self.round_trip_ms.map_or(WAKE_ANSWER, |trip| {
            Duration::from_millis(trip.saturating_mul(WAKE_ANSWER_TRIPS))
                .clamp(WAKE_ANSWER_MIN, WAKE_ANSWER)
        })
    }

    /// Anything else arrived (a pong, a binary message): the socket is
    /// alive.
    pub fn heard(&mut self, now_ms: u64) {
        self.last_heard_ms = now_ms;
        self.asked_ms = None;
    }

    /// The device woke (a page shown again, the network back) at `now_ms`.
    /// A phone freezes a page in the background, and its socket can be
    /// dead without a close: a quiet open socket is pinged, and dropped by
    /// [`LinkMachine::tick`] when it does not answer within
    /// [`LinkMachine::wake_answer`]. With no socket, the backoff starts over, so the
    /// next try is now.
    pub fn woke(&mut self, now_ms: u64) -> Option<ClientFrame> {
        if !self.open {
            self.wait = RETRY_MIN;
            return None;
        }
        if self.asked_ms.is_some() || now_ms.saturating_sub(self.last_heard_ms) < millis(WAKE_QUIET)
        {
            return None;
        }
        self.asked_ms = Some(now_ms);
        self.last_ping_ms = now_ms;
        self.timing_ms = Some(now_ms);
        Some(ClientFrame::Ping)
    }

    fn note(&mut self, frame: &ServerFrame) {
        match frame {
            ServerFrame::Event { seq: Some(seq), .. } | ServerFrame::Snapshot { seq, .. } => {
                self.cursor = Some(*seq);
            }
            ServerFrame::Ack { request_id, .. }
            | ServerFrame::Error {
                request_id: Some(request_id),
                ..
            } => {
                self.pending.retain(|(id, _)| id != request_id);
            }
            ServerFrame::Error {
                request_id: None,
                error,
            } if matches!(
                error.code,
                ErrorCode::Unauthorized | ErrorCode::VersionUnsupported
            ) =>
            {
                self.refused = Some(error.message.clone());
            }
            _ => {}
        }
    }

    /// A timer fired at `now_ms`, with a socket open.
    pub fn tick(&mut self, now_ms: u64) -> Tick {
        if !self.open {
            return Tick::Wait;
        }
        let unanswered = self
            .asked_ms
            .is_some_and(|asked| now_ms.saturating_sub(asked) > millis(self.wake_answer()));
        if unanswered || now_ms.saturating_sub(self.last_heard_ms) > millis(SILENT_LIMIT) {
            return Tick::Dead(self.closed("no answer from the gateway"));
        }
        if now_ms.saturating_sub(self.last_ping_ms) >= millis(PING_EVERY) {
            self.last_ping_ms = now_ms;
            self.timing_ms = Some(now_ms);
            return Tick::Ping(ClientFrame::Ping);
        }
        Tick::Wait
    }

    /// How long from `now_ms` until [`LinkMachine::tick`] has something to
    /// do: the next ping, the silence limit, or the answer due from a
    /// socket asked on waking, whichever comes first (a millisecond past
    /// it, as `tick` drops a socket only once a limit is exceeded). With no
    /// socket open, a ping's interval: nothing is due.
    pub fn next_tick(&self, now_ms: u64) -> Duration {
        if !self.open {
            return PING_EVERY;
        }
        let mut due = self
            .last_ping_ms
            .saturating_add(millis(PING_EVERY))
            .min(self.last_heard_ms.saturating_add(millis(SILENT_LIMIT) + 1));
        if let Some(asked) = self.asked_ms {
            due = due.min(asked.saturating_add(millis(self.wake_answer()) + 1));
        }
        Duration::from_millis(due.saturating_sub(now_ms))
    }

    /// The open socket closed (or failed) for `reason`. A connection that
    /// worked starts the backoff over.
    pub fn closed(&mut self, reason: impl Into<String>) -> Disconnect {
        self.open = false;
        self.asked_ms = None;
        self.timing_ms = None;
        let (kind, reason) = match self.refused.take() {
            Some(why) => (DropKind::Unauthorized, why),
            None => (DropKind::Dropped, reason.into()),
        };
        if kind == DropKind::Dropped {
            self.wait = RETRY_MIN;
        }
        self.disconnect(kind, reason)
    }

    /// Signing in or opening the socket failed: the backoff keeps growing.
    pub fn failed(&mut self, kind: DropKind, reason: impl Into<String>) -> Disconnect {
        self.open = false;
        self.disconnect(kind, reason.into())
    }

    /// Whether the owner is looking at the app now: while they are, a
    /// retry waits at most [`RETRY_MAX_SEEN`].
    pub fn set_seen(&mut self, seen: bool) {
        self.seen = seen;
    }

    fn disconnect(&mut self, kind: DropKind, reason: String) -> Disconnect {
        let retry_in = if self.seen {
            self.wait.min(RETRY_MAX_SEEN)
        } else {
            self.wait
        };
        self.wait = (self.wait * 2).min(RETRY_MAX);
        Disconnect {
            kind,
            reason,
            retry_in,
        }
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// `ws://host:port/client/v1/ws` as `http://host:port`.
pub fn http_base(url: &str) -> String {
    let (scheme, rest) = match url.split_once("://") {
        Some(("wss", rest)) => ("https", rest),
        Some(("ws", rest)) => ("http", rest),
        Some((other, rest)) => (other, rest),
        None => ("http", url),
    };
    let host = rest.split('/').next().unwrap_or(rest);
    format!("{scheme}://{host}")
}

/// How this client reaches the daemon, for the owner to see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    /// The daemon's own computer (loopback).
    ThisComputer,
    /// Peer to peer (iroh), straight between the devices.
    Direct,
    /// Peer to peer through a relay that passes it on encrypted.
    Relay,
    /// Peer to peer, before a path is chosen.
    PeerToPeer,
    /// An HTTPS address: a tunnel (Cloudflare, Tailscale) or the owner's
    /// own; its operator can see the traffic.
    Tunnel,
}

/// The [`Transport`] the gateway address `url` implies (a peer-to-peer
/// address reads as [`Transport::PeerToPeer`]: its path is the link's to
/// tell).
pub fn transport_of(url: &str) -> Transport {
    let url = url.trim();
    let Some((scheme, rest)) = url.split_once("://") else {
        return Transport::Tunnel;
    };
    if scheme == "iroh" {
        return Transport::PeerToPeer;
    }
    // The host of a URL (a machine format).
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(v6),
        None => host.split(':').next().unwrap_or(host),
    };
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if loopback {
        Transport::ThisComputer
    } else {
        Transport::Tunnel
    }
}

/// `http://host:port` (or a socket address) as the gateway's socket URL.
/// Any path on `base` is dropped; [`socket_url_at`] keeps it.
pub fn socket_url(base: &str) -> String {
    let origin = match base.split_once("://") {
        Some((scheme, rest)) => format!("{scheme}://{}", rest.split('/').next().unwrap_or(rest)),
        None => base.split('/').next().unwrap_or(base).to_string(),
    };
    socket_url_at(&origin)
}

/// The gateway's socket URL under `base`, path kept (a gateway reached
/// over iroh is served under one).
pub fn socket_url_at(base: &str) -> String {
    crate::surfaces::path_socket_url(base, "/client/v1/ws")
}

/// A new request id.
pub fn request_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gateway_address_says_how_the_daemon_is_reached() {
        for (url, want) in [
            ("ws://127.0.0.1:8788/client/v1/ws", Transport::ThisComputer),
            ("http://localhost:8788", Transport::ThisComputer),
            ("ws://[::1]:8788/client/v1/ws", Transport::ThisComputer),
            ("wss://d.example.invalid/client/v1/ws", Transport::Tunnel),
            ("http://192.168.1.20:8788", Transport::Tunnel),
            (
                "iroh://k@relay.example.invalid/client/v1/ws",
                Transport::PeerToPeer,
            ),
        ] {
            assert_eq!(transport_of(url), want, "{url}");
        }
    }
    use aidaemon_client_protocol::ProtocolError;

    fn machine() -> LinkMachine {
        LinkMachine::new(
            ClientIdentity {
                kind: ClientKind::Desktop,
                name: "test".into(),
                version: None,
            },
            None,
            Vec::new(),
        )
    }

    fn stop(session: &str) -> Command {
        Command::StopTurn {
            session_id: session.into(),
        }
    }

    #[test]
    fn the_url_forms_follow_each_other() {
        assert_eq!(
            http_base("ws://127.0.0.1:8788/client/v1/ws"),
            "http://127.0.0.1:8788"
        );
        assert_eq!(
            http_base("wss://daemon.example.invalid/client/v1/ws"),
            "https://daemon.example.invalid"
        );
        assert_eq!(
            socket_url("http://127.0.0.1:8788/"),
            "ws://127.0.0.1:8788/client/v1/ws"
        );
        assert_eq!(
            socket_url("https://daemon.example.invalid"),
            "wss://daemon.example.invalid/client/v1/ws"
        );
    }

    #[test]
    fn reconnect_preserves_issue_order_across_lost_acks() {
        let mut m = machine();
        for id in ["z", "a", "m"] {
            m.command(
                id.into(),
                Command::RenameSession {
                    session_id: "app:s".into(),
                    title: Some(id.into()),
                },
            );
        }
        let order = |m: &mut LinkMachine| {
            m.opened(0)
                .into_iter()
                .filter_map(|frame| match frame {
                    ClientFrame::Command { request_id, .. } => Some(request_id),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(order(&mut m), ["z", "a", "m"]);
        m.received(
            r#"{"type":"ack","request_id":"a","result":{"type":"stopped","report":"ok"}}"#,
            1,
        );
        m.closed("gone");
        assert_eq!(order(&mut m), ["z", "m"]);
    }

    #[test]
    fn a_command_waits_for_a_socket_and_is_resent_until_answered() {
        let mut m = machine();
        assert_eq!(m.command("r1".into(), stop("s1")), None);
        let frames = m.opened(0);
        assert!(matches!(
            frames[0],
            ClientFrame::Hello {
                resume_from: None,
                ..
            }
        ));
        assert!(
            matches!(&frames[1], ClientFrame::Command { request_id, .. } if request_id == "r1")
        );
        assert!(m.command("r2".into(), stop("s2")).is_some());

        m.closed("gone");
        assert_eq!(m.opened(10).len(), 3, "hello and both unanswered commands");
        let ack = r#"{"type":"ack","request_id":"r1","result":{"type":"stopped","report":"ok"}}"#;
        assert!(m.received(ack, 11).is_some());
        assert_eq!(m.pending().count(), 1);
    }

    #[test]
    fn the_next_hello_resumes_from_the_last_durable_seq() {
        let mut m = machine();
        m.opened(0);
        let event = r#"{"type":"event","seq":42,"at_ms":1,"event":{"type":"assistant_message","session_id":"s1","text":"hi"}}"#;
        assert!(m.received(event, 1).is_some());
        m.closed("gone");
        assert!(matches!(
            m.opened(2)[0],
            ClientFrame::Hello {
                resume_from: Some(42),
                ..
            }
        ));
    }

    #[test]
    fn a_refusal_closes_as_unauthorized_and_failures_back_off() {
        let mut m = machine();
        m.opened(0);
        let refused = ServerFrame::Error {
            request_id: None,
            error: ProtocolError::new(ErrorCode::Unauthorized, "revoked"),
        };
        m.received(&serde_json::to_string(&refused).unwrap(), 1);
        let d = m.closed("closed");
        assert_eq!(
            (d.kind, d.reason.as_str()),
            (DropKind::Unauthorized, "revoked")
        );

        let a = m.failed(DropKind::DaemonNotRunning, "refused");
        let b = m.failed(DropKind::DaemonNotRunning, "refused");
        assert!(b.retry_in > a.retry_in);
        assert!(m.failed(DropKind::Dropped, "x").retry_in <= RETRY_MAX);

        m.opened(5);
        assert_eq!(
            m.closed("lost").retry_in,
            RETRY_MIN,
            "a working connection resets the wait"
        );
    }

    /// The gateway closes a raised device's socket with no error frame:
    /// a drop that resumes at once from the last seq and resends what is
    /// unanswered, never a refusal.
    #[test]
    fn a_close_with_no_refusal_resumes_quietly() {
        let mut m = machine();
        m.opened(0);
        let event = r#"{"type":"event","seq":7,"at_ms":1,"event":{"type":"assistant_message","session_id":"s1","text":"hi"}}"#;
        m.received(event, 1);
        assert!(m.command("r1".into(), stop("s1")).is_some());
        let d = m.closed("the socket closed");
        assert_eq!(d.kind, DropKind::Dropped);
        assert_eq!(d.retry_in, RETRY_MIN);
        let frames = m.opened(2);
        assert!(matches!(
            frames[0],
            ClientFrame::Hello {
                resume_from: Some(7),
                ..
            }
        ));
        assert!(
            matches!(&frames[1], ClientFrame::Command { request_id, .. } if request_id == "r1")
        );
    }

    #[test]
    fn a_seen_app_retries_within_two_seconds() {
        let mut m = machine();
        m.set_seen(true);
        for _ in 0..8 {
            assert!(m.failed(DropKind::DaemonNotRunning, "x").retry_in <= RETRY_MAX_SEEN);
        }
        m.set_seen(false);
        assert_eq!(
            m.failed(DropKind::DaemonNotRunning, "x").retry_in,
            RETRY_MAX
        );
    }

    #[test]
    fn waking_asks_a_quiet_socket_and_retries_a_closed_one_now() {
        let mut m = machine();
        m.failed(DropKind::DaemonNotRunning, "refused");
        m.failed(DropKind::DaemonNotRunning, "refused");
        assert_eq!(m.woke(0), None);
        assert_eq!(
            m.failed(DropKind::Dropped, "x").retry_in,
            RETRY_MIN,
            "waking starts the backoff over"
        );

        m.opened(0);
        assert_eq!(m.woke(1_000), None, "just heard: nothing to ask");
        let woke = millis(PING_EVERY) - 1_000;
        assert_eq!(m.woke(woke), Some(ClientFrame::Ping));
        assert_eq!(m.woke(woke + 10), None, "asked once");
        m.heard(woke + 500);
        assert_eq!(m.tick(woke + millis(WAKE_ANSWER) + 1), Tick::Wait);

        let woke = woke + 10_000;
        assert_eq!(m.woke(woke), Some(ClientFrame::Ping));
        assert!(matches!(
            m.tick(woke + millis(WAKE_ANSWER) + 1),
            Tick::Dead(Disconnect {
                kind: DropKind::Dropped,
                ..
            })
        ));
    }

    #[test]
    fn a_link_with_a_fast_round_trip_gives_up_on_a_woken_socket_sooner() {
        const WELCOME: &str = r#"{"type":"welcome","version":{"major":1,"minor":53},"owner":{"name":"Alice Rivera"},"latest_seq":0}"#;
        let mut m = machine();
        m.opened(0);
        assert_eq!(m.wake_answer(), WAKE_ANSWER, "nothing measured yet");
        // hello → welcome in 60 ms, as over a relay.
        m.received(WELCOME, 60);
        assert_eq!(m.wake_answer(), WAKE_ANSWER_MIN);

        // Woken after the socket died: dropped after a second, not four.
        let woke = 10_000;
        assert_eq!(m.woke(woke), Some(ClientFrame::Ping));
        assert_eq!(m.tick(woke + millis(WAKE_ANSWER_MIN)), Tick::Wait);
        assert!(matches!(
            m.tick(woke + millis(WAKE_ANSWER_MIN) + 1),
            Tick::Dead(_)
        ));

        // A slower trip widens the window at once, up to the cap.
        m.opened(20_000);
        m.received(WELCOME, 20_700);
        assert_eq!(m.wake_answer(), Duration::from_millis(2_800));
        m.measured(5_000);
        assert_eq!(m.wake_answer(), WAKE_ANSWER);
    }

    #[test]
    fn the_next_tick_is_when_tick_has_something_to_do() {
        let mut m = machine();
        assert_eq!(m.next_tick(0), PING_EVERY, "no socket, nothing due");
        m.opened(0);
        m.heard(0);
        // Quiet: the ping is next.
        let ping = m.next_tick(1_000);
        assert_eq!(ping, PING_EVERY - Duration::from_secs(1));
        assert_eq!(m.tick(1_000 + millis(ping) - 1), Tick::Wait);
        assert_eq!(m.tick(1_000 + millis(ping)), Tick::Ping(ClientFrame::Ping));
        // Asked on waking: its answer is due long before the next ping, and
        // a tick then drops the socket.
        let woke = millis(PING_EVERY) + millis(WAKE_QUIET);
        assert_eq!(m.woke(woke), Some(ClientFrame::Ping));
        let answer = m.next_tick(woke);
        assert_eq!(answer, m.wake_answer() + Duration::from_millis(1));
        assert!(matches!(m.tick(woke + millis(answer)), Tick::Dead(_)));
        // Never past a limit: a silent socket's limit comes before a ping
        // that is overdue.
        let mut m = machine();
        m.opened(0);
        m.heard(0);
        assert_eq!(m.tick(millis(PING_EVERY)), Tick::Ping(ClientFrame::Ping));
        assert_eq!(
            m.next_tick(millis(PING_EVERY)),
            PING_EVERY,
            "the next ping, well inside the silence limit"
        );
        let late = millis(SILENT_LIMIT) + 1;
        assert_eq!(m.next_tick(late), Duration::ZERO);
        assert!(matches!(m.tick(late), Tick::Dead(_)));
    }

    #[test]
    fn a_quiet_socket_is_pinged_and_a_silent_one_is_dead() {
        let mut m = machine();
        assert_eq!(m.tick(0), Tick::Wait, "no socket, nothing to do");
        m.opened(0);
        assert_eq!(m.tick(1_000), Tick::Wait);
        assert_eq!(m.tick(millis(PING_EVERY)), Tick::Ping(ClientFrame::Ping));
        m.heard(millis(PING_EVERY) + 10);
        assert_eq!(m.tick(millis(PING_EVERY) + 20), Tick::Wait);
        let dead = m.tick(millis(PING_EVERY) + millis(SILENT_LIMIT) + 11);
        assert!(matches!(
            dead,
            Tick::Dead(Disconnect {
                kind: DropKind::Dropped,
                ..
            })
        ));
        assert!(!m.is_open());
    }
}
