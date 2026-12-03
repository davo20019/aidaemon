use super::*;

#[test]
fn text_waits_for_a_character_cut_between_reads() {
    let mut carry = Utf8Carry::default();
    let e_acute = "é".as_bytes();
    assert_eq!(carry.push(&[b'a', e_acute[0]]), "a");
    assert_eq!(carry.push(&[e_acute[1], b'b']), "éb");
    assert_eq!(carry.push(&[0xff, b'c']), "\u{FFFD}c");
    // A lone 8-bit CSI is a terminal's: its 7-bit form.
    assert_eq!(carry.push(&[0x9b, b'2', b'J']), "\u{1b}[2J");
}

fn output(rows: u16, cols: u16) -> Output {
    let (tx, _) = broadcast::channel(4);
    Output {
        saved_primary: None,
        alt_prefix: Vec::new(),
        parser: vt100::Parser::new_with_callbacks(
            nonzero(rows),
            nonzero(cols),
            2000,
            TitleWatch::default(),
        ),
        tx,
    }
}

/// Every line, the scrollback's and the screen's, as text.
fn all_lines(parser: &mut vt100::Parser<impl vt100::Callbacks>) -> Vec<String> {
    let screen = parser.screen_mut();
    let cols = screen.size().1.get();
    let older = scrollback_rows(screen, cols);
    let mut lines: Vec<String> = older
        .iter()
        .map(|row| {
            let mut plain = vt100::Parser::new(nonzero(1), nonzero(cols), 0);
            plain.process(row.as_bytes());
            plain.screen().contents()
        })
        .collect();
    lines.extend(screen.rows(0, cols));
    lines.iter().map(|l| l.trim_end().to_owned()).collect()
}

/// A program like a coding agent's: a reply that grows, redrawn in place
/// (cursor up over what it drew, erase, draw again) under a spinner that
/// ticks, until far more was written than a replay could keep. A fresh
/// terminal fed the snapshot shows what the shell's does: every line,
/// above the screen and on it, and the cursor where it was.
#[test]
fn an_attach_redraws_what_an_in_place_program_shows() {
    let (rows, cols) = (12, 40);
    let mut shell = output(rows, cols);
    shell.write("$ ls\r\ntask-a\r\ntask-b\r\n$ agent\r\n");
    let mut drawn = 0;
    for step in 1..=400 {
        // Up over the last frame, then the frame again with one more line.
        let mut frame = String::new();
        if drawn > 0 {
            frame.push_str(&format!("\x1b[{drawn}A\r\x1b[J"));
        }
        let lines = step / 10 + 1;
        for line in 0..lines {
            frame.push_str(&format!("\x1b[1mreply line {line}\x1b[m\r\n"));
        }
        frame.push_str(&format!("* thinking {step}\r\n"));
        drawn = (lines + 1).min(usize::from(rows) - 1);
        shell.write(&frame);
    }
    let snapshot = shell.snapshot();

    let mut fresh = vt100::Parser::new(nonzero(rows), nonzero(cols), 2000);
    fresh.process(snapshot.as_bytes());
    assert_eq!(all_lines(&mut fresh), all_lines(&mut shell.parser));
    assert_eq!(
        fresh.screen().cursor_position(),
        shell.parser.screen().cursor_position()
    );
    // Bold stays bold.
    let at = (0..rows)
        .find(|&r| fresh.screen().contents_between(r, 0, r, 5) == "reply")
        .expect("a reply line on the screen");
    assert!(fresh.screen().cell(at, 0).unwrap().bold());
}

/// After a resize the app's screen may hold other rows than the shell's
/// (its terminal moves rows between screen and scrollback differently):
/// the screen alone, drawn again, makes it the shell's.
#[test]
fn a_redraw_puts_the_shells_screen_over_a_stale_one() {
    let mut shell = output(6, 20);
    shell.write("one\r\ntwo\r\nthree\r\n$ ");
    let mut app = vt100::Parser::new(nonzero(6), nonzero(20), 100);
    app.process(b"stale\r\nrows\r\nhere\r\nand\r\nmore\r\n%");
    app.process(shell.parser.screen().state_formatted().as_bytes());
    assert_eq!(app.screen().contents(), shell.parser.screen().contents());
    assert_eq!(app.screen().cursor_position(), (3, 2));
}

#[test]
fn an_attach_to_a_full_screen_program_redraws_its_screen() {
    let mut shell = output(6, 20);
    shell.write("before\r\n\x1b[?1049h\x1b[2J\x1b[3;4Hediting\x1b[?1h");
    let mut fresh = vt100::Parser::new(nonzero(6), nonzero(20), 100);
    fresh.process(shell.snapshot().as_bytes());
    assert!(fresh.screen().alternate_screen());
    assert!(fresh.screen().application_cursor());
    assert_eq!(fresh.screen().contents().trim(), "editing");
    assert_eq!(fresh.screen().cursor_position(), (2, 10));
}

#[test]
fn an_attach_to_a_new_shell_is_its_prompt() {
    let mut shell = output(4, 20);
    shell.write("$ ");
    let mut fresh = vt100::Parser::new(nonzero(4), nonzero(20), 100);
    fresh.process(shell.snapshot().as_bytes());
    assert_eq!(fresh.screen().contents(), "$ ");
    assert_eq!(fresh.screen().cursor_position(), (0, 2));
    assert!(scrollback_rows(fresh.screen_mut(), 20).is_empty());
}

#[cfg(unix)]
mod live {
    use super::*;
    use std::time::Duration;

    /// Reads what the shell writes until `want` shows (a login shell can
    /// be slow to start on a busy machine).
    async fn until(output: &mut broadcast::Receiver<ShellOutput>, seen: &mut String, want: &str) {
        let wait = tokio::time::timeout(Duration::from_secs(30), async {
            while !seen.contains(want) {
                match output.recv().await {
                    Ok(ShellOutput::Data(text)) => seen.push_str(&text),
                    Ok(_) => {}
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        })
        .await;
        assert!(
            wait.is_ok(),
            "the shell never wrote {want:?}; it wrote {seen:?}"
        );
    }

    #[tokio::test]
    async fn a_conversation_shell_runs_in_its_folder_with_a_clean_environment() {
        let folder = tempfile::tempdir().unwrap();
        let shells = ShellRegistry::new(ShellsConfig::default());
        let info = shells.open("session-a", folder.path(), 80, 24).unwrap();
        assert!(info.running());
        // Opening it again is the same shell.
        assert_eq!(
            shells.open("session-a", folder.path(), 80, 24).unwrap().id,
            info.id
        );

        let mut attached = shells.attach(&info.id).unwrap();
        let mut seen = attached.backlog.clone();
        // Cargo sets CARGO_PKG_NAME for this test; the shell must not see it.
        // The sum keeps the typed line itself from matching.
        shells
            .write(
                &info.id,
                "printf 'at:%s env:%s sum:%s\\n' \"$(basename \"$PWD\")\" \"${CARGO_PKG_NAME:-clean}\" $((40+2))\n",
            )
            .unwrap();
        until(&mut attached.output, &mut seen, "sum:42").await;
        let name = folder
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        assert!(
            seen.contains(&format!("at:{name} env:clean sum:42")),
            "{seen:?}"
        );

        let screen = shells.screen(&info.id, 50).unwrap();
        assert!(
            screen
                .screen
                .iter()
                .chain(&screen.above)
                .any(|l| l.contains("sum:42")),
            "{screen:?}"
        );
        // A late attacher gets what was written.
        assert!(shells.attach(&info.id).unwrap().backlog.contains("sum:42"));
    }

    #[tokio::test]
    async fn an_ended_shell_says_so_and_opening_again_starts_a_new_one() {
        let folder = tempfile::tempdir().unwrap();
        let shells = ShellRegistry::new(ShellsConfig::default());
        let mut changes = shells.subscribe();
        let info = shells.open("session-b", folder.path(), 80, 24).unwrap();
        shells.write(&info.id, "exit 3\n").unwrap();
        let ended = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let Ok(ShellChange::Updated(now)) = changes.recv().await
                    && now.id == info.id
                    && now.exit_code.is_some()
                {
                    return now;
                }
            }
        })
        .await
        .expect("the shell never ended");
        assert_eq!(ended.exit_code, Some(3));
        assert_eq!(shells.write(&info.id, "x"), Err(ShellError::Ended));
        let again = shells.open("session-b", folder.path(), 80, 24).unwrap();
        assert_ne!(again.id, info.id);
        assert_eq!(shells.list().len(), 1);
    }

    #[tokio::test]
    async fn closing_a_conversation_closes_its_shell() {
        let folder = tempfile::tempdir().unwrap();
        let shells = ShellRegistry::new(ShellsConfig::default());
        let mut changes = shells.subscribe();
        let info = shells.open("session-c", folder.path(), 80, 24).unwrap();
        shells.close_session("session-c");
        assert!(shells.get(&info.id).is_none());
        let closed = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(ShellChange::Closed { id, session_id }) = changes.recv().await {
                    return (id, session_id);
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(closed, (info.id, "session-c".to_string()));
    }

    #[tokio::test]
    async fn terminals_are_many_start_their_program_and_outlive_conversations() {
        let folder = tempfile::tempdir().unwrap();
        let shells = ShellRegistry::new(ShellsConfig::default());
        let launch = Launch {
            program: "probe".into(),
            line: "printf 'ran:%s:%s\\n' $((20+1)) \"$PROBE_SET\"".into(),
            env: vec![("PROBE_SET".into(), "quiet".into())],
        };
        let spec = |launch| TerminalSpec {
            folder: folder.path().to_path_buf(),
            shell: None,
            launch,
            cols: 80,
            rows: 24,
        };
        let first = shells.open_terminal(spec(Some(launch))).unwrap();
        let second = shells.open_terminal(spec(None)).unwrap();
        assert_ne!(first.id, second.id);
        assert!(first.standalone() && second.standalone());
        assert_eq!(first.program.as_deref(), Some("probe"));
        assert_eq!(second.program, None);

        let mut attached = shells.attach(&first.id).unwrap();
        let mut seen = attached.backlog.clone();
        until(&mut attached.output, &mut seen, "ran:21:quiet").await;

        // No conversation owns a terminal: closing one never reaches it.
        shells.close_session("");
        assert!(shells.for_session("").is_none());
        assert_eq!(shells.list().len(), 2);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn ended_terminals_free_their_place_and_never_pile_up() {
    let folder = tempfile::tempdir().unwrap();
    let shells = ShellRegistry::new(ShellsConfig {
        max_shells: 1,
        ..ShellsConfig::default()
    });
    let spec = || TerminalSpec {
        folder: folder.path().to_path_buf(),
        shell: None,
        launch: None,
        cols: 80,
        rows: 24,
    };
    let mut changes = shells.subscribe();
    let first = shells.open_terminal(spec()).unwrap();
    assert_eq!(
        shells.open_terminal(spec()).err(),
        Some(ShellError::TooMany)
    );
    shells.write(&first.id, "exit\n").unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        loop {
            if let Ok(ShellChange::Updated(now)) = changes.recv().await
                && now.id == first.id
                && !now.running()
            {
                return;
            }
        }
    })
    .await
    .expect("the terminal never ended");
    // Its place is free; the ended one is dropped, keeping none beyond
    // what may run.
    let second = shells.open_terminal(spec()).unwrap();
    assert_eq!(shells.list().len(), 1);
    assert_eq!(shells.list()[0].id, second.id);
}

#[test]
fn a_conversation_shell_needs_its_conversation() {
    let shells = ShellRegistry::new(ShellsConfig::default());
    assert_eq!(
        shells.open("", Path::new("."), 80, 24).err(),
        Some(ShellError::NotFound)
    );
}

#[test]
fn shells_turned_off_open_nothing() {
    let shells = ShellRegistry::new(ShellsConfig {
        enabled: false,
        ..ShellsConfig::default()
    });
    assert_eq!(
        shells.open("s", Path::new("."), 80, 24).err(),
        Some(ShellError::Disabled)
    );
}

/// `[shells] enabled = false` keeps apps from shells, not the terminal
/// bridge from its own terminals; both stay within `max_shells`.
#[cfg(unix)]
#[test]
fn the_bridge_opens_terminals_with_app_shells_off() {
    let folder = tempfile::tempdir().unwrap();
    let shells = ShellRegistry::new(ShellsConfig {
        enabled: false,
        max_shells: 1,
        ..ShellsConfig::default()
    });
    let spec = || TerminalSpec {
        folder: folder.path().to_path_buf(),
        shell: None,
        launch: None,
        cols: 80,
        rows: 24,
    };
    assert_eq!(
        shells.open_terminal(spec()).err(),
        Some(ShellError::Disabled)
    );
    let bridged = shells.open_bridge_terminal(spec()).unwrap();
    assert!(bridged.running());
    assert_eq!(
        shells.open_bridge_terminal(spec()).err(),
        Some(ShellError::TooMany)
    );
    shells.close(&bridged.id).unwrap();
}

/// Opens at once never pass `max_shells` together.
#[cfg(unix)]
#[test]
fn opens_at_once_stay_within_the_cap() {
    let folder = tempfile::tempdir().unwrap();
    let shells = ShellRegistry::new(ShellsConfig {
        max_shells: 2,
        ..ShellsConfig::default()
    });
    let opened: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..6)
            .map(|_| {
                let shells = shells.clone();
                let folder = folder.path().to_path_buf();
                scope.spawn(move || {
                    shells.open_terminal(TerminalSpec {
                        folder,
                        shell: None,
                        launch: None,
                        cols: 80,
                        rows: 24,
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let ok: Vec<_> = opened.into_iter().filter_map(Result::ok).collect();
    assert_eq!(ok.len(), 2);
    for info in ok {
        shells.close(&info.id).unwrap();
    }
}

#[test]
fn a_missing_folder_is_refused() {
    let shells = ShellRegistry::new(ShellsConfig::default());
    assert_eq!(
        shells
            .open("s", Path::new("/definitely/not/a/folder/here"), 80, 24)
            .err(),
        Some(ShellError::NoFolder)
    );
}

/// The terminal host keeps a shell through its daemon's restart: a second
/// registry (the new daemon) picks it up with what it showed, and typing
/// into it still works.
#[cfg(unix)]
#[test]
fn a_hosted_shell_outlives_its_daemon() {
    use std::time::{Duration, Instant};
    let dir = tempfile::tempdir().unwrap();
    let socket = host::socket_in(&dir.path().join("run"));
    let folder = tempfile::tempdir().unwrap();
    {
        let socket = socket.clone();
        std::thread::spawn(move || host::run(&socket, ShellsConfig::default(), false));
    }
    let until = Instant::now() + Duration::from_secs(10);
    while std::os::unix::net::UnixStream::connect(&socket).is_err() {
        assert!(Instant::now() < until, "the host never listened");
        std::thread::sleep(Duration::from_millis(20));
    }
    let wait_for = |shells: &ShellRegistry, id: &ShellId, want: &str| {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            let screen = shells.screen(id, 50).unwrap();
            let all = [screen.above, screen.screen].concat().join("\n");
            if all.contains(want) {
                return;
            }
            assert!(Instant::now() < until, "never saw {want:?}: {all}");
            std::thread::sleep(Duration::from_millis(50));
        }
    };

    let first = ShellRegistry::hosted(ShellsConfig::default(), socket.clone(), None);
    let info = first
        .open_terminal(TerminalSpec {
            folder: folder.path().to_path_buf(),
            shell: Some("/bin/sh".into()),
            launch: None,
            cols: 80,
            rows: 24,
        })
        .unwrap();
    first.write(&info.id, "echo before:$((40+2))\n").unwrap();
    wait_for(&first, &info.id, "before:42");
    // The daemon goes: its shells do not.
    drop(first);
    std::thread::sleep(Duration::from_millis(200));

    let second = ShellRegistry::hosted(ShellsConfig::default(), socket, None);
    let until = Instant::now() + Duration::from_secs(10);
    while second.get(&info.id).is_none() {
        assert!(Instant::now() < until, "the new daemon never saw the shell");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(second.get(&info.id).unwrap().running());
    wait_for(&second, &info.id, "before:42");
    assert!(
        second
            .attach(&info.id)
            .unwrap()
            .backlog
            .contains("before:42")
    );
    second.write(&info.id, "echo after:$((40+3))\n").unwrap();
    wait_for(&second, &info.id, "after:43");
    second.close(&info.id).unwrap();
}

#[test]
fn alternate_screen_snapshot_restores_primary_scrollback_for_every_split() {
    // vt100 0.18 enters the alternate screen on DECSET 1049 and 47.
    for enter in ["\x1b[?1049h", "\x1b[?47h"] {
        for split in 0..=enter.len() {
            let mut shell = output(4, 30);
            shell.write("old-1\r\nold-2\r\nold-3\r\nold-4\r\n$ editor");
            let expected = all_lines(&mut shell.parser);
            shell.write(&enter[..split]);
            shell.write(&format!("{}\x1b[2J\x1b[Hediting", &enter[split..]));
            let mut attached = vt100::Parser::new(nonzero(4), nonzero(30), 2000);
            attached.process(shell.snapshot().as_bytes());
            assert!(attached.screen().alternate_screen());
            assert_eq!(attached.screen().contents(), "editing");
            attached.process(b"\x1b[?1049l");
            assert_eq!(
                all_lines(&mut attached),
                expected,
                "{enter:?} split {split}"
            );
            shell.write("\x1b[?1049l");
            assert!(shell.saved_primary.is_none());
        }
    }
}

#[test]
fn output_subscribers_receive_typed_data_and_resync() {
    let mut output = output(4, 20);
    let mut rx = output.tx.subscribe();
    output.write("hello");
    assert_eq!(
        rx.try_recv().unwrap(),
        ShellOutput::Data(Arc::from("hello"))
    );
    output.tx.send(ShellOutput::Resync).unwrap();
    assert_eq!(rx.try_recv().unwrap(), ShellOutput::Resync);
}

#[test]
fn stalled_input_is_byte_bounded_and_stop_does_not_wait_for_write() {
    struct Stalled {
        started: std::sync::mpsc::Sender<()>,
        release: std::sync::mpsc::Receiver<()>,
    }
    impl Write for Stalled {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.started.send(()).unwrap();
            self.release.recv().unwrap();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (started, observed) = std::sync::mpsc::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let input = InputQueue::start(Box::new(Stalled {
        started,
        release: wait,
    }))
    .unwrap();
    input.enqueue(&vec![b'x'; INPUT_CAPACITY]).unwrap();
    observed
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        input.enqueue(b"x"),
        Err(ShellError::Failed("Shell input buffer is full".into()))
    );
    let independent = InputQueue::start(Box::new(std::io::sink())).unwrap();
    independent.enqueue(b"unrelated shell").unwrap();
    input.stop();
    assert_eq!(input.enqueue(b"after close"), Err(ShellError::Ended));
    release.send(()).unwrap();
}

#[cfg(unix)]
#[test]
fn local_resize_is_an_ordered_output_event() {
    let folder = tempfile::tempdir().unwrap();
    let shells = ShellRegistry::new(ShellsConfig::default());
    let info = shells
        .open("synthetic-resize", folder.path(), 80, 24)
        .unwrap();
    let mut attached = shells.attach(&info.id).unwrap();
    shells.resize(&info.id, 100, 30).unwrap();
    let mut found = false;
    while let Ok(event) = attached.output.try_recv() {
        if event
            == (ShellOutput::Resized {
                cols: 100,
                rows: 30,
            })
        {
            found = true;
        }
    }
    assert!(found);
    let info = shells.get(&info.id).unwrap();
    assert_eq!((info.cols, info.rows), (100, 30));
    shells.close(&info.id).unwrap();
}

#[test]
fn input_queue_preserves_order_and_reports_writer_failure() {
    struct Recording(std::sync::mpsc::Sender<Vec<u8>>);
    impl Write for Recording {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.send(bytes.to_vec()).unwrap();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let input = InputQueue::start(Box::new(Recording(tx))).unwrap();
    for text in [b"first".as_slice(), b"second", b"third"] {
        input.enqueue(text).unwrap();
    }
    for text in [b"first".as_slice(), b"second", b"third"] {
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap(),
            text
        );
    }
    struct Broken;
    impl Write for Broken {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let input = InputQueue::start(Box::new(Broken)).unwrap();
    input.enqueue(b"failed").unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !lock(&input.state.0).stopped {
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    assert_eq!(input.enqueue(b"later"), Err(ShellError::Ended));
}

#[cfg(unix)]
fn wait_for(shells: &ShellRegistry, id: &ShellId, needle: &str) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < until {
        if let Ok(screen) = shells.screen(id, 50)
            && screen
                .above
                .iter()
                .chain(&screen.screen)
                .any(|line| line.contains(needle))
        {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    panic!("never saw {needle:?} on shell {id}");
}

#[cfg(unix)]
#[test]
fn host_probe_and_duplicate_start_do_not_kick_live_daemon() {
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("term-host-1.sock");
    let folder = tempfile::tempdir().unwrap();
    let serve_socket = socket.clone();
    std::thread::spawn(move || {
        let _ = crate::host::run(&serve_socket, ShellsConfig::default(), false);
    });
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !socket.exists() {
        assert!(std::time::Instant::now() < until);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let daemon = ShellRegistry::hosted(ShellsConfig::default(), socket.clone(), None);
    let info = daemon
        .open_terminal(TerminalSpec {
            folder: folder.path().to_path_buf(),
            shell: Some("/bin/sh".into()),
            launch: None,
            cols: 80,
            rows: 24,
        })
        .unwrap();
    daemon.write(&info.id, "echo live-1\n").unwrap();
    wait_for(&daemon, &info.id, "live-1");

    // A duplicate host start must fail on the flock without kicking `daemon`.
    let dup = crate::host::run(&socket, ShellsConfig::default(), false);
    assert!(dup.is_err());

    // A passive probe (connect + immediate close without handshake) must not kick `daemon`.
    let probe = UnixStream::connect(&socket).unwrap();
    drop(probe);
    std::thread::sleep(std::time::Duration::from_millis(100));

    daemon.write(&info.id, "echo still-alive\n").unwrap();
    wait_for(&daemon, &info.id, "still-alive");
    assert!(daemon.get(&info.id).unwrap().running());
    daemon.close(&info.id).unwrap();
}

#[cfg(unix)]
#[test]
fn hosted_ordered_resize_updates_mirror_and_reaches_subscribers() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("term-host-1.sock");
    let folder = tempfile::tempdir().unwrap();
    let serve_socket = socket.clone();
    std::thread::spawn(move || {
        let _ = crate::host::run(&serve_socket, ShellsConfig::default(), false);
    });
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !socket.exists() {
        assert!(std::time::Instant::now() < until);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let daemon = ShellRegistry::hosted(ShellsConfig::default(), socket, None);
    let info = daemon
        .open_terminal(TerminalSpec {
            folder: folder.path().to_path_buf(),
            shell: Some("/bin/sh".into()),
            launch: None,
            cols: 80,
            rows: 24,
        })
        .unwrap();
    let mut attached = daemon.attach(&info.id).unwrap();
    daemon.resize(&info.id, 110, 35).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut saw_event = false;
    while std::time::Instant::now() < deadline {
        while let Ok(ev) = attached.output.try_recv() {
            if ev
                == (ShellOutput::Resized {
                    cols: 110,
                    rows: 35,
                })
            {
                saw_event = true;
            }
        }
        if saw_event {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(saw_event, "hosted resize should arrive in ordered output");
    let updated = daemon.get(&info.id).unwrap();
    assert_eq!((updated.cols, updated.rows), (110, 35));
    daemon.close(&info.id).unwrap();
}

#[cfg(unix)]
#[test]
fn stranded_sockets_lists_other_protocol_versions_only() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("term-host-1.sock"), b"").unwrap();
    std::fs::write(dir.path().join("term-host-2.sock"), b"").unwrap();
    std::fs::write(dir.path().join("term-host-99.sock"), b"").unwrap();
    std::fs::write(dir.path().join("other.sock"), b"").unwrap();
    let mut found = crate::host::stranded_sockets(dir.path());
    found.sort();
    assert_eq!(
        found,
        vec![
            dir.path().join("term-host-2.sock"),
            dir.path().join("term-host-99.sock"),
        ]
    );
}

#[cfg(unix)]
#[test]
fn replaced_daemon_does_not_reclaim_host_from_new_daemon() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("term-host-1.sock");
    let folder = tempfile::tempdir().unwrap();
    let serve_socket = socket.clone();
    std::thread::spawn(move || {
        let _ = crate::host::run(&serve_socket, ShellsConfig::default(), false);
    });
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !socket.exists() {
        assert!(std::time::Instant::now() < until);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let first = ShellRegistry::hosted(ShellsConfig::default(), socket.clone(), None);
    let info = first
        .open_terminal(TerminalSpec {
            folder: folder.path().to_path_buf(),
            shell: Some("/bin/sh".into()),
            launch: None,
            cols: 80,
            rows: 24,
        })
        .unwrap();

    // A second daemon legitimately takes ownership of the host.
    let second = ShellRegistry::hosted(ShellsConfig::default(), socket, None);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while second.get(&info.id).is_none() {
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    std::thread::sleep(std::time::Duration::from_millis(200));

    // The superseded daemon must stay out instead of ping-ponging ownership.
    assert!(first.write(&info.id, "echo old\n").is_err());
    second.write(&info.id, "echo new-owner\n").unwrap();
    wait_for(&second, &info.id, "new-owner");
    second.close(&info.id).unwrap();
}
