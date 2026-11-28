use crate::*;

/// The bridge's shell is a terminal of the registry it was given: its
/// output comes as events, an app sees it listed under the agent's name,
/// and one an app ends reads as ended.
#[cfg(unix)]
#[tokio::test]
async fn a_bridge_shell_is_a_terminal_of_the_shared_registry() {
    let shells = aidaemon_shells::ShellRegistry::new(aidaemon_shells::ShellsConfig::default());
    let folder = tempfile::tempdir().unwrap();
    let (events_tx, mut events) = tokio::sync::mpsc::unbounded_channel();
    let mut shell = ShellProcess::spawn(
        &shells,
        "/bin/sh",
        folder.path(),
        "relay-1",
        Some("claude"),
        events_tx,
    )
    .await
    .unwrap();
    let listed = shells.list();
    assert_eq!(listed.len(), 1);
    assert!(listed[0].standalone());
    assert_eq!(listed[0].program.as_deref(), Some("claude"));

    shell.write_stdin("echo sum:$((40+2))\n").await.unwrap();
    let mut seen = String::new();
    tokio::time::timeout(Duration::from_secs(30), async {
        while !seen.contains("sum:42") {
            match events.recv().await {
                Some(ShellEvent::Output { session_id, data }) => {
                    assert_eq!(session_id, "relay-1");
                    seen.push_str(&data);
                }
                Some(_) => {}
                None => break,
            }
        }
    })
    .await
    .expect("no output");
    assert_eq!(shell.try_wait_code().unwrap(), None);

    // An app ends it: the bridge reads it as ended.
    shells.close(&listed[0].id).unwrap();
    assert_eq!(shell.try_wait_code().unwrap(), Some(-1));

    // A bridge that goes away takes its shell with it.
    let (events_tx, _events) = tokio::sync::mpsc::unbounded_channel();
    let other = ShellProcess::spawn(
        &shells,
        "/bin/sh",
        folder.path(),
        "relay-2",
        None,
        events_tx,
    )
    .await
    .unwrap();
    assert_eq!(shells.list().len(), 1);
    drop(other);
    assert!(shells.list().is_empty());
}
