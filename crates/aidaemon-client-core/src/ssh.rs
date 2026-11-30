//! SSH to a daemon on another computer over remote access, from a computer
//! whose app is paired with it: `ssh-proxy` and `ssh-config`, shared by the
//! `aidaemon` and `aidaemon-app` binaries.
//!
//! [`run_proxy`] is the `ProxyCommand`: it dials the daemon by key with
//! this computer's paired device key and carries the SSH connection on its
//! stdin and stdout (nothing else may write to stdout). `--terminals`
//! reaches the daemon's own SSH server (the owner's terminals); without it
//! the connection goes through to that computer's `sshd`. The daemon side
//! is `[client_gateway.remote.ssh]`.

use anyhow::Context as _;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::keystore::StoredDevice;
use crate::remote::{Dialer, RemoteUrl};

/// The paired device and its dialer, or why there is none.
fn paired() -> anyhow::Result<(StoredDevice, Dialer)> {
    let store = crate::local::device_store()
        .context("no home folder to find this computer's pairing in")?;
    let device = store
        .load()
        .context("could not read this computer's pairing")?
        .context(
            "this computer is not paired with a daemon on another computer: pair the app \
             first (on that computer, /pair_device), then run this again",
        )?;
    anyhow::ensure!(
        crate::remote::is_remote(&device.gateway),
        "this computer's app is paired over {}, not remote access (iroh): SSH needs a daemon \
         paired by key",
        device.gateway
    );
    let dialer = Dialer::for_device(&device).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((device, dialer))
}

/// `ssh-proxy [--terminals]`: carry one SSH connection between stdin and
/// stdout and the paired daemon. Blocks until either side ends.
pub fn run_proxy(args: &[String]) -> anyhow::Result<()> {
    let terminals = args.iter().any(|a| a == "--terminals");
    if let Some(unknown) = args.iter().find(|a| a.as_str() != "--terminals") {
        anyhow::bail!("ssh-proxy takes only --terminals (got {unknown})");
    }
    let (device, dialer) = paired()?;
    let alpn = if terminals {
        aidaemon_remote::SSH_TERMINALS_ALPN
    } else {
        aidaemon_remote::SSH_ALPN
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let (stream, client) = crate::remote::open_protocol(&device.gateway, &dialer, alpn)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (mut from_daemon, mut to_daemon) = tokio::io::split(stream);
        // What ssh writes goes to the daemon; its end ends that half.
        let upload = tokio::spawn(async move {
            let mut stdin = tokio::io::stdin();
            let mut buf = vec![0u8; 32 * 1024];
            loop {
                match stdin.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if to_daemon.write_all(&buf[..n]).await.is_err() {
                            break;
                        }
                    }
                }
            }
            let _ = to_daemon.shutdown().await;
        });
        // What the daemon writes goes to ssh, until the daemon ends it.
        let mut stdout = tokio::io::stdout();
        let mut buf = vec![0u8; 32 * 1024];
        loop {
            match from_daemon.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if stdout.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                    let _ = stdout.flush().await;
                }
            }
        }
        upload.abort();
        client.close().await;
        Ok::<_, anyhow::Error>(())
    })?;
    // stdin's reader may still block in its thread: leave without it.
    rt.shutdown_background();
    Ok(())
}

/// The `~/.ssh/config` block for host alias `name`, run by `program`.
fn config_block(name: &str, program: &str, daemon_id: &str) -> String {
    // The program path may hold spaces (a macOS app bundle): quoted.
    let program = if program.contains(' ') {
        format!("\"{program}\"")
    } else {
        program.to_string()
    };
    // The terminals' host key is known by the daemon's key, not by the
    // alias: renaming the alias never makes ssh warn.
    let short = &daemon_id[..daemon_id.len().min(16)];
    format!(
        "# AIDaemon on another computer, over remote access.\n\
         # `ssh {name}`: that computer's own SSH server ([client_gateway.remote.ssh] system = true).\n\
         Host {name}\n  \
           ProxyCommand {program} ssh-proxy\n\
         \n\
         # `ssh {name}-terminals`: its terminals, the ones the app shows ([client_gateway.remote.ssh] terminals = true).\n\
         Host {name}-terminals\n  \
           ProxyCommand {program} ssh-proxy --terminals\n  \
           HostKeyAlias aidaemon-terminals-{short}\n  \
           RequestTTY yes\n"
    )
}

/// `ssh-config [NAME]`: print the `~/.ssh/config` block for the daemon this
/// computer is paired with (`NAME` defaults to `aidaemon`), with this
/// program as the `ProxyCommand`.
pub fn run_config(args: &[String]) -> anyhow::Result<()> {
    let name = args.first().map(String::as_str).unwrap_or("aidaemon");
    anyhow::ensure!(
        !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')),
        "the host name may hold letters, digits, '-', '_' and '.' only"
    );
    let (device, _) = paired()?;
    let daemon =
        RemoteUrl::parse(&device.gateway).context("the paired daemon's address is damaged")?;
    let program = std::env::current_exe()
        .context("could not find this program's path")?
        .display()
        .to_string();
    print!("{}", config_block(name, &program, &daemon.id.to_string()));
    eprintln!(
        "\nAdd this to ~/.ssh/config. On the other computer, turn SSH on in config.toml:\n\n  \
         [client_gateway.remote.ssh]\n  system = true      # through to its sshd (Remote Login on macOS)\n  \
         terminals = true   # its terminals, no sshd needed\n\n\
         and restart the daemon. In a terminal, ~. leaves it running; exit ends it."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_config_block_names_both_hosts_and_quotes_a_spaced_path() {
        let block = config_block(
            "home",
            "/Applications/AIDaemon.app/Contents/MacOS/aidaemon app",
            "0123456789abcdef0123",
        );
        assert!(block.contains("Host home\n"));
        assert!(block.contains("Host home-terminals\n"));
        assert!(block.contains(
            "ProxyCommand \"/Applications/AIDaemon.app/Contents/MacOS/aidaemon app\" ssh-proxy\n"
        ));
        assert!(block.contains("ssh-proxy --terminals\n"));
        assert!(block.contains("HostKeyAlias aidaemon-terminals-0123456789abcdef\n"));
        let plain = config_block("home", "/usr/local/bin/aidaemon", "ab");
        assert!(plain.contains("ProxyCommand /usr/local/bin/aidaemon ssh-proxy\n"));
    }
}
