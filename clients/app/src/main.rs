//! The app on this machine: a window on the desktop backend, or with
//! `--tui` the same app in this terminal.

#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

#[cfg(target_os = "linux")]
use nsh_platform_linux as platform;
#[cfg(target_os = "macos")]
use nsh_platform_macos as platform;
#[cfg(target_os = "windows")]
use nsh_platform_windows as platform;

mod terminal;

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
fn main() -> impl std::process::Termination {
    // SSH to the daemon this app is paired with, over remote access:
    // `ssh-proxy` is the ProxyCommand (stdout carries the connection, so
    // nothing else runs), `ssh-config` prints the hosts.
    let args: Vec<String> = std::env::args().collect();
    let ssh = match args.get(1).map(String::as_str) {
        Some("ssh-proxy") => Some(aidaemon_client_core::ssh::run_proxy(&args[2..])),
        Some("ssh-config") => Some(aidaemon_client_core::ssh::run_config(&args[2..])),
        _ => None,
    };
    if let Some(done) = ssh {
        std::process::exit(match done {
            Ok(()) => 0,
            Err(error) => {
                eprintln!("aidaemon: {error:#}");
                1
            }
        });
    }
    if std::env::args().skip(1).any(|arg| arg == "--tui") {
        std::process::exit(match terminal::run() {
            Ok(()) => 0,
            Err(error) => {
                eprintln!("aidaemon: {error}");
                1
            }
        });
    }
    env_logger::init();
    platform::run_app(
        platform::AppSource::Rust(platform::Root::of::<nsh_app_aidaemon::App>()),
        platform::AppOptions {
            title: "AIDaemon".to_owned(),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            app_id: "ai.aidaemon.app".to_owned(),
            size: (1180, 780),
            ..Default::default()
        },
    )
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
compile_error!(
    "Run this binary on macOS, Windows or Linux; `nsh run` / `nsh package --target ios|android` build the library for the phones."
);
