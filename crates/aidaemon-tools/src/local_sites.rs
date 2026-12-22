//! Sites on this computer that the owner's own work brought up.
//!
//! Opening a site on this computer in the browser asks the owner first: a
//! page there can be anything that listens on loopback. A site the current
//! work set up itself (a dev server it started, a `ddev` project it created)
//! or one the owner's request names is part of what was asked, so it needs
//! no card. The runtime notes such sites here, keyed by the session whose
//! approvals cover the work (the chat, shared by its sub-agents), from
//! typed sources only: the owner's own request, the output of a tool call
//! the run made whose output is typed as trusted (local, not content from
//! outside), and the output of a call that set something up on this
//! computer within the run's authority ([`set_up_locally`]): what a run
//! created within its scope is in its scope, whatever program it used. A
//! site served from inside the run's own write scope is in its scope too,
//! whoever set it up and whenever ([`served_within`]): a command that ran
//! in a folder the run may change reports the sites that folder serves (a
//! project's own `status` or `describe` output), so the site's project
//! folder, not whether this run's set-up command printed it, decides. A
//! call that only read elsewhere (a page, a file, a status query outside
//! the run's scope) adds nothing. Each
//! site is kept by the key the browser approves sites under
//! ([`crate::web::local_site_key`]), so only names that resolve to this
//! computer alone are ever noted; any other host stays gated.
//!
//! Each noted site keeps where it came from ([`SiteProvenance`]): a site
//! the work brought up itself ([`note_work_owned`], or one a folder the
//! request owns serves) is the work's own, and a tool may act on it as on
//! its own files ([`is_work_owned`]); a site the owner's request or a
//! trusted output only named ([`note`]) may be opened, but acting on it is
//! still the owner's call. The daemon's own listeners ([`note_daemon_ports`])
//! are never the work's own, whatever printed them.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

/// How long a noted site stays covered.
const KEEP_FOR: Duration = Duration::from_secs(6 * 60 * 60);
/// How many sites one session keeps (the oldest go first).
const MAX_PER_SESSION: usize = 64;
/// How many addresses one text is searched for (each costs a lookup).
const MAX_URLS_PER_TEXT: usize = 16;

/// Where a noted site came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum SiteProvenance {
    /// The owner's own request, or a trusted output, named it: it may be
    /// opened, but it is not the work's own.
    OwnerNamed,
    /// A command the work left running answers there, from a folder that is
    /// not the work's own: it may be opened, and the clean check is told,
    /// but acting on it is the owner's call.
    RunByWork,
    /// The work brought it up itself (a call that set something up on this
    /// computer within the run's authority, or one run inside the run's own
    /// write scope, or a folder the request owns serves it).
    WorkOwned,
}

/// One noted site: when it was last noted and its strongest provenance.
#[derive(Debug, Clone, Copy)]
struct Noted {
    at: Instant,
    provenance: SiteProvenance,
}

static SITES: LazyLock<Mutex<HashMap<String, HashMap<String, Noted>>>> =
    LazyLock::new(Mutex::default);

/// The ports the daemon itself listens on (its health or dashboard server,
/// its client gateway): a site there is the daemon, never the work's own.
static DAEMON_PORTS: LazyLock<Mutex<HashSet<u16>>> = LazyLock::new(Mutex::default);

/// Record ports the daemon itself listens on (on loopback), so a local
/// site on one is never taken for the work's own ([`is_work_owned`]),
/// whatever output printed its address. Port 0 is ignored.
pub fn note_daemon_ports(ports: &[u16]) {
    let Ok(mut known) = DAEMON_PORTS.lock() else {
        return;
    };
    known.extend(ports.iter().copied().filter(|port| *port != 0));
}

/// Whether `site` (a URL, or a site key as [`crate::web::local_site_key`]
/// gives it: `host:port` for `localhost` and IP literals) is on a port the
/// daemon itself listens on ([`note_daemon_ports`]). A key without a port
/// (a dev site's own name) is judged by the URL it came from, never here.
pub fn is_daemon_listener(site: &str) -> bool {
    let port = if site.contains("://") {
        reqwest::Url::parse(site)
            .ok()
            .and_then(|url| url.port_or_known_default())
    } else {
        site.rsplit_once(':')
            .and_then(|(host, port)| (!host.is_empty()).then_some(port))
            .and_then(|port| port.parse::<u16>().ok())
    };
    port.is_some_and(|port| DAEMON_PORTS.lock().is_ok_and(|known| known.contains(&port)))
}

/// The folders each grant session's request owns ([`note_folders`]): a
/// site one of them serves, by the project's own configuration, is the
/// request's own.
static FOLDERS: LazyLock<Mutex<HashMap<String, Vec<String>>>> = LazyLock::new(Mutex::default);

/// A command the work left running ([`note_process`]).
#[derive(Debug, Clone)]
struct LeftRunning {
    at: Instant,
    /// The folder it ran in, when known.
    cwd: Option<String>,
    /// It ran inside the run's own write scope.
    in_scope: bool,
}

/// The commands each grant session's work left running, by the process group
/// each leads.
static PROCESSES: LazyLock<Mutex<HashMap<String, HashMap<u32, LeftRunning>>>> =
    LazyLock::new(Mutex::default);

/// Record a command the work in `grant_session` left running, the folder it
/// ran in and the run's `write_roots`. What listens on this computer in its
/// process group is then known as the work's, though it printed no address
/// (live 2026-12-22: a file server started to look at renders says nothing
/// when its output is not a terminal).
pub fn note_process(grant_session: &str, pid: u32, cwd: Option<&str>, write_roots: &[String]) {
    if grant_session.trim().is_empty() || pid <= 1 {
        return;
    }
    if let Ok(mut processes) = PROCESSES.lock() {
        let kept = processes.entry(grant_session.to_string()).or_default();
        kept.retain(|_, left| left.at.elapsed() < KEEP_FOR);
        kept.insert(
            pid,
            LeftRunning {
                at: Instant::now(),
                cwd: cwd.map(str::to_string),
                in_scope: cwd.is_some_and(|cwd| served_within(cwd, write_roots)),
            },
        );
    }
}

/// How the work in `grant_session` stands to the site `key` by what listens
/// there now, as the system reports it. Only a key with a port names a
/// listener. No answer from the system is `None`.
fn run_by_work(grant_session: &str, key: &str) -> Option<SiteProvenance> {
    let left: HashMap<u32, LeftRunning> = PROCESSES
        .lock()
        .ok()?
        .get(grant_session)?
        .iter()
        .filter(|(_, left)| left.at.elapsed() < KEEP_FOR)
        .map(|(pid, left)| (*pid, left.clone()))
        .collect();
    if left.is_empty() {
        return None;
    }
    let port: u16 = key.rsplit_once(':')?.1.parse().ok()?;
    let folders = FOLDERS
        .lock()
        .ok()
        .and_then(|known| known.get(grant_session).cloned())
        .unwrap_or_default();
    standing(&listening_groups(port), &left, &folders)
}

/// What the `groups` listening at a site make it: the work's own when each
/// is a command it left running in a folder it made or may change; only run
/// by it when one ran elsewhere (a program can pass on what another place
/// serves); nothing when any is not the work's.
fn standing(
    groups: &[u32],
    left: &HashMap<u32, LeftRunning>,
    folders: &[String],
) -> Option<SiteProvenance> {
    groups
        .iter()
        .map(|group| {
            left.get(group).map(|command| {
                let own = command.in_scope
                    || command
                        .cwd
                        .as_deref()
                        .is_some_and(|cwd| served_within(cwd, folders));
                if own {
                    SiteProvenance::WorkOwned
                } else {
                    SiteProvenance::RunByWork
                }
            })
        })
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .min()
}

/// The process groups listening on TCP `port`.
fn listening_groups(port: u16) -> Vec<u32> {
    // A daemon started at login may not have it on its PATH.
    let program = ["/usr/sbin/lsof", "/usr/bin/lsof"]
        .into_iter()
        .find(|path| std::path::Path::new(path).exists())
        .unwrap_or("lsof");
    let (answer, asked) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let output = std::process::Command::new(program)
            .args(["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN", "-Fg"])
            .stdin(std::process::Stdio::null())
            .output();
        let _ = answer.send(output);
    });
    match asked.recv_timeout(Duration::from_secs(3)) {
        Ok(Ok(output)) => groups_in(&String::from_utf8_lossy(&output.stdout)),
        _ => Vec::new(),
    }
}

/// The groups in lsof's field output: a `g` line for each process.
fn groups_in(fields: &str) -> Vec<u32> {
    fields
        .lines()
        .filter_map(|line| line.strip_prefix('g')?.trim().parse().ok())
        .collect()
}

/// The `http(s)://` addresses written in `text`, in order, without
/// duplicates.
fn urls_in(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    let mut rest = text;
    while let Some(at) = ["http://", "https://"]
        .iter()
        .filter_map(|scheme| rest.find(scheme))
        .min()
    {
        let tail = &rest[at..];
        let end = tail
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | '`' | '|' | '\\')
            })
            .unwrap_or(tail.len());
        let url = tail[..end].trim_end_matches(['.', ',', ';', ':', ')', ']', '}', '!', '?']);
        if !url.is_empty() && !urls.iter().any(|known| known == url) {
            urls.push(url.to_string());
            if urls.len() == MAX_URLS_PER_TEXT {
                break;
            }
        }
        rest = &tail[end.max(1)..];
    }
    urls
}

/// The site keys of the addresses in `text` that point at this computer
/// alone. Resolves names, so it blocks.
pub fn local_sites_in(text: &str) -> Vec<String> {
    sites_in(text, false)
}

/// [`local_sites_in`], leaving out addresses on the daemon's own listeners
/// when `skip_daemon` holds.
fn sites_in(text: &str, skip_daemon: bool) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    for url in urls_in(text) {
        if skip_daemon && is_daemon_listener(&url) {
            continue;
        }
        if let Some(key) = crate::web::local_site_key(&url)
            && !keys.contains(&key)
        {
            keys.push(key);
        }
    }
    keys
}

/// The effects of work that stays on this computer: writing its files and
/// starting or changing its processes.
const LOCAL_SETUP: crate::semantics::ToolMutationEffects =
    crate::semantics::ToolMutationEffects::LOCAL_SOURCE_WRITE
        .union(crate::semantics::ToolMutationEffects::LOCAL_WORKSPACE_WRITE)
        .union(crate::semantics::ToolMutationEffects::LOCAL_DERIVED_WRITE)
        .union(crate::semantics::ToolMutationEffects::PROCESS_STATE);

/// Whether a call set something up on this computer, so the local sites
/// its output names are ones the run created: it ran (it did not fail or
/// get refused; a launch still running counts, a non-zero exit after it
/// ran does too) and its typed effects are local changes only, at least
/// one of them. Any effect beyond this computer (a delivery, a remote
/// change, an unspecified one) or no effect at all: its output may carry
/// content from elsewhere, so it sets nothing up.
pub fn set_up_locally(
    status: crate::semantics::ToolOutcomeStatus,
    semantics: &crate::semantics::ToolCallSemantics,
) -> bool {
    let effects = semantics.mutation_effects;
    !status.is_failure() && !effects.is_empty() && LOCAL_SETUP.contains(effects)
}

/// Whether a call that ran in folder `cwd` ran inside one of a run's
/// `write_roots`, so the local sites its output reports are served from the
/// run's own write scope. Compared by path component, so a folder never
/// counts as inside a sibling that shares its name's start
/// (`claude-drupal-2` is not inside `claude-drupal`). A run without write
/// roots (one not confined to any) has no scope to serve sites from.
pub fn served_within(cwd: &str, write_roots: &[String]) -> bool {
    let normal = |path: &str| {
        let expanded = shellexpand::tilde(path.trim()).into_owned();
        let path = std::path::PathBuf::from(expanded);
        path.is_absolute().then(|| {
            path.components()
                .filter(|part| !matches!(part, std::path::Component::CurDir))
                .collect::<std::path::PathBuf>()
        })
    };
    let Some(cwd) = normal(cwd) else {
        return false;
    };
    if cwd
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return false;
    }
    write_roots
        .iter()
        .filter_map(|root| normal(root))
        .any(|root| root.parent().is_some() && cwd.starts_with(&root))
}

/// Note `keys` as sites the owner's request (or a trusted output) named for
/// the work in `grant_session` ([`SiteProvenance::OwnerNamed`]). A site
/// already noted as the work's own stays so.
pub fn note(grant_session: &str, keys: &[String]) {
    note_with(grant_session, keys, SiteProvenance::OwnerNamed);
}

/// Note `keys` as sites the work in `grant_session` brought up itself
/// ([`SiteProvenance::WorkOwned`]). A key on one of the daemon's own
/// listeners ([`is_daemon_listener`]) is noted as owner-named at most.
pub fn note_work_owned(grant_session: &str, keys: &[String]) {
    let (daemon, own): (Vec<String>, Vec<String>) = keys
        .iter()
        .cloned()
        .partition(|key| is_daemon_listener(key));
    note_with(grant_session, &own, SiteProvenance::WorkOwned);
    note_with(grant_session, &daemon, SiteProvenance::OwnerNamed);
}

fn note_with(grant_session: &str, keys: &[String], provenance: SiteProvenance) {
    if grant_session.trim().is_empty() || keys.is_empty() {
        return;
    }
    let Ok(mut sites) = SITES.lock() else {
        return;
    };
    let now = Instant::now();
    let session = sites.entry(grant_session.to_string()).or_default();
    session.retain(|_, noted| now.duration_since(noted.at) < KEEP_FOR);
    for key in keys {
        let noted = session.entry(key.clone()).or_insert(Noted {
            at: now,
            provenance,
        });
        noted.at = now;
        noted.provenance = noted.provenance.max(provenance);
    }
    while session.len() > MAX_PER_SESSION {
        let Some(oldest) = session
            .iter()
            .min_by_key(|(_, noted)| noted.at)
            .map(|(key, _)| key.clone())
        else {
            break;
        };
        session.remove(&oldest);
    }
}

/// Note the local sites written in `text` (the owner's request, or a
/// trusted tool output) for `grant_session`, as owner-named. Name lookups
/// run off the async workers.
pub async fn note_sites_in(grant_session: &str, text: &str) {
    note_sites_in_as(grant_session, text, SiteProvenance::OwnerNamed).await;
}

/// Note the local sites written in the output of a call that set something
/// up within the run's authority ([`set_up_locally`], [`served_within`])
/// for `grant_session`, as the work's own. Addresses on the daemon's own
/// listeners are left out.
pub async fn note_work_owned_sites_in(grant_session: &str, text: &str) {
    note_sites_in_as(grant_session, text, SiteProvenance::WorkOwned).await;
}

async fn note_sites_in_as(grant_session: &str, text: &str, provenance: SiteProvenance) {
    if grant_session.trim().is_empty() || !text.contains("http") {
        return;
    }
    let text = text.to_string();
    let skip_daemon = provenance == SiteProvenance::WorkOwned;
    let keys = tokio::task::spawn_blocking(move || sites_in(&text, skip_daemon))
        .await
        .unwrap_or_default();
    match provenance {
        SiteProvenance::WorkOwned => note_work_owned(grant_session, &keys),
        // Known from what listens now, never noted.
        SiteProvenance::RunByWork => {}
        SiteProvenance::OwnerNamed => note(grant_session, &keys),
    }
}

/// Where the local site `key` the work in `grant_session` may open came
/// from, if it may: the strongest provenance noted for it, or
/// [`SiteProvenance::WorkOwned`] when one of the folders its request owns
/// serves it ([`note_folders`], [`project_hosts`]), or a command it left
/// running answers there ([`note_process`]). The one answer every rule about
/// local sites reads: opening one, acting on one, and the clean check.
pub fn provenance(grant_session: &str, key: &str) -> Option<SiteProvenance> {
    let noted = SITES.lock().ok().and_then(|sites| {
        sites
            .get(grant_session)
            .and_then(|session| session.get(key))
            .filter(|noted| noted.at.elapsed() < KEEP_FOR)
            .map(|noted| noted.provenance)
    });
    if noted == Some(SiteProvenance::WorkOwned) {
        return noted;
    }
    if served_from_owned(grant_session, key) {
        return Some(SiteProvenance::WorkOwned);
    }
    noted.max(run_by_work(grant_session, key))
}

/// Whether the work in `grant_session` brought up or runs the local site
/// `key`, from whatever folder; never one of the daemon's own listeners.
pub fn is_run_by_work(grant_session: &str, key: &str) -> bool {
    !is_daemon_listener(key) && provenance(grant_session, key) >= Some(SiteProvenance::RunByWork)
}

/// Whether the work in `grant_session` set up the local site `key`, or the
/// owner's request named it, or one of the folders its request owns serves
/// it ([`note_folders`], [`project_hosts`]).
pub fn is_noted(grant_session: &str, key: &str) -> bool {
    provenance(grant_session, key).is_some()
}

/// Whether the local site `key` is the own work of `grant_session`: brought
/// up by it ([`note_work_owned`]) or served by a folder its request owns,
/// and not one of the daemon's own listeners. A site the owner only named
/// is not.
pub fn is_work_owned(grant_session: &str, key: &str) -> bool {
    !is_daemon_listener(key) && provenance(grant_session, key) == Some(SiteProvenance::WorkOwned)
}

/// Record the folders the request in `grant_session` owns (made by its own
/// work: [`crate::semantics::OwnedFolders`]). Whatever their projects
/// serve, now or once configured, is the request's own site; nothing else
/// is added by them.
pub fn note_folders(grant_session: &str, folders: &[String]) {
    if grant_session.trim().is_empty() || folders.is_empty() {
        return;
    }
    let Ok(mut known) = FOLDERS.lock() else {
        return;
    };
    let kept = known.entry(grant_session.to_string()).or_default();
    for folder in folders {
        if std::path::Path::new(folder.trim()).is_absolute() && !kept.contains(folder) {
            kept.push(folder.clone());
        }
    }
    let excess = kept.len().saturating_sub(MAX_PER_SESSION);
    kept.drain(..excess);
}

/// Whether one of the folders `grant_session`'s request owns serves the
/// site `key` by its project's own configuration.
fn served_from_owned(grant_session: &str, key: &str) -> bool {
    let folders = FOLDERS
        .lock()
        .ok()
        .and_then(|known| known.get(grant_session).cloned())
        .unwrap_or_default();
    !folders_serving(key, &folders).is_empty()
}

/// The folders among `folders` whose project configuration serves `host`
/// (compared without case). A folder with no project configuration serves
/// nothing.
pub fn folders_serving(host: &str, folders: &[String]) -> Vec<String> {
    let host = host.trim().trim_end_matches('.').to_lowercase();
    if host.is_empty() {
        return Vec::new();
    }
    folders
        .iter()
        .filter(|folder| project_hosts(std::path::Path::new(folder.trim())).contains(&host))
        .cloned()
        .collect()
}

/// Name, on an observation, the project folder (among `folders`) that
/// serves each site it observed, by that project's own configuration
/// ([`project_hosts`]): a check of the site is a check of what the folder
/// serves, so a step aimed at the folder and a step aimed at its site are
/// matched by what they resolve to, never by their text. A call that
/// observes nothing, or names no URL, is left as it is.
pub fn name_serving_folders(
    semantics: &mut crate::semantics::ToolCallSemantics,
    folders: &[String],
) {
    if !semantics.observes_state() || folders.is_empty() {
        return;
    }
    let hosts: Vec<String> = semantics
        .target_hints
        .iter()
        .filter(|hint| hint.kind == crate::semantics::ToolTargetHintKind::Url)
        .filter_map(|hint| reqwest::Url::parse(&hint.value).ok())
        .filter_map(|url| url.host_str().map(str::to_string))
        .collect();
    for host in hosts {
        for folder in folders_serving(&host, folders) {
            let named = semantics.target_hints.iter().any(|hint| {
                hint.kind == crate::semantics::ToolTargetHintKind::Path && hint.value == folder
            });
            if !named {
                *semantics = std::mem::take(semantics)
                    .with_target_hint(crate::semantics::ToolTargetHintKind::Path, folder);
            }
        }
    }
}

/// The host names a local project folder serves, read from the project's
/// own configuration: a `ddev` project's `.ddev/config.yaml` (and its
/// `config.*.yaml` overrides, applied in name order as `ddev` does) gives
/// its `name` (the folder's name when unset), `project_tld` (else the
/// global configuration's, else `ddev`'s default), `additional_hostnames`
/// (each under that domain) and `additional_fqdns`. Lowercase, without
/// duplicates; empty when the folder holds no such project.
pub fn project_hosts(folder: &std::path::Path) -> Vec<String> {
    const DDEV_DEFAULT_TLD: &str = "ddev.site";
    let config_dir = folder.join(".ddev");
    let Ok(base) = std::fs::read_to_string(config_dir.join("config.yaml")) else {
        return Vec::new();
    };
    let mut overrides: Vec<std::path::PathBuf> = std::fs::read_dir(&config_dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            name.starts_with("config.")
                                && name.ends_with(".yaml")
                                && name != "config.yaml"
                        })
                })
                .collect()
        })
        .unwrap_or_default();
    overrides.sort();
    let mut config = TopLevel::default();
    config.apply(&base);
    for path in overrides {
        if let Ok(text) = std::fs::read_to_string(path) {
            config.apply(&text);
        }
    }
    let name = config
        .scalar("name")
        .or_else(|| {
            folder
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        })
        .unwrap_or_default();
    let tld = config
        .scalar("project_tld")
        .or_else(|| {
            let home = dirs::home_dir()?;
            let text = std::fs::read_to_string(home.join(".ddev/global_config.yaml")).ok()?;
            let mut global = TopLevel::default();
            global.apply(&text);
            global.scalar("project_tld")
        })
        .unwrap_or_else(|| DDEV_DEFAULT_TLD.to_string());
    let tld = tld.trim_matches('.');
    let mut hosts: Vec<String> = Vec::new();
    let mut add = |host: String| {
        let host = host.trim().trim_end_matches('.').to_lowercase();
        if !host.is_empty() && !hosts.contains(&host) {
            hosts.push(host);
        }
    };
    if !name.trim().is_empty() {
        add(format!("{}.{tld}", name.trim()));
    }
    for extra in config.list("additional_hostnames") {
        add(format!("{extra}.{tld}"));
    }
    for fqdn in config.list("additional_fqdns") {
        add(fqdn);
    }
    hosts
}

/// The top-level keys of a project's YAML configuration file: scalars and
/// lists of scalars (block `- item` or flow `[a, b]`), which is all a
/// project's served names are written as. Nested mappings are skipped.
#[derive(Default)]
struct TopLevel {
    values: HashMap<String, Vec<String>>,
}

impl TopLevel {
    /// Read `text`, its keys replacing earlier ones (an override file).
    fn apply(&mut self, text: &str) {
        let mut current: Option<String> = None;
        for line in text.lines() {
            let content = strip_comment(line);
            if content.trim().is_empty() {
                continue;
            }
            let indented = content.starts_with([' ', '\t']);
            let trimmed = content.trim();
            if indented || trimmed.starts_with('-') {
                if let (Some(key), Some(item)) = (current.as_ref(), trimmed.strip_prefix('-')) {
                    let item = unquote(item.trim());
                    if !item.is_empty() {
                        self.values.entry(key.clone()).or_default().push(item);
                    }
                }
                continue;
            }
            current = None;
            let Some((key, value)) = trimmed.split_once(':') else {
                continue;
            };
            let key = key.trim().to_string();
            let value = value.trim();
            let items: Vec<String> = match value.strip_prefix('[').and_then(|v| v.strip_suffix(']'))
            {
                Some(flow) => flow
                    .split(',')
                    .map(|item| unquote(item.trim()))
                    .filter(|item| !item.is_empty())
                    .collect(),
                None if value.is_empty() => {
                    current = Some(key.clone());
                    Vec::new()
                }
                None => vec![unquote(value)],
            };
            self.values.insert(key, items);
        }
    }

    fn scalar(&self, key: &str) -> Option<String> {
        match self.values.get(key).map(Vec::as_slice) {
            Some([one]) if !one.is_empty() => Some(one.clone()),
            _ => None,
        }
    }

    fn list(&self, key: &str) -> Vec<String> {
        self.values.get(key).cloned().unwrap_or_default()
    }
}

/// A YAML line without its trailing comment (a `#` outside quotes that
/// starts the line or follows a space).
fn strip_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut previous = ' ';
    for (at, c) in line.char_indices() {
        match quote {
            Some(open) if c == open => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '#' && previous.is_whitespace() => return &line[..at],
            None => {}
        }
        previous = c;
    }
    line
}

/// A YAML scalar without its surrounding quotes.
fn unquote(value: &str) -> String {
    let value = value.trim();
    for q in ['"', '\''] {
        if let Some(inner) = value.strip_prefix(q).and_then(|v| v.strip_suffix(q)) {
            return inner.to_string();
        }
    }
    value.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run may open a local site it set up itself (its own install
    /// command printed it), never one a read, a page or a delivery named.
    #[test]
    fn only_a_call_that_set_something_up_locally_brings_its_sites() {
        use crate::semantics::{ToolCallSemantics, ToolMutationEffects, ToolOutcomeStatus};
        let changed = |effects| ToolCallSemantics::observation_and_mutation_with(effects);
        let install = changed(
            ToolMutationEffects::LOCAL_WORKSPACE_WRITE.union(ToolMutationEffects::PROCESS_STATE),
        );
        for status in [
            ToolOutcomeStatus::Succeeded,
            ToolOutcomeStatus::CompletedWithNegativeResult,
            ToolOutcomeStatus::Backgrounded,
        ] {
            assert!(set_up_locally(status, &install), "{status:?}");
        }
        for status in [
            ToolOutcomeStatus::FailedPermanent,
            ToolOutcomeStatus::FailedRetryable,
            ToolOutcomeStatus::Blocked,
        ] {
            assert!(!set_up_locally(status, &install), "{status:?}");
        }
        let succeeded = ToolOutcomeStatus::Succeeded;
        assert!(!set_up_locally(
            succeeded,
            &ToolCallSemantics::observation()
        ));
        for elsewhere in [
            ToolMutationEffects::EXTERNAL_DELIVERY,
            ToolMutationEffects::REMOTE_MUTATION,
            ToolMutationEffects::UNSPECIFIED,
            ToolMutationEffects::PROCESS_STATE.union(ToolMutationEffects::EXTERNAL_DELIVERY),
        ] {
            assert!(
                !set_up_locally(succeeded, &changed(elsewhere)),
                "{elsewhere:?}"
            );
        }
    }

    /// Live 2026-11-13: a helper scoped to `~/projects/claude-drupal` was
    /// asked to approve opening `claude-drupal.ddev.site`, which that folder
    /// serves: the site was there before the run, so no set-up command of
    /// its own printed it. A command run inside the run's write scope
    /// reports its sites; one run outside it, or in a sibling folder whose
    /// name only starts the same, does not.
    #[test]
    fn a_run_may_open_a_site_served_from_inside_its_own_scope_only() {
        let scope = vec!["/Users/someone/projects/claude-drupal".to_string()];
        assert!(served_within(
            "/Users/someone/projects/claude-drupal",
            &scope
        ));
        assert!(served_within(
            "/Users/someone/projects/claude-drupal/web",
            &scope
        ));
        assert!(served_within(
            "/Users/someone/projects/claude-drupal/./web",
            &scope
        ));
        assert!(!served_within(
            "/Users/someone/projects/claude-drupal-2",
            &scope
        ));
        assert!(!served_within(
            "/Users/someone/projects/claude-wordpress",
            &scope
        ));
        assert!(!served_within("/Users/someone/projects", &scope));
        assert!(!served_within(
            "/Users/someone/projects/claude-drupal/../claude-wordpress",
            &scope
        ));
        assert!(!served_within("relative/claude-drupal", &scope));
        // No write scope: nothing is served from it, and the root never
        // counts as a scope that holds everything.
        assert!(!served_within("/Users/someone/projects/claude-drupal", &[]));
        assert!(!served_within("/Users/someone", &["/".to_string()]));
    }

    #[test]
    fn addresses_are_read_out_of_command_output() {
        let output = "Successfully started claude-drupal-2\n\
                      Your project can be reached at https://claude-drupal-2.ddev.site \
                      and http://127.0.0.1:32770.\n(see \"https://claude-drupal-2.ddev.site\")";
        assert_eq!(
            urls_in(output),
            vec![
                "https://claude-drupal-2.ddev.site".to_string(),
                "http://127.0.0.1:32770".to_string(),
            ]
        );
    }

    #[test]
    fn only_sites_on_this_computer_are_noted() {
        let keys = local_sites_in(
            "dev server on http://localhost:5173/ and docs at https://docs.example.invalid/x \
             and http://shop.localhost:8080/admin and http://10.0.0.5/",
        );
        assert_eq!(
            keys,
            vec!["localhost:5173".to_string(), "shop.localhost".to_string()]
        );
    }

    fn ddev_project(root: &std::path::Path, folder: &str, config: &str) -> String {
        let folder = root.join(folder);
        std::fs::create_dir_all(folder.join(".ddev")).unwrap();
        std::fs::write(folder.join(".ddev/config.yaml"), config).unwrap();
        folder.display().to_string()
    }

    /// The names a project serves come from its own configuration, not
    /// from the shape of a host name.
    #[test]
    fn a_project_serves_the_names_its_configuration_gives() {
        let root = tempfile::tempdir().unwrap();
        let site = ddev_project(
            root.path(),
            "claude-company-wordpress-20261113",
            "name: claude-company-wordpress-20261113 # the project\n\
             type: wordpress\n\
             additional_hostnames:\n  - \"admin\"\n\
             additional_fqdns: [shop.example.test]\n\
             web_environment: []\n\
             hooks:\n  post-start:\n    - exec: echo hi\n",
        );
        assert_eq!(
            project_hosts(std::path::Path::new(&site)),
            vec![
                "claude-company-wordpress-20261113.ddev.site".to_string(),
                "admin.ddev.site".to_string(),
                "shop.example.test".to_string(),
            ]
        );
        // An override file changes the name; the project's own TLD wins.
        std::fs::write(
            std::path::Path::new(&site).join(".ddev/config.local.yaml"),
            "name: renamed\nproject_tld: test\nadditional_hostnames: []\n",
        )
        .unwrap();
        assert_eq!(
            project_hosts(std::path::Path::new(&site)),
            vec!["renamed.test".to_string(), "shop.example.test".to_string()]
        );
        // No project configuration: it serves nothing.
        let plain = root.path().join("plain");
        std::fs::create_dir_all(&plain).unwrap();
        assert!(project_hosts(&plain).is_empty());
    }

    /// Live 2026-11-13: a helper that created a `ddev` project in its own
    /// new folder was asked to approve opening that project's site. A site
    /// served from a folder the request owns is its own; another project's
    /// site stays gated.
    #[test]
    fn a_site_served_from_an_owned_folder_is_the_requests_own() {
        let root = tempfile::tempdir().unwrap();
        let own = ddev_project(root.path(), "own-site", "name: own-site\n");
        ddev_project(root.path(), "other-site", "name: other-site\n");
        let grant = "test:local-sites-owned";
        assert!(!is_noted(grant, "own-site.ddev.site"));
        note_folders(grant, std::slice::from_ref(&own));
        assert!(is_noted(grant, "own-site.ddev.site"));
        assert!(is_noted(grant, "OWN-SITE.ddev.site"));
        assert!(!is_noted(grant, "other-site.ddev.site"));
        assert!(!is_noted(
            "test:local-sites-elsewhere",
            "own-site.ddev.site"
        ));
    }

    /// A check of a site names the project folder that serves it, so a
    /// step aimed at that folder is matched by what the check observed.
    #[test]
    fn an_observation_of_a_site_names_the_folder_that_serves_it() {
        use crate::semantics::{ToolCallSemantics, ToolTargetHintKind};
        let root = tempfile::tempdir().unwrap();
        let site = ddev_project(root.path(), "site-a", "name: site-a\n");
        let other = ddev_project(root.path(), "site-b", "name: site-b\n");
        let folders = vec![site.clone(), other];
        let paths = |semantics: &ToolCallSemantics| -> Vec<String> {
            semantics
                .target_hints
                .iter()
                .filter(|hint| hint.kind == ToolTargetHintKind::Path)
                .map(|hint| hint.value.clone())
                .collect()
        };
        let mut check = ToolCallSemantics::observation()
            .with_target_hint(ToolTargetHintKind::Url, "https://site-a.ddev.site/");
        name_serving_folders(&mut check, &folders);
        assert_eq!(paths(&check), vec![site.clone()]);
        name_serving_folders(&mut check, &folders);
        assert_eq!(paths(&check), vec![site], "named once");
        // A change names no folder by it: only an observation checks.
        let mut change = ToolCallSemantics::mutation()
            .with_target_hint(ToolTargetHintKind::Url, "https://site-a.ddev.site/");
        name_serving_folders(&mut change, &folders);
        assert!(paths(&change).is_empty());
        // A site no folder serves names none.
        let mut elsewhere = ToolCallSemantics::observation()
            .with_target_hint(ToolTargetHintKind::Url, "https://site-c.ddev.site/");
        name_serving_folders(&mut elsewhere, &folders);
        assert!(paths(&elsewhere).is_empty());
    }

    #[tokio::test]
    async fn a_noted_site_counts_only_for_its_own_session() {
        note_sites_in(
            "test:local-sites-a",
            "Started: http://blog-synthetic.localhost/",
        )
        .await;
        assert!(is_noted("test:local-sites-a", "blog-synthetic.localhost"));
        assert!(!is_noted("test:local-sites-b", "blog-synthetic.localhost"));
        assert!(!is_noted("test:local-sites-a", "localhost:8080"));
        // Nothing is noted without a session.
        note("", &["other.localhost".to_string()]);
        assert!(!is_noted("", "other.localhost"));
    }

    /// A site the work brought up is its own; one the owner only named may
    /// be opened but is not; noting it as named later keeps it the work's.
    #[test]
    fn work_owned_and_owner_named_sites_are_kept_apart() {
        let session = "app:synthetic-provenance-1";
        note(session, &["named.localhost".to_string()]);
        note_work_owned(session, &["built.localhost".to_string()]);
        assert!(is_noted(session, "named.localhost"));
        assert!(!is_work_owned(session, "named.localhost"));
        assert_eq!(
            provenance(session, "named.localhost"),
            Some(SiteProvenance::OwnerNamed)
        );
        assert!(is_noted(session, "built.localhost"));
        assert!(is_work_owned(session, "built.localhost"));
        note(session, &["built.localhost".to_string()]);
        assert!(is_work_owned(session, "built.localhost"));
        // Named first, then brought up: the work's own.
        note_work_owned(session, &["named.localhost".to_string()]);
        assert!(is_work_owned(session, "named.localhost"));
        // Another session has neither.
        assert!(!is_noted("app:synthetic-provenance-2", "built.localhost"));
        assert!(!is_work_owned(
            "app:synthetic-provenance-2",
            "built.localhost"
        ));
    }

    /// The daemon's own listener is never the work's own, even when a set-up
    /// command printed its address.
    #[tokio::test]
    async fn the_daemons_own_listener_is_never_the_works_own() {
        note_daemon_ports(&[48_123]);
        assert!(is_daemon_listener("127.0.0.1:48123"));
        assert!(is_daemon_listener("http://localhost:48123/health"));
        assert!(!is_daemon_listener("127.0.0.1:48124"));
        assert!(!is_daemon_listener("shop.localhost"));
        let session = "app:synthetic-provenance-daemon";
        note_work_owned(
            session,
            &["127.0.0.1:48123".to_string(), "127.0.0.1:48124".to_string()],
        );
        assert!(!is_work_owned(session, "127.0.0.1:48123"));
        assert!(is_noted(session, "127.0.0.1:48123"));
        assert!(is_work_owned(session, "127.0.0.1:48124"));
        // A set-up output naming the daemon's listener adds nothing for it.
        let other = "app:synthetic-provenance-daemon-2";
        note_work_owned_sites_in(
            other,
            "dev server on http://127.0.0.1:48125/ and status at http://127.0.0.1:48123/",
        )
        .await;
        assert!(is_work_owned(other, "127.0.0.1:48125"));
        assert!(!is_noted(other, "127.0.0.1:48123"));
    }

    #[test]
    fn groups_come_from_the_group_fields_only() {
        assert_eq!(groups_in("p812\ng800\nf3\np813\ng800\nf3\n"), [800, 800]);
        assert!(groups_in("").is_empty());
    }

    #[test]
    fn a_site_is_owned_only_when_every_listener_runs_from_an_own_folder() {
        let left = |cwd: &str, in_scope| LeftRunning {
            at: Instant::now(),
            cwd: Some(cwd.to_string()),
            in_scope,
        };
        let running = HashMap::from([
            (11, left("/synthetic/made/site", false)),
            (12, left("/synthetic/elsewhere", false)),
            (13, left("/synthetic/scope", true)),
        ]);
        let folders = ["/synthetic/made".to_string()];
        let of = |groups: &[u32]| standing(groups, &running, &folders);
        assert_eq!(of(&[11]), Some(SiteProvenance::WorkOwned));
        assert_eq!(of(&[11, 11, 13]), Some(SiteProvenance::WorkOwned));
        assert_eq!(of(&[12]), Some(SiteProvenance::RunByWork));
        assert_eq!(of(&[11, 12]), Some(SiteProvenance::RunByWork));
        assert_eq!(of(&[11, 99]), None, "someone else listens there too");
        assert_eq!(of(&[]), None);
    }

    /// Needs lsof and python3: a real server that prints nothing.
    #[cfg(unix)]
    #[ignore]
    #[tokio::test]
    async fn a_silent_server_the_work_started_is_its_own() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let folder = tempfile::tempdir().unwrap();
        let cwd = folder.path().display().to_string();
        let mut command = tokio::process::Command::new("sh");
        command
            .arg("-c")
            .arg(format!(
                "python3 -m http.server {port} --bind 127.0.0.1; true"
            ))
            .current_dir(&cwd)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .process_group(0)
            .kill_on_drop(true);
        let mut child = command.spawn().unwrap();
        let pid = child.id().unwrap();
        let key = format!("127.0.0.1:{port}");
        for _ in 0..100 {
            if !listening_groups(port).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let grant = "silent-server";
        assert!(!is_noted(grant, &key), "not known yet");
        note_process(grant, pid, Some(&cwd), &[]);
        assert!(is_run_by_work(grant, &key));
        assert!(!is_work_owned(grant, &key), "not from an own folder");
        note_folders(grant, std::slice::from_ref(&cwd));
        assert!(is_work_owned(grant, &key));
        assert!(!is_noted("silent-other", &key));
        crate::process_control::terminate_process_tree(pid, &mut child, Duration::from_secs(2))
            .await;
        assert!(!is_noted(grant, &key), "it has ended");
    }
}
