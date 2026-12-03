//! Processes a delegated CLI agent left running after its run ended.
//!
//! The daemon never sees the commands a CLI agent (Claude Code, Codex,
//! Gemini CLI, ...) runs, so it cannot judge them before they run; it checks
//! afterwards instead. The agent starts with the run's id in its environment
//! ([`RUN_TAG_VAR`]). Every descendant that keeps its environment carries it:
//! `&`, `disown`, `nohup`, `setsid`, a double fork, and a tmux or screen
//! server the run itself started (with the shells in it). After the run
//! ends, [`find_left_running`] lists the live processes of the daemon's own
//! user that carry the tag, are still in the agent's process group, or
//! descend from either. They are reported, never stopped: a dev server the
//! agent started on purpose is often the point of the run.
//!
//! What escapes it: a process another parent started for the agent (launchd
//! through `launchctl` or `open`, a tmux or screen server that was already
//! running, a container runtime, a system service), and a process that
//! cleared its environment (`env -i`) and left the agent's process group.
//! On macOS the kernel does not show the environment of Apple platform
//! binaries (`/bin/sleep`, `/usr/bin/perl`), so one of those is found only
//! while it is in the agent's group or under a tagged process it can see.
//! Linux reads `/proc`; macOS runs `ps`; other systems have no check.
//!
//! The same tag finds a run's processes after a stop the daemon did not
//! see coming (a `SIGKILL`, a crash): the next boot reads the tag the run's
//! invocation kept and stops what still carries it
//! ([`stop_tagged_orphan`]). Only processes the scan finds carrying the tag
//! (and what descends from them) are signalled, never a stored pid or
//! process group: either may have been reused since.

#![cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]

use std::collections::{BTreeSet, HashMap};

/// The environment variable a delegated CLI agent's processes carry.
pub(crate) const RUN_TAG_VAR: &str = "AIDAEMON_CLI_RUN";

/// How many processes a report lists by name; the rest are counted.
const MAX_LISTED: usize = 10;

/// How much of a command line a report keeps.
const MAX_COMMAND_CHARS: usize = 200;

/// One process the run left running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftRunningProcess {
    pub pid: u32,
    pub command: String,
}

/// The processes a run left running: the first [`MAX_LISTED`] by pid, and
/// how many there are in all.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LeftRunning {
    pub processes: Vec<LeftRunningProcess>,
    pub total: usize,
}

impl LeftRunning {
    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    /// The section the model reads in the run's result.
    pub(crate) fn result_section(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut text = String::from(
            "## Left running\nThe agent's run has ended, but these processes it started are \
             still running. The daemon did not stop them. Tell the owner what each one is and \
             whether it should keep running (stop one with `kill <pid>`):",
        );
        for process in &self.processes {
            text.push_str(&format!("\n- pid {}: {}", process.pid, process.command));
        }
        let unlisted = self.total.saturating_sub(self.processes.len());
        if unlisted > 0 {
            text.push_str(&format!("\n- and {unlisted} more"));
        }
        Some(text)
    }

    /// The short line the owner reads with the run's end.
    pub fn owner_line(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let named: Vec<String> = self
            .processes
            .iter()
            .take(3)
            .map(|process| format!("pid {} ({})", process.pid, shorten(&process.command, 60)))
            .collect();
        let unlisted = self.total.saturating_sub(named.len());
        let more = if unlisted > 0 {
            format!(" and {unlisted} more")
        } else {
            String::new()
        };
        Some(format!(
            "Still running after the agent finished: {}{more}.",
            named.join(", ")
        ))
    }
}

/// A live process as the scan read it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ProcessRow {
    pid: u32,
    ppid: u32,
    pgid: u32,
    uid: u32,
    zombie: bool,
    tagged: bool,
    command: String,
}

/// The processes the run left: of the daemon's user, alive, carrying the
/// tag or in the agent's process `group`, and everything under them.
/// `group` is the agent's own pid; it has been waited for, so a process now
/// holding that pid is a reuse, not the agent.
fn select(rows: &[ProcessRow], group: Option<u32>, own_pid: u32, own_uid: u32) -> LeftRunning {
    report(&select_all(rows, group, own_pid, own_uid))
}

/// Every process [`select`] takes, by pid, with its command line.
fn select_all(
    rows: &[ProcessRow],
    group: Option<u32>,
    own_pid: u32,
    own_uid: u32,
) -> std::collections::BTreeMap<u32, String> {
    let candidates: Vec<&ProcessRow> = rows
        .iter()
        .filter(|row| {
            row.uid == own_uid
                && !row.zombie
                && row.pid != own_pid
                && row.pid != 0
                && Some(row.pid) != group
        })
        .collect();
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for row in &candidates {
        children.entry(row.ppid).or_default().push(row.pid);
    }
    let mut found: BTreeSet<u32> = candidates
        .iter()
        .filter(|row| row.tagged || (group.is_some_and(|g| g != 0) && Some(row.pgid) == group))
        .map(|row| row.pid)
        .collect();
    let mut pending: Vec<u32> = found.iter().copied().collect();
    while let Some(pid) = pending.pop() {
        for child in children.get(&pid).into_iter().flatten() {
            if found.insert(*child) {
                pending.push(*child);
            }
        }
    }
    let commands: HashMap<u32, &str> = candidates
        .iter()
        .map(|row| (row.pid, row.command.as_str()))
        .collect();
    found
        .into_iter()
        .map(|pid| (pid, commands.get(&pid).copied().unwrap_or("").to_string()))
        .collect()
}

/// The report of `found`: the first [`MAX_LISTED`] by pid, and the count.
fn report(found: &std::collections::BTreeMap<u32, String>) -> LeftRunning {
    LeftRunning {
        total: found.len(),
        processes: found
            .iter()
            .take(MAX_LISTED)
            .map(|(pid, command)| LeftRunningProcess {
                pid: *pid,
                command: shorten(command, MAX_COMMAND_CHARS),
            })
            .collect(),
    }
}

fn shorten(text: &str, max_chars: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut cut: String = text.chars().take(max_chars).collect();
    cut.push('…');
    cut
}

/// Split `count` whitespace-separated fields off the front of `line`; the
/// rest, trimmed, is the last element.
fn leading_fields(line: &str, count: usize) -> Option<(Vec<&str>, &str)> {
    let mut fields = Vec::with_capacity(count);
    let mut rest = line.trim_start();
    for _ in 0..count {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        if end == 0 {
            return None;
        }
        fields.push(&rest[..end]);
        rest = rest[end..].trim_start();
    }
    Some((fields, rest.trim_end()))
}

/// The pids in `ps -E -o pid=,command=` output (macOS: the environment
/// follows the command line) whose environment holds `RUN_TAG_VAR=tag`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn tagged_pids_from_ps_env(output: &str, tag: &str) -> BTreeSet<u32> {
    let wanted = format!("{RUN_TAG_VAR}={tag}");
    output
        .lines()
        .filter_map(|line| {
            let (fields, rest) = leading_fields(line, 1)?;
            let pid = fields[0].parse::<u32>().ok()?;
            rest.split_whitespace()
                .any(|token| token == wanted)
                .then_some(pid)
        })
        .collect()
}

/// Rows from `ps -o pid=,ppid=,pgid=,uid=,stat=,command=` output.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn rows_from_ps(output: &str, tagged: &BTreeSet<u32>) -> Vec<ProcessRow> {
    output
        .lines()
        .filter_map(|line| {
            let (fields, command) = leading_fields(line, 5)?;
            let pid = fields[0].parse().ok()?;
            Some(ProcessRow {
                pid,
                ppid: fields[1].parse().ok()?,
                pgid: fields[2].parse().ok()?,
                uid: fields[3].parse().ok()?,
                zombie: fields[4].starts_with('Z'),
                tagged: tagged.contains(&pid),
                command: command.to_string(),
            })
        })
        .collect()
}

/// State, parent pid and process group from `/proc/<pid>/stat`. The command
/// name sits in parentheses and may hold spaces or parentheses itself, so
/// the fields are read after the last `)`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn proc_stat_fields(stat: &str) -> Option<(char, u32, u32)> {
    let after = &stat[stat.rfind(')')? + 1..];
    let mut fields = after.split_whitespace();
    let state = fields.next()?.chars().next()?;
    let ppid = fields.next()?.parse().ok()?;
    let pgid = fields.next()?.parse().ok()?;
    Some((state, ppid, pgid))
}

/// The command name in `/proc/<pid>/stat`, for a process with no argv.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn proc_stat_name(stat: &str) -> &str {
    match (stat.find('('), stat.rfind(')')) {
        (Some(open), Some(close)) if open < close => &stat[open + 1..close],
        _ => "",
    }
}

/// Whether a NUL-separated `/proc/<pid>/environ` holds `RUN_TAG_VAR=tag`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn environ_has_tag(environ: &[u8], tag: &str) -> bool {
    let wanted = format!("{RUN_TAG_VAR}={tag}");
    environ
        .split(|byte| *byte == 0)
        .any(|entry| entry == wanted.as_bytes())
}

/// A NUL-separated `/proc/<pid>/cmdline` as one line.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cmdline_text(cmdline: &[u8]) -> String {
    cmdline
        .split(|byte| *byte == 0)
        .filter(|part| !part.is_empty())
        .map(String::from_utf8_lossy)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(unix)]
fn own_uid() -> u32 {
    // SAFETY: getuid has no preconditions and cannot fail.
    unsafe { libc::getuid() }
}

#[cfg(target_os = "macos")]
fn read_rows(tag: &str) -> Option<Vec<ProcessRow>> {
    let ps = |args: &[&str]| -> Option<String> {
        let output = std::process::Command::new("/bin/ps")
            .args(args)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
    };
    // The environment first: a process that starts between the two reads is
    // simply untagged.
    let tagged = tagged_pids_from_ps_env(&ps(&["-ax", "-ww", "-E", "-o", "pid=,command="])?, tag);
    let rows = ps(&["-ax", "-ww", "-o", "pid=,ppid=,pgid=,uid=,stat=,command="])?;
    Some(rows_from_ps(&rows, &tagged))
}

#[cfg(target_os = "linux")]
fn read_rows(tag: &str) -> Option<Vec<ProcessRow>> {
    use std::os::unix::fs::MetadataExt;
    let mut rows = Vec::new();
    for entry in std::fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let dir = entry.path();
        let Ok(metadata) = std::fs::metadata(&dir) else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(dir.join("stat")) else {
            continue;
        };
        let Some((state, ppid, pgid)) = proc_stat_fields(&stat) else {
            continue;
        };
        // Another user's environment is unreadable; it is untagged.
        let tagged = std::fs::read(dir.join("environ"))
            .map(|environ| environ_has_tag(&environ, tag))
            .unwrap_or(false);
        let command = std::fs::read(dir.join("cmdline"))
            .map(|cmdline| cmdline_text(&cmdline))
            .unwrap_or_default();
        rows.push(ProcessRow {
            pid,
            ppid,
            pgid,
            uid: metadata.uid(),
            zombie: matches!(state, 'Z' | 'X'),
            tagged,
            command: if command.is_empty() {
                format!("[{}]", proc_stat_name(&stat))
            } else {
                command
            },
        });
    }
    Some(rows)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn scan(tag: &str, group: Option<u32>) -> LeftRunning {
    match read_rows(tag) {
        Some(rows) => select(&rows, group, std::process::id(), own_uid()),
        None => LeftRunning::default(),
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn scan(_tag: &str, _group: Option<u32>) -> LeftRunning {
    LeftRunning::default()
}

/// The live processes the run tagged `tag` left behind, after its agent
/// (`group`, its pid and process group) was waited for.
pub(crate) async fn find_left_running(tag: String, group: Option<u32>) -> LeftRunning {
    tokio::task::spawn_blocking(move || scan(&tag, group))
        .await
        .unwrap_or_default()
}

/// What [`stop_tagged_orphan`] found and did about a run's processes left
/// from before the daemon's last stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrphanCleanup {
    /// No process carries the tag, or the machine booted since the run
    /// started (none of its processes can have survived that).
    Clear,
    /// These processes carried the tag (or descend from one that did);
    /// they were stopped and a scan after found none left.
    Stopped(LeftRunning),
    /// Processes carrying the tag were still alive after `SIGTERM` and
    /// `SIGKILL`.
    StillRunning(LeftRunning),
    /// This system offers no way to read another process's environment,
    /// so whether the run's processes live cannot be told.
    UnsupportedOs,
    /// The process table could not be read, so whether the run's processes
    /// live cannot be told.
    ScanFailed(String),
}

impl OrphanCleanup {
    /// Nothing of the run is known to be alive any more: starting its
    /// agent again cannot race a survivor.
    pub fn is_clear(&self) -> bool {
        matches!(self, Self::Clear | Self::Stopped(_))
    }
}

/// How long [`stop_tagged_orphan`] waits on a stopped process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrphanTimings {
    /// How long processes get to exit after `SIGTERM`.
    pub grace: std::time::Duration,
    /// How often the scan repeats while it waits.
    pub poll: std::time::Duration,
    /// How long after `SIGKILL` before the last scan.
    pub after_kill: std::time::Duration,
}

impl Default for OrphanTimings {
    fn default() -> Self {
        Self {
            grace: std::time::Duration::from_millis(1500),
            poll: std::time::Duration::from_millis(100),
            after_kill: std::time::Duration::from_millis(500),
        }
    }
}

/// A boot this long after a run's start, or longer, means the machine
/// restarted since: clocks and the second-granular store time differ a
/// little, so a boot within it proves nothing.
const REBOOT_MARGIN_SECS: i64 = 5;

/// What the orphan stop needs of the system, so its decisions can be
/// tested without touching real processes.
trait OrphanOps {
    /// The live processes of the daemon's user carrying `tag`, and their
    /// descendants, by pid.
    fn scan(&mut self, tag: &str) -> Result<std::collections::BTreeMap<u32, String>, String>;
    /// Send `SIGTERM` (or `SIGKILL` when `kill`) to `pid`.
    fn signal(&mut self, pid: u32, kill: bool);
    /// When the machine booted, in Unix seconds.
    fn boot_time(&self) -> Option<i64>;
    fn sleep(&mut self, duration: std::time::Duration);
}

/// A run's start as the store keeps it (`YYYY-MM-DD HH:MM:SS`, UTC) or as
/// RFC 3339, in Unix seconds.
fn parse_started_at(text: &str) -> Option<i64> {
    let text = text.trim();
    if let Ok(at) = chrono::NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S") {
        return Some(at.and_utc().timestamp());
    }
    chrono::DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|at| at.timestamp())
}

/// Whether the machine booted after `started_at` (beyond the margin).
fn booted_since(boot: Option<i64>, started_at: Option<&str>) -> bool {
    match (boot, started_at.and_then(parse_started_at)) {
        (Some(boot), Some(started)) => boot > started + REBOOT_MARGIN_SECS,
        _ => false,
    }
}

fn stop_orphan_with(
    ops: &mut dyn OrphanOps,
    tag: &str,
    started_at: Option<&str>,
    timings: OrphanTimings,
) -> OrphanCleanup {
    if booted_since(ops.boot_time(), started_at) {
        return OrphanCleanup::Clear;
    }
    let found = match ops.scan(tag) {
        Ok(found) => found,
        Err(error) => return OrphanCleanup::ScanFailed(error),
    };
    if found.is_empty() {
        return OrphanCleanup::Clear;
    }
    let stopped = report(&found);
    for pid in found.keys() {
        ops.signal(*pid, false);
    }
    let mut waited = std::time::Duration::ZERO;
    let mut left = found;
    while waited < timings.grace {
        ops.sleep(timings.poll);
        waited += timings.poll;
        left = match ops.scan(tag) {
            Ok(left) => left,
            Err(error) => return OrphanCleanup::ScanFailed(error),
        };
        if left.is_empty() {
            return OrphanCleanup::Stopped(stopped);
        }
    }
    // Only what a fresh scan still finds carrying the tag is killed: a pid
    // the first scan saw may have exited and been reused since.
    for pid in left.keys() {
        ops.signal(*pid, true);
    }
    ops.sleep(timings.after_kill);
    match ops.scan(tag) {
        Ok(left) if left.is_empty() => OrphanCleanup::Stopped(stopped),
        Ok(left) => OrphanCleanup::StillRunning(report(&left)),
        Err(error) => OrphanCleanup::ScanFailed(error),
    }
}

/// The real system: the process table and signals.
#[cfg(any(target_os = "macos", target_os = "linux"))]
struct SystemOps;

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl OrphanOps for SystemOps {
    fn scan(&mut self, tag: &str) -> Result<std::collections::BTreeMap<u32, String>, String> {
        let rows =
            read_rows(tag).ok_or_else(|| "the process table could not be read".to_string())?;
        // No group: a stored process group may have been reused since.
        Ok(select_all(&rows, None, std::process::id(), own_uid()))
    }

    fn signal(&mut self, pid: u32, kill: bool) {
        // Never this process, init, or a pid that does not fit a pid_t
        // (a negative one would signal a whole process group).
        let Ok(raw) = libc::pid_t::try_from(pid) else {
            return;
        };
        if raw <= 1 || pid == std::process::id() {
            return;
        }
        let signal = if kill { libc::SIGKILL } else { libc::SIGTERM };
        // SAFETY: kill has no memory preconditions; `raw` is a single
        // positive pid the scan just found carrying the run's tag.
        unsafe { libc::kill(raw, signal) };
    }

    fn boot_time(&self) -> Option<i64> {
        boot_time()
    }

    fn sleep(&mut self, duration: std::time::Duration) {
        std::thread::sleep(duration);
    }
}

/// When the machine booted, in Unix seconds: `btime` in `/proc/stat`.
#[cfg(target_os = "linux")]
fn boot_time() -> Option<i64> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    stat.lines()
        .find_map(|line| line.strip_prefix("btime "))
        .and_then(|value| value.trim().parse().ok())
}

/// When the machine booted, in Unix seconds: `kern.boottime`.
#[cfg(target_os = "macos")]
fn boot_time() -> Option<i64> {
    let mut mib = [libc::CTL_KERN, libc::KERN_BOOTTIME];
    let mut boot = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let mut size = std::mem::size_of::<libc::timeval>();
    // SAFETY: `mib` names a `struct timeval` value, `boot` is one and
    // `size` is its size; no new value is set.
    let status = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            mib.len() as libc::c_uint,
            (&mut boot as *mut libc::timeval).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && boot.tv_sec > 0).then_some(boot.tv_sec)
}

/// Stops what is left of a run whose processes carry `tag`, after a stop
/// of the daemon that run did not end with (see the module docs). A run
/// that started (`started_at_utc`, as its invocation keeps it) before the
/// machine's last boot has nothing left to stop. Otherwise every live
/// process of the daemon's user carrying the tag, and each descendant of
/// one, gets `SIGTERM`; those a scan still finds after a grace period get
/// `SIGKILL`; a last scan tells whether any is left.
pub async fn stop_tagged_orphan(tag: String, started_at_utc: Option<&str>) -> OrphanCleanup {
    stop_tagged_orphan_timed(tag, started_at_utc, OrphanTimings::default()).await
}

/// [`stop_tagged_orphan`] with its waits given.
pub async fn stop_tagged_orphan_timed(
    tag: String,
    started_at_utc: Option<&str>,
    timings: OrphanTimings,
) -> OrphanCleanup {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let started_at = started_at_utc.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            stop_orphan_with(&mut SystemOps, &tag, started_at.as_deref(), timings)
        })
        .await
        .unwrap_or_else(|error| OrphanCleanup::ScanFailed(error.to_string()))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (tag, started_at_utc, timings);
        OrphanCleanup::UnsupportedOs
    }
}

/// Whether processes carrying `tag` are alive now, by a scan alone
/// (nothing is signalled): `None` when that cannot be told.
pub async fn tagged_alive(tag: String) -> Option<LeftRunning> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        tokio::task::spawn_blocking(move || SystemOps.scan(&tag).ok().map(|found| report(&found)))
            .await
            .ok()
            .flatten()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = tag;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(pid: u32, ppid: u32, pgid: u32, tagged: bool, command: &str) -> ProcessRow {
        ProcessRow {
            pid,
            ppid,
            pgid,
            uid: 501,
            zombie: false,
            tagged,
            command: command.to_string(),
        }
    }

    #[test]
    fn macos_ps_environment_marks_only_the_exact_tag() {
        let env_output = "\
  101 node server.js --port 3000 HOME=/Users/alice AIDAEMON_CLI_RUN=run-a PATH=/usr/bin
  102 sleep 300
  103 python3 -m http.server AIDAEMON_CLI_RUN=run-ab
  104 echo AIDAEMON_CLI_RUN=run-a-not HOME=/Users/alice
   99 vim notes.md TERM=xterm AIDAEMON_CLI_RUN=run-a
";
        let tagged = tagged_pids_from_ps_env(env_output, "run-a");
        assert_eq!(tagged.into_iter().collect::<Vec<_>>(), vec![99, 101]);
    }

    #[test]
    fn macos_ps_rows_keep_spaced_commands_and_zombies() {
        let tagged: BTreeSet<u32> = [101].into_iter().collect();
        let output = "\
  101     1   100   501 S    node server.js --port 3000
  102   101   100   501 Z+   (sleep)
  103     1   103     0 Ss   /usr/sbin/cron
 garbage line
";
        let rows = rows_from_ps(output, &tagged);
        assert_eq!(rows.len(), 3);
        assert_eq!(
            rows[0],
            row(101, 1, 100, true, "node server.js --port 3000")
        );
        assert!(rows[1].zombie);
        assert_eq!(rows[2].uid, 0);
    }

    #[test]
    fn linux_proc_fields_are_read_after_the_command_name() {
        let stat = "4242 (my (odd) server) S 1 4200 4200 0 -1 4194560 152 0 0 0";
        assert_eq!(proc_stat_fields(stat), Some(('S', 1, 4200)));
        assert_eq!(proc_stat_name(stat), "my (odd) server");
        let environ = b"HOME=/home/alice\0AIDAEMON_CLI_RUN=run-a\0PATH=/usr/bin\0";
        assert!(environ_has_tag(environ, "run-a"));
        assert!(!environ_has_tag(environ, "run"));
        assert!(!environ_has_tag(b"AIDAEMON_CLI_RUN=run-ab\0", "run-a"));
        assert_eq!(
            cmdline_text(b"node\0server.js\0--port\x003000\0"),
            "node server.js --port 3000"
        );
    }

    #[test]
    fn selection_takes_tagged_grouped_and_their_descendants_of_the_owner() {
        let mut other_user = row(300, 1, 300, true, "someone else's");
        other_user.uid = 0;
        let mut zombie = row(301, 1, 200, true, "(defunct)");
        zombie.zombie = true;
        let rows = vec![
            // Detached with setsid: its own group, found by its tag.
            row(210, 1, 210, true, "node server.js"),
            // A platform binary whose environment is hidden, under it.
            row(211, 210, 210, false, "/bin/sleep 300"),
            // Left in the agent's group without a visible tag.
            row(220, 1, 200, false, "sleep 300"),
            // Holds the agent's reaped pid: a reuse.
            row(200, 1, 200, false, "unrelated"),
            // Unrelated work of the same user.
            row(400, 1, 400, false, "zsh"),
            // The daemon itself.
            row(42, 1, 42, true, "aidaemon"),
            other_user,
            zombie,
        ];
        let found = select(&rows, Some(200), 42, 501);
        assert_eq!(found.total, 3);
        let pids: Vec<u32> = found.processes.iter().map(|p| p.pid).collect();
        assert_eq!(pids, vec![210, 211, 220]);
        let line = found.owner_line().unwrap();
        assert!(line.contains("pid 210 (node server.js)"), "{line}");
        assert!(
            found
                .result_section()
                .unwrap()
                .contains("- pid 220: sleep 300")
        );
        assert!(
            select(&rows, None, 42, 501)
                .processes
                .iter()
                .all(|p| p.pid != 220)
        );
        assert!(select(&[], Some(200), 42, 501).result_section().is_none());
    }

    #[test]
    fn a_long_list_is_capped_and_counted() {
        let rows: Vec<ProcessRow> = (1000..1015)
            .map(|pid| row(pid, 1, pid, true, &"x".repeat(500)))
            .collect();
        let found = select(&rows, None, 1, 501);
        assert_eq!(found.total, 15);
        assert_eq!(found.processes.len(), MAX_LISTED);
        assert!(found.processes[0].command.chars().count() <= MAX_COMMAND_CHARS + 1);
        assert!(found.result_section().unwrap().ends_with("- and 5 more"));
        assert!(found.owner_line().unwrap().contains("and 12 more"));
    }

    /// Run by [`a_detached_tagged_process_is_found_by_its_tag`] as the
    /// process the agent leaves behind: this test binary is not an Apple
    /// platform binary, so macOS shows its environment.
    #[test]
    #[ignore = "helper process for a_detached_tagged_process_is_found_by_its_tag"]
    fn left_running_helper_waits() {
        if std::env::var_os("AIDAEMON_LEFT_RUNNING_HELPER").is_some() {
            std::thread::sleep(std::time::Duration::from_secs(120));
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn a_detached_tagged_process_is_found_by_its_tag() {
        use std::os::unix::process::CommandExt;
        let tag = uuid::Uuid::new_v4().to_string();
        let exe = std::env::current_exe().unwrap();
        // A double fork: the helper is reparented and its launcher exits,
        // as `(cmd &)` in an agent's shell would leave it.
        let status = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg("(\"$0\" --exact --ignored tools::cli_agent_left_running::tests::left_running_helper_waits >/dev/null 2>&1 &)")
            .arg(&exe)
            .env(RUN_TAG_VAR, &tag)
            .env("AIDAEMON_LEFT_RUNNING_HELPER", "1")
            .process_group(0)
            .status()
            .unwrap();
        assert!(status.success());

        let mut found = LeftRunning::default();
        for _ in 0..100 {
            // No group: the helper must be found by its environment alone.
            found = scan(&tag, None);
            if !found.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        for process in &found.processes {
            // SAFETY: kill only signals the helper this test started.
            unsafe { libc::kill(process.pid as libc::pid_t, libc::SIGKILL) };
        }
        assert_eq!(found.total, 1, "{found:?}");
        // The command is cut at a set length and CI's temp paths are long,
        // so the arguments may not show; the binary's own name comes first.
        let binary = exe.file_name().unwrap().to_string_lossy();
        assert!(found.processes[0].command.contains(&*binary), "{found:?}");
        assert!(scan(&uuid::Uuid::new_v4().to_string(), None).is_empty());
    }

    /// A process table that changes as the stop signals it: `alive` maps
    /// each pid to its command, `dies_on` says which signal ends it (`None`:
    /// never).
    struct FakeOps {
        alive: std::collections::BTreeMap<u32, String>,
        dies_on_term: BTreeSet<u32>,
        dies_on_kill: BTreeSet<u32>,
        boot: Option<i64>,
        fail_scan: bool,
        scans: usize,
        signals: Vec<(u32, bool)>,
        slept: std::time::Duration,
    }

    impl FakeOps {
        fn new(pids: &[(u32, &str)]) -> Self {
            Self {
                alive: pids
                    .iter()
                    .map(|(pid, command)| (*pid, command.to_string()))
                    .collect(),
                dies_on_term: BTreeSet::new(),
                dies_on_kill: BTreeSet::new(),
                boot: None,
                fail_scan: false,
                scans: 0,
                signals: Vec::new(),
                slept: std::time::Duration::ZERO,
            }
        }
    }

    impl OrphanOps for FakeOps {
        fn scan(&mut self, _tag: &str) -> Result<std::collections::BTreeMap<u32, String>, String> {
            self.scans += 1;
            if self.fail_scan {
                return Err("ps failed".into());
            }
            Ok(self.alive.clone())
        }
        fn signal(&mut self, pid: u32, kill: bool) {
            self.signals.push((pid, kill));
            let dies = if kill {
                self.dies_on_kill.contains(&pid) || self.dies_on_term.contains(&pid)
            } else {
                self.dies_on_term.contains(&pid)
            };
            if dies {
                self.alive.remove(&pid);
            }
        }
        fn boot_time(&self) -> Option<i64> {
            self.boot
        }
        fn sleep(&mut self, duration: std::time::Duration) {
            self.slept += duration;
        }
    }

    fn quick() -> OrphanTimings {
        OrphanTimings {
            grace: std::time::Duration::from_millis(300),
            poll: std::time::Duration::from_millis(100),
            after_kill: std::time::Duration::from_millis(50),
        }
    }

    #[test]
    fn no_tagged_process_is_clear_and_nothing_is_signalled() {
        let mut ops = FakeOps::new(&[]);
        assert_eq!(
            stop_orphan_with(&mut ops, "run-a", Some("2026-12-01 10:00:00"), quick()),
            OrphanCleanup::Clear
        );
        assert!(ops.signals.is_empty());
    }

    #[test]
    fn processes_that_exit_on_sigterm_are_stopped_without_sigkill() {
        let mut ops = FakeOps::new(&[(210, "claude --resume"), (211, "node server.js")]);
        ops.dies_on_term = [210, 211].into_iter().collect();
        let cleanup = stop_orphan_with(&mut ops, "run-a", None, quick());
        assert!(cleanup.is_clear());
        let OrphanCleanup::Stopped(stopped) = cleanup else {
            panic!("{cleanup:?}");
        };
        assert_eq!(stopped.total, 2);
        assert_eq!(ops.signals, vec![(210, false), (211, false)]);
    }

    #[test]
    fn a_survivor_of_sigterm_is_killed_and_only_it() {
        let mut ops = FakeOps::new(&[(210, "claude"), (211, "stubborn")]);
        ops.dies_on_term = [210].into_iter().collect();
        ops.dies_on_kill = [211].into_iter().collect();
        let cleanup = stop_orphan_with(&mut ops, "run-a", None, quick());
        assert!(
            matches!(&cleanup, OrphanCleanup::Stopped(s) if s.total == 2),
            "{cleanup:?}"
        );
        assert_eq!(ops.signals, vec![(210, false), (211, false), (211, true)]);
        assert!(ops.slept >= quick().grace, "it waited out the grace period");
    }

    #[test]
    fn a_process_alive_after_sigkill_is_still_running() {
        let mut ops = FakeOps::new(&[(210, "unkillable (uninterruptible sleep)")]);
        let cleanup = stop_orphan_with(&mut ops, "run-a", None, quick());
        let OrphanCleanup::StillRunning(left) = &cleanup else {
            panic!("{cleanup:?}");
        };
        assert_eq!(left.processes[0].pid, 210);
        assert!(!cleanup.is_clear());
        assert_eq!(ops.signals, vec![(210, false), (210, true)]);
    }

    #[test]
    fn a_failed_scan_cannot_prove_anything() {
        let mut ops = FakeOps::new(&[(210, "claude")]);
        ops.fail_scan = true;
        let cleanup = stop_orphan_with(&mut ops, "run-a", None, quick());
        assert_eq!(cleanup, OrphanCleanup::ScanFailed("ps failed".into()));
        assert!(!cleanup.is_clear());
        assert!(ops.signals.is_empty());
        assert!(!OrphanCleanup::UnsupportedOs.is_clear());
    }

    #[test]
    fn a_run_from_before_the_last_boot_is_clear_without_a_scan() {
        let started = "2026-12-01 10:00:00";
        let started_secs = parse_started_at(started).unwrap();
        let mut ops = FakeOps::new(&[(210, "a reused pid's process")]);
        ops.boot = Some(started_secs + 60);
        assert_eq!(
            stop_orphan_with(&mut ops, "run-a", Some(started), quick()),
            OrphanCleanup::Clear
        );
        assert_eq!(ops.scans, 0, "nothing is scanned or signalled");
        assert!(ops.signals.is_empty());

        // Booted before the run (or within the margin): the run may be
        // alive, so it is scanned and stopped.
        for boot in [started_secs - 3600, started_secs + REBOOT_MARGIN_SECS] {
            let mut ops = FakeOps::new(&[(210, "claude")]);
            ops.dies_on_term = [210].into_iter().collect();
            ops.boot = Some(boot);
            assert!(matches!(
                stop_orphan_with(&mut ops, "run-a", Some(started), quick()),
                OrphanCleanup::Stopped(_)
            ));
        }
        // An unknown boot time or start proves nothing either.
        assert!(!booted_since(None, Some(started)));
        assert!(!booted_since(Some(started_secs + 60), None));
        assert!(!booted_since(Some(started_secs + 60), Some("not a time")));
    }

    #[test]
    fn a_start_reads_as_the_store_keeps_it_or_as_rfc3339() {
        assert_eq!(parse_started_at("1970-01-01 00:01:40"), Some(100));
        assert_eq!(parse_started_at("1970-01-01T00:01:40+00:00"), Some(100));
        assert_eq!(parse_started_at("1970-01-01T01:01:40+01:00"), Some(100));
        assert_eq!(parse_started_at("yesterday"), None);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn the_machine_s_boot_time_is_read() {
        let boot = boot_time().expect("boot time");
        let now = chrono::Utc::now().timestamp();
        assert!(boot > 946_684_800 && boot <= now, "{boot}");
    }

    /// Starts this test binary as a detached helper carrying `tag`, as an
    /// agent's `(cmd &)` would leave it, and waits until a scan finds it.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn start_tagged_helper(tag: &str) -> LeftRunning {
        use std::os::unix::process::CommandExt;
        let exe = std::env::current_exe().unwrap();
        let status = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg("(\"$0\" --exact --ignored tools::cli_agent_left_running::tests::left_running_helper_waits >/dev/null 2>&1 &)")
            .arg(&exe)
            .env(RUN_TAG_VAR, tag)
            .env("AIDAEMON_LEFT_RUNNING_HELPER", "1")
            .process_group(0)
            .status()
            .unwrap();
        assert!(status.success());
        for _ in 0..100 {
            let found = scan(tag, None);
            if !found.is_empty() {
                return found;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("the tagged helper never showed up");
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn kill_all(found: &LeftRunning) {
        for process in &found.processes {
            // SAFETY: kill only signals the helper this test started.
            unsafe { libc::kill(process.pid as libc::pid_t, libc::SIGKILL) };
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[tokio::test]
    async fn a_real_tagged_orphan_is_stopped_and_an_untagged_run_is_clear() {
        let tag = uuid::Uuid::new_v4().to_string();
        let started = start_tagged_helper(&tag);
        assert_eq!(started.total, 1, "{started:?}");
        // Started now: after the last boot, so it is scanned and stopped.
        let now = chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let cleanup = stop_tagged_orphan(tag.clone(), Some(&now)).await;
        kill_all(&scan(&tag, None));
        let OrphanCleanup::Stopped(stopped) = &cleanup else {
            panic!("{cleanup:?}");
        };
        assert_eq!(stopped.processes[0].pid, started.processes[0].pid);
        assert!(scan(&tag, None).is_empty(), "nothing carries the tag now");
        assert!(tagged_alive(tag).await.is_some_and(|left| left.is_empty()));

        assert_eq!(
            stop_tagged_orphan(uuid::Uuid::new_v4().to_string(), None).await,
            OrphanCleanup::Clear
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[tokio::test]
    async fn a_run_from_before_the_boot_is_never_signalled() {
        let tag = uuid::Uuid::new_v4().to_string();
        let started = start_tagged_helper(&tag);
        // A start long before this machine's last boot: whatever carries
        // the tag now cannot be that run's, so it is left alone.
        let cleanup = stop_tagged_orphan(tag.clone(), Some("2000-01-01 00:00:00")).await;
        let still = scan(&tag, None);
        kill_all(&still);
        kill_all(&started);
        assert_eq!(cleanup, OrphanCleanup::Clear);
        assert_eq!(still.total, 1, "the helper was not signalled");
    }
}
