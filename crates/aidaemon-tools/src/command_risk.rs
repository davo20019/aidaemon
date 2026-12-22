use shell_words;
use std::path::Path;

pub use crate::semantics::{PermissionMode, RiskLevel};

/// Explicit credential/private-key path segments form a narrow deterministic
/// floor. Open-ended command danger is assessed semantically elsewhere.
/// Split a command string by shell operators while respecting quotes.
/// Returns `(segment, operator_after)` pairs.
pub fn split_by_operators(cmd: &str) -> Vec<(String, Option<String>)> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut chars = cmd.chars().peekable();
    let mut in_single_quote = false;
    let mut in_double_quote = false;
    let mut escape_next = false;

    while let Some(ch) = chars.next() {
        if escape_next {
            current.push(ch);
            escape_next = false;
            continue;
        }
        if ch == '\\' && !in_single_quote {
            escape_next = true;
            current.push(ch);
            continue;
        }
        if ch == '\'' && !in_double_quote {
            in_single_quote = !in_single_quote;
            current.push(ch);
            continue;
        }
        if ch == '"' && !in_single_quote {
            in_double_quote = !in_double_quote;
            current.push(ch);
            continue;
        }

        if !in_single_quote && !in_double_quote {
            if ch == '&' && chars.peek() == Some(&'&') {
                chars.next();
                segments.push((current.trim().to_string(), Some("&&".to_string())));
                current.clear();
                continue;
            }
            if ch == '|' && chars.peek() == Some(&'|') {
                chars.next();
                segments.push((current.trim().to_string(), Some("||".to_string())));
                current.clear();
                continue;
            }
            if ch == '|' && chars.peek() == Some(&'&') {
                chars.next();
                segments.push((current.trim().to_string(), Some("|&".to_string())));
                current.clear();
                continue;
            }
            if matches!(ch, '|' | ';' | '\n') {
                segments.push((current.trim().to_string(), Some(ch.to_string())));
                current.clear();
                continue;
            }
            if ch == '&'
                && !current.ends_with('>')
                && !current.ends_with('<')
                && chars.peek() != Some(&'>')
            {
                segments.push((current.trim().to_string(), Some(ch.to_string())));
                current.clear();
                continue;
            }
        }
        current.push(ch);
    }

    let final_segment = current.trim();
    if !final_segment.is_empty() {
        segments.push((final_segment.to_string(), None));
    }
    segments
}

/// One executable invocation recovered from shell syntax. `program` preserves
/// the executable token (including an absolute path); `arguments` are parsed
/// argv values. This is a syntax tree projection, not a natural-language
/// classifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellInvocation {
    pub program: String,
    pub arguments: Vec<String>,
}

const MAX_SHELL_INVOCATION_DEPTH: usize = 8;

fn heredoc_specs(line: &str) -> Vec<(String, bool)> {
    let bytes = line.as_bytes();
    let mut specs = Vec::new();
    let mut index = 0;
    let mut quote = None;
    let mut escaped = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if escaped {
            escaped = false;
            index += 1;
            continue;
        }
        if byte == b'\\' && quote != Some(b'\'') {
            escaped = true;
            index += 1;
            continue;
        }
        if matches!(byte, b'\'' | b'"') {
            if quote == Some(byte) {
                quote = None;
            } else if quote.is_none() {
                quote = Some(byte);
            }
            index += 1;
            continue;
        }
        if quote.is_some()
            || byte != b'<'
            || bytes.get(index + 1) != Some(&b'<')
            || bytes.get(index + 2) == Some(&b'<')
        {
            index += 1;
            continue;
        }

        index += 2;
        let strip_tabs = bytes.get(index) == Some(&b'-');
        if strip_tabs {
            index += 1;
        }
        while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
            index += 1;
        }
        let mut delimiter = Vec::new();
        let mut delimiter_quote = None;
        while let Some(&current) = bytes.get(index) {
            if delimiter_quote.is_none()
                && (current.is_ascii_whitespace() || matches!(current, b';' | b'|' | b'&' | b'<'))
            {
                break;
            }
            if current == b'\\'
                && delimiter_quote != Some(b'\'')
                && let Some(&literal) = bytes.get(index + 1)
            {
                delimiter.push(literal);
                index += 2;
                continue;
            }
            if matches!(current, b'\'' | b'"') {
                if delimiter_quote == Some(current) {
                    delimiter_quote = None;
                    index += 1;
                    continue;
                }
                if delimiter_quote.is_none() {
                    delimiter_quote = Some(current);
                    index += 1;
                    continue;
                }
            }
            delimiter.push(current);
            index += 1;
        }
        if !delimiter.is_empty() {
            specs.push((String::from_utf8_lossy(&delimiter).into_owned(), strip_tabs));
        }
    }
    specs
}

/// Remove here-document payloads before projecting executable invocations.
/// Payload lines are data for the preceding redirection, not shell programs.
/// Keeping them in the projection fabricates executable and path identities
/// from embedded Python, JSON, or configuration content.
fn command_without_heredoc_bodies(command: &str) -> String {
    use std::collections::VecDeque;

    let mut pending = VecDeque::new();
    let mut projected = String::with_capacity(command.len());
    for line in command.split_inclusive('\n') {
        let content = line.trim_end_matches(['\r', '\n']);
        if let Some((delimiter, strip_tabs)) = pending.front() {
            let candidate = if *strip_tabs {
                content.trim_start_matches('\t')
            } else {
                content
            };
            if candidate == delimiter {
                pending.pop_front();
            }
            if line.ends_with('\n') {
                projected.push('\n');
            }
            continue;
        }

        projected.push_str(line);
        pending.extend(heredoc_specs(content));
    }
    projected
}

fn is_environment_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name.chars().enumerate().all(|(index, ch)| {
            ch == '_' || ch.is_ascii_alphanumeric() && (index > 0 || !ch.is_ascii_digit())
        })
}

fn executable_basename(program: &str) -> &str {
    Path::new(program)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(program)
}

fn command_start(tokens: &[String]) -> Option<usize> {
    let mut index = 0;
    while tokens
        .get(index)
        .is_some_and(|token| is_environment_assignment(token))
    {
        index += 1;
    }
    while tokens
        .get(index)
        .is_some_and(|token| matches!(executable_basename(token), "command" | "builtin"))
    {
        index += 1;
    }
    if tokens
        .get(index)
        .is_some_and(|token| executable_basename(token) == "env")
    {
        index += 1;
        while let Some(token) = tokens.get(index) {
            if token == "--" {
                index += 1;
                break;
            }
            if is_environment_assignment(token) {
                index += 1;
                continue;
            }
            if matches!(
                token.as_str(),
                "-u" | "--unset" | "-C" | "--chdir" | "-S" | "--split-string"
            ) {
                index = index.saturating_add(2);
                continue;
            }
            if token.starts_with('-') {
                index += 1;
                continue;
            }
            break;
        }
    }
    while tokens
        .get(index)
        .is_some_and(|token| matches!(executable_basename(token), "command" | "builtin"))
    {
        index += 1;
    }
    (index < tokens.len()).then_some(index)
}

fn shell_script_operand(arguments: &[String]) -> Option<&str> {
    arguments.iter().enumerate().find_map(|(index, argument)| {
        let command_flag = argument == "--command"
            || argument
                .strip_prefix('-')
                .filter(|flags| !flags.starts_with('-'))
                .is_some_and(|flags| flags.contains('c'));
        command_flag
            .then(|| arguments.get(index + 1).map(String::as_str))
            .flatten()
    })
}

fn collect_shell_invocations(command: &str, depth: usize, output: &mut Vec<ShellInvocation>) {
    if depth > MAX_SHELL_INVOCATION_DEPTH {
        return;
    }
    for (segment, _) in split_by_operators(&command_without_heredoc_bodies(command)) {
        if segment.is_empty() {
            continue;
        }
        let Ok(tokens) = shell_words::split(&segment) else {
            continue;
        };
        let Some(program_index) = command_start(&tokens) else {
            continue;
        };
        let invocation = ShellInvocation {
            program: tokens[program_index].clone(),
            arguments: tokens[program_index + 1..].to_vec(),
        };
        let program_name = executable_basename(&invocation.program);
        let nested_script = if matches!(program_name, "sh" | "bash" | "dash" | "ksh" | "zsh") {
            shell_script_operand(&invocation.arguments).map(str::to_string)
        } else if program_name == "trap" {
            invocation
                .arguments
                .first()
                .filter(|body| !body.starts_with('-'))
                .cloned()
        } else {
            None
        };
        if !output.contains(&invocation) {
            output.push(invocation);
        }
        if let Some(script) = nested_script {
            collect_shell_invocations(&script, depth + 1, output);
        }
    }
}

/// Parse top-level and nested `shell -c` executable invocations through one
/// shared shell-grammar boundary. Runtime dependency discovery and workload
/// classification consume this same projection so wrapper depth cannot make
/// their views drift.
pub fn structural_shell_invocations(command: &str) -> Vec<ShellInvocation> {
    let mut invocations = Vec::new();
    collect_shell_invocations(command, 0, &mut invocations);
    invocations
}

/// Return a concrete protected-path reason that semantic assessment cannot
/// downgrade. This recognizes explicit parsed path segments only; it is not a
/// general executable, subcommand, or natural-language risk classifier.
pub fn approval_floor_reason(command: &str) -> Option<String> {
    for (segment, _) in split_by_operators(command) {
        let parts = shell_words::split(&segment).ok()?;
        for arg in parts.iter().skip(1) {
            if let Some(sensitive) = aidaemon_policies::credential_path_segment(arg) {
                return Some(format!(
                    "Command explicitly accesses protected credential path segment: {sensitive}"
                ));
            }
        }
    }
    None
}

/// Why a command that changes things must ask the owner because it names a
/// persistence path ([`crate::path_class::is_persistence_path`]): a shell
/// start-up file, a launch agent, a cron entry, a git hook, the daemon's
/// own instructions. Every argument word counts (a redirection target
/// glued to `>` too), and `extra` paths (the call's declared write paths
/// and roots); relative ones resolve against `working_dir` when it is
/// absolute, and against the folder a `cd ... &&` before them moved to. A
/// command that only observes is never asked about here.
pub fn persistence_floor_reason(
    command: &str,
    working_dir: Option<&str>,
    extra: &[String],
) -> Option<String> {
    // The folders the shell may be in: one, or more after a `cd` that may
    // have failed.
    let mut folders: Vec<std::path::PathBuf> = working_dir
        .map(str::trim)
        .map(std::path::PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .into_iter()
        .collect();
    let resolve = |word: &str, folders: &[std::path::PathBuf]| -> Vec<std::path::PathBuf> {
        let word = word.trim_start_matches(['>', '<', '&', '|']).trim();
        let word = word
            .split_once('=')
            .filter(|(key, _)| key.starts_with('-'))
            .map_or(word, |(_, value)| value);
        if word.is_empty() || word.starts_with('-') {
            return Vec::new();
        }
        let path = std::path::PathBuf::from(shellexpand::tilde(word).into_owned());
        if path.is_absolute() {
            vec![path]
        } else {
            folders.iter().map(|folder| folder.join(&path)).collect()
        }
    };
    // A redirection glued to a word (`x>>~/.bashrc`) targets what follows it.
    let names = |word: &str, folders: &[std::path::PathBuf]| {
        [word, word.rsplit(['>', '<']).next().unwrap_or(word)]
            .iter()
            .flat_map(|word| resolve(word, folders))
            .any(|path| crate::path_class::is_persistence_path(&path, &[]))
    };
    if let Some(path) = extra.iter().find(|path| names(path, &folders)) {
        return Some(format!(
            "Writes {path}, which runs or is loaded automatically later (persists beyond the task)."
        ));
    }
    if crate::command_effects::command_effects(command).observation_only {
        return None;
    }
    // The folders to go back to where a `cd`'s success is no longer certain.
    let mut left: Vec<std::path::PathBuf> = Vec::new();
    let mut before: Option<Option<String>> = None;
    let segments = split_by_operators(command);
    let piped_on = |after: &Option<String>| matches!(after.as_deref(), Some("|" | "|&"));
    let mut pipeline_observes = false;
    for (index, (segment, after)) in segments.iter().enumerate() {
        let piped = before.as_ref().is_some_and(piped_on);
        if !piped {
            let end = segments[index..]
                .iter()
                .position(|(_, after)| !piped_on(after))
                .map_or(segments.len(), |length| index + length + 1);
            let pipeline: Vec<&str> = segments[index..end]
                .iter()
                .map(|(segment, _)| segment.as_str())
                .collect();
            pipeline_observes =
                crate::command_effects::command_effects(&pipeline.join(" | ")).observation_only;
        }
        let chained = after.as_deref() == Some("&&");
        before = Some(after.clone());
        let parts = shell_words::split(segment).unwrap_or_default();
        // A pipeline that only reads changes nothing in the folder it runs
        // in; a persistence path it spells out may still feed what follows.
        let reads_here = pipeline_observes && parts.first().is_none_or(|program| program != "cd");
        let here: &[std::path::PathBuf] = if reads_here { &[] } else { &folders };
        let found = parts
            .iter()
            .enumerate()
            .skip(1)
            .find(|(index, word)| !is_sed_line_print(&parts, *index) && names(word, here));
        if let Some((_, word)) = found {
            return Some(format!(
                "Command names {word}, which runs or is loaded automatically later (persists beyond the task)."
            ));
        }
        // `cd <folder> &&`: what follows runs there. In a pipe `cd` moves
        // only its own subshell, and an expansion is not a known folder.
        if let [cd, folder] = parts.as_slice()
            && cd == "cd"
            && chained
            && !piped
            && !folder.starts_with('-')
            && !folder.contains(['$', '`', '*', '?', '['])
        {
            let moved = resolve(folder, &folders);
            if !moved.is_empty() {
                left.extend(std::mem::replace(&mut folders, moved));
            }
        }
        if !chained {
            folders.append(&mut left);
        }
    }
    None
}

/// Whether word `index` of a `sed` call is a script that only prints lines
/// by number (`320,360p`, `10p`, `5,$p`), not a file.
fn is_sed_line_print(parts: &[String], index: usize) -> bool {
    let number = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    parts.first().is_some_and(|program| program == "sed")
        && parts[index]
            .strip_suffix('p')
            .is_some_and(|lines| match lines.split_once(',') {
                Some((from, to)) => number(from) && (number(to) || to == "$"),
                None => number(lines),
            })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_naming_a_persistence_path_asks() {
        for command in [
            "echo 'export X=1' >> ~/.zshrc",
            "echo x>>~/.bashrc",
            "cp agent.plist ~/Library/LaunchAgents/",
            "tee /srv/app/.git/hooks/pre-commit < hook",
            "ln -sf /tmp/x ~/.aidaemon/AGENTS.md",
        ] {
            assert!(
                persistence_floor_reason(command, None, &[]).is_some(),
                "{command}"
            );
        }
        assert!(
            persistence_floor_reason("cp hook .git/hooks/pre-push", Some("/srv/app"), &[])
                .is_some()
        );
        assert!(
            persistence_floor_reason(
                "make install",
                None,
                &["/home/synthetic/.config/systemd/user".to_string()]
            )
            .is_some()
        );
        for command in ["cat ~/.zshrc", "cargo build", "cp a b", "echo hi > out.txt"] {
            assert!(
                persistence_floor_reason(command, Some("/srv/app"), &[]).is_none(),
                "{command}"
            );
        }
    }

    /// A relative word is a file where the command runs, which a `cd` before
    /// it may have moved; a line range is no file.
    #[test]
    fn a_persistence_folder_covers_only_what_runs_in_it() {
        let agents = Some("/Users/synthetic/Library/LaunchAgents");
        let asks = |command: &str| persistence_floor_reason(command, agents, &[]).is_some();
        for command in [
            "cd /srv/app && sed -n '320,360p' src/lib.rs; echo '--'; grep -rn 'fn x' a | head -40",
            "cd /srv/app && python3 build.py",
            "sed -n '320,360p' /srv/app/src/lib.rs",
        ] {
            assert!(!asks(command), "{command}");
        }
        for command in [
            "cp /tmp/a.plist agent.plist",
            "cd /srv/app; cp a.plist b.plist",
            "cd /srv/app && true; cp a.plist b.plist",
            "cd /srv/app || cp a.plist b.plist",
            "cd /srv/app | cp a.plist b.plist",
            "true | cd /srv/app && cp a.plist b.plist",
            "cd \"$X\" && cp a.plist b.plist",
            "sed -i 's/a/b/' agent.plist",
            "grep -l x a.plist | xargs rm",
            "cat a.plist > b.plist",
        ] {
            assert!(asks(command), "{command}");
        }
        assert!(
            persistence_floor_reason(
                "cd ~/Library/LaunchAgents && cp /tmp/a a.plist",
                Some("/srv/app"),
                &[]
            )
            .is_some()
        );
        assert!(
            persistence_floor_reason("cd .git && cp /tmp/a hooks/pre-push", Some("/srv/app"), &[])
                .is_some()
        );
    }

    #[test]
    fn operator_split_respects_quotes() {
        assert_eq!(split_by_operators("echo 'a | b' && cargo test").len(), 2);
        assert_eq!(split_by_operators("grep 'x; y' file").len(), 1);
    }

    #[test]
    fn nested_shell_invocations_are_parsed_from_combined_command_flags() {
        let invocations = structural_shell_invocations(
            "/bin/sh -lc 'trap '\"'\"'rm -rf -- \"$root\"'\"'\"' EXIT; /opt/homebrew/bin/python3 -m venv \"$root/.venv\"'",
        );
        assert!(invocations.iter().any(|invocation| {
            invocation.program == "/bin/sh"
                && invocation.arguments.first().is_some_and(|arg| arg == "-lc")
        }));
        assert!(invocations.iter().any(|invocation| {
            invocation.program == "/opt/homebrew/bin/python3"
                && invocation
                    .arguments
                    .starts_with(&["-m".to_string(), "venv".to_string()])
        }));
    }

    #[test]
    fn environment_wrappers_preserve_the_executed_program_identity() {
        let invocations = structural_shell_invocations(
            "MODE=test /usr/bin/env -u TOKEN PATH=/usr/bin command /usr/bin/false",
        );
        assert_eq!(
            invocations,
            [ShellInvocation {
                program: "/usr/bin/false".to_string(),
                arguments: Vec::new(),
            }]
        );
    }

    #[test]
    fn projection_preserves_redirections_and_pipe_stderr_operators() {
        assert_eq!(
            split_by_operators("first 2>&1 & second &>output |& third"),
            [
                ("first 2>&1".to_string(), Some("&".to_string())),
                ("second &>output".to_string(), Some("|&".to_string())),
                ("third".to_string(), None),
            ]
        );
    }

    #[test]
    fn heredoc_payload_is_not_projected_as_executable_source() {
        let invocations = structural_shell_invocations(
            "python3 <<'PY'\ntarget = Path(root) / 'fabricated'\narchive.write(target)\nPY\n/usr/bin/false",
        );
        assert_eq!(
            invocations,
            [
                ShellInvocation {
                    program: "python3".to_string(),
                    arguments: vec!["<<PY".to_string()],
                },
                ShellInvocation {
                    program: "/usr/bin/false".to_string(),
                    arguments: Vec::new(),
                },
            ]
        );
    }

    #[test]
    fn approval_floor_is_limited_to_explicit_sensitive_paths() {
        assert!(approval_floor_reason("cat ~/.ssh/id_ed25519").is_some());
        assert!(approval_floor_reason("source .env.local").is_some());
        assert!(approval_floor_reason("cat .env.example").is_none());
        assert!(approval_floor_reason("echo $(date)").is_none());
        assert!(approval_floor_reason("python3 script.py").is_none());
        assert!(approval_floor_reason("cat password_reset.txt").is_none());
    }
}
