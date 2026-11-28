//! Client stdin decoding and UTF-8 stream chunks.

use super::*;

#[test]
fn test_normalize_stdin_for_pty_decodes_single_enter_escape() {
    assert_eq!(normalize_stdin_for_pty("\\r"), "\r");
}

#[test]
fn test_normalize_stdin_for_pty_decodes_ansi_escape() {
    assert_eq!(normalize_stdin_for_pty("\\u001b[C"), "\u{001b}[C");
}

#[test]
fn test_normalize_stdin_for_pty_decodes_multiple_control_escapes() {
    assert_eq!(normalize_stdin_for_pty("status\\r\\t"), "status\r\t");
}

#[test]
fn test_normalize_stdin_for_pty_decodes_trailing_submit_escape() {
    assert_eq!(normalize_stdin_for_pty("npm test\\r"), "npm test\r");
}

#[test]
fn test_normalize_stdin_for_pty_preserves_non_control_backslashes() {
    assert_eq!(normalize_stdin_for_pty("echo \\q"), "echo \\q");
    assert_eq!(normalize_stdin_for_pty("C:\\temp\\logs"), "C:\\temp\\logs");
}

#[test]
fn test_normalize_stdin_for_pty_preserves_non_ascii_hex_escapes() {
    assert_eq!(normalize_stdin_for_pty("\\x80"), "\\x80");
}
