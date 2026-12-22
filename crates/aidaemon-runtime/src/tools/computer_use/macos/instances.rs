//! Which of several running copies of one app is the owner's. A browser runs
//! once per profile, and automation tools (this daemon's own among them) run
//! copies with the same name and bundle id as the one the owner signed in to.

/// Flags a Chromium browser gets from a program that drives it.
const DRIVEN: [&str; 3] = [
    "--enable-automation",
    "--remote-debugging-pipe",
    "--remote-debugging-port",
];
/// Started in the background, with no window to use.
const WINDOWLESS: &str = "--no-startup-window";

/// Lower is likelier the owner's. Reads exact command-line flags.
fn rank(arguments: &[String]) -> u8 {
    let has = |flag: &str| {
        arguments
            .iter()
            .any(|argument| argument.split('=').next() == Some(flag))
    };
    if DRIVEN.into_iter().any(has) {
        2
    } else {
        u8::from(has(WINDOWLESS))
    }
}

/// [`rank`] of a running process; 0 when its arguments cannot be read.
pub(super) fn rank_of(pid: i32) -> u8 {
    arguments(pid).map_or(0, |arguments| rank(&arguments))
}

fn arguments(pid: i32) -> Option<Vec<String>> {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut size = 0usize;
    // SAFETY: `mib` has the three entries it is said to have. The first call
    // only asks for the size; the second writes at most `size` bytes to a
    // buffer of that size and says how many it wrote.
    let read = |buffer: *mut libc::c_void, size: &mut usize, mib: &mut [i32; 3]| unsafe {
        libc::sysctl(mib.as_mut_ptr(), 3, buffer, size, std::ptr::null_mut(), 0) == 0
    };
    if !read(std::ptr::null_mut(), &mut size, &mut mib) {
        return None;
    }
    let mut bytes = vec![0u8; size];
    if !read(bytes.as_mut_ptr().cast(), &mut size, &mut mib) {
        return None;
    }
    bytes.truncate(size);
    parse(&bytes)
}

/// The kernel's layout: the count, the program's path, zeros, the arguments
/// and then the environment, each ended by a zero.
fn parse(bytes: &[u8]) -> Option<Vec<String>> {
    let (count, rest) = bytes.split_first_chunk::<4>()?;
    let count = usize::try_from(i32::from_ne_bytes(*count)).ok()?;
    let path = rest.iter().position(|byte| *byte == 0)?;
    let first = rest[path..].iter().position(|byte| *byte != 0)?;
    let arguments = rest[path + first..].split(|byte| *byte == 0).take(count);
    Some(
        arguments
            .map(|argument| String::from_utf8_lossy(argument).into_owned())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_owners_browser_comes_before_driven_and_windowless_ones() {
        let rank = |flags: &[&str]| rank(&flags.iter().map(|f| f.to_string()).collect::<Vec<_>>());
        assert_eq!(rank(&["Browser", "--restart"]), 0);
        assert_eq!(rank(&["Browser", "--no-startup-window"]), 1);
        assert_eq!(rank(&["Browser", "--remote-debugging-port=0"]), 2);
        assert_eq!(
            rank(&["Browser", "--no-startup-window", "--enable-automation"]),
            2
        );
    }

    #[test]
    fn arguments_are_read_without_the_environment() {
        let mut bytes = 2i32.to_ne_bytes().to_vec();
        bytes.extend(b"/bin/x\0\0\0x\0--flag\0SECRET=1\0");
        assert_eq!(parse(&bytes).unwrap(), ["x", "--flag"]);
        let own = arguments(std::process::id() as i32).unwrap();
        assert_eq!(own.len(), std::env::args().count());
    }
}
