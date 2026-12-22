// The cover: hides every display while the Mac is unlocked for a task, keeps
// local input out, and locks the Mac the moment anything is not as expected.
//
// Its starter (the daemon) talks to it over stdin, one byte at a time:
//   "."  alive   "a"  a desktop action happened   "e"  the task ended
// It answers on stdout: "covered", then one "lock: <reason>" (dry run: "would
// lock: <reason>"), then "locked". Silence or a closed pipe is a reason too.
// It goes away only once the Mac is seen locked.
import AppKit
import ApplicationServices

// Idle covers the model's thinking and an owner reading a card in between.
struct Limits { var silence = 3.0, idle = 120.0 }

/// Why to lock, from what is known now; nil while all is well. Pure, so
/// `--self-test` can check it.
struct Watch {
    var limits = Limits()
    var heard: Double, acted: Double
    var closed = false, ended = false, displaysChanged = false, coverIntact = true
    var localInput = false, tapAlive = true
    func reason(now: Double) -> String? {
        if localInput { return "local input" }
        if !coverIntact { return "a display is not covered" }
        if displaysChanged { return "displays changed" }
        if !tapAlive { return "input is not blocked" }
        if closed { return "the daemon went away" }
        if now - heard > limits.silence { return "the daemon stopped answering" }
        if ended { return "the task ended" }
        if now - acted > limits.idle { return "nothing happened for a while" }
        return nil
    }
}

func screenIsLocked() -> Bool {
    (CGSessionCopyCurrentDictionary() as? [String: Any])?["CGSSessionScreenIsLocked"] as? Bool ?? false
}

/// Apple has no public call for this. Resolved at start, so a macOS without
/// it is known before anything is unlocked, never when a lock is needed.
let lockNow: (@convention(c) () -> Int32)? = {
    guard let lib = dlopen("/System/Library/PrivateFrameworks/login.framework/Versions/Current/login", RTLD_NOW),
          let call = dlsym(lib, "SACLockScreenImmediate") else { return nil }
    return unsafeBitCast(call, to: (@convention(c) () -> Int32).self)
}()

/// A space above the lock screen's for the cover's windows. The desktop's own
/// spaces go behind the lock screen and are swapped in by an unlock, and an
/// ordinary window is gone from the screen for a moment then. Apple has no
/// public call for this either.
struct AboveLockScreen {
    // The lock screen is at 300, its notifications at 400.
    static let level: Int32 = 400
    let add: ([NSWindow]) -> Void
    init?() {
        guard let lib = dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", RTLD_NOW),
              let main = dlsym(lib, "SLSMainConnectionID"), let create = dlsym(lib, "SLSSpaceCreate"),
              let setLevel = dlsym(lib, "SLSSpaceSetAbsoluteLevel"), let show = dlsym(lib, "SLSShowSpaces"),
              let move = dlsym(lib, "SLSSpaceAddWindowsAndRemoveFromSpaces") else { return nil }
        let me = unsafeBitCast(main, to: (@convention(c) () -> Int32).self)()
        let space = unsafeBitCast(create, to: (@convention(c) (Int32, Int32, Int32) -> Int32).self)(me, 1, 0)
        guard space != 0 else { return nil }
        _ = unsafeBitCast(setLevel, to: (@convention(c) (Int32, Int32, Int32) -> Int32).self)(me, space, Self.level)
        _ = unsafeBitCast(show, to: (@convention(c) (Int32, CFArray) -> Int32).self)(me, [space] as CFArray)
        add = { windows in
            _ = unsafeBitCast(move, to: (@convention(c) (Int32, Int32, CFArray, Int32) -> Int32).self)(
                me, space, windows.map(\.windowNumber) as CFArray, 7)
        }
    }
}

/// Whether a window of `pid` at or above the shielding level covers each
/// display whole, as the window server has it, not as this process meant it.
/// Every connected display counts, asleep or not: a locked Mac's are asleep
/// when the cover goes up, and none is "active" then. A window behind the
/// lock screen's does not count: an unlock would show the desktop first.
func everyDisplayCovered() -> Bool {
    var ids = [CGDirectDisplayID](repeating: 0, count: 16), n: UInt32 = 0
    guard CGGetOnlineDisplayList(16, &ids, &n) == .success, n > 0 else { return false }
    let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] ?? []
    // Front to back.
    let front = windows.prefix { $0[kCGWindowOwnerName as String] as? String != "loginwindow" }
    let mine = front.filter {
        $0[kCGWindowOwnerPID as String] as? Int32 == getpid()
            && ($0[kCGWindowLayer as String] as? Int ?? 0) >= Int(CGShieldingWindowLevel())
            && ($0[kCGWindowAlpha as String] as? Double ?? 0) == 1
    }.compactMap { ($0[kCGWindowBounds as String] as? NSDictionary).flatMap { CGRect(dictionaryRepresentation: $0) } }
    return ids[..<Int(n)].allSatisfy { id in mine.contains { $0.contains(CGDisplayBounds(id)) } }
}

/// Paints a clear window black. Under a window that macOS knows to be opaque
/// (a black background, a black layer) an app is told it cannot be seen, and
/// browsers then stop drawing their pages: the agent saw them blank. Paint
/// hides as much and does not count.
final class Black: NSView {
    var painted = false
    override var isOpaque: Bool { false }
    override func draw(_: NSRect) { NSColor.black.setFill(); bounds.fill(); painted = true }
}

final class Cover: NSObject, NSApplicationDelegate {
    let dryRun: Bool, agent: Int64, seconds: Double
    var watch: Watch
    var windows: [NSWindow] = [], tap: CFMachPort?, timer: Timer?, done = false, started = 0.0
    init(dryRun: Bool, agent: Int64, seconds: Double) {
        self.dryRun = dryRun; self.agent = agent; self.seconds = seconds
        let now = ProcessInfo.processInfo.systemUptime
        watch = Watch(heard: now, acted: now)
    }
    func say(_ line: String) { print(line); fflush(stdout) }
    func fail(_ why: String) -> Never { say("cannot cover: \(why)"); exit(3) }
    var now: Double { ProcessInfo.processInfo.systemUptime }

    func applicationDidFinishLaunching(_: Notification) {
        if lockNow == nil { fail("this macOS has no instant lock") }
        // Asked without a prompt; the daemon already holds this permission.
        if !AXIsProcessTrusted() { fail("no Accessibility permission, so local input cannot be blocked") }
        guard let above = AboveLockScreen() else { fail("this macOS has no place above the lock screen") }
        for screen in NSScreen.screens {
            let w = NSWindow(contentRect: screen.frame, styleMask: .borderless, backing: .buffered, defer: false)
            w.level = NSWindow.Level(rawValue: Int(CGShieldingWindowLevel()) + 1)
            w.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
            w.backgroundColor = .clear
            w.isOpaque = false
            let black = Black(frame: NSRect(origin: .zero, size: screen.frame.size))
            w.contentView = black
            w.animationBehavior = .none
            // The agent's own clicks go through to its app. Local ones are
            // stopped by the tap before any window sees them.
            w.ignoresMouseEvents = true
            let text = NSTextField(labelWithString: "AIDaemon is using this Mac.\nTouch any key to lock it.")
            text.font = .systemFont(ofSize: 28, weight: .medium)
            text.textColor = .white
            text.alignment = .center
            text.sizeToFit()
            text.setFrameOrigin(NSPoint(x: (screen.frame.width - text.frame.width) / 2, y: (screen.frame.height - text.frame.height) / 2))
            black.addSubview(text)
            w.setFrame(screen.frame, display: true)
            w.orderFrontRegardless()
            w.display()
            windows.append(w)
        }
        above.add(windows)
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { _ in
            self.watch.displaysChanged = true; self.check()
        }
        blockLocalInput()
        listen()
        started = now
        waitUntilCovered(tries: 40)
    }

    func waitUntilCovered(tries: Int) {
        // Painted only once on screen: until then the windows are clear.
        if everyDisplayCovered() && windows.allSatisfy({ ($0.contentView as? Black)?.painted == true }) {
            say("covered")
            timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { _ in self.check() }
        } else if tries == 0 { fail("a black window did not reach every display") } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { self.waitUntilCovered(tries: tries - 1) }
        }
    }

    func blockLocalInput() {
        let all = ~CGEventMask(0)
        let callback: CGEventTapCallBack = { _, type, event, me in
            let cover = Unmanaged<Cover>.fromOpaque(me!).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                cover.watch.tapAlive = false; cover.check(); return nil
            }
            // Hardware events carry no process. The agent's carry its own.
            let from = event.getIntegerValueField(.eventSourceUnixProcessID)
            if from != 0 && from == cover.agent { return Unmanaged.passUnretained(event) }
            if from == 0 { cover.watch.localInput = true; cover.check() }
            return nil
        }
        tap = CGEvent.tapCreate(tap: .cghidEventTap, place: .headInsertEventTap, options: .defaultTap,
                                eventsOfInterest: all, callback: callback,
                                userInfo: Unmanaged.passUnretained(self).toOpaque())
        guard let tap else { fail("macOS refused to block local input") }
        CFRunLoopAddSource(CFRunLoopGetMain(), CFMachPortCreateRunLoopSource(nil, tap, 0), .commonModes)
    }

    func listen() {
        FileHandle.standardInput.readabilityHandler = { handle in
            let bytes = handle.availableData
            DispatchQueue.main.async {
                if bytes.isEmpty { handle.readabilityHandler = nil; self.watch.closed = true }
                for byte in bytes {
                    switch UInt8(byte) {
                    case UInt8(ascii: "."): self.watch.heard = self.now
                    case UInt8(ascii: "a"): self.watch.heard = self.now; self.watch.acted = self.now
                    case UInt8(ascii: "e"): self.watch.ended = true
                    default: break
                    }
                }
                self.check()
            }
        }
    }

    func check() {
        if done { return }
        if let tap, !CGEvent.tapIsEnabled(tap: tap) { watch.tapAlive = false }
        // A password field hides keystrokes from the tap; the hardware's own
        // clock still shows them.
        let since = [CGEventType.keyDown, .leftMouseDown, .rightMouseDown, .mouseMoved, .scrollWheel, .flagsChanged]
            .map { CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) }.min() ?? 0
        if agent == 0 && since < now - started - 0.2 { watch.localInput = true }
        watch.coverIntact = windows.isEmpty || timer == nil || everyDisplayCovered()
        if seconds > 0 && now - started > seconds { watch.ended = true }
        guard let reason = watch.reason(now: now) else { return }
        done = true
        if dryRun { say("would lock: \(reason)"); exit(0) }
        say("lock: \(reason)")
        lockUntilLocked(began: now)
    }

    /// The cover stays until the Mac is seen locked, however long that takes.
    func lockUntilLocked(began: Double) {
        if screenIsLocked() { say("locked \(Int((now - began) * 1000)) ms"); exit(0) }
        _ = lockNow?()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { self.lockUntilLocked(began: began) }
    }
}

func selfTest() -> Never {
    var failed = false
    func expect(_ name: String, _ want: String?, _ change: (inout Watch) -> Void) {
        var w = Watch(heard: 100, acted: 100); change(&w)
        let got = w.reason(now: 101)
        print(got == want ? "ok   \(name)" : "FAIL \(name): \(got ?? "nil")"); failed = failed || got != want
    }
    expect("all well", nil) { _ in }
    expect("local input", "local input") { $0.localInput = true }
    expect("local input beats the end of the task", "local input") { $0.localInput = true; $0.ended = true }
    expect("uncovered display", "a display is not covered") { $0.coverIntact = false }
    expect("displays changed", "displays changed") { $0.displaysChanged = true }
    expect("input block lost", "input is not blocked") { $0.tapAlive = false }
    expect("pipe closed", "the daemon went away") { $0.closed = true }
    expect("silent daemon", "the daemon stopped answering") { $0.heard = 97 }
    expect("ended", "the task ended") { $0.ended = true }
    expect("idle task", "nothing happened for a while") { $0.acted = -20 }
    print(lockNow == nil ? "FAIL no instant lock on this macOS" : "ok   instant lock call found")
    exit(failed || lockNow == nil ? 1 : 0)
}

let args = CommandLine.arguments
func value(_ name: String) -> String? { args.firstIndex(of: name).flatMap { args.indices.contains($0 + 1) ? args[$0 + 1] : nil } }
if args.contains("--self-test") { selfTest() }
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let cover = Cover(dryRun: args.contains("--dry-run"), agent: Int64(value("--agent-pid") ?? "0") ?? 0,
                  seconds: Double(value("--seconds") ?? "0") ?? 0)
app.delegate = cover
signal(SIGTERM, SIG_IGN); signal(SIGINT, SIG_IGN); signal(SIGHUP, SIG_IGN); signal(SIGPIPE, SIG_IGN)
let stops = [SIGTERM, SIGINT, SIGHUP].map { s -> DispatchSourceSignal in
    let source = DispatchSource.makeSignalSource(signal: s, queue: .main)
    source.setEventHandler { cover.watch.closed = true; cover.check() }
    source.resume(); return source
}
app.run()
