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
import IOKit.pwr_mgt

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

/// Every connected display and where it is.
func displays() -> [CGDirectDisplayID: CGRect] {
    var ids = [CGDirectDisplayID](repeating: 0, count: 16), n: UInt32 = 0
    guard CGGetOnlineDisplayList(16, &ids, &n) == .success else { return [:] }
    return Dictionary(ids[..<Int(n)].map { ($0, CGDisplayBounds($0)) }, uniquingKeysWith: { a, _ in a })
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

/// The brand's mascot at work: its mittens tap while the agent acts, and it
/// blinks and looks around while the agent thinks. Only a picture; nothing
/// that decides to lock depends on it.
final class Mascot: NSView {
    static let ears = path("M 18.6 21.4 C 17.2 17.6 17.4 13 19.6 10.9 C 21.2 9.4 23.8 10 24.8 11.9 C 25.6 13.3 26.7 13.8 28.2 13.7 Z M 45.4 21.4 C 46.8 17.6 46.6 13 44.4 10.9 C 42.8 9.4 40.2 10 39.2 11.9 C 38.4 13.3 37.3 13.8 35.8 13.7 Z")
    static let head = path("M 18.08 31.54 C 15.86 25.4 17.93 18.53 23.17 14.63 C 28.41 10.74 35.59 10.74 40.83 14.63 C 46.07 18.53 48.14 25.4 45.92 31.54 C 43.14 36.64 37.8 39.81 32 39.81 C 26.2 39.81 20.86 36.64 18.08 31.54 Z")
    static let headShade = path("M 14 18 Q 17 37 39 39 Q 44 42.5 49 46 Q 30 46 12 46 Z")
    static let smile = path("M 28.5 32.3 Q 32 35.2 35.5 32.3 Q 36.2 32.1 35.8 33 Q 32 36.6 28.2 33 Q 27.8 32.1 28.5 32.3 Z")
    static let cradle = path("M 7 30.5 C 7 44.31 18.19 55.5 32 55.5 C 45.81 55.5 57 44.31 57 30.5 C 57 28.68 55.52 27.2 53.7 27.2 C 51.88 27.2 50.4 28.68 50.4 30.5 C 47.97 38.64 40.49 44.22 32 44.22 C 23.51 44.22 16.03 38.64 13.6 30.5 C 13.6 28.68 12.12 27.2 10.3 27.2 C 8.48 27.2 7 28.68 7 30.5 Z")
    static let cradleShade = path("M 5 37 Q 32 62 59 37 Q 59 50 59 64 Q 32 64 5 64 Z")
    static let leftHand = path("M 19.3 41 C 19.2 38.6 21.6 38.4 22.8 39.4 C 24.2 38.6 26 39.4 26.1 41.4 Q 26.05 42.75 26 44.1 C 25.8 48.6 19.6 48.6 19.4 44.1 Z")
    static let rightHand = path("M 44.7 41 C 44.8 38.6 42.4 38.4 41.2 39.4 C 39.8 38.6 38 39.4 37.9 41.4 Q 37.95 42.75 38 44.1 C 38.2 48.6 44.4 48.6 44.6 44.1 Z")
    static let handShade = path("M 17.5 43 Q 22.7 49.5 28 43 Q 28 47 28 51 Q 22 51 17.5 51 Z M 36 43 Q 41.3 49.5 46.5 43 Q 46.5 47 46.5 51 Q 41 51 36 51 Z")
    /// Absolute M, C, Q and Z only, as the brand's mascot-dark.svg has them
    /// with its arcs made curves.
    static func path(_ d: String) -> CGPath {
        let p = CGMutablePath(), scan = Scanner(string: d)
        func at() -> CGPoint { CGPoint(x: scan.scanDouble() ?? 0, y: scan.scanDouble() ?? 0) }
        while let op = scan.scanCharacter() {
            switch op {
            case "M": p.move(to: at())
            case "C": let a = at(), b = at(); p.addCurve(to: at(), control1: a, control2: b)
            case "Q": let a = at(); p.addQuadCurve(to: at(), control: a)
            default: p.closeSubpath()
            }
        }
        return p
    }
    static func color(_ hex: Int) -> CGColor {
        CGColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: 1)
    }
    static let ivory = color(0xf3f1ea), shade = color(0xdedad0), ink = color(0x16171a)
    static let teal = color(0x45d2bf), deepTeal = color(0x32b5a4), contact = color(0x31b2a0)

    var time = 0.0
    /// 0 thinking, 1 acting; eased by the owner so that nothing jumps.
    var busy = 0.0
    override var isOpaque: Bool { false }
    override var isFlipped: Bool { true }

    override func draw(_: NSRect) {
        guard let g = NSGraphicsContext.current?.cgContext else { return }
        func fill(_ p: CGPath, _ c: CGColor) { g.addPath(p); g.setFillColor(c); g.fillPath() }
        func inside(_ clip: CGPath, _ body: () -> Void) { g.saveGState(); g.addPath(clip); g.clip(); body(); g.restoreGState() }
        func moved(_ x: Double, _ y: Double, _ body: () -> Void) { g.saveGState(); g.translateBy(x: x, y: y); body(); g.restoreGState() }
        g.scaleBy(x: bounds.width / 64, y: bounds.height / 64)
        let beat = time * 2 * .pi
        // Where it looks: down at its hands, or slowly from side to side.
        let look = (1 - busy) * 1.5 * max(-1, min(1, 1.8 * sin(beat / 5))), down = busy * 1.0 - (1 - busy) * 0.7
        moved(0, 0.5 * sin(beat / 3) + busy * 0.35 * sin(beat * 2.2)) {
            fill(Self.ears, Self.ivory); fill(Self.head, Self.ivory)
            inside(Self.head) { fill(Self.headShade, Self.shade) }
            // A blink every few seconds, now and then twice.
            let t = time.truncatingRemainder(dividingBy: 7.3)
            let shut = [2.0, 5.6, 5.95].contains { t > $0 && t < $0 + 0.14 }
            moved(look, down) {
                for x in [25.9, 38.1] {
                    fill(CGPath(ellipseIn: CGRect(x: x - 1.8, y: 26.8 - (shut ? 0.3 : 2.35), width: 3.6, height: shut ? 0.6 : 4.7), transform: nil), Self.ink)
                }
            }
            moved(look * 0.5, down * 0.5) { fill(Self.smile, Self.ink) }
        }
        fill(Self.cradle, Self.teal)
        inside(Self.cradle) { fill(Self.cradleShade, Self.deepTeal) }
        for (hand, phase) in [(Self.leftHand, 0.0), (Self.rightHand, Double.pi)] {
            // Up for half of the beat, then down on the cradle.
            let lift = busy * 3.2 * max(0, sin(beat * 2.2 + phase))
            inside(Self.cradle) { moved(0, 1.05 - lift * 0.2) { fill(hand, Self.contact) } }
            moved(0, -lift) { fill(hand, Self.ivory); inside(hand) { fill(Self.handShade, Self.shade) } }
        }
    }
}

final class Cover: NSObject, NSApplicationDelegate {
    let dryRun: Bool, agent: Int64, seconds: Double
    var watch: Watch
    var windows: [NSWindow] = [], mascots: [Mascot] = [], tap: CFMachPort?, covers: [CGDirectDisplayID: CGRect] = [:], timer: Timer?, animation: Timer?, done = false, started = 0.0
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
        whenAwake { self.cover(above) }
    }

    /// Wakes the displays, as a touched key would, and waits until they stay
    /// as they are; the Mac is still locked. A monitor may drop off as it
    /// wakes and come back: one was gone from 0.65 to 1.9 s after. The guard's
    /// yes lasts 10 s, so a display that does not settle is not waited for.
    func whenAwake(tries: Int = 45, still: Int = 0, last: [CGDirectDisplayID: CGRect]? = nil, _ then: @escaping () -> Void) {
        let now = displays(), asleep = now.keys.contains { CGDisplayIsAsleep($0) != 0 }
        // Awake from the start: nothing to wait for.
        if tries == 0 || (!asleep && (last == nil || still == 20)) { return then() }
        if last == nil {
            var id = IOPMAssertionID(0)
            IOPMAssertionDeclareUserActivity("AIDaemon uses this Mac" as CFString, kIOPMUserActiveLocal, &id)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
            self.whenAwake(tries: tries - 1, still: !asleep && now == last ? still + 1 : 0, last: now, then)
        }
    }

    func cover(_ above: AboveLockScreen) {
        covers = displays()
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
            show(on: black)
            w.setFrame(screen.frame, display: true)
            w.orderFrontRegardless()
            w.display()
            windows.append(w)
        }
        above.add(windows)
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { _ in
            // macOS also says this of a display that only woke up. Whether
            // each is covered is checked all the time, whatever it says.
            let now = displays()
            if now != self.covers && !self.done {
                self.watch.displaysChanged = true
                self.say("displays were \(self.covers.map { "\($0) \($1)" }.sorted()), now \(now.map { "\($0) \($1)" }.sorted())")
            }
            self.check()
        }
        blockLocalInput()
        listen()
        started = now
        animate()
        waitUntilCovered(tries: 40)
    }

    func show(on black: NSView) {
        let size = 320.0, middle = black.bounds.width / 2, base = black.bounds.height / 2 - 60
        let mascot = Mascot(frame: NSRect(x: middle - size / 2, y: base, width: size, height: size))
        black.addSubview(mascot); mascots.append(mascot)
        for (line, below, points, white) in [("AIDaemon is using this Mac", 36.0, 28.0, 1.0), ("Touch any key to lock it", 70.0, 18.0, 0.6)] {
            let text = NSTextField(labelWithString: line)
            text.font = .systemFont(ofSize: points, weight: .medium)
            text.textColor = NSColor(white: white, alpha: 1)
            text.sizeToFit()
            text.setFrameOrigin(NSPoint(x: middle - text.frame.width / 2, y: base - below))
            black.addSubview(text)
        }
    }

    /// Still for an owner who asked macOS for less motion.
    func animate() {
        if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { return }
        let began = now
        animation = Timer.scheduledTimer(withTimeInterval: 1.0 / 30, repeats: true) { _ in
            let busy = self.now - self.watch.acted < 2 ? 1.0 : 0.0
            for mascot in self.mascots {
                mascot.time = self.now - began
                mascot.busy += (busy - mascot.busy) * 0.12
                mascot.needsDisplay = true
            }
        }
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
