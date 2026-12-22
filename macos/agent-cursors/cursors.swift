// A pointer for each agent using this Mac, drawn over everything and never
// in the way: clicks and keys pass through it, and the owner's own pointer
// stays where it is. The daemon writes one line of JSON per move:
//   {"id":"…","name":"Helper 1","x":10,"y":20,"press":true}
// in global points from the top left. It ends when the daemon closes the pipe.
import Cocoa

struct Move: Decodable { let id: String, name: String, x: Double, y: Double, press: Bool }

let colors: [NSColor] = [
    .init(red: 0.05, green: 0.65, blue: 0.58, alpha: 1), .init(red: 0.93, green: 0.35, blue: 0.25, alpha: 1),
    .init(red: 0.35, green: 0.42, blue: 0.95, alpha: 1), .init(red: 0.85, green: 0.55, blue: 0.05, alpha: 1),
    .init(red: 0.72, green: 0.30, blue: 0.80, alpha: 1), .init(red: 0.20, green: 0.60, blue: 0.25, alpha: 1),
]

final class Pointer: NSView {
    let name: String, color: NSColor
    var ring: CGFloat = 0 { didSet { needsDisplay = true } }
    init(name: String, color: NSColor, frame: NSRect) {
        (self.name, self.color) = (name, color)
        super.init(frame: frame)
    }
    required init?(coder: NSCoder) { nil }
    override var isFlipped: Bool { true }
    /// The arrow's tip, in this view.
    static let tip = NSPoint(x: 22, y: 22)
    override func draw(_ dirty: NSRect) {
        let t = Pointer.tip
        if ring > 0 {
            let r = 4 + 16 * ring, o = NSBezierPath(ovalIn: NSRect(x: t.x - r, y: t.y - r, width: 2 * r, height: 2 * r))
            o.lineWidth = 2.5
            color.withAlphaComponent(1 - ring).setStroke()
            o.stroke()
        }
        let arrow = NSBezierPath()
        arrow.move(to: t)
        for (x, y) in [(0.0, 19.0), (5.2, 14.4), (12.6, 13.6)] { arrow.line(to: NSPoint(x: t.x + x, y: t.y + y)) }
        arrow.close()
        arrow.lineJoinStyle = .round
        arrow.lineWidth = 3
        NSColor.white.setStroke()
        arrow.stroke()
        color.setFill()
        arrow.fill()
        let text = NSAttributedString(string: name, attributes: [
            .font: NSFont.systemFont(ofSize: 11, weight: .semibold), .foregroundColor: NSColor.white,
        ])
        let size = text.size()
        let tag = NSRect(x: t.x + 12, y: t.y + 18, width: size.width + 14, height: size.height + 6)
        NSBezierPath(roundedRect: tag, xRadius: tag.height / 2, yRadius: tag.height / 2).fill()
        text.draw(at: NSPoint(x: tag.minX + 7, y: tag.minY + 3))
    }
}

final class Agent {
    let window: NSWindow, pointer: Pointer
    var from = NSPoint.zero, to = NSPoint.zero, began = 0.0, pressed = 0.0, seen = 0.0, press = false, placed = false
    init(name: String, color: NSColor) {
        let frame = NSRect(x: 0, y: 0, width: 220, height: 70)
        pointer = Pointer(name: name, color: color, frame: frame)
        window = NSWindow(contentRect: frame, styleMask: .borderless, backing: .buffered, defer: false)
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.level = .statusBar
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        window.contentView = pointer
    }
}

let travel = 0.28, ripple = 0.45, linger = 6.0, fade = 0.6

final class Board {
    var agents: [String: Agent] = [:], made = 0, timer: Timer?
    var now: Double { ProcessInfo.processInfo.systemUptime }

    func take(_ move: Move) {
        let agent = agents[move.id] ?? {
            let agent = Agent(name: move.name, color: colors[made % colors.count])
            made += 1
            agents[move.id] = agent
            return agent
        }()
        // The first screen's top left is where global points start.
        let top = NSScreen.screens.first?.frame.maxY ?? 0
        let to = NSPoint(x: move.x, y: top - move.y)
        agent.from = agent.placed ? place(agent) : NSPoint(x: to.x + 60, y: to.y - 60)
        (agent.to, agent.began, agent.seen, agent.press, agent.placed) = (to, now, now, move.press, true)
        agent.window.alphaValue = 1
        agent.window.orderFrontRegardless()
        if timer == nil {
            timer = Timer.scheduledTimer(withTimeInterval: 1 / 60, repeats: true) { [weak self] _ in self?.tick() }
        }
        tick()
    }

    func place(_ agent: Agent) -> NSPoint {
        let part = min(1, (now - agent.began) / travel), eased = 1 - pow(1 - part, 3)
        return NSPoint(x: agent.from.x + (agent.to.x - agent.from.x) * eased, y: agent.from.y + (agent.to.y - agent.from.y) * eased)
    }

    func tick() {
        for (id, agent) in agents {
            let at = place(agent), height = agent.window.frame.height
            agent.window.setFrameOrigin(NSPoint(x: at.x - Pointer.tip.x, y: at.y - height + Pointer.tip.y))
            let since = now - agent.began - travel
            agent.pointer.ring = agent.press && since > 0 && since < ripple ? since / ripple : 0
            let idle = now - agent.seen - linger
            if idle > 0 { agent.window.alphaValue = max(0, 1 - idle / fade) }
            if idle > fade {
                agent.window.orderOut(nil)
                agent.placed = false
                if idle > 600 { agents[id] = nil }
            }
        }
        if agents.values.allSatisfy({ !$0.placed }) {
            timer?.invalidate()
            timer = nil
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let board = Board()
Thread.detachNewThread {
    while let line = readLine() {
        guard let move = try? JSONDecoder().decode(Move.self, from: Data(line.utf8)) else { continue }
        DispatchQueue.main.async { board.take(move) }
    }
    exit(0)
}
app.run()
