//! How fast the app's own work is on the real engine, headless: startup,
//! a long conversation, a long sidebar, idle and streamed replies (into a
//! long conversation, and with many runs held), a tool's output, and an
//! open agent's view as it takes steps. Ignored by
//! default; `cargo test --release --test perf -- --ignored --nocapture`.

use std::time::{Duration, Instant};

use aidaemon_client_core::Update;
use aidaemon_client_protocol::ServerFrame;
use nsh_app_aidaemon::{Offline, feed, sent};
use nsh_engine::{EngineConfig, Points, Root, Size};
use nsh_testing::Headless;

fn frame(json: &str) -> Update {
    Update::Frame(serde_json::from_str::<ServerFrame>(json).expect("a frame"))
}

fn wait_sent(kind: &str) -> Result<String, String> {
    for _ in 0..250 {
        if let Some(id) = sent(kind) {
            return Ok(id);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    Err(format!("no {kind} was sent"))
}

/// CPU time this process has used, user and system.
fn cpu() -> Duration {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let tv = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

const SESSIONS: usize = match option_env!("PERF_FEW") {
    Some(_) => 10,
    None => 500,
};
const HIST: usize = match option_env!("PERF_HIST") {
    Some(_) => 6,
    None => 200,
};

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn session(i: usize) -> String {
    format!(
        r#"{{"id":"app:perf-{i}","channel":"app","title":"Synthetic conversation {i}","writable":true,"last_activity_ms":{}}}"#,
        1_000_000 - i
    )
}

fn history(n: usize) -> String {
    (0..n)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            let text = if i % 2 == 0 {
                format!("Question {i}: how does the synthetic module handle case {i}?")
            } else {
                format!(
                    "Answer {i}. It **parses** the input, checks `limit_{i}`, then:\n\n- reads the file\n- writes the result\n\n```rust\nfn case_{i}() -> u32 {{ {i} }}\n```\n\nThat covers case {i}."
                )
            };
            serde_json::json!({"id": format!("m{i}"), "role": role, "text": text, "at_ms": 1000 + i as u64})
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
#[ignore]
fn perf_report() -> Result<(), String> {
    let mut config = EngineConfig::new(Root::of::<Offline>());
    config.viewport = Size::new(Points(1280.0), Points(820.0));
    config.environment.os = nsh_core::platform::Os::MacOs;
    config.environment.idiom = nsh_core::platform::Idiom::Desktop;

    let t = Instant::now();
    let mut app = Headless::start(config).unwrap();
    app.wait_for("What can I help you with?")?;
    let startup = t.elapsed();

    // A long sidebar.
    let sessions: Vec<String> = (0..SESSIONS).map(session).collect();
    let t = Instant::now();
    feed([
        Update::Connected,
        frame(&format!(
            r#"{{"type":"ack","request_id":"r0","result":{{"type":"sessions","sessions":[{}]}}}}"#,
            sessions.join(",")
        )),
    ]);
    app.wait_for("Synthetic conversation 0")?;
    let sidebar = t.elapsed();

    // A long conversation: 200 messages of Markdown with code.
    app.press("Synthetic conversation 0 >> nth=0")?;
    let id = wait_sent("get_history")?;
    let t = Instant::now();
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"history","session_id":"app:perf-0","messages":[{}]}}}}"#,
        history(HIST)
    ))]);
    app.wait_for(&format!("That covers case {}.", HIST - 1))?;
    let open_long = t.elapsed();

    // Quiet idle: a long conversation open and nothing running. What the
    // app costs while the owner reads (the test feed's own 20 ms poll
    // included, the same in every run).
    std::thread::sleep(Duration::from_millis(300));
    let (c, t) = (cpu(), Instant::now());
    std::thread::sleep(Duration::from_secs(2));
    let quiet_pct = ms(cpu() - c) / ms(t.elapsed()) * 100.0;

    // Does a long conversation follow a reply that starts streaming?
    feed([frame(
        r#"{"type":"event","seq":1,"at_ms":5000,"session_id":"app:perf-0","event":{"type":"turn_started","turn_id":"t0","session_id":"app:perf-0","origin":"app"}}"#,
    )]);
    let follows = app.wait_for("label:Working").is_ok();
    println!("PERF long_conversation_follows_live_row={follows}");

    // A reply streamed into the long conversation: its cost must not grow
    // with the history above it.
    let (long_wall, long_cpu) =
        stream(&mut app, "app:perf-0", "t0", 10_000, "Long done.", follows)?;

    // Ended runs across the conversations, as a busy daemon holds them:
    // a streamed word must not pay for them.
    feed((0..RUNS).map(|i| {
        frame(&format!(
            r#"{{"type":"event","seq":{},"at_ms":6000,"session_id":"app:perf-{s}","event":{{"type":"run_updated","run":{{"id":"run-{i}","session_id":"app:perf-{s}","label":"Synthetic run {i}","agent":"Claude Code","phase":"succeeded","background":true,"started_at_ms":1000,"ended_at_ms":2000}}}}}}"#,
            100 + i,
            s = 2 + i % 50,
        ))
    }));
    std::thread::sleep(Duration::from_millis(200));

    // A streamed reply in another conversation: 400 small deltas at
    // 100 a second, as a fast model sends them.
    app.press("Synthetic conversation 1 >> nth=0")?;
    std::thread::sleep(Duration::from_millis(100));
    let id = wait_sent("get_history")?;
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{id}","result":{{"type":"history","session_id":"app:perf-1","messages":[{}]}}}}"#,
        history(6)
    ))]);
    app.wait_for("That covers case 5.")?;
    feed([frame(
        r#"{"type":"event","seq":1000,"at_ms":5000,"session_id":"app:perf-1","event":{"type":"turn_started","turn_id":"t1","session_id":"app:perf-1","origin":"app"}}"#,
    )]);
    app.wait_for("label:Working")?;

    // Idle: what the engine costs with nothing happening.
    std::thread::sleep(Duration::from_millis(300));
    let (c, t) = (cpu(), Instant::now());
    std::thread::sleep(Duration::from_secs(2));
    let idle_pct = ms(cpu() - c) / ms(t.elapsed()) * 100.0;

    let (runs_wall, runs_cpu) = stream(&mut app, "app:perf-1", "t1", 20_000, "Stream done.", true)?;

    // A tool's output as it runs (a coding agent's, a test run's): 400
    // chunks at 100 a second.
    feed([frame(
        r#"{"type":"event","at_ms":30000,"session_id":"app:perf-1","event":{"type":"turn_status","turn_id":"t1","status":{"kind":"tool_started","name":"terminal","summary":"cargo test"}}}"#,
    )]);
    let (c0, t) = (cpu(), Instant::now());
    for i in 0..400u64 {
        feed([frame(&format!(
            r#"{{"type":"event","at_ms":{},"session_id":"app:perf-1","event":{{"type":"turn_status","turn_id":"t1","status":{{"kind":"tool_progress","name":"terminal","chunk":"test case_{i} ... ok\\n"}}}}}}"#,
            30_001 + i
        ))]);
        std::thread::sleep(Duration::from_millis(10));
    }
    // Read by the feed's next polls (the live row shows a tool's status
    // in its own words).
    std::thread::sleep(Duration::from_millis(150));
    let (tool_wall, tool_cpu) = (t.elapsed(), cpu() - c0);

    // A running agent's view open, one exchange of six: each step it takes
    // reads its record again (`get_run`), a step longer each time.
    feed((0..6u64).map(|i| {
        // The running one has no reply yet: its row in the conversation
        // opens its view.
        let (phase, ended) = if i == 5 {
            ("running", String::new())
        } else {
            (
                "succeeded",
                format!(
                    r#","ended_at_ms":{},"result":{{"text":"Exchange {i} done: the synthetic module is tidy."}}"#,
                    2000 + i
                ),
            )
        };
        frame(&format!(
            r#"{{"type":"event","seq":{},"at_ms":40000,"session_id":"app:perf-1","event":{{"type":"run_updated","run":{{"id":"rv-{i}","session_id":"app:perf-1","label":"Synthetic exchange {i}","agent":"Codex","phase":"{phase}","background":true,"started_at_ms":{}{ended},"thread":"rv-0"}}}}}}"#,
            2000 + i,
            1000 + i,
        ))
    }));
    feed([frame(
        r#"{"type":"event","at_ms":40001,"session_id":"app:perf-1","event":{"type":"run_step","run_id":"rv-5","session_id":"app:perf-1","step":"Warming up","at_ms":40001}}"#,
    )]);
    std::thread::sleep(Duration::from_millis(300));
    app.press("label:/Warming up.*show its steps/ >> nth=0")?;
    let mut asked = wait_sent("get_run")?;
    let record = |n: usize| {
        let steps = (0..n)
            .map(|k| {
                let state = if k + 1 == n { "started" } else { "done" };
                let kind = ["read", "edit", "run"][k % 3];
                format!(
                    r#"{{"words":"Step {k} on synthetic_{k}.rs","state":"{state}","kind":"{kind}","path":"/w/synthetic/synthetic_{k}.rs"}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"run_id":"rv-5","task":"Tidy the synthetic module","steps":[{steps}],"model":"synthetic-model","usage":{{"input_tokens":{},"output_tokens":{}}}}}"#,
            1000 * n,
            100 * n
        )
    };
    feed([frame(&format!(
        r#"{{"type":"ack","request_id":"{asked}","result":{{"type":"run","run":{}}}}}"#,
        record(1)
    ))]);
    app.wait_for("text:Tidy the synthetic module")?;
    std::thread::sleep(Duration::from_millis(200));
    let (c0, t) = (cpu(), Instant::now());
    for i in 0..STEPS {
        feed([frame(&format!(
            r#"{{"type":"event","at_ms":{},"session_id":"app:perf-1","event":{{"type":"run_step","run_id":"rv-5","session_id":"app:perf-1","step":"Step {i} on synthetic_{i}.rs","at_ms":{}}}}}"#,
            41_000 + i,
            41_000 + i
        ))]);
        let mut next = None;
        for _ in 0..500 {
            match sent("get_run") {
                Some(id) if id != asked => {
                    next = Some(id);
                    break;
                }
                _ => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        asked = next.ok_or("the open run's record was not read again")?;
        feed([frame(&format!(
            r#"{{"type":"ack","request_id":"{asked}","result":{{"type":"run","run":{}}}}}"#,
            record(i + 2)
        ))]);
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_millis(150));
    let (steps_wall, steps_cpu) = (t.elapsed(), cpu() - c0);

    println!("PERF startup_ms={:.1}", ms(startup));
    println!("PERF sidebar_{SESSIONS}_ms={:.1}", ms(sidebar));
    println!("PERF open_{HIST}_msgs_ms={:.1}", ms(open_long));
    println!("PERF quiet_idle_cpu_pct={quiet_pct:.1}");
    println!("PERF idle_cpu_pct={idle_pct:.1}");
    report(
        &format!("stream_400_deltas_{HIST}_msgs"),
        long_wall,
        long_cpu,
    );
    report(
        &format!("stream_400_deltas_{RUNS}_runs"),
        runs_wall,
        runs_cpu,
    );
    report("tool_output_400_chunks", tool_wall, tool_cpu);
    println!(
        "PERF run_view_{STEPS}_steps wall_ms={:.0} cpu_ms={:.0} cpu_per_step_ms={:.2} cpu_pct={:.0}",
        ms(steps_wall),
        ms(steps_cpu),
        ms(steps_cpu) / STEPS as f64,
        ms(steps_cpu) / ms(steps_wall) * 100.0
    );
    Ok(())
}

const RUNS: usize = 300;
/// The steps a running agent takes while its view is open.
const STEPS: usize = 150;

fn report(name: &str, wall: Duration, cpu: Duration) {
    println!(
        "PERF {name} wall_ms={:.0} cpu_ms={:.0} cpu_per_delta_ms={:.2} cpu_pct={:.0}",
        ms(wall),
        ms(cpu),
        ms(cpu) / 400.0,
        ms(cpu) / ms(wall) * 100.0
    );
}

/// 400 small deltas at 100 a second, as a fast model sends them, into
/// `session`'s running turn; the last says `done`. Returns the wall and
/// CPU time until it shows (or, when the live row is not `shown`, until
/// the feed has surely been read).
fn stream(
    app: &mut Headless,
    session: &str,
    turn: &str,
    at_ms: u64,
    done: &str,
    shown: bool,
) -> Result<(Duration, Duration), String> {
    let (c0, t) = (cpu(), Instant::now());
    for i in 0..400u64 {
        let word = if i == 399 {
            format!("\\n\\n{done}")
        } else if i % 40 == 39 {
            "\\n\\n".to_owned()
        } else {
            format!("w{i} ")
        };
        feed([frame(&format!(
            r#"{{"type":"event","at_ms":{},"session_id":"{session}","event":{{"type":"turn_delta","turn_id":"{turn}","text":"{word}"}}}}"#,
            at_ms + i
        ))]);
        std::thread::sleep(Duration::from_millis(10));
    }
    if shown {
        app.wait_for(done)?;
    } else {
        std::thread::sleep(Duration::from_millis(150));
    }
    Ok((t.elapsed(), cpu() - c0))
}
