/* Mockup of the e-ink page: Chat | Code | Approvals. Sample data only;
   nothing is sent anywhere. ES5 only (Kindle Scribe runs Chrome 80). */
(function () {
  "use strict";

  if (window.location.protocol === "http:" && window.location.hostname !== "localhost") {
    window.location.replace("https://" + window.location.host + window.location.pathname);
    return;
  }

  var CHATS = [
    { id: "c1", title: "Weekend trip ideas", working: true, when: "8:41 PM", messages: [
      { from: "You", text: "Find three quiet cabins within two hours of home for next weekend." },
      { from: "aidaemon", text: "Looking now. I'm checking availability for Friday to Sunday and will list prices and drive times." }
    ] },
    { id: "c2", title: "Book notes: The Overstory", working: false, when: "7:55 PM", messages: [
      { from: "You", text: "[handwritten, 2 lines] Why does Patricia's chapter matter for the ending?" },
      { from: "aidaemon", text: "Her research on how trees signal each other is the idea the last section turns on: the characters finally act like a connected system instead of alone." }
    ] },
    { id: "c3", title: "Inbox today", working: false, when: "7:40 PM", messages: [
      { from: "You", text: "Summarize today's inbox." },
      { from: "aidaemon", text: "23 emails. 3 need a reply: Jordan Lee about Thursday, the bank about a new card, and Acme Corp about the invoice. I drafted a reply to Jordan; it's waiting in Approvals." }
    ] }
  ];

  var RUNS = [
    { id: "r1", title: "Fix the flaky memory test", project: "aidaemon", state: "running", time: "12 min",
      agents: [
        { name: "Claude Code", role: "lead", state: "working", doing: "reviewing Codex's fix", started: "8:42 PM",
          log: [
            { kind: "done", text: "Read crates/aidaemon-memory/src/sqlite/facts.rs", detail: "412 lines read" },
            { kind: "done", text: "Ran cargo test -q --lib test_concurrent_fact_upserts", detail: "$ cargo test -q --lib test_concurrent_fact_upserts\nrunning 1 test\ntest ... FAILED\n\ndatabase is locked (code 5)" },
            { kind: "done", text: "Searched for BEGIN DEFERRED", detail: "facts.rs:188  let tx = conn.transaction()?;  // deferred" },
            { kind: "handoff", text: "Handed Codex: fix the race in facts.rs", detail: "Use BEGIN IMMEDIATE for the read-then-write upsert; keep the API unchanged." },
            { kind: "handoff", text: "Handed Claude Code #2: write a regression test", detail: "Two writers upserting the same fact 50 times must both succeed." },
            { kind: "running", text: "Reviewing Codex's diff", detail: "Reading the change to facts.rs" }
          ],
          files: [] },
        { name: "Codex", role: "helper", state: "working", doing: "running the test 20 times", started: "8:47 PM",
          log: [
            { kind: "done", text: "Read facts.rs and the hand-off note", detail: "" },
            { kind: "done", text: "Edited crates/aidaemon-memory/src/sqlite/facts.rs", detail: "1 file, +3 -1" },
            { kind: "done", text: "Ran cargo fmt", detail: "$ cargo fmt\n(no output)" },
            { kind: "failed", text: "First test run failed: wrong import", detail: "error[E0433]: failed to resolve: use of undeclared type `TransactionBehavior`\n  --> facts.rs:3:5" },
            { kind: "done", text: "Fixed the import", detail: "facts.rs: use rusqlite::TransactionBehavior;" },
            { kind: "running", text: "Running the test 20 times", detail: "$ for i in $(seq 20); do cargo test -q ...; done\n14 of 20 passed so far" }
          ],
          files: [{ path: "crates/aidaemon-memory/src/sqlite/facts.rs", stat: "+3 -1",
            diff: "@@ -1,3 +1,4 @@\n use rusqlite::Connection;\n+use rusqlite::TransactionBehavior;\n@@ -186,7 +187,9 @@\n-    let tx = conn.transaction()?;\n+    // Read-then-write: take the write lock up front.\n+    let tx = conn.transaction_with_behavior(\n+        TransactionBehavior::Immediate)?;" }] },
        { name: "Claude Code #2", role: "helper", state: "done", doing: "wrote the regression test", started: "8:47 PM",
          log: [
            { kind: "done", text: "Read the existing memory tests", detail: "" },
            { kind: "done", text: "Added test_concurrent_upserts", detail: "2 writers x 50 upserts of one fact" },
            { kind: "done", text: "Ran it 5 times: all passed", detail: "$ cargo test -q --lib test_concurrent_upserts\ntest result: ok. 1 passed" },
            { kind: "done", text: "Reported back to Claude Code", detail: "Test added in facts_tests.rs; passes with Codex's change." }
          ],
          files: [{ path: "crates/aidaemon-memory/src/sqlite/facts_tests.rs", stat: "+28",
            diff: "@@ -240,0 +241,28 @@\n+#[tokio::test]\n+async fn test_concurrent_upserts() {\n+    let store = test_store().await;\n+    let a = store.clone();\n+    let b = store.clone();\n+    ..." }] }
      ],
      steps: ["Claude Code: read the failing test and its log", "Claude Code: found a race on the shared temp DB",
        "Claude Code → Codex: fix the race in facts.rs", "Claude Code → Claude Code #2: write a regression test",
        "Claude Code #2: added test_concurrent_upserts (done)", "Codex: edited crates/aidaemon-memory/src/sqlite/facts.rs",
        "Codex: running the test 20 times (running)"] },
    { id: "r2", title: "Outline a post about e-ink access", who: "Claude Code", project: "blog", state: "running", time: "4 min",
      steps: ["Read the last three posts for tone", "Drafting the outline (running)"] },
    { id: "r3", title: "Release notes for 0.25.2", who: "Claude Code", project: "aidaemon", state: "waiting", time: "paused 6 min",
      steps: ["Collected 14 merged changes", "Wrote the draft", "Waiting for approval: push the branch"] },
    { id: "r5", title: "Update docs translations", who: "Codex", project: "aidaemon", state: "failed", time: "failed 6:15 PM",
      steps: ["Translated 4 of 6 pages", "Stopped: the docs build failed on a broken link"] },
    { id: "r6", title: "Bump the relay to the new iroh", who: "Claude Code", project: "aidaemon", state: "done", time: "done 5:02 PM",
      steps: ["Updated the version", "Built and ran the relay tests", "Opened a draft PR"] }
  ];

  var APPROVALS = [
    { id: "a1", title: "Push a branch to GitHub", from: "Code: Release notes for 0.25.2", who: "Claude Code", project: "aidaemon",
      risk: "High: changes a shared repository", exact: "git push origin release-notes-0.25.2",
      confirm: "Push the branch release-notes-0.25.2 to GitHub?", run: "r3" },
    { id: "a2", title: "Send an email", from: "Chat: Inbox today", who: "aidaemon", project: "None",
      risk: "Medium: sends a message for you", exact: "To: jordan.lee@example.com\nSubject: Re: Thursday\n\nThursday at 3 works for me.",
      confirm: "Send this email to jordan.lee@example.com?" }
  ];

  var current = { view: "chat", chat: null, run: null, approval: null };
  var composers = [];

  function $(id) { return document.getElementById(id); }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function button(label, cls, onClick) {
    var b = el("button", cls || "btn", label);
    b.type = "button";
    b.addEventListener("click", onClick);
    return b;
  }
  function nowLabel() {
    var d = new Date(), h = d.getHours(), m = d.getMinutes();
    return ((h % 12) || 12) + ":" + (m < 10 ? "0" : "") + m + (h < 12 ? " AM" : " PM");
  }

  var TAB_OF = { chat: "chat", convo: "chat", code: "code", newcode: "code", newproject: "code", session: "code", agent: "code", detail: "code",
    approvals: "approvals", approval: "approvals", confirm: "approvals" };

  function show(view) {
    current.view = view;
    var views = document.querySelectorAll(".view");
    for (var i = 0; i < views.length; i++) views[i].className = "view";
    $("view-" + view).className = "view active";
    var tabs = document.querySelectorAll(".tab");
    for (var j = 0; j < tabs.length; j++) {
      tabs[j].className = tabs[j].getAttribute("data-view") === TAB_OF[view] ? "tab active" : "tab";
    }
    window.scrollTo(0, 0);
    for (var k = 0; k < composers.length; k++) composers[k].resize();
  }

  // ---- Composer: Type or Write (fast-ink strip), reused on every screen ----
  function makeComposer(host, sendLabel, onSend) {
    var mode = "type";
    var wrap = el("div", "composer");
    var modes = el("div", "modes");
    var typeBtn = button("Type", "btn mode active", function () { setMode("type"); });
    var writeBtn = button("Write", "btn mode", function () { setMode("write"); });
    modes.appendChild(typeBtn);
    modes.appendChild(writeBtn);

    var typeBox = el("div");
    var ta = el("textarea");
    ta.rows = 3;
    ta.placeholder = "Type here";
    typeBox.appendChild(ta);

    var writeBox = el("div");
    writeBox.style.display = "none";
    writeBox.appendChild(el("p", "muted", "Write one line, then tap Next line."));
    var lines = el("div", "lines");
    var strip = el("canvas", "strip");
    writeBox.appendChild(lines);
    writeBox.appendChild(strip);
    var ctx = strip.getContext("2d");
    var drawing = false, last = null, inked = false;

    function resize() {
      if (!strip.clientWidth) return;
      if (strip.width === strip.clientWidth && strip.height === strip.clientHeight) return;
      strip.width = strip.clientWidth;
      strip.height = strip.clientHeight;
      ctx.fillStyle = "#000";
    }
    function pos(x, y) { var r = strip.getBoundingClientRect(); return { x: x - r.left, y: y - r.top }; }
    // Pure black 3x3 squares, no anti-aliasing: the fastest the Scribe redraws.
    function plot(a, b) {
      var dx = b.x - a.x, dy = b.y - a.y;
      var n = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy))));
      for (var i = 0; i <= n; i++) ctx.fillRect(Math.round(a.x + dx * i / n) - 1, Math.round(a.y + dy * i / n) - 1, 3, 3);
      inked = true;
    }
    strip.addEventListener("pointerdown", function (e) {
      resize();
      drawing = true;
      last = pos(e.clientX, e.clientY);
      try { strip.setPointerCapture(e.pointerId); } catch (err) {}
      e.preventDefault();
    });
    strip.addEventListener("pointermove", function (e) {
      if (!drawing) return;
      var list = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [];
      if (!list || !list.length) list = [e];
      for (var i = 0; i < list.length; i++) {
        var p = pos(list[i].clientX, list[i].clientY);
        plot(last, p);
        last = p;
      }
      e.preventDefault();
    });
    function end() { drawing = false; last = null; }
    strip.addEventListener("pointerup", end);
    strip.addEventListener("pointercancel", end);
    strip.addEventListener("touchstart", function (e) { e.preventDefault(); }, { passive: false });
    strip.addEventListener("touchmove", function (e) { e.preventDefault(); }, { passive: false });

    function clearStrip() { ctx.clearRect(0, 0, strip.width, strip.height); inked = false; }
    function keepLine() {
      if (!inked) return;
      var img = new Image();
      img.src = strip.toDataURL("image/png");
      img.alt = "Written line";
      lines.appendChild(img);
      clearStrip();
    }
    var writeActions = el("div", "actions");
    writeActions.appendChild(button("Next line", "btn", keepLine));
    writeActions.appendChild(button("Clear line", "btn", clearStrip));
    writeBox.appendChild(writeActions);

    var note = el("p", "note");
    var sendRow = el("div", "actions");
    sendRow.appendChild(button(sendLabel, "btn btn-strong", function () {
      var text = null, images = 0, srcs = [];
      if (mode === "type") {
        text = ta.value;
      } else {
        keepLine();
        images = lines.childNodes.length;
        for (var s = 0; s < lines.childNodes.length; s++) srcs.push(lines.childNodes[s].src);
      }
      if (!text && !images) { note.textContent = "Nothing to send yet."; return; }
      note.textContent = "";
      onSend(text, images, srcs);
      ta.value = "";
      clear(lines);
      clearStrip();
    }));

    function setMode(m) {
      mode = m;
      typeBox.style.display = m === "type" ? "block" : "none";
      writeBox.style.display = m === "write" ? "block" : "none";
      typeBtn.className = m === "type" ? "btn mode active" : "btn mode";
      writeBtn.className = m === "write" ? "btn mode active" : "btn mode";
      if (m === "write") resize();
    }

    wrap.appendChild(modes);
    wrap.appendChild(typeBox);
    wrap.appendChild(writeBox);
    wrap.appendChild(sendRow);
    wrap.appendChild(note);
    clear(host);
    host.appendChild(wrap);
    var c = { resize: resize, note: note };
    composers.push(c);
    return c;
  }

  // ---- Chat ----
  function renderChats() {
    var ul = $("chat-list");
    clear(ul);
    var working = 0;
    for (var i = 0; i < CHATS.length; i++) {
      (function (c) {
        if (c.working) working++;
        var li = el("li");
        var b = el("button", "item");
        b.type = "button";
        b.appendChild(el("span", "title", c.title + (c.working ? "  — working…" : "")));
        var lastMsg = c.messages.length ? c.messages[c.messages.length - 1] : null;
        b.appendChild(el("span", "meta", lastMsg ? (lastMsg.from + ": " + lastMsg.text.slice(0, 80) + (lastMsg.text.length > 80 ? "…" : "")) : "No messages yet"));
        b.appendChild(el("span", "meta", c.when));
        b.addEventListener("click", function () { openChat(c); });
        li.appendChild(b);
        ul.appendChild(li);
      })(CHATS[i]);
    }
    $("chat-working").textContent = String(working);
    $("chat-working").style.display = working ? "inline-block" : "none";
  }

  function renderConvo() {
    var c = current.chat;
    $("convo-title").textContent = c.title;
    var box = $("convo-messages");
    clear(box);
    for (var i = 0; i < c.messages.length; i++) {
      var m = c.messages[i];
      var d = el("div", m.from === "You" ? "msg msg-you" : "msg");
      d.appendChild(el("div", "msg-from", m.from));
      d.appendChild(el("div", "msg-text", m.text));
      if (m.srcs) {
        var ink = el("div", "lines");
        for (var q = 0; q < m.srcs.length; q++) {
          var im = new Image();
          im.src = m.srcs[q];
          im.alt = "Handwritten line";
          ink.appendChild(im);
        }
        d.appendChild(ink);
      }
      box.appendChild(d);
    }
    if (c.working) box.appendChild(el("p", "muted", "aidaemon is working… tap Refresh to see the reply."));
  }

  function openChat(c) {
    current.chat = c;
    renderConvo();
    show("convo");
  }

  // ---- Code ----
  function whoOf(r) {
    if (!r.agents) return r.who;
    var names = [];
    for (var i = 0; i < r.agents.length; i++) names.push(r.agents[i].name);
    return names.join(" + ");
  }

  function runItem(r) {
    var li = el("li");
    var b = el("button", "item");
    b.type = "button";
    b.appendChild(el("span", "title", r.title));
    b.appendChild(el("span", "meta", whoOf(r) + " · " + r.project + " · " + r.time));
    b.addEventListener("click", function () { openRun(r); });
    li.appendChild(b);
    return li;
  }

  function renderCode() {
    var lists = { running: $("running-list"), waiting: $("waiting-list"), done: $("done-list") };
    clear(lists.running); clear(lists.waiting); clear(lists.done);
    var running = 0;
    for (var i = 0; i < RUNS.length; i++) {
      var r = RUNS[i];
      if (r.state === "running") running++;
      var target = r.state === "running" ? lists.running : r.state === "waiting" ? lists.waiting : lists.done;
      target.appendChild(runItem(r));
    }
    for (var k in lists) {
      if (lists.hasOwnProperty(k) && !lists[k].firstChild) lists[k].appendChild(el("li", "empty muted", "Nothing here."));
    }
    $("code-running").textContent = String(running);
    $("code-running").style.display = running ? "inline-block" : "none";
  }

  function openRun(r) {
    current.run = r;
    $("run-title").textContent = r.title;
    $("run-meta").textContent = whoOf(r) + " · " + r.project + " · " + r.time;
    var ag = $("run-agents");
    clear(ag);
    var to = $("steer-to");
    clear(to);
    if (r.agents) {
      ag.appendChild(el("h3", null, "Agents"));
      var ul = el("ul", "list");
      for (var a = 0; a < r.agents.length; a++) {
        (function (x) {
          var li = el("li", "agent");
          var open = el("button", "item agent-open");
          open.type = "button";
          open.appendChild(el("span", "title", x.name + (x.role === "lead" ? " (lead)" : "") + "  \u203a"));
          open.addEventListener("click", function () { openAgent(r, x); });
          li.appendChild(open);
          li.appendChild(el("span", "meta", (x.state === "done" ? "Done: " : x.state === "stopped" ? "Stopped: " : "Working: ") + x.doing));
          if (x.state === "working") {
            li.appendChild(button("Stop " + x.name, "btn btn-small", function () {
              x.state = "stopped";
              r.steps.push("You stopped " + x.name);
              openRun(r);
            }));
          }
          ul.appendChild(li);
          var opt = el("option", null, x.name + (x.role === "lead" ? " (lead)" : ""));
          opt.value = x.name;
          to.appendChild(opt);
        })(r.agents[a]);
      }
      ag.appendChild(ul);
      $("steer-to-row").style.display = "block";
    } else {
      $("steer-to-row").style.display = "none";
    }
    var ol = $("run-steps");
    clear(ol);
    for (var i = 0; i < r.steps.length; i++) ol.appendChild(el("li", null, r.steps[i]));
    var actions = $("run-actions");
    clear(actions);
    if (r.state === "running") {
      actions.appendChild(button(r.agents ? "Stop all agents" : "Stop this session", "btn", function () {
        if (r.agents) for (var z = 0; z < r.agents.length; z++) if (r.agents[z].state === "working") r.agents[z].state = "stopped";
        r.state = "failed";
        r.time = "stopped " + nowLabel();
        r.steps.push("Stopped by you");
        renderCode();
        openRun(r);
      }));
    }
    if (r.state === "waiting") {
      for (var j = 0; j < APPROVALS.length; j++) {
        if (APPROVALS[j].run === r.id) {
          (function (a) {
            actions.appendChild(button("See the approval", "btn btn-strong", function () { openApproval(a); }));
          })(APPROVALS[j]);
        }
      }
    }
    show("session");
  }

  // ---- One agent: steps folded like the web app ----
  // Finished steps fold together; a running step, a failure nothing
  // finished after, and hand-offs to other agents stay on their own line.
  function openAgent(r, x) {
    current.agent = { run: r, agent: x };
    $("agent-title").textContent = x.name + (x.role === "lead" ? " (lead)" : "");
    $("agent-meta").textContent = r.title + " \u00b7 started " + (x.started || "") + " \u00b7 " + (x.state === "done" ? "done" : x.state === "stopped" ? "stopped" : "working");
    var now = $("agent-now");
    clear(now);
    if (x.state === "working") {
      var box = el("div", "nowbox");
      box.appendChild(el("span", "title", "Now"));
      box.appendChild(el("span", null, x.doing));
      now.appendChild(box);
    }
    var ul = $("agent-steps");
    clear(ul);
    var log = x.log || [];
    var lastFail = -1, lastDone = -1;
    for (var i = 0; i < log.length; i++) {
      if (log[i].kind === "failed") lastFail = i;
      if (log[i].kind === "done") lastDone = i;
    }
    var group = [];
    function flush() {
      if (!group.length) return;
      if (group.length === 1) { ul.appendChild(stepItem(group[0], "\u2713 ")); group = []; return; }
      var g = group;
      group = [];
      var li = el("li");
      var b = el("button", "item fold");
      b.type = "button";
      b.appendChild(el("span", "title", "\u2713 Finished " + g.length + " steps  \u25b8"));
      b.appendChild(el("span", "meta", g[0].text + " \u2026 " + g[g.length - 1].text));
      b.addEventListener("click", function () {
        var parent = li.parentNode, next = li.nextSibling;
        parent.removeChild(li);
        for (var k = 0; k < g.length; k++) parent.insertBefore(stepItem(g[k], "\u2713 "), next);
      });
      li.appendChild(b);
      ul.appendChild(li);
    }
    for (var j = 0; j < log.length; j++) {
      var st = log[j];
      var stays = st.kind === "running" || st.kind === "handoff" || (st.kind === "failed" && j > lastDone);
      if (st.kind === "failed" && !stays) { group.push(st); continue; }
      if (!stays) { group.push(st); continue; }
      flush();
      var mark = st.kind === "running" ? "\u25b6 " : st.kind === "handoff" ? "\u2192 " : "\u2717 ";
      ul.appendChild(stepItem(st, mark));
    }
    flush();

    var files = $("agent-files");
    clear(files);
    var fl = x.files || [];
    for (var f = 0; f < fl.length; f++) {
      (function (file) {
        var li = el("li");
        var b = el("button", "item");
        b.type = "button";
        b.appendChild(el("span", "title", file.path));
        b.appendChild(el("span", "meta", file.stat + " \u00b7 tap for the diff"));
        b.addEventListener("click", function () { openDetail(file.path, file.diff); });
        li.appendChild(b);
        files.appendChild(li);
      })(fl[f]);
    }
    if (!fl.length) files.appendChild(el("li", "empty muted", "No files changed."));

    var actions = $("agent-actions");
    clear(actions);
    if (x.state === "working") {
      actions.appendChild(button("Stop " + x.name, "btn", function () {
        x.state = "stopped";
        r.steps.push("You stopped " + x.name);
        openAgent(r, x);
      }));
    }
    show("agent");
  }

  function stepItem(st, mark) {
    var li = el("li");
    var b = el("button", "item step step-" + st.kind);
    b.type = "button";
    b.appendChild(el("span", "title", mark + st.text));
    if (st.detail) b.appendChild(el("span", "meta", "tap for details"));
    b.addEventListener("click", function () { if (st.detail) openDetail(st.text, st.detail); });
    li.appendChild(b);
    return li;
  }

  function openDetail(title, body) {
    $("detail-title").textContent = title;
    $("detail-body").textContent = body;
    show("detail");
  }

  // ---- Approvals ----
  function renderApprovals() {
    var ul = $("approval-list");
    clear(ul);
    for (var i = 0; i < APPROVALS.length; i++) {
      (function (a) {
        var li = el("li");
        var b = el("button", "item");
        b.type = "button";
        b.appendChild(el("span", "title", a.title));
        b.appendChild(el("span", "meta", a.risk));
        b.appendChild(el("span", "meta", a.from));
        b.addEventListener("click", function () { openApproval(a); });
        li.appendChild(b);
        ul.appendChild(li);
      })(APPROVALS[i]);
    }
    if (!APPROVALS.length) ul.appendChild(el("li", "empty muted", "Nothing is waiting on you."));
    $("approval-count").textContent = String(APPROVALS.length);
    $("approval-count").style.display = APPROVALS.length ? "inline-block" : "none";
  }

  function openApproval(a) {
    current.approval = a;
    $("ap-title").textContent = a.title;
    var t = $("ap-details");
    clear(t);
    var rows = [["From", a.from], ["Asked by", a.who], ["Project", a.project], ["Risk", a.risk]];
    for (var i = 0; i < rows.length; i++) {
      var tr = el("tr");
      tr.appendChild(el("th", null, rows[i][0]));
      tr.appendChild(el("td", null, rows[i][1]));
      t.appendChild(tr);
    }
    $("ap-exact").textContent = a.exact;
    show("approval");
  }

  function resolve(a, approved) {
    for (var i = 0; i < APPROVALS.length; i++) {
      if (APPROVALS[i] === a) { APPROVALS.splice(i, 1); break; }
    }
    if (a.run) {
      for (var j = 0; j < RUNS.length; j++) {
        if (RUNS[j].id === a.run) {
          RUNS[j].state = approved ? "running" : "failed";
          RUNS[j].time = approved ? "resumed" : "stopped " + nowLabel();
          RUNS[j].steps.push(approved ? "Approved by you; pushing" : "Denied by you");
        }
      }
    }
    refreshAll();
    show("approvals");
    $("approval-list").insertBefore(
      el("li", "note", (approved ? "Approved: " : "Denied: ") + a.title + " (mockup)"),
      $("approval-list").firstChild
    );
  }

  function refreshAll() {
    var labels = document.querySelectorAll(".updated");
    for (var i = 0; i < labels.length; i++) labels[i].textContent = "Updated " + nowLabel();
    renderChats();
    renderCode();
    renderApprovals();
    if (current.view === "convo" && current.chat) renderConvo();
    if (current.view === "session" && current.run) openRun(current.run);
    if (current.view === "agent" && current.agent) openAgent(current.agent.run, current.agent.agent);
  }

  function describe(text, images) {
    return text ? text : "[handwritten, " + images + " line" + (images === 1 ? "" : "s") + "]";
  }

  function init() {
    var tabs = document.querySelectorAll(".tab");
    for (var i = 0; i < tabs.length; i++) {
      tabs[i].addEventListener("click", function () { show(this.getAttribute("data-view")); });
    }
    var backs = document.querySelectorAll("[data-back]");
    for (var j = 0; j < backs.length; j++) {
      backs[j].addEventListener("click", function () { show(this.getAttribute("data-back")); });
    }
    var refreshes = document.querySelectorAll("[data-refresh]");
    for (var k = 0; k < refreshes.length; k++) refreshes[k].addEventListener("click", refreshAll);

    $("btn-new-chat").addEventListener("click", function () {
      var c = { id: "c" + (CHATS.length + 1), title: "New chat", working: false, when: nowLabel(), messages: [] };
      CHATS.unshift(c);
      renderChats();
      openChat(c);
    });
    makeComposer($("convo-composer"), "Send", function (text, images, srcs) {
      var c = current.chat;
      var msg = describe(text, images);
      c.messages.push({ from: "You", text: text ? msg : "", srcs: text ? null : srcs });
      if (c.title === "New chat") c.title = msg.slice(0, 40);
      c.working = true;
      c.when = nowLabel();
      renderConvo();
      renderChats();
    });

    $("btn-new-code").addEventListener("click", function () { show("newcode"); });

    // New project: the daemon's CreateProject. A missing folder comes back
    // as a question; only after "Create the folder" is it made (home only).
    var EXISTING = { "~/projects/aidaemon": true, "~/projects/blog": true };
    function slug(n) { return n.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, ""); }
    $("btn-new-project").addEventListener("click", function () {
      $("np-name").value = "";
      $("np-folder").value = "~/projects/";
      $("np-missing").style.display = "none";
      $("np-note").textContent = "";
      show("newproject");
    });
    $("np-name").addEventListener("input", function () {
      $("np-folder").value = "~/projects/" + slug($("np-name").value);
    });
    function addProject(name) {
      var sel = $("project");
      var opt = el("option", null, name);
      sel.appendChild(opt);
      sel.value = name;
      show("newcode");
      newComposer.note.textContent = "Project \u201c" + name + "\u201d created.";
    }
    $("btn-np-create").addEventListener("click", function () {
      var name = $("np-name").value.trim(), folder = $("np-folder").value.trim();
      $("np-note").textContent = "";
      if (!name) { $("np-note").textContent = "Give the project a name."; return; }
      if (folder.indexOf("~/") !== 0 || folder.indexOf("..") !== -1 || /\/\./.test(folder)) {
        $("np-note").textContent = "The folder must be inside your home folder, not hidden.";
        return;
      }
      if (EXISTING[folder]) { addProject(name); return; }
      $("np-missing-text").textContent = folder + " doesn\u2019t exist yet. Create it?";
      $("np-missing").style.display = "block";
    });
    $("btn-np-make").addEventListener("click", function () {
      EXISTING[$("np-folder").value.trim()] = true;
      addProject($("np-name").value.trim());
    });
    $("btn-np-cancel").addEventListener("click", function () { $("np-missing").style.display = "none"; });
    var newComposer = makeComposer($("newcode-composer"), "Start session", function (text, images) {
      var r = { id: "r" + (RUNS.length + 10), title: describe(text, images).slice(0, 50), who: $("agent").value,
        project: $("project").value, state: "running", time: "just started", steps: ["Started from the Kindle"] };
      RUNS.unshift(r);
      renderCode();
      openRun(r);
    });
    newComposer.note.textContent = "";
    makeComposer($("session-composer"), "Send to agent", function (text, images) {
      var r = current.run;
      var target = r.agents ? " \u2192 " + $("steer-to").value : "";
      r.steps.push("You" + target + ": " + describe(text, images));
      openRun(r);
    });

    $("btn-approve").addEventListener("click", function () {
      var a = current.approval;
      $("cf-text").textContent = a.confirm;
      $("cf-exact").textContent = a.exact;
      show("confirm");
    });
    $("btn-confirm").addEventListener("click", function () { resolve(current.approval, true); });
    $("btn-deny").addEventListener("click", function () { resolve(current.approval, false); });

    refreshAll();
    show("chat");
  }

  init();
})();
