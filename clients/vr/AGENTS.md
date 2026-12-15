# clients/vr: agent guide

The VR room (vr.aidaemon.ai): the owner's conversations as rooms around
them in a headset, each with its lead agent and team, and a voice to talk
with them. `CLAUDE.md` is a symlink to this file. Its own Cargo workspace
(the root excludes it) plus a page:

- `src/`: a wasm crate. `link.rs` drives `aidaemon-client-core`'s
  `LinkMachine` over the page's socket, through the app's own browser
  module (`clients/app/js/browser.js`, copied beside the build, never
  forked: device key, pairing link, iroh carriage). `lib.rs` holds one
  `Client` and the room model (`aidaemon_client_core::room`: scene, layout,
  happenings, intents) and exports them to the page as JSON.
- `web/`: the page. `ui.js` is its design system (the brand's fonts and
  colours, text chips, springs, sounds): draw text and motion through it.
  `panel3d.js` is the control panel console. `room3d.js` draws the rooms
  (hover platforms, three.js), `peek.js` is each agent (the mascot, the
  Peek, in its hover pod: its look and how it attends to the owner),
  `space.js` where each body goes (seats, the council, who is pushed out of
  whose way: pure numbers), `ink.js` what is on the whiteboard and
  `board3d.js` its glass and the hands that draw on it,
  `world.js` the command deck (the sky made in code; the deck built and
  lit in Blender by `art/deck.py` from Kenney's CC0 kit, its light baked
  into `web/assets/deck/`; rebuild it after changing the script), `voice.js` talks with
  the realtime voice model, `main.js` wires hands, mouse and keys to them.
  `web/assets/` holds fonts and hand meshes (`CREDITS.md`); keep the
  room under ~250 draw calls an eye for the Quest.
- `tests/`: Playwright, against the demo gateway with a stand-in voice API
  (`fake-voice.mjs`) and an emulated Quest 3 (IWER).

## Build, test

```sh
npm install
SKIP_REMOTE=1 ./build.sh          # dist/: served by a gateway itself
./build.sh dist-site              # with the app's iroh module: a site of its own
cargo build -p aidaemon-client-gateway --example demo_gateway   # from the repo root
npx playwright test               # rooms, voice guards, pinch approvals, the whiteboard
VR_IROH=1 npx playwright test tests/iroh.spec.mjs   # over the real relays
```

`tests/live.spec.mjs` talks with the real voice model through a real
daemon (its header says how); `tests/live-code.spec.mjs` pairs the hosted
room with a real daemon by its code. Deploy: `deploy/vr/build.sh`, then
`npx wrangler deploy` in `deploy/vr`.

## Invariants

- The room decides nothing the shared client does not: what a room holds,
  who is in it and their posture come from typed state in
  `aidaemon_client_core::room`; the page only draws. A new fact goes there
  first, with a unit test.
- The headset pairs as `ClientKind::Headset`: watch, chat and approve
  (the gateway clamps it), never a terminal or a screen. Its control panel
  changes only what `room::panel` offers (yes/no settings, a reload,
  pausing, resuming or running an automation, archiving, restoring or
  forgetting a memory, opening, archiving or restoring a conversation), each checked against what the panel shows; nothing
  that needs typing (keys, models, instructions) is changed from VR.
- A headset with no pairing link shows a code (`web/pairing.js`) the
  owner types in the app (Settings → Paired devices → Pair a headset by
  its code, `Command::PairHeadset`). The daemon seals the link with the
  code (`aidaemon_client_gateway::headset_code`) and leaves it in a
  mailbox: the gateway's `/client/v1/headset-pair/{nameplate}`, and on
  vr.aidaemon.ai the Worker's `/api/pair/{nameplate}`
  (`deploy/vr/worker.js`), which cannot open it. The offer pairs a headset
  only, at once.
- The voice model's key stays in the daemon: the page gets a single-use
  credential locked to the daemon's setup (`Command::StartVoice`).
- Nothing in the room stands inside anything else: an agent's place comes
  from `space.js` (a pod apart, clear of the owner, the console and one
  called over), never from a number in the drawing.
- The whiteboard is drawn on by what is at the glass (a fingertip, a pinch
  held close, a mouse); a hand held back points through it at the agents.
  Its picture leaves the headset only while it is open: to the voice model
  while the owner talks, and to the daemon with words or its Ask button.
- Listening freely (`Voice.listen`) starts only by the owner's hand (Talk
  on the whiteboard, New idea), shows that it listens, and ends by it, when
  the board is put away, or after the one idea.
- The voice only talks. A hand-off passes the owner's own transcribed
  words, once, during the owner's own turn or just after it, to the agent
  named exactly or the one faced (or into a conversation they start);
  anything it reads from the room is data.
  It never approves: an approval takes the owner's hand.
- The room works with no voice: everything the voice does, hands and keys
  do too.
