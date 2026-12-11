// A stand-in for the voice model's API (Gemini Live's credential endpoint
// and constrained socket), scripted per test. It records what the page did.

import http from "node:http";
import { WebSocketServer } from "ws";

const KEY = "synthetic-demo-key";

/** Half a second of a 24 kHz tone, as PCM16, base64. */
function tone() {
  const n = 12000;
  const pcm = new Int16Array(n);
  for (let i = 0; i < n; i++) pcm[i] = Math.round(Math.sin((i / 24000) * 2 * Math.PI * 440) * 6000);
  return Buffer.from(pcm.buffer).toString("base64");
}

export async function fakeVoice() {
  const seen = { minted: 0, setups: [], audioChunks: 0, pictures: 0, turns: 0, turnsComplete: 0, toolResponses: [], notices: [], urls: [] };
  // Per owner turn: what the owner "said" and the call the model makes.
  const script = { ownerTurns: [], onNotice: null, setupMs: 0 };
  const server = http.createServer((req, res) => {
    if (req.method === "POST" && req.url === "/v1beta/auth_tokens") {
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        if (req.headers["x-goog-api-key"] !== KEY) {
          res.writeHead(403, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: "key not valid" } }));
          return;
        }
        const asked = JSON.parse(body);
        seen.minted += 1;
        seen.lastMint = asked;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ name: `auth_tokens/fake-${seen.minted}` }));
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });
  const wss = new WebSocketServer({ server });
  wss.on("connection", (ws, req) => {
    seen.urls.push(req.url);
    let waitingTool = null;
    let started = false;
    const send = (m) => ws.send(JSON.stringify(m));
    // talkMs: a long answer, its turn complete only after it.
    const speak = async (text, talkMs = 0) => {
      send({ serverContent: { modelTurn: { parts: [{ inlineData: { mimeType: "audio/pcm;rate=24000", data: tone() } }] } } });
      send({ serverContent: { outputTranscription: { text } } });
      if (talkMs) await new Promise((r) => setTimeout(r, talkMs));
      seen.turnsComplete += 1;
      send({ serverContent: { turnComplete: true } });
    };
    const call = (name, args) =>
      new Promise((resolve) => {
        const id = `call-${Math.random().toString(16).slice(2)}`;
        waitingTool = { id, resolve };
        send({ toolCall: { functionCalls: [{ id, name, args }] } });
      });
    ws.on("message", async (raw) => {
      const msg = JSON.parse(String(raw));
      if (msg.setup) {
        seen.setups.push(msg.setup);
        setTimeout(() => send({ setupComplete: {} }), script.setupMs);
        return;
      }
      // As the real one: an end with no start closes the session.
      if (msg.realtimeInput?.activityStart) started = true;
      if (msg.realtimeInput?.activityEnd && !started) {
        ws.close(1007, "Unpaired realtime_input.activity_end");
        return;
      }
      if (msg.realtimeInput?.audio) seen.audioChunks += 1;
      if (msg.realtimeInput?.video) seen.pictures += 1;
      if (msg.toolResponse) {
        for (const r of msg.toolResponse.functionResponses) seen.toolResponses.push(r);
        const w = waitingTool;
        waitingTool = null;
        w?.resolve(msg.toolResponse.functionResponses[0]);
        return;
      }
      if (msg.realtimeInput?.activityEnd) {
        started = false;
        seen.turns += 1;
        const turn = script.ownerTurns.shift() ?? { said: "" };
        if (turn.said) send({ serverContent: { inputTranscription: { text: turn.said } } });
        if (turn.call) {
          const answered = call(turn.call.name, turn.call.args ?? {});
          // `then`: as the real one may, its turn ends at the call and it
          // acts on the answer in another, a while later.
          if (turn.then) send({ serverContent: { turnComplete: true } });
          await answered;
          if (turn.then) {
            await new Promise((r) => setTimeout(r, turn.then.afterMs ?? 0));
            await call(turn.then.name, turn.then.args ?? {});
          }
        }
        // `silent`: as the real model does for a turn with nothing in it,
        // nothing at all comes back.
        if (!turn.silent) speak(turn.reply ?? "On it.", turn.talkMs ?? 0);
        return;
      }
      if (msg.clientContent) {
        const text = msg.clientContent.turns?.[0]?.parts?.[0]?.text ?? "";
        seen.notices.push(text);
        if (script.onNotice) await call(script.onNotice.name, script.onNotice.args ?? {});
        speak("Here is the news.");
      }
    });
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address();
  return {
    endpoint: `http://127.0.0.1:${port}`,
    seen,
    script,
    close: () =>
      new Promise((r) => {
        for (const client of wss.clients) client.terminate();
        wss.close();
        server.closeAllConnections();
        server.close(() => r());
      }),
  };
}
