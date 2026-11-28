// Serves the static probe files, plus one WebSocket echo at /echo so the
// probe can check binary frames both ways (what the bridge's frames need).
// Echoes at most 64 KiB per message and closes after 20 messages.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/echo") {
      if (request.headers.get("Upgrade") !== "websocket") {
        return new Response("WebSocket only", { status: 426 });
      }
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);
      server.accept();
      let count = 0;
      server.addEventListener("message", (event) => {
        count += 1;
        const size = typeof event.data === "string" ? event.data.length : event.data.byteLength;
        if (count > 20 || size > 65536) {
          server.close(1009, "limit");
          return;
        }
        server.send(event.data);
      });
      return new Response(null, { status: 101, webSocket: client });
    }
    return env.ASSETS.fetch(request);
  },
};
