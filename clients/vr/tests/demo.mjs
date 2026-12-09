// The demo gateway (crates/aidaemon-client-gateway/examples/demo_gateway)
// serving this page's build, one per test: each prints a fresh pairing
// offer, which it approves by itself.

import { spawn } from "node:child_process";
import { createServer } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");

function freePort() {
  return new Promise((resolve) => {
    const s = createServer();
    s.listen(0, "127.0.0.1", () => {
      const { port } = s.address();
      s.close(() => resolve(port));
    });
  });
}

export async function demoGateway(env = {}, linkLine = /^next: (\S+)/m) {
  const port = await freePort();
  const binary = process.env.AIDAEMON_DEMO_GATEWAY ?? path.join(root, "target/debug/examples/demo_gateway");
  const child = spawn(binary, [String(port)], {
    env: { ...process.env, AIDAEMON_APP_DIR: path.resolve(here, "../dist"), ...env },
    stdio: ["ignore", "pipe", "pipe"],
  });
  let out = "";
  const link = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`the demo gateway printed no link:\n${out}`)), 60_000);
    const read = (chunk) => {
      out += chunk;
      const found = linkLine.exec(out);
      if (found) {
        clearTimeout(timer);
        resolve(found[1]);
      }
    };
    child.stdout.on("data", read);
    child.stderr.on("data", (c) => (out += c));
    child.on("exit", (code) => reject(new Error(`the demo gateway exited (${code}):\n${out}`)));
  });
  // The owner's local token, for a test that acts as the owner's app.
  const tokenFile = async () => {
    for (let i = 0; i < 100 && !/--token-file (\S+)/.test(out); i++) await new Promise((r) => setTimeout(r, 100));
    return /--token-file (\S+)/.exec(out)[1];
  };
  return { link, port, tokenFile, close: () => child.kill() };
}
