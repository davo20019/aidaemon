// The built site served as a static host serves it: files from a folder,
// with the header rules of its _headers (the content policy included).

import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const types = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".json": "application/json" };

function rules(dir) {
  const out = [];
  let current = null;
  for (const line of fs.readFileSync(path.join(dir, "_headers"), "utf8").split("\n")) {
    if (!line.trim() || line.startsWith("#")) continue;
    if (!line.startsWith(" ")) out.push((current = { pattern: line.trim(), headers: [] }));
    // "! Name" takes away what an earlier rule set (the host's syntax).
    else if (line.trim().startsWith("!")) current.headers.push([line.trim().slice(1).trim(), null]);
    else current.headers.push(line.trim().split(/:\s(.*)/s).slice(0, 2));
  }
  return out;
}

const matches = (pattern, url) =>
  pattern.endsWith("*") ? url.startsWith(pattern.slice(0, -1)) : pattern.startsWith("/*.") ? url.endsWith(pattern.slice(2)) : url === pattern;

export async function staticSite(dir) {
  const headerRules = rules(dir);
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, "http://x").pathname;
    const file = path.join(dir, url.endsWith("/") ? `${url}index.html` : url);
    if (!file.startsWith(dir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404);
      res.end();
      return;
    }
    for (const rule of headerRules) if (matches(rule.pattern, url)) for (const [k, v] of rule.headers) v === null ? res.removeHeader(k) : res.setHeader(k, v);
    res.setHeader("content-type", types[path.extname(file)] ?? "application/octet-stream");
    res.end(fs.readFileSync(file));
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => new Promise((r) => { server.closeAllConnections(); server.close(r); }) };
}
