// What the VR room's Rust asks of the page beyond the app's browser.js:
// requests, timers and the clock.

/** A request: [status, body text]; throws when nothing answered. */
export async function http(method, url, body) {
  const init = { method, headers: {} };
  if (body !== undefined && body !== null && method !== "GET") {
    init.body = body;
    init.headers["content-type"] = "application/json";
  }
  const response = await fetch(url, init);
  return [response.status, await response.text()];
}

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}
