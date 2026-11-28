// Loaded as an ES module so probe.js can detect ES-module + dynamic import()
// support without risking a parse error on older browsers.
window.__aidaemonEsmSupported = true;
window.__aidaemonLoadRemote = async function () {
  var mod = await import("./remote/aidaemon_app_remote.js");
  await mod.default();
  return mod;
};
