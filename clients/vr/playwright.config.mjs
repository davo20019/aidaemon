// The VR room's browser tests: Chromium against the demo gateway, with a
// stand-in voice model, a fake microphone and an emulated headset (IWER).
// Build first: SKIP_REMOTE=1 ./build.sh, and the demo gateway
// (cargo build -p aidaemon-client-gateway --example demo_gateway).
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "tests",
  testMatch: /.*\.spec\.mjs/,
  // CI's runners draw in software GL, several times slower than a desktop.
  timeout: process.env.CI ? 240_000 : 120_000,
  workers: 1,
  reporter: [["list"]],
  use: {
    browserName: "chromium",
    viewport: { width: 1280, height: 800 },
    permissions: ["microphone"],
    // The stand-in voice model listens on ws:, which the gateway's content
    // policy refuses (it allows the real one's wss:).
    bypassCSP: true,
    trace: "off",
    launchOptions: {
      args: [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        "--autoplay-policy=no-user-gesture-required",
      ],
    },
  },
});
