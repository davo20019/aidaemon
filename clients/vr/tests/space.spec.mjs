// Where bodies go (web/space.js): no two pods ever share a place.

import { test, expect } from "@playwright/test";
import { GAP, PLATFORM_R, POD_R, apart, aside, council, platform, seat } from "../web/space.js";

const nearest = (points) => {
  let least = Infinity;
  for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++) least = Math.min(least, Math.hypot(points[i].x - points[j].x, points[i].z - points[j].z));
  return least;
};

test("agents brought close sit a pod apart, in sight, at a talking distance", () => {
  for (let n = 1; n <= 7; n++) {
    const { seats, radius } = council(n);
    expect(seats).toHaveLength(n);
    if (n > 1) expect(nearest(seats)).toBeGreaterThanOrEqual(GAP - 1e-9);
    expect(radius).toBeGreaterThan(1.2);
    expect(radius).toBeLessThan(3.6);
    for (const s of seats) expect(Math.abs(Math.atan2(s.x, -s.z))).toBeLessThanOrEqual((50 * Math.PI) / 180 + 1e-9);
    // The lead straight ahead.
    expect(seats[0].x).toBe(0);
  }
});

test("agents on their platform never touch and stay on it", () => {
  for (let n = 1; n <= 7; n++) {
    const { scale, seats } = platform(n);
    expect(seats).toHaveLength(n);
    const r = POD_R * scale;
    if (n > 1) expect(nearest(seats)).toBeGreaterThanOrEqual(2 * r);
    for (const s of seats) expect(Math.hypot(s.x, s.z) + r).toBeLessThanOrEqual(PLATFORM_R);
  }
});

test("rooms waiting aside keep their order, clear of what is ahead and of each other", () => {
  const home = [0, -20, 20, -40, 40, -60, 60, -80, 10, -30, 30, -50, 50, -70, 70].map((d) => (d * Math.PI) / 180);
  const out = aside(home);
  const at = out.map((a) => ({ x: 3.4 * Math.sin(a), z: -3.4 * Math.cos(a) }));
  expect(nearest(at)).toBeGreaterThan(2 * PLATFORM_R * 0.19);
  for (const a of out) expect(Math.abs(a)).toBeGreaterThan((70 * Math.PI) / 180);
});

test("bodies that meet are pushed apart, around what stays still", () => {
  const owner = { x: 0, z: 0, r: 0.45, still: true };
  const pods = [{ x: 0.1, z: -0.2, r: 0.49 }, { x: 0.1, z: -0.2, r: 0.49 }, { x: 0.5, z: -0.3, r: 0.49 }];
  apart([owner, ...pods], 60);
  expect(owner).toMatchObject({ x: 0, z: 0 });
  expect(nearest(pods)).toBeGreaterThan(0.97);
  for (const p of pods) expect(Math.hypot(p.x, p.z)).toBeGreaterThan(0.93);
});

test("an agent keeps its seat however the room lists it", () => {
  const kept = new Map();
  expect(seat(kept, ["lead", "a", "b", "c"], "lead")).toBe(4);
  const before = new Map(kept);
  expect(seat(kept, ["lead", "c", "a", "b"], "lead")).toBe(4);
  expect(kept).toEqual(before);
  // One leaves and another comes: it takes the empty seat.
  seat(kept, ["lead", "c", "b"], "lead");
  seat(kept, ["lead", "c", "b", "d"], "lead");
  expect(kept.get("d")).toBe(before.get("a"));
  expect(kept.get("b")).toBe(before.get("b"));
});
