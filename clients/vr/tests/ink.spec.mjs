// The whiteboard's contents (web/ink.js): what shows, undoing, keeping it.
import { test, expect } from "@playwright/test";
import { H, Ink, NOTE_H, NOTE_W, Steady, W } from "../web/ink.js";

const store = () => {
  const kept = new Map();
  return { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v) };
};

test("a wipe and each stroke can be undone, and what shows is kept", () => {
  const s = store();
  const ink = new Ink(s);
  expect(ink.empty).toBe(true);
  ink.stroke([0, 0, 0.1, 0.1]);
  ink.note("A cache in front", "Voice", "#fff1a6");
  const drawn = ink.version;
  ink.wipe();
  expect(ink.empty).toBe(true);
  ink.undo();
  expect(ink.empty).toBe(false);
  expect(ink.version).toBeGreaterThan(drawn);
  const again = new Ink(s);
  expect(again.now().notes[0].text).toBe("A cache in front");
  expect(again.now().strokes).toHaveLength(1);
  // A note made after a reload is another one.
  const id = again.note("Two regions", "Voice", "#fff1a6");
  expect(again.now().notes.map((n) => n.id)).toContain(id);
  expect(new Set(again.now().notes.map((n) => n.id)).size).toBe(2);
});

test("notes never cover each other and stay on the board", () => {
  const ink = new Ink(store());
  for (let i = 0; i < 20; i++) ink.note(`Idea ${i}`, "Voice", "#fff1a6");
  const { notes } = ink.now();
  expect(notes).toHaveLength(12);
  for (const [i, a] of notes.entries()) {
    expect(Math.abs(a.x)).toBeLessThanOrEqual(W / 2 - NOTE_W / 2);
    expect(Math.abs(a.y)).toBeLessThanOrEqual(H / 2 - NOTE_H / 2);
    for (const b of notes.slice(i + 1)) expect(Math.abs(a.x - b.x) >= NOTE_W || Math.abs(a.y - b.y) >= NOTE_H).toBe(true);
  }
  ink.move(notes[0].id, 9, 9);
  const moved = ink.now().notes.find((n) => n.id === notes[0].id);
  expect(moved.x).toBeCloseTo(W / 2 - NOTE_W / 2);
  expect(ink.noteAt(moved.x, moved.y)).not.toBe(null);
});

test("a trembling hand draws a steady line, a fast one is followed", () => {
  const still = new Steady();
  let most = 0;
  for (let i = 0; i < 90; i++) {
    still.to(0.0015 * Math.sin(i * 2.7), 0, 1 / 72);
    if (i > 10) most = Math.max(most, Math.abs(still.x));
  }
  expect(most).toBeLessThan(0.001);
  const fast = new Steady();
  for (let i = 0; i <= 36; i++) fast.to(i * 0.02, 0, 1 / 72);
  expect(0.72 - fast.x).toBeLessThan(0.03);
});
