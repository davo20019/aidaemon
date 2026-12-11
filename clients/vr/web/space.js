// Where bodies go, so that no two share a place: the seats of a room's
// agents (on its small platform, and around the owner once it is brought
// close), where the other rooms wait meanwhile, and the push that keeps
// moving bodies apart (an agent called over, the owner walking about).
// Pure numbers, in metres and radians: no three.js, no drawing.

/** A pod's footprint: its cowling and the engines at its sides. */
export const POD_R = 0.42;
/** The air kept between two pods. */
export const CLEAR = 0.14;
/** Centre to centre, two pods side by side. */
export const GAP = 2 * POD_R + CLEAR;
/** A room's platform, in its own metres. */
export const PLATFORM_R = 1.6;
/** What agents keep from the owner: an arm's length past their body. */
export const OWNER_R = 0.45;

// The council: agents at one distance from the owner, where people who
// talk stand (Hall's social distance, 1.2 to 3.6 m), each in plain sight
// and none farther round than a comfortable turn of the head.
const COUNCIL_NEAR = 2.1;
const COUNCIL_STEP = rad(27);
const COUNCIL_REACH = rad(50);

function rad(degrees) {
  return (degrees * Math.PI) / 180;
}

/**
 * `n` agents around the owner, the first (the lead) straight ahead and the
 * rest alternating left and right: {radius, step, reach, seats: [{x, z,
 * yaw}]}, the owner at the origin facing -z, each seat facing them. More
 * agents sit closer in angle and farther off, always a pod apart.
 */
export function council(n) {
  const sides = Math.ceil(Math.max(0, n - 1) / 2);
  const step = Math.min(COUNCIL_STEP, sides ? COUNCIL_REACH / sides : COUNCIL_STEP);
  const radius = Math.max(COUNCIL_NEAR, GAP / (2 * Math.sin(step / 2)));
  const seats = Array.from({ length: n }, (_, i) => {
    const angle = (i % 2 ? -1 : 1) * Math.ceil(i / 2) * step;
    const x = radius * Math.sin(angle);
    const z = -radius * Math.cos(angle);
    return { x, z, yaw: Math.atan2(-x, -z) };
  });
  return { radius, step, reach: sides * step, seats };
}

/**
 * `n` agents on their room's small platform, as large as fit without
 * touching: {scale, seats: [{x, z, yaw}]}, the owner's side at +z. The lead
 * sits at the back (in the middle of six or seven), so none hides it.
 */
export function platform(n) {
  const inside = PLATFORM_R - 0.05;
  if (n <= 1) return { scale: 2.2, seats: n ? [{ x: 0, z: 0, yaw: 0 }] : [] };
  const middle = n > 5;
  const ring = middle ? n - 1 : n;
  const s = Math.sin(Math.PI / ring);
  const r = Math.min((inside * s) / (1 + s), middle ? inside / 3 : Infinity);
  const out = inside - r;
  // From the back, alternating sides; a gap at the front.
  const turns = Array.from({ length: ring }, (_, i) => {
    const t = ((ring % 2 ? Math.ceil(i / 2) : Math.floor(i / 2) + 0.5) * 2 * Math.PI) / ring;
    return Math.PI - t * (i % 2 ? -1 : 1);
  });
  const seats = turns.map((t) => ({ x: out * Math.sin(t), z: out * Math.cos(t), yaw: 0 }));
  if (middle) seats.unshift({ x: 0, z: 0, yaw: 0 });
  return { scale: (r - 0.03) / POD_R, seats };
}

/**
 * Where the rooms not brought close wait: `angles` are theirs around the
 * owner now (0 ahead, right positive); what comes back is where each goes,
 * out to the sides and behind, in the same order, evenly apart.
 */
export function aside(angles, from = rad(76), to = rad(174)) {
  const out = new Array(angles.length);
  for (const side of [-1, 1]) {
    const here = angles.map((a, i) => ({ a, i })).filter(({ a }) => (side > 0 ? a >= 0 : a < 0));
    here.sort((p, q) => Math.abs(p.a) - Math.abs(q.a) || p.i - q.i);
    const step = Math.min(rad(16), (to - from) / Math.max(1, here.length - 1));
    here.forEach(({ i }, k) => { out[i] = side * (from + k * step); });
  }
  return out;
}

/**
 * Push `bodies` ({x, z, r, still}) apart until none overlap, in place. A
 * `still` one (the owner, the console) is gone around, never pushed.
 */
export function apart(bodies, rounds = 12) {
  for (let k = 0; k < rounds; k++) {
    let moved = false;
    for (let i = 0; i < bodies.length; i++) {
      for (let j = i + 1; j < bodies.length; j++) {
        const a = bodies[i];
        const b = bodies[j];
        if (a.still && b.still) continue;
        let dx = b.x - a.x;
        let dz = b.z - a.z;
        let d = Math.hypot(dx, dz);
        const want = a.r + b.r;
        if (d >= want - 1e-4) continue;
        moved = true;
        if (d < 1e-6) { dx = i % 2 ? -1 : 1; dz = 0; d = 1; }
        const push = (want - Math.hypot(b.x - a.x, b.z - a.z)) / d;
        const share = a.still ? 0 : b.still ? 1 : 0.5;
        a.x -= dx * push * share;
        a.z -= dz * push * share;
        b.x += dx * push * (1 - share);
        b.z += dz * push * (1 - share);
      }
    }
    if (!moved) break;
  }
  return bodies;
}

/**
 * Which seat each of `ids` takes, kept in `kept` (a Map it updates): an
 * agent holds its seat while it is here, whatever order the room lists it
 * in; a new one takes the first free. The lead's is always the first.
 * Answers how many seats there are.
 */
export function seat(kept, ids, lead) {
  for (const id of [...kept.keys()]) if (!ids.includes(id)) kept.delete(id);
  if (ids.includes(lead)) {
    for (const [id, s] of kept) if (s === 0 && id !== lead) kept.delete(id);
    kept.set(lead, 0);
  }
  for (const id of ids) {
    if (kept.has(id)) continue;
    const taken = new Set(kept.values());
    let free = 1;
    while (taken.has(free)) free++;
    kept.set(id, free);
  }
  return Math.max(0, ...kept.values()) + 1;
}
