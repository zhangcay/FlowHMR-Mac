// Pure mapping and timing for the 2D FBX expression overlay (no Three.js
// dependency so Node smoke tests can import it like pmx-face.js).  The 12
// semantics match the face atlas layers produced by
// character_v2/scripts/make_face_expressions.py.
export const FACE_SEMANTICS = Object.freeze([
  "blush", "browUp", "browDown", "blinkLeft", "blinkRight",
  "happyEyeLeft", "happyEyeRight",
  "mouthOpen", "mouthSmile", "mouthFrown", "mouthPucker", "mouthWide",
]);

const SEMANTIC_INDEX = new Map(FACE_SEMANTICS.map((name, index) => [name, index]));
const clamp = (value) => (Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0);
const smooth = (t) => t * t * (3 - 2 * t);

// Timing constants ported from openagi/Lumen3D (blink close 0.09s / hold
// 0.05s / open 0.14s, random wait 2.2-5.2s, 18% chance of a double blink
// 0.3s later, 0.4s crossfade between performance styles).
export const FACE_FADE_SECONDS = 0.4;
export const BLINK_CLOSE_SECONDS = 0.09;
export const BLINK_HOLD_SECONDS = 0.05;
export const BLINK_OPEN_SECONDS = 0.14;
export const BLINK_PHASE_SECONDS = BLINK_CLOSE_SECONDS + BLINK_HOLD_SECONDS + BLINK_OPEN_SECONDS;
export const BLINK_INTERVAL_MIN = 2.2;
export const BLINK_INTERVAL_MAX = 5.2;
export const BLINK_INITIAL_MIN = 1.4;
export const BLINK_INITIAL_MAX = 3.4;
export const BLINK_DOUBLE_CHANCE = 0.18;
export const BLINK_DOUBLE_DELAY = 0.3;

// Manual preview poses.  "auto" follows the tracked ARKit payload instead;
// selecting any other preset overrides tracking until "auto" is chosen again.
// Like openagi's EXPR list, every expression is a multi-key combination (mouth
// + eye + brow + blush) rather than a single switch.
const PRESET_DEFS = {
  auto: {},
  neutral: {},
  smile: {
    // Eyes stay open: the atlas only has closed-eye art (happy arcs), and a
    // half-transparent closed lash over the cleaned lid reads as a hollow
    // socket, so gentle smiles keep the original open eyes.
    mouthSmile: 0.78, browUp: 0.3, blush: 0.35,
  },
  happy: {
    mouthSmile: 0.9, happyEyeLeft: 1, happyEyeRight: 1,
    browUp: 0.3, blush: 0.7,
  },
  blink: { blinkLeft: 1, blinkRight: 1 },
  wink: {
    // One eye fully closed, the other stays open (true wink).
    blinkLeft: 1, mouthSmile: 0.55,
    browUp: 0.2, blush: 0.3,
  },
  surprised: { mouthOpen: 0.85, browUp: 0.9, blush: 0.15 },
  sad: { mouthFrown: 0.85, browUp: 0.55, blush: 0.15 },
  angry: { browDown: 0.95, mouthFrown: 0.75, blush: 0.25 },
  pout: { mouthPucker: 0.9, mouthFrown: 0.2, browUp: 0.3, blush: 0.45 },
  grin: {
    mouthWide: 0.95, happyEyeLeft: 1, happyEyeRight: 1,
    browUp: 0.25, blush: 0.6,
  },
};

export const FACE_PRESETS = Object.freeze(Object.keys(PRESET_DEFS));
export const isFacePreset = (name) => typeof name === "string" && Object.hasOwn(PRESET_DEFS, name);

export function presetWeights(name) {
  const weights = new Float32Array(FACE_SEMANTICS.length);
  const def = PRESET_DEFS[isFacePreset(name) ? name : "neutral"];
  for (const [semantic, value] of Object.entries(def)) {
    const index = SEMANTIC_INDEX.get(semantic);
    if (index != null) weights[index] = clamp(value);
  }
  return weights;
}

// Map the atlas descriptor's layer names to the fixed semantic slots.
export function faceCells(spec) {
  const cells = new Float32Array(FACE_SEMANTICS.length).fill(-1);
  const layers = Array.isArray(spec?.layers) ? spec.layers : [];
  layers.forEach((name, cell) => {
    const index = SEMANTIC_INDEX.get(name);
    if (index != null) cells[index] = cell;
  });
  return cells;
}

export function channelIndex(channels) {
  const index = new Map();
  if (Array.isArray(channels)) channels.forEach((name, i) => index.set(String(name).toLowerCase(), i));
  return index;
}

// ------------------------------------------------------------------ timing

/** Smoothstep crossfade between two weight vectors (t is 0..1 over 0.4s). */
export function blendWeights(from, to, t) {
  const e = smooth(clamp(t));
  const out = new Float32Array(FACE_SEMANTICS.length);
  for (let i = 0; i < out.length; i++) {
    const a = Number.isFinite(from?.[i]) ? clamp(from[i]) : 0;
    const b = Number.isFinite(to?.[i]) ? clamp(to[i]) : 0;
    out[i] = a + (b - a) * e;
  }
  return out;
}

/** Crossfade helper taking elapsed seconds and optional duration. */
export function crossfadeWeights(from, to, elapsed, duration = FACE_FADE_SECONDS) {
  const span = Number.isFinite(duration) && duration > 0 ? duration : FACE_FADE_SECONDS;
  return blendWeights(from, to, (Number.isFinite(elapsed) ? elapsed : 0) / span);
}

function randomBetween(random, lo, hi) {
  const value = (typeof random === "function" ? random() : Math.random());
  return lo + clamp(value) * (hi - lo);
}

/** Fresh procedural blink state (same initial delay as openagi's liveState). */
export function createBlinkState(random = Math.random) {
  return { t: 0, next: randomBetween(random, BLINK_INITIAL_MIN, BLINK_INITIAL_MAX), phase: 0, value: 0 };
}

/**
 * Advance the blink clock by dt seconds and return the current eye-closure
 * weight (0 open .. 1 closed).  Mirrors openagi/Lumen3D tickLive:
 * close 0.09s -> hold 0.05s -> open 0.14s, then wait 2.2-5.2s (or 0.3s with
 * 18% probability for a double blink).  Disabling releases any half-closed lid.
 */
export function stepBlink(state, dt, random = Math.random, enabled = true) {
  const step = Number.isFinite(dt) ? Math.max(0, dt) : 0;
  if (!enabled) {
    const wasActive = state.value > 0 || state.phase > 0;
    state.value = 0;
    state.phase = 0;
    state.t = 0;
    if (wasActive) state.next = randomBetween(random, BLINK_INITIAL_MIN, BLINK_INITIAL_MAX);
    return 0;
  }
  state.t += step;
  if (state.t < state.next) {
    if (state.value > 0) state.value = 0;
    return 0;
  }
  state.phase += step;
  const ph = state.phase;
  let value;
  if (ph < BLINK_CLOSE_SECONDS) value = ph / BLINK_CLOSE_SECONDS;
  else if (ph < BLINK_CLOSE_SECONDS + BLINK_HOLD_SECONDS) value = 1;
  else if (ph < BLINK_PHASE_SECONDS) {
    value = 1 - (ph - BLINK_CLOSE_SECONDS - BLINK_HOLD_SECONDS) / BLINK_OPEN_SECONDS;
  } else {
    state.phase = 0;
    state.t = 0;
    value = 0;
    const roll = typeof random === "function" ? random() : Math.random();
    state.next = roll < BLINK_DOUBLE_CHANCE
      ? BLINK_DOUBLE_DELAY
      : randomBetween(random, BLINK_INTERVAL_MIN, BLINK_INTERVAL_MAX);
  }
  state.value = clamp(value);
  return state.value;
}

/**
 * Overlay the procedural blink on an expression weight vector.  Existing
 * tracked/wink blink is kept with max(); happy-eye arcs fade out while the
 * lids are closing so the two closed-eye artworks never stack visibly.
 */
export function withBlink(weights, close = 0) {
  const out = new Float32Array(FACE_SEMANTICS.length);
  for (let i = 0; i < out.length; i++) out[i] = Number.isFinite(weights?.[i]) ? clamp(weights[i]) : 0;
  const c = clamp(close);
  if (c > 0) {
    const left = SEMANTIC_INDEX.get("blinkLeft");
    const right = SEMANTIC_INDEX.get("blinkRight");
    const happyLeft = SEMANTIC_INDEX.get("happyEyeLeft");
    const happyRight = SEMANTIC_INDEX.get("happyEyeRight");
    out[left] = Math.max(out[left], c);
    out[right] = Math.max(out[right], c);
    out[happyLeft] *= 1 - c;
    out[happyRight] *= 1 - c;
  }
  return out;
}

// MediaPipe reports small non-zero values for a neutral face and intermediate
// values while an eyelid is halfway down.  The overlay replaces whole eye
// regions with clean skin before drawing 2D lash art, so partial weights look
// like pale, veiled eyes.  Shape each channel so an expression either clearly
// appears or stays hidden, like the hand-authored presets.
const shape = (value, lo, hi) => {
  const t = clamp((clamp(value) - lo) / Math.max(1e-6, hi - lo));
  return t * t * (3 - 2 * t);
};

// Convert one ARKit 52 row into the 12 overlay weights.  Character-left is the
// screen-right eye, matching ARKit eyeBlinkLeft and the atlas mask's R channel.
export function weightsFromArkit(index, row) {
  const weights = new Float32Array(FACE_SEMANTICS.length);
  const at = (name) => {
    const slot = index.get(name);
    return slot == null ? 0 : clamp(row?.[slot]);
  };
  const blinkLeft = shape(at("eyeblinkleft"), 0.2, 0.5);
  const blinkRight = shape(at("eyeblinkright"), 0.2, 0.5);
  const cheekLeft = at("cheeksquintleft");
  const cheekRight = at("cheeksquintright");
  // Smiling squints both eyes together; take the stronger side so a slightly
  // asymmetric tracker reading never leaves one eye veiled and the other shut.
  const happy = Math.max(at("eyesquintleft"), at("eyesquintright"),
    cheekLeft * 0.85, cheekRight * 0.85);
  const happyEye = shape(happy, 0.35, 0.65);
  const set = (name, value) => { weights[SEMANTIC_INDEX.get(name)] = clamp(value); };
  set("blinkLeft", blinkLeft);
  set("blinkRight", blinkRight);
  set("happyEyeLeft", happyEye * (1 - blinkLeft * 0.5));
  set("happyEyeRight", happyEye * (1 - blinkRight * 0.5));
  set("browUp", shape(Math.max(at("browinnerup"), at("browouterupleft"), at("browouterupright")), 0.35, 0.85));
  set("browDown", shape(Math.max(at("browdownleft"), at("browdownright")), 0.25, 0.65));
  set("mouthOpen", shape(at("jawopen"), 0.05, 0.4));
  set("mouthSmile", shape(Math.max(at("mouthsmileleft"), at("mouthsmileright")), 0.15, 0.5));
  set("mouthFrown", shape(Math.max(at("mouthfrownleft"), at("mouthfrownright")), 0.15, 0.55));
  set("mouthPucker", shape(at("mouthpucker"), 0.15, 0.6));
  set("mouthWide", shape(Math.max(at("mouthstretchleft"), at("mouthstretchright")), 0.2, 0.7));
  set("blush", shape(Math.max(cheekLeft, cheekRight), 0.2, 0.65) * 0.6);
  return weights;
}

// Convert the 12 overlay semantics into ARKit morph-target weights (0..1).
// Used by the real shape-key preview; ignore targets the mesh does not carry.
export function morphWeightsFromSemantics(weights) {
  const at = (name) => clamp(weights?.[SEMANTIC_INDEX.get(name)]);
  const blinkLeft = at("blinkLeft");
  const blinkRight = at("blinkRight");
  const happyLeft = at("happyEyeLeft");
  const happyRight = at("happyEyeRight");
  const browUp = at("browUp");
  const browDown = at("browDown");
  const smile = at("mouthSmile");
  const wide = at("mouthWide");
  const squintLeft = clamp(Math.max(happyLeft * 0.5, smile * 0.22));
  const squintRight = clamp(Math.max(happyRight * 0.5, smile * 0.22));
  return {
    eyeBlinkLeft: clamp(Math.max(blinkLeft, happyLeft)),
    eyeBlinkRight: clamp(Math.max(blinkRight, happyRight)),
    eyeSquintLeft: squintLeft,
    eyeSquintRight: squintRight,
    eyeWideLeft: clamp(at("mouthOpen") * 0.18),
    eyeWideRight: clamp(at("mouthOpen") * 0.18),
    browInnerUp: clamp(browUp),
    browOuterUpLeft: clamp(browUp * 0.8),
    browOuterUpRight: clamp(browUp * 0.8),
    browDownLeft: browDown,
    browDownRight: browDown,
    jawOpen: at("mouthOpen"),
    mouthSmileLeft: smile,
    mouthSmileRight: smile,
    mouthFrownLeft: at("mouthFrown"),
    mouthFrownRight: at("mouthFrown"),
    mouthPucker: at("mouthPucker"),
    mouthStretchLeft: wide,
    mouthStretchRight: wide,
    cheekSquintLeft: clamp(Math.max(happyLeft * 0.6, smile * 0.35)),
    cheekSquintRight: clamp(Math.max(happyRight * 0.6, smile * 0.35)),
  };
}
