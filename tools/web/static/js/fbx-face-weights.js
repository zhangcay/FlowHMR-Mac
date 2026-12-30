// Pure mapping for the 2D FBX expression overlay (no Three.js dependency so
// Node smoke tests can import it like pmx-face.js).  The 12 semantics match
// the face atlas layers produced by character_v2/scripts/make_face_expressions.py.
export const FACE_SEMANTICS = Object.freeze([
  "blush", "browUp", "browDown", "blinkLeft", "blinkRight",
  "happyEyeLeft", "happyEyeRight",
  "mouthOpen", "mouthSmile", "mouthFrown", "mouthPucker", "mouthWide",
]);

const SEMANTIC_INDEX = new Map(FACE_SEMANTICS.map((name, index) => [name, index]));
const clamp = (value) => (Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0);

// Manual preview poses.  "auto" follows the tracked ARKit payload instead;
// selecting any other preset overrides tracking until "auto" is chosen again.
const PRESET_DEFS = {
  auto: {},
  neutral: {},
  smile: { mouthSmile: 1 },
  happy: { mouthSmile: 0.85, happyEyeLeft: 1, happyEyeRight: 1, blush: 0.55 },
  blink: { blinkLeft: 1, blinkRight: 1 },
  wink: { blinkLeft: 1, mouthSmile: 0.45 },
  surprised: { mouthOpen: 1, browUp: 0.9 },
  sad: { mouthFrown: 1, browUp: 0.55 },
  angry: { browDown: 1, mouthFrown: 0.65 },
  pout: { mouthPucker: 1, blush: 0.4 },
  grin: { mouthWide: 1, mouthOpen: 0.35, happyEyeLeft: 0.85, happyEyeRight: 0.85, blush: 0.5 },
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
