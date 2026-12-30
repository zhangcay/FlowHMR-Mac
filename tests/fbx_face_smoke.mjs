// Node smoke checks for the 2D FBX expression overlay weight mapping.
import assert from "node:assert/strict";
import {
  FACE_SEMANTICS, FACE_PRESETS, FACE_FADE_SECONDS, BLINK_CLOSE_SECONDS, BLINK_HOLD_SECONDS,
  BLINK_OPEN_SECONDS, faceCells, isFacePreset, presetWeights, weightsFromArkit, channelIndex,
  blendWeights, crossfadeWeights, createBlinkState, stepBlink, withBlink,
  morphWeightsFromSemantics,
} from "../tools/web/static/js/fbx-face-weights.js";

assert.equal(FACE_SEMANTICS.length, 12);
assert.ok(FACE_PRESETS.includes("auto") && FACE_PRESETS.includes("happy") && FACE_PRESETS.includes("grin"));
assert.ok(isFacePreset("wink") && !isFacePreset("nope"));

const at = (weights, name) => weights[FACE_SEMANTICS.indexOf(name)];
assert.ok(at(presetWeights("neutral"), "mouthSmile") === 0);
assert.ok(at(presetWeights("auto"), "mouthSmile") === 0);
const happy = presetWeights("happy");
assert.ok(at(happy, "happyEyeLeft") === 1 && at(happy, "happyEyeRight") === 1);
assert.ok(at(happy, "mouthSmile") > 0.5 && at(happy, "blush") > 0);
// Presets are multi-key combinations: mouth + eye + brow (+ blush).
for (const [name, required] of [
  ["smile", ["mouthSmile", "browUp", "blush"]],
  ["happy", ["mouthSmile", "happyEyeLeft", "happyEyeRight", "browUp", "blush"]],
  ["wink", ["blinkLeft", "mouthSmile", "browUp"]],
  ["surprised", ["mouthOpen", "browUp"]],
  ["sad", ["mouthFrown", "browUp"]],
  ["angry", ["browDown", "mouthFrown"]],
  ["pout", ["mouthPucker", "mouthFrown", "browUp", "blush"]],
  ["grin", ["mouthWide", "happyEyeLeft", "browUp", "blush"]],
]) {
  const weights = presetWeights(name);
  for (const semantic of required) {
    assert.ok(at(weights, semantic) > 0.1, `${name} should combine ${semantic}`);
  }
}
const blink = presetWeights("blink");
assert.ok(at(blink, "blinkLeft") === 1 && at(blink, "blinkRight") === 1);
assert.equal(Array.from(presetWeights("bogus")).some((v) => v > 0), false);

const cells = faceCells({
  layers: ["blush", "browUp", "browDown", "blinkLeft", "blinkRight", "happyEyeLeft", "happyEyeRight",
    "mouthOpen", "mouthSmile", "mouthFrown", "mouthPucker", "mouthWide"],
});
assert.deepEqual(Array.from(cells), Array.from({ length: 12 }, (_, i) => i));
const sparse = faceCells({ layers: ["mouthWide", "unknown", "blinkLeft"] });
assert.equal(sparse[FACE_SEMANTICS.indexOf("mouthWide")], 0);
assert.equal(sparse[FACE_SEMANTICS.indexOf("blinkLeft")], 2);
assert.equal(sparse[FACE_SEMANTICS.indexOf("mouthOpen")], -1);

const channels = [
  "eyeBlinkLeft", "eyeBlinkRight", "cheekSquintLeft", "cheekSquintRight", "eyeSquintLeft",
  "browInnerUp", "browOuterUpRight", "browDownLeft", "jawOpen", "mouthSmileRight",
  "mouthFrownLeft", "mouthPucker", "mouthStretchLeft",
];
const row = new Float32Array([
  0.7, 0.1, 0.5, 0.0, 0.25, 0.2, 0.6, 0.4, 0.9, 0.8, 0.3, 0.2, 0.5,
]);
const shape = (v, lo, hi) => {
  const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
  return t * t * (3 - 2 * t);
};
// Shaped mapping with paired happy-eye squint and character-left semantics.
const mapped = weightsFromArkit(channelIndex(channels), row);
const near = (a, b, message) => assert.ok(Math.abs(a - b) < 1e-5, `${message}: ${a} != ${b}`);
const blinkLeft = shape(0.7, 0.2, 0.5), blinkRight = shape(0.1, 0.2, 0.5);
const happySquint = shape(Math.max(0.25, 0.5 * 0.85), 0.35, 0.65);
near(at(mapped, "blinkLeft"), blinkLeft, "blinkLeft");
near(at(mapped, "blinkRight"), blinkRight, "blinkRight");
near(at(mapped, "happyEyeLeft"), happySquint * (1 - blinkLeft * 0.5), "happyEyeLeft");
near(at(mapped, "happyEyeRight"), happySquint * (1 - blinkRight * 0.5), "happyEyeRight");
near(at(mapped, "browUp"), shape(0.6, 0.35, 0.85), "browUp max");
near(at(mapped, "browDown"), shape(0.4, 0.25, 0.65), "browDown");
near(at(mapped, "mouthOpen"), shape(0.9, 0.05, 0.4), "mouthOpen");
near(at(mapped, "mouthSmile"), shape(0.8, 0.15, 0.5), "mouthSmile");
near(at(mapped, "mouthFrown"), shape(0.3, 0.15, 0.55), "mouthFrown");
near(at(mapped, "mouthPucker"), shape(0.2, 0.15, 0.6), "mouthPucker");
near(at(mapped, "mouthWide"), shape(0.5, 0.2, 0.7), "mouthWide");
near(at(mapped, "blush"), shape(0.5, 0.2, 0.65) * 0.6, "blush");

// Neutral Face Landmarker noise stays hidden instead of veiling the eyes.
const quiet = new Float32Array(channels.length).fill(0);
quiet[0] = 0.12; quiet[2] = 0.2; quiet[5] = 0.3; quiet[8] = 0.04;
const neutral = weightsFromArkit(channelIndex(channels), quiet);
assert.ok(Array.from(neutral).every((v) => v === 0 || v < 1e-6));

// Timing: 0.4s smoothstep crossfade between performances.
assert.equal(FACE_FADE_SECONDS, 0.4);
const zero = new Float32Array(FACE_SEMANTICS.length);
const smile = presetWeights("smile");
const start = crossfadeWeights(zero, smile, 0);
const half = crossfadeWeights(zero, smile, FACE_FADE_SECONDS / 2);
const end = crossfadeWeights(zero, smile, FACE_FADE_SECONDS);
for (let i = 0; i < FACE_SEMANTICS.length; i++) {
  near(start[i], 0, "crossfade start");
  near(half[i], smile[i] * 0.5, "crossfade midpoint");
  near(end[i], smile[i], "crossfade end");
}
const over = crossfadeWeights(smile, zero, FACE_FADE_SECONDS * 2);
for (let i = 0; i < FACE_SEMANTICS.length; i++) near(over[i], 0, "crossfade clamp");
const blended = blendWeights(smile, zero, 0.5);
assert.ok(blended[FACE_SEMANTICS.indexOf("mouthSmile")] > 0);

// Blink: close 0.09s -> hold 0.05s -> open 0.14s, then 2.2-5.2s wait.
assert.equal(BLINK_CLOSE_SECONDS, 0.09);
assert.equal(BLINK_HOLD_SECONDS, 0.05);
assert.equal(BLINK_OPEN_SECONDS, 0.14);
const rolls = [0.5, 0.9, 0.9]; // initial wait 1.4..3.4, no double blink (0.9 >= 0.18), interval roll 0.9 => 4.9s
let rollIndex = 0;
const random = () => rolls[rollIndex++] ?? 0.5;
const initial = createBlinkState(random);
assert.ok(initial.next >= 1.4 && initial.next <= 3.4);
const blinkState = { t: 0, next: 0, phase: 0, value: 0 };
near(stepBlink(blinkState, 0.045, random), 0.5, "blink closing half");
near(stepBlink(blinkState, 0.045, random), 1, "blink hold start");
near(stepBlink(blinkState, 0.05, random), 1, "blink hold end");
near(stepBlink(blinkState, 0.07, random), 0.5, "blink opening half");
near(stepBlink(blinkState, 0.07, random), 0, "blink open");
assert.equal(blinkState.phase, 0);
assert.equal(blinkState.t, 0);
near(blinkState.next, 2.2 + 0.9 * (5.2 - 2.2), "blink interval");
near(stepBlink(blinkState, blinkState.next - 0.01, random), 0, "blink waits full interval");
assert.ok(stepBlink(blinkState, 0.02, random) > 0, "blink restarts after interval");

// 18% double blink: second blink starts 0.3s later.
const doubleRolls = [0.1, 0.4, 0.2]; // first roll < 0.18 => double, then interval roll
let doubleIndex = 0;
const doubleRandom = () => doubleRolls[doubleIndex++] ?? 0.5;
const doubleBlink = { t: 0, next: 0, phase: 0, value: 0 };
stepBlink(doubleBlink, 0.09, doubleRandom);
stepBlink(doubleBlink, 0.05, doubleRandom);
stepBlink(doubleBlink, 0.14, doubleRandom); // completes, draws double-roll and arms 0.3s
near(doubleBlink.next, 0.3, "double blink delay");
near(stepBlink(doubleBlink, 0.25, doubleRandom), 0, "double blink waits 0.3s");
assert.ok(stepBlink(doubleBlink, 0.06, doubleRandom) > 0, "double blink restarts");

// Disabling blink releases a half-closed lid immediately.
const disabled = { t: 0.09, next: 0, phase: 0.09, value: 1 };
near(stepBlink(disabled, 0.01, () => 0.5, false), 0, "blink disabled");
assert.equal(disabled.value, 0);
assert.equal(disabled.phase, 0);

// Blink overlay uses max() with tracked/wink weights and fades happy-eye arcs.
const combined = withBlink(happy, 0.5);
near(at(combined, "blinkLeft"), 0.5, "blink overlay left");
near(at(combined, "blinkRight"), 0.5, "blink overlay right");
near(at(combined, "happyEyeLeft"), 0.5, "happy eye fades while closing");
const winkWeights = presetWeights("wink");
const winking = withBlink(winkWeights, 0.4);
near(at(winking, "blinkLeft"), 1, "wink keeps existing blink");
near(at(winking, "blinkRight"), 0.4, "blink overlays other eye");
near(at(winking, "mouthSmile"), at(winkWeights, "mouthSmile"), "blink keeps mouth");

// ARKit morph targets: every semantic maps onto real shape-key channels.
const morphNames = [
  "eyeBlinkLeft", "eyeBlinkRight", "eyeWideLeft", "eyeWideRight", "eyeSquintLeft",
  "eyeSquintRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
  "browDownLeft", "browDownRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight",
  "mouthFrownLeft", "mouthFrownRight", "mouthPucker", "mouthStretchLeft",
  "mouthStretchRight", "cheekSquintLeft", "cheekSquintRight",
];
const zeroMorph = morphWeightsFromSemantics(zero);
assert.deepEqual(Object.keys(zeroMorph).sort(), [...morphNames].sort());
assert.ok(Object.values(zeroMorph).every((v) => v === 0));
const blinkMorph = morphWeightsFromSemantics(presetWeights("blink"));
near(blinkMorph.eyeBlinkLeft, 1, "blink morph left");
near(blinkMorph.eyeBlinkRight, 1, "blink morph right");
near(blinkMorph.mouthSmileLeft, 0, "blink morph keeps mouth neutral");
const happyMorph = morphWeightsFromSemantics(presetWeights("happy"));
assert.ok(happyMorph.eyeBlinkLeft > 0.5 && happyMorph.eyeBlinkRight > 0.5, "happy closes both eyes");
assert.ok(happyMorph.cheekSquintLeft > 0.2 && happyMorph.eyeSquintLeft > 0.2, "happy squints cheeks/eyes");
assert.ok(happyMorph.mouthSmileLeft > 0.5 && happyMorph.mouthSmileRight > 0.5, "happy smiles");
const winkMorph = morphWeightsFromSemantics(presetWeights("wink"));
near(winkMorph.eyeBlinkLeft, 1, "wink closes one eye");
near(winkMorph.eyeBlinkRight, 0, "wink keeps other eye open");
const surprisedMorph = morphWeightsFromSemantics(presetWeights("surprised"));
assert.ok(surprisedMorph.jawOpen > 0.1 && surprisedMorph.browInnerUp > 0.1, "surprised opens jaw + brows");
assert.ok(surprisedMorph.browOuterUpLeft > 0 && surprisedMorph.eyeWideLeft > 0, "surprised widens eyes");
const grinMorph = morphWeightsFromSemantics(presetWeights("grin"));
assert.ok(grinMorph.mouthStretchLeft > 0.1 && grinMorph.mouthStretchRight > 0.1, "grin stretches mouth");
const sadMorph = morphWeightsFromSemantics(presetWeights("sad"));
assert.ok(sadMorph.mouthFrownLeft > 0.1 && sadMorph.mouthFrownRight > 0.1, "sad frowns");
const poutMorph = morphWeightsFromSemantics(presetWeights("pout"));
assert.ok(poutMorph.mouthPucker > 0.1, "pout puckers");
// Blend shapes receive a value in [0, 1] even for out-of-range input.
for (const value of Object.values(morphWeightsFromSemantics(new Float32Array(FACE_SEMANTICS.length).fill(4)))) {
  assert.ok(value >= 0 && value <= 1);
}

console.log("FBX_FACE_OK");
