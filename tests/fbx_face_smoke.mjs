// Node smoke checks for the 2D FBX expression overlay weight mapping.
import assert from "node:assert/strict";
import {
  FACE_SEMANTICS, FACE_PRESETS, faceCells, isFacePreset, presetWeights, weightsFromArkit, channelIndex,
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

console.log("FBX_FACE_OK");
