// Real shape-key facial animation for skinned FBX characters.  The mesh owns
// ARKit-named morph targets (eyeBlinkLeft, jawOpen, mouthSmileLeft, ...) built
// by character_v2/scripts/add_face_shapekeys.py; this controller drives
// mesh.morphTargetInfluences from the tracked ARKit payload or manual presets,
// reusing the same 0.4s crossfade / procedural blink timing as the 2D overlay.
import { actorFaceRows } from "./pmx-face.js";
import {
  FACE_SEMANTICS, FACE_FADE_SECONDS,
  blendWeights, channelIndex, createBlinkState, isFacePreset,
  morphWeightsFromSemantics, presetWeights, stepBlink, weightsFromArkit, withBlink,
} from "./fbx-face-weights.js";

const COUNT = FACE_SEMANTICS.length;
const ZERO = new Float32Array(COUNT);

function findMesh(rig) {
  if (rig?.mesh) return rig.mesh;
  return null;
}

/** Attach a morph-target expression controller to one cloned FBX preview. */
export function createFbxMorphFacePreview(cloneRoot, asset) {
  const rig = asset.getRig?.(cloneRoot);
  if (!rig) return null;
  const meshes = [];
  if (findMesh(rig)) meshes.push(findMesh(rig));
  for (const extra of rig.additionalRigs ?? []) if (findMesh(extra)) meshes.push(findMesh(extra));
  const controllers = [];
  for (const mesh of meshes) {
    const dictionary = mesh.morphTargetDictionary;
    const baseInfluences = mesh.morphTargetInfluences;
    if (!dictionary || !baseInfluences?.length) continue;
    // clone(true) copies the influences array, but slice defensively so two
    // previews of the same asset can never share facial state.
    const influences = baseInfluences.slice();
    mesh.morphTargetInfluences = influences;
    const targets = [];
    for (const [name, target] of Object.entries(morphWeightsFromSemantics(ZERO))) {
      const index = dictionary[name];
      if (Number.isInteger(index) && index >= 0 && index < influences.length) {
        targets.push({ name, index });
      }
    }
    if (targets.length) controllers.push({ mesh, influences, targets });
  }
  if (!controllers.length) return null;

  let disposed = false;
  let preset = "auto";
  let source = null;
  let lastFrame = -1;
  let started = false;
  let lastAutoReady = false;
  let fade = null;
  const base = new Float32Array(COUNT);
  const fadeTarget = new Float32Array(COUNT);
  const tracked = new Float32Array(COUNT);
  const current = new Float32Array(COUNT);
  const scratch = new Float32Array(COUNT);
  const blinkState = createBlinkState();
  let blinkValue = 0;

  function sourceCount() {
    return source?.frames ? source.frames.length / COUNT : 0;
  }

  function trackedAt(frame) {
    tracked.fill(0);
    const count = sourceCount();
    if (!source?.ready || !(frame >= 0 && frame < count)) return false;
    const offset = frame * COUNT;
    for (let i = 0; i < COUNT; i++) tracked[i] = source.frames[offset + i];
    return true;
  }

  function blinkEnabled() {
    return preset !== "auto" || !!source?.ready;
  }

  function writeDisplay() {
    const close = blinkEnabled() ? blinkValue : 0;
    for (let i = 0; i < COUNT; i++) scratch[i] = base[i];
    const out = withBlink(scratch, close);
    for (let i = 0; i < COUNT; i++) current[i] = out[i];
    const morph = morphWeightsFromSemantics(out);
    let active = false;
    for (const { mesh, influences, targets } of controllers) {
      for (const { name, index } of targets) {
        const value = morph[name] ?? 0;
        influences[index] = value;
        if (value > 0.001) active = true;
      }
    }
    return active;
  }

  function startFade(to, immediate) {
    if (immediate || !started) {
      base.set(to);
      started = true;
      fade = null;
    } else {
      fade = { from: base.slice(), elapsed: 0 };
    }
    fadeTarget.set(to);
  }

  function advanceFade(dt) {
    if (!fade) return false;
    fade.elapsed += Math.max(0, Number.isFinite(dt) ? dt : 0);
    const t = Math.min(1, fade.elapsed / FACE_FADE_SECONDS);
    base.set(blendWeights(fade.from, fadeTarget, t));
    if (t >= 1) fade = null;
    return true;
  }

  function setWeightsImmediate(weights) {
    for (let i = 0; i < COUNT; i++) {
      const value = Number.isFinite(weights?.[i]) ? Math.max(0, Math.min(1, weights[i])) : 0;
      base[i] = value;
      fadeTarget[i] = value;
    }
    started = true;
    fade = null;
    return writeDisplay();
  }

  function setSource(payload, person, start, frameCount, scene) {
    if (disposed) return false;
    if (source && source.payload === payload && source.person === person && source.start === start
        && source.frameCount === frameCount && source.scene === scene) return source.ready;
    source = { payload, person, start, frameCount, scene, ready: false, frames: null, index: null };
    if (!payload) return false;
    const count = Number.isInteger(frameCount) && frameCount > 0 ? frameCount : 0;
    if (!count) return false;
    const rows = actorFaceRows(payload, person, start, count, scene);
    if (!Array.isArray(rows?.channels) || !rows.channels.length
        || !Array.isArray(rows.values) || !rows.values.length) return false;
    const index = channelIndex(rows.channels);
    let active = false;
    for (const row of rows.values) {
      if (!row) continue;
      for (let i = 0; i < row.length; i++) {
        const value = row[i];
        if (Number.isFinite(value) && Math.abs(value) > 1e-4) { active = true; break; }
      }
      if (active) break;
    }
    if (!active) return false;
    const frames = new Float32Array(rows.values.length * COUNT);
    rows.values.forEach((row, frame) => {
      if (!row) return;
      frames.set(weightsFromArkit(index, row), frame * COUNT);
    });
    source.frames = frames;
    source.index = index;
    source.ready = true;
    return true;
  }

  function apply(frame) {
    if (disposed) return false;
    lastFrame = Number.isFinite(frame) ? Math.floor(frame) : -1;
    if (preset !== "auto") {
      const target = presetWeights(preset);
      if (!started) setWeightsImmediate(target);
      else if (!fade) { base.set(target); fadeTarget.set(target); }
      else fadeTarget.set(target);
      return writeDisplay();
    }
    const ready = trackedAt(lastFrame);
    if (!started) setWeightsImmediate(tracked);
    else if (!fade) {
      if (ready !== lastAutoReady) startFade(tracked, false);
      else { base.set(tracked); fadeTarget.set(tracked); }
    } else {
      fadeTarget.set(tracked);
    }
    lastAutoReady = ready;
    return writeDisplay();
  }

  /** Advance the 0.4s crossfade and procedural blink by dt seconds. */
  function tick(dt) {
    if (disposed) return false;
    const step = Math.max(0, Number.isFinite(dt) ? dt : 0);
    const active = blinkEnabled();
    const previousBlink = blinkValue;
    const wasValue = blinkState.value;
    blinkValue = stepBlink(blinkState, step, Math.random, active);
    if (!active && wasValue === 0 && blinkValue === 0) blinkState.value = 0;
    const faded = advanceFade(step);
    if (!faded && blinkValue === previousBlink) return false;
    writeDisplay();
    return true;
  }

  function setPreset(name) {
    if (disposed) return false;
    const next = isFacePreset(name) ? name : "auto";
    if (next === preset && started) {
      if (lastFrame >= 0) apply(lastFrame);
      else writeDisplay();
      return true;
    }
    preset = next;
    if (!started) {
      setWeightsImmediate(next === "auto" ? ZERO : presetWeights(next));
    } else if (next === "auto") {
      const ready = trackedAt(lastFrame);
      startFade(tracked, false);
      lastAutoReady = ready;
      writeDisplay();
    } else {
      startFade(presetWeights(next), false);
      writeDisplay();
    }
    if (lastFrame >= 0) apply(lastFrame);
    return true;
  }

  function reset() {
    if (disposed) return;
    lastFrame = -1;
    started = true;
    fade = null;
    base.fill(0);
    fadeTarget.fill(0);
    lastAutoReady = false;
    blinkValue = 0;
    blinkState.value = 0;
    blinkState.phase = 0;
    blinkState.t = 0;
    blinkState.next = 1.4 + Math.random() * 2.0;
    writeDisplay();
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    source = null;
    fade = null;
    for (let i = 0; i < COUNT; i++) current[i] = 0;
    for (const { influences, targets } of controllers) {
      for (const { index } of targets) influences[index] = 0;
    }
  }

  return {
    supported: true,
    supportsPresets: true,
    setSource,
    apply,
    tick,
    setPreset,
    reset,
    dispose,
    get preset() { return preset; },
    get ready() { return !disposed && !!source?.ready; },
    get animating() { return !disposed; },
    get weights() { return current.slice(); },
    get mapped() {
      const count = source?.frames ? source.frames.length / COUNT : 0;
      return { layers: 0, frames: count, eyes: 0,
        morphs: controllers.reduce((sum, c) => sum + c.targets.length, 0), overlay: false };
    },
  };
}
