// 2D expression injection for skinned FBX characters.  The character asset owns
// the atlas texture and face-space projection; every cloned preview gets a
// private copy of the main material whose fragment shader blends the face
// expression atlas into the diffuse map before lighting.  That keeps the
// character's own mesh, shadows and hair occlusion intact while avoiding the
// z-fighting / double-lighting of a separate transparent overlay mesh.
import { Box3, Matrix4, ShaderChunk, Vector2, Vector3 } from "three";
import { actorFaceRows } from "./pmx-face.js";
import {
  FACE_SEMANTICS, FACE_FADE_SECONDS,
  blendWeights, channelIndex, createBlinkState, faceCells,
  isFacePreset, presetWeights, stepBlink, weightsFromArkit, withBlink,
} from "./fbx-face-weights.js";

const COUNT = FACE_SEMANTICS.length;
const ZERO = new Float32Array(COUNT);

const VERTEX_PARS = `
uniform mat4 uFaceRestMatrix;
uniform vec3 uFaceHead;
uniform vec2 uFaceCenter;
uniform float uFaceHeight;
uniform float uFaceSpan;
uniform vec3 uFacePlaneLocal;
uniform float uFaceEyeCoverL;
uniform float uFaceEyeCoverR;
varying vec2 vFaceUv;
varying float vFaceFront;
`;

const VERTEX_FACE = `
  vec3 faceRest = (uFaceRestMatrix * vec4(position, 1.0)).xyz;
  float faceSpan = max(uFaceSpan * uFaceHeight, 1e-5);
  vFaceUv = vec2(
    (faceRest.x - (uFaceHead.x + uFaceCenter.x * uFaceHeight)) / faceSpan + 0.5,
    (faceRest.y - (uFaceHead.y + uFaceCenter.y * uFaceHeight)) / faceSpan + 0.5
  );
  vec3 faceRestNormal = normalize((uFaceRestMatrix * vec4(normal, 0.0)).xyz);
  vFaceFront = faceRestNormal.z - 0.35;
  // Closed-eye covers replace the painted open eye with plain eyelid skin and
  // reveal the fitted mesh's concave eye-socket normals (hard shading seams
  // and ridges across the lid).  While the eye cover is active, flatten the
  // normal towards the face plane inside the two eye-socket ellipses so the
  // closed lid shades like smooth skin; the head bone still rotates/skins it.
  // Socket-rim slivers and inner eye shells can face slightly sideways or
  // backwards (vFaceFront < 0); include them when they are still front-of-head
  // faces (rest normal z > -0.3, i.e. vFaceFront > -0.65) so no un-covered
  // strip of the old open-eye texture pokes through the clean lid.
  vec2 facePx = vec2(vFaceUv.x * 512.0, (1.0 - vFaceUv.y) * 512.0);
  float eyeL = length((facePx - vec2(121.0, 240.0)) / vec2(100.0, 86.0));
  float eyeR = length((facePx - vec2(382.0, 240.0)) / vec2(100.0, 86.0));
  float eyeRegionL = 1.0 - smoothstep(0.80, 1.04, eyeL);
  float eyeRegionR = 1.0 - smoothstep(0.80, 1.04, eyeR);
  float faceSide = smoothstep(-1.0, -0.7, vFaceFront);
  // Screen-left eye uses uFaceEyeCoverR (character-right), screen-right uses L.
  float lidCover = max(eyeRegionL * uFaceEyeCoverR, eyeRegionR * uFaceEyeCoverL);
  // Flatten exactly the vertices the fragment stage actually covers
  // (faceShow uses step(0.001, sideCover)): before, covered socket-fold faces
  // with a sideways rest normal were only partially flattened, which drew a
  // thin shading crease across the closed lid.
  float sideCoverV = lidCover * (1.0 - step(0.0, vFaceFront)) * faceSide;
  float lidBlend = clamp(lidCover, 0.0, 1.0)
    * max(step(0.0, vFaceFront), step(0.001, sideCoverV));
  objectNormal = normalize(mix(objectNormal, uFacePlaneLocal, lidBlend));
`;

const FRAGMENT_PARS = `
uniform sampler2D uFaceAtlas;
uniform vec2 uFaceGrid;
uniform float uFaceSkin;
uniform float uFaceMask;
float faceLidMask = 0.0;
uniform float uFaceLayerCell[12];
uniform float uFaceLayerWeight[12];
varying vec2 vFaceUv;
varying float vFaceFront;

vec2 faceCellUv(vec2 uv, float cell) {
  // Atlas row 0 is the top image row; face UV v runs from bottom (0) to top (1).
  float col = mod(cell, uFaceGrid.x);
  float row = floor(cell / uFaceGrid.x);
  return vec2((col + uv.x) / uFaceGrid.x, 1.0 - (row + 1.0 - uv.y) / uFaceGrid.y);
}

vec3 faceSrgbToLinear(vec3 c) {
  vec3 lo = c * 0.0773993808;
  vec3 hi = pow(c * 0.9478672986 + vec3(0.0521327014), vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}
`;

const FRAGMENT_FACE = `
  vec2 facePxLid = vec2(vFaceUv.x * 512.0, (1.0 - vFaceUv.y) * 512.0);
  float lidL = length((facePxLid - vec2(121.0, 240.0)) / vec2(100.0, 86.0));
  float lidR = length((facePxLid - vec2(382.0, 240.0)) / vec2(100.0, 86.0));
  float lidRegionL = 1.0 - smoothstep(0.80, 1.04, lidL);
  float lidRegionR = 1.0 - smoothstep(0.80, 1.04, lidR);
  float faceSide = smoothstep(-1.0, -0.7, vFaceFront);
  float eyeLeft = max(uFaceLayerWeight[3], uFaceLayerWeight[5]);
  float eyeRight = max(uFaceLayerWeight[4], uFaceLayerWeight[6]);
  float eyeLeftRamp = smoothstep(0.15, 0.50, eyeLeft);
  float eyeRightRamp = smoothstep(0.15, 0.50, eyeRight);
  // Per-eye elliptical fallback cover: the texture-derived mask only knows
  // pixels visible from the front, while the fused FBX has overlapping
  // socket shells whose slivers project just outside it.  The ellipse covers
  // the whole socket so those shells get clean lid skin too (wink only covers
  // the eye that actually has a blink/happy weight).
  float lidCover = max(lidRegionL * eyeRightRamp, lidRegionR * eyeLeftRamp);
  // Front-facing skin keeps the tight, feathered texture mask (no visible
  // oval patch); only sideways/back-facing socket slivers need the ellipse
  // fallback so no strip of the old open-eye texture pokes through.
  float frontFace = step(0.0, vFaceFront);
  float sideCover = lidCover * (1.0 - frontFace) * faceSide;
  float faceShow = max(frontFace, step(0.001, sideCover));
  // Flattening follows the actual feathered eye mask (not the whole ellipse)
  // so shading changes inside the same soft patch as the clean skin, without
  // an extra oval tone boundary around the socket.
  faceLidMask = 0.0;
  if (faceShow > 0.5 && vFaceUv.x >= 0.0 && vFaceUv.x <= 1.0 && vFaceUv.y >= 0.0 && vFaceUv.y <= 1.0) {
    vec2 faceUv = vFaceUv;
    vec4 mask = texture2D(uFaceAtlas, faceCellUv(faceUv, uFaceMask));
    float mouth = max(max(uFaceLayerWeight[7], uFaceLayerWeight[8]),
                  max(uFaceLayerWeight[9], max(uFaceLayerWeight[10], uFaceLayerWeight[11])));
    float brows = max(uFaceLayerWeight[1], uFaceLayerWeight[2]);
    float cover = max(max(mask.r * eyeLeftRamp,
                      mask.g * eyeRightRamp),
                  max(mask.b * smoothstep(0.04, 0.38, mouth),
                      mask.a * smoothstep(0.04, 0.38, brows)));
    float maskEye = max(mask.r * eyeLeftRamp, mask.g * eyeRightRamp);
    cover = max(cover, sideCover);
    faceLidMask = max(maskEye, sideCover);
    vec3 premul = vec3(0.0);
    float alpha = 0.0;
    if (cover > 0.0001) {
      vec3 cleanRaw = texture2D(uFaceAtlas, faceCellUv(faceUv, uFaceSkin)).rgb;
      premul = faceSrgbToLinear(cleanRaw) * cover;
      alpha = cover;
    }
    for (int i = 0; i < 12; i++) {
      float weight = clamp(uFaceLayerWeight[i], 0.0, 1.0);
      // Closed-eye layers snap like a lid instead of fading in at 45% alpha
      // over the clean lid (which looks like a see-through hollow socket).
      if (i == 3 || i == 4 || i == 5 || i == 6) weight = smoothstep(0.15, 0.50, weight);
      float cell = uFaceLayerCell[i];
      if (weight > 0.001 && cell >= 0.0) {
        vec4 art = texture2D(uFaceAtlas, faceCellUv(faceUv, cell));
        float a = clamp(art.a * weight, 0.0, 1.0);
        premul = faceSrgbToLinear(art.rgb) * a + premul * (1.0 - a);
        alpha = a + alpha * (1.0 - a);
      }
    }
    if (alpha > 0.002) {
      // diffuseColor currently holds material tint * linear base map; keep the
      // tint (HDR diffuse compensation) and swap only the map contribution.
      vec3 baseMapLinear = diffuseColor.rgb / max(diffuse, vec3(1e-4));
      diffuseColor.rgb = diffuse * (premul + baseMapLinear * (1.0 - alpha));
    }
  }
`;

// The fused FBX has a concave eye socket with a raised rim; the sun's shadow
// map (normalBias 0.02) self-shadows the socket interior into a visible oval
// ring once the painted open eye is replaced with plain eyelid skin.  Fade the
// directional shadow inside the closed-lid mask (bangs/face contact shadows
// elsewhere stay untouched).
const LIGHTS_FRAGMENT_FACE = (() => {
  const needle = "getShadow( directionalShadowMap[ i ]";
  const at = ShaderChunk.lights_fragment_begin.indexOf(needle);
  if (at < 0) return ShaderChunk.lights_fragment_begin;
  return ShaderChunk.lights_fragment_begin.replace(
    needle,
    `( 1.0 - faceLidMask * 0.95 ) * ${needle}`,
  );
})();

function boneHeadIndex(rig, rest) {
  const bones = rig?.bones ?? [];
  const restBones = rest?.bones ?? [];
  const key = (bone, i) => {
    const raw = restBones[i]?.name || bone?.userData?.originalName || bone?.name || "";
    return String(raw).split(/[:|]/).at(-1)
      .replace(/^mixamorig\d*/i, "").replace(/[^a-z0-9]/gi, "").toLowerCase();
  };
  for (let i = 0; i < bones.length; i++) if (key(bones[i], i) === "head") return i;
  for (let i = 0; i < bones.length; i++) if (/head/.test(key(bones[i], i)) && !/top|end/.test(key(bones[i], i))) return i;
  return -1;
}

function patchMaterial(source, uniforms) {
  const cloned = source.clone();
  cloned.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `${VERTEX_PARS}\n#include <common>`)
      .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>\n${VERTEX_FACE}`);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `${FRAGMENT_PARS}\n#include <common>`)
      .replace("#include <map_fragment>", `#include <map_fragment>\n${FRAGMENT_FACE}`)
      .replace("#include <lights_fragment_begin>", LIGHTS_FRAGMENT_FACE)
      // The FBX carries a 4K normal map whose eye-socket relief and UV-seam
      // tangents show through once the painted eye is replaced by plain skin.
      // Inside the closing eyelid mask, drop the normal-map perturbation and
      // keep the flattened geometric face normal computed in the vertex stage.
      .replace("#include <normal_fragment_begin>", "#include <normal_fragment_begin>\nvec3 faceGeoNormal = normal;")
      .replace("#include <normal_fragment_maps>", "#include <normal_fragment_maps>\nnormal = normalize(mix(normal, faceGeoNormal, faceLidMask));");
  };
  // All injected materials share one shader program; the per-material
  // uniforms still live on each clone's materialProperties.
  cloned.customProgramCacheKey = () => "fbx-face-overlay-v14";
  cloned.needsUpdate = true;
  return cloned;
}

/** Attach a 2D expression controller to one cloned FBX preview. */
export function createFbxFacePreview(cloneRoot, asset) {
  const rig = asset.getRig?.(cloneRoot);
  const spec = asset.face;
  const main = rig?.mesh;
  const rest = rig?.rest ?? asset.rest;
  const texture = spec?.texture;
  const headIndex = boneHeadIndex(rig, rest);
  if (!main?.isSkinnedMesh || !main.geometry?.getAttribute("normal") || !texture
      || headIndex < 0 || !rest?.bones?.[headIndex]?.worldPosition || !spec?.projection) {
    return null;
  }
  const width = Math.max(1, Number(spec.columns) || 1);
  const height = Math.max(1, Number(spec.rows) || 1);
  const center = spec.projection.center ?? [0, 0];
  const cells = faceCells(spec);
  // Bind-pose local -> template frame.  bindMatrix is the mesh transform at
  // bind time, i.e. the same frame the atlas reference was rendered in.  Do
  // not derive it from the live clone root: retargeting rewrites that node
  // every frame.  The mesh geometry is still in bind space, so the atlas
  // projection has to be evaluated there as well.
  cloneRoot.updateMatrixWorld(true);
  const restMatrix = main.bindMatrix
    ? main.bindMatrix.clone()
    : new Matrix4().copy(cloneRoot.matrixWorld).invert().multiply(main.matrixWorld);
  // The head anchor must be the bind-pose bone position (inverse of the
  // skeleton's inverse-bind matrix), not the skeleton node's rest transform:
  // FBX exports can carry a slightly different node rest pose, which would
  // shift the whole face projection by a couple of centimeters.
  const skeleton = main.skeleton;
  const skeletonBones = skeleton?.bones ?? [];
  const skeletonIndex = rig?.bones?.[headIndex] ? skeletonBones.indexOf(rig.bones[headIndex]) : headIndex;
  const boneInverse = skeletonIndex >= 0 ? skeleton?.boneInverses?.[skeletonIndex] : null;
  const head = boneInverse
    ? new Vector3().setFromMatrixPosition(new Matrix4().copy(boneInverse).invert())
    : new Vector3().fromArray(rest.bones[headIndex].worldPosition);
  // Look height is measured on the bind-pose mesh (raw geometry transformed
  // by restMatrix), matching make_face_expressions.py's reference render.
  let lookHeight = 0;
  if (main.geometry.boundingBox === null) main.geometry.computeBoundingBox();
  if (main.geometry.boundingBox) {
    const box = new Box3().copy(main.geometry.boundingBox).applyMatrix4(restMatrix);
    lookHeight = box.max.y - box.min.y;
  }
  if (!(lookHeight > 1e-4)) {
    const bounds = rest.bounds;
    lookHeight = Math.max(1e-4, (bounds?.max?.[1] ?? 1.62) - (bounds?.min?.[1] ?? 0));
  }
  const planeLocal = new Vector3(0, 0, 1).transformDirection(new Matrix4().copy(restMatrix).invert());
  const uniforms = {
    uFaceRestMatrix: { value: restMatrix },
    uFacePlaneLocal: { value: planeLocal },
    uFaceEyeCoverL: { value: 0 },
    uFaceEyeCoverR: { value: 0 },
    uFaceHead: { value: head },
    uFaceCenter: { value: new Vector2(Number(center[0]) || 0, Number(center[1]) || 0) },
    uFaceHeight: { value: lookHeight },
    uFaceSpan: { value: Math.max(0.01, Number(spec.projection.span) || 0.14) },
    uFaceAtlas: { value: texture },
    uFaceGrid: { value: new Vector2(width, height) },
    uFaceSkin: { value: Number(spec.skin) },
    uFaceMask: { value: Number(spec.mask) },
    uFaceLayerCell: { value: cells },
    uFaceLayerWeight: { value: new Float32Array(COUNT) },
  };

  const originalMaterial = main.material;
  const sourceMaterials = Array.isArray(originalMaterial) ? originalMaterial : [originalMaterial];
  if (!sourceMaterials.length || sourceMaterials.some((material) => !material?.clone)) return null;
  const injected = sourceMaterials.map((material) => patchMaterial(material, uniforms));
  main.material = Array.isArray(originalMaterial) ? injected : injected[0];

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
    let active = false;
    for (let i = 0; i < COUNT; i++) {
      const value = out[i];
      current[i] = value;
      uniforms.uFaceLayerWeight.value[i] = value;
      if (value > 0.001) active = true;
    }
    const smooth = (t) => t * t * (3 - 2 * t);
    const ramp = (v) => smooth(Math.max(0, Math.min(1, (v - 0.15) / 0.35)));
    const eyeLeft = Math.max(out[3], out[5]);
    const eyeRight = Math.max(out[4], out[6]);
    uniforms.uFaceEyeCoverL.value = ramp(eyeLeft);
    uniforms.uFaceEyeCoverR.value = ramp(eyeRight);
    return active;
  }

  function sameWeights(a, b) {
    for (let i = 0; i < COUNT; i++) if (Math.abs(a[i] - b[i]) > 1e-4) return false;
    return true;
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
    const mixed = blendWeights(fade.from, fadeTarget, t);
    base.set(mixed);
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
      if (!started) {
        setWeightsImmediate(target);
      } else if (!fade) {
        base.set(target);
        fadeTarget.set(target);
      } else {
        fadeTarget.set(target);
      }
      return writeDisplay();
    }
    const ready = trackedAt(lastFrame);
    if (!started) {
      setWeightsImmediate(tracked);
    } else if (!fade) {
      if (ready !== lastAutoReady) {
        // Tracking appeared or disappeared: crossfade instead of popping.
        startFade(tracked, false);
      } else {
        base.set(tracked);
        fadeTarget.set(tracked);
      }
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
    for (let i = 0; i < COUNT; i++) {
      current[i] = 0;
      uniforms.uFaceLayerWeight.value[i] = 0;
    }
    main.material = originalMaterial;
    for (const material of injected) material.dispose();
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
      return { layers: Array.from(cells).filter((cell) => cell >= 0).length, frames: count,
        eyes: 0, morphs: 0, overlay: true };
    },
  };
}
