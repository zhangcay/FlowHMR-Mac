// 2D expression overlay for skinned FBX characters.  The character asset owns
// the atlas texture; every cloned preview gets a transparent SkinnedMesh that
// shares the main mesh geometry/skeleton and samples the atlas through the
// front-projected face-space mapping from character.json.face.
import { Matrix4, ShaderMaterial, SkinnedMesh, Vector2, Vector3 } from "three";
import { actorFaceRows } from "./pmx-face.js";
import {
  FACE_SEMANTICS, channelIndex, faceCells, isFacePreset, presetWeights, weightsFromArkit,
} from "./fbx-face-weights.js";

const ZERO = new Float32Array(FACE_SEMANTICS.length);

const VERTEX_SHADER = `
uniform mat4 uRestMatrix;
uniform vec3 uHead;
uniform vec2 uCenter;
uniform float uHeight;
uniform float uSpan;
uniform float uLift;
varying vec2 vFaceUv;
varying float vFront;
#include <common>
#include <skinning_pars_vertex>
void main() {
  // Rest-pose position in the normalized template frame: X right, Y up, Z front.
  vec3 rest = (uRestMatrix * vec4(position, 1.0)).xyz;
  float span = max(uSpan * uHeight, 1e-5);
  vFaceUv = vec2(
    (rest.x - (uHead.x + uCenter.x * uHeight)) / span + 0.5,
    (rest.y - (uHead.y + uCenter.y * uHeight)) / span + 0.5
  );
  // Only front-facing surface within the face window carries the decal; side
  // and back faces would otherwise receive a mirrored projection.
  vec3 restNormal = normalize(mat3(uRestMatrix) * normal);
  vFront = restNormal.z - 0.35;
  vec3 transformed = position + normalize(normal) * uLift;
  #include <skinbase_vertex>
  #include <skinning_vertex>
  gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
}
`;

const FRAGMENT_SHADER = `
uniform sampler2D uAtlas;
uniform vec2 uGrid;
uniform float uSkinCell;
uniform float uMaskCell;
uniform float uLayerCell[12];
uniform float uLayerWeight[12];
varying vec2 vFaceUv;
varying float vFront;

vec2 cellUv(vec2 uv, float cell) {
  // Atlas row 0 is the top image row; face UV v runs from bottom (0) to top (1).
  float col = mod(cell, uGrid.x);
  float row = floor(cell / uGrid.x);
  return vec2((col + uv.x) / uGrid.x, 1.0 - (row + 1.0 - uv.y) / uGrid.y);
}

void main() {
  if (vFront <= 0.0 || vFaceUv.x < 0.0 || vFaceUv.x > 1.0 || vFaceUv.y < 0.0 || vFaceUv.y > 1.0) discard;
  vec2 uv = vFaceUv;
  vec3 mask = texture2D(uAtlas, cellUv(uv, uMaskCell)).rgb;
  float eyeLeft = max(uLayerWeight[3], uLayerWeight[5]);
  float eyeRight = max(uLayerWeight[4], uLayerWeight[6]);
  float mouth = max(max(uLayerWeight[7], uLayerWeight[8]), max(uLayerWeight[9], max(uLayerWeight[10], uLayerWeight[11])));
  // Match make_face_expressions.py's QC compositor: tiny tracked noise must
  // not fade the clean-skin patch in without any visible expression art.
  float cover = max(mask.r * smoothstep(0.04, 0.38, eyeLeft),
                max(mask.g * smoothstep(0.04, 0.38, eyeRight),
                    mask.b * smoothstep(0.04, 0.38, mouth)));
  vec3 clean = texture2D(uAtlas, cellUv(uv, uSkinCell)).rgb;
  vec3 premul = clean * cover;
  float alpha = cover;
  for (int i = 0; i < 12; i++) {
    float weight = clamp(uLayerWeight[i], 0.0, 1.0);
    float cell = uLayerCell[i];
    if (weight > 0.001 && cell >= 0.0) {
      vec4 art = texture2D(uAtlas, cellUv(uv, cell));
      float a = clamp(art.a * weight, 0.0, 1.0);
      premul = art.rgb * a + premul * (1.0 - a);
      alpha = a + alpha * (1.0 - a);
    }
  }
  if (alpha < 0.002) discard;
  gl_FragColor = vec4(premul, alpha);
}
`;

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

/** Attach a 2D expression overlay controller to one cloned FBX preview. */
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
  const head = new Vector3().fromArray(rest.bones[headIndex].worldPosition);
  const bounds = rest.bounds;
  const lookHeight = Math.max(1e-4, (bounds.max?.[1] ?? 1.62) - (bounds.min?.[1] ?? 0));
  const center = spec.projection.center ?? [0, 0];
  const cells = faceCells(spec);
  // Bind-pose local -> template frame. Take it relative to the clone root so
  // the projection stays independent of where the actor is placed or animated.
  cloneRoot.updateMatrixWorld(true);
  const restMatrix = new Matrix4().copy(cloneRoot.matrixWorld).invert().multiply(main.matrixWorld);
  const uniforms = {
    uRestMatrix: { value: restMatrix },
    uHead: { value: head },
    uCenter: { value: new Vector2(Number(center[0]) || 0, Number(center[1]) || 0) },
    uHeight: { value: lookHeight },
    uSpan: { value: Math.max(0.01, Number(spec.projection.span) || 0.14) },
    uLift: { value: 0.0012 },
    uAtlas: { value: texture },
    uGrid: { value: new Vector2(width, height) },
    uSkinCell: { value: Number(spec.skin) },
    uMaskCell: { value: Number(spec.mask) },
    uLayerCell: { value: cells },
    uLayerWeight: { value: new Float32Array(FACE_SEMANTICS.length) },
  };
  const material = new ShaderMaterial({
    uniforms,
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    premultipliedAlpha: true,
    toneMapped: false,
  });
  const overlay = new SkinnedMesh(main.geometry, material);
  overlay.name = "FaceOverlay";
  overlay.position.copy(main.position);
  overlay.quaternion.copy(main.quaternion);
  overlay.scale.copy(main.scale);
  overlay.frustumCulled = false;
  overlay.renderOrder = 1;
  overlay.userData.faceOverlay = true;
  overlay.visible = false;
  overlay.bind(main.skeleton, main.bindMatrix);
  main.parent.add(overlay);
  overlay.updateMatrixWorld(true);

  let disposed = false;
  let preset = "auto";
  let source = null;
  let lastFrame = -1;
  const current = new Float32Array(FACE_SEMANTICS.length);

  function setWeights(weights) {
    let active = false;
    for (let i = 0; i < FACE_SEMANTICS.length; i++) {
      const value = Number.isFinite(weights?.[i]) ? Math.max(0, Math.min(1, weights[i])) : 0;
      current[i] = value;
      uniforms.uLayerWeight.value[i] = value;
      if (value > 0.001) active = true;
    }
    overlay.visible = active;
    return active;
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
    const frames = new Float32Array(rows.values.length * FACE_SEMANTICS.length);
    rows.values.forEach((row, frame) => {
      if (!row) return;
      frames.set(weightsFromArkit(index, row), frame * FACE_SEMANTICS.length);
    });
    source.frames = frames;
    source.index = index;
    source.ready = true;
    return true;
  }

  function apply(frame) {
    if (disposed) return false;
    lastFrame = Number.isFinite(frame) ? Math.floor(frame) : -1;
    if (preset !== "auto") return setWeights(presetWeights(preset));
    if (!source?.ready) return setWeights(ZERO);
    const count = source.frames.length / FACE_SEMANTICS.length;
    if (lastFrame < 0 || lastFrame >= count) return setWeights(ZERO);
    const offset = lastFrame * FACE_SEMANTICS.length;
    return setWeights(source.frames.subarray(offset, offset + FACE_SEMANTICS.length));
  }

  function setPreset(name) {
    if (disposed) return false;
    preset = isFacePreset(name) ? name : "auto";
    if (lastFrame >= 0) apply(lastFrame);
    else if (preset !== "auto") setWeights(presetWeights(preset));
    return true;
  }

  function reset() {
    if (disposed) return;
    lastFrame = -1;
    setWeights(ZERO);
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    source = null;
    setWeights(ZERO);
    overlay.removeFromParent();
    material.dispose();
  }

  return {
    supported: true,
    supportsPresets: true,
    setSource,
    apply,
    setPreset,
    reset,
    dispose,
    get preset() { return preset; },
    get ready() { return !disposed && !!source?.ready; },
    get weights() { return current.slice(); },
    get mapped() {
      const count = source?.frames ? source.frames.length / FACE_SEMANTICS.length : 0;
      return { layers: Array.from(cells).filter((cell) => cell >= 0).length, frames: count,
        eyes: 0, morphs: 0, overlay: true };
    },
  };
}
