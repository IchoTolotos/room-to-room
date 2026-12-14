// The scan viewer's three.js and Spark scene. three and Spark load only when a scene starts.

import type * as SparkModule from "@sparkjsdev/spark";
import type * as ThreeModule from "three";

import type { ScanViewerPose } from "../../../reconstruction/types";

import { berlin } from "../assets";
import type { Guide, LoadingMode, Region } from "../types";
import { initialRegions, regionAt } from "./regions";
import { frameLoop } from "./frame-loop";
import { attachViewerControls, type ViewerMotion } from "./controls";
import { berlinFloor } from "./berlin";
import { easeInOut, glideSeconds, levelStep, type Vec3, Walk } from "./walk";
import type { UpAxis, WalkableFailure } from "./walkable-area";
import WalkableWorker from "./walkable-area-worker?worker&inline";
import type { WalkableRequest, WalkableResponse } from "./walkable-area-worker";

export type SceneHandle = {
  jump: (pose: ScanViewerPose, fov: number) => void;
  dispose: () => void;
  /** Draws only while the viewer is on screen, the tab is visible and the context is alive. */
  setRunning: (running: boolean) => void;
  setInteractive: (interactive: boolean) => void;
};

type Three = typeof ThreeModule;
type Spark = typeof SparkModule;

/**
 * A weak device (few cores or little memory) draws at 1× its pixels, others at most at 1.5×:
 * splats are fill-rate bound, and a 2× phone screen holds four times the pixels of 1×.
 */
export function viewerPixelRatio(device: {
  devicePixelRatio: number;
  hardwareConcurrency?: number;
  deviceMemory?: number;
}): number {
  const weak = (device.hardwareConcurrency ?? 8) <= 4 || (device.deviceMemory ?? 8) <= 4;
  return weak ? 1 : Math.min(device.devicePixelRatio, 1.5);
}

/** Keeps the renderer and the camera at the canvas's size; returns the observer to disconnect. */
function fitToCanvas(
  canvas: HTMLCanvasElement,
  renderer: { setSize: (width: number, height: number, updateStyle: boolean) => void },
  camera: { aspect: number; updateProjectionMatrix: () => void },
  invalidate: () => void,
): ResizeObserver {
  const resize = (): void => {
    const { clientWidth, clientHeight } = canvas;
    renderer.setSize(clientWidth, clientHeight, false);
    invalidate();
    camera.aspect = clientWidth / Math.max(1, clientHeight);
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  return observer;
}

/**
 * Where the first photo was taken, looking where it looked. three's camera is RUB; an RDF camera
 * turns half a turn about its x axis. Without a pose (older models): the middle of the model, once
 * it is loaded (`model`); before that the rig stays at the origin, upright.
 */
function placeRig(
  THREE: Three,
  rig: InstanceType<Three["Group"]>,
  model: InstanceType<Spark["SplatMesh"]> | null,
  pose: ScanViewerPose | null,
): void {
  if (!pose) {
    if (model) rig.position.copy(model.getBoundingBox().getCenter(new THREE.Vector3()));
    return;
  }
  rig.position.set(...pose.position);
  rig.quaternion.set(...pose.quaternion);
  if (pose.coordinate_system === "rdf") rig.quaternion.multiply(new THREE.Quaternion(1, 0, 0, 0));
}

function createRenderer(THREE: Three, canvas: HTMLCanvasElement) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl || !gl.getExtension("EXT_color_buffer_float")) {
    throw new Error("This viewer needs WebGL 2 with floating-point render targets.");
  }
  const renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: false });
  renderer.setPixelRatio(
    viewerPixelRatio({
      devicePixelRatio: window.devicePixelRatio,
      hardwareConcurrency: navigator.hardwareConcurrency,
      deviceMemory: (navigator as { deviceMemory?: number }).deviceMemory,
    }),
  );
  return { renderer, gl };
}

/** How far the view turns per dragged pixel, in radians. */
const LOOK_RADIANS_PER_PX = 0.004;
/** How far the camera slides per dragged pixel, in metres. */
const SLIDE_METRES_PER_PX = 0.004;
/** Looking straight up or down is as far as the view turns: it never flips over. */
const MAX_PITCH_RADIANS = Math.PI / 2 - 0.05;
/** The field of view, in degrees: zooming narrows it down to the narrowest, never past the widest. */
export const WIDEST_FOV = 70;
const NARROWEST_FOV = 30;

type Rig = InstanceType<Three["Group"]>;
type Camera = InstanceType<Three["PerspectiveCamera"]>;

/** A glide toward a tapped spot: from where, to where, when it started and how long it takes. */
type Glide = { from: Vec3; to: Vec3; startedAt: number | null; seconds: number };

function toVec3(vector: { x: number; y: number; z: number }): Vec3 {
  return [vector.x, vector.y, vector.z];
}

/**
 * The model's up axis: the axis nearest to the start camera's own up. Scans are captured with the
 * phone upright, so that axis is gravity's.
 */
function upAxisOf(THREE: Three, rig: Rig): UpAxis {
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(rig.quaternion);
  const components = [up.x, up.y, up.z];
  let axis: 0 | 1 | 2 = 1;
  for (const candidate of [0, 1, 2] as const) {
    if (Math.abs(components[candidate]) > Math.abs(components[axis])) axis = candidate;
  }
  return { axis, sign: components[axis] < 0 ? -1 : 1 };
}

/** The camera and what it walks on: the rig, the model, its walkable area and the glide under way. */
type Stage = {
  rig: Rig;
  camera: Camera;
  model: InstanceType<Spark["SplatMesh"]>;
  /** The walkable area, once derived. */
  walk: Walk | null;
  glide: Glide | null;
};

/** Turns, slides, walks and zooms the camera rig as the controls ask, kept on the stage's area. */
function rigMotion(
  THREE: Three,
  stage: Stage,
  invalidate: () => void,
  onFirstWalk?: (input: "touch" | "mouse") => void,
): ViewerMotion {
  const { rig, camera } = stage;
  const walk = (): Walk | null => stage.walk;
  let walked = false;
  const moveTo = (target: InstanceType<Three["Vector3"]>): void => {
    const area = walk();
    if (!area) return;
    invalidate();
    stage.glide = null;
    rig.position.set(...area.clamp(toVec3(rig.position), toVec3(target)));
  };
  const ray = new THREE.Raycaster();
  return {
    look: (dx, dy) => {
      invalidate();
      const euler = new THREE.Euler().setFromQuaternion(rig.quaternion, "YXZ");
      euler.y -= dx * LOOK_RADIANS_PER_PX;
      euler.x = Math.max(-MAX_PITCH_RADIANS, Math.min(MAX_PITCH_RADIANS, euler.x - dy * LOOK_RADIANS_PER_PX));
      rig.quaternion.setFromEuler(euler);
    },
    turn: ({ yaw, pitch }) => {
      invalidate();
      const euler = new THREE.Euler().setFromQuaternion(rig.quaternion, "YXZ");
      euler.y -= yaw;
      euler.x = Math.max(-MAX_PITCH_RADIANS, Math.min(MAX_PITCH_RADIANS, euler.x + pitch));
      rig.quaternion.setFromEuler(euler);
    },
    slide: (dx, dy) => {
      const offset = new THREE.Vector3(
        -dx * SLIDE_METRES_PER_PX,
        dy * SLIDE_METRES_PER_PX,
        0,
      ).applyQuaternion(rig.quaternion);
      moveTo(rig.position.clone().add(offset));
    },
    move: (step) => {
      const { y: yaw } = new THREE.Euler().setFromQuaternion(rig.quaternion, "YXZ");
      const [x, y, z] = levelStep(step, yaw);
      moveTo(rig.position.clone().add(new THREE.Vector3(x, y, z)));
    },
    zoom: (factor) => {
      invalidate();
      camera.fov = Math.min(WIDEST_FOV, Math.max(NARROWEST_FOV, camera.fov / factor));
      camera.updateProjectionMatrix();
    },
    walkTo: (x, y, input) => {
      const area = walk();
      if (!area) return;
      rig.updateMatrixWorld(true);
      ray.setFromCamera(new THREE.Vector2(x, y), camera);
      // A render primitive can intersect a ray even when nearly invisible. Navigation
      // uses the floor and walls alone, independent of splat density or opacity.
      const origin = ray.ray.origin;
      const target = area.target(toVec3(origin), toVec3(ray.ray.direction));
      if (!target) return;
      const from = toVec3(rig.position);
      invalidate();
      stage.glide = {
        from,
        to: target,
        startedAt: null,
        seconds: glideSeconds(Math.hypot(target[0] - from[0], target[1] - from[1], target[2] - from[2])),
      };
      if (!walked) {
        walked = true;
        onFirstWalk?.(input);
      }
    },
  };
}

/** Advances a glide to `time` (ms); returns whether it is still under way. */
function stepGlide(rig: Rig, glide: Glide, time: number): boolean {
  glide.startedAt ??= time;
  const t = Math.min(1, (time - glide.startedAt) / 1000 / glide.seconds);
  const eased = easeInOut(t);
  rig.position.set(
    glide.from[0] + (glide.to[0] - glide.from[0]) * eased,
    glide.from[1] + (glide.to[1] - glide.from[1]) * eased,
    glide.from[2] + (glide.to[2] - glide.from[2]) * eased,
  );
  return t < 1;
}

/** Downloads the model once: the renderer and the walkable-area worker both read these bytes. */
async function fetchModel({
  url,
  bytes,
  signal,
}: Pick<SceneInput, "url" | "bytes" | "signal">): Promise<ArrayBuffer> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Model download failed with HTTP ${response.status}`);
  const model = await response.arrayBuffer();
  signal.throwIfAborted();
  if (model.byteLength !== bytes)
    throw new Error(`Expected ${bytes} model bytes, received ${model.byteLength}`);
  return model;
}

/**
 * Startup waits no longer than this for Spark to decode the model, or for the walkable area: a
 * stalled decoder fails the view (with its reload), a stalled worker leaves look and zoom available.
 */
export const MODEL_DECODE_TIMEOUT_MS = 60_000;
export const WALKABLE_AREA_TIMEOUT_MS = 45_000;

/** `promise`, or a timeout error after `ms`. */
function withTimeout<T>(promise: Promise<T>, ms: number, message: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(message)), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error: unknown) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

/** `promise`, or the signal's abort, whichever comes first. */
function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(signal.reason);
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(error);
      },
    );
  });
}

/** Why the viewer has disabled walking. */
export type WalkableFallbackReason = WalkableFailure | "worker_failed" | "splat_order_mismatch";

/** Runs the walkable-area worker on a copy of the model's bytes. */
function deriveInWorker(
  file: ArrayBuffer,
  start: Vec3,
  up: UpAxis,
  signal: AbortSignal,
): Promise<WalkableResponse> {
  return new Promise((resolve) => {
    let worker: Worker;
    try {
      worker = new WalkableWorker();
    } catch (error) {
      // No module workers (an old browser, a locked-down embed): the caller falls back, logged.
      resolve({ error: error instanceof Error ? error.message : String(error) });
      return;
    }
    let timer: ReturnType<typeof setTimeout> | undefined;
    const finish = (response: WalkableResponse): void => {
      clearTimeout(timer);
      worker.terminate();
      resolve(response);
    };
    timer = setTimeout(
      () => finish({ error: `Walkable-area worker timed out after ${WALKABLE_AREA_TIMEOUT_MS} ms` }),
      WALKABLE_AREA_TIMEOUT_MS,
    );
    worker.onmessage = (event: MessageEvent<WalkableResponse>) => finish(event.data);
    worker.onerror = (event) => finish({ error: event.message || "Walkable-area worker failed" });
    // A viewer that leaves stops the worker; startup then throws its abort.
    signal.addEventListener("abort", () => finish({ error: "aborted" }), { once: true });
    const request: WalkableRequest = { file, start, up };
    worker.postMessage(request, [file]);
  });
}

/**
 * Hides the fringe splats: their opacity byte (the top byte of each splat's first word) goes to
 * zero. Only when the renderer holds the splats in the file's order, which the count shows.
 */
function hideSplats(model: InstanceType<Spark["SplatMesh"]>, hidden: Uint32Array, count: number): boolean {
  const packed = model.packedSplats;
  if (!packed?.packedArray || packed.numSplats !== count) return false;
  const words = packed.packedArray;
  for (const index of hidden) words[index * 4] &= 0x00ffffff;
  packed.needsUpdate = true;
  return true;
}

async function resolveWalk(
  model: InstanceType<Spark["SplatMesh"]>,
  derived: Promise<WalkableResponse>,
  trimFringe: boolean,
  eyeRange?: [number, number],
): Promise<{ walk: Walk | null; fallback: WalkableFallbackReason | null; detail?: string }> {
  const response = await derived;
  if ("error" in response) return { walk: null, fallback: "worker_failed", detail: response.error };
  const { result } = response;
  if (!result.ok) return { walk: null, fallback: result.reason };
  // A levelled COLMAP scene can have a non-metric vertical scale. Include its capture heights.
  if (eyeRange) {
    result.area.eyeMin = Math.min(result.area.eyeMin, eyeRange[0]);
    result.area.eyeMax = Math.max(result.area.eyeMax, eyeRange[1]);
  }
  if (trimFringe && !hideSplats(model, result.hidden, result.count))
    return { walk: null, fallback: "splat_order_mismatch" };
  return { walk: new Walk(result.area), fallback: null };
}

type SceneInput = {
  canvas: HTMLCanvasElement;
  /** Aborting stops startup: the download, the walkable-area worker and anything already built. */
  signal: AbortSignal;
  url: string;
  bytes: number;
  startPose: ScanViewerPose | null;
  startFov?: number;
  trimFringe?: boolean;
  berlin?: {
    files: Guide["walk"];
    mode: LoadingMode;
    onLoading: (active: boolean) => void;
    onError: (error: unknown) => void;
  };
  eyeRange?: [number, number];
  onDecoded?: () => void;
  onFirstKeyboardMove?: () => void;
  onFirstWalk?: (input: "touch" | "mouse") => void;
  onWalkableFallback?: (reason: WalkableFallbackReason, detail?: string) => void;
};

type Renderers = {
  gl: WebGL2RenderingContext;
  renderer: InstanceType<Three["WebGLRenderer"]>;
  scene: InstanceType<Three["Scene"]>;
  camera: Camera;
  rig: Rig;
  sparkRenderer: InstanceType<Spark["SparkRenderer"]>;
};

/** The renderer, scene and camera rig, before any model. */
function createStage(THREE: Three, spark: Spark, input: SceneInput): Renderers {
  const { renderer, gl } = createRenderer(THREE, input.canvas);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(WIDEST_FOV, 1, 0.05, 200);
  const rig = new THREE.Group();
  rig.add(camera);
  scene.add(rig);
  // Berlin was fitted with camera-depth ordering and a 0.3 pixel variance
  // floor without opacity compensation. Radial sorting smears the floor at grazing angles.
  const sparkRenderer = new spark.SparkRenderer(
    input.berlin
      ? { renderer, preBlurAmount: 0.3, blurAmount: 0, sortRadial: false, maxStdDev: 3 }
      : { renderer },
  );
  scene.add(sparkRenderer);
  return { renderer, gl, scene, camera, rig, sparkRenderer };
}

/**
 * Places the camera, waits for the model and its walkable area, and reports a fallback. With a
 * start pose the area derives while Spark reads the same bytes; without one it starts from the
 * loaded model's middle.
 */
async function settle(
  THREE: Three,
  stage: Stage,
  input: SceneInput,
  workerFile: ArrayBuffer | null,
): Promise<void> {
  const { rig, model } = stage;
  const derive = (file: ArrayBuffer) => {
    const up = input.eyeRange ? { axis: 1 as const, sign: 1 as const } : upAxisOf(THREE, rig);
    return deriveInWorker(file, toVec3(rig.position), up, input.signal);
  };
  placeRig(THREE, rig, null, input.startPose);
  stage.camera.fov = input.startFov ?? WIDEST_FOV;
  stage.camera.updateProjectionMatrix();
  const derivation = workerFile && input.startPose ? derive(workerFile) : null;
  // Decoding can take long (or stall): leaving must not wait for it to release the renderer.
  await decode(model, input.signal);
  if (!input.startPose) placeRig(THREE, rig, model, null);
  if (!workerFile) {
    stage.walk = new Walk(berlinFloor());
    return;
  }
  const resolved = await resolveWalk(
    model,
    derivation ?? derive(workerFile),
    input.trimFringe ?? false,
    input.eyeRange,
  );
  input.signal.throwIfAborted();
  stage.walk = resolved.walk;
  if (resolved.fallback) input.onWalkableFallback?.(resolved.fallback, resolved.detail);
}

function decode(model: Stage["model"], signal: AbortSignal) {
  return untilAborted(
    withTimeout(
      model.initialized,
      MODEL_DECODE_TIMEOUT_MS,
      `Model decoding timed out after ${MODEL_DECODE_TIMEOUT_MS} ms`,
    ),
    signal,
  );
}

async function downloadRegion(key: Region, part: Guide["walk"]["core"], signal: AbortSignal) {
  const fileBytes = await fetchModel({ url: berlin(part.file), bytes: part.bytes, signal });
  return { key, fileBytes };
}

/** Each region contributes disjoint splats. Keep it until exit, including on a return trip. */
function roomLoader(input: SceneInput, spark: Spark, scene: Renderers["scene"], invalidate: () => void) {
  const { berlin: plan, signal } = input;
  const state = new Map<Region, "loading" | "ready">();
  const layers = new Set<Stage["model"]>();
  let loading = 0;
  let disposed = false;

  async function add({ key, fileBytes }: Awaited<ReturnType<typeof downloadRegion>>) {
    if (disposed) return;
    const mesh = new spark.SplatMesh({ fileBytes, fileType: spark.SplatFileType.SPZ, raycastable: false });
    layers.add(mesh);
    await decode(mesh, signal);
    if (disposed) return;
    scene.add(mesh);
    state.set(key, "ready");
    invalidate();
  }
  return {
    add,
    ensure(x: number) {
      if (!plan || disposed) return true;
      const key = regionAt(x);
      const part = plan.files[key];
      if (!part || state.get(key) === "ready") return true;
      if (state.has(key)) return false;
      if (++loading === 1) plan.onLoading(true);
      state.set(key, "loading");
      void downloadRegion(key, part, signal)
        .then(add)
        .catch((error: unknown) => {
          if (!disposed && !signal.aborted) plan.onError(error);
        })
        .finally(() => {
          if (--loading === 0 && !disposed && !signal.aborted) plan.onLoading(false);
        });
      return false;
    },
    dispose() {
      disposed = true;
      for (const mesh of layers) mesh.dispose();
      layers.clear();
    },
  };
}

/**
 * Starts a Spark scene in the canvas: the model, the camera at the first photo's pose, the
 * walkable area derived from the splats, and the viewer's pointer and keyboard controls (off
 * until the viewer turns them on).
 */
export async function startScene(input: SceneInput): Promise<SceneHandle> {
  const requests =
    input.berlin && input.startPose
      ? initialRegions(input.berlin.files, input.berlin.mode, input.startPose.position[0])
      : [];
  const [THREE, spark, file, parts] = await Promise.all([
    import("three"),
    import("@sparkjsdev/spark"),
    fetchModel(input),
    Promise.all(requests.map(({ key, part }) => downloadRegion(key, part, input.signal))),
  ]);
  // Left before the model arrived: no renderer, no WebGL context on a detached canvas.
  input.signal.throwIfAborted();
  const { renderer, gl, scene, camera, rig, sparkRenderer } = createStage(THREE, spark, input);
  // A copy for the worker: Spark may hand its bytes on to its own workers.
  const workerFile = input.berlin ? null : file.slice(0);
  const model = new spark.SplatMesh({
    fileBytes: file,
    fileType: spark.SplatFileType.SPZ,
    raycastable: false,
  });
  scene.add(model);
  const stage: Stage = { rig, camera, model, walk: null, glide: null };
  // Let input and the glide clock advance even on a slow GPU. Only submit the latest
  // pose once the previous draw finishes, so stale frames cannot queue up on a tap.
  let pending: WebGLSync | null = null;
  function draw() {
    renderer.render(scene, camera);
    pending = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  }
  // Keep the previous view while a selected room loads. Only the latest jump
  // can move the camera, even if requests finish out of order.
  let destination: { pose: ScanViewerPose; fov: number } | undefined;
  let elapsed = 0;
  const loop = frameLoop((seconds): boolean => {
    elapsed += seconds * 1000;
    controls.tick(seconds);
    if (stage.glide && !stepGlide(rig, stage.glide, elapsed)) stage.glide = null;
    if (rooms.ensure(destination?.pose.position[0] ?? rig.position.x) && destination) {
      stage.glide = null;
      placeRig(THREE, rig, model, destination.pose);
      camera.fov = destination.fov;
      camera.updateProjectionMatrix();
      destination = undefined;
    }
    if (pending) {
      if (gl.clientWaitSync(pending, 0, 0) === gl.TIMEOUT_EXPIRED) return true;
      gl.deleteSync(pending);
    }
    draw();
    return controls.moving || stage.glide !== null;
  });
  const rooms = roomLoader(input, spark, scene, loop.invalidate);
  sparkRenderer.onDirty = loop.invalidate;
  const controls = attachViewerControls(
    input.canvas,
    rigMotion(THREE, stage, loop.invalidate, input.onFirstWalk),
    {
      onKeyMotion: loop.invalidate,
      onFirstKeyboardMove: input.onFirstKeyboardMove,
    },
  );
  const observer = fitToCanvas(input.canvas, renderer, camera, loop.invalidate);
  const dispose = (): void => {
    controls.detach();
    observer.disconnect();
    loop.setRunning(false);
    if (pending) gl.deleteSync(pending);
    rooms.dispose();
    model.dispose();
    sparkRenderer.dispose();
    renderer.dispose();
  };
  try {
    await Promise.all([settle(THREE, stage, input, workerFile), ...parts.map(rooms.add)]);
    input.onDecoded?.();
    // Complete the first sort with the final pose before fading out the poster.
    scene.updateMatrixWorld(true);
    await untilAborted(
      withTimeout(sparkRenderer.update({ scene, camera }), MODEL_DECODE_TIMEOUT_MS, "Initial sort timed out"),
      input.signal,
    );
    draw();
  } catch (error) {
    dispose();
    throw error;
  }
  return {
    dispose,
    setRunning: loop.setRunning,
    setInteractive: controls.setEnabled,
    jump: (pose, fov) => {
      stage.glide = null;
      destination = { pose, fov };
      loop.invalidate();
    },
  };
}
