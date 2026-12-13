import { el } from "./dom";
import type { Viewpoint } from "./types";

export type LocalScene = { file: File; cameras: Viewpoint[]; heights: [number, number] };

type Calibration = {
  c2w: number[][];
  height: number;
  k: number[][];
};

function matrix(a: number[][], size: number) {
  return (
    Array.isArray(a) &&
    a.length === size &&
    a.every((row) => Array.isArray(row) && row.length === size && row.every(Number.isFinite))
  );
}

/** Read the portable geometry only. Image names in local files are never resolved as URLs. */
export async function camerasFromScene(text: string): Promise<Viewpoint[]> {
  const { version, frames } = JSON.parse(text);
  if (version !== 1 || !Array.isArray(frames) || !frames.length)
    throw new Error("Choose scene.json from a prepared bundle.");
  const { Matrix4, Quaternion } = await import("three");
  return frames.map(({ c2w, k, height }: Calibration, i) => {
    if (
      !matrix(c2w, 4) ||
      !matrix(k, 3) ||
      !(k[0][0] > 0 && k[1][1] > 0 && Number.isInteger(height) && height > 0)
    ) {
      throw new Error(`Check the camera matrices in frame ${i + 1}.`);
    }
    const m = new Matrix4().fromArray(c2w.flat()).transpose();
    if (
      Math.abs(m.determinant() - 1) > 0.0001 ||
      !c2w[3].every((v, j) => Math.abs(v - Number(j === 3)) <= 0.00001)
    ) {
      throw new Error(`The transform for frame ${i + 1} must be a rigid camera pose.`);
    }
    const rotation = new Quaternion().setFromRotationMatrix(m).normalize();
    const expected = new Matrix4().makeRotationFromQuaternion(rotation);
    if (expected.elements.slice(0, 12).some((v, j) => Math.abs(v - m.elements[j]) > 0.0001)) {
      throw new Error(`Camera ${i + 1} has scaled or skewed axes.`);
    }
    return {
      label: `Camera ${i + 1} of ${frames.length}`,
      fov: (2 * Math.atan(height / (2 * k[1][1])) * 180) / Math.PI,
      pose: {
        position: [c2w[0][3], c2w[1][3], c2w[2][3]],
        quaternion: [rotation.x, rotation.y, rotation.z, rotation.w],
        coordinate_system: "rdf",
      },
    };
  });
}

// Our encoder writes an unextended v3 stream. Check the header before passing a file to Spark.
async function checkHeader(file: File) {
  const stream = file.stream().pipeThrough(new DecompressionStream("gzip")).getReader();
  const header = new Uint8Array(16);
  let length = 0;
  try {
    while (length < header.length) {
      const chunk = await stream.read();
      if (chunk.done) break;
      header.set(chunk.value.subarray(0, header.length - length), length);
      length += chunk.value.length;
    }
  } finally {
    await stream.cancel();
  }
  const data = new DataView(header.buffer);
  const count = data.getUint32(8, true);
  if (
    length < 16 ||
    data.getUint32(0, true) !== 0x5053474e ||
    data.getUint32(4, true) !== 3 ||
    count === 0 ||
    count > 10_000_000 ||
    header[12] > 3 ||
    header[13] > 23 ||
    header[14] ||
    header[15]
  ) {
    throw new Error("Choose a classic version 3 scene.spz with up to 10 million splats.");
  }
}

export function localForm(open: (scene: LocalScene) => void) {
  const form = el<HTMLFormElement>("#own-model");
  const button = el<HTMLButtonElement>("#own-model button");
  const warning = el("#own-model [role=status]");
  const dialog = el<HTMLDialogElement>("#notes");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const files = new FormData(form);
    const file = files.get("model") as File;
    const manifest = files.get("calibration") as File;
    button.disabled = true;
    warning.textContent = "Reading the camera poses…";
    try {
      await checkHeader(file);
      const cameras = await camerasFromScene(await manifest.text());
      if (!dialog.open) return;
      const heights: [number, number] = [Infinity, -Infinity];
      for (const { pose } of cameras) {
        heights[0] = Math.min(heights[0], pose.position[1]);
        heights[1] = Math.max(heights[1], pose.position[1]);
      }
      warning.textContent = "";
      dialog.close();
      form.reset();
      open({ file, cameras, heights });
    } catch (error) {
      console.error("Could not read the local reconstruction", error);
      warning.textContent =
        "Check the files. Use the SPZ from training and scene.json from its input bundle.";
    } finally {
      button.disabled = false;
    }
  };
}
