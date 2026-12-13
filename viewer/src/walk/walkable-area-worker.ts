// Derives a model's walkable area off the main thread: reading two million splats and the grid
// work take a few hundred milliseconds, which would stall the page's first frames of the model.

import { readSpz } from "./splat-cloud";
import { deriveWalkableArea, type UpAxis, type WalkableResult } from "./walkable-area";

export type WalkableRequest = { file: ArrayBuffer; start: [number, number, number]; up: UpAxis };
export type WalkableResponse = { result: WalkableResult } | { error: string };

const scope = globalThis as unknown as {
  onmessage: ((event: MessageEvent<WalkableRequest>) => void) | null;
  postMessage: (message: WalkableResponse, transfer?: Transferable[]) => void;
};

scope.onmessage = (event) => {
  const { file, start, up } = event.data;
  readSpz(file)
    .then((cloud) => {
      const result = deriveWalkableArea(cloud, start, up);
      const transfer = result.ok ? [result.area.reachable.buffer, result.hidden.buffer] : [];
      scope.postMessage({ result }, transfer as Transferable[]);
    })
    .catch((error: unknown) => {
      scope.postMessage({ error: error instanceof Error ? error.message : String(error) });
    });
};
