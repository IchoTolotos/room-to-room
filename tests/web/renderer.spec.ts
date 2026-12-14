import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";
import { expect, test, type Page } from "@playwright/test";

// SwiftShader runs the actual Spark shaders and sort worker, including our SPZ decoder.
// Compare the unobstructed middle of the frame with the CUDA render at the same pose.
function errorToPoster(page: Page, room: string) {
  return referenceError(page, "./berlin/rooms/" + room + ".jpg");
}

async function referenceError(page: Page, source: string) {
  const shot = await page.screenshot({ type: "png", animations: "disabled" });
  return page.evaluate(
    async ({ png, source }) => {
      async function pixels(src: string) {
        const image = new Image();
        image.src = src;
        await image.decode();
        const canvas = document.createElement("canvas");
        canvas.width = 96;
        canvas.height = 54;
        const ctx = canvas.getContext("2d")!;
        ctx.drawImage(image, 0, 0, 96, 54);
        return ctx.getImageData(6, 13, 84, 20).data;
      }
      const a = await pixels("data:image/png;base64," + png);
      const b = await pixels(source);
      let sum = 0;
      for (let i = 0; i < a.length; i++) if (i % 4 !== 3) sum += Math.abs(a[i] - b[i]);
      return sum / (a.length * 0.75);
    },
    { png: shot.toString("base64"), source },
  );
}

test("sliding into the hallway wall stops before the bedroom", async ({ page }) => {
  await page.setViewportSize({ width: 704, height: 396 });
  await page.goto("/");
  await page.getByRole("button", { name: "Hallway", exact: true }).click();
  await page.getByRole("button", { name: "Explore in 3D" }).click();
  await expect(page.getByRole("button", { name: "Exit 3D" })).toBeVisible({ timeout: 60_000 });
  await expect(page.locator("#walk-notice")).toBeHidden();
  expect(await errorToPoster(page, "hall")).toBeLessThan(22);
  // From the hallway pose, a sideways drag reaches the bedroom wall. A second
  // push along the same heading should only move a little along its surface.
  const slide = async () => {
    await page.keyboard.down("Shift");
    await page.mouse.move(220, 190);
    await page.mouse.down();
    await page.mouse.move(380, 190);
    await page.mouse.up();
    await page.keyboard.up("Shift");
  };
  await slide();
  await expect.poll(() => errorToPoster(page, "hall"), { timeout: 60_000 }).toBeGreaterThan(23);
  const stopped = await page.screenshot({ animations: "disabled" });
  await slide();
  const source = "data:image/png;base64," + stopped.toString("base64");
  expect(await referenceError(page, source)).toBeLessThan(12);
  await page.getByRole("button", { name: "Reset viewpoint" }).click();
  await expect.poll(() => errorToPoster(page, "hall"), { timeout: 60_000 }).toBeLessThan(22);
});

const files = JSON.parse(readFileSync("viewer/public/berlin/index.json", "utf8")).walk;
function modelPaths(...keys: string[]) {
  return keys.map((key) => "/berlin/" + files[key].file).sort();
}

for (const variant of ["By room", "All rooms"])
  test(`walk with the real ${variant} model`, async ({ page }) => {
    test.setTimeout(360_000);
    const models: string[] = [];
    page.on("request", (r) => {
      if (r.url().includes(".spz")) models.push(new URL(r.url()).pathname);
    });
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.setViewportSize({ width: 896, height: 504 });
    await page.goto("/");
    if (variant === "All rooms") {
      await page.getByRole("button", { name: /Model loading/ }).click();
      await page.getByRole("button", { name: "All rooms 52.1 MB" }).click();
    }
    await page.getByRole("button", { name: "Explore in 3D" }).click();
    const canvas = page.locator("#stage canvas");
    await expect(page.getByRole("button", { name: "Exit 3D" })).toBeVisible({ timeout: 110_000 });
    await expect(canvas).toBeFocused();
    await expect(page.locator("#walk-notice")).toBeHidden();
    expect(await errorToPoster(page, "living")).toBeLessThan(22);
    await page.getByRole("button", { name: "Dining table", exact: true }).click();
    await expect(canvas).toBeFocused();
    await expect.poll(() => errorToPoster(page, "dining"), { timeout: 60_000 }).toBeLessThan(22);
    expect(await errorToPoster(page, "living")).toBeGreaterThan(28);
    if (variant === "By room") {
      await page.mouse.move(350, 218);
      await page.mouse.down();
      await page.mouse.move(605, 202);
      await page.mouse.up();
      await expect.poll(() => errorToPoster(page, "dining"), { timeout: 60_000 }).toBeGreaterThan(27);
      await page.getByRole("button", { name: "Reset viewpoint" }).click();
      await expect.poll(() => errorToPoster(page, "dining"), { timeout: 60_000 }).toBeLessThan(22);
      // SwiftShader redraws and sorts several full frames during the glide.
      await canvas.click({ position: { x: 448, y: 275 } });
      await expect.poll(() => errorToPoster(page, "dining"), { timeout: 100_000 }).toBeGreaterThan(27);
      expect(models.slice().sort()).toEqual(modelPaths("core", "living"));
    } else {
      expect(models.slice().sort()).toEqual(modelPaths("core", "living", "west", "bedroom"));
    }
    await page.keyboard.press("Escape");
    await expect(canvas).toHaveCount(0);
    expect(errors).toEqual([]);
  });

test("a late download never overrides a newer viewpoint or loads twice", async ({ page }) => {
  test.setTimeout(300_000);
  const models: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes(".spz")) models.push(new URL(r.url()).pathname);
  });
  await page.setViewportSize({ width: 800, height: 450 });
  await page.goto("/");
  await page.getByRole("button", { name: "Explore in 3D" }).click();
  await expect(page.getByRole("button", { name: "Exit 3D" })).toBeVisible({ timeout: 110_000 });
  const study = page.getByRole("button", { name: "Study", exact: true });
  const living = page.getByRole("button", { name: "Living room", exact: true });
  let resume!: () => void;
  const waiting = new Promise<void>((ok) => {
    resume = ok;
  });
  await page.route("**/west-*.spz", async (route) => {
    await waiting;
    await route.continue();
  });
  await study.click();
  await expect(page.locator("#walk-notice")).toContainText("Loading room detail", { timeout: 60_000 });
  expect(await errorToPoster(page, "living")).toBeLessThan(22);
  // A newer jump wins even when the previous download finishes later.
  await page.getByRole("button", { name: "Dining table", exact: true }).click();
  await expect.poll(() => errorToPoster(page, "dining"), { timeout: 100_000 }).toBeLessThan(22);
  resume();
  await expect(page.locator("#walk-notice")).toBeHidden({ timeout: 60_000 });
  expect(await errorToPoster(page, "dining")).toBeLessThan(22);
  await study.click();
  await expect.poll(() => errorToPoster(page, "study"), { timeout: 100_000 }).toBeLessThan(22);
  await living.click();
  await expect.poll(() => errorToPoster(page, "living"), { timeout: 100_000 }).toBeLessThan(22);
  expect(models.slice().sort()).toEqual(modelPaths("core", "living", "west"));
  await page.keyboard.press("Escape");
  await expect(page.locator("#stage canvas")).toHaveCount(0);
});

// A local import takes a single SPZ. Join the two parts seen by the fixture's
// living and dining cameras, plane by plane, without re-quantizing any splats.
function localSceneFile() {
  const parts = [files.core, files.living].map(({ file }) => {
    const data = gunzipSync(readFileSync("viewer/public/berlin/" + file));
    return { data, count: data.readUInt32LE(8), offset: 16 };
  });
  const header = Buffer.from(parts[0].data.subarray(0, 16));
  header.writeUInt32LE(parts[0].count + parts[1].count, 8);
  const planes = [header];
  // SPZ v3, SH1: position, opacity, colour, scale, rotation, harmonics.
  for (const width of [9, 1, 3, 3, 4, 9]) {
    for (const part of parts) {
      const end = part.offset + width * part.count;
      planes.push(part.data.subarray(part.offset, end));
      part.offset = end;
    }
  }
  for (const part of parts) expect(part.offset).toBe(part.data.length);
  return gzipSync(Buffer.concat(planes), { level: 1 });
}

test("open a local SPZ and its scene cameras without uploading them", async ({ page }) => {
  const writes: string[] = [];
  const models: string[] = [];
  page.on("request", (r) => {
    if (r.method() !== "GET") writes.push(r.url());
    if (r.url().includes(".spz")) models.push(r.url());
  });
  await page.setViewportSize({ width: 896, height: 504 });
  await page.goto("/");
  await page.getByRole("button", { name: "About the project" }).click();
  await page.getByText("Open your own reconstruction").click();
  const model = test.info().outputPath("scene.spz");
  writeFileSync(model, localSceneFile());
  await page.getByLabel("scene.spz").setInputFiles(model);
  const calibration = page.getByLabel("scene.json");
  await calibration.setInputFiles({
    name: "scene.json",
    mimeType: "application/json",
    buffer: Buffer.from("{}"),
  });
  const submit = page.getByRole("button", { name: "Open local scene" });
  await submit.click();
  await expect(page.getByText("Check the files.", { exact: false })).toBeVisible();
  await calibration.setInputFiles("tests/web/fixtures/scene.json");
  await submit.click();
  await expect(page.getByRole("button", { name: "Exit 3D" })).toBeVisible({ timeout: 60_000 });
  expect(await errorToPoster(page, "living")).toBeLessThan(22);
  await page.getByRole("slider", { name: "Local camera" }).press("End");
  await expect(page.getByText("Camera 2 of 2")).toBeVisible();
  await expect.poll(() => errorToPoster(page, "dining"), { timeout: 40_000 }).toBeLessThan(22);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Living room", exact: true })).toBeVisible();
  expect(models).toEqual([]);
  expect(writes).toEqual([]);
});

test("open the actual held-out camera in the streamed model and return to the same selection", async ({
  page,
}) => {
  await page.setViewportSize({ width: 750, height: 428 });
  await page.goto("/#cameras");
  const picker = page.getByRole("combobox", { name: "Camera selection" });
  await expect(page.getByText("1,511 cameras")).toBeVisible();
  await picker.selectOption("held");
  await expect(page.getByRole("img", { name: "Source photo 0191" })).toBeVisible();
  await page.getByRole("button", { name: "View this camera in 3D" }).click();
  await expect(page.getByRole("button", { name: "Exit 3D" })).toBeVisible({ timeout: 90000 });
  await expect(page.locator("#shot-title")).toHaveText("Photo 0191");
  await expect
    .poll(() => referenceError(page, "./berlin/matches/191-full.jpg"), { timeout: 30000 })
    .toBeLessThan(22);
  await page.goBack();
  await expect(page.locator("#stage canvas")).toHaveCount(0);
  await expect(picker).toHaveValue("held");
  await expect(page.getByRole("img", { name: "Source photo 0191" })).toBeVisible();
});

// A wide shot can hide a badly damaged floor. Inspect the actual pixels in the
// doorway, beyond the seven presets, against a render of the 7.84M-splat model.
test("the floor and bicycle hold up from the study doorway", async ({ page }) => {
  await page.setViewportSize({ width: 1728, height: 932 });
  await page.route("**/berlin/index.json", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.rooms[0].pose = {
      position: [-1.5128594, -0.0800076, -1.920106],
      quaternion: [-0.11466915, -0.10279989, 0.98799839, -0.01193117],
      coordinate_system: "rdf",
    };
    json.rooms[0].fov = 61;
    await route.fulfill({ response, json });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Explore in 3D" }).click();
  await expect(page.locator("#exit")).toBeVisible({ timeout: 90_000 });
  const reference = readFileSync("tests/web/fixtures/study-door.jpg");
  const actual = await page.screenshot({ animations: "disabled" });
  const errors = await page.evaluate(
    async (images) => {
      const layers = await Promise.all(
        images.map(async (src) => {
          const img = new Image();
          img.src = src;
          await img.decode();
          const canvas = document.createElement("canvas");
          canvas.width = img.width;
          canvas.height = img.height;
          const ctx = canvas.getContext("2d")!;
          ctx.drawImage(img, 0, 0);
          return ctx;
        }),
      );
      function rms(x: number, y: number, width: number, height: number) {
        const [a, b] = layers.map((ctx) => ctx.getImageData(x, y, width, height).data);
        let squared = 0;
        for (let i = 0; i < a.length; i++) if (i % 4 !== 3) squared += (a[i] - b[i]) ** 2;
        return Math.sqrt(squared / (width * height * 3));
      }
      return { floor: rms(715, 505, 305, 295), bike: rms(551, 110, 269, 490) };
    },
    [
      "data:image/jpeg;base64," + reference.toString("base64"),
      "data:image/png;base64," + actual.toString("base64"),
    ],
  );
  expect(errors.floor).toBeLessThan(8);
  expect(errors.bike).toBeLessThan(9);
});
