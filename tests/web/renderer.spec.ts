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
  await expect.poll(() => errorToPoster(page, "hall"), { timeout: 30_000 }).toBeGreaterThan(23);
  const stopped = await page.screenshot({ animations: "disabled" });
  await slide();
  const source = "data:image/png;base64," + stopped.toString("base64");
  expect(await referenceError(page, source)).toBeLessThan(12);
  await page.getByRole("button", { name: "Reset viewpoint" }).click();
  await expect.poll(() => errorToPoster(page, "hall"), { timeout: 30_000 }).toBeLessThan(22);
});

for (const variant of ["Light", "Detail"])
  test(`walk with the real ${variant} model`, async ({ page }) => {
    test.setTimeout(240_000);
    const models: string[] = [];
    page.on("request", (r) => {
      if (r.url().includes(".spz")) models.push(new URL(r.url()).pathname);
    });
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.setViewportSize({ width: 896, height: 504 });
    await page.goto("/");
    if (variant === "Detail") {
      await page.getByRole("button", { name: /Model quality/ }).click();
      await page.getByRole("button", { name: "Detail 19.9 MB" }).click();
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
    if (variant === "Light") {
      await page.mouse.move(350, 218);
      await page.mouse.down();
      await page.mouse.move(605, 202);
      await page.mouse.up();
      await expect.poll(() => errorToPoster(page, "dining"), { timeout: 30_000 }).toBeGreaterThan(27);
      await page.getByRole("button", { name: "Reset viewpoint" }).click();
      await expect.poll(() => errorToPoster(page, "dining"), { timeout: 30_000 }).toBeLessThan(22);
      // SwiftShader redraws and sorts several full frames during the glide.
      await canvas.click({ position: { x: 448, y: 275 } });
      await expect.poll(() => errorToPoster(page, "dining"), { timeout: 100_000 }).toBeGreaterThan(27);
    }
    expect(models).toEqual([
      variant === "Light" ? "/berlin/light-49aa007e.spz" : "/berlin/detail-ed081423.spz",
    ]);
    await page.keyboard.press("Escape");
    await expect(canvas).toHaveCount(0);
    expect(errors).toEqual([]);
  });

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
  await page.getByLabel("scene.spz").setInputFiles("viewer/public/berlin/light-49aa007e.spz");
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

test("open the actual held-out camera in the Light model and return to the same selection", async ({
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
