import { expect, test } from "@playwright/test";

const dimensions = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
  { width: 844, height: 390 },
];

for (const viewport of dimensions)
  test(`explore, inspect and compare at ${viewport.width}px`, async ({ page, baseURL }) => {
    const errors: string[] = [];
    const seen: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (r) => seen.push(r.url()));
    page.on("response", (r) => {
      if (r.status() >= 400) errors.push(r.url());
    });
    await page.setViewportSize(viewport);
    await page.goto("/");
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    const link = (name: string) => page.getByRole("link", { name, exact: true });
    await expect(button("Explore in 3D")).toBeEnabled();
    await expect(button("Model quality · Light (9.9 MB)")).toBeVisible();
    await expect(page.getByRole("heading", { name: "Berlin Apartment" })).toBeVisible();
    expect(seen.some((url) => url.includes(".spz") || url.includes("spark.module"))).toBe(false);
    await button("Next viewpoint").click();
    await expect(page.getByRole("img", { name: "Reconstructed view · Dining table" })).toBeVisible();
    await button("Previous viewpoint").click();
    await expect(button("Living room")).toHaveAttribute("aria-pressed", "true");
    const license = "https://creativecommons.org/licenses/by/4.0/";
    await expect(page.getByRole("contentinfo").getByRole("link", { name: "CC BY 4.0" })).toHaveAttribute(
      "href",
      license,
    );
    await button("About the project").click();
    await expect(
      page.getByRole("dialog", { name: "Berlin Apartment" }).getByRole("link", { name: "CC BY 4.0" }),
    ).toHaveAttribute("href", license);
    await expect(link("Light SPZ · 9.9 MB")).toHaveAttribute("href", "./berlin/light-49aa007e.spz");
    await expect(link("Detail SPZ · 19.9 MB")).toHaveAttribute("href", "./berlin/detail-ed081423.spz");
    await expect(page.getByRole("link", { name: /Full SPZ/ })).toHaveAttribute(
      "href",
      /berlin-six-rooms-v1\/scene\.spz$/,
    );
    await expect(page.getByRole("dialog")).toContainText("noncommercial research");
    await button("Close notes").click();
    await link("Camera map").click();
    const subset = page.getByRole("combobox", { name: "Camera selection" });
    await expect(page.getByText("1,511 cameras")).toBeVisible();
    for (const [key, n] of [
      ["full", "1,416"],
      ["held", "95"],
      ["linked", "667"],
      ["backbone", "170"],
      ["uniform", "512"],
      ["selected", "512"],
    ]) {
      await subset.selectOption(key);
      await expect(page.getByText(n + " cameras", { exact: true })).toBeVisible();
    }
    await subset.selectOption("held");
    const source = page.getByRole("img", { name: /^Source photo/ });
    await expect(source).toBeVisible();
    const before = await source.getAttribute("aria-label");
    await button("Next camera").click();
    await expect(source).not.toHaveAttribute("aria-label", before!);
    await button("Previous camera").click();
    await expect(source).toHaveAttribute("aria-label", before!);
    const marker = page.locator("#markers");
    await marker.click({ position: { x: 50, y: 80 } });
    await expect(source).not.toHaveAttribute("aria-label", before!);

    await link("Compare").click();
    await expect(page.getByRole("img", { name: "Living room · Full render" })).toBeVisible();
    await expect(page.getByText("26.64 dB")).toBeVisible();
    const wipe = page.getByRole("slider", { name: "Photograph coverage" });
    await wipe.press("End");
    await expect(wipe).toHaveValue("100");
    await expect(page.getByText("Splat", { exact: true })).toBeHidden();
    await wipe.press("Home");
    await expect(page.getByText("Photograph", { exact: true })).toBeHidden();
    await wipe.click({ position: { x: Math.round((await wipe.boundingBox())!.width * 0.55), y: 60 } });
    expect(Number(await wipe.inputValue())).toBeCloseTo(55, 0);
    await button("Previous comparison").click();
    await expect(page.getByText("Behind the door", { exact: true })).toBeVisible();
    await expect(page.getByText("19.40 dB")).toBeVisible();
    await page.getByRole("combobox", { name: "Compare model" }).selectOption("selected");
    await expect(page.getByRole("img", { name: "Behind the door · Coverage render" })).toBeVisible();
    await button("How the scores work").click();
    await expect(page.getByRole("cell", { name: "27.10 dB" })).toBeVisible();
    await page.keyboard.press("Escape");
    await page.goBack();
    await expect(subset).toHaveValue("held");
    expect(seen.filter((url) => url.startsWith("http") && !url.startsWith(baseURL!))).toEqual([]);
    expect(errors).toEqual([]);
  });

test("play the local 21 second film without a model download", async ({ page }) => {
  const models: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes(".spz")) models.push(req.url());
  });
  await page.goto("/");
  await page.getByRole("button", { name: /Play film/ }).click();
  const player = page.locator("video");
  await expect(player).toBeVisible();
  await expect.poll(() => player.evaluate((video: HTMLVideoElement) => video.currentTime)).toBeGreaterThan(0);
  expect(await player.evaluate((video: HTMLVideoElement) => video.duration)).toBeCloseTo(21, 1);
  await page.keyboard.press("Escape");
  await expect(player).toBeHidden();
  await expect(player).toHaveJSProperty("paused", true);
  expect(models).toEqual([]);
});

test("cancelling startup releases the canvas, then a missing model has a visible error", async ({ page }) => {
  await page.goto("/");
  const enter = page.getByRole("button", { name: "Explore in 3D" });
  let resume!: () => void;
  const waiting = new Promise<void>((ok) => {
    resume = ok;
  });
  await page.route("**/light-*.spz", async (route) => {
    await waiting;
    await route.fulfill({ status: 404 });
  });
  const requested = page.waitForRequest("**/light-*.spz");
  await enter.click();
  await requested;
  await page.getByRole("button", { name: "Cancel" }).click();
  resume();
  await expect(page.locator("#stage canvas")).toHaveCount(0);
  await expect(enter).toBeVisible();
  await enter.click();
  await expect(page.getByRole("alert")).toContainText("Couldn’t start 3D");
  await expect(enter).toBeVisible();
  await expect(page.locator("#stage canvas")).toHaveCount(0);
});
test("rotate the miniature and follow the field notes without entering WebGL", async ({ page }) => {
  const models: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes(".spz")) models.push(req.url());
  });
  await page.goto("/");
  const model = page.getByRole("slider", { name: "Rotate the apartment cutaway" });
  const spin = page.getByRole("button", { name: "Start rotation" });
  await expect(spin).toBeAttached();
  await model.scrollIntoViewIfNeeded();
  await expect(model).not.toHaveAttribute("aria-valuenow", "0");
  const area = await model.evaluate((c: HTMLCanvasElement) => {
    const data = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
    let drawn = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i]) drawn++;
    return drawn;
  });
  expect(area).toBeGreaterThan(30_000);
  await model.press("Home");
  await model.press("ArrowRight");
  await expect(model).toHaveAttribute("aria-valuenow", /^(9|10)$/);
  await expect(page.getByRole("button", { name: "Living room", exact: true })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await spin.click();
  const after = await model.getAttribute("aria-valuenow");
  await expect(model).not.toHaveAttribute("aria-valuenow", after!);
  await page.getByRole("button", { name: "Pause rotation" }).click();
  const masks = page.getByRole("button", { name: "Hide masks" });
  await masks.scrollIntoViewIfNeeded();
  await expect(masks).toBeEnabled();
  await expect(page.getByRole("img", { name: /Guitar on the living room wall/ })).toHaveCount(3);
  await masks.click();
  await expect(page.getByRole("button", { name: "Show masks" })).toHaveAttribute("aria-pressed", "false");
  await page.getByRole("link", { name: /Inspect the camera map/ }).click();
  await expect(page.getByRole("combobox", { name: "Camera selection" })).toHaveValue("linked");
  await expect(page.getByText("667 cameras")).toBeVisible();
  expect(await page.evaluate(() => window.scrollY)).toBe(0);
  await page.goBack();
  await page.getByRole("button", { name: /Methods and downloads/ }).click();
  await expect(page.getByRole("dialog", { name: "Berlin Apartment" })).toBeVisible();
  expect(models).toEqual([]);
});

test("inspect the identical crop on both sides of the comparison", async ({ page }) => {
  await page.goto("/#compare");
  const leaves = page.getByRole("button", { name: "Compare Leaves" });
  await leaves.click();
  const photo = page.getByRole("img", { name: "Leaves · held-out photograph" });
  const render = page.getByRole("img", { name: "Leaves · Full render" });
  await expect(render).toBeVisible();
  const full = await photo.boundingBox();
  await page.getByRole("button", { name: "Inspect detail" }).click();
  const rect = await photo.boundingBox();
  expect(rect).toEqual(await render.boundingBox());
  expect(rect!.width / full!.width).toBeCloseTo(2.5);
  await page.getByRole("combobox", { name: "Compare model" }).selectOption("uniform");
  const light = page.getByRole("img", { name: "Leaves · Uniform render" });
  await expect(light).toBeVisible();
  expect(await light.boundingBox()).toEqual(rect);
  await page.getByRole("button", { name: "Show full view" }).click();
  expect(await photo.boundingBox()).toEqual(full);
});

test("the gallery can be expanded, browsed and closed", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Enter fullscreen" }).click();
  const close = page.getByRole("button", { name: "Exit fullscreen" });
  await expect(close).toBeVisible();
  expect(await page.evaluate(() => document.fullscreenElement?.className)).toBe("gallery");
  await page.getByRole("button", { name: "Next viewpoint" }).click();
  await expect(page.getByRole("img", { name: "Reconstructed view · Dining table" })).toBeVisible();
  await close.click();
  await expect(page.getByRole("button", { name: "Enter fullscreen" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Camera map", exact: true })).toBeVisible();
});
