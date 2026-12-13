import { chromium, expect } from "@playwright/test";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  const page = await browser.newPage({
    offline: true,
    viewport: { width: 896, height: 504 },
    reducedMotion: "reduce",
  });
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text().slice(0, 200));
  });
  page.on("request", (r) => {
    if (/^https?:/.test(r.url())) errors.push("Network request " + r.url());
  });
  await page.goto(pathToFileURL(resolve("outputs/room-to-room.html")).href);
  await expect(page.locator("#enter")).toBeEnabled();
  await page.locator("#poster").evaluate((img) => img.decode());
  await page.locator("#cutaway").scrollIntoViewIfNeeded();
  await expect(page.locator("#cutaway")).not.toHaveAttribute("aria-valuenow", "0");
  await page.locator("#reveal").scrollIntoViewIfNeeded();
  await page.locator("#reveal").click();
  await expect(page.locator("#mask-views img")).toHaveCount(3);
  await expect(page.locator("#reveal")).toHaveText("Show masks");
  await page.locator("#play").click();
  await expect.poll(() => page.locator("video").evaluate((v) => v.currentTime)).toBeGreaterThan(0);
  await page.keyboard.press("Escape");
  await page.locator("nav a[href='#compare']").click();
  await expect(page.locator("#photo")).toHaveAttribute("src", /^blob:/);
  await expect(page.locator("#subjects img")).toHaveCount(7);
  await page.locator("#subjects img").evaluateAll((images) => Promise.all(images.map((i) => i.decode())));
  await page.locator("nav a[href='#cameras']").click();
  await expect(page.locator("#camera-name")).toHaveText("Photo 0191");
  await page.locator("nav a[href='#explore']").click();
  await page.locator("#choose").click();
  await page.locator('[data-quality="uniform"]').click();
  await page.locator("#enter").click();
  await expect(page.locator("#exit")).toBeVisible({ timeout: 110000 });
  await expect(page.locator("#walk-notice")).toBeHidden();
  await page.locator("#exit").click();
  await expect(page.locator("#stage canvas")).toHaveCount(0);
  await expect(page.getByRole("alert")).toBeHidden();
  expect(errors).toEqual([]);
  console.info("Offline film, comparison, map and WebGL passed without network requests.");
} finally {
  await browser.close();
}
