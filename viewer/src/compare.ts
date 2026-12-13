import { filmstrip } from "./filmstrip";
import { berlin, el, failure, serial, show, stepper } from "./dom";
import type { Guide, Model } from "./types";

const variants: Record<Model, string> = {
  full: "Full",
  uniform: "Uniform",
  selected: "Coverage",
};

function showMeans({ models, means }: Guide) {
  for (const model of Object.keys(variants) as Model[]) {
    const row = el<HTMLTableSectionElement>("#results").insertRow();
    const label = `${variants[model]} · ${models[model].training.toLocaleString("en-US")}`;
    for (const value of [label, means[model].psnr.toFixed(2) + " dB", means[model].ssim.toFixed(3)]) {
      row.insertCell().textContent = value;
    }
  }
}

async function photo(src: string, alt: string, id: string) {
  const image = new Image();
  image.src = berlin("matches/" + src + ".jpg");
  image.alt = alt;
  image.id = id;
  await image.decode();
  return image;
}

export function comparisons(guide: Guide) {
  let index = 0;
  let revision = 0;
  const { matches } = guide;
  const pair = el(".pair");
  const variant = el<HTMLSelectElement>("#variant");
  const wipe = el<HTMLInputElement>("#wipe");
  const detail = el<HTMLButtonElement>("#detail");
  const mark = filmstrip(
    el("#subjects"),
    matches.map(({ id, label }) => ({ path: "matches/" + id + ".webp", label: "Compare " + label })),
    (i) => {
      index = i;
      void update();
    },
  );
  detail.onclick = () => {
    const zoom = pair.classList.toggle("zoom");
    detail.setAttribute("aria-pressed", String(zoom));
    detail.firstChild!.textContent = zoom ? "Show full view " : "Inspect detail ";
    detail.querySelector("span")!.textContent = zoom ? "−" : "+";
  };
  showMeans(guide);

  function slide() {
    pair.style.setProperty("--split", wipe.value + "%");
    wipe.setAttribute("aria-valuetext", wipe.value + "% photograph");
    el(".photo-tag").hidden = +wipe.value < 24;
    el(".render-tag").hidden = +wipe.value > 84;
  }

  async function update() {
    const token = ++revision;
    const {
      id,
      label,
      scores,
      note,
      detail: [x, y],
    } = matches[index];
    mark(index);
    el("#observation").textContent = note;
    pair.style.setProperty("--x", 50 - 250 * x + "%");
    pair.style.setProperty("--y", 50 - 250 * y + "%");
    const model = variant.value as Model;
    const score = scores[model];
    pair.setAttribute("aria-busy", "true");
    el("#subject").textContent = label;
    el("#frame-name").textContent = `Photo ${serial(id)} · ${index + 1} of ${matches.length}`;
    el("#psnr").textContent = `${score.psnr.toFixed(2)} dB`;
    el("#ssim").textContent = score.ssim.toFixed(3);
    try {
      const [reference, render] = await Promise.all([
        photo(id + "-photo", label + " · held-out photograph", "photo"),
        photo(id + "-" + model, label + " · " + variants[model] + " render", "render"),
      ]);
      if (token !== revision) return;
      el("#render").replaceWith(render);
      el("#photo").replaceWith(reference);
      pair.setAttribute("aria-busy", "false");
      pair.classList.remove("missing");
    } catch (error) {
      if (token !== revision) return;
      pair.setAttribute("aria-busy", "false");
      pair.classList.add("missing");
      failure("This pair couldn’t load. Try another view or reload the page.", error);
    }
  }

  stepper("#match-prev", "#match-next", (step) => {
    index = (index + step + matches.length) % matches.length;
    void update();
  });
  variant.onchange = update;
  wipe.oninput = slide;
  el("#method").onclick = () => show("#metrics");
  slide();
  void update();
}
