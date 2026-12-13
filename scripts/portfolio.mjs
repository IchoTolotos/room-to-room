// Package the public demo separately from the repository and offline editions.
import { readFileSync, writeFileSync } from "node:fs";
import { Window } from "happy-dom";

const url = "https://www.pablothiermann.com/room-to-room";
const entry = new URL("../viewer/dist/index.html", import.meta.url);
const dom = new Window({ settings: { disableJavaScriptEvaluation: true, disableCSSFileLoading: true } });
const doc = new dom.DOMParser().parseFromString(readFileSync(entry, "utf8"), "text/html");
const get = (selector) => {
  const node = doc.querySelector(selector);
  if (!node) throw new Error("Missing viewer element " + selector);
  return node;
};

// Vite handles imports. References to files in public/ are relative to the HTML by default.
// Keep hash-only links relative to the current document so changing views never reloads it.
for (const node of doc.querySelectorAll("[src], [href]")) {
  for (const attr of ["src", "href"]) {
    const value = node.getAttribute(attr);
    if (value?.startsWith("./")) node.setAttribute(attr, "/room-to-room/" + value.slice(2));
  }
}

doc.title = "Room to Room · Gaussian splatting · Pablo Thiermann";
get('link[rel="icon"]').setAttribute("href", "/Favicon.svg?v=summit");
doc.head.insertAdjacentHTML(
  "beforeend",
  `
    <link rel="canonical" href="${url}">
    <link rel="apple-touch-icon" href="/apple-touch-icon.png?v=summit">
    <meta property="og:url" content="${url}">
    <meta property="og:title" content="Room to Room · Pablo Thiermann">
    <meta property="og:description" content="Walk through a Berlin apartment rebuilt from 1,416 photographs. Compare the reconstruction with views the model never saw.">
    <meta property="og:type" content="website">
    <meta property="og:image" content="https://www.pablothiermann.com/share/room-to-room.png">
    <meta property="og:image:type" content="image/png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:image:alt" content="Room to Room · A cutaway of the Berlin apartment">
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="Room to Room · Pablo Thiermann">
    <meta name="twitter:description" content="Walk through a Berlin apartment rebuilt from 1,416 photographs.">
    <meta name="twitter:image" content="https://www.pablothiermann.com/share/room-to-room.png">
    <style>
      .mast .back {display:flex;align-items:center;min-height:44px;gap:.45em;font-size:max(15px,1.52cqw);font-weight:550;letter-spacing:-.03em}
      .back svg {width:1em;height:1em}
      .back:hover {text-decoration:underline;text-underline-offset:.2em}
      .mast nav {margin-left:auto;margin-right:3.1cqw}
      .credits strong a {text-decoration:none}
      .projects {display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:1em;border-top:var(--rule);padding:.55em 0;font-size:clamp(15px,1.65cqw,24px);font-weight:600;letter-spacing:-.04em}
      .projects a {display:flex;gap:.45em;min-height:44px;align-items:center;justify-self:start}
      .projects a:last-child {justify-self:end;text-align:right}
      .projects a:hover {text-decoration:underline;text-decoration-color:var(--sun);text-underline-offset:.2em}
      .projects small {font:400 .82em var(--mono);letter-spacing:0}
      body:not([data-mode="cover"]) .projects {display:none}
      @media(max-width:700px){.mast nav{order:3;margin:0}.mast .back{min-height:36px;font-size:clamp(14px,4cqw,19px)}.mast{padding-top:3.6cqw}}
    </style>
  `,
);
get(".mast").insertAdjacentHTML(
  "beforeend",
  `
  <a class="back" href="/#room-to-room">
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25">
      <path d="M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"/>
    </svg>All work
  </a>`,
);

// Keep repository-only destinations out of the visitor experience.
get(".details .action").outerHTML =
  '<a class="action" href="#compare">Compare with photos <span>→</span></a>';
get('.story a[href*="docs/completion"]').remove();
get('.references a[href*="github.com"]').outerHTML = '<a href="/about">About Pablo ↗</a>';
get(".credits strong").innerHTML = 'Room to Room <span>by</span> <a href="/about">Pablo Thiermann</a>';
get("main").insertAdjacentHTML(
  "beforeend",
  `
  <nav class="projects" aria-label="Browse projects">
    <a href="/handbook" aria-label="Previous project, Filmmaking Handbook"><span aria-hidden="true">←</span> Filmmaking Handbook</a>
    <small>04 / 09</small>
    <a href="/portfolio/crispy-fries" aria-label="Next project, Crispy Fries">Crispy Fries <span aria-hidden="true">→</span></a>
  </nav>`,
);
get(".credits").insertAdjacentHTML(
  "beforeend",
  '<span><a href="/imprint">Imprint</a> · <a href="/privacy-policy">Privacy</a></span>',
);

const html = "<!doctype html>\n" + doc.documentElement.outerHTML + "\n";
if (/github\.com\/IchoTolotos\/room-to-room|(?:href|src)="\.\//i.test(html)) {
  throw new Error("Unexpected local link in public viewer");
}
writeFileSync(entry, html.replace(/[ \t]+$/gm, ""));
await dom.happyDOM.close();
