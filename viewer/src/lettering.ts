/** Cut capitals for the project titles. Each path is drawn on a 100-unit baseline. */
const cuts: Record<string, [number, string]> = {
  A: [64, "M12 0H52L64 100H40L38 79H26L24 100H0ZM27 60H37L32 16Z"],
  B: [
    61,
    "M0 0H42Q60 0 60 17V34Q60 45 50 48Q61 51 61 63V83Q61 100 44 100H0ZM24 18V40H30Q36 40 36 34V23Q36 18 30 18ZM24 58V82H31Q37 82 37 76V64Q37 58 31 58Z",
  ],
  C: [
    60,
    "M60 39H36V23Q36 17 30 17Q24 17 24 23V77Q24 83 30 83Q36 83 36 77V58H60V80Q60 100 39 100H21Q0 100 0 80V20Q0 0 21 0H39Q60 0 60 20Z",
  ],
  E: [53, "M0 0H53V20H25V39H50V58H25V80H53V100H0Z"],
  H: [62, "M0 0H25V39H37V0H62V100H37V60H25V100H0Z"],
  I: [25, "M0 0H25V100H0Z"],
  L: [52, "M0 0H25V79H52V100H0Z"],
  M: [80, "M0 0H32L40 50L48 0H80V100H59V41L49 100H31L21 41V100H0Z"],
  N: [63, "M0 0H26L41 49V0H63V100H38L22 49V100H0Z"],
  O: [
    62,
    "M22 0H40Q62 0 62 22V78Q62 100 40 100H22Q0 100 0 78V22Q0 0 22 0ZM25 24V76Q25 82 31 82Q37 82 37 76V24Q37 18 31 18Q25 18 25 24Z",
  ],
  P: [60, "M0 0H41Q60 0 60 19V46Q60 65 42 65H25V100H0ZM25 18V47H30Q36 47 36 41V24Q36 18 30 18Z"],
  R: [
    62,
    "M0 0H43Q61 0 61 18V36Q61 49 51 52Q61 55 61 67V90Q61 97 62 100H37Q36 98 36 91V68Q36 61 30 61H25V100H0ZM25 18V43H30Q36 43 36 37V24Q36 18 30 18Z",
  ],
  S: [
    60,
    "M60 32H36V22Q36 16 30 16Q24 16 24 22V26Q24 31 30 35L47 48Q60 57 60 69V79Q60 100 40 100H20Q0 100 0 80V65H24V78Q24 84 30 84Q36 84 36 77V72Q36 68 30 64L13 52Q0 43 0 30V20Q0 0 21 0H39Q60 0 60 20Z",
  ],
  T: [60, "M0 0H60V21H42V100H18V21H0Z"],
  V: [63, "M0 0H25L32 75L39 0H63L50 100H13Z"],
};

function imprint(title: string) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("fill", "currentColor");
  svg.setAttribute("fill-rule", "evenodd");
  const lines = title.split("/");
  let width = 0;
  lines.forEach((line, i) => {
    let x = 0;
    for (const c of line) {
      if (c === " ") {
        x += 22;
        continue;
      }
      const [advance, d] = cuts[c];
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      p.setAttribute("transform", `translate(${x} ${i * 107})`);
      svg.append(p);
      x += advance + 5;
    }
    width = Math.max(width, x - 5);
  });
  svg.setAttribute("viewBox", `0 0 ${width} ${107 * lines.length - 7}`);
  return svg;
}

export function printHeadings() {
  for (const node of document.querySelectorAll<HTMLElement>("[data-print]")) {
    node.replaceChildren(imprint(node.dataset.print!));
  }
}
