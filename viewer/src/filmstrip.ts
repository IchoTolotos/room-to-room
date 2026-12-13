import { berlin } from "./assets";

export function filmstrip(
  reel: HTMLElement,
  thumbs: { path: string; label: string }[],
  choose: (index: number) => void,
) {
  const buttons = thumbs.map(({ path, label }, i) => {
    const button = document.createElement("button");
    button.setAttribute("aria-label", label);
    button.title = label;
    const thumb = new Image();
    thumb.src = berlin(path);
    thumb.alt = "";
    button.append(thumb);
    button.onclick = () => choose(i);
    reel.append(button);
    return button;
  });
  return (key: number) => {
    for (const [i, b] of buttons.entries()) b.setAttribute("aria-pressed", String(key === i));
    const button = buttons[key];
    if (button && reel.scrollWidth > reel.clientWidth) {
      reel.scrollTo({
        left: button.offsetLeft + button.offsetWidth / 2 - reel.clientWidth / 2,
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
      });
    }
  };
}
