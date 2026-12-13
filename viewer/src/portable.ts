import "./style.css";
import { localFile } from "./assets";
import "./main";

for (const el of document.querySelectorAll<HTMLImageElement>("[data-img]")) {
  el.src = localFile(el.dataset.img!);
}
for (const anchor of document.querySelectorAll<HTMLAnchorElement>("[data-file]")) {
  const path = anchor.dataset.file!;
  if (anchor.hasAttribute("download")) {
    anchor.download = path.split("/").at(-1)!;
    anchor.addEventListener("click", () => {
      anchor.href = localFile(path);
    });
  } else anchor.href = localFile(path);
}
const video = document.querySelector("video")!;
document.querySelector("#play")!.addEventListener(
  "click",
  () => {
    if (!video.src) video.src = localFile(video.dataset.video!);
  },
  { capture: true },
);
