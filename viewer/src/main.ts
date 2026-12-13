import { completion } from "./mask";
import { printHeadings } from "./lettering";
import { cutaway } from "./cutaway";
import { comparisons } from "./compare";
import { el, failure, paintIcons, read, show } from "./dom";
import { localForm } from "./local";
import { explore } from "./explore";
import { cameraMap, mapError } from "./map";
import type { Guide } from "./types";

function dialogs() {
  const film = el<HTMLDialogElement>("#film");
  const video = el<HTMLVideoElement>("#film video");
  for (const dialog of document.querySelectorAll("dialog")) {
    dialog.querySelector<HTMLButtonElement>(".close")!.onclick = () => dialog.close();
    dialog.addEventListener("click", (e) => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom)
        dialog.close();
    });
  }
  el("#play").onclick = async () => {
    film.showModal();
    try {
      await video.play();
    } catch (error) {
      if (!film.open) return;
      film.close();
      failure("The film couldn’t play. Check support for H.264 video.", error);
    }
  };
  film.onclose = () => {
    video.pause();
    video.currentTime = 0;
  };
  el("#problem button").onclick = () => {
    el("#problem").hidden = true;
  };
}

function fullscreen() {
  const expand = el<HTMLButtonElement>("#expand");
  if (!document.fullscreenEnabled) {
    expand.hidden = true;
    return;
  }
  expand.onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await el(".gallery").requestFullscreen();
    } catch (e) {
      failure("Fullscreen isn’t available in this window.", e);
    }
  };
  document.addEventListener("fullscreenchange", () => {
    const full = !!document.fullscreenElement;
    expand.title = full ? "Exit fullscreen" : "Enter fullscreen";
    expand.setAttribute("aria-label", expand.title);
    el("#expand i").dataset.icon = full ? "shrink" : "expand";
    paintIcons();
  });
}

async function init() {
  printHeadings();
  paintIcons();
  cutaway();
  completion();
  dialogs();
  fullscreen();
  const guide = await read<Guide>("index.json");
  const apartment = explore(guide);
  el("#info").onclick = el("#study-info").onclick = () => {
    show("#notes");
    apartment.runIfVisible();
  };
  let map: Promise<void> | undefined;
  let comparing = false;
  let filter: string | undefined;
  const linked = el<HTMLAnchorElement>("[data-filter]");
  linked.onclick = (event) => {
    if (!event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) filter = linked.dataset.filter;
  };
  function route() {
    const hash = location.hash.slice(1);
    const page = hash === "cameras" || hash === "compare" ? hash : "explore";
    document.body.dataset.page = page;
    el("#problem").hidden = true;
    for (const section of document.querySelectorAll<HTMLElement>("main>section"))
      section.hidden = section.id !== page;
    for (const a of document.querySelectorAll<HTMLAnchorElement>("nav a")) {
      if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    if (page !== "explore") apartment.leave(false);
    if (page === "cameras")
      map ??= cameraMap((target) => {
        history.pushState(null, "", "#explore");
        route();
        void apartment.start(target);
      }).catch((error) => {
        map = undefined;
        mapError(error);
      });
    if (page === "cameras" && filter) {
      const requested = filter;
      filter = undefined;
      void map?.then(() => {
        if (document.body.dataset.page !== "cameras") return;
        const picker = el<HTMLSelectElement>("#subset");
        picker.value = requested;
        picker.dispatchEvent(new Event("change"));
      });
    }
    window.scrollTo(0, 0);
    if (page === "compare" && !comparing) {
      comparisons(guide);
      comparing = true;
    }
  }
  localForm((custom) => {
    if (location.hash !== "#explore") history.pushState(null, "", "#explore");
    route();
    void apartment.start(custom.cameras[0], custom);
  });
  addEventListener("hashchange", route);
  el(".brand").onclick = () => apartment.leave(false);
  route();
}

init().catch((error) => failure("Couldn’t open the apartment data. Reload the page to try again.", error));
