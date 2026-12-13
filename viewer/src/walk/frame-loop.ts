/** Schedule a frame for input, a resize or an asynchronous depth sort.
 * Only held keys and glides request a continuous sequence of frames.
 */
export function frameLoop(draw: (seconds: number) => boolean) {
  let running = false;
  let previous: number | undefined;
  let request: number | undefined;

  function frame(time: number) {
    request = undefined;
    if (!running) return;
    const seconds = previous === undefined ? 0 : (time - previous) / 1000;
    previous = time;
    const moving = draw(seconds);
    if (moving) invalidate();
    else previous = undefined;
  }
  function invalidate() {
    if (running && request === undefined) request = requestAnimationFrame(frame);
  }
  function setRunning(next: boolean) {
    if (running === next) return;
    running = next;
    if (running) invalidate();
    else {
      if (request !== undefined) cancelAnimationFrame(request);
      previous = request = undefined;
    }
  }
  return { setRunning, invalidate };
}
