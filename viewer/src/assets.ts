/** The web build fetches static files. The portable build lazily decodes the same bytes. */
const urls = new Map<string, string>();

export function localFile(path: string): string {
  if (import.meta.env.MODE !== "portable") return import.meta.env.BASE_URL + path;
  const cached = urls.get(path);
  if (cached) return cached;
  const tag = document.getElementById("asset:" + path);
  if (!tag) throw new Error("Missing packaged file " + path);
  const bytes = tag.textContent ?? "";
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  // Bound peak memory on browsers without a native base64 decoder for typed arrays.
  const length = 4 * 262144;
  for (let i = 0; i < bytes.length; i += length) {
    const raw = atob(bytes.slice(i, i + length));
    const data = new Uint8Array(raw.length);
    for (let j = 0; j < raw.length; j++) data[j] = raw.charCodeAt(j);
    chunks.push(data);
  }
  const url = URL.createObjectURL(new Blob(chunks, { type: tag.dataset.mime }));
  urls.set(path, url);
  tag.remove();
  return url;
}
export function berlin(path: string) {
  return localFile("berlin/" + path);
}
