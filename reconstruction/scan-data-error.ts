/** An invalid geometry record or an unsupported binary layout. */

export class ScanDataError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "ScanDataError";
  }
}
