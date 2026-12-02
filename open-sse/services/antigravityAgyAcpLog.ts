import fs from "node:fs";
import path from "node:path";

/**
 * Official agy retries failed model calls itself (a 429 quota error up to 7 times, ~2 minutes)
 * and reports nothing over ACP while it does: the only trace is a glog line in its own log file,
 * `$HOME/.gemini/antigravity-cli/log/acp-server-<time>-<pid>.log`. Tailing that file is how the
 * bridge learns that a silent turn is really an upstream quota failure (agy 1.5.19).
 */
export type AgyAcpUpstreamRetry = {
  /** glog thread id: constant across the attempts of one retry loop. */
  chain: string;
  attempt: number;
  httpStatus: number;
  /** gRPC status name, e.g. ResourceExhausted. */
  reason: string;
};

// I1128 22:49:38.050441   17366 run.go:308] Run: attempt 1 failed (transport error (ResourceExhausted, HTTP 429): ...
// Anchored, no nested or overlapping quantifiers (ReDoS-safe on untrusted log text).
const RETRY_LINE =
  /^[IWE]\d{4} \d{2}:\d{2}:\d{2}\.\d{1,9} +(\d{1,12}) run\.go:\d{1,6}\] Run: attempt (\d{1,4}) failed \(transport error \(([A-Za-z]{1,64}), HTTP (\d{3})\)/;

export function parseAgyAcpRetryLine(line: string): AgyAcpUpstreamRetry | null {
  const match = RETRY_LINE.exec(line);
  if (!match) return null;
  return {
    chain: match[1],
    attempt: Number(match[2]),
    httpStatus: Number(match[4]),
    reason: match[3],
  };
}

export function agyAcpLogDir(profileDir: string): string {
  return path.join(profileDir, ".gemini", "antigravity-cli", "log");
}

export type AgyAcpLogTailOptions = {
  dir: string;
  pid: number;
  onLine: (line: string) => void;
  intervalMs?: number;
};

const DEFAULT_INTERVAL_MS = 250;
const MAX_READ_BYTES = 1 << 20;
const MAX_PARTIAL_LINE = 64 * 1024;

/**
 * Polls one agy process's log file (fs.watch is unreliable on container volumes) and emits
 * whole lines. Starts at the beginning: agy creates a fresh file per process. Never throws:
 * a missing or unreadable log only means the bridge falls back to its timeouts.
 */
export class AgyAcpLogTail {
  private timer: ReturnType<typeof setInterval> | null = null;
  private file: string | null = null;
  private offset = 0;
  private partial = "";
  private busy = false;
  private stopped = false;

  constructor(private readonly options: AgyAcpLogTailOptions) {}

  start(): void {
    if (this.timer || this.stopped) return;
    this.timer = setInterval(
      () => void this.tick(),
      this.options.intervalMs ?? DEFAULT_INTERVAL_MS
    );
    this.timer.unref?.();
  }

  stop(): void {
    this.stopped = true;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  private async tick(): Promise<void> {
    if (this.busy || this.stopped) return;
    this.busy = true;
    try {
      if (!this.file) this.file = await this.findFile();
      if (this.file) await this.readNew(this.file);
    } catch {
      // Unreadable for now (rotation, permissions): try again on the next tick.
    } finally {
      this.busy = false;
    }
  }

  private async findFile(): Promise<string | null> {
    const suffix = `-${this.options.pid}.log`;
    let names: string[];
    try {
      names = await fs.promises.readdir(this.options.dir);
    } catch {
      return null;
    }
    const name = names.find((entry) => entry.startsWith("acp-server-") && entry.endsWith(suffix));
    return name ? path.join(this.options.dir, name) : null;
  }

  private async readNew(file: string): Promise<void> {
    const { size } = await fs.promises.stat(file);
    if (size < this.offset) {
      this.offset = 0;
      this.partial = "";
    }
    if (size === this.offset) return;
    const length = Math.min(size - this.offset, MAX_READ_BYTES);
    const handle = await fs.promises.open(file, "r");
    try {
      const buffer = Buffer.alloc(length);
      const { bytesRead } = await handle.read(buffer, 0, length, this.offset);
      this.offset += bytesRead;
      this.emit(buffer.subarray(0, bytesRead).toString("utf8"));
    } finally {
      await handle.close();
    }
  }

  private emit(chunk: string): void {
    const text = this.partial + chunk;
    const lines = text.split("\n");
    this.partial = (lines.pop() ?? "").slice(-MAX_PARTIAL_LINE);
    for (const line of lines) {
      if (this.stopped) return;
      if (line) this.options.onLine(line);
    }
  }
}
