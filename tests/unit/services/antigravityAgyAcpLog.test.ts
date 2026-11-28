import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const { AgyAcpLogTail, agyAcpLogDir, parseAgyAcpRetryLine } =
  await import("../../../open-sse/services/antigravityAgyAcpLog.ts");

// Verbatim from official agy 1.5.19 in production (2026-11-28), truncated after the status.
const RETRY_429 =
  "I1128 22:49:38.050441   17366 run.go:308] Run: attempt 1 failed (transport error " +
  "(ResourceExhausted, HTTP 429): Resource has been exhausted (e.g. check quota).: " +
  "RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).), retrying in 4s";

test("parses agy's model retry line into a chain, attempt and upstream status", () => {
  assert.deepEqual(parseAgyAcpRetryLine(RETRY_429), {
    chain: "17366",
    attempt: 1,
    httpStatus: 429,
    reason: "ResourceExhausted",
  });
  assert.deepEqual(
    parseAgyAcpRetryLine(
      "I1128 22:51:11.342550   17366 run.go:308] Run: attempt 7 failed (transport error " +
        "(Unavailable, HTTP 503): capacity), retrying in 24.97s"
    ),
    { chain: "17366", attempt: 7, httpStatus: 503, reason: "Unavailable" }
  );
});

test("ignores every other agy log line", () => {
  for (const line of [
    "I1128 22:49:37.473615   17324 session_handlers.go:156] Advertising available models to client",
    "I1128 16:02:17.125210     113 server.go:1883] Sending user message to conversation x",
    "E1128 16:02:16.071159      68 errorreport.go:282] Failed to poll ListExperiments: HTTP 429",
    "Run: attempt 1 failed (transport error (ResourceExhausted, HTTP 429))",
    "",
  ]) {
    assert.equal(parseAgyAcpRetryLine(line), null, line);
  }
});

test("agy writes its ACP log under the profile's Gemini dir", () => {
  assert.equal(
    agyAcpLogDir("/data/agy-acp/p1"),
    path.join("/data/agy-acp/p1", ".gemini", "antigravity-cli", "log")
  );
});

test("tails only the log file of its own agy process and emits whole lines", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-log-tail-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const lines: string[] = [];
  const tail = new AgyAcpLogTail({ dir, pid: 4242, intervalMs: 10, onLine: (l) => lines.push(l) });
  t.after(() => tail.stop());
  tail.start();

  // The directory and the file appear only after agy starts.
  await new Promise((resolve) => setTimeout(resolve, 30));
  fs.writeFileSync(path.join(dir, "acp-server-20261128_194315-999.log"), "other process\n");
  const own = path.join(dir, "acp-server-20261128_194315-4242.log");
  fs.writeFileSync(own, "first line\nsecond ha");
  await waitFor(() => lines.length >= 1);
  assert.deepEqual(lines, ["first line"]);

  fs.appendFileSync(own, "lf\nthird\n");
  await waitFor(() => lines.length >= 3);
  assert.deepEqual(lines, ["first line", "second half", "third"]);

  tail.stop();
  fs.appendFileSync(own, "after stop\n");
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.equal(lines.length, 3);
});

test("starts over when agy's log file is truncated", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-log-tail-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, "acp-server-20261128_194315-7.log");
  fs.writeFileSync(file, "a long first line\n");
  const lines: string[] = [];
  const tail = new AgyAcpLogTail({ dir, pid: 7, intervalMs: 10, onLine: (l) => lines.push(l) });
  t.after(() => tail.stop());
  tail.start();
  await waitFor(() => lines.length === 1);
  fs.writeFileSync(file, "new\n");
  await waitFor(() => lines.length === 2);
  assert.deepEqual(lines, ["a long first line", "new"]);
});

async function waitFor(predicate: () => boolean, timeoutMs = 2_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error("timed out");
}
