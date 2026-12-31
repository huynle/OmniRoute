import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog } from "../../helpers/fakeAgyAcp.ts";
import { MAX_PROMPTS, runLiveToolsCheck } from "../../../scripts/ad-hoc/agy-acp-live-tools.ts";

async function run(withPrompts: boolean, scenario = "normal", maxPrompts?: number) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-live-tools-"));
  try {
    const fake = createFakeAgyAcp(root, scenario);
    const lines: string[] = [];
    const print = (line: string) => void lines.push(line);
    const result = await runLiveToolsCheck({ ...fake, withPrompts, maxPrompts, print });
    const sent = readFakeAgyLog(fake.profileDir, "frames.jsonl").filter(
      (frame) => frame.method === "session/prompt"
    ).length;
    return { ...result, sent, output: lines.join("\n") };
  } finally {
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
}

test("without --with-prompts the live check opens sessions but sends no prompt", async () => {
  const { failures, prompts, sent, output } = await run(false);
  assert.equal(failures, 0, output);
  assert.deepEqual([prompts, sent], [0, 0]);
});

test("with prompts it stays under its limit and passes", async () => {
  const { failures, prompts, sent, output } = await run(true);
  assert.equal(failures, 0, output);
  assert.equal(prompts, 8);
  assert.equal(sent, 8);
  assert.ok(prompts <= MAX_PROMPTS);
});

test("it reports missing client tools as a failure", async () => {
  const { failures, prompts, output } = await run(false, "mcp-preload-timeout");
  assert.equal(failures, 6, output);
  assert.equal(prompts, 0);
  assert.match(output, /FAIL .*424 agy_acp_tools_unavailable/);
});

test("agy never gets more prompts than the limit", async () => {
  const { failures, sent, output } = await run(true, "normal", 3);
  assert.equal(sent, 3);
  assert.equal(failures, 5, output);
  assert.match(output, /live_check_prompt_limit/);
  assert.equal((await run(true, "normal", 100)).sent, 8);
  assert.equal(MAX_PROMPTS, 12);
});
