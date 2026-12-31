import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog } from "../../helpers/fakeAgyAcp.ts";
import { MAX_PROMPTS, runLiveToolsCheck } from "../../../scripts/ad-hoc/agy-acp-live-tools.ts";

/** Everything that reached the console, from the check itself and from OmniRoute's own logging. */
async function captured(run: () => Promise<unknown>): Promise<string> {
  const lines: string[] = [];
  const names = ["debug", "log", "info", "warn", "error"] as const;
  const original = names.map((name) => console[name]);
  names.forEach((name) => {
    console[name] = (...data: unknown[]) => void lines.push(data.map(String).join(" "));
  });
  try {
    await run();
  } finally {
    names.forEach((name, index) => {
      console[name] = original[index];
    });
  }
  return lines.join("\n");
}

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

// Found in review of huynle/OmniRoute#6: OmniRoute's warnings carry agy's own text as `detail`.
for (const [scenario, withPrompts, text] of [
  ["rpc-error", false, /private-token|alice|profile\.json/],
  ["quota-notice", true, /quota reached|Resets in/i],
] as const) {
  test(`agy's own text never reaches the output (${scenario})`, async () => {
    let result: Awaited<ReturnType<typeof run>> | undefined;
    const consoleText = await captured(async () => {
      result = await run(withPrompts, scenario);
    });
    assert.ok(result && result.failures > 0);
    const all = `${consoleText}\n${result.output}`;
    assert.doesNotMatch(all, text);
    assert.match(all, /agy_acp_/, "the error code is still shown");
  });
}

test("it stops at the first missing login, after one attempt", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-live-login-"));
  try {
    const fake = createFakeAgyAcp(root, "login-required");
    const lines: string[] = [];
    const print = (line: string) => void lines.push(line);
    await assert.rejects(runLiveToolsCheck({ ...fake, withPrompts: true, print }), {
      code: "agy_acp_login_required",
    });
    const sent = readFakeAgyLog(fake.profileDir, "frames.jsonl").map((frame) => frame.method);
    assert.deepEqual(sent, ["initialize", "authenticate"]);
    assert.deepEqual(lines, []);
  } finally {
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});
