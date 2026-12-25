import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const TEST_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-fusion-scan-"));
const ORIGINAL_DATA_DIR = process.env.DATA_DIR;
process.env.DATA_DIR = TEST_DATA_DIR;

const { tryFusionDispatch } = await import("../../open-sse/services/combo/dispatchPrelude.ts");
const { resolveComboSetupConfig } = await import("../../open-sse/services/comboConfig.ts");
const core = await import("../../src/lib/db/core.ts");

test.after(() => {
  core.resetDbInstance();
  if (ORIGINAL_DATA_DIR === undefined) delete process.env.DATA_DIR;
  else process.env.DATA_DIR = ORIGINAL_DATA_DIR;
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

function answer(content: string): Response {
  return new Response(JSON.stringify({ choices: [{ message: { role: "assistant", content } }] }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

async function dispatch(strategy: string, config: Record<string, unknown>) {
  let reads = 0;
  const warnings: string[] = [];
  const called: string[] = [];
  const body = {
    model: "c",
    get messages() {
      reads++;
      return [{ role: "user", content: "hi" }];
    },
  };
  const combo = { name: "c", strategy, models: [{ model: "p/a" }, { model: "p/b" }], config };
  const call = async (_body: unknown, model: string) => {
    called.push(model);
    return answer(`from ${model}`);
  };
  const response = await tryFusionDispatch({
    body,
    combo,
    cfg: config,
    config: resolveComboSetupConfig(combo, {}),
    strategy,
    handleSingleModel: call,
    handleSingleModelWithTimeout: call,
    log: {
      info() {},
      debug() {},
      error() {},
      warn: (_scope: string, message: string) => void warnings.push(message),
    },
  } as unknown as Parameters<typeof tryFusionDispatch>[0]);
  return { response, reads, warnings, called };
}

test("a combo that is not a fusion falls through without reading the conversation", async () => {
  for (const strategy of ["priority", "weighted", "round-robin", "auto"]) {
    const { response, reads, warnings } = await dispatch(strategy, {});
    assert.equal(response, null);
    assert.equal(reads, 0, `${strategy} read the messages ${reads} times`);
    assert.deepEqual(warnings, []);
  }
});

test("fusion settings on another strategy still warn once", async () => {
  for (const config of [{ judgeModel: "p/judge" }, { fusionTuning: { minPanel: 2 } }]) {
    const { response, reads, warnings } = await dispatch("priority", config);
    assert.equal(response, null);
    assert.equal(reads, 0);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /#6455/);
  }
});

test("a fusion combo still asks its panel and the judge", async () => {
  const { response, reads, called } = await dispatch("fusion", { judgeModel: "p/judge" });
  assert.equal(response?.status, 200);
  assert.ok(reads > 0);
  assert.deepEqual([...called].sort(), ["p/a", "p/b", "p/judge"]);
});
