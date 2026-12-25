import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const TEST_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-estimate-skip-"));
const ORIGINAL_DATA_DIR = process.env.DATA_DIR;
process.env.DATA_DIR = TEST_DATA_DIR;
delete process.env.OMNIROUTE_SKIP_UNREAD_ESTIMATE;

const { estimateMessagesForCompression } =
  await import("../../open-sse/handlers/chatCore/contextEstimation.ts");
const { estimateTokens } = await import("../../open-sse/services/contextManager.ts");
const { selectCompressionPlan } =
  await import("../../open-sse/services/compression/strategySelector.ts");
const { createDisabledCompressionConfig, resolveKeyCompressionPlan } =
  await import("../../open-sse/handlers/chatCore/compressionSettings.ts");
const core = await import("../../src/lib/db/core.ts");

test.after(() => {
  core.resetDbInstance();
  if (ORIGINAL_DATA_DIR === undefined) delete process.env.DATA_DIR;
  else process.env.DATA_DIR = ORIGINAL_DATA_DIR;
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

const messages = [{ role: "user", content: "count me ".repeat(500) }];

test("counts whenever compression is on or the model is excluded from it", () => {
  const expected = estimateTokens(messages);
  for (const [enabled, excluded] of [
    [true, false],
    [true, true],
    [false, true],
  ]) {
    assert.equal(estimateMessagesForCompression(messages, { enabled, excluded }), expected);
  }
});

test("does not read the messages when compression is off", () => {
  const unreadable = new Proxy([], {
    get() {
      throw new Error("the messages were read");
    },
    ownKeys() {
      throw new Error("the messages were read");
    },
  });
  const off = { enabled: false, excluded: false };
  assert.equal(estimateMessagesForCompression(unreadable, off), null);
});

test("with compression off no header, combo, key or auto trigger makes the estimate matter", () => {
  const config = {
    ...createDisabledCompressionConfig(),
    autoTriggerTokens: 1,
    comboOverrides: { team: "stacked" as const },
    activeComboId: "named",
    contextBudget: { mode: "floor" as const },
  } as unknown as Parameters<typeof selectCompressionPlan>[0];
  const named = { named: [{ engine: "rtk" as const }] };
  for (const header of [null, "stacked", "engine:rtk", "allow-lossy", "off"]) {
    assert.equal(resolveKeyCompressionPlan(config, ["rtk"], header), null);
    for (const comboId of [null, "team"]) {
      const plan = (tokens: number) =>
        selectCompressionPlan(config, comboId, tokens, { messages }, {}, named, header);
      assert.equal(plan(0).mode, "off");
      assert.deepEqual(plan(0), plan(10_000_000));
    }
  }
});
