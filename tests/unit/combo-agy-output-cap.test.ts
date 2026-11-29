import { resetDbInstance } from "../../src/lib/db/core.ts";
import { resolveTransportOutputCaps } from "../../open-sse/services/combo/transportOutputCap.ts";
import assert from "node:assert/strict";
import test from "node:test";
import {
  filterTargetsByRequestCompatibility,
  describeCapabilityFilterExhaustion,
} from "../../open-sse/services/combo/comboStructure.ts";

test.after(() => resetDbInstance());

const log = { info() {}, warn() {}, error() {}, debug() {} };
const target = {
  modelStr: "antigravity/gemini-4-neon-medium",
  provider: "antigravity",
  providerId: null,
  connectionId: "acp",
  executionKey: "neon",
  stepId: "neon",
  weight: 1,
  label: null,
  requestedOutputCapEnforcement: "unenforced" as const,
};
test("ACP accepts an unenforced 128000 request cap without raising model capacity", () => {
  assert.equal(
    filterTargetsByRequestCompatibility([target], { max_tokens: 128000 }, log).length,
    1
  );
});

const acp = { id: "acp", isActive: true, providerSpecificData: { transport: "agy-acp" } };
const unpinned = { ...target, connectionId: null, requestedOutputCapEnforcement: undefined };
const keep = (targets: (typeof unpinned)[]) =>
  filterTargetsByRequestCompatibility(targets, { max_tokens: 128000 }, log);
test("ordinary transport retains the hard output limit", () => {
  assert.equal(keep([unpinned]).length, 0);
});
test("mixed transport pool scopes the retained candidate to ACP only", async () => {
  const scoped = await resolveTransportOutputCaps([unpinned], async () => [
    acp,
    { id: "oauth", isActive: true },
  ]);
  const kept = filterTargetsByRequestCompatibility(scoped, { max_tokens: 128000 }, log);
  assert.equal(kept.length, 1);
  assert.equal(kept[0].connectionId, "acp");
  assert.deepEqual(kept[0].allowedConnectionIds, ["acp"]);
});
test("ordinary pinned or allowlisted targets cannot borrow another ACP contract", async () => {
  for (const restriction of [{ connectionId: "oauth" }, { allowedConnectionIds: ["oauth"] }]) {
    const scoped = await resolveTransportOutputCaps([{ ...unpinned, ...restriction }], async () => [
      acp,
    ]);
    assert.equal(
      filterTargetsByRequestCompatibility(scoped, { max_tokens: 128000 }, log).length,
      0
    );
  }
});
test("disabled, terminal and model-excluded ACP accounts do not qualify", async () => {
  for (const connection of [
    { ...acp, isActive: false },
    { ...acp, testStatus: "banned" },
    { ...acp, providerSpecificData: { transport: "agy-acp", excludedModels: ["gemini-4-neon-*"] } },
  ]) {
    const scoped = await resolveTransportOutputCaps([unpinned], async () => [connection]);
    assert.equal(
      filterTargetsByRequestCompatibility(scoped, { max_tokens: 128000 }, log).length,
      0
    );
  }
});
test("ACP output contract preserves context rejection", async () => {
  const scoped = await resolveTransportOutputCaps([unpinned], async () => [acp]);
  const diagnosis = describeCapabilityFilterExhaustion(scoped, { max_tokens: 2000000 });
  assert.ok(JSON.stringify(diagnosis).includes("context_window"));
});

test("priority dispatch preserves Neon and passes an ACP-only connection restriction", async () => {
  const { createProviderConnection } = await import("../../src/lib/db/providers.ts");
  const { handleComboChat } = await import("../../open-sse/services/combo.ts");
  const connection = await createProviderConnection({
    provider: "antigravity",
    name: "ACP regression",
    isActive: true,
    providerSpecificData: { transport: "agy-acp" },
  });
  const seen: unknown[] = [];
  await handleComboChat({
    body: { messages: [{ role: "user", content: "test" }], max_tokens: 128000 },
    combo: { name: "neon-output-cap-regression", strategy: "priority", models: [target.modelStr] },
    handleSingleModel: async (_body, _model, runtime) => {
      seen.push(runtime);
      return new Response("ok");
    },
    isModelAvailable: async () => true,
    log,
  });
  assert.equal(seen.length, 1);
  assert.ok(JSON.stringify(seen[0]).includes(String(connection.id)));
});

test("multiple ACP accounts stay isolated and repeated resolution is idempotent", async () => {
  const load = async () => [acp, { ...acp, id: "acp2" }];
  const once = await resolveTransportOutputCaps([unpinned], load);
  const pinned = once.filter((t) => t.requestedOutputCapEnforcement === "unenforced");
  assert.deepEqual(
    pinned.map((t) => t.allowedConnectionIds),
    [["acp"], ["acp2"]]
  );
  assert.deepEqual(await resolveTransportOutputCaps(pinned, load), pinned);
});
test("ordinary-size caps do not expand or change connection routing", async () => {
  const [resolved] = await resolveTransportOutputCaps([unpinned], async () => [acp], {
    max_tokens: 1024,
  });
  assert.equal(resolved.connectionId, null);
  assert.equal(resolved.executionKey, unpinned.executionKey);
  assert.equal(resolved.requestedOutputCapEnforcement, undefined);
});

test("round-robin dispatch also scopes oversize output requests to ACP", async () => {
  const { handleComboChat } = await import("../../open-sse/services/combo.ts");
  const attempts: unknown[] = [];
  await handleComboChat({
    body: { messages: [{ role: "user", content: "test rr" }], max_tokens: 128000 },
    combo: { name: "neon-output-cap-rr", strategy: "round-robin", models: [target.modelStr] },
    handleSingleModel: async (_body, _model, runtime) => {
      attempts.push(runtime);
      return new Response("ok");
    },
    isModelAvailable: async () => true,
    log,
  });
  assert.equal(attempts.length, 1);
  assert.ok(JSON.stringify(attempts[0]).includes("allowedConnectionIds"));
});

test("direct repeated expansion preserves the complete pool and distinct account restrictions", async () => {
  for (const connections of [[acp], [acp, { ...acp, id: "acp2" }]]) {
    const load = async () => connections;
    const body = { max_tokens: 128000 };
    const once = await resolveTransportOutputCaps([unpinned], load, body);
    assert.equal(once.length, connections.length + 1);
    assert.deepEqual(await resolveTransportOutputCaps(once, load, body), once);
  }
});

test("deduplication preserves different declared keys and connection restrictions in order", async () => {
  const inputs = [
    { ...unpinned, executionKey: "first", allowedConnectionIds: ["acp"] },
    { ...unpinned, executionKey: "second", allowedConnectionIds: ["acp2"] },
    { ...unpinned, executionKey: "first", allowedConnectionIds: ["oauth"] },
  ];
  const load = async () => [acp, { ...acp, id: "acp2" }];
  const body = { max_tokens: 128000 };
  const once = await resolveTransportOutputCaps(inputs, load, body);
  assert.deepEqual(
    once.map((t) => [t.executionKey, t.allowedConnectionIds]),
    [
      ["first|output-cap|acp", ["acp"]],
      ["first", ["acp"]],
      ["second|output-cap|acp2", ["acp2"]],
      ["second", ["acp2"]],
      ["first", ["oauth"]],
    ]
  );
  assert.deepEqual(await resolveTransportOutputCaps(once, load, body), once);
});
