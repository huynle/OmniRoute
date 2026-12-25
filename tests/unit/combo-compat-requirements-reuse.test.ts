import test from "node:test";
import assert from "node:assert/strict";

const {
  computeCompatRejectedTargets,
  deriveRequestCompatibilityRequirements,
  resolveTargetRequestCompatibility,
} = await import("../../open-sse/services/combo/comboStructure.ts");

type Targets = Parameters<typeof computeCompatRejectedTargets>[0];
const target = (modelStr: string) =>
  ({
    kind: "model",
    stepId: modelStr,
    executionKey: modelStr,
    modelStr,
    provider: modelStr.split("/")[0],
    providerId: null,
    connectionId: null,
    weight: 1,
    label: null,
  }) as unknown as Targets[number];
const TARGETS = ["claude/claude-opus-5-6", "openai/gpt-3.5-turbo", "nobody/unknown-model"].map(
  target
);
const log = { info() {}, warn() {}, debug() {}, error() {} };
const image = {
  type: "image",
  source: { type: "base64", media_type: "image/png", data: "iVBORw0KGgo=" },
};

const BODIES: Record<string, Record<string, unknown>> = {
  text: { messages: [{ role: "user", content: "hello" }], max_tokens: 100 },
  tools: {
    messages: [{ role: "user", content: "hello" }],
    tools: [{ name: "read", input_schema: { type: "object" } }],
  },
  image: { messages: [{ role: "user", content: [image, { type: "text", text: "what is it" }] }] },
  "too long for a small window": {
    messages: [{ role: "user", content: "word ".repeat(60_000) }],
    max_tokens: 4096,
  },
};

for (const [name, body] of Object.entries(BODIES)) {
  test(`the filter hands on the requirements it derived: ${name}`, () => {
    const compat = resolveTargetRequestCompatibility(TARGETS, body, log);
    assert.deepEqual(compat.requirements, deriveRequestCompatibilityRequirements(body));
    assert.deepEqual(
      computeCompatRejectedTargets(TARGETS, compat.targets, body, compat.requirements),
      computeCompatRejectedTargets(TARGETS, compat.targets, body)
    );
  });
}

test("passed requirements replace the scan of the body", () => {
  const requirements = deriveRequestCompatibilityRequirements(BODIES.image);
  const unreadable = new Proxy(
    {},
    {
      get() {
        throw new Error("the body was read again");
      },
    }
  );
  assert.deepEqual(
    computeCompatRejectedTargets(TARGETS, [], unreadable, requirements),
    computeCompatRejectedTargets(TARGETS, [], BODIES.image)
  );
});

test("without targets there are no requirements, and nothing is rejected", () => {
  const compat = resolveTargetRequestCompatibility([], BODIES.text, log);
  assert.equal(compat.requirements, undefined);
  assert.deepEqual(computeCompatRejectedTargets([], compat.targets, BODIES.text, undefined), []);
});
