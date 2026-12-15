// v3.8.55 resolves a Claude `thinking: {type: "adaptive"}` (OpenAI `reasoning_effort: "auto"`)
// into low/medium/high from request-shape signals on OpenAI-format dispatch (#13448). agy ACP
// connections dispatch as OpenAI, but agy serves each thought tier as its own model id
// (gemini-4-neon-medium), so a gateway-guessed tier contradicted the requested id and every
// adaptive Claude Code/OpenCode turn failed with 422 agy_acp_unsupported_parameter.
// Automatic effort on agy ACP means "use the tier the model id names".
import assert from "node:assert/strict";
import test from "node:test";

import { FORMATS } from "../../open-sse/translator/formats.ts";

const { wireAdaptiveEffort } =
  await import("../../open-sse/handlers/chatCore/adaptiveEffortWiring.ts");
const { validateAgyAcpChatRequest, resolveAgyAcpModel } =
  await import("../../open-sse/services/antigravityAgyAcpRequest.ts");

const trivialTurn = [{ role: "user", content: "hi" }];

test("agy ACP keeps the literal automatic effort instead of guessing a tier", () => {
  const body = { model: "gemini-4-neon-high", messages: trivialTurn, reasoning_effort: "auto" };
  const wired = wireAdaptiveEffort(body, {
    rawBody: { messages: trivialTurn },
    targetFormat: FORMATS.OPENAI,
    provider: "antigravity",
    model: "gemini-4-neon-high",
    agyAcpTransport: true,
  });
  assert.equal(wired.reasoning_effort, "auto");
});

test("other OpenAI-format targets still resolve automatic effort to a band", () => {
  const body = { model: "gpt-x", messages: trivialTurn, reasoning_effort: "auto" };
  const wired = wireAdaptiveEffort(body, {
    rawBody: { messages: trivialTurn },
    targetFormat: FORMATS.OPENAI,
    provider: "openai",
    model: "gpt-x",
  });
  assert.equal(wired.reasoning_effort, "low");
});

test("the agy ACP request treats automatic effort as no explicit effort", () => {
  const validated = validateAgyAcpChatRequest({
    messages: trivialTurn,
    reasoning_effort: "auto",
  });
  assert.equal(validated.reasoningEffort, null);
  const catalog = [{ modelId: "gemini-4-neon-medium" }, { modelId: "gemini-4-neon-high" }];
  assert.deepEqual(resolveAgyAcpModel("gemini-4-neon-high", validated.reasoningEffort, catalog), {
    modelId: "gemini-4-neon-high",
    effortIgnored: false,
  });
});
