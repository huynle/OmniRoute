import assert from "node:assert/strict";
import test from "node:test";

import { AgyAcpBridgeError } from "../../../open-sse/services/antigravityAgyAcpSupervisor.ts";

const { buildAgyAcpPromptContent, validateAgyAcpChatRequest } =
  await import("../../../open-sse/services/antigravityAgyAcpRequest.ts");

function expectUnsupported(body: Record<string, unknown>, parameter: string): void {
  assert.throws(
    () => validateAgyAcpChatRequest(body),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.status, 422);
      assert.equal(error.code, "agy_acp_unsupported_parameter");
      assert.match(error.message, new RegExp(`\\b${parameter}\\b`));
      return true;
    }
  );
}

test("accepts omitted controls and harmless OpenAI defaults", () => {
  const result = validateAgyAcpChatRequest({
    messages: [{ role: "user", content: "hello" }],
    n: 1,
    temperature: 1,
    top_p: 1,
    presence_penalty: 0,
    frequency_penalty: 0,
    logprobs: false,
    top_logprobs: 0,
    response_format: { type: "text" },
  });

  assert.equal(result.parallelToolCalls, true);
  assert.equal(result.systemPromptAppend, null);
});

test("preserves an explicit false parallel-tool preference", () => {
  const result = validateAgyAcpChatRequest({
    messages: [{ role: "user", content: "hello" }],
    parallel_tool_calls: false,
  });

  assert.equal(result.parallelToolCalls, false);
});

test("joins system and developer text as an append-only ACP system prompt", () => {
  const result = validateAgyAcpChatRequest({
    messages: [
      { role: "system", content: "Follow policy A." },
      {
        role: "developer",
        content: [
          { type: "text", text: "Use concise output." },
          { type: "text", text: "Cite sources." },
        ],
      },
      { role: "user", content: "hello" },
    ],
  });

  assert.equal(result.systemPromptAppend, "Follow policy A.\n\nUse concise output.\nCite sources.");
});

test("rejects non-text system content instead of silently dropping it", () => {
  expectUnsupported(
    {
      messages: [
        {
          role: "system",
          content: [
            { type: "text", text: "Use vision." },
            {
              type: "image_url",
              image_url: { url: "data:image/png;base64,AA==" },
            },
          ],
        },
      ],
    },
    "system_message"
  );
});

test("rejects multiple completion choices", () => {
  expectUnsupported({ messages: [], n: 2 }, "n");
});

test("rejects non-default exact sampling controls", () => {
  for (const [parameter, value] of [
    ["temperature", 0.2],
    ["top_p", 0.9],
    ["presence_penalty", 0.1],
    ["frequency_penalty", -0.1],
  ] as const) {
    expectUnsupported({ messages: [], [parameter]: value }, parameter);
  }
});

test("rejects seed and log probabilities", () => {
  expectUnsupported({ messages: [], seed: 42 }, "seed");
  expectUnsupported({ messages: [], logprobs: true }, "logprobs");
  expectUnsupported({ messages: [], top_logprobs: 2 }, "top_logprobs");
});

test("accepts token caps as unenforced upper bounds and reports them as ignored", () => {
  // Anthropic clients always send max_tokens; agy has no output-cap control.
  assert.deepEqual(validateAgyAcpChatRequest({ messages: [], max_tokens: 100 }).ignoredParameters, [
    "max_tokens",
  ]);
  assert.deepEqual(
    validateAgyAcpChatRequest({ messages: [], max_completion_tokens: 100 }).ignoredParameters,
    ["max_completion_tokens"]
  );
  assert.deepEqual(validateAgyAcpChatRequest({ messages: [] }).ignoredParameters, []);
});

test("rejects audio input or output semantics", () => {
  expectUnsupported({ messages: [], modalities: ["text", "audio"] }, "modalities");
  expectUnsupported({ messages: [], audio: { voice: "alloy", format: "wav" } }, "audio");
});

test("rejects structured response formats", () => {
  expectUnsupported({ messages: [], response_format: { type: "json_object" } }, "response_format");
  expectUnsupported(
    {
      messages: [],
      response_format: {
        type: "json_schema",
        json_schema: { name: "answer", schema: { type: "object" } },
      },
    },
    "response_format"
  );
});

test("converts ordered OpenAI text and data-url images to ACP prompt content", () => {
  const content = buildAgyAcpPromptContent([
    { type: "text", text: "Describe this image." },
    {
      type: "image_url",
      image_url: {
        url: "data:image/png;base64,iVBORw0KGgo=",
        detail: "high",
      },
    },
    { type: "text", text: "Be concise." },
  ]);

  assert.deepEqual(content, [
    { type: "text", text: "Describe this image." },
    { type: "image", mimeType: "image/png", data: "iVBORw0KGgo=" },
    { type: "text", text: "Be concise." },
  ]);
});

test("converts a plain OpenAI message string to one ACP text block", () => {
  assert.deepEqual(buildAgyAcpPromptContent("hello"), [{ type: "text", text: "hello" }]);
});

test("rejects remote image URLs until a guarded image fetch path exists", () => {
  assert.throws(
    () =>
      buildAgyAcpPromptContent([
        {
          type: "image_url",
          image_url: { url: "https://example.com/private.png" },
        },
      ]),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.status, 422);
      assert.equal(error.code, "agy_acp_remote_image_unsupported");
      return true;
    }
  );
});

test("rejects malformed image data URLs", () => {
  for (const url of [
    "data:image/png,not-base64",
    "data:text/plain;base64,SGVsbG8=",
    "data:image/png;base64,not base64!",
  ]) {
    assert.throws(
      () => buildAgyAcpPromptContent([{ type: "image_url", image_url: { url } }]),
      (error: unknown) => {
        assert.ok(error instanceof AgyAcpBridgeError);
        assert.equal(error.code, "agy_acp_invalid_image");
        return true;
      }
    );
  }
});

test("rejects unsupported user content blocks instead of dropping them", () => {
  assert.throws(
    () =>
      buildAgyAcpPromptContent([
        { type: "input_audio", input_audio: { data: "AA==", format: "wav" } },
      ]),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.status, 422);
      assert.equal(error.code, "agy_acp_unsupported_content");
      return true;
    }
  );
});

test("rejects tool choices that agy cannot enforce", () => {
  expectUnsupported({ messages: [], tool_choice: "required" }, "tool_choice");
  expectUnsupported(
    { messages: [], tool_choice: { type: "function", function: { name: "get_weather" } } },
    "tool_choice"
  );
});

test("accepts auto and none tool choices", () => {
  assert.equal(validateAgyAcpChatRequest({ messages: [], tool_choice: "auto" }).toolChoice, "auto");
  assert.equal(validateAgyAcpChatRequest({ messages: [], tool_choice: "none" }).toolChoice, "none");
  assert.equal(validateAgyAcpChatRequest({ messages: [] }).toolChoice, "auto");
});

const { planAgyAcpTurn, renderAgyAcpToolContinuationTranscript, renderAgyAcpTranscript } =
  await import("../../../open-sse/services/antigravityAgyAcpRequest.ts");

test("plans a new user turn from the trailing user message", () => {
  const plan = planAgyAcpTurn([
    { role: "system", content: "policy" },
    { role: "user", content: "first" },
    { role: "assistant", content: "reply" },
    { role: "user", content: [{ type: "text", text: "second" }] },
  ]);
  assert.equal(plan.kind, "user");
  assert.deepEqual(plan.kind === "user" && plan.content, [{ type: "text", text: "second" }]);
  assert.equal(plan.history.length, 2);
  assert.equal(plan.inputCount, 2);
});

test("plans a tool-result continuation from trailing tool messages", () => {
  const plan = planAgyAcpTurn([
    { role: "user", content: "weather and calendar?" },
    {
      role: "assistant",
      content: null,
      tool_calls: [
        { id: "call_1", type: "function", function: { name: "a", arguments: "{}" } },
        { id: "call_2", type: "function", function: { name: "b", arguments: "{}" } },
      ],
    },
    { role: "tool", tool_call_id: "call_2", content: "B" },
    { role: "tool", tool_call_id: "call_1", content: [{ type: "text", text: "A" }] },
  ]);
  assert.deepEqual(plan, {
    kind: "tool_results",
    results: [
      { toolCallId: "call_2", content: "B" },
      { toolCallId: "call_1", content: "A" },
    ],
    inputCount: 1,
    inputFingerprint: plan.inputFingerprint,
  });
});

test("fingerprints only caller-authored input so re-serialized assistant text does not diverge", () => {
  const a = planAgyAcpTurn([
    { role: "user", content: "first" },
    { role: "assistant", content: "reply" },
    { role: "user", content: "second" },
  ]);
  const b = planAgyAcpTurn([
    { role: "user", content: "first" },
    { role: "assistant", content: "Reply (reformatted by client)" },
    { role: "user", content: "second" },
  ]);
  const edited = planAgyAcpTurn([
    { role: "user", content: "FIRST (edited)" },
    { role: "assistant", content: "reply" },
    { role: "user", content: "second" },
  ]);
  assert.equal(a.historyFingerprint, b.historyFingerprint);
  assert.notEqual(a.historyFingerprint, edited.historyFingerprint);
});

test("rejects a conversation that does not end in user input or tool results", () => {
  assert.throws(
    () =>
      planAgyAcpTurn([
        { role: "user", content: "x" },
        { role: "assistant", content: "y" },
      ]),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError && error.code === "agy_acp_invalid_conversation"
  );
});

test("renders prior history as a labelled transcript for seeding a fresh session", () => {
  const text = renderAgyAcpTranscript([
    { role: "user", content: "first" },
    {
      role: "assistant",
      content: "calling",
      tool_calls: [{ id: "c1", type: "function", function: { name: "a", arguments: '{"x":1}' } }],
    },
    { role: "tool", tool_call_id: "c1", content: "result" },
    { role: "assistant", content: "done" },
  ]);
  assert.match(text, /User:\nfirst/);
  assert.match(text, /Assistant:\ncalling/);
  assert.match(text, /a\(\{"x":1\}\)/);
  assert.match(text, /Tool result \(c1\):\nresult/);
  assert.match(text, /Assistant:\ndone/);
});

const { resolveAgyAcpModel } =
  await import("../../../open-sse/services/antigravityAgyAcpRequest.ts");

const catalog = [
  { modelId: "gemini-4-neon-high" },
  { modelId: "gemini-4-neon-low" },
  { modelId: "gemini-4-argon-medium" },
  { modelId: "gemini-4-argon-high" },
  { modelId: "gemini-4-hydrogen-high" },
  { modelId: "gemini-4-hydrogen-low" },
  { modelId: "claude-sonnet-5-5" },
];

const resolve = (model: string, effort: string | null) =>
  resolveAgyAcpModel(model, effort, catalog);

test("resolves exact agy model ids, ignoring a provider prefix and case", () => {
  assert.deepEqual(resolve("gemini-4-neon-high", null), {
    modelId: "gemini-4-neon-high",
    effortIgnored: false,
  });
  assert.equal(resolve("antigravity/Gemini-4-Neon-Low", null).modelId, "gemini-4-neon-low");
  assert.equal(resolve("claude-sonnet-5-5", null).modelId, "claude-sonnet-5-5");
});

test("maps reasoning_effort onto the tier-suffixed agy variant", () => {
  assert.deepEqual(resolve("gemini-4-neon", "low"), {
    modelId: "gemini-4-neon-low",
    effortIgnored: false,
  });
  assert.equal(resolve("gemini-4-argon", "high").modelId, "gemini-4-argon-high");
  assert.deepEqual(resolve("gemini-4-neon-high", "high"), {
    modelId: "gemini-4-neon-high",
    effortIgnored: false,
  });
});

test("uses OmniRoute's documented default tier for a bare model id", () => {
  assert.equal(resolve("gemini-4-argon", null).modelId, "gemini-4-argon-medium");
  assert.equal(resolve("gemini-4-hydrogen", null).modelId, "gemini-4-hydrogen-high");
});

// Prod 2026-12-15: Anthropic clients send output_config.effort "medium" to a combo pinned to
// gemini-4-neon-high; the tier in the model id wins and the effort is disclosed as ignored.
test("a tier-suffixed model id wins over a different reasoning_effort", () => {
  assert.deepEqual(resolve("antigravity/gemini-4-neon-high", "medium"), {
    modelId: "gemini-4-neon-high",
    effortIgnored: true,
  });
  assert.deepEqual(resolve("gemini-4-neon-high", "low"), {
    modelId: "gemini-4-neon-high",
    effortIgnored: true,
  });
  assert.deepEqual(resolve("claude-sonnet-5-5", "high"), {
    modelId: "claude-sonnet-5-5",
    effortIgnored: true,
  });
});

test("an effort without its own variant clamps to the nearest available tier", () => {
  // neon has low and high: medium sits between them, so the higher tier serves it.
  assert.deepEqual(resolve("gemini-4-neon", "medium"), {
    modelId: "gemini-4-neon-high",
    effortIgnored: true,
  });
  for (const effort of ["none", "minimal"]) {
    assert.deepEqual(resolve("gemini-4-neon", effort), {
      modelId: "gemini-4-neon-low",
      effortIgnored: true,
    });
  }
  for (const effort of ["xhigh", "max"]) {
    assert.deepEqual(resolve("gemini-4-argon", effort), {
      modelId: "gemini-4-argon-high",
      effortIgnored: true,
    });
  }
});

test("an unknown effort is ignored and the default tier serves", () => {
  assert.deepEqual(resolve("gemini-4-argon", "turbo"), {
    modelId: "gemini-4-argon-medium",
    effortIgnored: true,
  });
  assert.deepEqual(resolve("gemini-4-neon-high", "turbo"), {
    modelId: "gemini-4-neon-high",
    effortIgnored: true,
  });
});

test("rejects models agy does not serve, with or without effort", () => {
  for (const effort of [null, "high", "none"]) {
    assert.throws(
      () => resolve("gpt-9", effort),
      (error: unknown) =>
        error instanceof AgyAcpBridgeError && error.code === "agy_acp_model_unavailable"
    );
  }
});

test("exposes reasoning_effort from the validated request", () => {
  assert.equal(
    validateAgyAcpChatRequest({ messages: [], reasoning_effort: "high" }).reasoningEffort,
    "high"
  );
  assert.equal(validateAgyAcpChatRequest({ messages: [] }).reasoningEffort, null);
});

test("renderAgyAcpToolContinuationTranscript formats a conversation ending in tool results for fresh-session recovery", () => {
  const rendered = renderAgyAcpToolContinuationTranscript([
    { role: "system", content: "ignored system prompt" },
    { role: "user", content: "Check Austin weather and calendar." },
    {
      role: "assistant",
      content: "Let me check.",
      tool_calls: [
        {
          id: "call_1",
          type: "function",
          function: { name: "get_weather", arguments: '{"city":"Austin"}' },
        },
        {
          id: "call_2",
          type: "function",
          function: { name: "get_calendar", arguments: '{"date":"2026-11-28"}' },
        },
      ],
    },
    { role: "tool", tool_call_id: "call_1", content: "sunny" },
    { role: "tool", tool_call_id: "call_2", content: "no meetings" },
  ]);
  assert.ok(!rendered.includes("ignored system prompt"), "system prompt is delivered separately");
  assert.match(rendered, /User:\nCheck Austin weather and calendar\./);
  assert.match(rendered, /get_weather\(\{"city":"Austin"\}\) \[id=call_1\]/);
  assert.match(rendered, /get_calendar\(\{"date":"2026-11-28"\}\) \[id=call_2\]/);
  assert.match(rendered, /Tool result \(call_1\):\nsunny/);
  assert.match(rendered, /Tool result \(call_2\):\nno meetings/);
  assert.match(rendered, /Continue from these tool results/i);
  assert.match(rendered, /Do not re-run/i);
});
