import assert from "node:assert/strict";
import test from "node:test";

import { handleComboChat } from "../../open-sse/services/combo.ts";
import {
  clearToolContinuationOwnersForTests,
  recordToolContinuationOutcome,
} from "../../open-sse/services/combo/toolContinuationOwner.ts";
import { resetDbInstance } from "../../src/lib/db/core.ts";
import { createProviderConnection } from "../../src/lib/db/providers.ts";

const log = { debug() {}, error() {}, info() {}, warn() {} };
const scope = { ownerId: "key-live-opencode", conversationId: "conv-live-opencode" };
const tools = [
  {
    name: "lookup_code",
    description: "Mandatory lookup for the requested code",
    input_schema: {
      type: "object",
      properties: { key: { type: "string" } },
      required: ["key"],
      additionalProperties: false,
    },
  },
];
const firstBody = {
  model: "team-coding",
  max_tokens: 128000,
  messages: [
    {
      role: "user",
      content:
        "You must call lookup_code with key fresh-neon before answering. After its result reply exactly FRESH_MESSAGES_OK.",
    },
  ],
  tools,
};
const toolCallId = "call_852b6e761a2f44c6867bb7c79a6a5edd";
const secondBody = {
  model: "team-coding",
  max_tokens: 128000,
  messages: [
    ...firstBody.messages,
    {
      role: "assistant",
      content: [
        {
          type: "tool_use",
          id: toolCallId,
          name: "lookup_code",
          input: { key: "fresh-neon" },
        },
      ],
    },
    {
      role: "user",
      content: [{ type: "tool_result", tool_use_id: toolCallId, content: "code-verified" }],
    },
  ],
  tools,
};

function toolUseResponse(): Response {
  return Response.json({
    id: "chatcmpl-cx-tool",
    type: "message",
    role: "assistant",
    model: "gpt-5.6-sol",
    content: [
      {
        type: "tool_use",
        id: toolCallId,
        name: "lookup_code",
        input: { key: "fresh-neon" },
      },
    ],
    stop_reason: "tool_use",
    stop_sequence: null,
    usage: { input_tokens: 77, output_tokens: 20 },
  });
}

function finalResponse(): Response {
  return Response.json({
    id: "chatcmpl-cx-final",
    type: "message",
    role: "assistant",
    model: "gpt-5.6-sol",
    content: [{ type: "text", text: "FRESH_MESSAGES_OK" }],
    stop_reason: "end_turn",
    stop_sequence: null,
    usage: { input_tokens: 111, output_tokens: 8 },
  });
}

test.beforeEach(clearToolContinuationOwnersForTests);

test("Anthropic tool results resume the exact combo target and connection that emitted the tool use", async () => {
  const agyConnection = await createProviderConnection({
    provider: "antigravity",
    name: "Neon ACP owner-affinity regression",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  });
  const cxConnection = await createProviderConnection({
    provider: "codex",
    name: "CX owner-affinity regression",
    isActive: true,
    testStatus: "active",
  });
  const combo = {
    name: "team-coding",
    strategy: "priority",
    config: { maxRetries: 0, retryDelayMs: 0 },
    models: [
      {
        id: "neon",
        kind: "model",
        model: "antigravity/gemini-4-neon-medium",
        providerId: "antigravity",
        connectionId: agyConnection.id,
        weight: 0,
      },
      {
        id: "cx",
        kind: "model",
        model: "cx/gpt-5.6-sol-medium",
        providerId: "codex",
        weight: 0,
      },
    ],
  };
  const attempts: Array<{ leg: number; model: string; connectionId: string | null }> = [];
  let leg = 1;
  const dispatch = async (
    _body: Record<string, unknown>,
    model: string,
    target?: { connectionId?: string | null }
  ) => {
    attempts.push({ leg, model, connectionId: target?.connectionId ?? null });
    if (model.startsWith("antigravity/")) {
      return Response.json(
        {
          error: {
            message:
              leg === 1
                ? "Antigravity ACP request failed"
                : "Antigravity ACP tool continuation was lost",
            type: "agy_acp_error",
            code: leg === 1 ? "agy_acp_turn_failed" : "agy_acp_continuation_lost",
          },
        },
        { status: leg === 1 ? 424 : 409 }
      );
    }
    const response = leg === 1 ? toolUseResponse() : finalResponse();
    response.headers.set("X-OmniRoute-Selected-Connection-Id", cxConnection.id);
    return response;
  };
  const options = {
    combo,
    handleSingleModel: dispatch,
    // The first leg mirrors the live fallback outcome without mutating resilience state:
    // Neon is unavailable before dispatch, so CX owns the emitted tool call. On the
    // continuation both candidates are healthy, which exposes the missing owner pin.
    isModelAvailable: async (model: string) => leg !== 1 || !model.startsWith("antigravity/"),
    log,
    sourceFormat: "claude",
    endpointPath: "/v1/messages",
    continuationScope: scope,
  };

  const first = await handleComboChat({ ...options, body: structuredClone(firstBody) } as never);
  assert.equal(first.status, 200);
  assert.equal((await first.json()).stop_reason, "tool_use");

  leg = 2;
  const second = await handleComboChat({ ...options, body: structuredClone(secondBody) } as never);
  assert.equal(second.status, 200);
  assert.equal((await second.json()).content[0].text, "FRESH_MESSAGES_OK");
  assert.deepEqual(
    attempts.filter((attempt) => attempt.leg === 2),
    [{ leg: 2, model: "cx/gpt-5.6-sol-medium", connectionId: cxConnection.id }],
    "the continuation must not be replayed through Neon before returning to CX"
  );
});

test("required and named tool choices filter an ACP-pinned target before dispatch", async () => {
  const agyConnection = await createProviderConnection({
    provider: "antigravity",
    name: "Neon ACP forced-tool regression",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  });
  const cxConnection = await createProviderConnection({
    provider: "codex",
    name: "CX forced-tool fallback",
    isActive: true,
    testStatus: "active",
  });
  const attempts: string[] = [];
  for (const toolChoice of [
    { type: "any" },
    { type: "tool", name: "lookup_code" },
    "required",
    { type: "function", function: { name: "lookup_code" } },
  ]) {
    attempts.length = 0;
    const response = await handleComboChat({
      body: {
        ...structuredClone(firstBody),
        max_tokens: 1024,
        tool_choice: toolChoice,
      },
      combo: {
        name: "team-coding-forced-tool",
        strategy: "priority",
        config: { maxRetries: 0, retryDelayMs: 0 },
        models: [
          {
            kind: "model",
            model: "antigravity/gemini-4-neon-medium",
            providerId: "antigravity",
            connectionId: agyConnection.id,
          },
          {
            kind: "model",
            model: "cx/gpt-5.6-sol-medium",
            providerId: "codex",
            connectionId: cxConnection.id,
          },
        ],
      },
      handleSingleModel: async (_body, model) => {
        attempts.push(model);
        return toolUseResponse();
      },
      isModelAvailable: async () => true,
      log,
      sourceFormat: "claude",
      endpointPath: "/v1/messages",
    } as never);
    await response.text();

    assert.deepEqual(attempts, ["cx/gpt-5.6-sol-medium"], JSON.stringify(toolChoice));
  }
});

test("a continuation fails closed when its emitting target is no longer in the combo", async () => {
  const unrelatedConnection = await createProviderConnection({
    provider: "antigravity",
    name: "Unrelated continuation target",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  });
  const missingScope = {
    ownerId: "key-missing-owner",
    conversationId: "conv-missing-owner",
  };
  await recordToolContinuationOutcome({
    scope: missingScope,
    comboName: "team-coding-missing-owner",
    body: structuredClone(firstBody),
    response: toolUseResponse(),
    modelStr: "cx/gpt-5.6-sol-medium",
    provider: "codex",
    connectionId: "cx-removed",
  });
  let dispatched = false;

  const response = await handleComboChat({
    body: structuredClone(secondBody),
    combo: {
      name: "team-coding-missing-owner",
      strategy: "priority",
      models: [
        {
          kind: "model",
          model: "antigravity/gemini-4-neon-medium",
          providerId: "antigravity",
          connectionId: unrelatedConnection.id,
        },
      ],
    },
    handleSingleModel: async () => {
      dispatched = true;
      return finalResponse();
    },
    isModelAvailable: async () => true,
    log,
    sourceFormat: "claude",
    endpointPath: "/v1/messages",
    continuationScope: missingScope,
  } as never);

  assert.equal(response.status, 409);
  assert.equal(dispatched, false);
  assert.match(await response.text(), /cannot be replayed on another target/i);
});

test.after(() => resetDbInstance());
