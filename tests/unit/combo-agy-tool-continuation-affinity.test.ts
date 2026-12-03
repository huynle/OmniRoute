import assert from "node:assert/strict";
import test from "node:test";

import { handleComboChat } from "../../open-sse/services/combo.ts";
import {
  clearToolContinuationOwnersForTests,
  getToolContinuationOwner,
  recordToolContinuationOutcome,
} from "../../open-sse/services/combo/toolContinuationOwner.ts";
import { resetDbInstance } from "../../src/lib/db/core.ts";
import { createProviderConnection, updateProviderConnection } from "../../src/lib/db/providers.ts";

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

test("required tool choice filters ACP after resolving an unpinned connection pool", async () => {
  const agyConnection = await createProviderConnection({
    provider: "antigravity",
    name: "Unpinned ACP forced-tool account",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  });
  const directConnection = await createProviderConnection({
    provider: "antigravity",
    name: "Unpinned direct forced-tool account",
    isActive: true,
    testStatus: "active",
    providerSpecificData: {},
  });
  const attempts: Array<{ model: string; connectionId: string | null }> = [];
  const response = await handleComboChat({
    body: {
      ...structuredClone(firstBody),
      max_tokens: 1024,
      tool_choice: "required",
    },
    combo: {
      name: "team-coding-unpinned-forced-tool",
      strategy: "priority",
      config: { maxRetries: 0, retryDelayMs: 0 },
      models: [
        {
          kind: "model",
          model: "antigravity/gemini-4-neon-medium",
          providerId: "antigravity",
        },
      ],
    },
    handleSingleModel: async (_body, model, target) => {
      attempts.push({ model, connectionId: target?.connectionId ?? null });
      return toolUseResponse();
    },
    isModelAvailable: async () => true,
    log,
    sourceFormat: "claude",
    endpointPath: "/v1/messages",
    apiKeyAllowedConnections: [agyConnection.id, directConnection.id],
  } as never);
  await response.text();

  assert.deepEqual(attempts, [
    {
      model: "antigravity/gemini-4-neon-medium",
      connectionId: directConnection.id,
    },
  ]);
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

test("a tool-result request fails closed after ownership is lost on restart", async () => {
  const agy = await createProviderConnection({
    provider: "antigravity",
    name: "Restart Neon target",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  });
  const cx = await createProviderConnection({
    provider: "codex",
    name: "Restart CX target",
    isActive: true,
    testStatus: "active",
  });
  const restartScope = { ownerId: "key-restart", conversationId: "conv-restart" };
  await recordToolContinuationOutcome({
    scope: restartScope,
    comboName: "team-coding-restart",
    body: structuredClone(firstBody),
    response: toolUseResponse(),
    modelStr: "cx/gpt-5.6-sol-medium",
    provider: "codex",
    connectionId: cx.id,
  });
  clearToolContinuationOwnersForTests();
  const attempts: string[] = [];

  const response = await handleComboChat({
    body: structuredClone(secondBody),
    combo: {
      name: "team-coding-restart",
      strategy: "priority",
      models: [
        {
          kind: "model",
          model: "antigravity/gemini-4-neon-medium",
          providerId: "antigravity",
          connectionId: agy.id,
        },
        {
          kind: "model",
          model: "cx/gpt-5.6-sol-medium",
          providerId: "codex",
          connectionId: cx.id,
        },
      ],
    },
    handleSingleModel: async (_body, model) => {
      attempts.push(model);
      return finalResponse();
    },
    isModelAvailable: async () => true,
    log,
    sourceFormat: "claude",
    endpointPath: "/v1/messages",
    continuationScope: restartScope,
  } as never);

  assert.equal(response.status, 409);
  assert.deepEqual(attempts, []);
});

test("anonymous tool-result requests fail closed without a trusted owner namespace", async () => {
  let dispatched = false;
  const response = await handleComboChat({
    body: structuredClone(secondBody),
    combo: {
      name: "team-coding-anonymous",
      strategy: "priority",
      models: [
        {
          kind: "model",
          model: "cx/gpt-5.6-sol-medium",
          providerId: "codex",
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
    continuationScope: null,
  } as never);

  assert.equal(response.status, 409);
  assert.equal(dispatched, false);
});

test("a continuation fails closed when its connection transport changes", async () => {
  const connection = await createProviderConnection({
    provider: "antigravity",
    name: "Transport mutation owner",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  });
  const transportScope = {
    ownerId: "key-transport-owner",
    conversationId: "conv-transport-owner",
  };
  await recordToolContinuationOutcome({
    scope: transportScope,
    comboName: "team-coding-transport-owner",
    body: structuredClone(firstBody),
    response: toolUseResponse(),
    modelStr: "antigravity/gemini-4-neon-medium",
    provider: "antigravity",
    connectionId: connection.id,
  });
  await updateProviderConnection(connection.id, { providerSpecificData: {} });
  let dispatched = false;

  const response = await handleComboChat({
    body: structuredClone(secondBody),
    combo: {
      name: "team-coding-transport-owner",
      strategy: "priority",
      models: [
        {
          kind: "model",
          model: "antigravity/gemini-4-neon-medium",
          providerId: "antigravity",
          connectionId: connection.id,
        },
      ],
    },
    handleSingleModel: async () => {
      dispatched = true;
      return finalResponse();
    },
    isModelAvailable: async () => true,
    log,
    continuationScope: transportScope,
  } as never);

  assert.equal(response.status, 409);
  assert.equal(dispatched, false);
});

test("round-robin tool calls are recorded and continuations bypass its early dispatch loop", async () => {
  const neon = await createProviderConnection({
    provider: "antigravity",
    name: "Round-robin Neon target",
    isActive: true,
    testStatus: "active",
  });
  const cx = await createProviderConnection({
    provider: "codex",
    name: "Round-robin CX target",
    isActive: true,
    testStatus: "active",
  });
  const rrScope = { ownerId: "key-rr", conversationId: "conv-rr" };
  const combo = {
    name: "team-coding-round-robin-tools",
    strategy: "round-robin",
    config: { maxRetries: 0, retryDelayMs: 0 },
    models: [
      {
        kind: "model",
        model: "antigravity/gemini-4-neon-medium",
        providerId: "antigravity",
        connectionId: neon.id,
      },
      {
        kind: "model",
        model: "cx/gpt-5.6-sol-medium",
        providerId: "codex",
        connectionId: cx.id,
      },
    ],
  };
  const first = await handleComboChat({
    body: structuredClone(firstBody),
    combo,
    handleSingleModel: async (_body, model) => {
      const response = toolUseResponse();
      response.headers.set(
        "X-OmniRoute-Selected-Connection-Id",
        model.startsWith("cx/") ? cx.id : neon.id
      );
      return response;
    },
    isModelAvailable: async () => true,
    log,
    continuationScope: rrScope,
  } as never);
  await first.text();
  const owner = getToolContinuationOwner({
    scope: rrScope,
    comboName: combo.name,
    body: structuredClone(secondBody),
  });
  assert.ok(owner);

  const attempts: string[] = [];
  const second = await handleComboChat({
    body: structuredClone(secondBody),
    combo,
    handleSingleModel: async (_body, model) => {
      attempts.push(model);
      return finalResponse();
    },
    isModelAvailable: async () => true,
    log,
    continuationScope: rrScope,
  } as never);
  assert.equal(second.status, 200);
  assert.deepEqual(attempts, [owner.modelStr]);
});

test("fusion tool continuation keeps its configured judge and exact connection", async () => {
  const fusionScope = { ownerId: "key-fusion", conversationId: "conv-fusion" };
  const combo = {
    name: "team-coding-fusion-tools",
    strategy: "fusion",
    config: { judgeModel: "cx/gpt-5.6-sol-medium" },
    models: [
      { kind: "model", model: "antigravity/gemini-4-neon-medium" },
      { kind: "model", model: "claude/claude-sonnet" },
    ],
  };
  const attempts: Array<{ leg: number; model: string; connectionId: string | null }> = [];
  let leg = 1;
  const options = {
    combo,
    handleSingleModel: async (
      _body: Record<string, unknown>,
      model: string,
      target?: { connectionId?: string | null }
    ) => {
      attempts.push({ leg, model, connectionId: target?.connectionId ?? null });
      const response = leg === 1 ? toolUseResponse() : finalResponse();
      response.headers.set("X-OmniRoute-Selected-Connection-Id", "cx-fusion-owner");
      return response;
    },
    isModelAvailable: async () => true,
    log,
    continuationScope: fusionScope,
  };

  const first = await handleComboChat({ ...options, body: structuredClone(firstBody) } as never);
  await first.text();
  leg = 2;
  const second = await handleComboChat({ ...options, body: structuredClone(secondBody) } as never);
  await second.text();

  assert.deepEqual(attempts, [
    { leg: 1, model: "cx/gpt-5.6-sol-medium", connectionId: null },
    {
      leg: 2,
      model: "cx/gpt-5.6-sol-medium",
      connectionId: "cx-fusion-owner",
    },
  ]);
});

for (const fixture of [
  {
    name: "pipeline",
    combo: {
      name: "team-coding-pipeline-tools",
      strategy: "pipeline",
      models: [{ model: "cx/gpt-5.6-sol-medium" }, { model: "claude/claude-sonnet" }],
    },
  },
  {
    name: "chaos",
    combo: {
      name: "team-coding-chaos-tools",
      strategy: "priority",
      config: { chaos: { enabled: true } },
      models: [{ model: "cx/gpt-5.6-sol-medium" }, { model: "claude/claude-sonnet" }],
    },
  },
] as const) {
  test(`${fixture.name} tool requests use the ownership-aware common target path`, async () => {
    const pathScope = {
      ownerId: `key-${fixture.name}`,
      conversationId: `conv-${fixture.name}`,
    };
    const attempts: Array<{ leg: number; model: string; connectionId: string | null }> = [];
    let leg = 1;
    const options = {
      combo: fixture.combo,
      handleSingleModel: async (
        _body: Record<string, unknown>,
        model: string,
        target?: { connectionId?: string | null }
      ) => {
        attempts.push({ leg, model, connectionId: target?.connectionId ?? null });
        const response = leg === 1 ? toolUseResponse() : finalResponse();
        response.headers.set("X-OmniRoute-Selected-Connection-Id", `${fixture.name}-owner`);
        return response;
      },
      isModelAvailable: async () => true,
      log,
      continuationScope: pathScope,
    };
    const first = await handleComboChat({ ...options, body: structuredClone(firstBody) } as never);
    await first.text();
    leg = 2;
    const second = await handleComboChat({
      ...options,
      body: structuredClone(secondBody),
    } as never);
    await second.text();

    assert.deepEqual(attempts, [
      { leg: 1, model: "cx/gpt-5.6-sol-medium", connectionId: null },
      {
        leg: 2,
        model: "cx/gpt-5.6-sol-medium",
        connectionId: `${fixture.name}-owner`,
      },
    ]);
  });
}

test("execute-mode combo refs flatten into the ownership-aware path for tool requests", async () => {
  const runtimeScope = { ownerId: "key-runtime-unit", conversationId: "conv-runtime-unit" };
  const leaf = {
    name: "team-coding-runtime-leaf",
    strategy: "priority",
    models: [{ model: "cx/gpt-5.6-sol-medium" }],
  };
  const combo = {
    name: "team-coding-runtime-parent",
    strategy: "priority",
    config: { nestedComboMode: "execute" },
    models: [{ kind: "combo-ref", comboName: leaf.name }],
  };
  const attempts: Array<{ leg: number; model: string; connectionId: string | null }> = [];
  let leg = 1;
  const options = {
    combo,
    allCombos: [combo, leaf],
    handleSingleModel: async (
      _body: Record<string, unknown>,
      model: string,
      target?: { connectionId?: string | null }
    ) => {
      attempts.push({ leg, model, connectionId: target?.connectionId ?? null });
      const response = leg === 1 ? toolUseResponse() : finalResponse();
      response.headers.set("X-OmniRoute-Selected-Connection-Id", "runtime-owner");
      return response;
    },
    isModelAvailable: async () => true,
    log,
    continuationScope: runtimeScope,
  };
  const first = await handleComboChat({ ...options, body: structuredClone(firstBody) } as never);
  await first.text();
  leg = 2;
  const second = await handleComboChat({ ...options, body: structuredClone(secondBody) } as never);
  await second.text();

  assert.deepEqual(attempts, [
    { leg: 1, model: "cx/gpt-5.6-sol-medium", connectionId: null },
    { leg: 2, model: "cx/gpt-5.6-sol-medium", connectionId: "runtime-owner" },
  ]);
});

test.after(() => resetDbInstance());
