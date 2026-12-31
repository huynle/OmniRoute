import assert from "node:assert/strict";
import test from "node:test";

import {
  clearToolContinuationOwnersForTests,
  getToolContinuationOwner,
  isToolContinuationOwnerCurrent,
  recordToolContinuationOutcome,
} from "../../open-sse/services/combo/toolContinuationOwner.ts";

const scope = { ownerId: "owner-stream", conversationId: "conversation-stream" };
const comboName = "streaming-tools";
const toolCallId = "call_stream_1";

test.beforeEach(clearToolContinuationOwnersForTests);

test("records a streaming tool call before the client submits its result", async () => {
  const encoder = new TextEncoder();
  const response = new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            `data: ${JSON.stringify({
              choices: [
                {
                  delta: {
                    tool_calls: [
                      {
                        index: 0,
                        id: toolCallId,
                        type: "function",
                        function: { name: "lookup_code", arguments: '{"key":"fresh-neon"}' },
                      },
                    ],
                  },
                },
              ],
            })}\n\n`
          )
        );
        controller.enqueue(
          encoder.encode(
            `data: ${JSON.stringify({
              choices: [{ delta: {}, finish_reason: "tool_calls" }],
            })}\n\ndata: [DONE]\n\n`
          )
        );
        controller.close();
      },
    }),
    { headers: { "Content-Type": "text/event-stream" } }
  );

  const tracked = (await recordToolContinuationOutcome({
    scope,
    comboName,
    body: { messages: [{ role: "user", content: "use tools" }] },
    response,
    modelStr: "cx/gpt-5.6-sol-medium",
    provider: "codex",
    connectionId: "cx-stream",
  })) as unknown as Response | undefined;
  await (tracked ?? response).text();

  const owner = getToolContinuationOwner({
    scope,
    comboName,
    body: {
      messages: [{ role: "tool", tool_call_id: toolCallId, content: "code-verified" }],
    },
  });
  assert.ok(owner);
  assert.deepEqual(
    {
      comboName: owner.comboName,
      modelStr: owner.modelStr,
      provider: owner.provider,
      connectionId: owner.connectionId,
      toolCallIds: owner.toolCallIds,
    },
    {
      comboName,
      modelStr: "cx/gpt-5.6-sol-medium",
      provider: "codex",
      connectionId: "cx-stream",
      toolCallIds: [toolCallId],
    }
  );
});

test("records a complete streamed tool batch before EOF", async () => {
  const encoder = new TextEncoder();
  let source: ReadableStreamDefaultController<Uint8Array> | null = null;
  const response = new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        source = controller;
      },
    }),
    { headers: { "Content-Type": "text/event-stream" } }
  );
  const tracked = await recordToolContinuationOutcome({
    scope,
    comboName,
    body: { messages: [{ role: "user", content: "use tools" }] },
    response,
    modelStr: "cx/gpt-5.6-sol-medium",
    provider: "codex",
    connectionId: "cx-stream",
  });
  const reader = tracked.body?.getReader();
  assert.ok(reader);

  source?.enqueue(
    encoder.encode(
      `data: ${JSON.stringify({
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: "call-before-eof",
                  type: "function",
                  function: { name: "lookup_code", arguments: "{}" },
                },
              ],
            },
          },
        ],
      })}\n\n`
    )
  );
  await reader.read();

  assert.equal(
    getToolContinuationOwner({
      scope,
      comboName,
      body: resultBody("call-before-eof"),
    }),
    null
  );
  source?.enqueue(
    encoder.encode(
      `data: ${JSON.stringify({
        choices: [{ delta: {}, finish_reason: "tool_calls" }],
      })}\n\n`
    )
  );
  await reader.read();

  assert.equal(
    getToolContinuationOwner({
      scope,
      comboName,
      body: resultBody("call-before-eof"),
    })?.connectionId,
    "cx-stream"
  );
  await reader.cancel();
});

for (const fixture of [
  {
    name: "OpenAI",
    added: (id: string, index: number) => ({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index,
                id,
                type: "function",
                function: { name: "lookup_code", arguments: "{}" },
              },
            ],
          },
        },
      ],
    }),
    terminal: { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
    request: (ids: string[]) => ({
      messages: ids.map((id) => ({ role: "tool", tool_call_id: id, content: "done" })),
    }),
  },
  {
    name: "Anthropic",
    added: (id: string, index: number) => ({
      type: "content_block_start",
      index,
      content_block: { type: "tool_use", id, name: "lookup_code", input: {} },
    }),
    terminal: { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: {} },
    request: (ids: string[]) => ({
      messages: [
        {
          role: "user",
          content: ids.map((id) => ({ type: "tool_result", tool_use_id: id, content: "done" })),
        },
      ],
    }),
  },
  {
    name: "Responses",
    added: (id: string, index: number) => ({
      type: "response.output_item.added",
      output_index: index,
      item: {
        type: "function_call",
        id: `item_${index}`,
        call_id: id,
        name: "lookup_code",
        arguments: "{}",
      },
    }),
    terminal: { type: "response.completed", response: { status: "completed", output: [] } },
    request: (ids: string[]) => ({
      input: ids.map((id) => ({ type: "function_call_output", call_id: id, output: "done" })),
    }),
  },
] as const) {
  test(`${fixture.name} parallel tool streams publish only the complete batch`, async () => {
    const encoder = new TextEncoder();
    let source: ReadableStreamDefaultController<Uint8Array> | null = null;
    const response = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          source = controller;
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } }
    );
    const tracked = await recordToolContinuationOutcome({
      scope,
      comboName,
      body: { messages: [{ role: "user", content: "use parallel tools" }] },
      response,
      modelStr: "cx/gpt-5.6-sol-medium",
      provider: "codex",
      connectionId: "cx-parallel",
    });
    const reader = tracked.body?.getReader();
    assert.ok(reader);
    const ids = [`${fixture.name}-A`, `${fixture.name}-B`];

    source?.enqueue(encoder.encode(`data: ${JSON.stringify(fixture.added(ids[0], 0))}\n\n`));
    await reader.read();
    assert.equal(
      getToolContinuationOwner({ scope, comboName, body: fixture.request([ids[0]]) }),
      null
    );

    source?.enqueue(encoder.encode(`data: ${JSON.stringify(fixture.added(ids[1], 1))}\n\n`));
    await reader.read();
    assert.equal(
      getToolContinuationOwner({ scope, comboName, body: fixture.request([ids[0]]) }),
      null
    );

    source?.enqueue(encoder.encode(`data: ${JSON.stringify(fixture.terminal)}\n\n`));
    await reader.read();
    assert.deepEqual(
      getToolContinuationOwner({ scope, comboName, body: fixture.request(ids) })?.toolCallIds,
      ids
    );
    assert.equal(
      getToolContinuationOwner({ scope, comboName, body: fixture.request([ids[0]]) }),
      null
    );
    await reader.cancel();
  });

  test(`${fixture.name} cancellation before its tool terminal publishes no partial batch`, async () => {
    const encoder = new TextEncoder();
    let source: ReadableStreamDefaultController<Uint8Array> | null = null;
    const response = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          source = controller;
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } }
    );
    const tracked = await recordToolContinuationOutcome({
      scope,
      comboName,
      body: { messages: [{ role: "user", content: "use parallel tools" }] },
      response,
      modelStr: "cx/gpt-5.6-sol-medium",
      provider: "codex",
      connectionId: "cx-cancelled",
    });
    const reader = tracked.body?.getReader();
    assert.ok(reader);
    const id = `${fixture.name}-cancelled`;
    source?.enqueue(encoder.encode(`data: ${JSON.stringify(fixture.added(id, 0))}\n\n`));
    await reader.read();
    await reader.cancel();

    assert.equal(getToolContinuationOwner({ scope, comboName, body: fixture.request([id]) }), null);
  });
}

async function recordJson(args: {
  scope: { ownerId: string; conversationId: string };
  requestBody?: Record<string, unknown>;
  responseBody: Record<string, unknown>;
  connectionId?: string;
  modelStr?: string;
}): Promise<void> {
  await recordToolContinuationOutcome({
    scope: args.scope,
    comboName,
    body: args.requestBody ?? { messages: [{ role: "user", content: "use tools" }] },
    response: Response.json(args.responseBody),
    modelStr: args.modelStr ?? "cx/gpt-5.6-sol-medium",
    provider: "codex",
    connectionId: args.connectionId ?? "cx-json",
  });
}

function toolResponse(...ids: string[]): Record<string, unknown> {
  return {
    choices: [
      {
        message: {
          tool_calls: ids.map((id) => ({
            id,
            type: "function",
            function: { name: "lookup_code", arguments: "{}" },
          })),
        },
      },
    ],
  };
}

function resultBody(...ids: string[]): Record<string, unknown> {
  return {
    messages: ids.map((id) => ({ role: "tool", tool_call_id: id, content: "done" })),
  };
}

test("parallel tool IDs preserve one owner and reject unrelated results", async () => {
  await recordJson({ scope, responseBody: toolResponse("call-a", "call-b") });

  assert.ok(getToolContinuationOwner({ scope, comboName, body: resultBody("call-b", "call-a") }));
  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-a") }),
    null,
    "a partial parallel batch must not resume the owner"
  );
  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-unrelated") }),
    null
  );
});

test("mixed valid and stale tool IDs do not match an owner", async () => {
  await recordJson({ scope, responseBody: toolResponse("call-owned-a", "call-owned-b") });

  assert.equal(
    getToolContinuationOwner({
      scope,
      comboName,
      body: resultBody("call-owned-a", "call-stale"),
    }),
    null
  );
});

test("concurrent tool batches in one conversation do not overwrite each other", async () => {
  await recordJson({
    scope,
    responseBody: toolResponse("call-concurrent-a"),
    connectionId: "cx-a",
  });
  await recordJson({
    scope,
    responseBody: toolResponse("call-concurrent-b"),
    connectionId: "cx-b",
  });

  assert.equal(
    getToolContinuationOwner({
      scope,
      comboName,
      body: resultBody("call-concurrent-a"),
    })?.connectionId,
    "cx-a"
  );
  assert.equal(
    getToolContinuationOwner({
      scope,
      comboName,
      body: resultBody("call-concurrent-b"),
    })?.connectionId,
    "cx-b"
  );
});

test("a sequential tool round replaces the completed round without changing its owner", async () => {
  await recordJson({ scope, responseBody: toolResponse("call-first") });
  await recordJson({
    scope,
    requestBody: resultBody("call-first"),
    responseBody: toolResponse("call-second"),
  });

  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-first") }),
    null
  );
  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-second") })?.connectionId,
    "cx-json"
  );
});

test("identical tool IDs in concurrent conversations remain isolated", async () => {
  const other = { ownerId: scope.ownerId, conversationId: "conversation-other" };
  await Promise.all([
    recordJson({ scope, responseBody: toolResponse("call-shared"), connectionId: "cx-a" }),
    recordJson({ scope: other, responseBody: toolResponse("call-shared"), connectionId: "cx-b" }),
  ]);

  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-shared") })?.connectionId,
    "cx-a"
  );
  assert.equal(
    getToolContinuationOwner({ scope: other, comboName, body: resultBody("call-shared") })
      ?.connectionId,
    "cx-b"
  );
});

test("identical conversation and tool IDs remain isolated by trusted owner", async () => {
  const other = { ownerId: "owner-other", conversationId: scope.conversationId };
  await Promise.all([
    recordJson({ scope, responseBody: toolResponse("call-shared"), connectionId: "cx-a" }),
    recordJson({ scope: other, responseBody: toolResponse("call-shared"), connectionId: "cx-b" }),
  ]);

  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-shared") })?.connectionId,
    "cx-a"
  );
  assert.equal(
    getToolContinuationOwner({ scope: other, comboName, body: resultBody("call-shared") })
      ?.connectionId,
    "cx-b"
  );
});

test("a justified empty completion clears ownership and process restart loses it", async () => {
  await recordJson({ scope, responseBody: toolResponse("call-final") });
  await recordJson({
    scope,
    requestBody: resultBody("call-final"),
    responseBody: {
      choices: [{ message: { content: "" }, finish_reason: "stop" }],
    },
  });
  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-final") }),
    null
  );

  await recordJson({ scope, responseBody: toolResponse("call-restart") });
  clearToolContinuationOwnersForTests();
  assert.equal(
    getToolContinuationOwner({ scope, comboName, body: resultBody("call-restart") }),
    null
  );
});

async function withClock(run: (advance: (ms: number) => void) => Promise<void>): Promise<void> {
  const originalNow = Date.now;
  let now = 1_000_000;
  Date.now = () => now;
  try {
    await run((ms) => {
      now += ms;
    });
  } finally {
    Date.now = originalNow;
  }
}

// Prod 2026-10-25 to 12-29: 12 of 20 "ownership is unavailable" 409s were tools that ran 48 to
// 80 minutes, just past the 45 minutes an entry used to live.
for (const minutes of [46, 80, 180]) {
  test(`a tool that ran ${minutes} minutes returns to the connection that called it`, async () => {
    await withClock(async (advance) => {
      await recordJson({ scope, responseBody: toolResponse("call-slow"), connectionId: "cx-slow" });
      advance(minutes * 60_000);
      const body = resultBody("call-slow");
      assert.equal(getToolContinuationOwner({ scope, comboName, body })?.connectionId, "cx-slow");
      const other = { ...scope, ownerId: "someone-else" };
      assert.equal(getToolContinuationOwner({ scope: other, comboName, body }), null);
    });
  });
}

test("expired ownership is pruned and cannot resume", async () => {
  await withClock(async (advance) => {
    await recordJson({ scope, responseBody: toolResponse("call-expired") });
    advance(4 * 60 * 60_000 + 1);
    assert.equal(
      getToolContinuationOwner({ scope, comboName, body: resultBody("call-expired") }),
      null
    );
  });
});

test("a previously verified connection fails closed when it disappears", async () => {
  assert.equal(
    await isToolContinuationOwnerCurrent({
      comboName,
      modelStr: "cx/gpt-5.6-sol-medium",
      provider: "codex",
      connectionId: "deleted-connection",
      transport: null,
      connectionVerified: true,
      toolCallIds: ["call-deleted"],
      expiresAt: Date.now() + 60_000,
    }),
    false
  );
});

const LIMIT = 4_000;

async function fill(count: number): Promise<void> {
  for (let index = 0; index < count; index += 1) {
    await recordJson({
      scope: { ownerId: `owner-${index}`, conversationId: `conversation-${index}` },
      responseBody: toolResponse(`call-${index}`),
    });
  }
}

test("bounded registry evicts old batches and retains recent batches", async () => {
  await fill(LIMIT + 1);
  const owner = (index: number) =>
    getToolContinuationOwner({
      scope: { ownerId: `owner-${index}`, conversationId: `conversation-${index}` },
      comboName,
      body: resultBody(`call-${index}`),
    });
  assert.equal(owner(0), null);
  assert.equal(owner(1)?.connectionId, "cx-json");
  assert.equal(owner(LIMIT)?.connectionId, "cx-json");
});

test("a full registry drops the oldest batch, not the newest one of a long conversation", async () => {
  await withClock(async (advance) => {
    await recordJson({ scope, responseBody: toolResponse("call-abandoned") });
    advance(1);
    await fill(LIMIT - 1);
    advance(1);
    await recordJson({ scope, responseBody: toolResponse("call-newest") });
    advance(1);
    await recordJson({
      scope: { ownerId: "owner-last", conversationId: "conversation-last" },
      responseBody: toolResponse("call-last"),
    });
    const owner = (id: string) =>
      getToolContinuationOwner({ scope, comboName, body: resultBody(id) });
    assert.equal(owner("call-abandoned"), null);
    assert.equal(owner("call-newest")?.connectionId, "cx-json");
  });
});

test("an old tool result in history does not pin a later ordinary user turn", async () => {
  await recordJson({ scope, responseBody: toolResponse("call-history") });

  assert.equal(
    getToolContinuationOwner({
      scope,
      comboName,
      body: {
        messages: [
          { role: "tool", tool_call_id: "call-history", content: "done" },
          { role: "user", content: "start a different task" },
        ],
      },
    }),
    null
  );
});
