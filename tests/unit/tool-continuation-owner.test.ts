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

test("records a streamed tool call before EOF so an immediate continuation can resolve", async () => {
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
    })?.connectionId,
    "cx-stream"
  );
  await reader.cancel();
});

test("records Anthropic and Responses streaming tool-call events", async () => {
  const fixtures = [
    {
      id: "call-anthropic-stream",
      event: {
        type: "content_block_start",
        content_block: {
          type: "tool_use",
          id: "call-anthropic-stream",
          name: "lookup_code",
          input: {},
        },
      },
      request: {
        messages: [
          {
            role: "user",
            content: [
              {
                type: "tool_result",
                tool_use_id: "call-anthropic-stream",
                content: "done",
              },
            ],
          },
        ],
      },
    },
    {
      id: "call-responses-stream",
      event: {
        type: "response.output_item.added",
        output_index: 0,
        item: {
          type: "function_call",
          id: "fc_responses_stream",
          call_id: "call-responses-stream",
          name: "lookup_code",
          arguments: "{}",
        },
      },
      request: {
        input: [
          {
            type: "function_call_output",
            call_id: "call-responses-stream",
            output: "done",
          },
        ],
      },
    },
  ];

  for (const fixture of fixtures) {
    clearToolContinuationOwnersForTests();
    const response = new Response(
      `event: ${fixture.event.type}\ndata: ${JSON.stringify(fixture.event)}\n\ndata: [DONE]\n\n`,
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
    await tracked.text();

    assert.deepEqual(
      getToolContinuationOwner({
        scope,
        comboName,
        body: fixture.request,
      })?.toolCallIds,
      [fixture.id]
    );
  }
});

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

test("expired ownership is pruned and cannot resume", async () => {
  const originalNow = Date.now;
  let now = 1_000_000;
  Date.now = () => now;
  try {
    await recordJson({ scope, responseBody: toolResponse("call-expired") });
    now += 46 * 60_000;
    assert.equal(
      getToolContinuationOwner({ scope, comboName, body: resultBody("call-expired") }),
      null
    );
  } finally {
    Date.now = originalNow;
  }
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

test("bounded registry evicts old batches and retains recent batches", async () => {
  for (let index = 0; index <= 1_000; index += 1) {
    await recordJson({
      scope: { ownerId: `owner-${index}`, conversationId: `conversation-${index}` },
      responseBody: toolResponse(`call-${index}`),
    });
  }

  assert.equal(
    getToolContinuationOwner({
      scope: { ownerId: "owner-0", conversationId: "conversation-0" },
      comboName,
      body: resultBody("call-0"),
    }),
    null
  );
  assert.equal(
    getToolContinuationOwner({
      scope: { ownerId: "owner-1000", conversationId: "conversation-1000" },
      comboName,
      body: resultBody("call-1000"),
    })?.connectionId,
    "cx-json"
  );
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
