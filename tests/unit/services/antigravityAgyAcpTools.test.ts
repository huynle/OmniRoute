import assert from "node:assert/strict";
import test from "node:test";

import { AgyAcpBridgeError } from "../../../open-sse/services/antigravityAgyAcpSupervisor.ts";

const { AgyAcpToolContinuation, buildAgyAcpBatchTool, validateAgyAcpBatchCalls } =
  await import("../../../open-sse/services/antigravityAgyAcpTools.ts");

const tools = [
  {
    type: "function",
    function: {
      name: "get_weather",
      description: "Get weather for a city.",
      parameters: {
        type: "object",
        properties: {
          city: { type: "string" },
          units: { type: "string", enum: ["c", "f"] },
        },
        required: ["city"],
        additionalProperties: false,
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_calendar",
      description: "Get calendar events.",
      parameters: {
        type: "object",
        properties: { date: { type: "string" } },
        required: ["date"],
        additionalProperties: false,
      },
    },
  },
];

test("generates one MCP batch tool with original names and argument schemas", () => {
  const batch = buildAgyAcpBatchTool(tools, {
    parallelToolCalls: true,
    toolChoice: "auto",
  });

  assert.equal(batch?.name, "submit_tool_batch");
  const calls = (batch?.inputSchema.properties as Record<string, Record<string, unknown>>).calls;
  assert.equal(calls.minItems, 1);
  assert.equal(calls.maxItems, 2);
  const variants = (calls.items as { oneOf: Array<Record<string, unknown>> }).oneOf;
  assert.equal(variants.length, 2);
  assert.deepEqual(variants[0], {
    type: "object",
    title: "get_weather",
    description: "Get weather for a city.",
    properties: {
      name: { const: "get_weather" },
      arguments: tools[0].function.parameters,
    },
    required: ["name", "arguments"],
    additionalProperties: false,
  });
});

test("limits batches to one call when parallel tools are disabled", () => {
  const batch = buildAgyAcpBatchTool(tools, {
    parallelToolCalls: false,
    toolChoice: "auto",
  });
  const calls = (batch?.inputSchema.properties as Record<string, Record<string, unknown>>).calls;
  assert.equal(calls.maxItems, 1);
});

test("filters the generated schema for a named tool choice", () => {
  const batch = buildAgyAcpBatchTool(tools, {
    parallelToolCalls: true,
    toolChoice: {
      type: "function",
      function: { name: "get_calendar" },
    },
  });
  const calls = (batch?.inputSchema.properties as Record<string, Record<string, unknown>>).calls;
  const variants = (calls.items as { oneOf: Array<Record<string, unknown>> }).oneOf;
  assert.equal(variants.length, 1);
  assert.equal(variants[0].title, "get_calendar");
});

test("does not expose the broker when tool choice is none", () => {
  assert.equal(
    buildAgyAcpBatchTool(tools, {
      parallelToolCalls: true,
      toolChoice: "none",
    }),
    null
  );
});

test("rejects duplicate and unknown tool names", () => {
  assert.throws(
    () =>
      buildAgyAcpBatchTool([...tools, tools[0]], {
        parallelToolCalls: true,
        toolChoice: "auto",
      }),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_invalid_tool_catalog");
      return true;
    }
  );
  assert.throws(
    () =>
      buildAgyAcpBatchTool(tools, {
        parallelToolCalls: true,
        toolChoice: {
          type: "function",
          function: { name: "missing" },
        },
      }),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_invalid_tool_choice");
      return true;
    }
  );
});

test("rejects tool names outside the OpenAI function-name alphabet", () => {
  assert.throws(
    () =>
      buildAgyAcpBatchTool(
        [
          {
            type: "function",
            function: {
              name: "unsafe tool/name",
              parameters: { type: "object" },
            },
          },
        ],
        { parallelToolCalls: true, toolChoice: "auto" }
      ),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_invalid_tool_catalog");
      return true;
    }
  );
});

test("validates model-produced batch names and arguments against original schemas", () => {
  const valid = validateAgyAcpBatchCalls(
    {
      calls: [
        { name: "get_weather", arguments: { city: "Austin", units: "c" } },
        { name: "get_calendar", arguments: { date: "2026-11-27" } },
      ],
    },
    tools,
    true
  );
  assert.deepEqual(valid, [
    { name: "get_weather", arguments: { city: "Austin", units: "c" } },
    { name: "get_calendar", arguments: { date: "2026-11-27" } },
  ]);

  for (const invalid of [
    { calls: [{ name: "missing", arguments: {} }] },
    { calls: [{ name: "get_weather", arguments: { units: "kelvin" } }] },
    {
      calls: [
        { name: "get_weather", arguments: { city: "Austin" } },
        { name: "get_calendar", arguments: { date: "2026-11-27" } },
      ],
      unexpected: true,
    },
  ]) {
    assert.throws(
      () => validateAgyAcpBatchCalls(invalid, tools, true),
      (error: unknown) => {
        assert.ok(error instanceof AgyAcpBridgeError);
        assert.equal(error.code, "agy_acp_invalid_tool_batch");
        return true;
      }
    );
  }
});

test("rejects a multi-call batch when parallel tools are disabled", () => {
  assert.throws(
    () =>
      validateAgyAcpBatchCalls(
        {
          calls: [
            { name: "get_weather", arguments: { city: "Austin" } },
            { name: "get_calendar", arguments: { date: "2026-11-27" } },
          ],
        },
        tools,
        false
      ),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_invalid_tool_batch");
      return true;
    }
  );
});

test("collects out-of-order client results and resolves them in call order", async () => {
  let id = 0;
  const continuation = new AgyAcpToolContinuation({
    calls: [
      { name: "get_weather", arguments: { city: "Austin" } },
      { name: "get_calendar", arguments: { date: "2026-11-27" } },
    ],
    generation: 7,
    idFactory: () => `call-${++id}`,
    timeoutMs: 2_000,
  });

  assert.deepEqual(continuation.openAiToolCalls, [
    {
      id: "call-1",
      type: "function",
      function: {
        name: "get_weather",
        arguments: JSON.stringify({ city: "Austin" }),
      },
    },
    {
      id: "call-2",
      type: "function",
      function: {
        name: "get_calendar",
        arguments: JSON.stringify({ date: "2026-11-27" }),
      },
    },
  ]);

  assert.equal(continuation.acceptResult("call-2", "calendar-result", 7), false);
  assert.equal(continuation.acceptResult("call-1", "weather-result", 7), true);
  assert.deepEqual(await continuation.result, {
    results: [
      {
        toolCallId: "call-1",
        name: "get_weather",
        content: "weather-result",
      },
      {
        toolCallId: "call-2",
        name: "get_calendar",
        content: "calendar-result",
      },
    ],
  });
});

test("deduplicates identical results and rejects conflicting or stale results", () => {
  const continuation = new AgyAcpToolContinuation({
    calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    generation: 4,
    idFactory: () => "call-1",
    timeoutMs: 2_000,
  });

  assert.equal(continuation.acceptResult("call-1", "sunny", 4), true);
  assert.equal(continuation.acceptResult("call-1", "sunny", 4), true);
  assert.throws(
    () => continuation.acceptResult("call-1", "rainy", 4),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_conflicting_tool_result");
      return true;
    }
  );
  assert.throws(
    () => continuation.acceptResult("call-1", "sunny", 5),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_continuation_lost");
      return true;
    }
  );
});

test("expires an abandoned tool continuation", async () => {
  const continuation = new AgyAcpToolContinuation({
    calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    generation: 1,
    idFactory: () => "call-1",
    timeoutMs: 10,
  });

  await assert.rejects(continuation.result, (error: unknown) => {
    assert.ok(error instanceof AgyAcpBridgeError);
    assert.equal(error.code, "agy_acp_tool_timeout");
    return true;
  });
});

test("tolerates the toolSummary field official agy injects into tool arguments", () => {
  // Observed live (agy 1.5.18): rawInput {"city":"Austin","toolSummary":"Get Austin weather"}.
  const calls = validateAgyAcpBatchCalls(
    {
      toolSummary: "Weather and calendar",
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    },
    tools,
    true
  );
  assert.deepEqual(calls, [{ name: "get_weather", arguments: { city: "Austin" } }]);
});

test("never forwards agy's toolSummary to the client tool arguments", () => {
  const calls = validateAgyAcpBatchCalls(
    {
      calls: [{ name: "get_weather", arguments: { city: "Austin", toolSummary: "x" } }],
    },
    tools,
    true
  );
  assert.deepEqual(calls[0].arguments, { city: "Austin" });
});

test("describes the batch tool in terms of the client's own tool names", () => {
  const batch = buildAgyAcpBatchTool(tools, { parallelToolCalls: true, toolChoice: "auto" });
  assert.match(batch?.description ?? "", /get_weather/);
  assert.match(batch?.description ?? "", /get_calendar/);
  assert.match(batch?.description ?? "", /Get weather for a city\./);
});

test("batch tool description forbids agy built-in shell/write/search tools and mcp schema inspection", () => {
  const batch = buildAgyAcpBatchTool(tools, { parallelToolCalls: true, toolChoice: "auto" });
  const desc = batch?.description ?? "";
  assert.match(desc, /run_command/);
  assert.match(desc, /write_file/);
  assert.match(desc, /edit_file/);
  assert.match(desc, /search_web/);
  assert.match(desc, /<appDataDir>\/mcp\/*/);
  assert.match(desc, /\.system_generated\/steps\//);
  assert.match(desc, /read_file/);
  assert.match(desc, /ByteOffset/);
});
