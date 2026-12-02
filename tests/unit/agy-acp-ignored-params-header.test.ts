import assert from "node:assert/strict";
import test from "node:test";

const { buildNonStreamingResponseHeaders } =
  await import("../../open-sse/handlers/chatCore/nonStreamingResponseHeaders.ts");
const { buildStreamingResponseHeaders } =
  await import("../../open-sse/handlers/chatCore/responseHeaders.ts");

const DISCLOSURE = "x-agy-acp-ignored-params";

test("non-streaming responses carry the agy ACP ignored-parameter disclosure", () => {
  const headers = buildNonStreamingResponseHeaders({
    provider: "antigravity",
    model: "gemini-3.8-flash-low",
    startTime: Date.now(),
    responseUsage: null,
    estimatedCost: 0,
    requestId: "req-1",
    providerHeaders: new Headers({ [DISCLOSURE]: "max_tokens", "x-unrelated": "drop" }),
  });
  assert.equal(headers[DISCLOSURE], "max_tokens");
  assert.equal(headers["x-unrelated"], undefined, "only the disclosure is copied");
});

test("streaming responses forward the agy ACP disclosure", () => {
  const headers = buildStreamingResponseHeaders(
    new Headers({ "content-type": "text/event-stream", [DISCLOSURE]: "max_tokens" }),
    { provider: "antigravity", model: "m", cacheHit: false, latencyMs: 0, usage: null, costUsd: 0 }
  );
  const forwarded = Object.entries(headers).find(([key]) => key.toLowerCase() === DISCLOSURE);
  assert.equal(forwarded?.[1], "max_tokens");
});
