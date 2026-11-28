/**
 * Live end-to-end checks for the opt-in Antigravity `agy-acp` transport against
 * a LOCAL OmniRoute server (loopback only). Prints compact results; never
 * prints request headers or credentials.
 *
 * Usage: BASE=http://127.0.0.1:20129 node scripts/ad-hoc/agy-acp-live-e2e.mjs [test ...]
 * Tests: plain stream followup image tools effort anthropic (default: all)
 */
const BASE = process.env.BASE || "http://127.0.0.1:20129";
const MODEL = process.env.MODEL || "antigravity/gemini-3.8-flash-low";
const RED_PNG =
  "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAF0lEQVR4nGP4z8BAEiJN9aiGUQ1DSgMAkPn/Afnh+ngAAAAASUVORK5CYII=";
const run = `live-${Date.now()}`;

async function chat(body, session, { anthropic = false } = {}) {
  const started = Date.now();
  const response = await fetch(`${BASE}${anthropic ? "/v1/messages" : "/v1/chat/completions"}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-omniroute-session-id": `${run}-${session}`,
      ...(anthropic ? { "anthropic-version": "2023-06-01" } : {}),
    },
    body: JSON.stringify(body),
  });
  const text = await response.text();
  return { status: response.status, text, ms: Date.now() - started };
}

function sseChoices(text) {
  return text
    .split("\n\n")
    .map((frame) => frame.replace(/^data: /, "").trim())
    .filter((data) => data && data !== "[DONE]")
    .map((data) => {
      try {
        return JSON.parse(data);
      } catch {
        return { unparsed: data.slice(0, 120) };
      }
    });
}

function streamText(frames) {
  return frames.map((frame) => frame.choices?.[0]?.delta?.content ?? "").join("");
}

const tools = [
  {
    type: "function",
    function: {
      name: "get_weather",
      description: "Get the current weather for a city.",
      parameters: {
        type: "object",
        properties: { city: { type: "string" } },
        required: ["city"],
        additionalProperties: false,
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_calendar",
      description: "Get calendar events for a date (YYYY-MM-DD).",
      parameters: {
        type: "object",
        properties: { date: { type: "string" } },
        required: ["date"],
        additionalProperties: false,
      },
    },
  },
];

const tests = {
  async plain() {
    const r = await chat(
      { model: MODEL, messages: [{ role: "user", content: "Reply with exactly: PONG" }] },
      "plain"
    );
    const body = JSON.parse(r.text);
    return {
      status: r.status,
      ms: r.ms,
      content: body.choices?.[0]?.message?.content ?? body.error,
      usage: body.usage,
    };
  },
  async stream() {
    const r = await chat(
      {
        model: MODEL,
        stream: true,
        messages: [{ role: "user", content: "Reply with exactly: STREAMED" }],
      },
      "stream"
    );
    const frames = sseChoices(r.text);
    return {
      status: r.status,
      ms: r.ms,
      chunks: frames.length,
      text: streamText(frames),
      finish: frames.at(-1)?.choices?.[0]?.finish_reason ?? frames.at(-1),
      done: r.text.trim().endsWith("[DONE]"),
    };
  },
  async followup() {
    const first = await chat(
      {
        model: MODEL,
        messages: [{ role: "user", content: "Remember the code word: MAPLE. Reply only OK." }],
      },
      "followup"
    );
    const reply = JSON.parse(first.text).choices?.[0]?.message?.content ?? "";
    const second = await chat(
      {
        model: MODEL,
        messages: [
          { role: "user", content: "Remember the code word: MAPLE. Reply only OK." },
          { role: "assistant", content: reply },
          { role: "user", content: "What was the code word? Reply with just the word." },
        ],
      },
      "followup"
    );
    return {
      first: { status: first.status, reply },
      second: {
        status: second.status,
        reply: JSON.parse(second.text).choices?.[0]?.message?.content ?? second.text.slice(0, 200),
      },
    };
  },
  async image() {
    const r = await chat(
      {
        model: MODEL,
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "What single color fills this image? Reply with one word." },
              { type: "image_url", image_url: { url: `data:image/png;base64,${RED_PNG}` } },
            ],
          },
        ],
      },
      "image"
    );
    const body = JSON.parse(r.text);
    return { status: r.status, content: body.choices?.[0]?.message?.content ?? body.error };
  },
  async tools() {
    const messages = [
      {
        role: "user",
        content:
          "Using the tools, get the weather in Austin AND my calendar for 2026-11-28. " +
          "Call both tools at once, then summarize in one sentence.",
      },
    ];
    const first = await chat({ model: MODEL, stream: true, messages, tools }, "tools");
    const frames = sseChoices(first.text);
    const toolCalls = frames.flatMap((frame) => frame.choices?.[0]?.delta?.tool_calls ?? []);
    const finish = frames.at(-1)?.choices?.[0]?.finish_reason;
    if (toolCalls.length === 0) {
      return { status: first.status, finish, text: streamText(frames), note: "no tool calls" };
    }
    const results = {
      get_weather: "Sunny, 24C",
      get_calendar: "No meetings; dentist at 15:00",
    };
    const second = await chat(
      {
        model: MODEL,
        stream: true,
        tools,
        messages: [
          ...messages,
          {
            role: "assistant",
            content: streamText(frames) || null,
            tool_calls: toolCalls.map(({ id, type, function: fn }) => ({
              id,
              type: type || "function",
              function: fn,
            })),
          },
          ...toolCalls.map((call) => ({
            role: "tool",
            tool_call_id: call.id,
            content: results[call.function.name] ?? "unknown tool",
          })),
        ],
      },
      "tools"
    );
    const secondFrames = sseChoices(second.text);
    return {
      first: {
        status: first.status,
        finish,
        calls: toolCalls.map((call) => [call.function.name, call.function.arguments]),
      },
      second: {
        status: second.status,
        finish: secondFrames.at(-1)?.choices?.[0]?.finish_reason ?? secondFrames.at(-1),
        text: streamText(secondFrames),
      },
    };
  },
  async effort() {
    const r = await chat(
      {
        model: "antigravity/gemini-3.8-flash",
        reasoning_effort: "low",
        messages: [{ role: "user", content: "Reply with exactly: EFFORT" }],
      },
      "effort"
    );
    const body = JSON.parse(r.text);
    return { status: r.status, content: body.choices?.[0]?.message?.content ?? body.error };
  },
  async anthropic() {
    const r = await chat(
      {
        model: MODEL,
        max_tokens: 64,
        messages: [{ role: "user", content: "Reply with exactly: CLAUDE-FORMAT" }],
      },
      "anthropic",
      { anthropic: true }
    );
    let body;
    try {
      body = JSON.parse(r.text);
    } catch {
      body = { raw: r.text.slice(0, 300) };
    }
    return {
      status: r.status,
      content: body.content?.map((block) => block.text).join("") ?? body.error ?? body.raw,
    };
  },
};

const selected = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(tests);
for (const name of selected) {
  try {
    console.log(name, JSON.stringify(await tests[name]()));
  } catch (error) {
    console.log(name, "FAILED", error instanceof Error ? error.message : String(error));
  }
}
