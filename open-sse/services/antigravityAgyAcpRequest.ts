import { createHash } from "node:crypto";

import { ANTIGRAVITY_MODEL_ALIASES } from "../config/antigravityModelAliases.ts";
import { isAdaptiveEffort } from "./adaptiveEffort.ts";
import { AgyAcpBridgeError } from "./antigravityAgyAcpSupervisor.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpValidatedRequest = {
  parallelToolCalls: boolean;
  systemPromptAppend: string | null;
  toolChoice: "auto" | "none";
  reasoningEffort: string | null;
  /** Accepted but unenforceable parameters, disclosed to the client in a response header. */
  ignoredParameters: string[];
};

export type AgyAcpPromptContent =
  { type: "text"; text: string } | { type: "image"; mimeType: string; data: string };

const ALLOWED_IMAGE_MIME_TYPES = new Set(["image/gif", "image/jpeg", "image/png", "image/webp"]);
const MAX_IMAGE_BASE64_CHARS = 28 * 1024 * 1024;

function asRecord(value: unknown): JsonRecord | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : null;
}

function unsupported(parameter: string): never {
  throw new AgyAcpBridgeError(
    `Antigravity ACP does not support non-default ${parameter}`,
    "agy_acp_unsupported_parameter",
    422
  );
}

function isPresent(value: unknown): boolean {
  return value !== undefined && value !== null;
}

function rejectNonDefaultNumber(
  body: JsonRecord,
  parameter: string,
  supportedDefault: number
): void {
  const value = body[parameter];
  if (isPresent(value) && value !== supportedDefault) unsupported(parameter);
}

function textFromMessageContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => {
      const record = asRecord(block);
      return record &&
        (record.type === "text" || record.type === "input_text") &&
        typeof record.text === "string"
        ? record.text
        : "";
    })
    .filter(Boolean)
    .join("\n");
}

function isTextMessageContent(content: unknown): boolean {
  if (typeof content === "string") return true;
  if (!Array.isArray(content)) return false;
  return content.every((block) => {
    const record = asRecord(block);
    return (
      !!record &&
      (record.type === "text" || record.type === "input_text") &&
      typeof record.text === "string"
    );
  });
}

function invalidImage(): never {
  throw new AgyAcpBridgeError(
    "Antigravity ACP received an invalid inline image",
    "agy_acp_invalid_image",
    422
  );
}

function isBase64(value: string): boolean {
  if (!value || value.length % 4 !== 0) return false;
  let paddingStarted = false;
  let paddingCount = 0;
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code === 61) {
      paddingStarted = true;
      paddingCount += 1;
      if (paddingCount > 2) return false;
      continue;
    }
    if (paddingStarted) return false;
    const alphaNumeric =
      (code >= 65 && code <= 90) || (code >= 97 && code <= 122) || (code >= 48 && code <= 57);
    if (!alphaNumeric && code !== 43 && code !== 47) return false;
  }
  return true;
}

function parseImageDataUrl(url: string): AgyAcpPromptContent {
  if (!url.startsWith("data:")) {
    throw new AgyAcpBridgeError(
      "Antigravity ACP does not fetch remote image URLs",
      "agy_acp_remote_image_unsupported",
      422
    );
  }
  const comma = url.indexOf(",");
  if (comma < 6) invalidImage();
  const metadata = url.slice(5, comma).split(";");
  const mimeType = metadata[0].toLowerCase();
  const data = url.slice(comma + 1);
  if (
    !ALLOWED_IMAGE_MIME_TYPES.has(mimeType) ||
    metadata.at(-1)?.toLowerCase() !== "base64" ||
    data.length > MAX_IMAGE_BASE64_CHARS ||
    !isBase64(data)
  ) {
    invalidImage();
  }
  return { type: "image", mimeType, data };
}

function readImageUrl(block: JsonRecord): string | null {
  if (typeof block.image_url === "string") return block.image_url;
  const imageUrl = asRecord(block.image_url);
  return imageUrl && typeof imageUrl.url === "string" ? imageUrl.url : null;
}

/** Convert one OpenAI chat-message content value into ordered ACP prompt blocks. */
export function buildAgyAcpPromptContent(content: unknown): AgyAcpPromptContent[] {
  if (typeof content === "string") return [{ type: "text", text: content }];
  if (!Array.isArray(content)) {
    throw new AgyAcpBridgeError(
      "Antigravity ACP received unsupported message content",
      "agy_acp_unsupported_content",
      422
    );
  }
  return content.map((block) => {
    const record = asRecord(block);
    if (
      record &&
      (record.type === "text" || record.type === "input_text") &&
      typeof record.text === "string"
    ) {
      return { type: "text" as const, text: record.text };
    }
    if (record?.type === "image_url") {
      const url = readImageUrl(record);
      if (!url) invalidImage();
      return parseImageDataUrl(url);
    }
    throw new AgyAcpBridgeError(
      "Antigravity ACP received an unsupported content block",
      "agy_acp_unsupported_content",
      422
    );
  });
}

function readSystemPromptAppend(body: JsonRecord): string | null {
  if (!Array.isArray(body.messages)) return null;
  const systemMessages = body.messages
    .map(asRecord)
    .filter(
      (message): message is JsonRecord =>
        !!message && (message.role === "system" || message.role === "developer")
    );
  if (systemMessages.some((message) => !isTextMessageContent(message.content))) {
    unsupported("system_message");
  }
  const instructions = systemMessages
    .map((message) => textFromMessageContent(message.content).trim())
    .filter(Boolean);
  return instructions.length > 0 ? instructions.join("\n\n") : null;
}

/**
 * Enforces the intentionally narrow OpenAI compatibility contract for agy ACP.
 *
 * ACP exposes model and thought-level selection, but not exact OpenAI sampling,
 * choice, audio, log-probability, token-cap, or structured-output controls.
 * Harmless OpenAI defaults are accepted; semantic requests are rejected rather
 * than silently ignored.
 */
export function validateAgyAcpChatRequest(body: JsonRecord): AgyAcpValidatedRequest {
  rejectNonDefaultNumber(body, "n", 1);
  rejectNonDefaultNumber(body, "temperature", 1);
  rejectNonDefaultNumber(body, "top_p", 1);
  rejectNonDefaultNumber(body, "presence_penalty", 0);
  rejectNonDefaultNumber(body, "frequency_penalty", 0);

  if (body.logprobs === true) unsupported("logprobs");
  if (isPresent(body.top_logprobs) && body.top_logprobs !== 0) {
    unsupported("top_logprobs");
  }
  if (isPresent(body.seed)) unsupported("seed");
  // agy has no output-cap control. Anthropic clients always send max_tokens, so a
  // cap is accepted as an unenforced upper bound and disclosed, never silently.
  const ignoredParameters = ["max_tokens", "max_completion_tokens"].filter((parameter) =>
    isPresent(body[parameter])
  );

  if (Array.isArray(body.modalities) && body.modalities.some((modality) => modality === "audio")) {
    unsupported("modalities");
  }
  if (isPresent(body.audio)) unsupported("audio");

  if (isPresent(body.response_format)) {
    const responseFormat = asRecord(body.response_format);
    if (!responseFormat || responseFormat.type !== "text") {
      unsupported("response_format");
    }
  }

  // agy cannot be forced to call a tool, so "required" and named choices would
  // silently degrade to "auto"; reject them instead.
  if (isPresent(body.tool_choice) && body.tool_choice !== "auto" && body.tool_choice !== "none") {
    unsupported("tool_choice");
  }

  return {
    parallelToolCalls: body.parallel_tool_calls !== false,
    systemPromptAppend: readSystemPromptAppend(body),
    toolChoice: body.tool_choice === "none" ? "none" : "auto",
    reasoningEffort: readExplicitReasoningEffort(body.reasoning_effort),
    ignoredParameters,
  };
}

/**
 * An explicit client effort selects an agy tier. Automatic effort ("auto", from Claude adaptive
 * thinking) is not a tier: the requested model id already names one, so it means no effort.
 */
function readExplicitReasoningEffort(value: unknown): string | null {
  if (typeof value !== "string" || !value) return null;
  const effort = value.toLowerCase();
  return isAdaptiveEffort(effort) ? null : effort;
}

/** Thought tiers agy encodes as a model-id suffix (`agy --effort` levels). */
const AGY_EFFORT_TIERS = ["low", "medium", "high", "xhigh", "max"] as const;

function modelUnavailable(): never {
  throw new AgyAcpBridgeError(
    "The requested model is not available through Antigravity ACP",
    "agy_acp_model_unavailable",
    422
  );
}

export type AgyAcpModelChoice = {
  modelId: string;
  /** The client's reasoning_effort did not select the served tier (disclosed as ignored). */
  effortIgnored: boolean;
};

/** Efforts below agy's lowest tier: served by the lowest one available. */
const BELOW_LOWEST_TIER = new Set(["none", "minimal"]);

function effortRank(effort: string): number | null {
  if (BELOW_LOWEST_TIER.has(effort)) return -1;
  const rank = (AGY_EFFORT_TIERS as readonly string[]).indexOf(effort);
  return rank >= 0 ? rank : null;
}

/**
 * Map an OmniRoute Antigravity model id (+ optional reasoning_effort) onto one id from the
 * session's live agy catalog. agy serves reasoning tiers as separate tier-suffixed ids
 * (`gemini-4-neon-high`). A model id that names an existing variant wins over the effort:
 * Anthropic clients send their own effort (output_config.effort, thinking budgets) to combos
 * pinned to one tier (2026-12-15). For a bare id the effort selects the variant, clamped to the
 * nearest tier agy offers (ties go to the higher one); an unknown effort is ignored. Anything
 * the effort did not select is reported back, so the caller can disclose it.
 */
export function resolveAgyAcpModel(
  requested: string,
  reasoningEffort: string | null,
  available: Array<{ modelId: string }>
): AgyAcpModelChoice {
  const ids = new Map(available.map((model) => [model.modelId.toLowerCase(), model.modelId]));
  const wanted = (requested.includes("/") ? requested.split("/").pop()! : requested)
    .trim()
    .toLowerCase();
  const tierOf = (id: string) => AGY_EFFORT_TIERS.find((tier) => id.endsWith(`-${tier}`)) ?? null;
  const effort = reasoningEffort || null;
  const rank = effort ? effortRank(effort) : null;

  const exact = ids.get(wanted);
  if (exact) return { modelId: exact, effortIgnored: !!effort && effort !== tierOf(wanted) };

  if (rank !== null) {
    const variants = AGY_EFFORT_TIERS.map((tier, index) => ({
      index,
      id: ids.get(`${wanted}-${tier}`),
    })).filter((variant): variant is { index: number; id: string } => !!variant.id);
    if (variants.length > 0) {
      const nearest = variants.reduce((best, variant) => {
        const distance = Math.abs(variant.index - rank);
        const bestDistance = Math.abs(best.index - rank);
        return distance < bestDistance || (distance === bestDistance && variant.index > best.index)
          ? variant
          : best;
      });
      return { modelId: nearest.id, effortIgnored: nearest.index !== rank };
    }
  }

  const alias = (ANTIGRAVITY_MODEL_ALIASES as Record<string, string>)[wanted];
  for (const candidate of [alias, `${wanted}-medium`, `${wanted}-high`]) {
    const id = candidate ? ids.get(candidate.toLowerCase()) : undefined;
    if (id) return { modelId: id, effortIgnored: !!effort };
  }
  const prefixed = [...ids.entries()].find(([id]) => id.startsWith(`${wanted}-`) && tierOf(id));
  if (prefixed) return { modelId: prefixed[1], effortIgnored: !!effort };
  modelUnavailable();
}

export type AgyAcpToolResult = { toolCallId: string; content: string };

export type AgyAcpTurnPlan =
  | {
      kind: "user";
      /** The new user message, still in OpenAI shape (converted by buildAgyAcpPromptContent). */
      content: unknown;
      /** Non-system messages before the new user message. */
      history: JsonRecord[];
      /** Number of user messages, including the new one. */
      inputCount: number;
      /** Fingerprint of caller-authored input before the new message. */
      historyFingerprint: string;
      /** Fingerprint of caller-authored input including the new message. */
      inputFingerprint: string;
    }
  | {
      kind: "tool_results";
      results: AgyAcpToolResult[];
      inputCount: number;
      inputFingerprint: string;
    };

function invalidConversation(): never {
  throw new AgyAcpBridgeError(
    "Antigravity ACP needs a conversation ending in a user message or tool results",
    "agy_acp_invalid_conversation",
    422
  );
}

/**
 * Only caller-authored input (user messages and tool results) is fingerprinted.
 * Assistant turns are produced by agy and clients routinely re-serialize them,
 * so including them would make every follow-up look like divergent history.
 */
function fingerprint(messages: JsonRecord[]): string {
  const hash = createHash("sha256");
  for (const message of messages) {
    if (message.role !== "user" && message.role !== "tool") continue;
    hash.update(JSON.stringify([message.role, message.content ?? null]));
    hash.update("\n");
  }
  return hash.digest("hex");
}

function toolResultContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (isTextMessageContent(content)) return textFromMessageContent(content);
  throw new AgyAcpBridgeError(
    "Antigravity ACP supports only text client tool results",
    "agy_acp_unsupported_content",
    422
  );
}

/** Decide what the incoming OpenAI request asks the ACP session to do next. */
export function planAgyAcpTurn(messages: unknown): AgyAcpTurnPlan {
  if (!Array.isArray(messages)) invalidConversation();
  const conversation = messages
    .map(asRecord)
    .filter(
      (message): message is JsonRecord =>
        !!message && message.role !== "system" && message.role !== "developer"
    );
  const last = conversation.at(-1);
  if (!last) invalidConversation();
  const inputCount = conversation.filter((message) => message.role === "user").length;

  if (last.role === "tool") {
    let start = conversation.length - 1;
    while (start > 0 && conversation[start - 1].role === "tool") start -= 1;
    const results = conversation.slice(start).map((message) => {
      if (typeof message.tool_call_id !== "string" || !message.tool_call_id) {
        invalidConversation();
      }
      return { toolCallId: message.tool_call_id, content: toolResultContent(message.content) };
    });
    return {
      kind: "tool_results",
      results,
      inputCount,
      inputFingerprint: fingerprint(conversation),
    };
  }

  if (last.role !== "user") invalidConversation();
  const history = conversation.slice(0, -1);
  return {
    kind: "user",
    content: last.content,
    history,
    inputCount,
    historyFingerprint: fingerprint(history),
    inputFingerprint: fingerprint(conversation),
  };
}

function transcriptText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => {
      const record = asRecord(block);
      if (!record) return "";
      if (typeof record.text === "string") return record.text;
      return record.type === "image_url" ? "[image]" : `[${String(record.type)}]`;
    })
    .filter(Boolean)
    .join("\n");
}

/**
 * Render earlier turns as plain text so a fresh ACP session (new conversation,
 * restart without a persisted session, or edited history) starts with the
 * caller's context. Earlier images are represented by a placeholder.
 */
export function renderAgyAcpTranscript(history: JsonRecord[]): string {
  const parts: string[] = [];
  for (const message of history) {
    if (message.role === "user") {
      parts.push(`User:\n${transcriptText(message.content)}`);
    } else if (message.role === "assistant") {
      const lines = [transcriptText(message.content)];
      for (const call of Array.isArray(message.tool_calls) ? message.tool_calls : []) {
        const record = asRecord(call);
        const fn = asRecord(record?.function);
        if (fn) {
          const id = typeof record?.id === "string" && record.id ? ` [id=${record.id}]` : "";
          lines.push(`[called tool ${String(fn.name)}(${String(fn.arguments ?? "")})${id}]`);
        }
      }
      parts.push(`Assistant:\n${lines.filter(Boolean).join("\n")}`);
    } else if (message.role === "tool") {
      parts.push(
        `Tool result (${String(message.tool_call_id ?? "")}):\n${transcriptText(message.content)}`
      );
    }
  }
  return parts.join("\n\n");
}

/**
 * Render a full conversation ending in client tool results so a fresh ACP session recovering from
 * a failed continuation turn sees the executed tool calls and their outputs cleanly.
 */
export function renderAgyAcpToolContinuationTranscript(messages: unknown): string {
  const conversation = Array.isArray(messages)
    ? messages
        .map(asRecord)
        .filter(
          (message): message is JsonRecord =>
            !!message && message.role !== "system" && message.role !== "developer"
        )
    : [];
  return (
    "Earlier conversation with this user, including tool calls that have already run and their " +
    "results:\n\n" +
    renderAgyAcpTranscript(conversation) +
    "\n\nContinue from these tool results and respond to the user. Do not re-run the tool calls " +
    "whose results are already shown above unless you need new information."
  );
}
