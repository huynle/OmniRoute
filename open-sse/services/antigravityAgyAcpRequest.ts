import { AgyAcpBridgeError } from "./antigravityAgyAcpSupervisor.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpValidatedRequest = {
  parallelToolCalls: boolean;
  systemPromptAppend: string | null;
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
  if (isPresent(body.max_tokens)) unsupported("max_tokens");
  if (isPresent(body.max_completion_tokens)) {
    unsupported("max_completion_tokens");
  }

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

  return {
    parallelToolCalls: body.parallel_tool_calls !== false,
    systemPromptAppend: readSystemPromptAppend(body),
  };
}
