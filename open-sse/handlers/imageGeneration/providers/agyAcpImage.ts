import { logger } from "../../../utils/logger.ts";
import { saveImageErrorResult, saveImageSuccessResult } from "../../imageResult.ts";
import { AgyAcpBridgeError } from "../../../services/antigravityAgyAcpSupervisor.ts";
import {
  AGY_ACP_IMAGE_MAX_COUNT,
  nearestAgyAcpAspectRatio,
  type AgyAcpImageReference,
} from "../../../services/antigravityAgyAcpImages.ts";
import { buildGeminiImageUserParts } from "./geminiInline.ts";

type JsonRecord = Record<string, unknown>;
const log = logger("AGY_ACP");

/** Request fields agy's image tool cannot honour: accepted, logged, never silently applied. */
const UNENFORCED = [
  "quality",
  "style",
  "output_format",
  "background",
  "image_size",
  "response_format",
];

/**
 * `/v1/images/generations` and `/v1/images/edits` for an Antigravity connection on the agy-acp
 * transport. Reference images (edits) are validated and decoded by the same helper the direct
 * Gemini image path uses, then handed to agy as ACP image blocks.
 */
export async function handleAgyAcpImageGeneration({
  model,
  body,
  credentials,
  signal = null,
}: {
  model: string;
  body: JsonRecord;
  credentials: unknown;
  log?: unknown;
  signal?: AbortSignal | null;
}) {
  const startTime = Date.now();
  const provider = "antigravity";
  const prompt = typeof body.prompt === "string" ? body.prompt : String(body.prompt ?? "");
  const requested = typeof body.n === "number" && Number.isFinite(body.n) ? Math.floor(body.n) : 1;
  const n = Math.min(Math.max(requested, 1), AGY_ACP_IMAGE_MAX_COUNT);
  const aspectRatio = nearestAgyAcpAspectRatio(body.aspect_ratio ?? body.size);
  const requestBody = {
    model: body.model,
    prompt: prompt.slice(0, 200),
    size: body.size ?? "default",
    aspect_ratio_applied: aspectRatio,
    n,
    transport: "agy-acp",
  };
  const fail = (status: number, error: string) =>
    saveImageErrorResult({
      provider,
      model,
      status,
      startTime,
      error,
      requestBody,
      retryable: false,
    });

  const connectionId = (credentials as { connectionId?: unknown })?.connectionId;
  if (typeof connectionId !== "string" || !connectionId) {
    return fail(503, "Antigravity ACP needs a saved connection");
  }
  const refs = buildGeminiImageUserParts(body, prompt);
  if ("error" in refs) return fail(400, refs.error);
  const references: AgyAcpImageReference[] = (refs.parts as JsonRecord[])
    .map((part) => part.inlineData as { mimeType?: unknown; data?: unknown } | undefined)
    .filter(
      (inline): inline is AgyAcpImageReference =>
        typeof inline?.mimeType === "string" && typeof inline.data === "string"
    );

  const ignored = UNENFORCED.filter((key) => body[key] !== undefined);
  if (requested > AGY_ACP_IMAGE_MAX_COUNT) ignored.push(`n>${AGY_ACP_IMAGE_MAX_COUNT}`);
  if (ignored.length > 0) log.info("agy ACP image accepted unenforced parameters", { ignored });

  try {
    const { getAgyAcpRuntime } = await import("../../../services/antigravityAgyAcpTransport.ts");
    const runtime = await getAgyAcpRuntime(connectionId);
    const result = await runtime.generateImages({ prompt, n, aspectRatio, references, signal });
    return saveImageSuccessResult({
      provider,
      model,
      startTime,
      requestBody,
      responseBody: { images_count: result.images.length },
      images: result.images,
    });
  } catch (error) {
    const bridge =
      error instanceof AgyAcpBridgeError
        ? error
        : new AgyAcpBridgeError("Antigravity ACP image request failed", "agy_acp_turn_failed", 502);
    log.warn(
      `agy ACP image request failed: ${bridge.code}`,
      bridge.detail ? { detail: bridge.detail } : null
    );
    // Local runtime failures are 424 (never trip provider resilience); 4xx keep their status.
    // Bridge messages are fixed local strings, never upstream text or stacks.
    return fail(bridge.status >= 500 ? 424 : bridge.status, `[${bridge.code}] ${bridge.message}`);
  }
}
