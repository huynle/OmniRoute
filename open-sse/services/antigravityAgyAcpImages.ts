import fs from "node:fs";
import path from "node:path";

import type { AgyAcpUpstreamRetry } from "./antigravityAgyAcpLog.ts";
import {
  AgyAcpBridgeError,
  type AgyAcpModel,
  type AgyAcpSupervisor,
} from "./antigravityAgyAcpSupervisor.ts";

/**
 * Image generation through official agy (1.5.19, verified live 2026-11-29).
 *
 * agy has no image endpoint over ACP: its agent hands an image request to the built-in
 * `image-generator` subagent, whose `generate_image` tool takes a prompt, reference images and
 * an aspect ratio from this fixed set. Results are JPEGs of about one megapixel (16:9 is
 * 1376x768), saved under `$HOME/.gemini/antigravity-cli/brain/<sessionId>/`; ACP itself only
 * carries a text reply. So the bridge prompts a fresh session, then reads that directory.
 */
export const AGY_ACP_IMAGE_ASPECT_RATIOS = [
  "1:1",
  "2:3",
  "3:2",
  "3:4",
  "4:3",
  "9:16",
  "16:9",
] as const;
export type AgyAcpImageAspectRatio = (typeof AGY_ACP_IMAGE_ASPECT_RATIOS)[number];

/** Fast models that drive the image tool well; the image itself comes from agy's image model. */
const IMAGE_DRIVER_MODELS = ["gemini-4-neon-low", "gemini-3.8-flash-low", "gemini-3.8-flash-high"];
export const AGY_ACP_IMAGE_MAX_COUNT = 4;
const IMAGE_TIMEOUT_MS = 5 * 60_000;
const IMAGE_FILE = /\.(jpe?g|png|webp)$/i;
const QUOTA_FAILED_ATTEMPTS = 2;

export type AgyAcpImageReference = { mimeType: string; data: string };
export type AgyAcpImageInput = {
  prompt: string;
  n: number;
  aspectRatio: string;
  references: AgyAcpImageReference[];
  signal?: AbortSignal | null;
};
export type AgyAcpImageResult = { images: Array<{ b64_json: string; revised_prompt: string }> };

function parseRatio(value: unknown): number | null {
  if (typeof value !== "string") return null;
  const match = /^\s*(\d{1,5})\s*[:x×]\s*(\d{1,5})\s*$/i.exec(value);
  if (!match) return null;
  const width = Number(match[1]);
  const height = Number(match[2]);
  return width > 0 && height > 0 ? width / height : null;
}

/** The supported aspect ratio closest to a requested `W:H` ratio or `WxH` size (default 1:1). */
export function nearestAgyAcpAspectRatio(requested: unknown): AgyAcpImageAspectRatio {
  const ratio = parseRatio(requested);
  if (ratio === null) return "1:1";
  let best: AgyAcpImageAspectRatio = "1:1";
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const candidate of AGY_ACP_IMAGE_ASPECT_RATIOS) {
    const distance = Math.abs(Math.log(ratio / (parseRatio(candidate) as number)));
    if (distance < bestDistance) {
      best = candidate;
      bestDistance = distance;
    }
  }
  return best;
}

export function agyAcpBrainDir(profileDir: string, sessionId: string): string {
  return path.join(profileDir, ".gemini", "antigravity-cli", "brain", sessionId);
}

function pickDriverModel(available: AgyAcpModel[], current: string): string {
  const ids = new Set(available.map((model) => model.modelId));
  return IMAGE_DRIVER_MODELS.find((id) => ids.has(id)) ?? current;
}

function buildInstruction(input: AgyAcpImageInput, count: number, ratio: string): string {
  const what = count === 1 ? "exactly 1 image" : `exactly ${count} images`;
  const edit =
    input.references.length > 0
      ? " Use the attached image" +
        (input.references.length > 1 ? "s" : "") +
        " as the source or reference, as the request says."
      : "";
  return (
    `Use your image generation tool to create ${what} with aspect ratio ${ratio}.${edit} ` +
    "Follow the request below closely. Do not run commands, and do not copy, move, convert or " +
    "rename the saved files; reply only with the saved file names.\n\n" +
    `<image_request>\n${input.prompt}\n</image_request>`
  );
}

function listImages(dir: string): string[] {
  let names: string[];
  try {
    names = fs.readdirSync(dir);
  } catch {
    return [];
  }
  return names
    .filter((name) => IMAGE_FILE.test(name))
    .map((name) => path.join(dir, name))
    .filter((file) => fs.statSync(file).isFile())
    .sort((a, b) => fs.statSync(a).mtimeMs - fs.statSync(b).mtimeMs || a.localeCompare(b));
}

/** One image request: a fresh agy session with no client tools, deleted from disk afterwards. */
export async function generateAgyAcpImages(
  supervisor: AgyAcpSupervisor,
  profileDir: string,
  input: AgyAcpImageInput
): Promise<AgyAcpImageResult> {
  const count = Math.min(Math.max(Math.floor(input.n) || 1, 1), AGY_ACP_IMAGE_MAX_COUNT);
  const ratio = nearestAgyAcpAspectRatio(input.aspectRatio);
  const session = await supervisor.createSession({ mcpServers: [] });
  const dir = agyAcpBrainDir(profileDir, session.sessionId);
  const abort = new AbortController();
  const onCallerAbort = () => abort.abort();
  input.signal?.addEventListener("abort", onCallerAbort, { once: true });
  // agy retries a 429 silently (see antigravityAgyAcpLog.ts); fail on a chain's second attempt.
  let quotaError: AgyAcpBridgeError | null = null;
  const chains = new Set<string>();
  const stopWatch = supervisor.onUpstreamRetry((retry: AgyAcpUpstreamRetry) => {
    if (retry.httpStatus !== 429) return;
    if (retry.attempt === 1) chains.add(retry.chain);
    else if (retry.attempt >= QUOTA_FAILED_ATTEMPTS && chains.has(retry.chain) && !quotaError) {
      quotaError = new AgyAcpBridgeError(
        "Antigravity quota is exhausted for this account and model; try again later",
        "agy_acp_quota_exhausted",
        429
      );
      quotaError.detail = `HTTP ${retry.httpStatus} ${retry.reason}, attempt ${retry.attempt}`;
      abort.abort();
    }
  });
  try {
    const model = pickDriverModel(session.availableModels, session.currentModelId);
    if (model && model !== session.currentModelId) {
      await supervisor.setModel(session.sessionId, model);
    }
    try {
      await supervisor.prompt(
        session.sessionId,
        [
          { type: "text", text: buildInstruction(input, count, ratio) },
          ...input.references.map((ref) => ({
            type: "image",
            mimeType: ref.mimeType,
            data: ref.data,
          })),
        ],
        {
          signal: abort.signal,
          timeoutMs: IMAGE_TIMEOUT_MS,
          // Model output from this session means it is not the one stuck retrying.
          onUpdate: (update) => {
            const kind = update.sessionUpdate;
            if (kind === "agent_message_chunk" || kind === "tool_call") chains.clear();
          },
          // No permission is ever granted: image generation needs none, commands are refused.
          onPermission: () => false,
        }
      );
    } catch (error) {
      if (quotaError) throw quotaError;
      throw error;
    }
    if (quotaError) throw quotaError;
    const files = listImages(dir).slice(-count);
    if (files.length === 0) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP finished without producing an image",
        "agy_acp_image_missing",
        502
      );
    }
    return {
      images: files.map((file) => ({
        b64_json: fs.readFileSync(file).toString("base64"),
        revised_prompt: input.prompt,
      })),
    };
  } finally {
    stopWatch();
    input.signal?.removeEventListener("abort", onCallerAbort);
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
