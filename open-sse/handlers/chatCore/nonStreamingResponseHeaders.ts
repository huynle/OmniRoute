/**
 * chatCore non-streaming success response headers (Quality Gate v2 / Fase 9 — chatCore god-file
 * decomposition, #3501).
 *
 * Extracted from handleChatCore's non-streaming success path: build the response header map for a
 * cache-MISS JSON response — the static Content-Type + cache marker, the OmniRoute meta headers
 * (provider/model/latency/usage/cost/request-id), and the optional compression header. Pure builder
 * (returns a fresh map; only mutates the map it owns). Behaviour is byte-identical to the previous
 * inline block, including `latencyMs: now - startTime`.
 */
import { OMNIROUTE_RESPONSE_HEADERS } from "@/shared/constants/headers";
import { attachOmniRouteMetaHeaders as defaultAttachMeta } from "@/domain/omnirouteResponseMeta";

/**
 * Provider response headers a non-streaming client must still see. Kept to an explicit
 * allowlist: the agy ACP transport discloses request parameters it accepted but cannot
 * enforce (e.g. max_tokens), instead of dropping them silently.
 */
const FORWARDED_PROVIDER_HEADERS = ["x-agy-acp-ignored-params"] as const;

export function buildNonStreamingResponseHeaders(
  args: {
    provider: string | null | undefined;
    model: string | null | undefined;
    contextWindow?: number;
    startTime: number;
    responseUsage: Record<string, unknown> | null | undefined;
    estimatedCost: number;
    requestId: string | null | undefined;
    compressionResponseMeta?: string | null | undefined;
    comboStrategy?: string | null | undefined;
    fallbackAttempts?: number;
    providerHeaders?: Headers | null;
  },
  deps: { attachOmniRouteMetaHeaders: typeof defaultAttachMeta; now: () => number } = {
    attachOmniRouteMetaHeaders: defaultAttachMeta,
    now: Date.now,
  }
): Record<string, string> {
  const responseHeaders: Record<string, string> = {
    "Content-Type": "application/json",
    [OMNIROUTE_RESPONSE_HEADERS.cache]: "MISS",
  };
  deps.attachOmniRouteMetaHeaders(responseHeaders, {
    provider: args.provider,
    model: args.model,
    contextWindow: args.contextWindow,
    cacheHit: false,
    latencyMs: deps.now() - args.startTime,
    usage: args.responseUsage,
    costUsd: args.estimatedCost,
    requestId: args.requestId,
    strategy: args.comboStrategy ?? "single",
    ...(args.fallbackAttempts !== undefined ? { fallbackAttempts: args.fallbackAttempts } : {}),
  });
  if (args.compressionResponseMeta) {
    responseHeaders[OMNIROUTE_RESPONSE_HEADERS.compression] = args.compressionResponseMeta;
  }
  for (const name of FORWARDED_PROVIDER_HEADERS) {
    const value = args.providerHeaders?.get(name);
    if (value) responseHeaders[name] = value;
  }
  return responseHeaders;
}
