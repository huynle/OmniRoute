import { getResolvedModelCapabilities } from "../modelCapabilities.ts";
import { getCachedProviderPoolConnections } from "../providerConnectionPool.ts";
import { isAgyAcpTransport } from "../antigravityAgyAcpTransportFlag.ts";
import { isModelExcludedByConnection } from "../../../src/domain/connectionModelRules.ts";
import type { ResolvedComboTarget } from "./types.ts";

type Connection = {
  id: string;
  isActive?: boolean;
  testStatus?: string;
  providerSpecificData?: unknown;
};

/** Bind the unenforced request-cap contract to an eligible ACP account, never its siblings. */
export async function resolveTransportOutputCaps(
  targets: readonly ResolvedComboTarget[],
  load: () => Promise<unknown[]> = () =>
    getCachedProviderPoolConnections({ provider: "antigravity", isActive: true }),
  body?: Record<string, unknown>
): Promise<ResolvedComboTarget[]> {
  if (!targets.some((t) => ["antigravity", "agy"].includes(t.providerId || t.provider)))
    return [...targets];
  let connections: Connection[];
  try {
    connections = (await load()) as Connection[];
  } catch {
    return targets.map(({ requestedOutputCapEnforcement: _previous, ...plain }) => plain);
  }
  return targets.flatMap((target) => {
    // Discard stale annotations before resolving the actual account contract.
    const { requestedOutputCapEnforcement: _previous, ...plain } = target;
    if (!["antigravity", "agy"].includes(target.providerId || target.provider)) return [plain];
    const requested = Math.max(
      Number(body?.max_tokens) || 0,
      Number(body?.max_completion_tokens) || 0
    );
    const limit = getResolvedModelCapabilities({
      provider: target.providerId || target.provider,
      model: target.modelStr,
    }).maxOutputTokens;
    if (body && (!limit || requested <= limit)) return [plain];
    const acp = connections.filter(
      (c) =>
        c.isActive !== false &&
        !["banned", "expired", "credits_exhausted"].includes(c.testStatus || "") &&
        isAgyAcpTransport(c.providerSpecificData) &&
        (!target.connectionId || target.connectionId === c.id) &&
        (!target.allowedConnectionIds || target.allowedConnectionIds.includes(c.id)) &&
        !isModelExcludedByConnection(target.modelStr, c.providerSpecificData)
    );
    if (!acp.length) return [plain];
    const scoped = acp.map((c) => ({
      ...plain,
      connectionId: c.id,
      allowedConnectionIds: [c.id],
      executionKey: target.connectionId
        ? target.executionKey
        : `${target.executionKey}|output-cap|${c.id}`,
      requestedOutputCapEnforcement: "unenforced" as const,
    }));
    return target.connectionId ? scoped : [...scoped, plain];
  });
}
