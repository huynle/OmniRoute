import { getCachedProviderPoolConnections } from "../providerConnectionPool.ts";
import { isAgyAcpTransport } from "../antigravityAgyAcpTransportFlag.ts";
import { requiresUnsupportedAgyAcpToolChoice } from "./executeTargetGates.ts";
import type { ResolvedComboTarget } from "./types.ts";

export async function expandForcedToolChoiceConnections(
  targets: ResolvedComboTarget[],
  body: Record<string, unknown>,
  apiKeyAllowedConnections: string[] | null
): Promise<ResolvedComboTarget[]> {
  if (!requiresUnsupportedAgyAcpToolChoice(body)) return targets;
  const pools = new Map<string, Array<Record<string, unknown>>>();

  return (
    await Promise.all(
      targets.map(async (target) => {
        if (target.connectionId) return [target];
        let connections = pools.get(target.provider);
        if (!connections) {
          connections = (await getCachedProviderPoolConnections({
            provider: target.provider,
            isActive: true,
          })) as Array<Record<string, unknown>>;
          pools.set(target.provider, connections);
        }
        if (!connections.some((connection) => isAgyAcpTransport(connection.providerSpecificData))) {
          return [target];
        }
        const eligibleIds = connections
          .map((connection) => (typeof connection.id === "string" ? connection.id : ""))
          .filter(
            (connectionId) =>
              connectionId.length > 0 &&
              (!apiKeyAllowedConnections?.length ||
                apiKeyAllowedConnections.includes(connectionId)) &&
              (!target.allowedConnectionIds?.length ||
                target.allowedConnectionIds.includes(connectionId))
          );
        if (eligibleIds.length === 0) return [target];
        return eligibleIds.map((connectionId) => ({
          ...target,
          connectionId,
          allowedConnectionIds: [connectionId],
          executionKey: `${target.executionKey}@${connectionId}`,
        }));
      })
    )
  ).flat();
}
