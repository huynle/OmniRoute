type JsonRecord = Record<string, unknown>;

export const AGY_ACP_TRANSPORT = "agy-acp";

/**
 * True only for an Antigravity connection that explicitly opted into the
 * official `agy acp` transport. Every other connection keeps the direct path.
 * Dependency-free on purpose: `getTargetFormat` consults it on every request.
 */
export function isAgyAcpTransport(providerSpecificData: unknown): boolean {
  return (
    !!providerSpecificData &&
    typeof providerSpecificData === "object" &&
    (providerSpecificData as JsonRecord).transport === AGY_ACP_TRANSPORT
  );
}
