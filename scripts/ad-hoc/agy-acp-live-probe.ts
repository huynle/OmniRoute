/**
 * Live probe for the official agy ACP process (local testing only).
 *
 * Starts the supervisor against one profile, prints the negotiated handshake
 * and the session's model catalog, and optionally sends one tiny prompt.
 * Prints only protocol metadata and model output, never credentials.
 *
 * Usage:
 *   AGY_BIN=/abs/agy AGY_PROFILE=/abs/profile [AGY_PROMPT="Reply OK"] \
 *     node --import tsx/esm scripts/ad-hoc/agy-acp-live-probe.ts
 */
import fs from "node:fs";
import path from "node:path";

import { AgyAcpSupervisor } from "../../open-sse/services/antigravityAgyAcpSupervisor.ts";

async function main(): Promise<void> {
  const binaryPath = process.env.AGY_BIN;
  const profileDir = process.env.AGY_PROFILE;
  if (!binaryPath || !profileDir) throw new Error("Set AGY_BIN and AGY_PROFILE");
  const cwd = path.join(profileDir, "workspace");
  fs.mkdirSync(cwd, { recursive: true, mode: 0o700 });
  const supervisor = new AgyAcpSupervisor({
    binaryPath,
    profileDir,
    cwd,
    startupTimeoutMs: 60_000,
    requestTimeoutMs: 120_000,
  });
  try {
    const handshake = await supervisor.start();
    console.log("handshake", JSON.stringify(handshake));
    const session = await supervisor.createSession();
    console.log("currentModel", session.currentModelId);
    console.log("models", JSON.stringify(session.availableModels));
    const promptText = process.env.AGY_PROMPT;
    if (promptText) {
      const updates: string[] = [];
      const result = await supervisor.prompt(
        session.sessionId,
        [{ type: "text", text: promptText }],
        {
          onUpdate: (update) => {
            const content = update.content as { text?: string } | undefined;
            updates.push(`${String(update.sessionUpdate)}:${content?.text ?? ""}`);
          },
        }
      );
      console.log("updates", JSON.stringify(updates));
      console.log("result", JSON.stringify(result));
    }
  } finally {
    supervisor.dispose();
  }
}

main().then(
  () => process.exit(0),
  (error: unknown) => {
    const code = (error as { code?: string }).code;
    console.error(
      "probe failed:",
      code ?? (error instanceof Error ? error.message : String(error))
    );
    process.exit(1);
  }
);
