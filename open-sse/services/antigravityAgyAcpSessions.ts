import {
  AgyAcpBridgeError,
  type AgyAcpSession,
  type AgyAcpSessionOptions,
} from "./antigravityAgyAcpSupervisor.ts";

export type AgyAcpConversationScope = {
  ownerId: string;
  connectionId: string;
  conversationId: string;
};

export type AgyAcpTurnPhase = "idle" | "model-running" | "waiting-for-client-tool";

export type AgyAcpConversation = {
  sessionId: string;
  generation: number;
  phase: AgyAcpTurnPhase;
  currentModelId: string;
  availableModels: AgyAcpSession["availableModels"];
};

export interface AgyAcpSessionDriver {
  readonly generation: number;
  start(): Promise<unknown>;
  createSession(options?: AgyAcpSessionOptions): Promise<AgyAcpSession>;
  loadSession(sessionId: string, options?: AgyAcpSessionOptions): Promise<AgyAcpSession>;
}

const ALLOWED_TRANSITIONS: Readonly<Record<AgyAcpTurnPhase, AgyAcpTurnPhase[]>> = {
  idle: ["model-running"],
  "model-running": ["idle", "waiting-for-client-tool"],
  "waiting-for-client-tool": ["model-running"],
};

function scopeKey(scope: AgyAcpConversationScope): string {
  return JSON.stringify([scope.ownerId, scope.connectionId, scope.conversationId]);
}

function cloneConversation(conversation: AgyAcpConversation): AgyAcpConversation {
  return {
    ...conversation,
    availableModels: conversation.availableModels.map((model) => ({ ...model })),
  };
}

function toConversation(session: AgyAcpSession, generation: number): AgyAcpConversation {
  return {
    sessionId: session.sessionId,
    generation,
    phase: "idle",
    currentModelId: session.currentModelId,
    availableModels: session.availableModels.map((model) => ({ ...model })),
  };
}

/**
 * Maps OmniRoute's stable conversation identity onto persistent ACP sessions.
 *
 * The registry is process-local. Official agy persists idle session transcripts,
 * which can be loaded into a later process generation. Live tool continuations
 * cannot be reconstructed and therefore fail closed after a restart.
 */
export class AgyAcpConversationRegistry {
  private readonly conversations = new Map<string, AgyAcpConversation>();
  private readonly resolving = new Map<string, Promise<AgyAcpConversation>>();

  constructor(private readonly driver: AgyAcpSessionDriver) {}

  resolve(
    scope: AgyAcpConversationScope,
    options: AgyAcpSessionOptions = {}
  ): Promise<AgyAcpConversation> {
    const key = scopeKey(scope);
    const pending = this.resolving.get(key);
    if (pending) return pending.then(cloneConversation);

    const operation = this.resolveStarted(key, options)
      .then((conversation) => {
        this.conversations.set(key, conversation);
        return cloneConversation(conversation);
      })
      .finally(() => {
        this.resolving.delete(key);
      });
    this.resolving.set(key, operation);
    return operation;
  }

  private async resolveStarted(
    key: string,
    options: AgyAcpSessionOptions
  ): Promise<AgyAcpConversation> {
    await this.driver.start();
    const current = this.conversations.get(key);
    if (!current) {
      const session = await this.driver.createSession(options);
      return toConversation(session, this.driver.generation);
    }
    if (current.generation === this.driver.generation) {
      return cloneConversation(current);
    }
    if (current.phase !== "idle") {
      throw new AgyAcpBridgeError(
        "Antigravity ACP tool continuation was lost after process restart",
        "agy_acp_continuation_lost",
        409
      );
    }
    const session = await this.driver.loadSession(current.sessionId, options);
    return toConversation(session, this.driver.generation);
  }

  get(scope: AgyAcpConversationScope): AgyAcpConversation | null {
    const conversation = this.conversations.get(scopeKey(scope));
    return conversation ? cloneConversation(conversation) : null;
  }

  transition(
    scope: AgyAcpConversationScope,
    expected: AgyAcpTurnPhase,
    next: AgyAcpTurnPhase
  ): AgyAcpConversation {
    const conversation = this.conversations.get(scopeKey(scope));
    if (
      !conversation ||
      conversation.phase !== expected ||
      !ALLOWED_TRANSITIONS[expected].includes(next)
    ) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP conversation is in an incompatible turn state",
        "agy_acp_invalid_turn_state",
        409
      );
    }
    conversation.phase = next;
    return cloneConversation(conversation);
  }

  delete(scope: AgyAcpConversationScope): void {
    const key = scopeKey(scope);
    this.conversations.delete(key);
    this.resolving.delete(key);
  }

  clear(): void {
    this.conversations.clear();
    this.resolving.clear();
  }
}
