import { randomUUID } from "node:crypto";

import { logger } from "../utils/logger.ts";

import { classify429 } from "./antigravity429Engine.ts";

import type {
  AgyAcpBrokerBinding,
  AgyAcpBrokerCallResult,
  AgyAcpBrokerTool,
} from "./antigravityAgyAcpBroker.ts";
import type { AgyAcpUpstreamRetry } from "./antigravityAgyAcpLog.ts";
import {
  AgyAcpBridgeError,
  type AgyAcpPermissionHandler,
  type AgyAcpPromptResult,
} from "./antigravityAgyAcpSupervisor.ts";
import {
  AgyAcpToolContinuation,
  agyAcpBrokerCatalog,
  buildAgyAcpBatchTool,
  validateAgyAcpBatchCalls,
  type AgyAcpOpenAiToolCall,
} from "./antigravityAgyAcpTools.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpTurnEvent =
  | { type: "text"; text: string }
  | { type: "reasoning"; text: string }
  | { type: "tool_calls"; toolCalls: AgyAcpOpenAiToolCall[] }
  | {
      type: "done";
      stopReason: string;
      usage: JsonRecord | null;
      /** Largest context (tokens) one of agy's internal model calls sent, from `usage_update`. */
      contextTokens?: number;
    }
  | { type: "error"; error: AgyAcpBridgeError };

export type AgyAcpTurnState = "created" | "running" | "awaiting_tools" | "done" | "failed";

export type AgyAcpToolResultInput = { toolCallId: string; content: string };

export interface AgyAcpTurnDriver {
  readonly generation: number;
  prompt(
    sessionId: string,
    prompt: JsonRecord[],
    options: {
      signal?: AbortSignal | null;
      onUpdate?: (update: JsonRecord) => void;
      onPermission?: AgyAcpPermissionHandler;
      timeoutMs?: number;
    }
  ): Promise<AgyAcpPromptResult>;
  /** agy's silent model-call retries, parsed from its log; returns an unsubscribe. */
  onUpstreamRetry?(listener: (retry: AgyAcpUpstreamRetry) => void): () => void;
}

export type AgyAcpTurnOptions = {
  supervisor: AgyAcpTurnDriver;
  binding: AgyAcpBrokerBinding;
  sessionId: string;
  prompt: JsonRecord[];
  tools?: unknown;
  parallelToolCalls: boolean;
  toolChoice?: unknown;
  idFactory?: () => string;
  /** How long a paused turn waits for the client's tool results. */
  toolTimeoutMs?: number;
  /** Upper bound for the whole ACP prompt, including client tool round trips. */
  promptTimeoutMs?: number;
  maxInvalidBatches?: number;
};

const log = logger("AGY_ACP");

const DEFAULT_TOOL_TIMEOUT_MS = 10 * 60_000;
const DEFAULT_PROMPT_TIMEOUT_MS = 60 * 60_000;
const DEFAULT_MAX_INVALID_BATCHES = 3;
/**
 * Consecutive failed attempts of one 429 retry chain that end a silent turn. agy's 2nd attempt
 * fails ~5 s in; letting it run means ~2 minutes of silence before a vague stall (2026-11-28).
 */
const QUOTA_FAILED_ATTEMPTS = 2;
/**
 * Stop reasons that explain an answer without text on their own: the client gets the matching
 * finish reason (length / content_filter). Any other stop with no text is an empty turn.
 */
const EXPLAINED_EMPTY_STOPS = new Set(["max_tokens", "max_turn_requests", "refusal"]);

function asRecord(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : {};
}

function asBridgeError(error: unknown): AgyAcpBridgeError {
  return error instanceof AgyAcpBridgeError
    ? error
    : new AgyAcpBridgeError("Antigravity ACP turn failed", "agy_acp_turn_failed", 502);
}

function continuationLost(): AgyAcpBridgeError {
  return new AgyAcpBridgeError(
    "Antigravity ACP tool continuation was lost after process restart",
    "agy_acp_continuation_lost",
    409
  );
}

/**
 * agy ended the prompt normally without a word for the client: typically the model tried a tool
 * the bridge denied (its client-tool server was not attached, 2026-12-11) and agy cancelled the
 * cascade. Reported as a local 5xx so a combo moves on instead of relaying a silent end_turn.
 */
function emptyTurn(detail: string): AgyAcpBridgeError {
  const error = new AgyAcpBridgeError(
    "Antigravity ACP turn ended without a response",
    "agy_acp_empty_turn",
    502
  );
  error.detail = detail;
  return error;
}

/**
 * agy's own notice for a spent daily quota (2026-12-19): no upstream retries, just
 * "\u26a0 Individual quota reached. ... Resets in 23h26m45s." as the turn's message text, then a
 * normal end_turn. Only the start of a leg's text is checked, so an answer that mentions quotas
 * later on is relayed as is.
 */
export function isAgyQuotaNotice(text: string): boolean {
  const head = text.trimStart();
  return head.startsWith("\u26a0") && classify429(head) === "quota_exhausted";
}

function defaultToolCallId(): string {
  return `call_${randomUUID().replace(/-/g, "").slice(0, 24)}`;
}

/**
 * One live ACP `session/prompt` spanning one or more OpenAI HTTP legs.
 *
 * Leg 1 streams model output until the model either finishes or submits a
 * client tool batch. A batch suspends the ACP turn inside the pending MCP
 * call; the next HTTP request supplies the client results, which resolve that
 * MCP call so the same ACP turn continues. Nothing is ever replayed: process
 * restarts, timeouts and cancellations fail the turn closed.
 */
export class AgyAcpTurn {
  private phase: AgyAcpTurnState = "created";
  private readonly events: AgyAcpTurnEvent[] = [];
  private wake: (() => void) | null = null;
  private readonly abort = new AbortController();
  private continuation: AgyAcpToolContinuation | null = null;
  private continuationGeneration = 0;
  private failure: AgyAcpBridgeError | null = null;
  private invalidBatches = 0;
  private legActive = false;
  /** Current leg (leg 1, or the leg after the latest tool results) produced visible text. */
  private legHasText = false;
  /** Whitespace-only text that opened the leg, held until the first real text is checked. */
  private legLead = "";
  /** Tool permissions denied during the current leg. */
  private legDenied = 0;
  /** Largest `usage_update.used` seen during the prompt: the context of its biggest model call. */
  private contextTokens = 0;
  private continued = false;
  /** 429 retry chains first seen (attempt 1) while this turn was running with no model output. */
  private readonly quotaChains = new Set<string>();
  private stopRetryWatch: (() => void) | null = null;
  private readonly batchTool;

  constructor(private readonly options: AgyAcpTurnOptions) {
    this.batchTool = buildAgyAcpBatchTool(options.tools, {
      parallelToolCalls: options.parallelToolCalls,
      toolChoice: options.toolChoice,
    });
  }

  get state(): AgyAcpTurnState {
    return this.phase;
  }

  get failureCode(): string | null {
    return this.failure?.code ?? null;
  }

  /** The broker catalog this turn expects the session to expose (empty when no tools). */
  get exposedTools(): AgyAcpBrokerTool[] {
    return agyAcpBrokerCatalog(this.batchTool);
  }

  get pendingToolCallIds(): string[] {
    return this.continuation ? this.continuation.openAiToolCalls.map((call) => call.id) : [];
  }

  start(): void {
    if (this.phase !== "created") return;
    this.phase = "running";
    this.stopRetryWatch =
      this.options.supervisor.onUpstreamRetry?.((retry) => this.onUpstreamRetry(retry)) ?? null;
    this.options.binding.setTurn({
      onCall: (name, args) => this.onBatchCall(name, args),
    });
    this.options.supervisor
      .prompt(this.options.sessionId, this.options.prompt, {
        signal: this.abort.signal,
        timeoutMs: this.options.promptTimeoutMs ?? DEFAULT_PROMPT_TIMEOUT_MS,
        onUpdate: (update) => this.onUpdate(update),
        onPermission: (toolCall) => {
          const approved = this.isOwnBatch(toolCall.rawInput);
          // Metadata only: tool arguments may carry user data.
          const meta = { title: toolCall.title, kind: toolCall.kind, phase: this.phase };
          if (approved) {
            log.debug("permission approved", meta);
          } else {
            this.legDenied += 1;
            // agy cancels the cascade after a denial; keep it visible in production logs.
            log.warn("agy tool permission denied", meta);
          }
          return approved;
        },
      })
      .then(
        (result) => {
          if (this.phase === "failed") return;
          if (!this.legHasText && !EXPLAINED_EMPTY_STOPS.has(result.stopReason)) {
            // A continuation leg may legitimately end quietly after its tools ran; a first leg
            // (reasoning at most) or a leg whose tool attempt was denied may not.
            if (!this.continued || this.legDenied > 0) {
              const error = emptyTurn(
                `stopReason=${result.stopReason || "none"} denied=${this.legDenied} ` +
                  `leg=${this.continued ? "continuation" : "first"}`
              );
              log.warn("agy turn ended without a response; failing it", { detail: error.detail });
              this.fail(error);
              return;
            }
          }
          this.finish();
          this.phase = "done";
          this.push({
            type: "done",
            stopReason: result.stopReason,
            usage: result.usage,
            ...(this.contextTokens > 0 ? { contextTokens: this.contextTokens } : {}),
          });
        },
        (error: unknown) => {
          if (this.phase === "failed") return;
          this.fail(this.phase === "awaiting_tools" ? continuationLost() : asBridgeError(error));
        }
      );
  }

  /** Yields events for one HTTP leg: until tool calls, completion, or failure. */
  async *nextLeg(signal?: AbortSignal | null): AsyncGenerator<AgyAcpTurnEvent> {
    if (this.legActive) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP conversation already has an active request",
        "agy_acp_invalid_turn_state",
        409
      );
    }
    this.legActive = true;
    const onAbort = () => {
      if (this.phase === "running") {
        this.fail(
          new AgyAcpBridgeError("Antigravity ACP request was cancelled", "agy_acp_cancelled", 499)
        );
      }
    };
    if (signal?.aborted) onAbort();
    else signal?.addEventListener("abort", onAbort, { once: true });
    try {
      while (true) {
        const event = this.events.shift();
        if (!event) {
          await new Promise<void>((resolve) => {
            this.wake = resolve;
          });
          continue;
        }
        if (event.type !== "text" && event.type !== "reasoning") {
          // Release the leg before yielding a terminal event: a consumer may stop
          // iterating right after it, leaving this generator suspended forever.
          this.legActive = false;
          yield event;
          return;
        }
        yield event;
      }
    } finally {
      signal?.removeEventListener("abort", onAbort);
      this.legActive = false;
    }
  }

  submitToolResults(results: AgyAcpToolResultInput[]): void {
    if (this.phase === "failed") throw this.failure ?? continuationLost();
    const continuation = this.continuation;
    if (this.phase !== "awaiting_tools" || !continuation) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP conversation is not waiting for client tool results",
        "agy_acp_invalid_turn_state",
        409
      );
    }
    if (this.options.supervisor.generation !== this.continuationGeneration) {
      const error = continuationLost();
      this.fail(error);
      throw error;
    }
    const pending = new Set(this.pendingToolCallIds);
    for (const result of results) {
      if (!pending.has(result.toolCallId) || typeof result.content !== "string") {
        throw new AgyAcpBridgeError(
          "Antigravity ACP received an invalid client tool result",
          "agy_acp_invalid_tool_result",
          422
        );
      }
    }
    const provided = new Set(results.map((result) => result.toolCallId));
    if ([...pending].some((id) => !provided.has(id))) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP needs a result for every pending client tool call",
        "agy_acp_missing_tool_results",
        422
      );
    }
    this.phase = "running";
    this.quotaChains.clear();
    this.continued = true;
    this.legHasText = false;
    this.legLead = "";
    this.legDenied = 0;
    for (const result of results) {
      continuation.acceptResult(result.toolCallId, result.content, this.continuationGeneration);
    }
  }

  cancel(error?: AgyAcpBridgeError): void {
    if (this.phase === "done" || this.phase === "failed") return;
    this.fail(
      error ??
        new AgyAcpBridgeError("Antigravity ACP request was cancelled", "agy_acp_cancelled", 499)
    );
  }

  private isOwnBatch(rawInput: unknown): boolean {
    if (!this.batchTool || !(this.phase === "running" || this.isRetryWhileAwaiting())) {
      return false;
    }
    try {
      validateAgyAcpBatchCalls(rawInput, this.allowedTools(), this.options.parallelToolCalls);
      return true;
    } catch {
      return false;
    }
  }

  /** The tool catalog the generated batch schema exposes (after tool_choice filtering). */
  private allowedTools(): unknown[] {
    const tools = Array.isArray(this.options.tools) ? this.options.tools : [];
    const variants = asRecord(asRecord(asRecord(this.batchTool?.inputSchema).properties).calls);
    const names = new Set(
      (asRecord(variants.items).oneOf as JsonRecord[] | undefined)?.map((variant) => variant.title)
    );
    return tools.filter((tool) => names.has(asRecord(asRecord(tool).function).name));
  }

  /**
   * agy abandons an MCP call after ~3 minutes and the model submits the batch again, while the
   * client is still running the first one (prod 2026-12-16). That call is approved and joins the
   * pending batch instead of cancelling the cascade.
   */
  private isRetryWhileAwaiting(): boolean {
    return this.phase === "awaiting_tools" && this.continuation !== null;
  }

  private async onBatchCall(name: string, args: unknown): Promise<AgyAcpBrokerCallResult> {
    const pending = this.continuation;
    if (this.isRetryWhileAwaiting() && pending && name === this.batchTool?.name) {
      try {
        validateAgyAcpBatchCalls(args, this.allowedTools(), this.options.parallelToolCalls);
      } catch {
        return { text: "Client tools are not available right now.", isError: true };
      }
      log.info("agy re-submitted the pending client tool batch; joining it");
      return this.awaitBatch(pending);
    }
    if (this.phase !== "running" || !this.batchTool || name !== this.batchTool.name) {
      return { text: "Client tools are not available right now.", isError: true };
    }
    let calls;
    try {
      calls = validateAgyAcpBatchCalls(args, this.allowedTools(), this.options.parallelToolCalls);
    } catch {
      this.invalidBatches += 1;
      if (this.invalidBatches > (this.options.maxInvalidBatches ?? DEFAULT_MAX_INVALID_BATCHES)) {
        this.fail(
          new AgyAcpBridgeError(
            "Antigravity ACP produced an invalid client tool batch",
            "agy_acp_invalid_tool_batch",
            502
          )
        );
      }
      return {
        text:
          "Invalid submit_tool_batch input: every call needs a known tool name and arguments " +
          "matching that tool's schema. Correct the batch and submit it again.",
        isError: true,
      };
    }

    this.continuationGeneration = this.options.supervisor.generation;
    const continuation = new AgyAcpToolContinuation({
      calls,
      generation: this.continuationGeneration,
      idFactory: this.options.idFactory ?? defaultToolCallId,
      timeoutMs: this.options.toolTimeoutMs ?? DEFAULT_TOOL_TIMEOUT_MS,
    });
    this.continuation = continuation;
    this.phase = "awaiting_tools";
    this.push({ type: "tool_calls", toolCalls: continuation.openAiToolCalls });
    return this.awaitBatch(continuation);
  }

  private async awaitBatch(continuation: AgyAcpToolContinuation): Promise<AgyAcpBrokerCallResult> {
    try {
      const batch = await continuation.result;
      return {
        text: JSON.stringify({
          results: batch.results.map((result) => ({ name: result.name, content: result.content })),
        }),
        isError: false,
      };
    } catch (error) {
      this.fail(asBridgeError(error));
      return { text: "The client tool batch did not complete.", isError: true };
    } finally {
      if (this.continuation === continuation) this.continuation = null;
    }
  }

  /**
   * Retry lines carry no session id, so a chain is attributed to every running turn that has
   * produced no model output since the chain's first attempt. Output from a turn proves that
   * turn is not the one stuck retrying, and clears its candidates.
   */
  private onUpstreamRetry(retry: AgyAcpUpstreamRetry): void {
    if (this.phase !== "running" || retry.httpStatus !== 429) return;
    if (retry.attempt === 1) {
      this.quotaChains.add(retry.chain);
      return;
    }
    if (retry.attempt < QUOTA_FAILED_ATTEMPTS || !this.quotaChains.has(retry.chain)) return;
    const error = new AgyAcpBridgeError(
      "Antigravity quota is exhausted for this account and model; try again later",
      "agy_acp_quota_exhausted",
      429
    );
    error.detail = `HTTP ${retry.httpStatus} ${retry.reason}, attempt ${retry.attempt}`;
    log.warn("agy is retrying an upstream quota error; failing the turn", { detail: error.detail });
    this.fail(error);
  }

  private onUpdate(update: JsonRecord): void {
    const kind = update.sessionUpdate;
    if (kind === "usage_update") {
      // agy 1.5.x: `used` is the context the next model call sends, of `size` (the window).
      const used =
        typeof update.used === "number" && Number.isFinite(update.used) ? update.used : 0;
      if (used > this.contextTokens) this.contextTokens = Math.floor(used);
      return;
    }
    if (
      kind === "agent_message_chunk" ||
      kind === "agent_thought_chunk" ||
      kind === "tool_call" ||
      kind === "tool_call_update"
    ) {
      this.quotaChains.clear();
    }
    if (kind === "tool_call" || kind === "tool_call_update") {
      log.debug(`agy ${String(kind)}`, {
        title: update.title,
        kind: update.kind,
        status: update.status,
      });
      return;
    }
    const content = asRecord(update.content);
    const text = content.type === "text" && typeof content.text === "string" ? content.text : "";
    if (!text) return;
    if (kind === "agent_message_chunk") {
      if (!this.legHasText) {
        const opening = this.legLead + text;
        if (!opening.trim()) {
          this.legLead = opening;
          return;
        }
        this.legLead = "";
        if (isAgyQuotaNotice(opening)) {
          const error = new AgyAcpBridgeError(
            "Antigravity quota is exhausted for this account and model; try again later",
            "agy_acp_quota_exhausted",
            429
          );
          error.detail = opening.trim().slice(0, 300);
          log.warn("agy answered with its quota notice; failing the turn", {
            detail: error.detail,
          });
          this.fail(error);
          return;
        }
        this.legHasText = true;
        this.push({ type: "text", text: opening });
        return;
      }
      this.push({ type: "text", text });
    } else if (kind === "agent_thought_chunk") this.push({ type: "reasoning", text });
  }

  private fail(error: AgyAcpBridgeError): void {
    if (this.phase === "done" || this.phase === "failed") return;
    this.phase = "failed";
    this.failure = error;
    this.continuation?.reject(error);
    this.finish();
    this.abort.abort();
    this.push({ type: "error", error });
  }

  private finish(): void {
    this.stopRetryWatch?.();
    this.stopRetryWatch = null;
    this.quotaChains.clear();
    this.options.binding.clearTurn();
  }

  private push(event: AgyAcpTurnEvent): void {
    this.events.push(event);
    const wake = this.wake;
    this.wake = null;
    wake?.();
  }
}
