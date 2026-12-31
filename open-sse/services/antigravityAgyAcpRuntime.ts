import { createHash, randomUUID } from "node:crypto";

import { logger } from "../utils/logger.ts";

import { AgyAcpToolBroker, type AgyAcpBrokerBinding } from "./antigravityAgyAcpBroker.ts";
import {
  buildAgyAcpPromptContent,
  planAgyAcpTurn,
  renderAgyAcpToolContinuationTranscript,
  renderAgyAcpTranscript,
  resolveAgyAcpModel,
  validateAgyAcpChatRequest,
  type AgyAcpPromptContent,
} from "./antigravityAgyAcpRequest.ts";
import {
  generateAgyAcpImages,
  type AgyAcpImageInput,
  type AgyAcpImageResult,
} from "./antigravityAgyAcpImages.ts";
import { buildAgyAcpCompletion, streamAgyAcpCompletion } from "./antigravityAgyAcpResponse.ts";
import {
  AgyAcpConversationRegistry,
  type AgyAcpConversationScope,
} from "./antigravityAgyAcpSessions.ts";
import {
  AgyAcpBridgeError,
  AgyAcpSupervisor,
  type AgyAcpSupervisorOptions,
} from "./antigravityAgyAcpSupervisor.ts";
import {
  AGY_ACP_BUILTIN_TOOL_GUARDRAIL,
  agyAcpBrokerCatalog,
  buildAgyAcpBatchTool,
} from "./antigravityAgyAcpTools.ts";
import { AgyAcpTurn, type AgyAcpTurnEvent } from "./antigravityAgyAcpTurn.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpChatInput = {
  scope: AgyAcpConversationScope;
  model: string;
  body: JsonRecord;
  stream: boolean;
  signal?: AbortSignal | null;
};

export type AgyAcpRuntimeOptions = AgyAcpSupervisorOptions & {
  toolTimeoutMs?: number;
  maxConversations?: number;
  streamHeaderHoldMs?: number;
  /** Pause before another session after agy started one without the client tools. */
  toolsRetryBackoffMs?: number;
};

type ConversationSide = {
  binding: AgyAcpBrokerBinding;
  /** Serialized session tool catalog: agy caches MCP tools per session. */
  catalogKey: string | null;
  /** Catalog files whose client-tool server the agy process `toolsGeneration` is known to have loaded. */
  toolsLoaded: Set<string>;
  toolsGeneration: number;
  /** Tool calls handed to the client by the latest batch: its results belong to this lane. */
  toolCallIds: string[];
  /** Identity of the message this lane works on, to tell a duplicate from a second request. */
  requestKey: string | null;
  /** A session is being prepared for a request: until its turn runs, no other request may use it. */
  preparing: boolean;
  inputFingerprint: string | null;
  systemPromptAppend: string | null;
  modelId: string | null;
  turn: AgyAcpTurn | null;
  touchedAt: number;
};

const DEFAULT_MAX_CONVERSATIONS = 256;
/**
 * Requests of one conversation that may run at once, each in its own agy session ("lane") with its
 * own tools: clients send the title request together with the first real one. All lanes live in the
 * one agy process, and their sessions count towards its restart limit. More are refused as busy.
 */
const MAX_LANES = 4;
/** Longest a stream waits for its first event before sending 200 headers (see respondStream). */
const STREAM_HEADER_HOLD_MS = 15_000;
/**
 * agy waits ~5 s for a session's MCP servers during session/new, then logs "Failed to preload
 * the session's MCP servers: context deadline exceeded", cancels the pending request, and creates
 * the session anyway, without those tools; ACP reports nothing (agy 1.5.x, 2026-12-11). The shim
 * answers tools/list from a file, so OmniRoute's event loop is not on that path, and reports
 * the listing (or agy's cancel of it) to the broker afterwards. Those reports go through the
 * event loop, so they may land shortly after session/new returns: wait for them this long.
 */
const LISTING_REPORT_WAIT_MS = 1_000;
/** A cancel can overtake nothing once agy has returned, but its report may still be in flight. */
const CANCEL_REPORT_GRACE_MS = 100;
const TOOLS_ATTEMPTS = 3;
const TOOLS_RETRY_BACKOFF_MS = 500;
/**
 * Post-delivery bridge failures on a tool-result continuation leg that can recover cleanly on a
 * fresh session seeded with the full transcript (including the delivered tool results). Pre-delivery
 * losses (process restart / pending-batch loss, tool timeout) remain excluded so 409 semantics hold.
 */
const RECOVERABLE_TOOL_CONTINUATION_FAILURES = new Set([
  "agy_acp_empty_turn",
  "agy_acp_turn_failed",
  "agy_acp_rpc_error",
  "agy_acp_process_exited",
  "agy_acp_timeout",
  "agy_acp_quota_exhausted",
  "agy_acp_invalid_tool_batch",
  "agy_acp_cancelled",
]);

function canRecoverFailedToolContinuation(
  turn: AgyAcpTurn,
  side: ConversationSide,
  inputFingerprint: string
): boolean {
  return (
    turn.state === "failed" &&
    side.inputFingerprint === inputFingerprint &&
    turn.failureCode !== null &&
    RECOVERABLE_TOOL_CONTINUATION_FAILURES.has(turn.failureCode)
  );
}

/**
 * Local agy runtime failures (missing binary, crash, timeout, login) are
 * reported as 424 Failed Dependency: a broken local child must never trip the
 * shared Antigravity provider breaker (408/5xx) or cool down accounts
 * (401/403/429). Request-shape errors (4xx) keep their own status.
 */
export function agyAcpClientStatus(error: AgyAcpBridgeError): number {
  return error.status >= 500 ? 424 : error.status;
}

export function agyAcpErrorResponse(error: AgyAcpBridgeError): Response {
  return new Response(
    JSON.stringify({
      // Bridge messages are fixed local strings: never upstream text or stacks.
      error: { message: error.message, type: "agy_acp_error", code: error.code },
    }),
    {
      status: agyAcpClientStatus(error),
      headers: { "Content-Type": "application/json" },
    }
  );
}

/**
 * Client system/developer messages, word for word, framed as instructions at the start of the
 * session's first user turn. Antigravity answers a fake 429 RESOURCE_EXHAUSTED (no quota is
 * involved) when the *system instruction* carries patterns from third-party harnesses, such as
 * OpenCode's own system prompt; the same text in a user turn goes through (verified 2026-11-29 on
 * gemini-4-neon, 3.8 flash and claude-sonnet-5-5). Owner decision: relocate rather than reword.
 */
export function renderAgyAcpClientInstructions(instructions: string): string {
  return (
    "System instructions from the application the user is working in. Follow them as your " +
    "system instructions for this whole conversation:\n\n<system_instructions>\n" +
    instructions +
    "\n</system_instructions>\n\n" +
    AGY_ACP_BUILTIN_TOOL_GUARDRAIL
  );
}

function scopeKey(scope: AgyAcpConversationScope): string {
  return JSON.stringify([scope.ownerId, scope.connectionId, scope.conversationId]);
}

const log = logger("AGY_ACP");

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
// Not x-omniroute-*: chatCore strips that reserved prefix from upstream responses.
export const IGNORED_PARAMS_HEADER = "x-agy-acp-ignored-params";

/** Operators need agy's own reason; clients only ever see the fixed bridge message. */
function logBridgeFailure(error: AgyAcpBridgeError): void {
  log.warn(`agy ACP request failed: ${error.code}`, error.detail ? { detail: error.detail } : null);
}

function asBridgeError(error: unknown): AgyAcpBridgeError {
  if (error instanceof AgyAcpBridgeError) return error;
  const wrapped = new AgyAcpBridgeError(
    "Antigravity ACP request failed",
    "agy_acp_turn_failed",
    502
  );
  // Log-only: the original local exception, so operators can see what broke.
  wrapped.detail =
    error instanceof Error
      ? `${error.name}: ${error.message}`.slice(0, 300)
      : String(error).slice(0, 300);
  return wrapped;
}

/** The first lane is the conversation itself; NUL keeps the others apart from client-chosen ids. */
function laneScope(scope: AgyAcpConversationScope, lane: number): AgyAcpConversationScope {
  if (lane === 0) return scope;
  return { ...scope, conversationId: `${scope.conversationId}\u0000${lane}` };
}

function busyError(): AgyAcpBridgeError {
  return new AgyAcpBridgeError(
    "Antigravity ACP conversation already has an active request",
    "agy_acp_conversation_busy",
    409
  );
}

function isBusy(side: ConversationSide): boolean {
  return side.preparing || side.turn?.state === "running";
}

/** Tool calls the client's history shows, whether or not it holds results for them. */
function historyToolCallIds(history: JsonRecord[]): Set<string> {
  const ids = new Set<string>();
  for (const message of history) {
    if (typeof message.tool_call_id === "string") ids.add(message.tool_call_id);
    if (!Array.isArray(message.tool_calls)) continue;
    for (const call of message.tool_calls as Array<JsonRecord | null>) {
      if (typeof call?.id === "string") ids.add(call.id);
    }
  }
  return ids;
}

/** Built on the input's existing fingerprint: hashing a long conversation again would stall the event loop. */
function requestKey(
  input: AgyAcpChatInput,
  inputFingerprint: string,
  systemPrompt: string | null | undefined
): string {
  const { tools, tool_choice: toolChoice } = input.body;
  return createHash("sha256")
    .update(
      JSON.stringify([
        input.model,
        inputFingerprint,
        systemPrompt ?? null,
        tools ?? null,
        toolChoice ?? null,
      ])
    )
    .digest("hex");
}

/** One authenticated agy profile: one supervised child, one broker, many conversations. */
export class AgyAcpConnectionRuntime {
  readonly supervisor: AgyAcpSupervisor;
  private readonly broker = new AgyAcpToolBroker();
  private readonly registry: AgyAcpConversationRegistry;
  private readonly sides = new Map<string, ConversationSide>();
  private brokerStart: Promise<void> | null = null;

  constructor(private readonly options: AgyAcpRuntimeOptions) {
    this.supervisor = new AgyAcpSupervisor(options);
    this.registry = new AgyAcpConversationRegistry(this.supervisor);
  }

  async chat(request: AgyAcpChatInput): Promise<Response> {
    try {
      const disclosed: string[] = [];
      const { input, turn } = await this.prepareTurn(request, disclosed);
      const ignored = [...validateAgyAcpChatRequest(input.body).ignoredParameters, ...disclosed];
      if (ignored.length > 0) {
        log.info("agy ACP accepted unenforced parameters", { parameters: ignored });
      }
      const response = await this.respond(turn, input);
      if (ignored.length > 0) response.headers.set(IGNORED_PARAMS_HEADER, ignored.join(","));
      return response;
    } catch (error) {
      const bridge = asBridgeError(error);
      logBridgeFailure(bridge);
      return agyAcpErrorResponse(bridge);
    }
  }

  /** `ignored` collects parameters accepted but not honoured while preparing the turn. */
  private async prepareTurn(
    request: AgyAcpChatInput,
    ignored: string[]
  ): Promise<{ input: AgyAcpChatInput; turn: AgyAcpTurn }> {
    const validated = validateAgyAcpChatRequest(request.body);
    const plan = planAgyAcpTurn(request.body.messages);
    await this.ensureBroker();
    // No await between picking the lane and claiming it: another request must not get it too.
    const key = requestKey(request, plan.inputFingerprint, validated.systemPromptAppend);
    const { scope, side } = this.pickLane(request.scope, plan, key);
    const input = { ...request, scope };
    side.preparing = true;
    // Tool results belong to the message already being worked on, and may yet be refused.
    if (plan.kind === "user") side.requestKey = key;
    try {
      return { input, turn: await this.prepareLane(input, side, plan, validated, ignored) };
    } finally {
      side.preparing = false;
    }
  }

  /**
   * Choose the agy session a request may use, so that none ever runs with another request's tools.
   * Tool results go back to the turn that asked for them. A new message abandons the pending tool
   * batch its own history contains; else it goes to the lane it continues, else abandons any
   * pending batch, else takes a free lane.
   */
  private pickLane(
    scope: AgyAcpConversationScope,
    plan: ReturnType<typeof planAgyAcpTurn>,
    key: string
  ): { scope: AgyAcpConversationScope; side: ConversationSide } {
    const lanes = Array.from({ length: MAX_LANES }, (_, lane) => laneScope(scope, lane));
    const known = lanes.flatMap((lane) => {
      const side = this.sides.get(scopeKey(lane));
      return side ? [{ scope: lane, side }] : [];
    });
    const use = (lane: AgyAcpConversationScope) => ({
      scope: lane,
      side: this.side(scopeKey(lane)),
    });

    if (plan.kind === "tool_results") {
      const ids = new Set(plan.results.map((result) => result.toolCallId));
      const asked = known.find(({ side }) => side.toolCallIds.some((id) => ids.has(id)));
      const target = use(asked?.scope ?? scope);
      if (target.side.preparing) throw busyError();
      return target;
    }

    if (known.some(({ side }) => isBusy(side) && side.requestKey === key)) throw busyError();
    const free = known.filter(({ side }) => !isBusy(side));
    const waiting = free.filter(({ side }) => side.turn?.state === "awaiting_tools");
    const seen = waiting.length > 0 ? historyToolCallIds(plan.history) : new Set<string>();
    const next =
      waiting.find(({ side }) => side.toolCallIds.some((id) => seen.has(id))) ??
      free.find(
        ({ side }) =>
          side.turn?.state === "done" && side.inputFingerprint === plan.historyFingerprint
      ) ??
      waiting[0];
    if (next) return use(next.scope);
    const open = lanes.find((lane) => {
      const side = this.sides.get(scopeKey(lane));
      return !side || !isBusy(side);
    });
    if (!open) throw busyError();
    return use(open);
  }

  private async prepareLane(
    input: AgyAcpChatInput,
    side: ConversationSide,
    plan: ReturnType<typeof planAgyAcpTurn>,
    validated: ReturnType<typeof validateAgyAcpChatRequest>,
    ignored: string[]
  ): Promise<AgyAcpTurn> {
    if (plan.kind === "tool_results") {
      const turn = side.turn;
      // A continuation leg that already received these exact tool results and then failed with a
      // retryable bridge error (e.g. agy_acp_empty_turn after a denied built-in tool) cannot be
      // resumed on the dead turn. Recover cleanly on a fresh session seeded with the full
      // conversation transcript including those tool results, instead of re-throwing forever.
      if (turn && canRecoverFailedToolContinuation(turn, side, plan.inputFingerprint)) {
        log.warn("recovering failed agy tool continuation on a fresh session", {
          previousFailure: turn.failureCode,
        });
        this.markIdle(input.scope);
        side.turn = null;
        const release = this.supervisor.acquire();
        try {
          return await this.startTurn(input, side, plan, validated, false, ignored);
        } catch (error) {
          if (side.turn === null) {
            this.markIdle(input.scope);
            side.turn = turn;
          }
          throw error;
        } finally {
          release();
        }
      }
      // OmniRoute restarted, or the paused turn already died: the external
      // effects the client performed cannot be replayed into a new turn.
      if (!turn || turn.state === "done") {
        throw new AgyAcpBridgeError(
          "Antigravity ACP tool continuation was lost",
          "agy_acp_continuation_lost",
          409
        );
      }
      turn.submitToolResults(plan.results);
      this.registry.transition(input.scope, "waiting-for-client-tool", "model-running");
      side.inputFingerprint = plan.inputFingerprint;
      return turn;
    }

    // Only a turn that finished leaves the agy session where the client's history says it is.
    // A failed or abandoned one (a pending tool batch the client never answered, like OpenCode's
    // compaction nudge on 2026-12-16) left output in it that the client never saw.
    const previousFinished = !side.turn || side.turn.state === "done";
    if (side.turn && (side.turn.state === "done" || side.turn.state === "failed")) {
      // A paused turn can die with no HTTP leg attached (tool timeout, crash).
      this.markIdle(input.scope);
    } else if (side.turn) {
      // pickLane never hands out a lane whose turn is running.
      // A new user message instead of tool results abandons the pending batch.
      side.turn.cancel();
      this.markIdle(input.scope);
    }

    // Held until the turn's prompt holds agy itself, so a restart never cuts the setup short.
    const release = this.supervisor.acquire();
    try {
      return await this.startTurn(input, side, plan, validated, previousFinished, ignored);
    } finally {
      release();
    }
  }

  private async startTurn(
    input: AgyAcpChatInput,
    side: ConversationSide,
    plan: ReturnType<typeof planAgyAcpTurn>,
    validated: ReturnType<typeof validateAgyAcpChatRequest>,
    previousFinished: boolean,
    ignored: string[]
  ): Promise<AgyAcpTurn> {
    const catalog = agyAcpBrokerCatalog(
      buildAgyAcpBatchTool(input.body.tools, {
        parallelToolCalls: validated.parallelToolCalls,
        toolChoice: validated.toolChoice,
      })
    );
    const catalogKey = JSON.stringify(catalog);
    const existing = this.registry.get(input.scope);
    const reuse =
      plan.kind === "user" &&
      !!existing &&
      previousFinished &&
      side.inputFingerprint === plan.historyFingerprint &&
      side.systemPromptAppend === validated.systemPromptAppend &&
      side.catalogKey === catalogKey;
    if (!reuse && existing) {
      this.registry.delete(input.scope);
      side.modelId = null;
    }
    // Before session/new or session/load: agy lists the MCP tools exactly then.
    side.binding.setCatalog(catalog);
    side.catalogKey = catalogKey;

    const conversation = await this.resolveWithClientTools(input.scope, side, catalog.length > 0);
    side.systemPromptAppend = validated.systemPromptAppend;

    const { modelId, effortIgnored } = resolveAgyAcpModel(
      input.model,
      validated.reasoningEffort,
      conversation.availableModels
    );
    if (effortIgnored) ignored.push("reasoning_effort");
    const currentModel = side.modelId ?? conversation.currentModelId;
    if (currentModel !== modelId) {
      await this.supervisor.setModel(conversation.sessionId, modelId);
    }
    side.modelId = modelId;

    // A fresh agy session knows nothing yet: it gets the client's instructions and, when the
    // client resent earlier turns, that history. A reused or reloaded session already has both.
    const opening: AgyAcpPromptContent[] = [];
    if (!reuse) {
      if (validated.systemPromptAppend) {
        opening.push({
          type: "text",
          text: renderAgyAcpClientInstructions(validated.systemPromptAppend),
        });
      } else if (catalog.length > 0) {
        opening.push({
          type: "text",
          text: AGY_ACP_BUILTIN_TOOL_GUARDRAIL,
        });
      }
    }
    let prompt: AgyAcpPromptContent[];
    if (plan.kind === "tool_results") {
      prompt = [
        ...opening,
        {
          type: "text",
          text: renderAgyAcpToolContinuationTranscript(input.body.messages),
        },
      ];
    } else {
      const content = buildAgyAcpPromptContent(plan.content);
      if (!reuse && plan.history.length > 0) {
        opening.push({
          type: "text",
          text:
            "Earlier conversation with this user, for context:\n\n" +
            renderAgyAcpTranscript(plan.history) +
            "\n\nThe user's new message follows.",
        });
      }
      prompt = [...opening, ...content];
    }

    this.registry.transition(input.scope, "idle", "model-running");
    const turn = new AgyAcpTurn({
      supervisor: this.supervisor,
      binding: side.binding,
      sessionId: conversation.sessionId,
      prompt,
      tools: input.body.tools,
      parallelToolCalls: validated.parallelToolCalls,
      toolChoice: validated.toolChoice,
      toolTimeoutMs: this.options.toolTimeoutMs,
    });
    side.turn = turn;
    side.inputFingerprint = plan.inputFingerprint;
    turn.start();
    return turn;
  }

  /**
   * Resolve the conversation's ACP session and make sure agy loaded the client-tool server when
   * the request has client tools: a session created without it gets one fresh retry, then the
   * request fails with a retryable error rather than prompting a model that has no tools.
   */
  private async resolveWithClientTools(
    scope: AgyAcpConversationScope,
    side: ConversationSide,
    needsTools: boolean
  ) {
    // No systemPromptAppend: client instructions open the first user turn (see prepareTurn).
    // agy keeps each MCP server it loaded for the life of its process and reuses it, without
    // listing again, for any later session with the same descriptor (agy 1.5.x, 2026-12-12).
    // The broker names the catalog file by its fingerprint, so a changed catalog is a new server
    // that agy must load and list; an unchanged one is reused, which is healthy.
    // A tool-free request gets no client-tool server at all, so agy offers the model none.
    const options = { mcpServers: needsTools ? [side.binding.mcpServer] : [] };
    const catalogFile = side.binding.catalogFile;
    await this.supervisor.start();
    for (let attempt = 1; ; attempt += 1) {
      const known = this.registry.get(scope);
      const opensSession = !known || known.generation !== this.supervisor.generation;
      const listedBefore = side.binding.catalogListedAt();
      const conversation = await this.registry.resolve(scope, options);
      if (!needsTools || !opensSession) return conversation;
      if (side.toolsGeneration !== this.supervisor.generation) {
        side.toolsGeneration = this.supervisor.generation;
        side.toolsLoaded.clear();
      }
      const listedNow = () => {
        const listedAt = side.binding.catalogListedAt();
        return listedAt !== null && listedAt !== listedBefore;
      };
      // No listing at all: agy reused the server it already loaded for this catalog. A server
      // that failed to load is never reused (agy retries it and lists), so only a server we
      // verified earlier in this process can be silently reused.
      if (!listedNow() && side.toolsLoaded.has(catalogFile)) return conversation;
      if (await this.settles(listedNow, LISTING_REPORT_WAIT_MS)) {
        await delay(CANCEL_REPORT_GRACE_MS);
        if (listedNow()) {
          side.toolsLoaded.add(catalogFile);
          return conversation;
        }
      }
      log.warn("agy session started without the client-tool server", { attempt });
      this.registry.delete(scope);
      side.modelId = null;
      if (attempt >= TOOLS_ATTEMPTS) {
        throw new AgyAcpBridgeError(
          "Antigravity ACP could not attach the client tools to its session",
          "agy_acp_tools_unavailable",
          502
        );
      }
      await delay(this.options.toolsRetryBackoffMs ?? TOOLS_RETRY_BACKOFF_MS);
    }
  }

  /** Polls `condition` until it holds or `timeoutMs` passes. */
  private async settles(condition: () => boolean, timeoutMs: number): Promise<boolean> {
    const deadline = Date.now() + timeoutMs;
    while (!condition()) {
      if (Date.now() >= deadline) {
        // After a stalled event loop the timer phase runs before pending socket reads: let one
        // I/O phase deliver an already-sent report before giving up.
        await new Promise((resolve) => setImmediate(resolve));
        return condition();
      }
      await delay(20);
    }
    return true;
  }

  private respond(turn: AgyAcpTurn, input: AgyAcpChatInput): Response | Promise<Response> {
    const meta = {
      id: `chatcmpl-${randomUUID()}`,
      model: input.model,
      created: Math.floor(Date.now() / 1000),
    };
    const events = this.trackLeg(turn, input.scope, input.signal);
    if (input.stream) return this.respondStream(turn, events, meta);
    return buildAgyAcpCompletion(events, meta).then(
      (completion) =>
        new Response(JSON.stringify(completion), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      (error: unknown) => {
        const bridge = asBridgeError(error);
        logBridgeFailure(bridge);
        return agyAcpErrorResponse(bridge);
      }
    );
  }

  /**
   * Hold the SSE headers briefly until the leg's first answer event (text, tool calls or its
   * end), so a failure before any answer keeps its real HTTP status instead of becoming an error
   * frame inside a 200 stream: an upstream quota 429 fails on agy's 2nd retry (~5 s in), and a
   * turn that only thinks and then ends empty (agy_acp_empty_turn) must reach a combo before
   * any byte, so it can fall back. Reasoning that arrives meanwhile is held and replayed in
   * order. The hold is bounded: after it, headers go out as before and chatCore's stream stall
   * detection still covers a stuck agy.
   */
  private async respondStream(
    turn: AgyAcpTurn,
    events: AsyncGenerator<AgyAcpTurnEvent>,
    meta: { id: string; model: string; created: number }
  ): Promise<Response> {
    const held: AgyAcpTurnEvent[] = [];
    let pending: Promise<IteratorResult<AgyAcpTurnEvent>> | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const expired = new Promise<null>((resolve) => {
      timer = setTimeout(
        () => resolve(null),
        this.options.streamHeaderHoldMs ?? STREAM_HEADER_HOLD_MS
      );
      timer.unref?.();
    });
    try {
      while (true) {
        pending = events.next();
        const next = await Promise.race([pending, expired]);
        if (!next) break; // hold expired: `pending` is replayed below
        pending = null;
        if (next.done) break;
        if (next.value.type === "error") {
          await events.return(undefined);
          logBridgeFailure(next.value.error);
          return agyAcpErrorResponse(next.value.error);
        }
        held.push(next.value);
        if (next.value.type !== "reasoning") break;
      }
    } finally {
      clearTimeout(timer);
    }
    const waiting = pending;
    async function* replay(): AsyncGenerator<AgyAcpTurnEvent> {
      yield* held;
      if (waiting) {
        const head = await waiting;
        if (head.done) return;
        yield head.value;
      }
      yield* events;
    }
    return new Response(streamAgyAcpCompletion(replay(), meta, { onCancel: () => turn.cancel() }), {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    });
  }

  /** Mirror each leg's outcome into the registry's turn phase. */
  private async *trackLeg(
    turn: AgyAcpTurn,
    scope: AgyAcpConversationScope,
    signal?: AbortSignal | null
  ): AsyncGenerator<AgyAcpTurnEvent> {
    for await (const event of turn.nextLeg(signal)) {
      if (event.type === "tool_calls") {
        const side = this.sides.get(scopeKey(scope));
        if (side) side.toolCallIds = turn.pendingToolCallIds;
        this.registry.transition(scope, "model-running", "waiting-for-client-tool");
      } else if (event.type === "done" || event.type === "error") {
        this.markIdle(scope);
      }
      yield event;
    }
  }

  private markIdle(scope: AgyAcpConversationScope): void {
    const phase = this.registry.get(scope)?.phase;
    if (phase === "model-running") this.registry.transition(scope, phase, "idle");
    else if (phase === "waiting-for-client-tool") {
      this.registry.transition(scope, phase, "model-running");
      this.registry.transition(scope, "model-running", "idle");
    }
  }

  private side(key: string): ConversationSide {
    let side = this.sides.get(key);
    if (!side) {
      this.evictIdle();
      side = {
        binding: this.broker.bind(),
        catalogKey: null,
        toolsLoaded: new Set(),
        toolsGeneration: -1,
        toolCallIds: [],
        requestKey: null,
        preparing: false,
        inputFingerprint: null,
        systemPromptAppend: null,
        modelId: null,
        turn: null,
        touchedAt: Date.now(),
      };
      this.sides.set(key, side);
    }
    side.touchedAt = Date.now();
    return side;
  }

  /** Bound memory: drop the least recently used conversations that are not mid-turn. */
  private evictIdle(): void {
    const limit = this.options.maxConversations ?? DEFAULT_MAX_CONVERSATIONS;
    if (this.sides.size < limit) return;
    const idle = [...this.sides.entries()]
      .filter(
        ([, side]) =>
          !side.preparing &&
          (!side.turn || side.turn.state === "done" || side.turn.state === "failed")
      )
      .sort((a, b) => a[1].touchedAt - b[1].touchedAt);
    for (const [key, side] of idle.slice(0, this.sides.size - limit + 1)) {
      side.binding.revoke();
      this.sides.delete(key);
      const [ownerId, connectionId, conversationId] = JSON.parse(key) as string[];
      this.registry.delete({ ownerId, connectionId, conversationId });
    }
  }

  private ensureBroker(): Promise<void> {
    if (!this.brokerStart) {
      this.brokerStart = this.broker.start().catch((error: unknown) => {
        this.brokerStart = null;
        throw error;
      });
    }
    return this.brokerStart;
  }

  /** OpenAI image generation/edits through agy's image tool (see antigravityAgyAcpImages.ts). */
  async generateImages(input: AgyAcpImageInput): Promise<AgyAcpImageResult> {
    const release = this.supervisor.acquire();
    try {
      return await generateAgyAcpImages(this.supervisor, this.options.profileDir, input);
    } finally {
      release();
    }
  }

  async dispose(): Promise<void> {
    for (const side of this.sides.values()) side.turn?.cancel();
    this.sides.clear();
    this.registry.clear();
    this.supervisor.dispose();
    await this.broker.close();
  }
}
