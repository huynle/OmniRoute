import type { ResolvedComboTarget } from "./types.ts";

type JsonRecord = Record<string, unknown>;

export type ToolContinuationScope = {
  ownerId: string;
  conversationId: string;
};

export type ToolContinuationOwner = {
  comboName: string;
  modelStr: string;
  provider: string;
  connectionId: string;
  toolCallIds: string[];
  expiresAt: number;
};

const TTL_MS = 45 * 60_000;
const MAX_OWNERS = 1_000;
const owners = new Map<string, ToolContinuationOwner>();

function record(value: unknown): JsonRecord | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : null;
}

function key(scope: ToolContinuationScope, comboName: string): string {
  return JSON.stringify([scope.ownerId, scope.conversationId, comboName]);
}

function prune(now = Date.now()): void {
  for (const [ownerKey, owner] of owners) {
    if (owner.expiresAt <= now) owners.delete(ownerKey);
  }
  while (owners.size > MAX_OWNERS) {
    const oldest = owners.keys().next().value as string | undefined;
    if (!oldest) break;
    owners.delete(oldest);
  }
}

function responseToolCallIds(body: JsonRecord): string[] {
  const ids: string[] = [];
  const collectFunctionCall = (value: unknown): void => {
    const item = record(value);
    if (item?.type !== "function_call") return;
    const id =
      typeof item.call_id === "string"
        ? item.call_id
        : typeof item.id === "string"
          ? item.id
          : null;
    if (id) ids.push(id);
  };
  const content = Array.isArray(body.content) ? body.content : [];
  for (const block of content) {
    const item = record(block);
    if (item?.type === "tool_use" && typeof item.id === "string") ids.push(item.id);
  }
  const choices = Array.isArray(body.choices) ? body.choices : [];
  for (const choice of choices) {
    const choiceRecord = record(choice);
    const message = record(choiceRecord?.message);
    const delta = record(choiceRecord?.delta);
    const toolCalls = [
      ...(Array.isArray(message?.tool_calls) ? message.tool_calls : []),
      ...(Array.isArray(delta?.tool_calls) ? delta.tool_calls : []),
    ];
    for (const toolCall of toolCalls) {
      const item = record(toolCall);
      if (typeof item?.id === "string") ids.push(item.id);
    }
  }
  const contentBlock = record(body.content_block);
  if (contentBlock?.type === "tool_use" && typeof contentBlock.id === "string") {
    ids.push(contentBlock.id);
  }
  const output = Array.isArray(body.output) ? body.output : [];
  for (const itemValue of output) collectFunctionCall(itemValue);
  collectFunctionCall(body.item);
  const responseOutput = record(body.response)?.output;
  if (Array.isArray(responseOutput)) {
    for (const itemValue of responseOutput) collectFunctionCall(itemValue);
  }
  return [...new Set(ids)];
}

function requestToolResultIds(body: JsonRecord): string[] {
  const ids: string[] = [];
  const messages = Array.isArray(body.messages) ? body.messages : [];
  const lastMessage = record(messages.at(-1));
  if (lastMessage?.role === "tool") {
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = record(messages[index]);
      if (message?.role !== "tool") break;
      if (typeof message.tool_call_id === "string") ids.push(message.tool_call_id);
    }
  } else if (lastMessage?.role === "user") {
    const content = Array.isArray(lastMessage.content) ? lastMessage.content : [];
    for (const blockValue of content) {
      const block = record(blockValue);
      if (block?.type === "tool_result" && typeof block.tool_use_id === "string") {
        ids.push(block.tool_use_id);
      }
    }
  }
  const input = Array.isArray(body.input) ? body.input : [];
  for (let index = input.length - 1; index >= 0; index -= 1) {
    const item = record(input[index]);
    if (item?.type !== "function_call_output") break;
    if (item?.type === "function_call_output" && typeof item.call_id === "string") {
      ids.push(item.call_id);
    }
  }
  return [...new Set(ids)];
}

export function getToolContinuationOwner(args: {
  scope?: ToolContinuationScope | null;
  comboName: string;
  body: JsonRecord;
}): ToolContinuationOwner | null {
  prune();
  if (!args.scope) return null;
  const owner = owners.get(key(args.scope, args.comboName));
  if (!owner) return null;
  const submitted = new Set(requestToolResultIds(args.body));
  return owner.toolCallIds.some((id) => submitted.has(id)) ? owner : null;
}

export function applyToolContinuationOwner(
  targets: ResolvedComboTarget[],
  owner: ToolContinuationOwner
): ResolvedComboTarget[] {
  return targets.flatMap((target) => {
    if (target.modelStr !== owner.modelStr || target.provider !== owner.provider) return [];
    if (target.connectionId && target.connectionId !== owner.connectionId) return [];
    if (
      target.allowedConnectionIds?.length &&
      !target.allowedConnectionIds.includes(owner.connectionId)
    ) {
      return [];
    }
    return [
      {
        ...target,
        connectionId: owner.connectionId,
        allowedConnectionIds: [owner.connectionId],
        executionKey: target.connectionId
          ? target.executionKey
          : `${target.executionKey}|tool-continuation|${owner.connectionId}`,
      },
    ];
  });
}

export async function recordToolContinuationOutcome(args: {
  scope?: ToolContinuationScope | null;
  comboName: string;
  body: JsonRecord;
  response: Response;
  modelStr: string;
  provider: string;
  connectionId: string | null;
}): Promise<Response> {
  if (!args.scope || !args.connectionId) return args.response;
  const ownerKey = key(args.scope, args.comboName);
  const matchedOwner = getToolContinuationOwner({
    scope: args.scope,
    comboName: args.comboName,
    body: args.body,
  });
  const contentType = args.response.headers.get("content-type")?.toLowerCase() ?? "";
  const save = (toolCallIds: string[]): void => {
    if (toolCallIds.length === 0) {
      if (matchedOwner) owners.delete(ownerKey);
      return;
    }
    const now = Date.now();
    owners.set(ownerKey, {
      comboName: args.comboName,
      modelStr: args.modelStr,
      provider: args.provider,
      connectionId: args.connectionId as string,
      toolCallIds: [...new Set(toolCallIds)],
      expiresAt: now + TTL_MS,
    });
    prune(now);
  };
  if (contentType.includes("text/event-stream") && args.response.body) {
    const decoder = new TextDecoder();
    let buffer = "";
    const ids: string[] = [];
    const scan = (text: string, flush: boolean): void => {
      buffer += text;
      const lines = buffer.split(/\r?\n/);
      buffer = flush ? "" : (lines.pop() ?? "");
      for (const line of lines) {
        const data = line.startsWith("data:") ? line.slice(5).trim() : "";
        if (!data || data === "[DONE]") continue;
        try {
          ids.push(...responseToolCallIds(record(JSON.parse(data)) ?? {}));
        } catch {
          // A partial or non-JSON SSE field carries no ownership information.
        }
      }
    };
    const tracked = args.response.body.pipeThrough(
      new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
          scan(decoder.decode(chunk, { stream: true }), false);
          controller.enqueue(chunk);
        },
        flush() {
          scan(decoder.decode(), true);
          save(ids);
        },
      })
    );
    return new Response(tracked, {
      status: args.response.status,
      statusText: args.response.statusText,
      headers: args.response.headers,
    });
  }
  if (!contentType.includes("application/json")) return args.response;
  let responseBody: JsonRecord | null = null;
  try {
    responseBody = record(await args.response.clone().json());
  } catch {
    return args.response;
  }
  if (responseBody) save(responseToolCallIds(responseBody));
  return args.response;
}

export function clearToolContinuationOwnersForTests(): void {
  owners.clear();
}
