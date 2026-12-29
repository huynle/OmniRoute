import Ajv, { type AnySchema, type ValidateFunction } from "ajv";

import { AgyAcpBridgeError } from "./antigravityAgyAcpSupervisor.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpToolCall = {
  name: string;
  arguments: JsonRecord;
};

export type AgyAcpBatchTool = {
  name: "submit_tool_batch";
  description: string;
  inputSchema: JsonRecord;
};

export type AgyAcpOpenAiToolCall = {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
};

export type AgyAcpToolBatchResult = {
  results: Array<{
    toolCallId: string;
    name: string;
    content: string;
  }>;
};

type NormalizedTool = {
  name: string;
  description?: string;
  parameters: JsonRecord;
  validate: ValidateFunction<unknown>;
};

const MAX_TOOLS = 100;
const MAX_TOOL_RESULT_CHARS = 1024 * 1024;
const ajv = new Ajv({
  allErrors: false,
  strict: false,
  validateFormats: false,
});

function asRecord(value: unknown): JsonRecord | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : null;
}

function invalidCatalog(): never {
  throw new AgyAcpBridgeError(
    "Antigravity ACP received an invalid client tool catalog",
    "agy_acp_invalid_tool_catalog",
    422
  );
}

function invalidBatch(): never {
  throw new AgyAcpBridgeError(
    "Antigravity ACP produced an invalid client tool batch",
    "agy_acp_invalid_tool_batch",
    502
  );
}

function isSafeToolName(name: string): boolean {
  if (!name || name.length > 64) return false;
  for (let index = 0; index < name.length; index += 1) {
    const code = name.charCodeAt(index);
    const allowed =
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122) ||
      (code >= 48 && code <= 57) ||
      code === 45 ||
      code === 95;
    if (!allowed) return false;
  }
  return true;
}

function normalizeTools(tools: unknown): NormalizedTool[] {
  if (!Array.isArray(tools) || tools.length === 0) return [];
  if (tools.length > MAX_TOOLS) invalidCatalog();
  const normalized: NormalizedTool[] = [];
  const names = new Set<string>();
  for (const candidate of tools) {
    const tool = asRecord(candidate);
    const fn = asRecord(tool?.function);
    const name = typeof fn?.name === "string" ? fn.name : "";
    if (!fn || tool?.type !== "function" || !isSafeToolName(name) || names.has(name)) {
      invalidCatalog();
    }
    names.add(name);
    const parameters = asRecord(fn.parameters) || {
      type: "object",
      properties: {},
      additionalProperties: false,
    };
    let validate: ValidateFunction<unknown>;
    try {
      validate = ajv.compile(parameters as AnySchema);
    } catch {
      invalidCatalog();
    }
    normalized.push({
      name,
      description: typeof fn.description === "string" ? fn.description : undefined,
      parameters,
      validate: validate!,
    });
  }
  return normalized;
}

function readNamedToolChoice(toolChoice: unknown): string | null {
  const choice = asRecord(toolChoice);
  const fn = asRecord(choice?.function);
  return choice?.type === "function" && typeof fn?.name === "string" ? fn.name : null;
}

export const AGY_ACP_BUILTIN_TOOL_GUARDRAIL =
  "Tool execution rules: Never call built-in `run_command`, `write_file`, `edit_file`, or " +
  "`search_web`, and never inspect `<appDataDir>/mcp/*` schema files — every client tool schema " +
  "is already declared in `submit_tool_batch`, and built-in shell/write/search tools are denied " +
  "and abort the turn. If a `submit_tool_batch` response is truncated to a " +
  "`.system_generated/steps/<n>/output.txt` file, read it ONLY with built-in `read_file` " +
  "(`StartLine`/`EndLine`/`ByteOffset`) or re-fetch smaller slices via `submit_tool_batch` — " +
  "never use `run_command` (`python3`, `cat`, `jq`, etc.).";

function describeBatch(tools: NormalizedTool[]): string {
  const catalog = tools
    .map((tool) => `- ${tool.name}${tool.description ? `: ${tool.description}` : ""}`)
    .join("\n");
  return (
    "Call the user's tools. These are the ONLY tools for acting on the user's behalf:\n" +
    `${catalog}\n` +
    "To use any of them, call this tool with `calls`: one entry per call, each with the " +
    "tool `name` and its `arguments`. Put every independent call needed for this step in one " +
    "batch so they run together; you receive all results at once.\n" +
    AGY_ACP_BUILTIN_TOOL_GUARDRAIL
  );
}

export function buildAgyAcpBatchTool(
  tools: unknown,
  options: {
    parallelToolCalls: boolean;
    toolChoice?: unknown;
  }
): AgyAcpBatchTool | null {
  const normalized = normalizeTools(tools);
  if (normalized.length === 0 || options.toolChoice === "none") return null;
  const namedChoice = readNamedToolChoice(options.toolChoice);
  const selected = namedChoice
    ? normalized.filter((tool) => tool.name === namedChoice)
    : normalized;
  if (namedChoice && selected.length !== 1) {
    throw new AgyAcpBridgeError(
      "Antigravity ACP received an unknown named tool choice",
      "agy_acp_invalid_tool_choice",
      422
    );
  }

  const variants = selected.map((tool) => ({
    type: "object",
    title: tool.name,
    ...(tool.description ? { description: tool.description } : {}),
    properties: {
      name: { const: tool.name },
      arguments: tool.parameters,
    },
    required: ["name", "arguments"],
    additionalProperties: false,
  }));
  return {
    name: "submit_tool_batch",
    description: describeBatch(selected),
    inputSchema: {
      type: "object",
      properties: {
        calls: {
          type: "array",
          minItems: 1,
          maxItems: options.parallelToolCalls ? selected.length : 1,
          items: { oneOf: variants },
        },
      },
      required: ["calls"],
      additionalProperties: false,
    },
  };
}

/** Official agy adds a `toolSummary` string to every tool call's arguments. */
const AGY_TOOL_SUMMARY_KEY = "toolSummary";

function withoutAgyToolSummary(value: JsonRecord | null, keep = false): JsonRecord | null {
  if (!value || keep || !(AGY_TOOL_SUMMARY_KEY in value)) return value;
  const { [AGY_TOOL_SUMMARY_KEY]: _summary, ...rest } = value;
  void _summary;
  return rest;
}

export function validateAgyAcpBatchCalls(
  value: unknown,
  tools: unknown,
  parallelToolCalls: boolean
): AgyAcpToolCall[] {
  const normalized = normalizeTools(tools);
  const batch = withoutAgyToolSummary(asRecord(value));
  if (
    !batch ||
    Object.keys(batch).some((key) => key !== "calls") ||
    !Array.isArray(batch.calls) ||
    batch.calls.length === 0 ||
    batch.calls.length > normalized.length ||
    (!parallelToolCalls && batch.calls.length > 1)
  ) {
    invalidBatch();
  }
  const byName = new Map(normalized.map((tool) => [tool.name, tool]));
  return batch.calls.map((candidate) => {
    const call = asRecord(candidate);
    if (
      !call ||
      Object.keys(call).some((key) => key !== "name" && key !== "arguments") ||
      typeof call.name !== "string"
    ) {
      invalidBatch();
    }
    const tool = byName.get(call.name);
    // Strip agy's injected summary unless the client tool really declares that parameter.
    const declaresSummary = !!asRecord(tool?.parameters.properties)?.[AGY_TOOL_SUMMARY_KEY];
    const args = withoutAgyToolSummary(asRecord(call.arguments), declaresSummary);
    if (!tool || !args || !tool.validate(args)) invalidBatch();
    return { name: tool.name, arguments: args };
  });
}

type ContinuationOptions = {
  calls: AgyAcpToolCall[];
  generation: number;
  idFactory: () => string;
  timeoutMs: number;
};

type PendingToolCall = AgyAcpToolCall & {
  id: string;
  result?: string;
};

export class AgyAcpToolContinuation {
  readonly openAiToolCalls: AgyAcpOpenAiToolCall[];
  readonly result: Promise<AgyAcpToolBatchResult>;
  private readonly pending: PendingToolCall[];
  private readonly byId: Map<string, PendingToolCall>;
  private readonly timer: ReturnType<typeof setTimeout>;
  private resolveResult: (result: AgyAcpToolBatchResult) => void = () => {};
  private rejectResult: (error: AgyAcpBridgeError) => void = () => {};
  private settled = false;

  constructor(private readonly options: ContinuationOptions) {
    this.pending = options.calls.map((call) => ({
      ...call,
      id: options.idFactory(),
    }));
    this.byId = new Map(this.pending.map((call) => [call.id, call]));
    if (this.byId.size !== this.pending.length || this.pending.length === 0) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP could not allocate client tool call IDs",
        "agy_acp_invalid_tool_batch",
        502
      );
    }
    this.openAiToolCalls = this.pending.map((call) => ({
      id: call.id,
      type: "function",
      function: {
        name: call.name,
        arguments: JSON.stringify(call.arguments),
      },
    }));
    this.result = new Promise<AgyAcpToolBatchResult>((resolve, reject) => {
      this.resolveResult = resolve;
      this.rejectResult = reject;
    });
    this.result.catch(() => {});
    this.timer = setTimeout(() => {
      this.reject(
        new AgyAcpBridgeError(
          "Antigravity ACP client tool batch timed out",
          "agy_acp_tool_timeout",
          504
        )
      );
    }, options.timeoutMs);
  }

  acceptResult(toolCallId: string, content: string, generation: number): boolean {
    if (generation !== this.options.generation) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP tool continuation was lost after process restart",
        "agy_acp_continuation_lost",
        409
      );
    }
    const call = this.byId.get(toolCallId);
    if (!call || typeof content !== "string" || content.length > MAX_TOOL_RESULT_CHARS) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP received an invalid client tool result",
        "agy_acp_invalid_tool_result",
        422
      );
    }
    if (call.result !== undefined) {
      if (call.result !== content) {
        throw new AgyAcpBridgeError(
          "Antigravity ACP received conflicting client tool results",
          "agy_acp_conflicting_tool_result",
          409
        );
      }
      return this.settled;
    }
    call.result = content;
    if (this.pending.some((pending) => pending.result === undefined)) {
      return false;
    }
    this.settled = true;
    clearTimeout(this.timer);
    this.resolveResult({
      results: this.pending.map((pending) => ({
        toolCallId: pending.id,
        name: pending.name,
        content: pending.result!,
      })),
    });
    return true;
  }

  reject(error: AgyAcpBridgeError): void {
    if (this.settled) return;
    this.settled = true;
    clearTimeout(this.timer);
    this.rejectResult(error);
  }
}

/** The MCP catalog a session must expose for a generated batch tool (empty when none). */
export function agyAcpBrokerCatalog(
  batch: AgyAcpBatchTool | null
): Array<{ name: string; description?: string; inputSchema: JsonRecord }> {
  return batch
    ? [{ name: batch.name, description: batch.description, inputSchema: batch.inputSchema }]
    : [];
}
