/**
 * session-dedup compression engine (R11 / N2 / TO1)
 *
 * Content-addressed cross-turn deduplication, inspired by the TokenMizer
 * session-graph + line-dedup blueprint (arXiv 2606.06337) and sqz prior-art.
 *
 * Algorithm (two-pass, suffix-block content-addressed):
 *   Pass 1 — scan all non-system messages. For each message, enumerate suffix
 *             line blocks (lines[start..end-of-message]) that meet minBlockChars
 *             and minBlockLines. Number each block, equal text getting equal ids.
 *             Record the first message that owns each id.
 *   Pass 2 — for each non-system message (index i), find blocks whose id was
 *             first seen in a STRICTLY EARLIER message (index j < i). Replace the
 *             LONGEST such block's text with `[dedup:ref sha=<8hex>]`.
 *             First occurrence is always kept intact.
 *
 * Greedy, longest-first replacement: sort duplicate blocks by length descending;
 * replace the longest block first so shorter overlapping candidates are skipped.
 *
 * Conservative guards:
 *   - Never touch `role: "system"`.
 *   - Never touch multipart content parts other than `type: "text"`.
 *   - Only dedup blocks ≥ minBlockChars (default 80 chars) AND ≥ MIN_BLOCK_LINES lines.
 *   - First occurrence is ALWAYS kept intact; only later identical occurrences are replaced.
 *   - Never rewrite the current turn (messages after the last assistant message): the
 *     model must see what it just read or was just sent. It is deduped on a later turn.
 *
 * Reconstruction:
 *   Replace every `[dedup:ref sha=XXXXXXXX]` marker with the original block text
 *   from the reverse map attached as `__sessionDedupMap__` on the body object.
 */

import crypto from "node:crypto";
import { createCompressionStats } from "../../stats.ts";
import { runFuzzyPass } from "./fuzzy.ts";
import { callerSupportsCcrRetrieve } from "../ccr/protocolInstruction.ts";
import type {
  CompressionEngine,
  CompressionEngineApplyOptions,
  EngineConfigField,
  EngineValidationResult,
} from "../types.ts";
import type { CompressionResult } from "../../types.ts";

// ─── constants ────────────────────────────────────────────────────────────────

const ENGINE_ID = "session-dedup";
/** Minimum block character count to be a dedup candidate. */
const DEFAULT_MIN_BLOCK_CHARS = 80;
/** Minimum number of lines a block must span to be a dedup candidate. */
const MIN_BLOCK_LINES = 3;
/**
 * O(n²) guard for {@link findSuffixBlocks} (OOM incident): a single message with
 * thousands of lines otherwise generates one full-length suffix string PER line,
 * all retained at once. A real agent conversation embedding a large
 * line-numbered file view (e.g. a tool result pasting a multi-thousand-line
 * file back into the chat) drove ~1.7GB of live suffix strings and OOM-killed
 * the 2GB heap (heap snapshot confirmed 6801 `{ block }` objects). These bound
 * both the number of suffix starts scanned
 * and the total bytes of retained blocks, so memory is O(budget) instead of O(n²).
 * Dedup is best-effort — skipping the tail only forgoes some compression, never
 * changes output correctness.
 */
const MAX_SUFFIX_STARTS = 2000;
const MAX_TOTAL_BLOCK_BYTES = 8 * 1024 * 1024;

// ─── hash helper (SHA-256 prefix, collision-resistant) ───────────────────────

function hashBlock(text: string): string {
  // 24 hex / 96 bits — collision-resistant (a 32-bit djb2 could collide and make a
  // dedup marker reference the WRONG block). Pass 2 additionally verifies block
  // equality before substituting, so a collision can never cause corruption.
  return crypto.createHash("sha256").update(text).digest("hex").slice(0, 24);
}

// ─── suffix-block extraction ──────────────────────────────────────────────────

/**
 * For each starting line position, emit the suffix block `lines[start..end]`
 * (i.e. from `start` to the end of the line array). This ensures that any
 * multiline sub-content that appears verbatim in multiple messages is discoverable
 * regardless of what text precedes it in each message.
 *
 * Only emits blocks that meet minBlockChars AND have at least MIN_BLOCK_LINES lines.
 * Uses a seen-set to deduplicate identical suffix blocks.
 */
function findSuffixBlocks(
  lines: string[],
  minBlockChars: number
): Array<{ block: string; startLine: number }> {
  const n = lines.length;
  const seen = new Set<string>();
  const results: Array<{ block: string; startLine: number }> = [];

  // O(n²) guard (#OOM): cap the number of suffix starts and the total retained
  // block bytes so a huge message can't materialize thousands of full-length
  // suffix strings at once. See MAX_SUFFIX_STARTS / MAX_TOTAL_BLOCK_BYTES.
  const maxStarts = Math.min(n, MAX_SUFFIX_STARTS);
  let totalBlockBytes = 0;
  for (let start = 0; start < maxStarts; start++) {
    const block = lines.slice(start).join("\n");
    const blockLines = n - start;
    if (blockLines >= MIN_BLOCK_LINES && block.length >= minBlockChars && !seen.has(block)) {
      seen.add(block);
      results.push({ block, startLine: start });
      totalBlockBytes += block.length;
      if (totalBlockBytes >= MAX_TOTAL_BLOCK_BYTES) break;
    }
  }
  return results;
}

// ─── suffix index (cross-message dedup) ──────────────────────────────────────

interface SuffixStart {
  /** Equal suffix text always has an equal id, across every text of one call. */
  id: number | string;
  /** Character offset of the suffix in its text. */
  offset: number;
}

/**
 * Hard cap on the lines (all texts together) that {@link indexSuffixes} numbers, whatever the
 * estimate says: it keeps up to two Map entries per line, and a V8 Map holds at most 2^24.
 * Above the cap {@link hashSuffixes} always runs. That can block for many seconds, as every
 * such request did before the index existed.
 */
const MAX_INDEXED_LINES = 2_500_000;

/** Measured costs in ns, for {@link pickSuffixScan}. Only their ratios matter. */
const INDEX_NS_PER_LINE = 1_000;
const INDEX_NS_PER_LONG_LINE_CHAR = 6;
const HASH_NS_PER_BLOCK = 2_000;
const HASH_NS_PER_CHAR = 4;
const HASH_NS_PER_JOINED_LINE = 30;
const HASH_NS_PER_LINE = 100;

/** Ids never exceed MAX_INDEXED_LINES, so a packed (rest, line) pair is a safe integer. */
const SUFFIX_ID_BASE = 2 ** 26;

/**
 * V8 hashes a longer string by its length alone, so many long lines of one length would turn
 * every Map lookup into a comparison with all of them.
 */
const MAX_LINE_KEY_CHARS = 16_383;

/**
 * Estimates both scans from line offsets alone, without splitting or hashing. The limits of
 * {@link findSuffixBlocks} hold per text, so its cost grows with the number of texts as well:
 * a line count by itself cannot tell which scan is faster.
 */
export function pickSuffixScan(texts: string[], minBlockChars: number): "index" | "hash" {
  let totalLines = 0;
  let indexNs = 0;
  let hashNs = 0;
  for (const text of texts) {
    let lines = 0;
    let starts = 0;
    let blockChars = 0;
    for (let offset = 0; offset <= text.length; lines++) {
      if (totalLines + lines >= MAX_INDEXED_LINES) return "hash";
      const blockLength = text.length - offset;
      if (
        starts === lines && // no earlier start was refused
        starts < MAX_SUFFIX_STARTS &&
        blockLength >= minBlockChars &&
        blockChars < MAX_TOTAL_BLOCK_BYTES
      ) {
        starts++;
        blockChars += blockLength;
      }
      const newline = text.indexOf("\n", offset);
      const end = newline === -1 ? text.length : newline;
      if (end - offset > MAX_LINE_KEY_CHARS)
        indexNs += (end - offset) * INDEX_NS_PER_LONG_LINE_CHAR;
      offset = end + 1;
    }
    totalLines += lines;
    indexNs += lines * INDEX_NS_PER_LINE;
    const joinedLines = starts * lines - (starts * (starts - 1)) / 2;
    hashNs +=
      lines * HASH_NS_PER_LINE +
      starts * HASH_NS_PER_BLOCK +
      blockChars * HASH_NS_PER_CHAR +
      joinedLines * HASH_NS_PER_JOINED_LINE;
  }
  return indexNs <= hashNs ? "index" : "hash";
}

/** Map key of a long line. UTF-16 bytes: UTF-8 encodes every lone surrogate the same way. */
function longLineKey(line: string): string {
  const digest = crypto.createHash("sha256").update(Buffer.from(line, "utf16le")).digest("hex");
  return `${line.length}:${digest}`;
}

/**
 * Number the suffix blocks of every text without building them. A suffix is its first line
 * plus the suffix after it, so walking the lines backwards and numbering each (line, rest)
 * pair gives equal suffixes equal ids in O(text). Joining and hashing every suffix instead
 * is quadratic in the lines of a message and blocked the event loop for seconds.
 *
 * Returns, per text, the same candidates in the same order as {@link findSuffixBlocks}
 * (longest first, same MAX_SUFFIX_STARTS / MAX_TOTAL_BLOCK_BYTES limits).
 */
function indexSuffixes(texts: string[], minBlockChars: number): SuffixStart[][] {
  const lineIds = new Map<string, number>();
  const longLineIds = new Map<string, number>();
  const suffixIds = new Map<number, number>();

  const lineIdOf = (line: string): number => {
    const isLong = line.length > MAX_LINE_KEY_CHARS;
    const ids = isLong ? longLineIds : lineIds;
    const key = isLong ? longLineKey(line) : line;
    let id = ids.get(key);
    if (id === undefined) {
      id = lineIds.size + longLineIds.size + 1;
      ids.set(key, id);
    }
    return id;
  };

  return texts.map((text) => {
    const lines = text.split("\n");
    const ids = new Array<number>(lines.length);
    let id = 0; // the empty suffix
    for (let i = lines.length - 1; i >= 0; i--) {
      const pair = id * SUFFIX_ID_BASE + lineIdOf(lines[i]);
      id = suffixIds.get(pair) ?? suffixIds.size + 1;
      suffixIds.set(pair, id);
      ids[i] = id;
    }

    const starts: SuffixStart[] = [];
    const maxStarts = Math.min(lines.length - MIN_BLOCK_LINES + 1, MAX_SUFFIX_STARTS);
    let offset = 0;
    let totalBlockBytes = 0;
    for (let start = 0; start < maxStarts; start++) {
      const blockLength = text.length - offset;
      if (blockLength < minBlockChars) break; // later suffixes are shorter still
      starts.push({ id: ids[start], offset });
      totalBlockBytes += blockLength;
      if (totalBlockBytes >= MAX_TOTAL_BLOCK_BYTES) break;
      offset += lines[start].length + 1;
    }
    return starts;
  });
}

/** The same candidates as {@link indexSuffixes}, found by joining and hashing each block. */
function hashSuffixes(texts: string[], minBlockChars: number): SuffixStart[][] {
  return texts.map((text) =>
    findSuffixBlocks(text.split("\n"), minBlockChars).map(({ block }) => ({
      id: hashBlock(block),
      offset: text.length - block.length,
    }))
  );
}

// ─── two-pass dedup on message texts ─────────────────────────────────────────

/**
 * Deduplicates repeated lines within a single message (intra-message dedup).
 * Replaces repeated suffix blocks with markers.
 */
function countLiteralOccurrences(text: string, needle: string): number {
  if (!needle) return 0;
  let count = 0;
  let offset = 0;
  while (true) {
    const idx = text.indexOf(needle, offset);
    if (idx === -1) return count;
    count++;
    offset = idx + needle.length;
  }
}

function replaceLiteralOccurrencesAfterFirst(
  text: string,
  needle: string,
  replacement: string
): string {
  if (!needle) return text;
  const first = text.indexOf(needle);
  if (first === -1) return text;

  let result = text.slice(0, first + needle.length);
  let offset = first + needle.length;

  while (true) {
    const idx = text.indexOf(needle, offset);
    if (idx === -1) {
      result += text.slice(offset);
      return result;
    }
    result += text.slice(offset, idx) + replacement;
    offset = idx + needle.length;
  }
}

function dedupeWithinMessage(
  text: string,
  minBlockChars: number
): { deduped: string; changed: boolean } {
  const lines = text.split("\n");
  const blocks = findSuffixBlocks(lines, minBlockChars);

  if (blocks.length < 2) return { deduped: text, changed: false };

  // Find the most common block (likely candidate for intra-message dedup).
  const blockFreq = new Map<string, number>();
  for (const { block } of blocks) {
    blockFreq.set(block, (blockFreq.get(block) || 0) + 1);
  }

  // Sort by frequency descending, then by length descending (prefer replacing more common, longer blocks first).
  const sortedBlocks = [...blocks].sort((a, b) => {
    const freqDiff = (blockFreq.get(b.block) || 0) - (blockFreq.get(a.block) || 0);
    return freqDiff !== 0 ? freqDiff : b.block.length - a.block.length;
  });

  let result = text;
  let changed = false;

  for (const { block } of sortedBlocks) {
    // Only dedup blocks that appear 2+ times in the text. Use literal indexOf
    // scanning instead of compiling the whole block into a RegExp: remembered
    // JSON/tool blobs can be hundreds of KB and V8 rejects such regex sources
    // with "Regular expression too large".
    const occurrences = countLiteralOccurrences(result, block);
    if (occurrences < 2) continue;

    const sha = hashBlock(block);
    const marker = `[dedup:ref sha=${sha}]`;
    // Replace ALL occurrences except the first (keep the original once).
    result = replaceLiteralOccurrencesAfterFirst(result, block, marker);
    changed = true;
  }

  return { deduped: result, changed };
}

/**
 * Runs two-pass dedup over an ordered list of (msgIdx, text) pairs.
 * Returns the replaced texts for duplicate messages, a reverse map, and a count.
 */
function dedupMessageTexts(
  msgTexts: Array<{ msgIdx: number; messageIndex: number; text: string }>,
  minBlockChars: number,
  currentTurnStart: number
): {
  deduped: Map<number, string>;
  dedupCount: number;
} {
  const deduped = new Map<number, string>();
  let dedupCount = 0;

  // Single-message case: apply intra-message dedup.
  if (msgTexts.length === 1) {
    const { text, msgIdx, messageIndex } = msgTexts[0];
    if (messageIndex >= currentTurnStart) {
      return { deduped, dedupCount };
    }
    const { deduped: dedupedText, changed } = dedupeWithinMessage(text, minBlockChars);
    if (changed) {
      deduped.set(msgIdx, dedupedText);
      dedupCount++;
    }
    return { deduped, dedupCount };
  }

  // Multi-message case: apply cross-turn dedup.
  // Pass 1: number every suffix block and record the first message that owns each one.
  const texts = msgTexts.map(({ text }) => text);
  const listSuffixes =
    pickSuffixScan(texts, minBlockChars) === "index" ? indexSuffixes : hashSuffixes;
  const suffixes = listSuffixes(texts, minBlockChars);
  const firstOwner = new Map<SuffixStart["id"], { slot: number; offset: number }>();
  suffixes.forEach((starts, slot) => {
    for (const { id, offset } of starts) {
      if (!firstOwner.has(id)) firstOwner.set(id, { slot, offset });
    }
  });

  // Pass 2: for each message, find the longest block FIRST seen in an earlier message.
  // The current turn is never rewritten: a re-read tool result replaced by a marker
  // reads to the model as a lost read, and it reads the file again another way.
  msgTexts.forEach(({ msgIdx, messageIndex, text }, slot) => {
    if (messageIndex >= currentTurnStart) return;
    // Starts are in text order, so the first match is the longest block. Comparing the text
    // guards against a hash collision substituting a marker for the wrong block.
    const duplicate = suffixes[slot].find(({ id, offset }) => {
      const owner = firstOwner.get(id);
      if (!owner || owner.slot >= slot) return false;
      return texts[owner.slot].slice(owner.offset) === text.slice(offset);
    });
    if (!duplicate) return;

    const block = text.slice(duplicate.offset);
    // The same lines can also occur earlier in this message; the first occurrence is replaced.
    const idx = text.indexOf(block);
    const marker = `[dedup:ref sha=${hashBlock(block)}]`;
    deduped.set(msgIdx, text.slice(0, idx) + marker + text.slice(idx + block.length));
    dedupCount++;
  });

  return { deduped, dedupCount };
}

// ─── message array processing ─────────────────────────────────────────────────

type MessageLike = {
  role?: string;
  content?: string | Array<Record<string, unknown>>;
  [key: string]: unknown;
};

/**
 * Text-bearing slots in a message: string content, top-level text parts, and
 * Anthropic `tool_result` content (a string or inner text blocks).
 */
function collectTextSlots(msg: MessageLike): string[] {
  if (typeof msg.content === "string") return [msg.content];
  if (!Array.isArray(msg.content)) return [];
  const texts: string[] = [];
  for (const part of msg.content) {
    if (part["type"] === "text" && typeof part["text"] === "string") {
      texts.push(part["text"]);
      continue;
    }
    if (part["type"] !== "tool_result") continue;
    const inner = part["content"];
    if (typeof inner === "string") {
      texts.push(inner);
    } else if (Array.isArray(inner)) {
      for (const block of inner) {
        if (block["type"] === "text" && typeof block["text"] === "string") {
          texts.push(block["text"]);
        }
      }
    }
  }
  return texts;
}

/**
 * Rebuild a message applying dedup replacements keyed by the slot order used by
 * {@link collectTextSlots}.
 */
function applyTextSlots(
  msg: MessageLike,
  baseKey: number,
  deduped: Map<number, string>
): MessageLike {
  if (typeof msg.content === "string") {
    const replacement = deduped.get(baseKey + 1);
    return replacement !== undefined ? { ...msg, content: replacement } : { ...msg };
  }
  if (!Array.isArray(msg.content)) return { ...msg };

  let slot = 0;
  let changed = false;
  const newContent = msg.content.map((part) => {
    if (part["type"] === "text" && typeof part["text"] === "string") {
      slot++;
      const replacement = deduped.get(baseKey + slot);
      if (replacement !== undefined) {
        changed = true;
        return { ...part, text: replacement };
      }
      return part;
    }
    if (part["type"] !== "tool_result") return part;
    const inner = part["content"];
    if (typeof inner === "string") {
      slot++;
      const replacement = deduped.get(baseKey + slot);
      if (replacement !== undefined) {
        changed = true;
        return { ...part, content: replacement };
      }
      return part;
    }
    if (!Array.isArray(inner)) return part;
    let innerChanged = false;
    const newInner = inner.map((block) => {
      if (block["type"] !== "text" || typeof block["text"] !== "string") return block;
      slot++;
      const replacement = deduped.get(baseKey + slot);
      if (replacement !== undefined) {
        innerChanged = true;
        return { ...block, text: replacement };
      }
      return block;
    });
    if (!innerChanged) return part;
    changed = true;
    return { ...part, content: newInner };
  });
  return changed ? { ...msg, content: newContent } : { ...msg };
}

/**
 * Calculates the start index of the current turn (messages after the last assistant message).
 * If no assistant message is present, returns 0 (the entire conversation is the current turn).
 */
function calculateCurrentTurnStart(messages: MessageLike[]): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i]?.role === "assistant") {
      return i + 1;
    }
  }
  return 0;
}

/**
 * Process messages: collect text content, run two-pass dedup, apply results.
 */
function processMessages(
  messages: MessageLike[],
  minBlockChars: number,
  currentTurnStart: number
): { messages: MessageLike[]; dedupCount: number } {
  // Collect (msgIdx, text) for non-system messages, including Anthropic tool_result text.
  // For multipart, index each text-bearing slot separately.
  const msgTexts: Array<{ msgIdx: number; messageIndex: number; text: string }> = [];

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === "system") continue;
    const slots = collectTextSlots(msg);
    for (let s = 0; s < slots.length; s++) {
      // Composite key: i * 100000 + s + 1 (stride leaves room for 100k slots).
      msgTexts.push({ msgIdx: i * 100000 + s + 1, messageIndex: i, text: slots[s] });
    }
  }

  if (msgTexts.length === 0) {
    return { messages, dedupCount: 0 };
  }

  const { deduped, dedupCount } = dedupMessageTexts(msgTexts, minBlockChars, currentTurnStart);

  if (dedupCount === 0) {
    return { messages, dedupCount: 0 };
  }

  const result = messages.map((msg, i) => {
    if (msg.role === "system") return { ...msg };

    return applyTextSlots(msg, i * 100000, deduped);
  });

  return { messages: result, dedupCount };
}

// ─── schema & validation ──────────────────────────────────────────────────────

const SESSION_DEDUP_SCHEMA: EngineConfigField[] = [
  {
    key: "enabled",
    type: "boolean",
    label: "Enabled",
    defaultValue: true,
  },
  {
    key: "minBlockChars",
    type: "number",
    label: "Minimum block characters",
    description: "Minimum character count for a suffix block to be a dedup candidate.",
    defaultValue: DEFAULT_MIN_BLOCK_CHARS,
    min: 1,
    max: 100000,
  },
  {
    key: "fuzzy",
    type: "boolean",
    label: "Fuzzy near-duplicate dedup",
    description:
      "Opt-in: replace whole messages ~85%+ similar to an earlier one with a recoverable CCR marker.",
    defaultValue: false,
  },
];

function validateSessionDedupConfig(config: Record<string, unknown>): EngineValidationResult {
  const errors: string[] = [];
  if (config["enabled"] !== undefined && typeof config["enabled"] !== "boolean") {
    errors.push("enabled must be a boolean");
  }
  if (config["minBlockChars"] !== undefined) {
    const v = config["minBlockChars"];
    if (typeof v !== "number" || !Number.isFinite(v) || v < 1) {
      errors.push("minBlockChars must be a positive number");
    }
  }
  if (config["fuzzy"] !== undefined) {
    const f = config["fuzzy"];
    if (typeof f === "object" && f !== null) {
      const fe = (f as Record<string, unknown>)["enabled"];
      if (fe !== undefined && typeof fe !== "boolean")
        errors.push("fuzzy.enabled must be a boolean");
    } else if (typeof f !== "boolean") {
      errors.push("fuzzy must be an object { enabled } or a boolean");
    }
  }
  return { valid: errors.length === 0, errors };
}

// ─── engine export ────────────────────────────────────────────────────────────

export const sessionDedupEngine: CompressionEngine = {
  id: ENGINE_ID,
  name: "Session Dedup",
  description:
    "Content-addressed cross-turn deduplication: replaces repeated multi-line blocks " +
    "with short reference markers (R11/N2/TO1, TokenMizer blueprint).",
  icon: "content_copy",
  targets: ["messages"],
  stackable: true,
  // stackPriority 3 = runs BEFORE lite (5), caveman (20), aggressive (30), ultra (40).
  // Dedup first so downstream engines operate on already-deduplicated content.
  stackPriority: 3,
  metadata: {
    id: ENGINE_ID,
    name: "Session Dedup",
    description:
      "Content-addressed cross-turn deduplication: replaces repeated multi-line blocks with short reference markers.",
    inputScope: "messages",
    targetLatencyMs: 1,
    supportsPreview: true,
    stable: true,
  },

  apply(body: Record<string, unknown>, options?: CompressionEngineApplyOptions): CompressionResult {
    const stepConfig = options?.stepConfig ?? {};

    if (stepConfig["enabled"] === false) {
      return { body, compressed: false, stats: null };
    }

    const minBlockChars =
      typeof stepConfig["minBlockChars"] === "number"
        ? (stepConfig["minBlockChars"] as number)
        : DEFAULT_MIN_BLOCK_CHARS;

    const messages = body["messages"];
    if (!Array.isArray(messages) || messages.length === 0) {
      return { body, compressed: false, stats: null };
    }

    const currentTurnStart = calculateCurrentTurnStart(messages as MessageLike[]);

    const start = performance.now();
    const { messages: exactMessages, dedupCount } = processMessages(
      messages as MessageLike[],
      minBlockChars,
      currentTurnStart
    );

    const { messages: finalMessages, fuzzyCount } = runFuzzyPass(
      exactMessages,
      stepConfig,
      minBlockChars,
      options?.principalId,
      callerSupportsCcrRetrieve(body),
      currentTurnStart
    );

    if (dedupCount + fuzzyCount === 0) {
      return { body, compressed: false, stats: null };
    }

    const newBody: Record<string, unknown> = { ...body, messages: finalMessages };
    const durationMs = Math.round(performance.now() - start);
    const techniques = ["session-dedup"];
    if (fuzzyCount > 0) techniques.push("fuzzy-dedup");
    const rules: string[] = [];
    if (dedupCount > 0) rules.push(`deduplicated-${dedupCount}-blocks`);
    if (fuzzyCount > 0) rules.push(`fuzzy-${fuzzyCount}-blocks`);
    const stats = createCompressionStats(body, newBody, "stacked", techniques, rules, durationMs);
    return { body: newBody, compressed: true, stats };
  },

  compress(body: Record<string, unknown>, config?: Record<string, unknown>): CompressionResult {
    return this.apply(body, { stepConfig: config ?? {} });
  },

  getConfigSchema(): EngineConfigField[] {
    return SESSION_DEDUP_SCHEMA;
  },

  validateConfig(config: Record<string, unknown>): EngineValidationResult {
    return validateSessionDedupConfig(config);
  },
};
