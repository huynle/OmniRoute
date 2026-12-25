/**
 * Cross-message session-dedup must cost work linear in the text, and must keep the exact
 * output of the quadratic algorithm it replaced.
 *
 * The old code joined and SHA-256 hashed every line suffix of every message, twice, which
 * blocked the event loop for seconds on a large agent request. `referenceDedup` below is that
 * algorithm, kept only here as the oracle for the seeded comparison.
 *
 * Run: node --import tsx/esm --test tests/unit/compression/session-dedup-linear.test.ts
 */

import { describe, it, mock } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";

import {
  pickSuffixScan,
  sessionDedupEngine,
} from "../../../open-sse/services/compression/engines/session-dedup/index.ts";

type Part = { type: string; text?: string; content?: string | Part[]; [key: string]: unknown };
type Msg = { role: string; content: string | Part[] | null };

// Pinned on purpose: these are the engine's documented limits, not imports from it.
const MIN_BLOCK_LINES = 3;
const MAX_SUFFIX_STARTS = 2000;
const MAX_TOTAL_BLOCK_BYTES = 8 * 1024 * 1024;
const MAX_INDEXED_LINES = 2_500_000;
const MAX_LINE_KEY_CHARS = 16_383;

const MARKER = /\[dedup:ref sha=[0-9a-f]{24}\]/;
const sha24 = (text: string) => crypto.createHash("sha256").update(text).digest("hex").slice(0, 24);
const markerFor = (block: string) => `[dedup:ref sha=${sha24(block)}]`;

// ─── reference: the quadratic algorithm ───────────────────────────────────────

function referenceSuffixes(text: string, minBlockChars: number): string[] {
  const lines = text.split("\n");
  const blocks: string[] = [];
  let total = 0;
  for (let start = 0; start < Math.min(lines.length, MAX_SUFFIX_STARTS); start++) {
    const block = lines.slice(start).join("\n");
    if (lines.length - start < MIN_BLOCK_LINES || block.length < minBlockChars) continue;
    blocks.push(block);
    total += block.length;
    if (total >= MAX_TOTAL_BLOCK_BYTES) break;
  }
  return blocks;
}

/** Rewrites a copy of `messages`; needs two or more text slots (one slot is another path). */
function referenceDedup(messages: Msg[], minBlockChars: number): Msg[] {
  const out = structuredClone(messages);
  const slots: Array<{ message: number; text: string; set: (text: string) => void }> = [];
  out.forEach((msg, message) => {
    if (msg.role === "system") return;
    if (typeof msg.content === "string") {
      slots.push({ message, text: msg.content, set: (text) => (msg.content = text) });
      return;
    }
    for (const part of msg.content ?? []) {
      if (part.type === "text" && typeof part.text === "string") {
        slots.push({ message, text: part.text, set: (text) => (part.text = text) });
      }
      if (part.type !== "tool_result") continue;
      if (typeof part.content === "string") {
        slots.push({ message, text: part.content, set: (text) => (part.content = text) });
        continue;
      }
      for (const inner of part.content ?? []) {
        if (inner.type !== "text" || typeof inner.text !== "string") continue;
        slots.push({ message, text: inner.text, set: (text) => (inner.text = text) });
      }
    }
  });
  assert.ok(slots.length > 1, "the reference covers the multi-slot path only");

  const currentTurnStart = messages.findLastIndex((msg) => msg.role === "assistant") + 1;
  const firstOwner = new Map<string, number>();
  slots.forEach(({ text }, slot) => {
    for (const block of referenceSuffixes(text, minBlockChars)) {
      if (!firstOwner.has(block)) firstOwner.set(block, slot);
    }
  });
  slots.forEach(({ message, text, set }, slot) => {
    if (message >= currentTurnStart) return;
    // Suffixes come longest first, so the first owned one is the longest duplicate.
    const block = referenceSuffixes(text, minBlockChars).find(
      (candidate) => (firstOwner.get(candidate) as number) < slot
    );
    if (block === undefined) return;
    const at = text.indexOf(block);
    set(text.slice(0, at) + markerFor(block) + text.slice(at + block.length));
  });
  return out;
}

// ─── helpers ──────────────────────────────────────────────────────────────────

const CLOSE_TURN: Msg = { role: "assistant", content: null };

function run(messages: Msg[], minBlockChars = 80): { compressed: boolean; messages: Msg[] } {
  const input = structuredClone(messages);
  const result = sessionDedupEngine.apply({ messages: input }, { stepConfig: { minBlockChars } });
  assert.deepEqual(input, messages, "the input body must not be mutated");
  return { compressed: result.compressed, messages: result.body.messages as Msg[] };
}

/** Runs the engine, checks it against the reference, returns the rewritten messages. */
function runChecked(messages: Msg[], minBlockChars = 80): Msg[] {
  const actual = run(messages, minBlockChars);
  const expected = referenceDedup(messages, minBlockChars);
  assert.deepEqual(actual.messages, expected);
  assert.equal(actual.compressed, JSON.stringify(expected) !== JSON.stringify(messages));
  return actual.messages;
}

function numberedLines(count: number, tag: string, width = 0): string {
  return Array.from({ length: count }, (_, i) => `${tag}-${i}:${"x".repeat(width)}`).join("\n");
}

/** Small deterministic generator (mulberry32). */
function seeded(seed: number): (below: number) => number {
  let state = seed >>> 0;
  return (below) => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) % below;
  };
}

/** Calls, and characters or bytes, that go through crypto.createHash while `fn` runs. */
function measureHashing(fn: () => void): { calls: number; chars: number } {
  const work = { calls: 0, chars: 0 };
  const original = crypto.createHash;
  const spy = mock.method(crypto, "createHash", (...args: Parameters<typeof original>) => {
    const hash = original(...args);
    const update = hash.update.bind(hash) as (data: string | Buffer) => crypto.Hash;
    work.calls++;
    hash.update = ((data: string | Buffer) => {
      work.chars += data.length;
      return update(data);
    }) as typeof hash.update;
    return hash;
  });
  try {
    fn();
  } finally {
    spy.mock.restore();
  }
  return work;
}

const BLOCK = numberedLines(5, "shared", 30);

// ─── equivalence ──────────────────────────────────────────────────────────────

describe("session-dedup linear pass: same output as the quadratic reference", () => {
  it("matches on 6000 seeded conversations built from few distinct lines", () => {
    // A tiny alphabet makes shared tails, nested repeats and near misses common.
    const alphabet = ["a", "bb", "", "ccc", "a\r", "é😀", "[dedup:ref sha=0]"];
    let rewritten = 0;
    for (let seed = 1; seed <= 6000; seed++) {
      const next = seeded(seed);
      const distinct = 2 + next(alphabet.length - 1);
      const sent: string[] = [];
      const text = () => {
        const lines = Array.from({ length: 1 + next(10) }, () => alphabet[next(distinct)]);
        // Half the texts end like an earlier one, as a re-read file or a repeated log does.
        if (sent.length > 0 && next(2) === 0) {
          const earlier = sent[next(sent.length)].split("\n");
          lines.push(...earlier.slice(next(earlier.length)));
        }
        sent.push(lines.join("\n"));
        return sent[sent.length - 1];
      };
      const textPart = (): Part => ({ type: "text", text: text() });
      const message = (): Msg => {
        switch (next(6)) {
          case 0:
            return { role: "assistant", content: text() };
          case 1:
            return { role: "system", content: text() };
          case 2:
            return {
              role: "user",
              content: [textPart(), { type: "tool_result", content: [textPart(), textPart()] }],
            };
          case 3:
            return {
              role: "user",
              content: [
                { type: "image", source: {} },
                { type: "tool_result", content: text() },
              ],
            };
          default:
            return { role: "user", content: text() };
        }
      };
      const messages = [
        { role: "user", content: text() },
        { role: "user", content: text() },
        ...Array.from({ length: 1 + next(7) }, message),
      ];
      const minBlockChars = [1, 3, 8, 20][next(4)];
      const actual = run(messages, minBlockChars);
      const expected = referenceDedup(messages, minBlockChars);
      assert.deepEqual(actual.messages, expected, `seed ${seed}`);
      if (actual.compressed) rewritten++;
    }
    assert.ok(rewritten > 1500, `the corpus must exercise rewrites, got ${rewritten}`);
  });
});

// ─── named cases ──────────────────────────────────────────────────────────────

describe("session-dedup linear pass: edge cases", () => {
  it("replaces the first occurrence when the block repeats inside the later message", () => {
    const later = `${BLOCK}\nmiddle\n${BLOCK}`;
    const out = runChecked([
      { role: "user", content: `intro\n${BLOCK}` },
      { role: "user", content: later },
      CLOSE_TURN,
    ]);
    assert.equal(out[1].content, `${markerFor(BLOCK)}\nmiddle\n${BLOCK}`);
  });

  it("replaces a block at the end of a message and keeps the text before it", () => {
    const out = runChecked([
      { role: "user", content: BLOCK },
      { role: "user", content: `before\n${BLOCK}` },
      CLOSE_TURN,
    ]);
    assert.equal(out[0].content, BLOCK, "the first occurrence stays verbatim");
    assert.equal(out[1].content, `before\n${markerFor(BLOCK)}`);
  });

  it("leaves a block at the start alone: only shared tails are candidates", () => {
    const messages: Msg[] = [
      { role: "user", content: BLOCK },
      { role: "user", content: `${BLOCK}\nafter` },
      CLOSE_TURN,
    ];
    assert.deepEqual(runChecked(messages), messages);
  });

  it("takes the longest shared tail, not a shorter one owned by an earlier message", () => {
    const long = `extra line one\nextra line two\n${BLOCK}`;
    const out = runChecked([
      { role: "user", content: BLOCK },
      { role: "user", content: `x\n${long}` },
      { role: "user", content: `y\n${long}` },
      CLOSE_TURN,
    ]);
    assert.equal(out[1].content, `x\nextra line one\nextra line two\n${markerFor(BLOCK)}`);
    assert.equal(out[2].content, `y\n${markerFor(long)}`);
  });

  it("treats CRLF and LF as different text", () => {
    const crlf = BLOCK.replaceAll("\n", "\r\n");
    const messages: Msg[] = [
      { role: "user", content: BLOCK },
      { role: "user", content: `h\n${crlf}` },
      { role: "user", content: `k\r\n${crlf}` },
      CLOSE_TURN,
    ];
    const out = runChecked(messages);
    assert.equal(out[1].content, messages[1].content);
    assert.equal(out[2].content, `k\r\n${markerFor(crlf)}`);
  });

  it("keeps empty lines and trailing newlines significant", () => {
    const spaced = `\n\n${BLOCK}\n\n`;
    const out = runChecked([
      { role: "user", content: spaced },
      { role: "user", content: `h${spaced}` },
      { role: "user", content: `h\n${BLOCK}\n` },
      CLOSE_TURN,
    ]);
    // "h" + "\n\n…" shares the tail that starts after the first newline.
    assert.equal(out[1].content, `h\n${markerFor(spaced.slice(1))}`);
    assert.equal(out[2].content, `h\n${BLOCK}\n`);
  });

  it("handles astral characters and lone surrogates without splitting or merging them", () => {
    const emoji = Array.from({ length: 6 }, (_, i) => `😀 é ${i} 漢字 ${"ü".repeat(12)}`).join(
      "\n"
    );
    const loneHigh = `${"p".repeat(90)}\nq\n\ud83d`;
    const loneLow = `${"p".repeat(90)}\nq\n\ude00`;
    const messages: Msg[] = [
      { role: "user", content: emoji },
      { role: "user", content: `h\n${emoji}` },
      { role: "user", content: loneHigh },
      { role: "user", content: loneLow },
      CLOSE_TURN,
    ];
    const out = runChecked(messages);
    assert.equal(out[1].content, `h\n${markerFor(emoji)}`);
    // Both lone surrogates encode to the same UTF-8 bytes, so only a text comparison keeps
    // these two apart.
    assert.equal(out[3].content, loneLow);
  });

  it("never rewrites the current turn, and dedups it once a later assistant turn closes it", () => {
    const messages: Msg[] = [
      { role: "user", content: `a\n${BLOCK}` },
      { role: "assistant", content: "ok" },
      { role: "user", content: `b\n${BLOCK}` },
      { role: "user", content: [{ type: "tool_result", content: `c\n${BLOCK}` }] },
    ];
    assert.deepEqual(runChecked(messages), messages);
    const closed = runChecked([...messages, CLOSE_TURN]);
    assert.match(closed[2].content as string, MARKER);
    assert.match((closed[3].content as Part[])[0].content as string, MARKER);
  });

  it("dedups each text slot of a multi-part message on its own", () => {
    const image: Part = { type: "image", source: { type: "base64", data: "AAAA" } };
    const out = runChecked([
      {
        role: "user",
        content: [
          { type: "text", text: `one\n${BLOCK}` },
          image,
          { type: "text", text: `two\n${BLOCK}` },
          {
            type: "tool_result",
            tool_use_id: "t",
            content: [{ type: "text", text: `three\n${BLOCK}` }, image],
          },
        ],
      },
      CLOSE_TURN,
    ]);
    const parts = out[0].content as Part[];
    assert.equal(parts[0].text, `one\n${BLOCK}`);
    assert.deepEqual(parts[1], image);
    assert.equal(parts[2].text, `two\n${markerFor(BLOCK)}`);
    assert.deepEqual(parts[3].content, [
      { type: "text", text: `three\n${markerFor(BLOCK)}` },
      image,
    ]);
  });
});

// ─── limits ───────────────────────────────────────────────────────────────────

describe("session-dedup linear pass: limits", () => {
  it("only starts a block in the first MAX_SUFFIX_STARTS lines", () => {
    // The block's start line is exactly the last allowed one, then one past it. The lines before
    // it are short so that the byte limit is not the one that stops the scan.
    for (const [linesBefore, rewritten] of [
      [MAX_SUFFIX_STARTS - 1, true],
      [MAX_SUFFIX_STARTS, false],
    ] as const) {
      const long = `${"u\n".repeat(linesBefore)}${BLOCK}`;
      const out = runChecked([
        { role: "user", content: BLOCK },
        { role: "user", content: long },
        CLOSE_TURN,
      ]);
      assert.equal(MARKER.test(out[1].content as string), rewritten, `${linesBefore} lines before`);
    }
  });

  it("stops at the start whose block reaches MAX_TOTAL_BLOCK_BYTES", () => {
    // Every line is 1 MiB with its newline: suffixes weigh ~5, 4, … MiB, so 5 + 4 passes 8 MiB
    // at the second start and the shared tail that begins at the third is out of reach.
    const mib = (tag: string) => tag.repeat(1024 * 1024 - 1);
    const tail = [mib("c"), mib("d"), mib("e")].join("\n");
    const outOfReach = `${mib("a")}\n${mib("b")}\n${tail}`;
    const inReach = `${mib("a")}\n${tail}`;
    for (const [content, rewritten] of [
      [outOfReach, false],
      [inReach, true],
    ] as const) {
      const out = run([{ role: "user", content: tail }, { role: "user", content }, CLOSE_TURN]);
      assert.equal(out.compressed, rewritten);
      const expected = rewritten ? `${mib("a")}\n${markerFor(tail)}` : content;
      assert.ok(out.messages[1].content === expected, "output must match the reference exactly");
      assert.ok(
        referenceDedup(
          [{ role: "user", content: tail }, { role: "user", content }, CLOSE_TURN],
          80
        )[1].content === expected
      );
    }
  });

  it("applies MIN_BLOCK_LINES and minBlockChars to the shared tail", () => {
    const twoLines = `${"m".repeat(100)}\n${"n".repeat(100)}`;
    const short = "s\nt\nu";
    for (const [tail, minBlockChars, rewritten] of [
      [twoLines, 80, false],
      [short, short.length, true],
      [short, short.length + 1, false],
    ] as const) {
      const out = runChecked(
        [{ role: "user", content: tail }, { role: "user", content: `h\n${tail}` }, CLOSE_TURN],
        minBlockChars
      );
      assert.equal(MARKER.test(out[1].content as string), rewritten, JSON.stringify(tail));
    }
  });
});

// ─── cost ─────────────────────────────────────────────────────────────────────

describe("session-dedup linear pass: work done", () => {
  const conversation = (lines: number, shared: boolean): Msg[] => [
    { role: "user", content: numberedLines(lines, "first", 20) },
    { role: "user", content: `h\n${numberedLines(lines, shared ? "first" : "second", 20)}` },
    CLOSE_TURN,
  ];
  const hashing = (messages: Msg[]) => measureHashing(() => void run(messages));

  it("hashes nothing when no message repeats another", () => {
    for (const lines of [200, 400, 800]) {
      assert.deepEqual(hashing(conversation(lines, false)), { calls: 0, chars: 0 });
    }
  });

  it("hashes each replaced block once, so work grows with the text and not its square", () => {
    for (const lines of [200, 400, 800]) {
      const messages = conversation(lines, true);
      const block = messages[0].content as string;
      assert.deepEqual(hashing(messages), { calls: 1, chars: block.length });
    }
  });
});

// ─── very many lines, very long lines ─────────────────────────────────────────

describe("session-dedup linear pass: line count and line length", () => {
  const short = (lines: number) =>
    Array.from({ length: lines }, (_, i) => i.toString(36)).join("\n");
  /** One text with so many lines that numbering them costs more than its bounded scan. */
  const MANY_LINES = "\n".repeat(2_000_000);

  it("picks the scan by estimated cost, which depends on the texts and not only on the lines", () => {
    const text = short(2_001);
    // The same number of lines: in one text the bounded scan stops early, in 1,000 it does not.
    assert.equal(pickSuffixScan(Array(1_000).fill(text), 80), "index");
    assert.equal(pickSuffixScan([short(2_001_000)], 80), "hash");
    assert.equal(pickSuffixScan([BLOCK, BLOCK], 80), "index");
  });

  it("never numbers more than MAX_INDEXED_LINES, whatever the estimate says", () => {
    const text = short(2_000);
    const texts = Array(MAX_INDEXED_LINES / 2_000).fill(text);
    assert.equal(pickSuffixScan(texts, 80), "index");
    assert.equal(pickSuffixScan([...texts, "x"], 80), "hash");
  });

  it("uses the scan it picked", () => {
    // Numbering hashes only the replaced block; the bounded scan hashes every candidate.
    for (const [filler, numbered] of [
      [short(1_000), true],
      [MANY_LINES, false],
    ] as const) {
      const messages: Msg[] = [
        { role: "user", content: BLOCK },
        { role: "user", content: `h\n${BLOCK}` },
        { role: "user", content: filler },
        CLOSE_TURN,
      ];
      const { calls } = measureHashing(() => void run(messages));
      assert.equal(calls === 1, numbered, `${calls} hash calls`);
      assert.equal(runChecked(messages)[1].content, `h\n${markerFor(BLOCK)}`);
    }
  });

  it("matches the reference in the bounded scan on repeats, surrogates and the current turn", () => {
    const filler: Msg = { role: "user", content: MANY_LINES };
    const lone = (unit: string) => `${"p".repeat(90)}\nq\n${unit}`;
    const out = runChecked([
      filler,
      { role: "user", content: `intro\n${BLOCK}` },
      { role: "user", content: `${BLOCK}\nmiddle\n${BLOCK}` },
      { role: "user", content: lone("\ud83d") },
      { role: "user", content: lone("\ude00") },
      CLOSE_TURN,
      { role: "user", content: `again\n${BLOCK}` },
    ]);
    assert.equal(out[2].content, `${markerFor(BLOCK)}\nmiddle\n${BLOCK}`);
    assert.equal(out[4].content, lone("\ude00"), "equal hashes, different text: not a duplicate");
    assert.equal(out[6].content, `again\n${BLOCK}`);
  });

  it("keys lines above MAX_LINE_KEY_CHARS by digest, so equal lengths stay apart", () => {
    // V8 hashes these by length only: as plain Map keys, each lookup compares with all others.
    const count = 60;
    const lines = (length: number, tag: string) =>
      Array.from({ length: count }, (_, i) => `${"x".repeat(length - 6)}${tag}${i + 10000}`);
    for (const [length, digests] of [
      [MAX_LINE_KEY_CHARS, 0],
      [MAX_LINE_KEY_CHARS + 1, 2 * count],
    ] as const) {
      const messages: Msg[] = [
        { role: "user", content: lines(length, "a").join("\n") },
        { role: "user", content: lines(length, "b").join("\n") },
        CLOSE_TURN,
      ];
      assert.deepEqual(
        measureHashing(() => void run(messages)),
        {
          calls: digests,
          chars: digests * length * 2,
        }
      );
      assert.equal(run(messages).compressed, false);
    }
  });

  it("dedups long lines, and keeps long lines apart that differ in one lone surrogate", () => {
    const long = (end: string) => "y".repeat(MAX_LINE_KEY_CHARS) + end;
    const tail = (end: string) => `${long("1")}\n${long("2")}\n${long(end)}`;
    const out = runChecked([
      { role: "user", content: tail("\ud83d") },
      { role: "user", content: `h\n${tail("\ud83d")}` },
      { role: "user", content: `h\n${tail("\ude00")}` },
      CLOSE_TURN,
    ]);
    assert.equal(out[1].content, `h\n${markerFor(tail("\ud83d"))}`);
    assert.equal(out[2].content, `h\n${tail("\ude00")}`);
  });
});
