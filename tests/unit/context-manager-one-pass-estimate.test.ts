import test from "node:test";
import assert from "node:assert/strict";

delete process.env.OMNIROUTE_ONE_PASS_ESTIMATE;
const { estimateStringCharsOnePass, estimateTokens } =
  await import("../../open-sse/services/contextManager.ts");

/** The definition: JSON length, plus three more chars per kana, Han or Hangul character. */
function reference(value: string): number {
  let cjk = 0;
  for (const char of value) {
    const code = char.codePointAt(0) as number;
    const isCjk =
      (code >= 0x3000 && code <= 0x9fff) ||
      (code >= 0xac00 && code <= 0xd7af) ||
      (code >= 0xf900 && code <= 0xfaff) ||
      (code >= 0x20000 && code <= 0x2fa1f);
    if (isCjk) cjk++;
  }
  return JSON.stringify(value).length + 3 * cjk;
}
const check = (value: string) =>
  assert.equal(
    estimateStringCharsOnePass(value),
    reference(value),
    JSON.stringify(value).slice(0, 80)
  );

test("every UTF-16 unit alone and between letters", () => {
  for (let unit = 0; unit <= 0xffff; unit++) {
    const char = String.fromCharCode(unit);
    if (estimateStringCharsOnePass(char) !== reference(char)) check(char);
    if (estimateStringCharsOnePass(`a${char}b`) !== reference(`a${char}b`)) check(`a${char}b`);
  }
});

test("supplementary characters around the Han range, and every broken surrogate order", () => {
  for (const point of [0x10000, 0x1f600, 0x1ffff, 0x20000, 0x2a6df, 0x2fa1f, 0x2fa20, 0x10ffff]) {
    check(String.fromCodePoint(point).repeat(3));
  }
  const units = ["\ud800", "\udbff", "\udc00", "\udfff", "\ud840\udc00", "x", ""];
  for (const a of units) for (const b of units) for (const c of units) check(a + b + c);
});

test("mixed text from a fixed seed", () => {
  let seed = 11;
  const next = (below: number) => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) % below;
  const parts = [
    '"',
    "\\",
    "\n",
    "\r\n",
    "\t",
    "\u0000",
    "\u001f",
    "é",
    "✓",
    "日本",
    "한",
    "😀",
    "𠀀",
    "\ud83d",
    "\ude00",
    "plain words ",
  ];
  for (let i = 0; i < 5_000; i++) {
    check(Array.from({ length: next(20) }, () => parts[next(parts.length)]).join(""));
  }
});

test("the token count of a message list is the documented sum", () => {
  for (const text of ['say "hi"\n\tdone \\ ✓', "日本語 한국어 𠀀", "\ud83d alone"]) {
    const messages = [{ role: "user", content: text }];
    const extra = reference(text) - JSON.stringify(text).length;
    assert.equal(
      estimateTokens(messages),
      Math.ceil((JSON.stringify(messages).length + extra) / 4)
    );
  }
});
