import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog } from "../../helpers/fakeAgyAcp.ts";

const { AgyAcpConnectionRuntime } =
  await import("../../../open-sse/services/antigravityAgyAcpRuntime.ts");
const { nearestAgyAcpAspectRatio, AGY_ACP_IMAGE_ASPECT_RATIOS } =
  await import("../../../open-sse/services/antigravityAgyAcpImages.ts");

type JsonRecord = Record<string, unknown>;
const roots: string[] = [];
const runtimes: Array<InstanceType<typeof AgyAcpConnectionRuntime>> = [];

test.after(async () => {
  for (const runtime of runtimes) await runtime.dispose();
  for (const root of roots) fs.rmSync(root, { recursive: true, force: true });
});

function fixture(scenario = "image") {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-images-"));
  roots.push(root);
  const fake = createFakeAgyAcp(root, scenario);
  const runtime = new AgyAcpConnectionRuntime({
    ...fake,
    cwd: root,
    startupTimeoutMs: 3_000,
    requestTimeoutMs: 3_000,
    logPollIntervalMs: 20,
  });
  runtimes.push(runtime);
  return { ...fake, runtime };
}

function frames(profileDir: string, method: string): JsonRecord[] {
  return readFakeAgyLog(profileDir, "frames.jsonl")
    .filter((f) => f.method === method)
    .map((f) => f.params as JsonRecord);
}

test("maps any requested size or ratio onto the aspect ratios agy's image tool accepts", () => {
  assert.deepEqual(AGY_ACP_IMAGE_ASPECT_RATIOS, [
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "9:16",
    "16:9",
  ]);
  assert.equal(nearestAgyAcpAspectRatio("1:1"), "1:1");
  assert.equal(nearestAgyAcpAspectRatio("16:9"), "16:9");
  assert.equal(nearestAgyAcpAspectRatio("21:9"), "16:9");
  assert.equal(nearestAgyAcpAspectRatio("1792x1024"), "16:9");
  assert.equal(nearestAgyAcpAspectRatio("1024x1792"), "9:16");
  assert.equal(nearestAgyAcpAspectRatio("1536x1024"), "3:2");
  assert.equal(nearestAgyAcpAspectRatio("5:4"), "4:3");
  assert.equal(nearestAgyAcpAspectRatio("nonsense"), "1:1");
  assert.equal(nearestAgyAcpAspectRatio(undefined), "1:1");
});

test("generates n images in a fresh session, returns them as base64, and deletes agy's copies", async () => {
  const { runtime, profileDir } = fixture();
  const result = await runtime.generateImages({
    prompt: "a red circle on white",
    n: 2,
    aspectRatio: "16:9",
    references: [],
  });
  assert.deepEqual(
    result.images.map((image) => Buffer.from(image.b64_json, "base64").toString()),
    ["JPEG-0", "JPEG-1"]
  );
  assert.equal(result.images[0].revised_prompt, "a red circle on white");

  const [session] = frames(profileDir, "session/new");
  assert.deepEqual(session.mcpServers, [], "no client tools for image sessions");
  const [prompt] = frames(profileDir, "session/prompt");
  const text = String((prompt.prompt as JsonRecord[])[0].text);
  assert.match(text, /exactly 2 images/);
  assert.match(text, /16:9/);
  assert.ok(text.includes("a red circle on white"));
  const brain = path.join(profileDir, ".gemini", "antigravity-cli", "brain");
  assert.deepEqual(fs.existsSync(brain) ? fs.readdirSync(brain) : [], [], "session files removed");
});

test("passes reference images for edits and never returns the uploaded copies", async () => {
  const { runtime, profileDir } = fixture();
  const reference = Buffer.from("SOURCE").toString("base64");
  const result = await runtime.generateImages({
    prompt: "make the sky purple",
    n: 1,
    aspectRatio: "1:1",
    references: [{ mimeType: "image/png", data: reference }],
  });
  assert.equal(result.images.length, 1);
  assert.equal(Buffer.from(result.images[0].b64_json, "base64").toString(), "JPEG-0");
  const [prompt] = frames(profileDir, "session/prompt");
  const blocks = prompt.prompt as JsonRecord[];
  assert.deepEqual(blocks[1], { type: "image", mimeType: "image/png", data: reference });
  assert.match(String(blocks[0].text), /attached image/i);
});

test("prefers a fast model to drive agy's image tool", async () => {
  const { runtime, profileDir } = fixture();
  await runtime.generateImages({ prompt: "x", n: 1, aspectRatio: "1:1", references: [] });
  const models = frames(profileDir, "session/set_model").map((p) => p.modelId);
  assert.deepEqual(models, ["gemini-4-neon-low"]);
});

test("fails with a typed 502 when agy finishes without saving an image", async () => {
  const { runtime, profileDir } = fixture("image-none");
  await assert.rejects(
    runtime.generateImages({ prompt: "x", n: 1, aspectRatio: "1:1", references: [] }),
    (error: { code?: string; status?: number }) =>
      error.code === "agy_acp_image_missing" && error.status === 502
  );
  const brain = path.join(profileDir, ".gemini", "antigravity-cli", "brain");
  assert.deepEqual(fs.existsSync(brain) ? fs.readdirSync(brain) : [], []);
});

test("fails fast with 429 when agy silently retries an upstream quota error", async () => {
  const { runtime } = fixture("quota-429");
  const started = Date.now();
  await assert.rejects(
    runtime.generateImages({ prompt: "x", n: 1, aspectRatio: "1:1", references: [] }),
    (error: { code?: string; status?: number }) =>
      error.code === "agy_acp_quota_exhausted" && error.status === 429
  );
  assert.ok(Date.now() - started < 2_500);
});
