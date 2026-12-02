import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog } from "../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-image-"));
const dataDir = path.join(root, "data");
fs.mkdirSync(dataDir, { recursive: true });
const previous = {
  DATA_DIR: process.env.DATA_DIR,
  OMNIROUTE_AGY_ACP_BINARY: process.env.OMNIROUTE_AGY_ACP_BINARY,
};
process.env.DATA_DIR = dataDir;
const fake = createFakeAgyAcp(root, "image");
process.env.OMNIROUTE_AGY_ACP_BINARY = fake.binaryPath;

const { agyAcpProfileDir, disposeAgyAcpRuntimes } =
  await import("../../open-sse/services/antigravityAgyAcpTransport.ts");
const { handleImageGeneration } = await import("../../open-sse/handlers/imageGeneration.ts");
const { getImageProvider } = await import("../../open-sse/config/imageRegistry.ts");

const connectionId = "agy-image-conn";
const profileDir = agyAcpProfileDir(path.join(dataDir, "agy-acp"), connectionId);
fs.mkdirSync(profileDir, { recursive: true });
fs.writeFileSync(path.join(profileDir, "scenario"), "image");

type ImageResult = {
  success: boolean;
  status?: number;
  error?: unknown;
  data?: { data: Array<{ b64_json: string }> };
};

const originalFetch = globalThis.fetch;
let upstreamCalls = 0;
globalThis.fetch = (async (...args: Parameters<typeof fetch>) => {
  if (String(args[0]).includes("googleapis.com")) upstreamCalls += 1;
  return originalFetch(...args);
}) as typeof fetch;

test.after(async () => {
  globalThis.fetch = originalFetch;
  await disposeAgyAcpRuntimes?.();
  for (const [key, value] of Object.entries(previous)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
});

const agyCredentials = {
  connectionId,
  providerSpecificData: { transport: "agy-acp" },
};

test("the antigravity image provider lists agy-image", () => {
  const provider = getImageProvider("antigravity");
  assert.ok(provider?.models.some((model) => model.id === "agy-image"));
});

test("an agy-acp connection generates images through agy, never Google's direct image API", async () => {
  const result = (await handleImageGeneration({
    body: { model: "antigravity/agy-image", prompt: "a red circle", n: 2, size: "1792x1024" },
    credentials: agyCredentials,
    log: null,
  })) as ImageResult;
  assert.equal(result.success, true, JSON.stringify(result.error));
  assert.deepEqual(
    result.data?.data.map((image) => Buffer.from(image.b64_json, "base64").toString()),
    ["JPEG-0", "JPEG-1"]
  );
  assert.equal(upstreamCalls, 0);
  const prompt = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "session/prompt"
  )?.params as { prompt: Array<{ text?: string }> };
  assert.match(String(prompt.prompt[0].text), /16:9/);
});

test("an agy-acp edit sends the reference image to agy", async () => {
  const png = Buffer.from("PNGDATA").toString("base64");
  const result = (await handleImageGeneration({
    body: {
      model: "antigravity/agy-image",
      prompt: "make it purple",
      images: [`data:image/png;base64,${png}`],
    },
    credentials: agyCredentials,
    log: null,
  })) as ImageResult;
  assert.equal(result.success, true, JSON.stringify(result.error));
  const prompts = readFakeAgyLog(profileDir, "frames.jsonl").filter(
    (frame) => frame.method === "session/prompt"
  );
  const blocks = (prompts.at(-1)?.params as { prompt: Array<Record<string, unknown>> }).prompt;
  assert.deepEqual(blocks[1], { type: "image", mimeType: "image/png", data: png });
});

test("agy-image on a direct OAuth connection fails clearly instead of calling Google", async () => {
  const result = (await handleImageGeneration({
    body: { model: "antigravity/agy-image", prompt: "x" },
    credentials: { accessToken: "token", projectId: "p1" },
    log: null,
  })) as ImageResult;
  assert.equal(result.success, false);
  assert.equal(result.status, 400);
  assert.match(JSON.stringify(result.error), /agy-acp connection/);
  assert.equal(upstreamCalls, 0);
});
