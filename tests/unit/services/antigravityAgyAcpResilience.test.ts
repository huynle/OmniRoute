import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import {
  AGY_ACP_ERROR_CODES,
  LOCAL_CONFIGURATION_ERROR_CODES,
} from "../../../open-sse/config/constants.ts";

const { checkFallbackError } = await import("../../../open-sse/services/accountFallback.ts");

test("every agy ACP error code emitted by the bridge is registered as local", () => {
  const dir = path.resolve("open-sse/services");
  const emitted = new Set<string>();
  for (const file of fs.readdirSync(dir).filter((name) => name.startsWith("antigravityAgyAcp"))) {
    const source = fs.readFileSync(path.join(dir, file), "utf8");
    for (const match of source.matchAll(/"(agy_acp_[a-z_]+)"/g)) emitted.add(match[1]);
  }
  emitted.delete("agy_acp_error"); // the public error type, not a code
  const missing = [...emitted].filter((code) => !AGY_ACP_ERROR_CODES.includes(code));
  assert.deepEqual(missing, [], "register new agy_acp_* codes in AGY_ACP_ERROR_CODES");
  for (const code of AGY_ACP_ERROR_CODES) assert.ok(LOCAL_CONFIGURATION_ERROR_CODES.has(code));
});

test("an agy ACP failure never cools the connection, trips the breaker, or fails over", () => {
  for (const [status, code] of [
    [424, "agy_acp_rpc_error"],
    [429, "agy_acp_quota_exhausted"],
    [424, "agy_acp_login_required"],
    [409, "agy_acp_continuation_lost"],
    [422, "agy_acp_unsupported_parameter"],
  ] as const) {
    const verdict = checkFallbackError(
      status,
      "Antigravity ACP request failed",
      0,
      null,
      "antigravity",
      null,
      null,
      {
        code,
        type: "agy_acp_error",
      }
    );
    assert.equal(verdict.shouldFallback, false, code);
    assert.equal(verdict.cooldownMs, 0, code);
    assert.equal(verdict.skipProviderBreaker, true, code);
  }
});
