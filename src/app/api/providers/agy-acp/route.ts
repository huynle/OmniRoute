import { NextResponse } from "next/server";
import { z } from "zod";

import { requireManagementAuth } from "@/lib/api/requireManagementAuth";
import { createAgyAcpConnection } from "@/lib/providers/agyAcpConnections";
import { validateBody, isValidationFailure } from "@/shared/validation/helpers";
import { sanitizeErrorMessage } from "@omniroute/open-sse/utils/error";

export const runtime = "nodejs";

const createAgyAcpConnectionSchema = z
  .object({
    name: z.string().trim().min(1).max(200),
  })
  .strict();

/**
 * POST /api/providers/agy-acp
 * Create an Antigravity connection on the official agy ACP transport. No credentials are
 * accepted or stored: the operator signs in afterwards with the returned `loginCommand`.
 */
export async function POST(request: Request) {
  const authError = await requireManagementAuth(request);
  if (authError) return authError;

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body" }, { status: 400 });
  }
  const parsed = validateBody(createAgyAcpConnectionSchema, body);
  if (isValidationFailure(parsed)) {
    return NextResponse.json({ error: parsed.error }, { status: 400 });
  }

  try {
    const status = await createAgyAcpConnection(parsed.data);
    return NextResponse.json(status, { status: 201, headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    return NextResponse.json(
      { error: sanitizeErrorMessage(error) || "Failed to create the connection" },
      { status: 500 }
    );
  }
}
