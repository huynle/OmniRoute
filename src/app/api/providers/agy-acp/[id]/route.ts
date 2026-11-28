import { NextResponse } from "next/server";
import { z } from "zod";

import { requireManagementAuth } from "@/lib/api/requireManagementAuth";
import { getAgyAcpConnectionStatus } from "@/lib/providers/agyAcpConnections";

export const runtime = "nodejs";

const idSchema = z.string().trim().min(1).max(200);

/**
 * GET /api/providers/agy-acp/<id>
 * Binary configuration and login state of an agy-acp connection. The login check only tests
 * that agy's token file exists; its contents are never read.
 */
export async function GET(request: Request, context: { params: Promise<{ id: string }> }) {
  const authError = await requireManagementAuth(request);
  if (authError) return authError;

  const parsed = idSchema.safeParse((await context.params).id);
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid connection id" }, { status: 400 });
  }
  const status = await getAgyAcpConnectionStatus(parsed.data);
  if (!status) {
    return NextResponse.json({ error: "agy-acp connection not found" }, { status: 404 });
  }
  return NextResponse.json(status, { headers: { "Cache-Control": "no-store" } });
}
