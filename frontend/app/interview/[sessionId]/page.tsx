import { Suspense } from "react";
import InterviewSessionPageClient from "@/components/interview/InterviewSessionPageClient";

type Props = { params: Promise<{ sessionId: string }> };

export default function InterviewSessionPage({ params }: Props) {
  return <Suspense fallback={<main className="grid min-h-screen place-items-center bg-[#f8f9fc] text-slate-600">Loading interview session…</main>}><SessionFromParams params={params} /></Suspense>;
}

async function SessionFromParams({ params }: Props) {
  const { sessionId } = await params;
  return <InterviewSessionPageClient sessionId={sessionId} />;
}
