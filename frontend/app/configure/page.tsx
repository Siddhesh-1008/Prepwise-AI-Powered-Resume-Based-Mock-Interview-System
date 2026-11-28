import { Suspense } from "react";
import InterviewSetup from "@/components/interview/InterviewSetup";

type Props = { searchParams: Promise<{ resume_id?: string }> };

export default function ConfigurePage({ searchParams }: Props) {
  return <Suspense fallback={<main className="grid min-h-screen place-items-center bg-[#f8f9fc] text-slate-600">Loading interview setup…</main>}><SetupFromUrl searchParams={searchParams} /></Suspense>;
}

async function SetupFromUrl({ searchParams }: Props) {
  const { resume_id } = await searchParams;
  return <InterviewSetup initialResumeId={resume_id && /^\d+$/.test(resume_id) ? Number(resume_id) : null} />;
}
