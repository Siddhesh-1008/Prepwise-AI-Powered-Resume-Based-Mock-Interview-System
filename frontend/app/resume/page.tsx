import { Suspense } from "react";
import ResumePageClient from "@/components/resume/ResumePageClient";

type ResumePageProps = {
  searchParams: Promise<{ id?: string }>;
};

export default function ResumePage({ searchParams }: ResumePageProps) {
  return (
    <Suspense
      fallback={
        <main className="grid min-h-screen place-items-center bg-[#f8f9fc] text-sm text-slate-600">
          Loading your resume workspace…
        </main>
      }
    >
      <ResumePageFromUrl searchParams={searchParams} />
    </Suspense>
  );
}

async function ResumePageFromUrl({ searchParams }: ResumePageProps) {
  const { id } = await searchParams;
  const initialResumeId = id && /^\d+$/.test(id) ? id : null;
  return <ResumePageClient initialResumeId={initialResumeId} />;
}
