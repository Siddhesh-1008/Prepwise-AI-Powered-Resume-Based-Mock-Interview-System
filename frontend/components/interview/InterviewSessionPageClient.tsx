"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowLeft, BookOpen, CheckCircle2, FileText, LoaderCircle, Sparkles, TriangleAlert } from "lucide-react";
import { ApiError, apiRequest } from "@/lib/api";
import { generateAndRefreshQuestions } from "@/lib/interviewQuestions";
import {
  parseInterviewQuestions,
  parseInterviewSession,
  type InterviewQuestion,
  type InterviewSessionRecord,
} from "@/lib/schemas";

export default function InterviewSessionPageClient({ sessionId }: { sessionId: string }) {
  const [session, setSession] = useState<InterviewSessionRecord | null>(null);
  const [questions, setQuestions] = useState<InterviewQuestion[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [notice, setNotice] = useState("");
  const validSessionId = /^\d+$/.test(sessionId);

  useEffect(() => {
    if (!generating) return;
    const startedAt = Date.now();
    const timer = window.setInterval(() => setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [generating]);

  useEffect(() => {
    if (!validSessionId) return;
    let active = true;
    apiRequest<unknown>(`/api/interview/sessions/${sessionId}`).then(async (data) => {
      const parsedSession = parseInterviewSession(data);
      if (active) setSession(parsedSession);
      const saved = parseInterviewQuestions(await apiRequest<unknown>(`/api/interview/sessions/${sessionId}/questions`));
      if (active) setQuestions(saved.questions);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "The interview session could not be loaded.");
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [sessionId, validSessionId]);

  async function generateQuestions() {
    setError("");
    setNotice("");
    setElapsedSeconds(0);
    setGenerating(true);
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 250_000);
    try {
      const response = await generateAndRefreshQuestions(
        () => apiRequest<unknown>(`/api/interview/sessions/${sessionId}/generate-questions`, { method: "POST", signal: controller.signal }),
        () => apiRequest<unknown>(`/api/interview/sessions/${sessionId}/questions`, { signal: controller.signal }),
        parseInterviewQuestions,
      );
      setQuestions(response.questions);
      setError("");
      setNotice(response.generated ? "Your personalized questions have been generated and saved." : "Loaded the questions already saved for this session.");
    } catch (reason: unknown) {
      if (!(reason instanceof DOMException && reason.name === "AbortError")) {
        const baseMessage = reason instanceof Error ? reason.message : "Questions could not be generated. Check the local LLM setup and retry.";
        try {
          // A failed POST can still have completed server-side. GET is the
          // durable source of truth; it also reports an accurate saved count.
          const saved = parseInterviewQuestions(await apiRequest<unknown>(`/api/interview/sessions/${sessionId}/questions`));
          setQuestions(saved.questions);
          if (session && saved.questions.length === session.question_count) {
            setError("");
            setNotice(reason instanceof ApiError && /run ID/i.test(baseMessage)
              ? `All ${saved.questions.length} questions are saved. The diagnostic run ID could not be verified.`
              : `All ${saved.questions.length} questions are saved and available below.`);
          } else {
            setError(`${baseMessage} Saved ${saved.questions.length} of ${session?.question_count ?? "the requested"} questions.`);
          }
        } catch {
          setError(`${baseMessage} The saved question count could not be confirmed; refresh this page to check.`);
        }
      } else {
        setError("Question generation exceeded the 4-minute wait limit. Check the backend log and refresh this page before retrying; the server may still be finishing the request.");
      }
    } finally {
      window.clearTimeout(timeout);
      setGenerating(false);
    }
  }

  return <main className="min-h-screen bg-[#f8f9fc] text-slate-900">
    <header className="border-b border-slate-200/80 bg-white"><div className="mx-auto flex max-w-4xl items-center justify-between px-5 py-4 sm:px-8"><Link href="/" className="flex items-center gap-2.5 font-semibold"><span className="grid size-9 place-items-center rounded-xl bg-indigo-600 text-white"><Sparkles size={18}/></span>Prepwise</Link><Link href="/configure" className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 hover:text-indigo-700"><ArrowLeft size={16}/> Setup</Link></div></header>
    <div className="mx-auto max-w-4xl px-5 py-10 sm:px-8 sm:py-14">
      {!validSessionId ? <div role="alert" className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800"><TriangleAlert size={18}/>This interview session ID is invalid.</div> : loading ? <div className="grid min-h-64 place-items-center rounded-3xl border border-slate-200 bg-white"><div className="text-center"><LoaderCircle size={28} className="mx-auto animate-spin text-indigo-600"/><p className="mt-3 text-sm text-slate-600">Loading saved setup…</p></div></div> : error && !session ? <div role="alert" className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800"><TriangleAlert size={18}/>{error}</div> : session && <>
        <div className="mb-8"><p className="text-xs font-semibold uppercase tracking-[.17em] text-indigo-700">Session saved</p><h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">Your interview setup is ready</h1><p className="mt-3 text-slate-600">Review your configuration and generate questions grounded in your resume and the technical library.</p></div>
        <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8"><div className="flex items-start gap-4"><span className="grid size-12 place-items-center rounded-2xl bg-emerald-50 text-emerald-700"><CheckCircle2 size={23}/></span><div><h2 className="font-semibold text-slate-900">Configuration saved</h2><p className="mt-1 text-sm text-slate-500">Session #{session.id} · {session.resume.original_filename}</p></div></div><dl className="mt-7 grid gap-4 sm:grid-cols-2">{[["Target role", session.job_role], ["Experience", session.experience_level], ["Interview type", session.interview_type], ["Difficulty", session.difficulty], ["Question count", `${session.question_count} questions`], ["Status", "Ready for practice"]].map(([label, value]) => <div key={label} className="rounded-2xl bg-slate-50 px-4 py-3.5"><dt className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</dt><dd className="mt-1.5 text-sm font-semibold text-slate-800">{value}</dd></div>)}</dl>
        </section>

        <section className="mt-7 rounded-3xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between"><div className="flex items-start gap-3"><span className="grid size-11 shrink-0 place-items-center rounded-xl bg-violet-50 text-indigo-700"><Sparkles size={20}/></span><div><h2 className="font-semibold">Personalized interview questions</h2><p className="mt-1 text-sm leading-6 text-slate-500">Generated by your configured local language model using this session’s resume and retrieved book passages.</p></div></div>{questions.length === 0 && <button type="button" onClick={generateQuestions} disabled={generating} className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300">{generating ? <><LoaderCircle size={17} className="animate-spin"/>Generating…</> : <><Sparkles size={17}/>Generate {session.question_count} questions</>}</button>}</div>
          {error && <div role="alert" className="mt-5 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm leading-6 text-rose-800"><TriangleAlert size={17} className="mt-1 shrink-0"/>{error}</div>}
          {notice && <div role="status" className="mt-5 flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800"><CheckCircle2 size={17} className="mt-0.5 shrink-0"/>{notice}</div>}
          {generating && <div role="status" aria-live="polite" className="mt-6 rounded-2xl bg-indigo-50/70 p-5 text-sm text-indigo-900"><p className="font-semibold">Preparing your interview · {Math.floor(elapsedSeconds / 60)}:{String(elapsedSeconds % 60).padStart(2, "0")}</p><p className="mt-1 leading-6">Reviewing your resume, retrieving role-relevant passages, and asking the local LLM for exactly {session.question_count} distinct questions. Generation can take a few minutes on a local model.</p></div>}
          {questions.length > 0 && <><p className="mt-6 text-sm font-medium text-slate-600" aria-live="polite">Showing {questions.length} of {session.question_count} saved questions.</p><div className="mt-3 space-y-4">{questions.map((question) => <QuestionCard key={question.id} question={question}/>)}</div></>}
          {!generating && questions.length === 0 && !error && <div className="mt-6 rounded-2xl border border-dashed border-slate-300 bg-slate-50/70 p-5 text-sm leading-6 text-slate-600">No questions are saved for this session yet. Generate them when the backend and configured Ollama model are running.</div>}
          {questions.length > 0 && <p className="mt-5 text-xs leading-5 text-slate-500">Questions are saved to this session and will remain available after a refresh. Answer submission and evaluation are not part of this phase.</p>}
        </section>
        <Link href="/configure" className="mt-6 inline-flex items-center justify-center rounded-xl border border-slate-200 bg-white px-5 py-3 text-sm font-semibold text-slate-700 hover:border-indigo-200 hover:text-indigo-700">Create another setup</Link>
      </>}
    </div>
  </main>;
}

function QuestionCard({ question }: { question: InterviewQuestion }) {
  const basisLabel = question.generation_metadata.question_basis ? ({
    resume_skill: "Resume skill",
    project: "Resume project",
    role: "Role fundamentals",
    book: "Book-supported theory",
  }[question.generation_metadata.question_basis]) : undefined;
  const basisStyle = question.generation_metadata.question_basis === "book"
    ? "bg-amber-50 text-amber-800"
    : question.generation_metadata.question_basis === "role"
      ? "bg-emerald-50 text-emerald-800"
      : "bg-sky-50 text-sky-800";
  return <article className="rounded-2xl border border-slate-200 p-5 sm:p-6"><div className="flex flex-wrap items-center gap-2"><span className="rounded-full bg-indigo-50 px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide text-indigo-700">Question {question.position}</span>{basisLabel && <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${basisStyle}`}>{basisLabel}</span>}<span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-700">{question.difficulty}</span><span className="rounded-full bg-violet-50 px-2.5 py-1 text-xs font-medium text-violet-700">{question.category}</span><span className="ml-auto text-xs font-semibold text-slate-500">{question.source_type}</span></div><h3 className="mt-4 text-base font-semibold leading-7 text-slate-900">{question.question_text}</h3><p className="mt-2 text-sm leading-6 text-slate-600">{question.relevance_explanation}</p>{(question.related_skill || question.project_reference) && <div className="mt-4 flex flex-wrap gap-2">{question.related_skill && <span className="rounded-lg bg-sky-50 px-2.5 py-1.5 text-xs font-medium text-sky-800">Resume skill: {question.related_skill}</span>}{question.project_reference && <span className="rounded-lg bg-amber-50 px-2.5 py-1.5 text-xs font-medium text-amber-900">Resume project: {question.project_reference}</span>}</div>}
    {question.supporting_sources.length > 0 && <div className="mt-4 border-t border-slate-100 pt-4"><p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Supporting sources</p><div className="flex flex-wrap gap-2">{question.supporting_sources.map((source) => <span key={`${source.source_id}-${source.file_name}`} className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700"><span className="font-bold text-indigo-600">{source.source_type}</span>{source.source_type === "BOOK" ? <><BookOpen size={13}/>{source.book_name || source.file_name}{source.page_start !== null && ` · p. ${source.page_start}${source.page_end !== source.page_start ? `–${source.page_end}` : ""}`}</> : source.source_type === "ROLE" ? <>Selected role · {source.file_name}</> : <><FileText size={13}/>{source.source_id === "P0" ? "Structured resume profile" : `Resume #${source.resume_id}`} · {source.file_name}</>}</span>)}</div></div>}
  </article>;
}
