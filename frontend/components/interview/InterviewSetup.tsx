"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";
import { ArrowLeft, ArrowRight, BriefcaseBusiness, CheckCircle2, FileText, LoaderCircle, Sparkles, TriangleAlert } from "lucide-react";
import { apiRequest } from "@/lib/api";
import { DIFFICULTIES, EXPERIENCE_LEVELS, INTERVIEW_TYPES, JOB_ROLES, QUESTION_COUNTS, parseInterviewSession, parseResumeSelections, type ResumeSelection } from "@/lib/schemas";

type Props = { initialResumeId: number | null };

export default function InterviewSetup({ initialResumeId }: Props) {
  const router = useRouter();
  const [resumes, setResumes] = useState<ResumeSelection[]>([]);
  const [resumeId, setResumeId] = useState(initialResumeId ? String(initialResumeId) : "");
  const [jobRole, setJobRole] = useState("");
  const [experience, setExperience] = useState("");
  const [type, setType] = useState("");
  const [difficulty, setDifficulty] = useState("");
  const [count, setCount] = useState("");
  const [loadingResumes, setLoadingResumes] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    apiRequest<unknown>("/api/resume").then((data) => {
      const list = parseResumeSelections(data);
      if (active) {
        setResumes(list);
        if (initialResumeId && list.some((resume) => resume.id === initialResumeId)) setResumeId(String(initialResumeId));
      }
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : "Saved resumes could not be loaded.");
    }).finally(() => { if (active) setLoadingResumes(false); });
    return () => { active = false; };
  }, [initialResumeId]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    if (!resumeId || !jobRole || !experience || !type || !difficulty || !count) {
      setError("Complete each section to save your interview setup.");
      return;
    }
    setSubmitting(true);
    try {
      const result = parseInterviewSession(await apiRequest<unknown>("/api/interview/sessions", {
        method: "POST",
        body: JSON.stringify({ resume_id: Number(resumeId), job_role: jobRole, experience_level: experience, interview_type: type, difficulty, question_count: Number(count) }),
      }));
      router.push(`/interview/${result.id}`);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Your interview setup could not be saved.");
    } finally {
      setSubmitting(false);
    }
  }

  const selectClass = "mt-2 w-full rounded-xl border border-slate-200 bg-white px-3.5 py-3 text-sm text-slate-800 outline-none transition focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100";

  return <main className="min-h-screen bg-[#f8f9fc] text-slate-900">
    <header className="border-b border-slate-200/80 bg-white"><div className="mx-auto flex max-w-5xl items-center justify-between px-5 py-4 sm:px-8"><Link href="/" className="flex items-center gap-2.5 font-semibold"><span className="grid size-9 place-items-center rounded-xl bg-indigo-600 text-white"><Sparkles size={18}/></span>Prepwise</Link><Link href="/resume" className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 hover:text-indigo-700"><ArrowLeft size={16}/> Resume profile</Link></div></header>
    <div className="mx-auto max-w-5xl px-5 pb-16 pt-10 sm:px-8 sm:pt-14">
      <div className="mb-8 max-w-2xl"><p className="text-xs font-semibold uppercase tracking-[.17em] text-indigo-700">Step 02 · Your target role</p><h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">Configure your interview</h1><p className="mt-3 leading-7 text-slate-600">Set the focus and format for a practice session that fits your goals.</p></div>
      {error && <div role="alert" className="mb-5 flex gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"><TriangleAlert size={17} className="mt-0.5 shrink-0"/>{error}</div>}
      {!loadingResumes && resumes.length === 0 ? <section className="rounded-3xl border border-slate-200 bg-white p-7 text-center shadow-sm sm:p-12"><span className="mx-auto grid size-14 place-items-center rounded-2xl bg-violet-50 text-indigo-600"><FileText/></span><h2 className="mt-4 text-xl font-semibold">Upload a resume to get started</h2><p className="mx-auto mt-2 max-w-md text-sm leading-6 text-slate-500">Your interview setup is connected to a saved resume profile.</p><Link href="/resume" className="mt-6 inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white hover:bg-indigo-700">Upload resume <ArrowRight size={16}/></Link></section> : <form onSubmit={submit} className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_290px]">
        <section className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-8">
          <div className="mb-6 flex items-center gap-3"><span className="grid size-11 place-items-center rounded-xl bg-indigo-50 text-indigo-700"><BriefcaseBusiness size={20}/></span><div><h2 className="font-semibold">Interview preferences</h2><p className="mt-0.5 text-sm text-slate-500">Choose your profile and practice format.</p></div></div>
          <label className="block text-sm font-medium text-slate-700">Resume profile<select required value={resumeId} onChange={(e) => setResumeId(e.target.value)} disabled={loadingResumes} className={selectClass}><option value="">{loadingResumes ? "Loading saved resumes…" : "Select a resume"}</option>{resumes.map((resume) => <option key={resume.id} value={resume.id}>{resume.full_name || resume.original_filename} · {resume.original_filename}</option>)}</select></label>
          <div className="mt-5 grid gap-5 sm:grid-cols-2">
            <label className="text-sm font-medium text-slate-700">Target job role<input required list="job-role-suggestions" minLength={2} maxLength={80} value={jobRole} onChange={(e) => setJobRole(e.target.value)} placeholder="Choose or enter any job role" className={selectClass}/><datalist id="job-role-suggestions">{JOB_ROLES.map((role) => <option key={role} value={role}/>)}</datalist></label>
            <label className="text-sm font-medium text-slate-700">Experience level<select required value={experience} onChange={(e) => setExperience(e.target.value)} className={selectClass}><option value="">Select experience</option>{EXPERIENCE_LEVELS.map((level) => <option key={level}>{level}</option>)}</select></label>
            <label className="text-sm font-medium text-slate-700">Interview type<select required value={type} onChange={(e) => setType(e.target.value)} className={selectClass}><option value="">Select interview type</option>{INTERVIEW_TYPES.map((item) => <option key={item}>{item}</option>)}</select></label>
            <label className="text-sm font-medium text-slate-700">Difficulty<select required value={difficulty} onChange={(e) => setDifficulty(e.target.value)} className={selectClass}><option value="">Select difficulty</option>{DIFFICULTIES.map((item) => <option key={item}>{item}</option>)}</select></label>
          </div>
          <label className="mt-5 block max-w-xs text-sm font-medium text-slate-700">Number of questions<select required value={count} onChange={(e) => setCount(e.target.value)} className={selectClass}><option value="">Choose a question count</option>{QUESTION_COUNTS.map((item) => <option key={item} value={item}>{item} questions</option>)}</select></label>
          <button type="submit" disabled={loadingResumes || resumes.length === 0 || submitting} className="mt-7 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3.5 text-sm font-semibold text-white shadow-md shadow-indigo-600/15 transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300 sm:w-auto">{submitting ? <><LoaderCircle size={17} className="animate-spin"/>Saving setup…</> : <>Save interview setup <ArrowRight size={17}/></>}</button>
        </section>
        <aside className="h-fit rounded-3xl border border-slate-200 bg-white p-6"><span className="grid size-11 place-items-center rounded-xl bg-violet-50 text-indigo-700"><CheckCircle2 size={20}/></span><h2 className="mt-4 font-semibold">Your session plan</h2><p className="mt-2 text-sm leading-6 text-slate-500">After saving, generate questions grounded in your selected resume and the indexed technical books. The local Ollama model must be installed and running.</p><div className="mt-5 rounded-xl bg-slate-50 p-4 text-xs leading-5 text-slate-500">Generated questions are saved with this session so you can return to them later.</div></aside>
      </form>}
    </div>
  </main>;
}
