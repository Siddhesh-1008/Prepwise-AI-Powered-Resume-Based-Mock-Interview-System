"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import {
  AlertCircle,
  ArrowLeft,
  Check,
  CheckCircle2,
  FileText,
  LoaderCircle,
  Save,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import ResumeProfileEditor from "@/components/resume/ResumeProfileEditor";
import { apiRequest, ApiError, uploadRequest } from "@/lib/api";
import { parseResumeRecord, type ResumeProfile, type ResumeRecord } from "@/lib/schemas";

const MAX_FILE_SIZE = 5 * 1024 * 1024;

type Notice = { kind: "success" | "error"; message: string } | null;
type UploadStage = "idle" | "uploading" | "parsing";

function formatFileSize(bytes: number) {
  if (bytes < 1024 * 1024) return Math.max(1, Math.round(bytes / 1024)) + " KB";
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function ErrorMessage({ message }: { message: string }) {
  return (
    <div role="alert" className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
      <AlertCircle size={18} className="mt-0.5 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

export default function ResumePage({ initialResumeId }: { initialResumeId: string | null }) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [resume, setResume] = useState<ResumeRecord | null>(null);
  const [profile, setProfile] = useState<ResumeProfile | null>(null);
  const [savedProfile, setSavedProfile] = useState<ResumeProfile | null>(null);
  const [stage, setStage] = useState<UploadStage>("idle");
  const [progress, setProgress] = useState(0);
  const [isLoadingRecord, setIsLoadingRecord] = useState(Boolean(initialResumeId));
  const [isSaving, setIsSaving] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [notice, setNotice] = useState<Notice>(null);

  useEffect(() => {
    const resumeId = initialResumeId;
    if (!resumeId || !/^\d+$/.test(resumeId)) return;

    let cancelled = false;
    apiRequest<unknown>("/api/resume/" + resumeId)
      .then((response) => {
        const record = parseResumeRecord(response);
        if (cancelled) return;
        setResume(record);
        setProfile(record.parsed_profile);
        setSavedProfile(record.parsed_profile);
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setNotice({
          kind: "error",
          message: error instanceof Error ? error.message : "The saved resume could not be loaded.",
        });
        window.history.replaceState(null, "", "/resume");
      })
      .finally(() => {
        if (!cancelled) setIsLoadingRecord(false);
      });

    return () => {
      cancelled = true;
    };
  }, [initialResumeId]);

  const chooseFile = useCallback((file: File | undefined) => {
    setNotice(null);
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setSelectedFile(null);
      setNotice({ kind: "error", message: "Choose a PDF file to continue." });
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      setSelectedFile(null);
      setNotice({ kind: "error", message: "This file is over the 5 MB limit. Choose a smaller PDF." });
      return;
    }
    setSelectedFile(file);
  }, []);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    chooseFile(event.target.files?.[0]);
    event.target.value = "";
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (isBusy) return;
    chooseFile(event.dataTransfer.files?.[0]);
  };

  async function handleUpload() {
    if (!selectedFile || stage !== "idle") return;
    setNotice(null);
    setStage("uploading");
    setProgress(0);
    try {
      const response = await uploadRequest<unknown>("/api/resume/upload", selectedFile, (percentage) => {
        setProgress(percentage);
        if (percentage >= 100) setStage("parsing");
      });
      const record = parseResumeRecord(response);
      setResume(record);
      setProfile(record.parsed_profile);
      setSavedProfile(record.parsed_profile);
      setSelectedFile(null);
      setNotice({ kind: "success", message: "Your resume was parsed. Review the profile and correct anything that needs an update." });
      window.history.replaceState(null, "", "/resume?id=" + record.id);
    } catch (error: unknown) {
      setNotice({
        kind: "error",
        message: error instanceof ApiError || error instanceof Error
          ? error.message
          : "The resume could not be processed. Please try again.",
      });
    } finally {
      setStage("idle");
    }
  }

  async function handleSaveProfile() {
    if (!resume || !profile || isSaving) return;
    setIsSaving(true);
    setNotice(null);
    try {
      const response = await apiRequest<unknown>("/api/resume/" + resume.id, {
        method: "PATCH",
        body: JSON.stringify({ parsed_profile: profile }),
      });
      const updated = parseResumeRecord(response);
      setResume(updated);
      setProfile(updated.parsed_profile);
      setSavedProfile(updated.parsed_profile);
      setNotice({ kind: "success", message: "Your profile changes have been saved." });
    } catch (error: unknown) {
      setNotice({
        kind: "error",
        message: error instanceof Error ? error.message : "Your profile could not be saved.",
      });
    } finally {
      setIsSaving(false);
    }
  }

  async function handleDeleteResume() {
    if (!resume || isDeleting) return;
    if (!window.confirm("Delete this saved resume and its uploaded PDF? This cannot be undone.")) return;
    setIsDeleting(true);
    setNotice(null);
    try {
      await apiRequest<void>("/api/resume/" + resume.id, { method: "DELETE" });
      setResume(null);
      setProfile(null);
      setSavedProfile(null);
      setSelectedFile(null);
      window.history.replaceState(null, "", "/resume");
      setNotice({ kind: "success", message: "The saved resume and uploaded PDF were deleted." });
    } catch (error: unknown) {
      setNotice({
        kind: "error",
        message: error instanceof Error ? error.message : "The resume could not be deleted.",
      });
    } finally {
      setIsDeleting(false);
    }
  }

  const isBusy = stage !== "idle";
  const hasUnsavedChanges =
    profile !== null && savedProfile !== null && JSON.stringify(profile) !== JSON.stringify(savedProfile);

  return (
    <main className="min-h-screen bg-[#f8f9fc] text-slate-900">
      <header className="border-b border-slate-200/80 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4 sm:px-8">
          <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
            <span className="grid size-9 place-items-center rounded-xl bg-indigo-600 text-white"><Sparkles size={18} /></span>
            Prepwise
          </Link>
          <span className="hidden text-sm text-slate-500 sm:inline">Your interview preparation workspace</span>
          <Link href="/" className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 transition hover:text-indigo-700">
            <ArrowLeft size={16} /> <span className="hidden sm:inline">Back to home</span><span className="sm:hidden">Home</span>
          </Link>
        </div>
      </header>

      <div className="mx-auto max-w-6xl px-5 pb-16 pt-9 sm:px-8 sm:pt-12">
        <div className="mb-8 max-w-3xl">
          <p className="text-xs font-semibold uppercase tracking-[.17em] text-indigo-700">Step 01 · Your experience</p>
          <h1 className="mt-3 text-3xl font-semibold tracking-tight text-slate-950 sm:text-4xl">Build your interview-ready profile</h1>
          <p className="mt-3 max-w-2xl text-base leading-7 text-slate-600">
            Upload your resume to create a clear starting point. You can review and edit every detail before using it for interview practice.
          </p>
        </div>

        {notice && (
          <div className="mb-5" aria-live="polite">
            {notice.kind === "error" ? (
              <ErrorMessage message={notice.message} />
            ) : (
              <div role="status" className="flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
                <CheckCircle2 size={18} className="mt-0.5 shrink-0" /><span>{notice.message}</span>
              </div>
            )}
          </div>
        )}

        {isLoadingRecord ? (
          <div className="flex min-h-64 items-center justify-center rounded-3xl border border-slate-200 bg-white">
            <div className="text-center">
              <LoaderCircle size={28} className="mx-auto animate-spin text-indigo-600" />
              <p className="mt-3 text-sm font-medium text-slate-700">Loading your saved profile…</p>
            </div>
          </div>
        ) : resume && profile ? (
          <div className="grid gap-7 lg:grid-cols-[250px_minmax(0,1fr)]">
            <aside className="h-fit rounded-2xl border border-slate-200 bg-white p-5 lg:sticky lg:top-6">
              <div className="flex items-start gap-3">
                <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-violet-50 text-indigo-700"><FileText size={20} /></span>
                <div className="min-w-0">
                  <p className="text-xs font-medium uppercase tracking-wider text-slate-400">Uploaded resume</p>
                  <p className="mt-1 break-words text-sm font-semibold text-slate-800">{resume.original_filename}</p>
                </div>
              </div>
              <div className="mt-5 flex items-center gap-2 rounded-xl bg-emerald-50 px-3 py-2.5 text-sm font-medium text-emerald-800">
                <CheckCircle2 size={17} /> Profile extracted
              </div>
              <div className="mt-6 border-t border-slate-100 pt-5">
                <div className="flex items-center justify-between text-xs text-slate-500"><span>Profile sections</span><span>7</span></div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-100"><div className="h-full w-full rounded-full bg-indigo-500" /></div>
                <p className="mt-3 text-xs leading-5 text-slate-500">Review each section. Anything not found in the document is left blank for you to complete.</p>
              </div>
              <Link href={`/configure?resume_id=${resume.id}`} className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-3 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700">
                Configure interview <Sparkles size={16} />
              </Link>
              <button
                type="button"
                onClick={handleDeleteResume}
                disabled={isDeleting}
                className="mt-6 inline-flex w-full items-center justify-center gap-2 rounded-xl border border-slate-200 px-3 py-2.5 text-sm font-medium text-slate-600 transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-60"
              >
                {isDeleting ? <LoaderCircle size={16} className="animate-spin" /> : <Trash2 size={16} />}
                {isDeleting ? "Deleting…" : "Delete saved resume"}
              </button>
            </aside>

            <section>
              <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                <div>
                  <h2 className="text-xl font-semibold tracking-tight text-slate-900">Resume profile</h2>
                  <p className="mt-1 text-sm text-slate-500">Update the information to keep your profile accurate.</p>
                </div>
                <button
                  type="button"
                  onClick={handleSaveProfile}
                  disabled={!hasUnsavedChanges || isSaving}
                  className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
                >
                  {isSaving ? <LoaderCircle size={16} className="animate-spin" /> : hasUnsavedChanges ? <Save size={16} /> : <Check size={16} />}
                  {isSaving ? "Saving…" : hasUnsavedChanges ? "Save changes" : "All changes saved"}
                </button>
              </div>
              <div className="mb-4 flex items-start gap-2.5 rounded-xl border border-violet-100 bg-violet-50/80 px-4 py-3 text-sm leading-6 text-violet-900">
                <ShieldCheck size={18} className="mt-1 shrink-0 text-violet-700" />
                <p>Resume details are parsed locally by rules in the API. Please confirm the extracted information before relying on it.</p>
              </div>
              <ResumeProfileEditor profile={profile} onChange={setProfile} disabled={isSaving || isDeleting} />
            </section>
          </div>
        ) : (
          <section className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
            <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-8">
              <div className="mb-6">
                <h2 className="text-lg font-semibold text-slate-900">Upload your resume</h2>
                <p className="mt-1 text-sm leading-6 text-slate-500">We’ll extract the text and prepare an editable profile for you to review.</p>
              </div>

              <div
                onDragEnter={(event) => { event.preventDefault(); setIsDragging(true); }}
                onDragOver={(event) => event.preventDefault()}
                onDragLeave={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setIsDragging(false);
                }}
                onDrop={handleDrop}
                className={"rounded-2xl border-2 border-dashed px-5 py-10 text-center transition sm:px-10 " + (
                  isDragging ? "border-indigo-500 bg-violet-50" : "border-slate-200 bg-slate-50/70 hover:border-violet-300"
                )}
              >
                <div className="mx-auto grid size-14 place-items-center rounded-2xl bg-white text-indigo-600 shadow-sm ring-1 ring-slate-100">
                  <UploadCloud size={25} />
                </div>
                <p className="mt-4 text-base font-semibold text-slate-800">Drop your PDF resume here</p>
                <p className="mt-1.5 text-sm text-slate-500">or choose a file from your device</p>
                <input ref={fileInput} type="file" accept=".pdf,application/pdf" className="sr-only" onChange={handleFileChange} aria-label="Choose a PDF resume" />
                <button
                  type="button"
                  onClick={() => fileInput.current?.click()}
                  disabled={isBusy}
                  className="mt-5 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 shadow-sm transition hover:border-indigo-200 hover:text-indigo-700 disabled:opacity-50"
                >
                  Browse files
                </button>
                <p className="mt-4 text-xs text-slate-400">PDF only · maximum 5 MB</p>
              </div>

              {selectedFile && (
                <div className="mt-4 flex flex-col gap-3 rounded-2xl border border-indigo-100 bg-indigo-50/50 p-4 sm:flex-row sm:items-center">
                  <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-white text-indigo-600"><FileText size={19} /></span>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-slate-800">{selectedFile.name}</p>
                    <p className="mt-0.5 text-xs text-slate-500">{formatFileSize(selectedFile.size)} · PDF document</p>
                  </div>
                  {!isBusy && (
                    <button type="button" onClick={() => setSelectedFile(null)} className="self-end rounded-lg p-2 text-slate-400 transition hover:bg-white hover:text-slate-700 sm:self-auto" aria-label="Remove selected file">
                      <X size={17} />
                    </button>
                  )}
                </div>
              )}

              {isBusy && (
                <div className="mt-5 rounded-2xl border border-violet-100 bg-violet-50/60 p-4" role="status" aria-live="polite">
                  <div className="flex items-center gap-3">
                    <LoaderCircle size={19} className="shrink-0 animate-spin text-indigo-600" />
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-semibold text-slate-800">{stage === "parsing" ? "Reading and parsing your resume…" : "Uploading your PDF…"}</p>
                      <p className="mt-0.5 text-xs text-slate-500">{stage === "parsing" ? "Extracting text and organizing profile details." : progress + "% uploaded"}</p>
                    </div>
                  </div>
                  <div className="mt-3 h-2 overflow-hidden rounded-full bg-white">
                    <div className={"h-full rounded-full bg-indigo-600 transition-all duration-300 " + (stage === "parsing" ? "w-full animate-pulse" : "")} style={stage === "parsing" ? undefined : { width: progress + "%" }} />
                  </div>
                </div>
              )}

              <button
                type="button"
                onClick={handleUpload}
                disabled={!selectedFile || isBusy}
                className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3.5 text-sm font-semibold text-white shadow-md shadow-indigo-600/15 transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:shadow-none"
              >
                {isBusy ? <LoaderCircle size={17} className="animate-spin" /> : <Sparkles size={17} />}
                {isBusy ? (stage === "parsing" ? "Parsing resume…" : "Uploading resume…") : "Upload and parse resume"}
              </button>
            </div>

            <aside className="h-fit rounded-3xl border border-slate-200 bg-white p-6">
              <span className="grid size-11 place-items-center rounded-xl bg-violet-50 text-indigo-700"><Sparkles size={20} /></span>
              <h2 className="mt-4 text-base font-semibold text-slate-900">What happens next?</h2>
              <ol className="mt-4 space-y-4">
                {[
                  ["Text extraction", "The API reads selectable text across PDF pages."],
                  ["Profile draft", "A rule-based parser identifies details it can verify."],
                  ["Your review", "Edit or complete every field before saving changes."],
                ].map(([title, description], index) => (
                  <li key={title} className="flex gap-3">
                    <span className="grid size-6 shrink-0 place-items-center rounded-full bg-indigo-50 text-xs font-semibold text-indigo-700">{index + 1}</span>
                    <div><p className="text-sm font-medium text-slate-800">{title}</p><p className="mt-1 text-xs leading-5 text-slate-500">{description}</p></div>
                  </li>
                ))}
              </ol>
              <div className="mt-5 rounded-xl bg-slate-50 p-3.5 text-xs leading-5 text-slate-500">
                Scanned PDFs without selectable text need OCR and can’t be parsed in this phase.
              </div>
            </aside>
          </section>
        )}
      </div>
    </main>
  );
}
