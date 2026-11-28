"use client";

import Link from "next/link";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { ArrowLeft, BookOpen, CheckCircle2, Database, FileText, LoaderCircle, Search, Sparkles, TriangleAlert, UploadCloud } from "lucide-react";
import { apiRequest } from "@/lib/api";
import { parseResumeSelections, type ResumeSelection } from "@/lib/schemas";

type Book = { book_name: string; file_name: string; file_size: number; status: "not_indexed" | "indexed" | "out_of_date" | "error"; page_count: number; chunk_count: number; message: string | null; indexed_at: string | null };
type RetrievedChunk = { chunk_id: number | string; source_type: "book" | "resume"; book_name: string | null; file_name: string; page_start: number | null; page_end: number | null; resume_id: number | null; text: string; distance: number; score: number };
type BookList = { discovered: number; indexed: number; out_of_date: number; not_indexed: number; failed: number; books: Book[] };
type IngestionReport = { discovered: number; indexed: number; skipped: number; failed: number; page_count: number; chunk_count: number; books: Array<Book & { status: "indexed" | "skipped" | "error" }> };

function parseBookList(value: unknown): BookList {
  if (typeof value !== "object" || value === null || !Array.isArray((value as Record<string, unknown>).books)) throw new Error("The API returned an invalid book list.");
  const list = value as BookList;
  if (!list.books.every((book) => typeof book.file_name === "string" && typeof book.book_name === "string" && typeof book.status === "string" && typeof book.chunk_count === "number")) throw new Error("The API returned incomplete book information.");
  return list;
}

function parseResults(value: unknown): RetrievedChunk[] {
  if (typeof value !== "object" || value === null || !Array.isArray((value as Record<string, unknown>).results)) throw new Error("The API returned an invalid search response.");
  const results = (value as { results: unknown[] }).results;
  if (!results.every((item) => typeof item === "object" && item !== null && typeof (item as Record<string, unknown>).text === "string" && ["book", "resume"].includes(String((item as Record<string, unknown>).source_type)) && typeof (item as Record<string, unknown>).distance === "number")) throw new Error("The API returned incomplete search results.");
  return results as RetrievedChunk[];
}

function statusStyle(status: Book["status"]) {
  if (status === "indexed") return "bg-emerald-50 text-emerald-700";
  if (status === "error") return "bg-rose-50 text-rose-700";
  if (status === "out_of_date") return "bg-amber-50 text-amber-700";
  return "bg-slate-100 text-slate-600";
}

export default function KnowledgeBaseClient() {
  const [bookList, setBookList] = useState<BookList | null>(null);
  const [resumes, setResumes] = useState<ResumeSelection[]>([]);
  const [resumeId, setResumeId] = useState("");
  const [role, setRole] = useState("");
  const [query, setQuery] = useState("");
  const [includeResume, setIncludeResume] = useState(false);
  const [includeBooks, setIncludeBooks] = useState(true);
  const [loading, setLoading] = useState(true);
  const [ingesting, setIngesting] = useState(false);
  const [indexingResume, setIndexingResume] = useState(false);
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<RetrievedChunk[]>([]);
  const [ingestion, setIngestion] = useState<IngestionReport | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refresh = useCallback(async () => {
    const [booksResponse, resumeResponse] = await Promise.all([
      apiRequest<unknown>("/api/rag/books"),
      apiRequest<unknown>("/api/resume"),
    ]);
    setBookList(parseBookList(booksResponse));
    setResumes(parseResumeSelections(resumeResponse));
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([apiRequest<unknown>("/api/rag/books"), apiRequest<unknown>("/api/resume")])
      .then(([booksResponse, resumeResponse]) => {
        if (!active) return;
        setBookList(parseBookList(booksResponse));
        setResumes(parseResumeSelections(resumeResponse));
      })
      .catch((reason: unknown) => { if (active) setError(reason instanceof Error ? reason.message : "The knowledge base could not be loaded."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  async function ingest() {
    if (ingesting) return;
    setIngesting(true); setError(""); setNotice(""); setIngestion(null);
    try {
      const report = await apiRequest<IngestionReport>("/api/rag/ingest", { method: "POST", body: JSON.stringify({}) });
      setIngestion(report);
      await refresh();
      setNotice(report.failed ? `Indexing finished with ${report.failed} failed document(s). Review each status below.` : `Indexing finished: ${report.indexed} indexed and ${report.skipped} unchanged.`);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Book ingestion could not be completed.");
    } finally { setIngesting(false); }
  }

  async function indexResume() {
    if (!resumeId || indexingResume) return;
    setIndexingResume(true); setError(""); setNotice("");
    try {
      const response = await apiRequest<{ status: string; chunk_count: number }>(`/api/rag/resume/index/${resumeId}`, { method: "POST" });
      setNotice(`Resume context ${response.status}: ${response.chunk_count} chunk(s) available for retrieval.`);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Resume indexing could not be completed.");
    } finally { setIndexingResume(false); }
  }

  async function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (searching || !query.trim()) return;
    setSearching(true); setError(""); setNotice(""); setResults([]);
    try {
      const response = await apiRequest<unknown>("/api/rag/retrieve", {
        method: "POST",
        body: JSON.stringify({ query: query.trim(), top_k: 5, job_role: role || null, resume_id: includeResume ? Number(resumeId) : null, include_books: includeBooks, include_resume: includeResume }),
      });
      setResults(parseResults(response));
      if (!(response as { results: unknown[] }).results.length) setNotice("No matching passages were found. Try different terms or index the resume context first.");
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Semantic search could not be completed.");
    } finally { setSearching(false); }
  }

  const totalChunks = bookList?.books.reduce((sum, book) => sum + (book.status === "indexed" ? book.chunk_count : 0), 0) ?? 0;
  const totalPages = bookList?.books.reduce((sum, book) => sum + (book.status === "indexed" ? book.page_count : 0), 0) ?? 0;
  const fieldClass = "mt-2 w-full rounded-xl border border-slate-200 bg-white px-3.5 py-3 text-sm text-slate-800 outline-none transition focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100";
  const stats: Array<{ label: string; value: string | number; icon: typeof FileText }> = [
    { label: "Discovered PDFs", value: bookList?.discovered ?? "â€”", icon: FileText },
    { label: "Indexed books", value: bookList?.indexed ?? "â€”", icon: BookOpen },
    { label: "Indexed pages", value: totalPages, icon: BookOpen },
    { label: "Book chunks", value: totalChunks, icon: Database },
  ];

  return <main className="min-h-screen bg-[#f8f9fc] text-slate-900">
    <header className="border-b border-slate-200/80 bg-white"><div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4 sm:px-8"><Link href="/" className="flex items-center gap-2.5 font-semibold"><span className="grid size-9 place-items-center rounded-xl bg-indigo-600 text-white"><Sparkles size={18}/></span>Prepwise</Link><Link href="/" className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 hover:text-indigo-700"><ArrowLeft size={16}/> Home</Link></div></header>
    <div className="mx-auto max-w-6xl px-5 pb-16 pt-9 sm:px-8 sm:pt-12">
      <div className="mb-8 flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between"><div><p className="text-xs font-semibold uppercase tracking-[.17em] text-indigo-700">Phase 04 Â· Retrieval</p><h1 className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">Knowledge base</h1><p className="mt-3 max-w-2xl text-base leading-7 text-slate-600">Index the provided technical books and retrieve cited passages for interview preparation.</p></div><button type="button" onClick={ingest} disabled={ingesting || loading || !bookList?.discovered} className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300">{ingesting ? <LoaderCircle size={17} className="animate-spin"/> : <UploadCloud size={17}/>} {ingesting ? "Indexing source PDFsâ€¦" : "Ingest / re-index books"}</button></div>
      {error && <div role="alert" className="mb-5 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"><TriangleAlert size={18} className="mt-0.5 shrink-0"/>{error}</div>}
      {notice && <div role="status" className="mb-5 flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800"><CheckCircle2 size={18} className="mt-0.5 shrink-0"/>{notice}</div>}
      <section className="mb-7 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map(({ label, value, icon: Icon }) => <article key={label} className="rounded-2xl border border-slate-200 bg-white p-5"><div className="flex items-center justify-between"><p className="text-sm font-medium text-slate-500">{label}</p><span className="grid size-9 place-items-center rounded-xl bg-indigo-50 text-indigo-600"><Icon size={18}/></span></div><p className="mt-4 text-3xl font-semibold tracking-tight">{loading ? <LoaderCircle size={24} className="animate-spin text-indigo-500"/> : value}</p></article>)}
      </section>
      {ingestion && <div className="mb-6 rounded-2xl border border-indigo-100 bg-indigo-50/70 p-4 text-sm text-indigo-950"><strong>Latest run:</strong> {ingestion.discovered} discovered Â· {ingestion.indexed} indexed Â· {ingestion.skipped} unchanged Â· {ingestion.failed} failed Â· {ingestion.page_count} pages Â· {ingestion.chunk_count} chunks</div>}
      <section className="mb-7 rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7"><div className="mb-5"><h2 className="text-lg font-semibold">Source documents</h2><p className="mt-1 text-sm text-slate-500">PDFs are read from the existing project Books folder. Original files are left untouched.</p></div>{loading ? <p className="flex items-center gap-2 py-6 text-sm text-slate-500"><LoaderCircle size={17} className="animate-spin"/>Discovering local PDF filesâ€¦</p> : !bookList?.books.length ? <p className="rounded-xl bg-amber-50 p-4 text-sm text-amber-800">No PDFs were found in the configured Books directory.</p> : <div className="overflow-x-auto"><table className="w-full min-w-[650px] text-left text-sm"><thead><tr className="border-b border-slate-100 text-xs uppercase tracking-wide text-slate-400"><th className="pb-3 pr-4 font-medium">Book / file</th><th className="pb-3 pr-4 font-medium">Status</th><th className="pb-3 pr-4 font-medium">Pages</th><th className="pb-3 font-medium">Chunks</th></tr></thead><tbody>{bookList.books.map((book) => <tr key={book.file_name} className="border-b border-slate-50 last:border-0"><td className="py-4 pr-4"><p className="font-medium text-slate-800">{book.book_name}</p><p className="mt-1 break-all text-xs text-slate-400">{book.file_name}</p>{book.message && <p className="mt-1 text-xs text-rose-700">{book.message}</p>}</td><td className="py-4 pr-4"><span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${statusStyle(book.status)}`}>{book.status.replace("_", " ")}</span></td><td className="py-4 pr-4 text-slate-600">{book.page_count}</td><td className="py-4 text-slate-600">{book.chunk_count}</td></tr>)}</tbody></table></div>}</section>
      <div className="grid gap-7 lg:grid-cols-[minmax(0,1fr)_300px]">
        <section className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7"><div className="mb-5 flex items-center gap-3"><span className="grid size-10 place-items-center rounded-xl bg-indigo-50 text-indigo-700"><Search size={19}/></span><div><h2 className="font-semibold">Semantic search</h2><p className="mt-0.5 text-sm text-slate-500">Search books, a selected candidate resume, or both as separate sources.</p></div></div><form onSubmit={search}><label className="block text-sm font-medium text-slate-700">What would you like to find?<textarea required minLength={2} maxLength={2000} rows={3} value={query} onChange={(event) => setQuery(event.target.value)} placeholder="For example: How does decision tree learning handle overfitting?" className={fieldClass}/></label><div className="mt-4 grid gap-4 sm:grid-cols-2"><label className="text-sm font-medium text-slate-700">Target role (optional)<input value={role} onChange={(event) => setRole(event.target.value)} maxLength={80} placeholder="e.g. Data Scientist" className={fieldClass}/></label><label className="text-sm font-medium text-slate-700">Candidate resume<select value={resumeId} onChange={(event) => setResumeId(event.target.value)} className={fieldClass}><option value="">Select a saved resume</option>{resumes.map((resume) => <option key={resume.id} value={resume.id}>Resume #{resume.id} Â· {resume.full_name || resume.original_filename} Â· {resume.original_filename}</option>)}</select></label></div><div className="mt-4 flex flex-col gap-3 sm:flex-row sm:gap-6"><label className="flex items-center gap-2.5 text-sm text-slate-600"><input type="checkbox" checked={includeBooks} onChange={(event) => setIncludeBooks(event.target.checked)} className="size-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"/>Include book context</label><label className="flex items-center gap-2.5 text-sm text-slate-600"><input type="checkbox" checked={includeResume} onChange={(event) => setIncludeResume(event.target.checked)} disabled={!resumeId} className="size-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"/>Include candidate resume context</label></div>{includeResume && <button type="button" onClick={indexResume} disabled={!resumeId || indexingResume} className="mt-3 inline-flex items-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50">{indexingResume ? <LoaderCircle size={14} className="animate-spin"/> : <Database size={14}/>} {indexingResume ? "Indexing resumeâ€¦" : "Index / refresh selected resume"}</button>}<button type="submit" disabled={searching || !query.trim() || (!includeBooks && !includeResume) || (includeResume && !resumeId)} className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300 sm:w-auto">{searching ? <LoaderCircle size={16} className="animate-spin"/> : <Search size={16}/>} {searching ? "Searching locallyâ€¦" : "Search knowledge base"}</button></form>
          {results.length > 0 && <div className="mt-7 space-y-4"><h3 className="text-sm font-semibold text-slate-800">Retrieved passages ({results.length})</h3>{results.map((item, index) => <article key={`${item.source_type}-${item.file_name}-${item.chunk_id}-${index}`} className="rounded-2xl border border-slate-200 p-4 sm:p-5"><div className="flex flex-wrap items-center gap-2"><span className={`rounded-full px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide ${item.source_type === "book" ? "bg-violet-50 text-violet-700" : "bg-sky-50 text-sky-700"}`}>{item.source_type}</span><span className="text-sm font-semibold text-slate-800">{item.source_type === "book" ? item.book_name : `Resume #${item.resume_id}`}</span>{item.page_start !== null && <span className="text-xs text-slate-500">Page{item.page_end !== item.page_start ? `s ${item.page_start}â€“${item.page_end}` : ` ${item.page_start}`}</span>}<span className="ml-auto text-xs text-slate-400" title="Cosine similarity is a vector-distance measure, not answer accuracy.">Cosine similarity {Math.round(item.score * 100)}%</span></div><p className="mt-1 break-all text-xs text-slate-400">{item.file_name}</p><p className="mt-3 whitespace-pre-wrap text-sm leading-6 text-slate-700">{item.text}</p></article>)}</div>}
        </section>
        <aside className="h-fit rounded-3xl border border-slate-200 bg-white p-6"><span className="grid size-11 place-items-center rounded-xl bg-violet-50 text-indigo-700"><Sparkles size={20}/></span><h2 className="mt-4 font-semibold">Local retrieval</h2><p className="mt-2 text-sm leading-6 text-slate-500">ChromaDB stores searchable text chunks and metadata separately from the SQLite application database.</p><ul className="mt-4 space-y-3 text-sm text-slate-600"><li className="flex gap-2"><CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-600"/>Book passages retain their source page range.</li><li className="flex gap-2"><CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-600"/>Resume retrieval is restricted to the selected resume ID.</li><li className="flex gap-2"><CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-600"/>The local MiniLM model needs no paid API key.</li></ul></aside>
      </div>
    </div>
  </main>;
}
