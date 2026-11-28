import Link from "next/link";
import { ArrowRight, BrainCircuit, ChartNoAxesCombined, FileText, Sparkles } from "lucide-react";

const benefits = [
  ["Practice that fits you", "Prepare from your background and the role you want."],
  ["Feedback you can use", "See what's working and where to improve next."],
  ["Progress you can see", "Build confidence with focused practice sessions."],
];

export default function Home() {
  return (
    <main className="min-h-screen overflow-hidden bg-[#f8f9fc] text-slate-900">
      <nav className="mx-auto flex max-w-7xl items-center justify-between px-6 py-6 lg:px-10">
        <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
          <span className="grid size-9 place-items-center rounded-xl bg-indigo-600 text-white"><BrainCircuit size={21} /></span>Prepwise
        </Link>
        <div className="hidden items-center gap-8 text-sm text-slate-600 md:flex">
          <a href="#how-it-works" className="hover:text-indigo-600">How it works</a>
          <a href="#features" className="hover:text-indigo-600">Features</a>
          <Link href="/knowledge-base" className="hover:text-indigo-600">Knowledge base</Link>
        </div>
        <Link href="/resume" className="rounded-full border border-slate-200 bg-white px-4 py-2 text-sm font-medium shadow-sm transition hover:border-indigo-200 hover:text-indigo-700">Get started</Link>
      </nav>

      <section className="relative mx-auto grid max-w-7xl items-center gap-14 px-6 pb-24 pt-16 lg:grid-cols-[1.05fr_.95fr] lg:px-10 lg:pb-32 lg:pt-24">
        <div className="absolute -left-40 top-16 -z-0 size-80 rounded-full bg-indigo-100/70 blur-3xl" />
        <div className="relative z-10">
          <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-indigo-100 bg-white/80 px-3.5 py-2 text-xs font-semibold text-indigo-700 shadow-sm"><Sparkles size={14} />YOUR NEXT INTERVIEW, BETTER PREPARED</div>
          <h1 className="max-w-2xl text-5xl font-semibold leading-[1.08] tracking-[-0.045em] sm:text-6xl lg:text-[4.35rem]">Show up ready for <span className="text-indigo-600">what&apos;s next.</span></h1>
          <p className="mt-6 max-w-xl text-lg leading-8 text-slate-600">Practice with a plan built around your experience and the role you want. Get thoughtful feedback and make every answer stronger.</p>
          <div className="mt-9 flex flex-wrap items-center gap-4">
            <Link href="/resume" className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 transition hover:bg-indigo-700">Start practicing <ArrowRight size={17} /></Link>
            <span className="text-sm text-slate-500">A clearer path to interview confidence</span>
          </div>
          <div className="mt-12 flex items-center gap-3 text-sm text-slate-500">
            <div className="flex -space-x-2"><span className="grid size-8 place-items-center rounded-full border-2 border-[#f8f9fc] bg-amber-100 text-xs font-bold text-amber-800">A</span><span className="grid size-8 place-items-center rounded-full border-2 border-[#f8f9fc] bg-sky-100 text-xs font-bold text-sky-800">M</span><span className="grid size-8 place-items-center rounded-full border-2 border-[#f8f9fc] bg-emerald-100 text-xs font-bold text-emerald-800">J</span></div>
            <span><strong className="text-slate-800">Practice with purpose.</strong> Grow at your own pace.</span>
          </div>
        </div>

        <div className="relative z-10 mx-auto w-full max-w-[540px]">
          <div className="absolute -right-5 -top-5 size-28 rounded-3xl bg-violet-200/70 blur-2xl" />
          <div className="relative rounded-[2rem] border border-white bg-white p-5 shadow-[0_30px_90px_-35px_rgba(49,46,129,.3)] sm:p-7">
            <div className="flex items-center justify-between"><div><p className="text-xs font-medium uppercase tracking-[.16em] text-slate-400">Your practice plan</p><h2 className="mt-1 text-lg font-semibold">Backend Engineer</h2></div><span className="rounded-full bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-700">Ready to begin</span></div>
            <div className="mt-6 rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-600 p-5 text-white">
              <div className="flex items-center justify-between"><span className="text-sm font-medium text-indigo-100">Interview readiness</span><ChartNoAxesCombined size={19} className="text-indigo-200" /></div>
              <div className="mt-4 flex items-end gap-2"><span className="text-4xl font-semibold">78</span><span className="pb-1 text-sm text-indigo-100">/ 100</span><span className="ml-auto rounded-lg bg-white/15 px-2.5 py-1 text-xs">+12 this week</span></div>
              <div className="mt-4 h-2 overflow-hidden rounded-full bg-white/20"><div className="h-full w-[78%] rounded-full bg-white" /></div>
            </div>
            <div className="mt-6 space-y-3">
              <p className="text-xs font-semibold uppercase tracking-[.13em] text-slate-400">Today&apos;s focus</p>
              <div className="flex items-center gap-4 rounded-2xl border border-slate-100 p-4"><span className="grid size-11 shrink-0 place-items-center rounded-xl bg-indigo-50 text-indigo-600"><FileText size={20} /></span><div className="min-w-0 flex-1"><p className="text-sm font-semibold">Tell me about a project you&apos;re proud of</p><p className="mt-1 text-xs text-slate-500">Behavioral · about 5 minutes</p></div><ArrowRight size={17} className="text-slate-400" /></div>
              <div className="flex items-center justify-between px-1 pt-1 text-sm"><span className="text-slate-500">Your plan</span><span className="font-medium text-slate-700">3 of 5 sessions complete</span></div>
              <div className="h-1.5 overflow-hidden rounded-full bg-slate-100"><div className="h-full w-3/5 rounded-full bg-indigo-500" /></div>
            </div>
            <div className="absolute -bottom-5 -left-6 hidden items-center gap-3 rounded-2xl border border-slate-100 bg-white p-3.5 shadow-xl sm:flex"><span className="grid size-10 place-items-center rounded-xl bg-emerald-50 text-emerald-600"><Sparkles size={19} /></span><div><p className="text-xs font-semibold">Personalized feedback</p><p className="mt-0.5 text-[11px] text-slate-500">One step at a time</p></div></div>
          </div>
        </div>
      </section>

      <section id="features" className="border-y border-slate-200/70 bg-white py-12">
        <div className="mx-auto grid max-w-7xl gap-8 px-6 sm:grid-cols-3 lg:px-10">
          {benefits.map(([title, detail]) => <div key={title}><p className="font-semibold">{title}</p><p className="mt-1.5 text-sm leading-6 text-slate-500">{detail}</p></div>)}
        </div>
      </section>
      <section id="how-it-works" className="mx-auto max-w-7xl px-6 py-16 text-center lg:px-10"><p className="text-sm font-semibold text-indigo-600">A SIMPLE WAY TO GET READY</p><h2 className="mt-3 text-3xl font-semibold tracking-tight">Make your preparation count</h2><p className="mx-auto mt-3 max-w-2xl text-slate-600">Start with your experience, focus on the job you want, and turn practice into progress.</p></section>
      <footer className="border-t border-slate-200/70 px-6 py-6 text-center text-xs text-slate-500">Prepwise · Thoughtful practice for your next opportunity</footer>
    </main>
  );
}
