import {
  Award,
  BriefcaseBusiness,
  Code2,
  GraduationCap,
  UserRound,
  type LucideIcon,
} from "lucide-react";
import type { ReactNode } from "react";
import type { ResumeProfile } from "@/lib/schemas";

type ListKey = Exclude<keyof ResumeProfile, "full_name" | "email" | "phone">;
type Props = {
  profile: ResumeProfile;
  onChange: (profile: ResumeProfile) => void;
  disabled?: boolean;
};

function Section({
  icon: Icon,
  title,
  description,
  children,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
  children: ReactNode;
}) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 sm:p-6">
      <div className="mb-5 flex items-start gap-3">
        <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-violet-50 text-violet-700">
          <Icon size={19} />
        </span>
        <div>
          <h2 className="font-semibold text-slate-900">{title}</h2>
          <p className="mt-1 text-sm leading-5 text-slate-500">{description}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

function ListEditor({
  label,
  value,
  onChange,
  disabled,
}: {
  label: string;
  value: string[];
  onChange: (value: string[]) => void;
  disabled?: boolean;
}) {
  return (
    <label className="block">
      <span className="mb-2 block text-sm font-medium text-slate-700">{label}</span>
      <textarea
        value={value.join("\n")}
        onChange={(event) => onChange(event.target.value.split("\n"))}
        disabled={disabled}
        rows={Math.min(5, Math.max(3, value.length + 1))}
        placeholder="One item per line. Add details you want included in your profile."
        className="w-full resize-y rounded-xl border border-slate-200 bg-white px-3.5 py-3 text-sm leading-6 text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-violet-400 focus:ring-4 focus:ring-violet-100 disabled:bg-slate-50"
      />
      {value.length === 0 && (
        <span className="mt-1.5 block text-xs text-slate-400">
          Nothing was confidently extracted. You can add it here.
        </span>
      )}
    </label>
  );
}

export default function ResumeProfileEditor({ profile, onChange, disabled }: Props) {
  const updateList = (key: ListKey, value: string[]) => {
    onChange({ ...profile, [key]: value });
  };

  const updateText = (key: "full_name" | "email" | "phone", value: string) => {
    onChange({ ...profile, [key]: value });
  };

  const inputClass =
    "w-full rounded-xl border border-slate-200 bg-white px-3.5 py-3 text-sm text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-violet-400 focus:ring-4 focus:ring-violet-100 disabled:bg-slate-50";

  return (
    <div className="space-y-4">
      <Section icon={UserRound} title="Candidate information" description="Review your contact details before you continue.">
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="block sm:col-span-2">
            <span className="mb-2 block text-sm font-medium text-slate-700">Full name</span>
            <input className={inputClass} value={profile.full_name} disabled={disabled} placeholder="Not found in resume" onChange={(event) => updateText("full_name", event.target.value)} />
          </label>
          <label className="block">
            <span className="mb-2 block text-sm font-medium text-slate-700">Email address</span>
            <input type="email" className={inputClass} value={profile.email} disabled={disabled} placeholder="Not found in resume" onChange={(event) => updateText("email", event.target.value)} />
          </label>
          <label className="block">
            <span className="mb-2 block text-sm font-medium text-slate-700">Phone number</span>
            <input type="tel" className={inputClass} value={profile.phone} disabled={disabled} placeholder="Not found in resume" onChange={(event) => updateText("phone", event.target.value)} />
          </label>
        </div>
      </Section>

      <Section icon={Code2} title="Technical skills" description="Languages, frameworks, tools, and technologies found in the document.">
        <div className="grid gap-4 lg:grid-cols-2">
          <ListEditor label="Technical skills" value={profile.technical_skills} disabled={disabled} onChange={(value) => updateList("technical_skills", value)} />
          <ListEditor label="Programming languages" value={profile.programming_languages} disabled={disabled} onChange={(value) => updateList("programming_languages", value)} />
          <ListEditor label="Frameworks" value={profile.frameworks} disabled={disabled} onChange={(value) => updateList("frameworks", value)} />
          <ListEditor label="Tools and technologies" value={profile.tools} disabled={disabled} onChange={(value) => updateList("tools", value)} />
        </div>
      </Section>

      <Section icon={BriefcaseBusiness} title="Experience and projects" description="The parser keeps the source wording so you can refine each entry.">
        <div className="grid gap-4 lg:grid-cols-2">
          <ListEditor label="Work experience" value={profile.work_experience} disabled={disabled} onChange={(value) => updateList("work_experience", value)} />
          <ListEditor label="Projects" value={profile.projects} disabled={disabled} onChange={(value) => updateList("projects", value)} />
        </div>
      </Section>

      <Section icon={GraduationCap} title="Education" description="Degrees, schools, and education details found in your resume.">
        <ListEditor label="Education entries" value={profile.education} disabled={disabled} onChange={(value) => updateList("education", value)} />
      </Section>

      <Section icon={Award} title="Certifications and domains" description="Add or correct credentials and areas of expertise.">
        <div className="grid gap-4 lg:grid-cols-2">
          <ListEditor label="Certifications" value={profile.certifications} disabled={disabled} onChange={(value) => updateList("certifications", value)} />
          <ListEditor label="Domain expertise" value={profile.domain_expertise} disabled={disabled} onChange={(value) => updateList("domain_expertise", value)} />
        </div>
      </Section>
    </div>
  );
}
