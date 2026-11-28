export type ResumeProfile = {
  full_name: string;
  email: string;
  phone: string;
  technical_skills: string[];
  programming_languages: string[];
  frameworks: string[];
  tools: string[];
  work_experience: string[];
  projects: string[];
  education: string[];
  certifications: string[];
  domain_expertise: string[];
};

export type ResumeRecord = {
  id: number;
  original_filename: string;
  parsed_profile: ResumeProfile;
  parsing_status: string;
  created_at: string;
  updated_at: string;
};

export const JOB_ROLES = [
  "Python Developer",
  "Java Developer",
  "Full Stack Developer",
  "Frontend Developer",
  "Backend Developer",
  "Data Analyst",
  "Data Scientist",
  "DevOps Engineer",
  "Software Engineer",
  "QA Engineer",
] as const;

export const EXPERIENCE_LEVELS = ["Fresher", "0–2 years", "2–5 years", "5+ years"] as const;
export const INTERVIEW_TYPES = ["Technical", "HR", "Mixed"] as const;
export const DIFFICULTIES = ["Easy", "Medium", "Hard"] as const;
export const QUESTION_COUNTS = [5, 10, 12, 15, 20] as const;

export type ResumeSelection = {
  id: number;
  original_filename: string;
  full_name: string;
  created_at: string;
};

export type InterviewSessionConfig = {
  resume_id: number;
  job_role: string;
  experience_level: (typeof EXPERIENCE_LEVELS)[number];
  interview_type: (typeof INTERVIEW_TYPES)[number];
  difficulty: (typeof DIFFICULTIES)[number];
  question_count: (typeof QUESTION_COUNTS)[number];
};

export type InterviewSessionRecord = InterviewSessionConfig & {
  id: number;
  resume: Pick<ResumeSelection, "id" | "original_filename">;
  status: string;
  created_at: string;
  updated_at: string;
};

export type InterviewQuestion = {
  id: number;
  session_id: number;
  position: number;
  question_text: string;
  difficulty: string;
  category: string;
  related_skill: string | null;
  project_reference: string | null;
  source_type: "RESUME" | "BOOK" | "BOTH" | "ROLE" | "MIXED";
  supporting_sources: {
    source_id: string;
    source_type: "RESUME" | "BOOK" | "ROLE";
    file_name: string;
    book_name: string | null;
    resume_id: number | null;
    page_start: number | null;
    page_end: number | null;
  }[];
  relevance_explanation: string;
  generation_metadata: {
    provider?: string;
    model?: string;
    topic_id?: string;
    topic_label?: string;
    question_basis?: "resume_skill" | "project" | "role" | "book";
    difficulty_fit?: "basic" | "applied" | "advanced";
  };
  created_at: string;
};

export type InterviewQuestionsResponse = {
  session_id: number;
  generated: boolean;
  questions: InterviewQuestion[];
  // The saved-questions endpoint has no single associated run and returns null.
  run_id?: string | null;
};

const GENERATION_RUN_ID_PATTERN = /^[0-9a-f]{32}$/;

export function parseGenerationRunId(value: unknown, headerValue?: string | null): string {
  if (typeof value !== "object" || value === null) {
    throw new Error("The generation API response did not include a valid run ID.");
  }
  const runId = (value as Record<string, unknown>).run_id;
  if (typeof runId !== "string" || !GENERATION_RUN_ID_PATTERN.test(runId)) {
    throw new Error("The generation API response did not include a valid run ID.");
  }
  if (headerValue !== runId) {
    throw new Error("The generation run ID in the response body does not match its header.");
  }
  return runId;
}

export function parseInterviewQuestions(value: unknown): InterviewQuestionsResponse {
  if (typeof value !== "object" || value === null) throw new Error("The API returned an invalid questions response.");
  const response = value as Record<string, unknown>;
  if (typeof response.session_id !== "number" || typeof response.generated !== "boolean" || !Array.isArray(response.questions)) {
    throw new Error("The API returned an incomplete questions response.");
  }
  if (response.run_id !== undefined && response.run_id !== null &&
      (typeof response.run_id !== "string" || !GENERATION_RUN_ID_PATTERN.test(response.run_id))) {
    throw new Error("The API returned an invalid generation run ID.");
  }
  const questions = response.questions.map((value): InterviewQuestion => {
    if (typeof value !== "object" || value === null) throw new Error("The API returned an invalid question.");
    const question = value as Record<string, unknown>;
    const nullableString = (item: unknown) => item === null || typeof item === "string";
    const validSources = Array.isArray(question.supporting_sources) && question.supporting_sources.every((source) => {
      if (typeof source !== "object" || source === null) return false;
      const reference = source as Record<string, unknown>;
      return typeof reference.source_id === "string" &&
        ["RESUME", "BOOK", "ROLE"].includes(String(reference.source_type)) &&
        typeof reference.file_name === "string" && nullableString(reference.book_name) &&
        (reference.resume_id === null || typeof reference.resume_id === "number") &&
        (reference.page_start === null || typeof reference.page_start === "number") &&
        (reference.page_end === null || typeof reference.page_end === "number");
    });
    if (
      typeof question.id !== "number" || typeof question.session_id !== "number" ||
      typeof question.position !== "number" || typeof question.question_text !== "string" ||
      typeof question.difficulty !== "string" || typeof question.category !== "string" ||
      !["RESUME", "BOOK", "BOTH", "ROLE", "MIXED"].includes(String(question.source_type)) ||
      !validSources || !nullableString(question.related_skill) || !nullableString(question.project_reference) ||
      typeof question.relevance_explanation !== "string" || typeof question.created_at !== "string" ||
      typeof question.generation_metadata !== "object" || question.generation_metadata === null
    ) throw new Error("The API returned an incomplete interview question.");
    return value as InterviewQuestion;
  });
  return {
    session_id: response.session_id,
    generated: response.generated,
    questions,
    ...(response.run_id === null || typeof response.run_id === "string" ? { run_id: response.run_id } : {}),
  };
}

const profileLists = [
  "technical_skills",
  "programming_languages",
  "frameworks",
  "tools",
  "work_experience",
  "projects",
  "education",
  "certifications",
  "domain_expertise",
] as const;

export function parseResumeRecord(value: unknown): ResumeRecord {
  if (typeof value !== "object" || value === null) {
    throw new Error("The API returned an invalid resume response.");
  }
  const record = value as Record<string, unknown>;
  const profile = record.parsed_profile;
  if (
    typeof record.id !== "number" ||
    typeof record.original_filename !== "string" ||
    typeof record.parsing_status !== "string" ||
    typeof record.created_at !== "string" ||
    typeof record.updated_at !== "string" ||
    typeof profile !== "object" ||
    profile === null
  ) {
    throw new Error("The API returned an incomplete resume response.");
  }
  const parsed = profile as Record<string, unknown>;
  if (
    !["full_name", "email", "phone"].every((key) => typeof parsed[key] === "string") ||
    !profileLists.every(
      (key) => Array.isArray(parsed[key]) && parsed[key].every((item) => typeof item === "string"),
    )
  ) {
    throw new Error("The API returned an invalid resume profile.");
  }
  return value as ResumeRecord;
}

export function parseResumeSelections(value: unknown): ResumeSelection[] {
  if (!Array.isArray(value)) throw new Error("The API returned an invalid resume list.");
  return value.map((item) => {
    if (typeof item !== "object" || item === null) {
      throw new Error("The API returned an invalid resume entry.");
    }
    const resume = item as Record<string, unknown>;
    if (
      typeof resume.id !== "number" ||
      typeof resume.original_filename !== "string" ||
      typeof resume.full_name !== "string" ||
      typeof resume.created_at !== "string"
    ) {
      throw new Error("The API returned an incomplete resume entry.");
    }
    return item as ResumeSelection;
  });
}

export function parseInterviewSession(value: unknown): InterviewSessionRecord {
  if (typeof value !== "object" || value === null) {
    throw new Error("The API returned an invalid interview session.");
  }
  const session = value as Record<string, unknown>;
  const resume = session.resume;
  if (
    typeof session.id !== "number" ||
    typeof session.resume_id !== "number" ||
    typeof session.job_role !== "string" ||
    session.job_role.trim().length < 2 ||
    typeof session.experience_level !== "string" ||
    !EXPERIENCE_LEVELS.includes(session.experience_level as (typeof EXPERIENCE_LEVELS)[number]) ||
    typeof session.interview_type !== "string" ||
    !INTERVIEW_TYPES.includes(session.interview_type as (typeof INTERVIEW_TYPES)[number]) ||
    typeof session.difficulty !== "string" ||
    !DIFFICULTIES.includes(session.difficulty as (typeof DIFFICULTIES)[number]) ||
    typeof session.question_count !== "number" ||
    !QUESTION_COUNTS.includes(session.question_count as (typeof QUESTION_COUNTS)[number]) ||
    typeof session.status !== "string" ||
    typeof session.created_at !== "string" ||
    typeof session.updated_at !== "string" ||
    typeof resume !== "object" ||
    resume === null ||
    typeof (resume as Record<string, unknown>).id !== "number" ||
    typeof (resume as Record<string, unknown>).original_filename !== "string"
  ) {
    throw new Error("The API returned an incomplete interview session.");
  }
  return value as InterviewSessionRecord;
}
