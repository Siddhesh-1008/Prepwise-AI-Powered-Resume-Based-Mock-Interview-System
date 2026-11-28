import re
from collections import defaultdict

from app.schemas.resume import ResumeProfile


_SECTION_NAMES = {
    "skills": {
        "skills", "technical skills", "core skills", "key skills", "technologies",
        "technical expertise", "programming languages",
    },
    "work_experience": {
        "experience", "work experience", "professional experience", "employment",
        "employment history", "career history",
    },
    "projects": {"projects", "personal projects", "academic projects", "selected projects"},
    "education": {"education", "academic background", "qualifications"},
    "certifications": {"certifications", "certificates", "licenses", "licenses and certifications"},
}

_VOCABULARY = {
    "programming_languages": (
        "Python", "JavaScript", "TypeScript", "Java", "C++", "C#", "C", "Go", "Rust",
        "PHP", "Ruby", "Swift", "Kotlin", "Scala", "R", "SQL", "Bash",
    ),
    "frameworks": (
        "React", "Next.js", "Angular", "Vue.js", "Svelte", "Node.js", "Express.js",
        "NestJS", "Django", "Flask", "FastAPI", "Spring Boot", ".NET", "ASP.NET",
        "Laravel", "Ruby on Rails", "Tailwind CSS", "Bootstrap", "TensorFlow", "PyTorch",
    ),
    "tools": (
        "Git", "GitHub", "GitLab", "Docker", "Kubernetes", "AWS", "Azure", "Google Cloud",
        "GCP", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Linux", "Jira", "Figma",
        "Power BI", "Tableau", "Jenkins", "Terraform", "Kafka", "Firebase", "SQLite",
    ),
    "technical_skills": (
        "REST APIs", "GraphQL", "Machine Learning", "Deep Learning", "Natural Language Processing",
        "Computer Vision", "Data Analysis", "Data Engineering", "Cloud Computing", "CI/CD",
        "Microservices", "Distributed Systems", "Cybersecurity", "Agile", "HTML", "CSS",
    ),
}

_DOMAINS = (
    "Software Engineering", "Web Development", "Frontend Development", "Backend Development",
    "Mobile Development", "Cloud Computing", "DevOps", "Data Science", "Data Engineering",
    "Machine Learning", "Artificial Intelligence", "Cybersecurity", "Fintech", "Finance",
    "Healthcare", "E-commerce", "Education", "Telecommunications", "Computer Vision",
    "Natural Language Processing",
)
_CONTACT_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_CANDIDATE = re.compile(r"(?<!\w)\+?[\d][\d\s().-]{7,}\d(?!\w)")
_BULLET_PREFIX = re.compile(r"^\s*(?:[•●▪◦‣*-]|\d+[.)])\s*")
_HEADING_SUFFIX = re.compile(r"[:\s]+$")


def _clean_line(line: str) -> str:
    return _BULLET_PREFIX.sub("", line).strip()


def _heading_for(line: str) -> str | None:
    candidate = _HEADING_SUFFIX.sub("", line.strip().lower())
    candidate = re.sub(r"\s+", " ", candidate)
    for section, aliases in _SECTION_NAMES.items():
        if candidate in aliases:
            return section
    return None


def _collect_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = defaultdict(list)
    active_section: str | None = None
    for raw_line in text.splitlines():
        line = _clean_line(raw_line)
        if not line:
            continue
        heading = _heading_for(line)
        if heading:
            active_section = heading
            continue
        if active_section:
            sections[active_section].append(line)
    return sections


def _matches(term: str, text: str) -> bool:
    # Word boundaries handle punctuation-heavy terms such as C++, C#, and .NET.
    pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _unique(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = re.sub(r"\s+", " ", value).strip(" \t,;|:")
        key = cleaned.casefold()
        if cleaned and key not in seen:
            result.append(cleaned)
            seen.add(key)
    return result


def _find_name(lines: list[str], email: str, phone: str) -> str:
    for raw_line in lines[:12]:
        line = _clean_line(raw_line)
        if not line or "@" in line or "://" in line:
            continue
        # Name and headline are often separated by a vertical bar or dash.
        candidate = re.split(r"\s+[|–—]\s+|\s+-\s+", line, maxsplit=1)[0].strip(" ,|–—-")
        words = candidate.split()
        if not 2 <= len(words) <= 5 or len(candidate) > 70:
            continue
        if _heading_for(candidate) or re.search(r"\d", candidate):
            continue
        if email and candidate == email or phone and candidate == phone:
            continue
        if all(re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ.'’-]+", word) for word in words):
            return candidate
    return ""


def _skills_from_section(lines: list[str]) -> list[str]:
    values: list[str] = []
    ignored_labels = {
        "skills", "technical skills", "programming languages", "languages",
        "frameworks", "tools", "databases", "cloud", "technologies",
    }
    for line in lines:
        # Split common resume skill delimiters; don't infer from unrelated prose.
        for item in re.split(r"[,;|•]", line):
            value = re.sub(
                r"^\s*(?:programming languages|technical skills|skills|languages?|frameworks?|tools?|databases?|cloud)\s*:\s*",
                "",
                item,
                flags=re.I,
            )
            value = value.strip(" \t-:")
            if value and value.casefold() not in ignored_labels and len(value) <= 60:
                values.append(value)
    return _unique(values)


def _phone_from_text(text: str) -> str:
    for match in _PHONE_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 10 <= len(digits) <= 15:
            return match.group().strip()
    return ""


def parse_resume_text(text: str) -> ResumeProfile:
    """Parse a resume using conservative rules; absent information stays empty."""
    normalized = text.replace("\x00", " ")
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    sections = _collect_sections(normalized)
    email_match = _CONTACT_EMAIL.search(normalized)
    email = email_match.group(0) if email_match else ""
    phone = _phone_from_text("\n".join(lines[:18]))
    all_text = normalized.casefold()
    skills_text = "\n".join(sections.get("skills", []))

    profile: dict[str, object] = {
        "full_name": _find_name(lines, email, phone),
        "email": email,
        "phone": phone,
        "technical_skills": [],
        "programming_languages": [],
        "frameworks": [],
        "tools": [],
        "work_experience": _unique(sections.get("work_experience", [])),
        "projects": _unique(sections.get("projects", [])),
        "education": _unique(sections.get("education", [])),
        "certifications": _unique(sections.get("certifications", [])),
        "domain_expertise": [],
    }

    matched: dict[str, list[str]] = {}
    for category, terms in _VOCABULARY.items():
        found: list[str] = []
        for term in terms:
            search_text = skills_text if term in {"C", "Go", "R"} else normalized
            if _matches(term, search_text):
                found.append(term)
        matched[category] = found

    explicit_skills = _skills_from_section(sections.get("skills", []))
    profile["programming_languages"] = _unique(matched["programming_languages"])
    profile["frameworks"] = _unique(matched["frameworks"])
    profile["tools"] = _unique(matched["tools"])
    profile["technical_skills"] = _unique(
        explicit_skills + matched["technical_skills"] + matched["programming_languages"]
        + matched["frameworks"] + matched["tools"]
    )
    profile["domain_expertise"] = [
        domain for domain in _DOMAINS if _matches(domain, all_text)
    ]
    return ResumeProfile.model_validate(profile)
