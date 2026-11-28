from app.services.topic_planner import (
    QuestionTopic, build_topic_plan, filter_relevant_book_passages, topic_is_relevant_to_question,
    topic_relevance_diagnostic,
)


def _profile():
    return {
        "technical_skills": ["Python", "Retrieval-Augmented Generation", "Prompt Engineering"],
        "programming_languages": ["Python"],
        "frameworks": ["FastAPI"],
        "tools": ["SQLite"],
        "domain_expertise": ["Natural Language Processing"],
        "projects": [
            "Project: Knowledge Assistant",
            "Built a retrieval-augmented generation assistant using Python, FastAPI, and SQLite.",
        ],
    }


def test_ai_ml_role_plan_uses_resume_project_role_and_relevant_book_topics():
    passages = [
        {"source_id": "B1", "text": "A preface introduces this Python machine learning book."},
        {"source_id": "B2", "text": "References: Python and retrieval augmented generation."},
        {"source_id": "B3", "text": "Retrieval augmented generation combines document retrieval with language model context."},
        {"source_id": "B4", "text": "Python APIs validate requests and persist structured data."},
    ]
    concepts = ["retrieval augmented generation", "language model context", "Python APIs"]
    relevant = filter_relevant_book_passages(passages, _profile(), "AI/ML Engineer", concepts)
    assert [item["source_id"] for item in relevant] == ["B3", "B4"]

    plan = build_topic_plan(
        _profile(), "AI/ML Engineer", "Mixed", 15, relevant,
        role_concepts=concepts,
        role_responsibilities=["prepare model inputs", "evaluate model outputs", "communicate results", "maintain reliable workflows"],
        role_quality_concerns=["model accuracy", "data integrity"],
    )
    bases = {topic.basis for topic in plan}
    assert {"resume_skill", "project", "role", "book"}.issubset(bases)
    assert any(topic.project_reference == "Project: Knowledge Assistant" for topic in plan if topic.basis == "project")
    assert any("model" in topic.label.lower() or "data preparation" in topic.label.lower() for topic in plan if topic.basis == "role")
    assert all(topic.evidence_ids for topic in plan)


def test_role_topics_change_for_python_and_data_analyst():
    python_concepts = ["Python runtime", "API design", "error handling", "software testing", "database access"]
    analyst_concepts = ["SQL querying", "data quality", "statistical analysis", "data visualization", "metric design"]
    python_plan = build_topic_plan(_profile(), "Python Developer", "Technical", 5, [], role_concepts=python_concepts)
    analyst_plan = build_topic_plan(_profile(), "Data Analyst", "Technical", 5, [], role_concepts=analyst_concepts)
    python_role_labels = {topic.label for topic in python_plan if topic.basis == "role"}
    analyst_role_labels = {topic.label for topic in analyst_plan if topic.basis == "role"}
    assert python_role_labels and analyst_role_labels
    assert python_role_labels.isdisjoint(analyst_role_labels)
    assert any(topic.basis == "resume_skill" and topic.label == "Python" for topic in python_plan)
    assert any("SQL" in label or "data quality" in label for label in analyst_role_labels)


def test_technical_planning_filters_behavioral_responsibilities_but_mixed_keeps_them():
    responsibilities = [
        "analyze model performance across cohorts",
        "communicate findings to stakeholders",
        "debug data pipeline failures",
        "collaborate with product teams",
    ]
    concerns = ["model calibration", "team communication"]
    kwargs = dict(
        role_concepts=["model evaluation", "feature engineering", "statistical analysis", "data quality", "regression"],
        role_responsibilities=responsibilities,
        role_quality_concerns=concerns,
    )
    technical = build_topic_plan({}, "Data Scientist", "Technical", 20, [], **kwargs)
    labels = [topic.label.casefold() for topic in technical if topic.basis == "role"]
    assert any("model performance" in label for label in labels)
    assert any("pipeline failures" in label for label in labels)
    assert not any("stakeholder" in label or "communicat" in label or "collaborat" in label or "team communication" in label for label in labels)

    mixed = build_topic_plan({}, "Data Scientist", "Mixed", 20, [], **kwargs)
    mixed_labels = [topic.label.casefold() for topic in mixed if topic.basis == "role"]
    assert any("stakeholder" in label for label in mixed_labels)
    assert any("collaborat" in label for label in mixed_labels)


def test_relevant_resume_skills_are_available_before_adjacent_role_and_book_topics():
    profile = {
        "technical_skills": ["Python", "SQL", "Machine Learning"],
        "programming_languages": ["Python"], "frameworks": [], "tools": [],
        "domain_expertise": [], "projects": [], "work_experience": [],
    }
    plan = build_topic_plan(
        profile, "Data Analyst", "Technical", 5, [],
        role_concepts=["statistical analysis", "regression"],
        core_role_concepts=["statistical analysis", "regression"],
        adjacent_role_concepts=["machine learning", "cloud infrastructure"],
    )
    bases = [topic.basis for topic in plan]
    assert "resume_skill" in bases
    first_skill = bases.index("resume_skill")
    first_adjacent = next((
        index for index, topic in enumerate(plan)
        if topic.basis == "role" and topic.label.casefold() in {"machine learning", "cloud infrastructure"}
    ), len(plan))
    assert first_skill < first_adjacent


def test_behavioral_topics_are_role_neutral_instead_of_assuming_job_specific_events():
    plan = build_topic_plan({}, "Software Engineer", "HR", 2, [])
    labels = [topic.label for topic in plan]
    assert labels
    assert all("software engineer" not in label.casefold() for label in labels)
    assert all("analytical finding" not in label.casefold() for label in labels)


def test_plan_has_distinct_topics_and_uses_candidate_project_as_a_planning_anchor():
    concepts = ["Python runtime", "API design", "error handling", "software testing", "database access", "retrieval augmented generation", "language model context", "prompt engineering", "data validation", "application reliability", "tool calling", "model evaluation"]
    plan = build_topic_plan(
        _profile(), "Python Developer", "Technical", 20, [], role_concepts=concepts,
        role_responsibilities=["design application components", "validate external inputs", "maintain service reliability", "communicate technical decisions"],
        role_quality_concerns=["data integrity", "test coverage"],
    )
    assert len(plan) == 20
    assert len({topic.topic_id for topic in plan}) == 20
    assert sum(topic.basis == "project" for topic in plan) >= 4
    assert sum(topic.basis == "role" for topic in plan) >= 4


def test_book_filter_does_not_require_a_candidate_to_claim_the_book_concept():
    passages = [
        {"source_id": "B1", "text": "References: neural networks, Python, and retrieval augmented generation."},
        {"source_id": "B2", "text": "Retrieval augmented generation combines relevant documents with neural network language model context."},
    ]
    result = filter_relevant_book_passages(passages, _profile(), "Machine Learning Engineer", ["retrieval augmented generation", "neural network language model"])
    assert [item["source_id"] for item in result] == ["B2"]


def test_question_must_address_its_planned_skill_and_explanatory_book_concept():
    skill = QuestionTopic("skill:fastapi", "resume_skill", "FastAPI", ("P0",), related_skill="FastAPI")
    book = QuestionTopic("book:attention", "book", "self-attention mechanism", ("B2",))
    assert topic_is_relevant_to_question(skill, "How does FastAPI validate incoming request data?")
    assert not topic_is_relevant_to_question(skill, "What is RSA-OAEP and how does encryption work?")
    assert topic_is_relevant_to_question(
        book, "How does self-attention weigh context across tokens?",
        "The self-attention mechanism weighs context across tokens.",
    )
    assert not topic_is_relevant_to_question(book, "What is Spring Data JPA used for?")
    data_structures = QuestionTopic("book:ds", "book", "Data Structures and Algorithms", ("B1",))
    evidence = "This book discusses traditional algorithms and data structures."
    assert not topic_is_relevant_to_question(
        data_structures, "What is Big O notation and how does it relate to time complexity in data structures?", evidence,
    )
    assert not topic_is_relevant_to_question(
        data_structures, "How do algorithms and data structures relate to this traditional topic?", evidence,
    )


def test_compound_role_concepts_become_atomic_book_topics_with_independent_grounding():
    passages = [{
        "source_id": "B1",
        "text": "Supervised learning fits labeled examples to predict outcomes. Unsupervised learning groups unlabeled observations.",
    }]
    concepts = ["supervised and unsupervised learning"]
    relevant = filter_relevant_book_passages(passages, {}, "Data Scientist", concepts, concepts)
    plan = build_topic_plan(
        {}, "Data Scientist", "Technical", 2, relevant,
        role_concepts=concepts, core_role_concepts=concepts,
    )
    book_topics = [topic for topic in plan if topic.basis == "book"]
    assert [topic.label for topic in book_topics] == ["supervised learning", "unsupervised learning"]
    assert all(topic.evidence_ids == ("B1",) for topic in book_topics)
    assert topic_is_relevant_to_question(
        book_topics[0], "How does supervised learning use labeled examples to estimate outcomes?", passages[0]["text"],
    )
    assert topic_is_relevant_to_question(
        book_topics[1], "How does unsupervised learning group unlabeled observations?", passages[0]["text"],
    )


def test_high_book_coverage_does_not_override_incorrect_planned_concept_match():
    topic = QuestionTopic("book:supervised-learning", "book", "supervised learning", ("B1",))
    question = "How does regression estimate outcomes from observed feature values across samples?"
    evidence = "Regression estimates outcomes from observed feature values across samples and reports fit."
    diagnostic = topic_relevance_diagnostic(topic, question, evidence)
    assert diagnostic["book_evidence_coverage"] >= 0.8
    assert diagnostic["book_concept_supported"] is False
    assert not topic_is_relevant_to_question(topic, question, evidence)


def test_book_coverage_excludes_hard_reasoning_scaffolding_but_keeps_claim_terms():
    topic = QuestionTopic("book:regression-analysis", "book", "regression analysis", ("B1",))
    evidence = (
        "Regression analysis estimates relationships between variables. Residual plots compare observed and predicted values "
        "and can reveal unequal variance and outliers."
    )
    # Mirrors the two Session #38 low-coverage patterns: scenario framing and
    # analysis/decision language should not count as unsupported book claims.
    questions = [
        "Given residual errors widen across groups, how would you interpret regression analysis and what diagnostic would confirm unequal variance?",
        "When observed and predicted values diverge in a subgroup, how would you assess regression analysis through residual plots and justify a diagnostic for outliers?",
    ]
    for question in questions:
        diagnostic = topic_relevance_diagnostic(topic, question, evidence)
        assert diagnostic["book_concept_supported"] is True
        assert diagnostic["book_evidence_coverage"] >= 0.45
        assert topic_is_relevant_to_question(topic, question, evidence)


def test_book_coverage_still_rejects_unsupported_technical_claims():
    topic = QuestionTopic("book:regression-analysis", "book", "regression analysis", ("B1",))
    evidence = "Regression analysis estimates relationships between variables. Residual plots can reveal unequal variance."
    question = (
        "Given residuals widen across groups, how would you analyze regression analysis and explain how a transformer attention head "
        "changes the causal effect estimate?"
    )
    diagnostic = topic_relevance_diagnostic(topic, question, evidence)
    assert diagnostic["book_concept_supported"] is True
    assert diagnostic["book_evidence_coverage"] < 0.45
    assert not topic_is_relevant_to_question(topic, question, evidence)


def test_session45_book_coverage_at_point714_allows_normalized_analytical_scaffolding():
    evidence = (
        "Feature engineering transforms raw variables into useful representations that models use to learn patterns."
    )
    topic = QuestionTopic("book:feature-engineering", "book", "feature engineering", ("B1",), evidence_claim=evidence)
    parts = {
        "topic_focus": "feature engineering",
        "scenario": "a model receives fields from two data sources",
        "observation": "raw variables transform useful representations for an unseen subgroup",
        "reasoning_action": "analyzing how the transformation changes feature meaning and selecting an appropriate assessment",
        "decision_check": "a diagnostic would confirm whether useful patterns are preserved",
        "evidence_claim": evidence,
    }
    question = (
        "Given a model receives fields from two data sources when raw variables transform useful representations "
        "for an unseen subgroup, how would you analyze how the transformation changes feature meaning and select "
        "an appropriate assessment regarding feature engineering, and what diagnostic would confirm whether useful patterns are preserved?"
    )
    diagnostic = topic_relevance_diagnostic(topic, question, evidence, parts)
    assert diagnostic["book_evidence_coverage"] == 0.714
    assert diagnostic["book_evidence_threshold"] == 0.45
    assert diagnostic["book_unsupported_reasoning_term_count"] == 0
    assert diagnostic["book_rejection_reason"] is None
    assert topic_is_relevant_to_question(topic, question, evidence, parts)


def test_book_below_045_has_distinct_safe_coverage_rejection():
    topic = QuestionTopic("book:regression-analysis", "book", "regression analysis", ("B1",))
    evidence = "Regression analysis estimates relationships between variables and residual plots reveal unequal variance."
    parts = {
        "topic_focus": "regression analysis",
        "observation": "posterior embeddings encode graph topology",
        "reasoning_action": "analyze the posterior embedding effect for regression analysis",
        "decision_check": "a diagnostic would confirm the result",
    }
    diagnostic = topic_relevance_diagnostic(topic, "How would you analyze regression analysis?", evidence, parts)
    assert diagnostic["book_evidence_coverage"] < 0.45
    assert diagnostic["book_rejection_reason"] == "book_evidence_coverage_below_threshold"
    assert not topic_is_relevant_to_question(topic, "How would you analyze regression analysis?", evidence, parts)


def test_book_unsupported_reasoning_claim_has_separate_privacy_safe_reason():
    topic = QuestionTopic("book:python-programming", "book", "python programming", ("B1",))
    evidence = "Python programming uses dynamic typing so variables can refer to values of different types."
    parts = {
        "topic_focus": "python programming",
        "observation": "variables refer to values of different types",
        "reasoning_action": "explain how attention heads route tokens and use positional encodings",
        "decision_check": "a diagnostic would confirm the result",
    }
    diagnostic = topic_relevance_diagnostic(topic, "How does python programming work?", evidence, parts)
    assert diagnostic["book_rejection_reason"] == "unsupported_book_reasoning_claim"
    assert diagnostic["book_unsupported_reasoning_term_count"] > 0
    assert "unsupported_terms" not in diagnostic and "question_text" not in diagnostic


def test_planner_cites_explanatory_statistics_passage_over_general_library_mention():
    passages = [
        {"source_id": "B1", "score": 0.99, "text": "Python provides libraries for statistical analysis and many data science applications."},
        {"source_id": "B2", "score": 0.55, "text": "Statistical analysis is a method for summarizing distributions using mean, median, and standard deviation."},
    ]
    plan = build_topic_plan(
        {}, "Data Analyst", "Technical", 1, passages,
        role_concepts=["statistical analysis"], core_role_concepts=["statistical analysis"],
    )
    assert len(plan) == 1
    assert plan[0].basis == "book"
    assert plan[0].evidence_ids == ("B2",)


def test_project_topic_uses_concise_title_when_resume_combines_title_and_stack():
    profile = _profile() | {
        "projects": ["MeshPay - Offline Payment Routing System | Java, Spring Boot, Spring Data JPA"]
    }
    plan = build_topic_plan(profile, "Backend Developer", "Technical", 5, [], role_concepts=[
        "Spring Boot APIs", "database persistence", "service validation", "transaction handling", "error responses",
    ])
    project_topic = next(topic for topic in plan if topic.basis == "project")
    assert project_topic.project_reference == "MeshPay - Offline Payment Routing System"
    assert topic_is_relevant_to_question(
        project_topic,
        "How did MeshPay - Offline Payment Routing System manage transaction retries?",
    )


def test_generic_single_language_mention_does_not_create_a_book_theory_slot():
    profile = _profile() | {"technical_skills": ["Python", "Machine Learning"]}
    passages = [{
        "source_id": "B1",
        "text": "This chapter uses Python code to parse sentences into tokens and grammars.",
    }]
    plan = build_topic_plan(profile, "Python Developer", "Technical", 20, passages, role_concepts=[
        "Python runtime", "software testing", "error handling", "API design", "application reliability",
    ])
    assert not any(topic.basis == "book" for topic in plan)


def test_planner_can_expose_distinct_evidence_backed_replacement_topics():
    profile = {
        "programming_languages": ["Python", "SQL"],
        "frameworks": [], "tools": [], "technical_skills": ["Data Structures"],
        "domain_expertise": [], "projects": ["A research tool built with Python"],
    }
    concepts = ["Python", "data structures", "error handling", "software testing", "database access"]
    primary = build_topic_plan(profile, "Python Developer", "Technical", 5, [], role_concepts=concepts)
    with_alternates = build_topic_plan(profile, "Python Developer", "Technical", 5, [], reserve_count=3, role_concepts=concepts)
    assert len(primary) == 5
    assert len(with_alternates) == 8
    assert [topic.topic_id for topic in with_alternates[:5]] == [topic.topic_id for topic in primary]
    assert len({topic.topic_id for topic in with_alternates}) == 8


def test_technical_plan_uses_core_role_books_before_resume_projects_and_adjacent_skills():
    roles = [
        ("Data Scientist", ["statistics", "probability", "exploratory data analysis", "feature engineering", "regression", "classification", "model evaluation", "data interpretation"], ["deep learning", "NLP"]),
        ("Data Analyst", ["statistics", "probability", "exploratory data analysis", "regression", "SQL analysis", "data interpretation"], ["deep learning", "Kubernetes"]),
        ("DevOps Engineer", ["Linux systems", "networking", "containerization", "deployment pipelines", "monitoring", "reliability"], ["deep learning", "statistics"]),
        ("AI/ML Engineer", ["machine learning", "model evaluation", "training data", "feature engineering", "statistics", "deployment"], ["Kubernetes", "SQL"]),
    ]
    for role, core, adjacent in roles:
        passages = [
            {"source_id": f"B{i}", "score": 0.5,
             "text": f"Technical explanation: {concept} is used to analyze evidence and evaluate assumptions, outcomes, and limitations."}
            for i, concept in enumerate(core, start=1)
        ]
        profile = {
            "technical_skills": adjacent + ["Python"], "programming_languages": [],
            "frameworks": [], "tools": [], "projects": ["Unrelated deep learning project"],
        }
        plan = build_topic_plan(
            profile, role, "Technical", 5, passages, reserve_count=4,
            role_concepts=[*core, *adjacent], core_role_concepts=core,
            adjacent_role_concepts=adjacent,
        )
        assert len(plan) >= 5
        assert [topic.label for topic in plan[:5]] == core[:5]
        assert all(topic.basis == "book" for topic in plan[:5])
        assert all(topic.basis != "project" for topic in plan[:5])
        assert all(topic.related_skill not in adjacent for topic in plan[:5])


def test_technical_plan_falls_back_to_core_role_topics_when_no_book_explains_them():
    core = ["probability", "exploratory data analysis", "regression", "feature engineering", "model evaluation"]
    plan = build_topic_plan(
        {"technical_skills": ["Deep Learning"], "projects": ["Deep Learning capstone"]},
        "Data Scientist", "Technical", 5, [], role_concepts=core,
        core_role_concepts=core, adjacent_role_concepts=["Deep Learning"],
    )
    assert [topic.label for topic in plan] == core
    assert all(topic.basis == "role" for topic in plan)


def test_mixed_plan_reserves_relevant_book_and_resume_technical_sources_before_role_alternates():
    profile = {
        "technical_skills": ["SQL", "Python"],
        "programming_languages": ["Python"], "frameworks": [], "tools": [],
        "domain_expertise": [],
        "work_experience": ["Data Analyst Intern | Acme", "Worked with a team and presented findings."],
        "projects": ["Project: Sales Analysis", "Analyzed sales data using SQL and Python."],
    }
    books = [{
        "source_id": "B7", "source_type": "BOOK", "book_name": "Statistics for Analysts",
        "file_name": "statistics.pdf", "page_start": 41, "page_end": 42,
        "text": "Regression analysis estimates relationships between observed variables by fitting coefficients to minimize residual error.",
    }]
    plan = build_topic_plan(
        profile, "Data Analyst", "Mixed", 5, books, reserve_count=8,
        role_concepts=["regression analysis", "SQL querying", "data interpretation", "statistical inference"],
        core_role_concepts=["regression analysis", "SQL querying", "data interpretation"],
    )
    selected = plan[:5]
    technical = [topic for topic in selected if topic.basis not in {"behavioral", "resume_behavioral"}]
    assert sum(topic.basis in {"behavioral", "resume_behavioral"} for topic in selected) == 2
    assert sum(topic.basis in {"role", "book", "resume_skill", "project"} for topic in selected) == 3
    assert any(topic.basis == "book" and "B7" in topic.evidence_ids for topic in technical)
    assert any(topic.basis in {"resume_skill", "project"} for topic in technical)
    assert all(topic.evidence_ids == ("P0",) for topic in selected if topic.basis in {"behavioral", "resume_behavioral"})
    first_book = next(index for index, topic in enumerate(plan) if topic.basis == "book")
    first_role = next(index for index, topic in enumerate(plan) if topic.basis == "role")
    assert first_book < first_role
    assert plan[first_book].evidence_ids == ("B7",)


def test_backend_and_devops_roles_do_not_receive_irrelevant_ml_book_topics():
    ml_passages = [{
        "source_id": "B1", "file_name": "MachineLearningTomMitchell.pdf",
        "book_name": "Machine Learning", "page_start": 18,
        "text": "Supervised learning algorithms infer a function from labeled training examples.",
    }]
    for role, concepts in (
        ("Backend Developer", ["API design", "database transactions", "service reliability", "HTTP" ]),
        ("DevOps Engineer", ["Linux systems", "networking", "containerization", "deployment pipelines"]),
    ):
        assert filter_relevant_book_passages(ml_passages, {}, role, concepts) == []


def test_assignment_handout_is_never_planned_as_a_book_source():
    passages = [{
        "source_id": "B1", "file_name": "AI_ML & Backend Intern Assignment.pdf",
        "book_name": "AI_ML & Backend Intern Assignment", "page_start": 1,
        "text": "Python APIs validate request data and persist structured records.",
    }]
    assert filter_relevant_book_passages(passages, {}, "Backend Developer", ["Python APIs", "request validation"]) == []
