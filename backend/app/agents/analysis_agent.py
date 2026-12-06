from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from app.state import (
    EvidenceItem,
    ResearchState,
    add_error,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)
from app.tools.gemini_client import generate_json, is_gemini_configured
from app.tools.text_sanitizer import (
    is_false_positive_limitation,
    sanitize_academic_text,
    split_sentences_safe,
)


logger = logging.getLogger(__name__)


AGENT_NAME = "analysis_agent"


# ============================================================
# TIME
# ============================================================


def _utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# TEXT UTILITIES
# ============================================================


def _clean_text(
    value: Any,
) -> str:
    return sanitize_academic_text(value)


def _truncate(
    text: str,
    maximum: int = 1500,
) -> str:
    text = _clean_text(text)

    if len(text) <= maximum:
        return text

    return (
        text[: maximum - 3]
        + "..."
    )


# ============================================================
# EVIDENCE EXTRACTION
# ============================================================


def _build_evidence_items(
    state: ResearchState,
) -> list[EvidenceItem]:
    """
    Convert retrieved literature into normalized evidence
    records for downstream ARDA agents.
    """
    papers = state.get(
        "literature_papers",
        [],
    )

    evidence: list[EvidenceItem] = []

    for index, paper in enumerate(
        papers,
        start=1,
    ):
        paper_id = _clean_text(
            paper.get(
                "paper_id",
                "",
            )
        )

        title = _clean_text(
            paper.get(
                "title",
                "",
            )
        )

        abstract = _clean_text(
            paper.get(
                "abstract",
                "",
            )
        )

        source = _clean_text(
            paper.get(
                "url",
                "",
            )
        )

        if not source:
            source = _clean_text(
                paper.get(
                    "doi",
                    "",
                )
            )

        if not source:
            source = _clean_text(
                paper.get(
                    "source",
                    "",
                )
            )

        if not abstract:
            continue

        evidence.append(
            EvidenceItem(
                evidence_id=(
                    f"evidence-{index}"
                ),
                paper_id=paper_id,
                paper_title=title,
                text=abstract,
                source=source,
                section="abstract",
                page=None,
                relevance_score=float(
                    paper.get(
                        "relevance_score",
                        0.0,
                    )
                ),
                evidence_type="abstract",
                metadata={
                    "publication_year": (
                        paper.get(
                            "publication_year"
                        )
                    ),
                    "venue": _clean_text(
                        paper.get(
                            "venue",
                            "",
                        )
                    ),
                    "citation_count": (
                        paper.get(
                            "citation_count"
                        )
                    ),
                },
            )
        )

    return evidence


# ============================================================
# KEY FINDING EXTRACTION
# ============================================================


def _extract_key_findings(
    evidence: list[EvidenceItem],
) -> list[str]:
    """
    Extract concise factual findings from retrieved abstracts.

    This stage does not claim novelty or identify research gaps.
    """
    findings: list[str] = []

    for item in evidence:
        title = _clean_text(
            item.get(
                "paper_title",
                "",
            )
        )

        text = _clean_text(
            item.get(
                "text",
                "",
            )
        )

        if not text:
            continue

        sentences = split_sentences_safe(text)
        concise_text = " ".join(sentences[:2]) if sentences else text
        finding = _truncate(
            f"{title}: {concise_text}" if title else concise_text,
            320,
        )

        if finding not in findings:
            findings.append(
                finding
            )

    return findings


# ============================================================
# METHOD EXTRACTION
# ============================================================


_ARDA_INFRA_TERMS = {
    "rag",
    "langgraph",
    "fastapi",
    "chromadb",
    "gemini",
    "citation registry",
}


def _filter_domain_methods(methods: list[str]) -> list[str]:
    """Remove ARDA pipeline vocabulary from extracted domain methods."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for m in methods:
        val = _clean_text(m)
        low = val.lower()
        if not val or low in _ARDA_INFRA_TERMS:
            continue
        if low not in seen:
            seen.add(low)
            cleaned.append(val)
    return cleaned


def _extract_methods(
    state: ResearchState,
) -> list[str]:
    """
    Build a lightweight list of domain methods explicitly represented
    in retrieved literature metadata/abstracts using word-boundary matching.
    """
    papers = state.get(
        "literature_papers",
        [],
    )

    method_keywords = [
        "machine learning",
        "deep learning",
        "transformer",
        "neural network",
        "convolutional neural network",
        "recurrent neural network",
        "reinforcement learning",
        "transfer learning",
        "fine-tuning",
        "fine tuning",
        "retrieval augmented generation",
        "retrieval-augmented generation",
        "classification",
        "regression",
        "clustering",
        "generative model",
        "large language model",
        "language model",
        "ensemble",
        "random forest",
        "support vector machine",
        "gradient boosting",
        "attention mechanism",
    ]

    discovered: set[str] = set()

    for paper in papers:
        text = " ".join(
            [
                _clean_text(paper.get("title", "")),
                _clean_text(paper.get("abstract", "")),
            ]
        ).lower()

        for keyword in method_keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", text):
                discovered.add(keyword)

    return _filter_domain_methods(sorted(discovered))


# ============================================================
# LIMITATION EXTRACTION
# ============================================================


def _extract_limitations(
    state: ResearchState,
) -> list[str]:
    """
    Identify explicit limitation-related statements from
    retrieved abstracts using decimal/abbreviation-safe sentence splitting
    and false-positive filtering.
    """
    papers = state.get(
        "literature_papers",
        [],
    )

    limitation_terms = [
        "limitation",
        "limitations",
        "challenge",
        "challenges",
        "future work",
        "future research",
        "remains difficult",
        "remains challenging",
        "remains unclear",
        "lack of",
        "lacks",
        "insufficient",
        "scarcity",
        "shortcoming",
        "drawback",
        "bottleneck",
        "not validated",
        "small sample",
        "limited dataset",
        "limited data",
    ]

    limitations: list[str] = []

    for paper in papers:
        title = _clean_text(paper.get("title", ""))
        abstract = _clean_text(paper.get("abstract", ""))

        if not abstract:
            continue

        sentences = split_sentences_safe(abstract)

        for sentence in sentences:
            if is_false_positive_limitation(sentence):
                continue

            lowered = sentence.lower()

            if any(
                re.search(rf"\b{re.escape(term)}\b", lowered)
                for term in limitation_terms
            ):
                text = _truncate(sentence, 400)

                if title:
                    text = f"{title}: {text}"

                if text not in limitations:
                    limitations.append(text)

    return limitations


# ============================================================
# RESEARCH LANDSCAPE
# ============================================================


def _build_analysis_summary(
    state: ResearchState,
    evidence: list[EvidenceItem],
    findings: list[str],
    methods: list[str],
    limitations: list[str],
) -> str:
    """
    Build the structured analysis passed to later agents.
    """
    query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    lines: list[str] = []

    lines.append(
        "Research Analysis"
    )

    lines.append(
        "================="
    )

    lines.append(
        f"Research Query: {query}"
    )

    lines.append(
        f"Literature Records: {len(evidence)}"
    )

    lines.append("")

    lines.append(
        "Key Findings:"
    )

    if findings:
        for index, finding in enumerate(
            findings,
            start=1,
        ):
            lines.append(
                f"{index}. {finding}"
            )
    else:
        lines.append(
            "No explicit findings were extracted."
        )

    lines.append("")

    lines.append(
        "Observed Methods:"
    )

    if methods:
        for method in methods:
            lines.append(
                f"- {method}"
            )
    else:
        lines.append(
            "No methods were identified using metadata/abstract analysis."
        )

    lines.append("")

    lines.append(
        "Candidate Limitations:"
    )

    if limitations:
        for limitation in limitations:
            lines.append(
                f"- {limitation}"
            )
    else:
        lines.append(
            "No explicit limitation statements were identified."
        )

    return "\n".join(
        lines
    )


# ============================================================
# EVIDENCE QUALITY
# ============================================================


def _calculate_evidence_quality(
    evidence: list[EvidenceItem],
) -> float:
    """
    Calculate a transparent metadata-based evidence quality
    indicator.

    This is not a scientific validity score. It measures
    completeness of retrieved metadata.
    """
    if not evidence:
        return 0.0

    scores: list[float] = []

    for item in evidence:
        score = 0.0

        if item.get(
            "paper_id"
        ):
            score += 0.15

        if item.get(
            "paper_title"
        ):
            score += 0.20

        if item.get(
            "text"
        ):
            score += 0.30

        if item.get(
            "source"
        ):
            score += 0.15

        if item.get(
            "relevance_score"
        ):
            score += 0.20

        scores.append(
            score
        )

    return round(
        sum(scores)
        / len(scores),
        4,
    )


# ============================================================
# MAIN ANALYSIS AGENT
# ============================================================


def _format_papers_for_llm(
    papers: list[dict[str, Any]],
) -> str:
    """Format a batch of papers with source_id for Gemini analysis."""
    blocks: list[str] = []
    for p in papers:
        sid = p.get("source_id") or p.get("paper_id") or "paper"
        title = _clean_text(p.get("title"))
        year = p.get("publication_year") or "n.d."
        venue = _clean_text(p.get("venue")) or "Unknown venue"
        abstract = _truncate(_clean_text(p.get("abstract")), 900)
        blocks.append(
            f"[{sid}] ({year}, {venue}) {title}\nAbstract: {abstract or 'No abstract available.'}"
        )
    return "\n\n".join(blocks)


def _extract_structured_evidence_llm(
    state: ResearchState,
    papers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Batched Gemini extraction of structured evidence records from retrieved papers.
    """
    if not is_gemini_configured():
        return []

    research_query = _clean_text(state.get("research_query"))
    objective = _clean_text(state.get("objective"))
    candidates = [p for p in papers if _clean_text(p.get("abstract"))][:24]
    if not candidates:
        candidates = papers[:16]

    batch_size = 8
    extracted: list[dict[str, Any]] = []
    total = len(candidates)

    for start in range(0, total, batch_size):
        batch = candidates[start : start + batch_size]
        append_progress_event(
            state,
            "evidence_analysis",
            f"Analysing literature... {min(start + len(batch), total)} / {total} papers processed",
            {"processed": min(start + len(batch), total), "total": total},
        )
        prompt = f"""
You are ARDA's Structured Evidence Extraction Module.
Research Topic: {research_query}
Objective: {objective or "Understand existing research"}

For EACH paper below, extract a structured evidence record using ONLY facts stated in its title/abstract.
If a field is not stated in the abstract, write "Not specified in abstract" — NEVER invent datasets, sample sizes, metrics, or findings.

Papers:
{_format_papers_for_llm(batch)}

Return ONLY a JSON array of objects, one per paper, with exact keys:
[
  {{
    "source_id": "paper_001",
    "paper_objective": "...",
    "research_problem": "...",
    "methodology": "...",
    "dataset_or_sample": "...",
    "technology_or_model": "...",
    "important_findings": "...",
    "limitations": "...",
    "future_work": "...",
    "research_theme": "...",
    "relevance_to_objective": "..."
  }}
]
""".strip()

        parsed = generate_json(prompt, temperature=0.1, default=[])
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            parsed = parsed["items"]
        if isinstance(parsed, list):
            by_sid = {p.get("source_id"): p for p in batch if p.get("source_id")}
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                sid = _clean_text(item.get("source_id"))
                paper_meta = by_sid.get(sid, {})
                item["title"] = _clean_text(paper_meta.get("title")) or _clean_text(item.get("title"))
                item["year"] = paper_meta.get("publication_year")
                item["citation_number"] = paper_meta.get("citation_number")
                extracted.append(item)

    return extracted


def _synthesize_landscape_llm(
    state: ResearchState,
    papers: list[dict[str, Any]],
    structured_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Synthesize Existing Research Landscape, Temporal Evolution, and Global Research Landscape.
    """
    if not is_gemini_configured() or not structured_evidence:
        return {}

    research_query = _clean_text(state.get("research_query"))
    domain = _clean_text(state.get("domain"))
    years = sorted(
        {p.get("publication_year") for p in papers if isinstance(p.get("publication_year"), int)}
    )
    year_summary = f"{years[0]} to {years[-1]} ({len(years)} distinct years)" if years else "Insufficient year metadata"

    ev_lines = []
    for ev in structured_evidence[:24]:
        sid = ev.get("source_id", "")
        ev_lines.append(
            f"[{sid}] ({ev.get('year', 'n.d.')}) {ev.get('title', '')} | Theme: {ev.get('research_theme', '')} | "
            f"Method: {ev.get('methodology', '')} | Finding: {ev.get('important_findings', '')} | "
            f"Limitation: {ev.get('limitations', '')}"
        )
    ev_text = "\n".join(ev_lines)

    prompt = f"""
You are ARDA's Research Landscape Synthesis Agent.
Topic: {research_query}
Domain: {domain or "General"}
Corpus Year Span: {year_summary}

Synthesize ONLY from the retrieved evidence below. Cite supporting papers inline using their [paper_XXX] IDs.
Do NOT fabricate statistics, trends, or unretrieved studies.

Retrieved Structured Evidence:
{ev_text}

Return ONLY valid JSON with this exact schema:
{{
  "what_already_exists": "2-3 paragraph synthesis answering what has already been done in this field, citing [paper_XXX].",
  "major_themes": [
    {{"theme": "...", "description": "...", "source_ids": ["paper_001"]}}
  ],
  "established_approaches": ["..."],
  "recent_advances": ["..."],
  "emerging_trends": ["..."],
  "temporal_evolution": "Analysis of how research evolved across the retrieved years (or note if year metadata is insufficient).",
  "unresolved_problems": ["..."],
  "global_landscape": {{
    "summary": "...",
    "key_themes": ["..."],
    "representative_methodologies": ["..."],
    "major_challenges": ["..."],
    "emerging_directions": ["..."],
    "source_ids": ["paper_001"]
  }}
}}
""".strip()

    data = generate_json(prompt, temperature=0.2, default={})
    return data if isinstance(data, dict) else {}


def _synthesize_regional_and_comparison_llm(
    state: ResearchState,
    papers: list[dict[str, Any]],
    global_landscape: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Analyze India-specific (or target regional_focus) literature strictly from
    retrieved papers. Never fabricates regional studies.
    """
    region = _clean_text(state.get("regional_focus")) or "India"
    needle = region.lower()
    variants = {needle, "indian"} if needle == "india" else {needle}

    regional_papers = []
    for p in papers:
        blob = " ".join(
            [
                _clean_text(p.get("title")),
                _clean_text(p.get("abstract")),
                _clean_text(p.get("venue")),
            ]
        ).lower()
        if any(v in blob for v in variants):
            regional_papers.append(p)

    if len(regional_papers) < 2:
        insufficient_msg = (
            f"Insufficient {region}-specific evidence was retrieved to support a reliable conclusion "
            f"(only {len(regional_papers)} {region}-relevant paper(s) found in the retrieved corpus)."
        )
        return (
            {
                "region": region,
                "has_sufficient_evidence": False,
                "paper_count": len(regional_papers),
                "summary": insufficient_msg,
                "themes": [],
                "methodologies": [],
                "datasets_or_populations": [],
                "challenges": [],
                "underrepresented_areas": [],
                "source_ids": [p.get("source_id", "") for p in regional_papers if p.get("source_id")],
            },
            {
                "has_comparison": False,
                "summary": f"{region} vs Global comparison omitted or limited: {insufficient_msg}",
                "dimensions": [],
            },
        )

    if not is_gemini_configured():
        return (
            {
                "region": region,
                "has_sufficient_evidence": True,
                "paper_count": len(regional_papers),
                "summary": f"Retrieved {len(regional_papers)} {region}-specific papers.",
                "themes": [],
                "methodologies": [],
                "datasets_or_populations": [],
                "challenges": [],
                "underrepresented_areas": [],
                "source_ids": [p.get("source_id", "") for p in regional_papers if p.get("source_id")],
            },
            {"has_comparison": False, "summary": "Gemini unavailable for comparative synthesis.", "dimensions": []},
        )

    prompt = f"""
You are ARDA's Regional Research & Comparative Analyst.
Topic: {_clean_text(state.get("research_query"))}
Regional Focus: {region}

Analyze ONLY the {region}-specific papers below and compare them with the Global Landscape summary.
Do NOT invent {region} studies, datasets, or statistics not present in these papers. Cite [paper_XXX] IDs.

{region}-Specific Papers:
{_format_papers_for_llm(regional_papers)}

Global Landscape Summary:
{_clean_text(global_landscape.get("summary"))}

Return ONLY valid JSON:
{{
  "regional": {{
    "summary": "...",
    "themes": ["..."],
    "methodologies": ["..."],
    "datasets_or_populations": ["..."],
    "challenges": ["..."],
    "underrepresented_areas": ["..."],
    "source_ids": ["paper_001"]
  }},
  "comparison": {{
    "has_comparison": true,
    "summary": "...",
    "dimensions": [
      {{"dimension": "Major Themes", "india": "...", "global": "..."}},
      {{"dimension": "Methodologies", "india": "...", "global": "..."}},
      {{"dimension": "Datasets & Scale", "india": "...", "global": "..."}},
      {{"dimension": "Challenges & Gaps", "india": "...", "global": "..."}}
    ]
  }}
}}
""".strip()

    parsed = generate_json(prompt, temperature=0.2, default={})
    if not isinstance(parsed, dict) or not parsed.get("regional"):
        return (
            {
                "region": region,
                "has_sufficient_evidence": True,
                "paper_count": len(regional_papers),
                "summary": f"Retrieved {len(regional_papers)} {region}-specific papers.",
                "themes": [],
                "methodologies": [],
                "datasets_or_populations": [],
                "challenges": [],
                "underrepresented_areas": [],
                "source_ids": [p.get("source_id", "") for p in regional_papers if p.get("source_id")],
            },
            {"has_comparison": False, "summary": "", "dimensions": []},
        )

    reg = parsed.get("regional", {})
    reg["region"] = region
    reg["has_sufficient_evidence"] = True
    reg["paper_count"] = len(regional_papers)
    comp = parsed.get("comparison", {"has_comparison": False, "summary": "", "dimensions": []})
    return reg, comp


def _synthesize_thematic_findings_llm(
    state: ResearchState,
    structured_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Synthesize 2-4 cross-paper thematic findings from structured evidence.
    """
    if not is_gemini_configured() or not structured_evidence:
        return []

    ev_lines = []
    for ev in structured_evidence[:16]:
        sid = ev.get("source_id", "")
        ev_lines.append(
            f"[{sid}] {ev.get('title', '')} | Theme: {ev.get('research_theme', '')} | "
            f"Method: {ev.get('methodology', '')} | Finding: {ev.get('important_findings', '')} | "
            f"Limitation: {ev.get('limitations', '')}"
        )

    prompt = f"""
You are ARDA's Thematic Evidence Synthesis Module.
Topic: {_clean_text(state.get("research_query"))}

Synthesize the structured paper evidence below into 2 to 4 overarching themes.
Do NOT summarize papers one-by-one. Synthesize across multiple papers and cite supporting [paper_XXX] IDs.

Evidence:
{chr(10).join(ev_lines)}

Return ONLY a JSON array of objects:
[
  {{
    "theme": "Short descriptive theme title",
    "synthesis": "2-3 sentence cross-paper synthesis citing [paper_XXX].",
    "supporting_source_ids": ["paper_001", "paper_004"]
  }}
]
""".strip()

    parsed = generate_json(prompt, temperature=0.2, default=[])
    if isinstance(parsed, dict) and isinstance(parsed.get("themes"), list):
        parsed = parsed["themes"]
    if not isinstance(parsed, list):
        return []

    themes: list[dict[str, Any]] = []
    for t in parsed[:5]:
        if not isinstance(t, dict) or not _clean_text(t.get("theme")):
            continue
        themes.append(
            {
                "theme": _clean_text(t.get("theme")),
                "synthesis": _clean_text(t.get("synthesis")),
                "supporting_source_ids": [
                    _clean_text(s) for s in (t.get("supporting_source_ids") or []) if _clean_text(s)
                ],
            }
        )
    return themes


def run_analysis_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Execute ARDA's Analysis Agent.

    Responsibilities:

    1. Consume literature retrieved by Research Agent.
    2. Normalize retrieved abstracts as evidence.
    3. Extract key findings.
    4. Identify observed research methods.
    5. Extract explicit candidate limitations.
    6. Calculate evidence metadata quality.
    7. Produce a structured research analysis.

    This agent does NOT:
    - select a research gap,
    - generate a hypothesis,
    - design an experiment,
    - execute an experiment.

    Those responsibilities belong to later agents.
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state["status"] = "analyzing"
    state["updated_at"] = _utc_now()

    try:
        # ----------------------------------------------------
        # VALIDATE LITERATURE
        # ----------------------------------------------------

        papers = state.get(
            "literature_papers",
            [],
        )

        if not papers:
            raise ValueError(
                "Analysis Agent requires retrieved literature."
            )

        # ----------------------------------------------------
        # BUILD EVIDENCE
        # ----------------------------------------------------

        evidence = _build_evidence_items(
            state
        )

        state[
            "retrieved_evidence"
        ] = evidence

        # ----------------------------------------------------
        # FINDINGS
        # ----------------------------------------------------

        findings = _extract_key_findings(
            evidence
        )

        state[
            "key_findings"
        ] = findings

        # ----------------------------------------------------
        # METHODS
        # ----------------------------------------------------

        methods = _extract_methods(
            state
        )

        state[
            "common_methods"
        ] = methods

        # ----------------------------------------------------
        # LIMITATIONS
        # ----------------------------------------------------

        limitations = _extract_limitations(
            state
        )

        state[
            "limitations_found"
        ] = limitations

        # ----------------------------------------------------
        # UNRESOLVED PROBLEMS
        # ----------------------------------------------------

        unresolved = list(
            limitations
        )

        state[
            "unresolved_problems"
        ] = unresolved

        # ----------------------------------------------------
        # EVIDENCE QUALITY
        # ----------------------------------------------------

        quality = (
            _calculate_evidence_quality(
                evidence
            )
        )

        state[
            "evidence_quality_score"
        ] = quality

        # ----------------------------------------------------
        # EVIDENCE SUMMARY
        # ----------------------------------------------------

        state[
            "evidence_summary"
        ] = _build_analysis_summary(
            state=state,
            evidence=evidence,
            findings=findings,
            methods=methods,
            limitations=limitations,
        )

        # ----------------------------------------------------
        # STRUCTURED EVIDENCE + THEMATIC SYNTHESIS (QUICK & DEEP)
        # ----------------------------------------------------
        research_mode = (_clean_text(state.get("research_mode")) or "deep").lower()
        if is_gemini_configured():
            # In Quick mode, extract structured evidence on up to 12 papers in 1-2 fast calls
            subset = papers[:12] if research_mode == "quick" else papers
            structured = _extract_structured_evidence_llm(state, subset)
            if structured:
                state["structured_evidence"] = structured
                llm_findings = [
                    f"{ev.get('important_findings')} [{ev.get('source_id')}]"
                    for ev in structured
                    if _clean_text(ev.get("important_findings"))
                    and "not specified" not in _clean_text(ev.get("important_findings")).lower()
                ][:12]
                if llm_findings:
                    state["key_findings"] = llm_findings
                    findings = llm_findings

                llm_methods = _filter_domain_methods(
                    [
                        _clean_text(ev.get("methodology"))
                        for ev in structured
                        if _clean_text(ev.get("methodology"))
                        and "not specified" not in _clean_text(ev.get("methodology")).lower()
                    ]
                )[:10]
                if llm_methods:
                    state["common_methods"] = llm_methods
                    methods = llm_methods

                llm_limits = [
                    f"{ev.get('limitations')} [{ev.get('source_id')}]"
                    for ev in structured
                    if _clean_text(ev.get("limitations"))
                    and "not specified" not in _clean_text(ev.get("limitations")).lower()
                    and not is_false_positive_limitation(_clean_text(ev.get("limitations")))
                ][:10]
                if llm_limits:
                    state["limitations_found"] = llm_limits
                    state["unresolved_problems"] = list(llm_limits)
                    limitations = llm_limits

                thematic = _synthesize_thematic_findings_llm(state, structured)
                if thematic:
                    meta_tmp = dict(state.get("metadata", {}) or {})
                    meta_tmp["thematic_synthesis"] = thematic
                    state["metadata"] = meta_tmp

        if research_mode != "quick" and is_gemini_configured():
            append_progress_event(
                state,
                "landscape_mapping",
                "Building existing & global research landscape...",
            )
            landscape = _synthesize_landscape_llm(state, papers, state.get("structured_evidence") or [])
            if landscape:
                state["landscape_analysis"] = landscape
                if landscape.get("what_already_exists"):
                    state["research_landscape"] = _clean_text(landscape["what_already_exists"])
                if landscape.get("unresolved_problems"):
                    state["unresolved_problems"] = [
                        _clean_text(x) for x in landscape["unresolved_problems"] if _clean_text(x)
                    ]
                global_ls = landscape.get("global_landscape") or {}
                state["global_research_landscape"] = global_ls
            else:
                global_ls = {}

            append_progress_event(
                state,
                "regional_analysis",
                f"Analysing {state.get('regional_focus') or 'India'}-specific research & global comparison...",
            )
            india_ls, india_vs_global = _synthesize_regional_and_comparison_llm(
                state, papers, global_ls
            )
            state["india_research_landscape"] = india_ls
            state["india_vs_global"] = india_vs_global

        # ----------------------------------------------------
        # ANALYSIS METADATA
        # ----------------------------------------------------

        metadata = state.get(
            "metadata",
            {},
        )

        metadata[
            "analysis"
        ] = {
            "evidence_count": len(
                evidence
            ),
            "finding_count": len(
                findings
            ),
            "method_count": len(
                methods
            ),
            "limitation_count": len(
                limitations
            ),
            "evidence_quality_score": quality,
        }

        state[
            "metadata"
        ] = metadata

        # ----------------------------------------------------
        # COMPLETE
        # ----------------------------------------------------

        state[
            "updated_at"
        ] = _utc_now()

        return mark_agent_completed(
            state,
            AGENT_NAME,
        )

    except Exception as exc:
        logger.exception(
            "Analysis Agent failed."
        )

        state[
            "updated_at"
        ] = _utc_now()

        return add_error(
            state,
            (
                f"{AGENT_NAME} failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        )


# ============================================================
# ASYNC ENTRY POINT
# ============================================================


async def arun_analysis_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible Analysis Agent entry point.
    """
    return run_analysis_agent(
        state
    )


# ============================================================
# LANGGRAPH NODE
# ============================================================


def analysis_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """
    return run_analysis_agent(
        state
    )