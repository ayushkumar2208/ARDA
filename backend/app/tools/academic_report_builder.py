from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from app.tools.citation_registry import (
    format_citation_numbers,
    format_reference_line,
    resolve_inline_source_ids,
)
from app.tools.gemini_client import generate_text, is_gemini_configured


logger = logging.getLogger(__name__)

_MEDICAL_KEYWORDS = (
    "tumor",
    "tumour",
    "cancer",
    "carcinoma",
    "oncology",
    "kidney",
    "renal",
    "disease",
    "clinical",
    "patient",
    "diagnosis",
    "therapy",
    "biomedical",
    "medical",
    "pathology",
    "cardiac",
    "diabetes",
)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _is_medical_topic(state: dict[str, Any]) -> bool:
    blob = " ".join(
        [
            _clean(state.get("research_query")),
            _clean(state.get("domain")),
            _clean(state.get("objective")),
        ]
    ).lower()
    return any(kw in blob for kw in _MEDICAL_KEYWORDS)


def _synthesize_narrative_section(
    section_name: str,
    instructions: str,
    context: str,
    fallback: str,
) -> str:
    """Use Gemini for focused narrative synthesis, with safe deterministic fallback."""
    if not is_gemini_configured():
        return fallback
    prompt = f"""
You are ARDA's Academic Report Synthesis Module.
Write the **{section_name}** section of an academic research report.

Strict Rules:
- Rely ONLY on the provided context and retrieved evidence.
- Cite supporting papers inline using their [paper_XXX] IDs (or [n] if already numbered).
- NEVER invent paper titles, authors, DOIs, URLs, statistics, datasets, or experimental results.
- Write in clear, formal academic prose. Do NOT include the section heading itself.

Instructions:
{instructions}

Context:
{context}
""".strip()
    try:
        return generate_text(prompt, temperature=0.2, max_output_tokens=1800)
    except Exception as exc:
        logger.warning("Narrative synthesis fallback for %s: %s", section_name, exc)
        return fallback


def build_comprehensive_academic_report(state: dict[str, Any]) -> str:
    """
    Build ARDA's adaptive, citation-traceable academic research report.
    """
    topic = _clean(state.get("research_query")) or "Research Investigation"
    domain = _clean(state.get("domain")) or "General Research"
    objective = _clean(state.get("objective")) or f"Comprehensive investigation of {topic}"
    timeline = _clean(state.get("timeline")) or "All available publication years"
    region = _clean(state.get("regional_focus")) or "India"
    run_id = _clean(state.get("run_id")) or "arda_run"
    generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    registry: list[dict[str, Any]] = state.get("citation_registry") or []
    papers: list[dict[str, Any]] = state.get("literature_papers") or []
    structured_ev: list[dict[str, Any]] = state.get("structured_evidence") or []
    plan: dict[str, Any] = state.get("research_plan") or {}
    stats: dict[str, Any] = state.get("retrieval_stats") or {}
    landscape: dict[str, Any] = state.get("landscape_analysis") or {}
    global_ls: dict[str, Any] = state.get("global_research_landscape") or {}
    india_ls: dict[str, Any] = state.get("india_research_landscape") or {}
    india_vs_global: dict[str, Any] = state.get("india_vs_global") or {}
    gaps: list[dict[str, Any]] = state.get("candidate_gaps") or []
    candidates: list[dict[str, Any]] = state.get("candidate_directions") or []
    ranking: list[dict[str, Any]] = state.get("candidate_ranking") or []
    selected_cand: dict[str, Any] = state.get("selected_candidate") or {}
    selected_hyp: dict[str, Any] = state.get("selected_hypothesis") or (
        (state.get("hypotheses") or [{}])[0] if state.get("hypotheses") else {}
    )
    exp_plan: dict[str, Any] = state.get("experiment_plan") or {}
    exp_result: dict[str, Any] = state.get("experiment_result") or {}
    evaluation: dict[str, Any] = state.get("evaluation") or {}
    validation_mode = _clean(state.get("validation_mode")) or "proposed"

    # Build compact context for Gemini narrative sections
    top_ev_summary = "\n".join(
        f"[{ev.get('source_id')}] ({ev.get('year', 'n.d.')}) {ev.get('title')}: "
        f"Method={ev.get('methodology')}; Findings={ev.get('important_findings')}; Limits={ev.get('limitations')}"
        for ev in structured_ev[:16]
    )
    if not top_ev_summary and papers:
        top_ev_summary = "\n".join(
            f"[{p.get('source_id', 'paper')}] ({p.get('publication_year', 'n.d.')}) {p.get('title')}"
            for p in papers[:16]
        )

    sections: list[str] = []

    # ------------------------------------------------------------
    # TITLE HEADER
    # ------------------------------------------------------------
    sections.append(
        f"# ARDA — Autonomous Research & Development Agent\n\n"
        f"**Research Topic:** {topic}  \n"
        f"**Domain:** {domain}  \n"
        f"**Objective:** {objective}  \n"
        f"**Timeline:** {timeline}  \n"
        f"**Regional Focus:** {region}  \n"
        f"**Generated Date:** {generated_date}  \n"
        f"**Research Run ID:** {run_id}"
    )

    if _is_medical_topic(state):
        sections.append(
            "> **Research-Use Disclaimer:** This report is an autonomous academic literature synthesis "
            "intended strictly for research and educational evaluation. It does not constitute clinical "
            "or patient-specific medical advice."
        )

    # ------------------------------------------------------------
    # ABSTRACT
    # ------------------------------------------------------------
    abstract_fallback = (
        f"This report presents an autonomous, evidence-driven investigation of **{topic}** within the "
        f"domain of {domain}. ARDA executed a multi-stage workflow covering research planning "
        f"({stats.get('query_count', 0)} queries), multi-provider literature retrieval across OpenAlex, arXiv, "
        f"Semantic Scholar, and Crossref ({stats.get('discovered_count', len(papers))} candidate records, "
        f"{len(papers)} selected), structured evidence extraction, global and {region}-specific landscape "
        f"mapping, research gap identification ({len(gaps)} gaps), and candidate direction ranking."
    )
    abstract_text = _synthesize_narrative_section(
        "Abstract",
        "Write a concise 150-220 word academic abstract summarizing the topic, retrieval scope, key landscape themes, top gap, and selected direction.",
        (
            f"Topic: {topic}\nDomain: {domain}\nObjective: {objective}\n"
            f"Papers Selected: {len(papers)} (from {stats.get('discovered_count', len(papers))} discovered)\n"
            f"Gaps Identified: {len(gaps)}\n"
            f"Selected Candidate: {selected_cand.get('title', 'N/A')}\n"
            f"Hypothesis: {selected_hyp.get('statement', 'N/A')}\n"
            f"Evidence:\n{top_ev_summary[:2500]}"
        ),
        abstract_fallback,
    )
    sections.append(f"## ABSTRACT\n\n{abstract_text}")

    # ------------------------------------------------------------
    # EXECUTIVE RESEARCH SUMMARY
    # ------------------------------------------------------------
    exec_lines = [
        f"- **Corpus Scope:** {stats.get('discovered_count', len(papers))} candidate works discovered; "
        f"{stats.get('unique_count', len(papers))} unique works; {len(papers)} selected into the citation registry.",
        f"- **Research Gaps Identified:** {len(gaps)} evidence-backed gaps.",
        f"- **Candidate Directions Evaluated:** {len(candidates)} candidate directions ranked via heuristic ARDA decision scoring.",
    ]
    if selected_cand:
        exec_lines.append(
            f"- **Selected Direction:** {selected_cand.get('title')} "
            f"(Priority Score: {selected_cand.get('overall_priority_score')}/10)."
        )
    if selected_hyp.get("statement"):
        exec_lines.append(f"- **Primary Hypothesis / Proposition:** {selected_hyp.get('statement')}")
    sections.append("## EXECUTIVE RESEARCH SUMMARY\n\n" + "\n".join(exec_lines))

    # ------------------------------------------------------------
    # 1. INTRODUCTION
    # ------------------------------------------------------------
    intro_fallback = (
        f"### 1.1 Background & Context\n"
        f"Research on **{topic}** spans multiple methodologies and application contexts within {domain}.\n\n"
        f"### 1.2 Scope & Objectives\n"
        f"The primary objective of this run is: {objective}. Timeline filter: {timeline}. Regional focus: {region}."
    )
    intro_text = _synthesize_narrative_section(
        "1. Introduction",
        "Write subsections 1.1 Background, 1.2 Research Context, 1.3 Scope, 1.4 Objectives, and 1.5 Research Questions based on the topic and retrieved evidence.",
        f"Topic: {topic}\nDomain: {domain}\nObjective: {objective}\nResearch Plan Angles: {plan.get('research_angles', [])}\nEvidence:\n{top_ev_summary[:2000]}",
        intro_fallback,
    )
    sections.append(f"## 1. INTRODUCTION\n\n{intro_text}")

    # ------------------------------------------------------------
    # 2. RESEARCH METHODOLOGY
    # ------------------------------------------------------------
    queries_used = (state.get("metadata") or {}).get("literature_queries") or []
    provider_counts = stats.get("provider_counts") or {}
    provider_str = ", ".join(f"{k}: {v}" for k, v in provider_counts.items()) or "OpenAlex, arXiv, Semantic Scholar, Crossref"
    meth_lines = [
        f"### 2.1 Research Planning\nClassification: `{plan.get('topic_classification', 'exploratory')}` | "
        f"Complexity: `{plan.get('complexity', 'moderate')}`. {plan.get('planning_rationale', '')}",
        f"### 2.2 Academic Sources & Search Strategy\nARDA queried four scholarly APIs (**{provider_str}**) "
        f"using {len(queries_used)} targeted queries.",
        "### 2.3 Search Queries\n" + "\n".join(f"- `{q}`" for q in queries_used[:15]),
        f"### 2.4 Literature Selection & Funnel\n- Discovered: {stats.get('discovered_count', len(papers))}\n"
        f"- Unique after DOI/title deduplication: {stats.get('unique_count', len(papers))}\n"
        f"- Timeline filter: {timeline}\n"
        f"- Final selected corpus: {len(papers)} papers",
        "### 2.5 Evidence Analysis & Limitations\nStructured extraction was performed on retrieved abstracts using Gemini, "
        "and missing metadata (e.g., unavailable DOIs or abstracts) was explicitly preserved without fabrication.",
    ]
    sections.append("## 2. RESEARCH METHODOLOGY\n\n" + "\n\n".join(meth_lines))

    # ------------------------------------------------------------
    # 3. EXISTING RESEARCH LANDSCAPE
    # ------------------------------------------------------------
    ls_parts: list[str] = []
    if landscape.get("what_already_exists"):
        ls_parts.append(f"### 3.1 What Has Already Been Done\n{landscape['what_already_exists']}")
    elif state.get("research_landscape"):
        ls_parts.append(f"### 3.1 Overview of Existing Work\n{state['research_landscape']}")

    themes = landscape.get("major_themes") or []
    if themes:
        t_lines = []
        for t in themes:
            cites = format_citation_numbers(t.get("source_ids"), registry)
            t_lines.append(f"- **{t.get('theme')}**: {t.get('description')} {cites}".strip())
        ls_parts.append("### 3.2 Major Research Themes\n" + "\n".join(t_lines))

    if landscape.get("established_approaches"):
        ls_parts.append(
            "### 3.3 Established Approaches\n"
            + "\n".join(f"- {x}" for x in landscape["established_approaches"])
        )
    if landscape.get("recent_advances"):
        ls_parts.append(
            "### 3.4 Recent Advances\n"
            + "\n".join(f"- {x}" for x in landscape["recent_advances"])
        )
    if landscape.get("emerging_trends"):
        ls_parts.append(
            "### 3.5 Emerging Trends & Temporal Evolution\n"
            + "\n".join(f"- {x}" for x in landscape["emerging_trends"])
            + (f"\n\n{landscape['temporal_evolution']}" if landscape.get("temporal_evolution") else "")
        )
    sections.append("## 3. EXISTING RESEARCH LANDSCAPE\n\n" + "\n\n".join(ls_parts))

    # ------------------------------------------------------------
    # 4. LITERATURE SYNTHESIS + TABLE
    # ------------------------------------------------------------
    synth_fallback = (
        "Cross-paper analysis of the selected literature reveals recurring methodological patterns, "
        "evaluation constraints, and domain-specific trade-offs across the retrieved studies."
    )
    synth_narrative = _synthesize_narrative_section(
        "4. Literature Synthesis",
        "Write a cross-paper synthesis comparing methods, datasets, and findings across the retrieved studies (do NOT list papers one by one; synthesize across them with [paper_XXX] citations).",
        top_ev_summary[:3500],
        synth_fallback,
    )
    lit_table_rows = [
        "| Paper | Year | Research Area | Method | Major Finding | Limitation | Citation |",
        "|---|---|---|---|---|---|---|",
    ]
    if structured_ev:
        for ev in structured_ev[:18]:
            title = _clean(ev.get("title"))[:55].replace("|", "/")
            yr = ev.get("year") or "n.d."
            area = _clean(ev.get("research_theme"))[:35].replace("|", "/")
            meth = _clean(ev.get("methodology"))[:45].replace("|", "/")
            find = _clean(ev.get("important_findings"))[:60].replace("|", "/")
            lim = _clean(ev.get("limitations"))[:50].replace("|", "/")
            cite = format_citation_numbers([ev.get("source_id", "")], registry) or f"[{ev.get('source_id', '')}]"
            lit_table_rows.append(f"| {title} | {yr} | {area} | {meth} | {find} | {lim} | {cite} |")
    else:
        for p in papers[:15]:
            title = _clean(p.get("title"))[:60].replace("|", "/")
            yr = p.get("publication_year") or "n.d."
            src = _clean(p.get("source"))
            cite = f"[{p.get('citation_number', '')}]" if p.get("citation_number") else ""
            lit_table_rows.append(f"| {title} | {yr} | {domain} | {src} | Abstract retrieved | See source | {cite} |")

    sections.append(
        "## 4. LITERATURE SYNTHESIS\n\n"
        + synth_narrative
        + "\n\n### 4.1 Literature Comparison Matrix\n\n"
        + "\n".join(lit_table_rows)
    )

    # ------------------------------------------------------------
    # 5. GLOBAL RESEARCH LANDSCAPE
    # ------------------------------------------------------------
    if global_ls:
        g_lines = []
        if global_ls.get("summary"):
            g_lines.append(global_ls["summary"])
        for key, label in (
            ("key_themes", "Global Themes"),
            ("representative_methodologies", "Representative Methodologies"),
            ("major_challenges", "Major Global Challenges"),
            ("emerging_directions", "Emerging Global Directions"),
        ):
            vals = global_ls.get(key) or []
            if vals:
                g_lines.append(f"### {label}\n" + "\n".join(f"- {v}" for v in vals))
        sections.append("## 5. GLOBAL RESEARCH LANDSCAPE\n\n" + "\n\n".join(g_lines))

    # ------------------------------------------------------------
    # 6. RESEARCH LANDSCAPE IN INDIA
    # ------------------------------------------------------------
    if india_ls:
        ind_lines = [india_ls.get("summary", "")]
        if india_ls.get("has_sufficient_evidence"):
            for key, label in (
                ("themes", f"{region} Research Themes"),
                ("methodologies", "Methodologies Observed"),
                ("datasets_or_populations", "Datasets / Populations"),
                ("challenges", "Regional Challenges"),
                ("underrepresented_areas", "Underrepresented Areas"),
            ):
                vals = india_ls.get(key) or []
                if vals:
                    ind_lines.append(f"### {label}\n" + "\n".join(f"- {v}" for v in vals))
        sections.append(f"## 6. RESEARCH LANDSCAPE IN {region.upper()}\n\n" + "\n\n".join(ind_lines))

    # ------------------------------------------------------------
    # 7. INDIA VS GLOBAL COMPARISON
    # ------------------------------------------------------------
    if india_vs_global and india_vs_global.get("has_comparison") and india_vs_global.get("dimensions"):
        comp_rows = [
            f"| Dimension | {region} | Global |",
            "|---|---|---|",
        ]
        for d in india_vs_global["dimensions"]:
            dim = _clean(d.get("dimension")).replace("|", "/")
            ind_v = _clean(d.get("india")).replace("|", "/")
            glo_v = _clean(d.get("global")).replace("|", "/")
            comp_rows.append(f"| {dim} | {ind_v} | {glo_v} |")
        sections.append(
            f"## 7. {region.upper()} VS GLOBAL COMPARISON\n\n"
            + (_clean(india_vs_global.get("summary")) + "\n\n" if india_vs_global.get("summary") else "")
            + "\n".join(comp_rows)
        )
    elif india_vs_global.get("summary"):
        sections.append(f"## 7. {region.upper()} VS GLOBAL COMPARISON\n\n{india_vs_global['summary']}")

    # ------------------------------------------------------------
    # 8. RESEARCH GAP ANALYSIS
    # ------------------------------------------------------------
    gap_blocks: list[str] = []
    for idx, g in enumerate(gaps, start=1):
        cites = format_citation_numbers(g.get("supporting_source_ids"), registry)
        block = [f"### Gap {idx}: {g.get('title', 'Research Gap')} {cites}".strip()]
        if g.get("existing_research"):
            block.append(f"- **Existing Research:** {g['existing_research']}")
        if g.get("evidence_summary"):
            block.append(f"- **Supporting Evidence:** {g['evidence_summary']}")
        elif g.get("supporting_evidence"):
            block.append(f"- **Supporting Evidence:** {'; '.join(g['supporting_evidence'][:3])}")
        if g.get("unresolved_problem"):
            block.append(f"- **Unresolved Problem:** {g['unresolved_problem']}")
        elif g.get("description"):
            block.append(f"- **Description:** {g['description']}")
        if g.get("why_gap_exists"):
            block.append(f"- **Why the Gap Exists:** {g['why_gap_exists']}")
        if g.get("research_opportunity"):
            block.append(f"- **Research Opportunity:** {g['research_opportunity']}")
        if g.get("potential_impact"):
            block.append(f"- **Potential Impact:** {g['potential_impact']}")
        if g.get("feasibility"):
            block.append(f"- **Feasibility:** {g['feasibility']}")
        block.append(f"- **Confidence:** {g.get('confidence', 'N/A')}")
        gap_blocks.append("\n".join(block))
    sections.append("## 8. RESEARCH GAP ANALYSIS\n\n" + ("\n\n".join(gap_blocks) or "No gaps identified."))

    # ------------------------------------------------------------
    # 9. CANDIDATE RESEARCH DIRECTIONS
    # ------------------------------------------------------------
    if candidates:
        cand_blocks: list[str] = []
        for idx, c in enumerate(candidates, start=1):
            cites = format_citation_numbers(c.get("supporting_source_ids"), registry)
            cand_blocks.append(
                f"### Candidate {idx}: {c.get('title')} {cites}\n"
                f"- **Research Problem:** {c.get('research_problem')}\n"
                f"- **Supporting Gap:** {c.get('supporting_gap_title') or c.get('supporting_gap_id')}\n"
                f"- **Research Question:** {c.get('research_question')}\n"
                f"- **Proposed Approach:** {c.get('proposed_approach')}\n"
                f"- **Possible Methodology:** {c.get('possible_methodology')}\n"
                f"- **Required Data/Resources:** {c.get('required_resources')}\n"
                f"- **Feasibility:** {c.get('feasibility')}\n"
                f"- **Potential Contribution:** {c.get('potential_contribution')}\n"
                f"- **Limitations & Risks:** {c.get('limitations_risks')}"
            )
        sections.append("## 9. CANDIDATE RESEARCH DIRECTIONS\n\n" + "\n\n".join(cand_blocks))

    # ------------------------------------------------------------
    # 10. CANDIDATE RANKING AND DECISION
    # ------------------------------------------------------------
    if ranking:
        r_rows = [
            "| Candidate | Evidence Gap | Evidence Support | Relevance | Impact | Feasibility | Data Avail. | Est. Novelty | Overall ARDA Score |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in ranking:
            s = r.get("scores") or {}
            r_rows.append(
                f"| {_clean(r.get('title'))[:40]} | {s.get('evidence_gap', '-')}/10 | "
                f"{s.get('evidence_support', '-')}/10 | {s.get('objective_relevance', '-')}/10 | "
                f"{s.get('potential_impact', '-')}/10 | {s.get('feasibility', '-')}/10 | "
                f"{s.get('data_availability', '-')}/10 | {s.get('estimated_novelty', '-')}/10 | "
                f"**{r.get('overall_priority_score', '-')}/10** |"
            )
        rationale = selected_cand.get("selection_rationale", "")
        sections.append(
            "## 10. CANDIDATE RANKING AND DECISION\n\n"
            "> *Note: Scores below are transparent heuristic ARDA decision scores (1–10) for prioritizing candidate directions, not scientifically validated metrics.*\n\n"
            + "\n".join(r_rows)
            + (f"\n\n**Selection Rationale:** {rationale}" if rationale else "")
        )

    # ------------------------------------------------------------
    # 11-12. SELECTED RESEARCH QUESTION & HYPOTHESIS
    # ------------------------------------------------------------
    rq = selected_cand.get("research_question") or objective
    sections.append(f"## 11. SELECTED RESEARCH QUESTION\n\n{rq}")

    if selected_hyp:
        hyp_lines = [f"**Statement:** {selected_hyp.get('statement', 'N/A')}"]
        if selected_hyp.get("rationale"):
            hyp_lines.append(f"- **Rationale:** {selected_hyp['rationale']}")
        if selected_hyp.get("independent_variables"):
            hyp_lines.append(f"- **Independent Variables:** {', '.join(selected_hyp['independent_variables'])}")
        if selected_hyp.get("dependent_variables"):
            hyp_lines.append(f"- **Dependent Variables:** {', '.join(selected_hyp['dependent_variables'])}")
        if selected_hyp.get("assumptions"):
            hyp_lines.append(f"- **Assumptions:** {'; '.join(selected_hyp['assumptions'])}")
        if selected_hyp.get("expected_outcome"):
            hyp_lines.append(f"- **Expected Contribution:** {selected_hyp['expected_outcome']}")
        sections.append("## 12. HYPOTHESIS / PROPOSED APPROACH\n\n" + "\n".join(hyp_lines))

    # ------------------------------------------------------------
    # 13-15. PROPOSED METHODOLOGY, EXPERIMENT / VALIDATION & EVALUATION
    # ------------------------------------------------------------
    if exp_plan:
        meth_plan = [
            f"- **Validation Design:** {exp_plan.get('experiment_name') or exp_plan.get('methodology') or 'Proposed Validation'}",
            f"- **Objective:** {exp_plan.get('objective', objective)}",
            f"- **Dataset / Setup:** {exp_plan.get('dataset', 'Domain-appropriate benchmark dataset')}",
            f"- **Baseline:** {exp_plan.get('baseline', 'Standard baseline')}",
            f"- **Proposed Method:** {exp_plan.get('proposed_method', 'Proposed approach')}",
            f"- **Evaluation Metrics:** {', '.join(exp_plan.get('metrics') or []) or 'Domain-specific metrics'}",
        ]
        sections.append("## 13. PROPOSED METHODOLOGY & VALIDATION DESIGN\n\n" + "\n".join(meth_plan))

    if validation_mode == "executed" and exp_result:
        sections.append(
            "## 14. EXPERIMENT EXECUTION & RESULTS\n\n"
            f"- **Execution Status:** {exp_result.get('status', 'completed')}\n"
            f"- **Baseline Results:** {exp_result.get('baseline_results', {})}\n"
            f"- **Proposed Results:** {exp_result.get('proposed_results', {})}\n"
            f"- **Conclusion:** {evaluation.get('conclusion', '')}"
        )
    else:
        sections.append(
            "## 14. VALIDATION STATUS & EVALUATION\n\n"
            f"Validation Mode: `{validation_mode}`. "
            + _clean(evaluation.get("conclusion") or "No local computational experiment was executed; a validation methodology is proposed above.")
        )

    # ------------------------------------------------------------
    # 15-17. LIMITATIONS, FUTURE DIRECTIONS, CONCLUSION
    # ------------------------------------------------------------
    ev_limits = state.get("limitations_found") or []
    run_warnings = state.get("warnings") or []
    lim_text = "### 15.1 Limitations of Retrieved Evidence\n" + (
        "\n".join(f"- {l}" for l in ev_limits[:8]) if ev_limits else "- Abstract-level analysis; full-text PDFs not parsed for all works."
    )
    lim_text += "\n\n### 15.2 Limitations of the ARDA Run\n" + (
        "\n".join(f"- {w}" for w in run_warnings[:8]) if run_warnings else "- Bounded API query budget and heuristic decision ranking."
    )
    sections.append("## 15. LIMITATIONS\n\n" + lim_text)

    conc_fallback = (
        f"This autonomous investigation of **{topic}** synthesized {len(papers)} scholarly sources into "
        f"{len(gaps)} evidence-backed research gaps and prioritized '{selected_cand.get('title', topic)}' "
        f"as the leading candidate direction."
    )
    conc_text = _synthesize_narrative_section(
        "16. Conclusion & Future Research Directions",
        "Write a clear academic conclusion and 3-5 concrete future research directions grounded in the gaps and selected candidate.",
        f"Topic: {topic}\nSelected Candidate: {selected_cand}\nGaps: {[g.get('title') for g in gaps]}",
        conc_fallback,
    )
    sections.append(f"## 16. CONCLUSION & FUTURE DIRECTIONS\n\n{conc_text}")

    # ------------------------------------------------------------
    # REFERENCES (PROGRAMMATIC FROM CENTRAL REGISTRY ONLY)
    # ------------------------------------------------------------
    if registry:
        ref_lines = [format_reference_line(entry) for entry in registry]
        sections.append("## REFERENCES\n\n" + "\n\n".join(ref_lines))
    else:
        sections.append("## REFERENCES\n\nNo external references were retrieved.")

    # ------------------------------------------------------------
    # APPENDIX
    # ------------------------------------------------------------
    corpus_rows = [
        "| # | Title | Year | Provider | DOI |",
        "|---|---|---|---|---|",
    ]
    for entry in registry:
        num = entry.get("citation_number", "")
        t = _clean(entry.get("title"))[:65].replace("|", "/")
        y = entry.get("year") or "n.d."
        prov = _clean(entry.get("provider"))
        doi_val = _clean(entry.get("doi")) or "DOI unavailable"
        corpus_rows.append(f"| [{num}] | {t} | {y} | {prov} | {doi_val} |")

    app_lines = [
        f"### Appendix A: Search Queries ({len(queries_used)})\n" + "\n".join(f"- `{q}`" for q in queries_used),
        "### Appendix B: Complete Selected Paper Registry\n" + "\n".join(corpus_rows),
        f"### Appendix C: Execution Summary\n- Run ID: `{run_id}`\n- Agents Completed: {', '.join(state.get('completed_agents') or [])}\n- Iterations: {state.get('iteration', 0)}\n- Validation Mode: `{validation_mode}`",
    ]
    sections.append("## APPENDIX\n\n" + "\n\n".join(app_lines))

    full_md = "\n\n---\n\n".join(sections)
    # Resolve any [paper_XXX] source IDs into canonical [1], [2], ... citations
    return resolve_inline_source_ids(full_md, registry)
