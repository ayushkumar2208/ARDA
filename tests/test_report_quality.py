import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.agents.analysis_agent import _extract_limitations, _extract_methods
from app.agents.gap_agent import _calculate_gap_confidence
from app.agents.report_agent import _build_report
from app.state import create_initial_state
from app.tools.citation_registry import build_citation_registry
from app.tools.text_sanitizer import (
    is_false_positive_limitation,
    sanitize_academic_text,
    split_sentences_safe,
)


class TestReportQuality(unittest.TestCase):
    def test_xml_jats_sanitation(self) -> None:
        raw = "<jats:p>Hello <italic>world</italic> &amp; more.</jats:p>"
        self.assertEqual(sanitize_academic_text(raw), "Hello world & more.")

    def test_decimal_safety(self) -> None:
        text = "The Dice score was 0.7983. Further validation is required."
        sents = split_sentences_safe(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("0.7983", sents[0])

    def test_abbreviation_safety(self) -> None:
        text = "The U.S. market remains constrained. Further study is needed."
        sents = split_sentences_safe(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("U.S.", sents[0])
        self.assertNotIn("risk to the U", sents[0])

    def test_false_positive_gap_filtered(self) -> None:
        s1 = "However, with continued innovation and collaboration, the future looks bright."
        s2 = "The proposed architecture achieved competitive performance on the validation dataset."
        s3 = "We evaluated the proposed architecture as part of the Multimodal benchmark."
        self.assertTrue(is_false_positive_limitation(s1))
        self.assertTrue(is_false_positive_limitation(s2))
        self.assertTrue(is_false_positive_limitation(s3))

    def test_common_methods_no_rag_substring_leak(self) -> None:
        state = create_initial_state(research_query="EV Batteries")
        state["literature_papers"] = [
            {
                "title": "Energy storage and leveraging average degradation",
                "abstract": "Battery storage systems suffer from thermal degradation and managing aging.",
            }
        ]
        methods = _extract_methods(state)
        self.assertNotIn("rag", methods)

    def test_gap_confidence_not_blind_one(self) -> None:
        g1 = {
            "gap_id": "gap_01",
            "title": "Single source gap",
            "description": "Desc",
            "supporting_source_ids": ["paper_001"],
            "why_gap_exists": "Limited dataset",
        }
        g3 = {
            "gap_id": "gap_02",
            "title": "Multi source gap",
            "description": "Desc",
            "supporting_source_ids": ["paper_001", "paper_002", "paper_003"],
            "why_gap_exists": "Limited dataset",
            "research_opportunity": "Cross-site validation",
        }
        c1 = _calculate_gap_confidence(g1)  # type: ignore[arg-type]
        c3 = _calculate_gap_confidence(g3)  # type: ignore[arg-type]
        self.assertLess(c1, 0.70)
        self.assertGreater(c3, c1)
        self.assertLess(c3, 1.0)

    def test_report_ordering_and_no_jats_or_raw_abstract_dump(self) -> None:
        state = create_initial_state(research_query="EV Batteries", research_mode="quick")
        papers = [
            {
                "paper_id": "p1",
                "title": "Second-Life Battery Review",
                "authors": ["A. Author"],
                "abstract": "<jats:p>UNIQUE_RAW_ABSTRACT_MARKER_12345 Second-life batteries face degradation.</jats:p>",
                "publication_year": 2024,
                "source": "crossref",
                "url": "https://doi.org/10.3390/batteries10120452",
                "doi": "10.3390/batteries10120452",
                "relevance_score": 0.95,
            }
        ]
        # Simulate sanitized papers
        papers[0]["abstract"] = sanitize_academic_text(papers[0]["abstract"])
        papers, reg = build_citation_registry(papers)  # type: ignore[arg-type]
        state["literature_papers"] = papers
        state["citation_registry"] = reg
        state["structured_evidence"] = [
            {
                "source_id": "paper_001",
                "methodology": "Literature review",
                "important_findings": "Aging limits stationary reuse.",
                "limitations": "Lack of standardized SOH testing.",
            }
        ]
        state["candidate_gaps"] = [
            {
                "gap_id": "gap_01",
                "title": "Lack of Standardized SOH Assessment",
                "description": "Standardized SOH protocols are lacking.",
                "confidence": 0.69,
                "supporting_source_ids": ["paper_001"],
            }
        ]
        report = _build_report(state)
        self.assertNotIn("<jats:", report)
        self.assertNotIn("</jats:", report)
        self.assertNotIn("UNIQUE_RAW_ABSTRACT_MARKER_12345", report)
        self.assertLess(
            report.index("## 10. System Execution Status"),
            report.index("## 11. Final Conclusion"),
        )
        self.assertIn("## 12. References", report)


if __name__ == "__main__":
    unittest.main()
