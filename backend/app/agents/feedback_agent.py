from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from app.analysis.skill_loader import SquatSkill
from app.models.schemas import AssessmentResultEnum, Finding, RepetitionMetrics


class SquatFeedbackAgent:
    """Generates concise, document-grounded feedback from deterministic findings.
    Uses OpenAI API when OPENAI_API_KEY is configured, and falls back gracefully
    to deterministic skill feedback if unavailable. Never overrides measurements or results.
    """

    def __init__(self, model: Optional[str] = None):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def is_llm_enabled(self) -> bool:
        return bool(self.api_key)

    def synthesize_feedback(
        self,
        skill: SquatSkill,
        repetitions: List[RepetitionMetrics],
        findings: List[Finding],
    ) -> str:
        """Return an overall session summary and optionally enrich individual finding feedback via OpenAI."""
        if not repetitions:
            return (
                "No complete squat repetitions were detected in the uploaded video. "
                "Ensure the full body is visible from the side and at least one complete descent and ascent occurs."
            )

        meets = sum(1 for f in findings if f.result == AssessmentResultEnum.MEETS_STANDARD)
        fails = sum(1 for f in findings if f.result == AssessmentResultEnum.DOES_NOT_MEET_STANDARD)
        cannot = sum(1 for f in findings if f.result == AssessmentResultEnum.CANNOT_ASSESS)

        deterministic_summary = (
            f"Analyzed {len(repetitions)} repetition(s) against {skill.source_document}. "
            f"Across {len(findings)} criterion evaluations: {meets} met standard, "
            f"{fails} did not meet standard, and {cannot} could not be assessed from this side-view recording."
        )

        if not self.is_llm_enabled():
            return deterministic_summary

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            # Only send structured deterministic evidence for assessable findings
            compact_findings = [
                {
                    "rep_number": f.rep_number,
                    "criterion_id": f.criterion_id,
                    "criterion_name": f.criterion_name,
                    "result": f.result.value,
                    "reference_page": f.reference_page,
                    "timestamp": f.timestamp,
                    "observed_measurement": f.observed_measurement,
                    "evidence": f.evidence,
                }
                for f in findings
                if f.result != AssessmentResultEnum.CANNOT_ASSESS
            ]

            system_prompt = (
                "You are an expert barbell squat coach grounded strictly in the provided squat reference skill. "
                "You will receive deterministic measurements and criterion results. "
                "NEVER invent measurements, NEVER change any result (MEETS_STANDARD / DOES_NOT_MEET_STANDARD / CANNOT_ASSESS), "
                "and NEVER invent thresholds not present in the evidence. "
                "Return strict JSON with keys: 'overall_summary' (2-3 concise sentences citing key Ref pages) and "
                "'finding_updates' (list of {rep_number, criterion_id, feedback} with 1-2 actionable sentences per assessable finding)."
            )

            resp = client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "total_reps": len(repetitions),
                                "summary_counts": {
                                    "MEETS_STANDARD": meets,
                                    "DOES_NOT_MEET_STANDARD": fails,
                                    "CANNOT_ASSESS": cannot,
                                },
                                "findings": compact_findings,
                            }
                        ),
                    },
                ],
                timeout=20.0,
            )

            raw_text = resp.choices[0].message.content or "{}"
            parsed = json.loads(raw_text)

            updates: Dict[tuple, str] = {}
            for item in parsed.get("finding_updates", []):
                key = (item.get("rep_number"), item.get("criterion_id"))
                fb = item.get("feedback")
                if isinstance(fb, str) and fb.strip():
                    updates[key] = fb.strip()

            for f in findings:
                key = (f.rep_number, f.criterion_id)
                if key in updates and f.result != AssessmentResultEnum.CANNOT_ASSESS:
                    f.feedback = updates[key]
                    f.ai_enhanced = True

            llm_summary = parsed.get("overall_summary")
            if isinstance(llm_summary, str) and llm_summary.strip():
                return llm_summary.strip()
            return deterministic_summary
        except Exception:
            # Never fail analysis if OpenAI API is unreachable or quota-limited
            return deterministic_summary
