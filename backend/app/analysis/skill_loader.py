from __future__ import annotations

import json
import os
from typing import Any, Dict, List
from pydantic import BaseModel, Field


DEFAULT_SKILL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "skills",
    "squat_analysis_skill.json",
)


class SkillCriterion(BaseModel):
    criterion_id: str
    criterion_name: str
    category: str
    description: str
    reference_page: int
    additional_reference_pages: List[int] = Field(default_factory=list)
    reference_section: str = ""
    required_landmarks: List[str] = Field(default_factory=list)
    assessment_method: str
    side_view_assessable: bool
    known_limitations: List[str] = Field(default_factory=list)
    expected_results: List[str] = Field(default_factory=list)
    feedback_guidance: Dict[str, str] = Field(default_factory=dict)


class SquatSkill(BaseModel):
    skill_id: str
    version: str
    title: str
    source_document: str
    description: str
    assessment_states: List[str]
    configurable_parameters: Dict[str, float] = Field(default_factory=dict)
    criteria: List[SkillCriterion]


class SkillLoader:
    """Loads and caches the squat analysis skill JSON, supporting live reload."""

    def __init__(self, skill_path: str = DEFAULT_SKILL_PATH):
        self.skill_path = os.path.abspath(skill_path)
        self._skill: SquatSkill = self._load_from_disk()

    def _load_from_disk(self) -> SquatSkill:
        if not os.path.exists(self.skill_path):
            raise FileNotFoundError(f"Skill file not found at {self.skill_path}")
        with open(self.skill_path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = json.load(f)
        return SquatSkill(**raw)

    def get_skill(self) -> SquatSkill:
        return self._skill

    def reload(self) -> SquatSkill:
        self._skill = self._load_from_disk()
        return self._skill
