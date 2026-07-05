from __future__ import annotations

from .adapters.arxiv import build_arxiv_tools
from .adapters.image_generation import build_image_generation_tools
from .adapters.mineru import build_mineru_tools
from .adapters.sciverse import build_sciverse_tools
from .adapters.survey_review import build_survey_review_tools
from .manager import SkillManager


def build_default_skill_manager() -> SkillManager:
    manager = SkillManager()
    for tool in [
        *build_mineru_tools(),
        *build_sciverse_tools(),
        *build_arxiv_tools(),
        *build_survey_review_tools(),
        *build_image_generation_tools(),
    ]:
        manager.register_tool(tool)
    return manager
