from __future__ import annotations

from dataclasses import replace

from .adapters.arxiv import build_arxiv_tools
from .adapters.image_generation import build_image_generation_tools
from .adapters.mineru import build_mineru_tools
from .adapters.sciverse import build_sciverse_tools
from .adapters.survey_review import build_survey_review_tools
from .manager import SkillManager
from .types import ToolSpec


_RETRIEVAL_STAGES = ("discover", "cards", "figures", "survey")
_REVIEW_STAGES = ("plan", "discover", "cards", "taxonomy", "write", "verify", "survey")
_IMAGE_STAGES = ("figures", "overview", "render", "survey")


def build_default_skill_manager() -> SkillManager:
    manager = SkillManager()
    for tool in [
        *(_tag(tool, group="retrieval", stage_tags=_RETRIEVAL_STAGES) for tool in build_mineru_tools()),
        *(_tag(tool, group="retrieval", stage_tags=_RETRIEVAL_STAGES) for tool in build_sciverse_tools()),
        *(_tag(tool, group="retrieval", stage_tags=_RETRIEVAL_STAGES) for tool in build_arxiv_tools()),
        *(_tag(tool, group="review", stage_tags=_REVIEW_STAGES) for tool in build_survey_review_tools()),
        *(_tag(tool, group="image", stage_tags=_IMAGE_STAGES) for tool in build_image_generation_tools()),
    ]:
        manager.register_tool(tool)
    return manager


def _tag(tool: ToolSpec, *, group: str, stage_tags: tuple[str, ...]) -> ToolSpec:
    return replace(tool, group=group, stage_tags=stage_tags)
