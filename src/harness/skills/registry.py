from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .adapters.arxiv import ArxivClient, build_arxiv_tools
from .adapters.image_generation import ResearchImageClient, build_image_generation_tools
from .adapters.mineru import MinerUClient, build_mineru_tools
from .adapters.sciverse import SciverseClient, build_sciverse_tools
from .adapters.survey_review import build_survey_review_tools
from .manager import SkillManager
from .types import ToolSpec

REQUIRED_DEFAULT_SKILL_NAMES = {
    "sciverse_list_catalog",
    "sciverse_search_papers",
    "sciverse_semantic_search",
    "sciverse_read_content",
    "sciverse_get_resource",
    "arxiv_search_papers",
    "arxiv_get_paper",
    "arxiv_download_pdf",
    "mineru_parse_url",
    "mineru_parse_file",
    "mineru_get_result",
    "survey_plan_queries",
    "survey_compact_evidence",
    "survey_build_evidence_registry",
    "survey_extract_evidence",
    "survey_screen_records",
    "survey_synthesize_gaps",
    "generate_research_figure",
}


def build_default_skill_manager(
    sciverse_client: SciverseClient | None = None,
    mineru_client: MinerUClient | None = None,
    image_client: ResearchImageClient | None = None,
    arxiv_client: ArxivClient | None = None,
    extra_tools: Iterable[ToolSpec] | None = None,
) -> SkillManager:
    manager = SkillManager()
    for tool in build_sciverse_tools(sciverse_client):
        manager.register_tool(tool)
    for tool in build_arxiv_tools(arxiv_client):
        manager.register_tool(tool)
    for tool in build_mineru_tools(mineru_client):
        manager.register_tool(tool)
    for tool in build_survey_review_tools():
        manager.register_tool(tool)
    for tool in build_research_image_tools(image_client):
        manager.register_tool(tool)
    for tool in extra_tools or ():
        manager.register_tool(tool)
    manager.validate_contract(REQUIRED_DEFAULT_SKILL_NAMES)
    return manager


def build_research_image_tools(client: ResearchImageClient | None = None):
    tools = build_image_generation_tools(client)
    return [replace(tool, group="visualization", stage_tags=("survey", "export")) for tool in tools]
