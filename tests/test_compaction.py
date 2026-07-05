"""Context-compaction subsystem: budget primitives, per-stage map-reduce, and
the dormant-below-budget / scales-above-budget guarantees.

DI style, no network: agents are driven by MockLLM or tiny fake LLMs, and the
batching machinery is exercised directly with deliberately small budgets (which
bypass the production block_budget floor) rather than requiring a huge fixture.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.harness import config
from src.harness.agents.relevance_agent import RelevanceAgent
from src.harness.agents.taxonomy_agent import TaxonomyAgent
from src.harness.compaction import (
    batches_by_budget,
    block_budget,
    estimate_tokens,
    fit_to_budget,
    rank_evidence,
    rank_papers,
)
from src.harness.config import Settings
from src.harness.llm.mock import MockLLM
from src.harness.pipeline import HarnessPipeline
from src.harness.schemas import Cards, Evidence, PaperCard, PaperRef
from src.harness.utils.prompt_format import parse_paper_lines, parse_evidence_block, render_evidence_block


# --- primitives ------------------------------------------------------------


def test_estimate_tokens_is_proportional_and_floored() -> None:
    assert estimate_tokens("") == 1  # never zero
    assert estimate_tokens("abcd") == 1  # 4 chars // 4
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("a" * 40) < estimate_tokens("a" * 4000)


def test_block_budget_reserves_template_and_floors() -> None:
    assert block_budget(12000) == 10000  # minus the 2000-token template reserve
    assert block_budget(500) == 500  # floored — never drops below 500
    assert block_budget(100) == 500


def test_fit_to_budget_keeps_a_prefix_within_budget() -> None:
    items = [f"{i:02d}" + "x" * 38 for i in range(10)]  # 40 chars -> 10 tokens each
    kept = fit_to_budget(items, lambda s: s, budget=25)
    assert kept == items[:2]  # a prefix: 10 + 10 <= 25, third would be 30 > 25
    assert sum(estimate_tokens(s) for s in kept) <= 25


def test_fit_to_budget_always_keeps_at_least_one() -> None:
    huge = "x" * 100_000
    kept = fit_to_budget([huge, "y"], lambda s: s, budget=5)
    assert kept == [huge]  # first item kept even though it alone busts the budget


def test_batches_by_budget_covers_all_in_order_within_budget() -> None:
    items = [f"{i:02d}" + "x" * 38 for i in range(10)]  # 10 tokens each
    batches = batches_by_budget(items, lambda s: s, budget=25)
    flat = [x for b in batches for x in b]
    assert flat == items  # full coverage, order preserved
    for b in batches:
        toks = sum(estimate_tokens(s) for s in b)
        assert toks <= 25 or len(b) == 1  # each batch fits (or is a lone oversized item)


def test_rank_evidence_orders_by_query_and_honors_top_k_without_mutation() -> None:
    evs = [
        Evidence(evidence_id="e0", paper_id="p", evidence_text="Dreamer learns latent dynamics for imagination.", score=0.1),
        Evidence(evidence_id="e1", paper_id="p", evidence_text="MuZero performs planning via tree search over learned models.", score=0.1),
        Evidence(evidence_id="e2", paper_id="p", evidence_text="An unrelated note about the weather.", score=0.9),
    ]
    ranked = rank_evidence(evs, "planning and search", top_k=2)
    assert ranked[0].evidence_id == "e1"  # best lexical match to the query
    assert len(ranked) == 2
    assert ranked[1].evidence_id == "e2"  # tie at 0.0 relevance broken by higher score
    # input is not mutated (order and scores intact — score carries quality+recency)
    assert [e.evidence_id for e in evs] == ["e0", "e1", "e2"]
    assert evs[2].score == 0.9


def test_rank_papers_orders_by_query_relevance() -> None:
    papers = [
        PaperRef(paper_id="p0", title="A study of laughter linguistics", abstract="humor and comedy"),
        PaperRef(paper_id="p1", title="World models for reinforcement learning", abstract="latent world model agents plan"),
    ]
    ranked = rank_papers(papers, "world models reinforcement learning")
    assert ranked[0].paper_id == "p1"


# --- writer per-section evidence selection ---------------------------------


def _mixed_evidence() -> list[Evidence]:
    return [
        Evidence(evidence_id="e0", paper_id="p", evidence_text="MuZero performs planning via tree search over a learned model."),
        Evidence(evidence_id="e1", paper_id="p", evidence_text="Dreamer learns latent dynamics and imagines rollouts."),
        Evidence(evidence_id="e2", paper_id="p", evidence_text="Sora is a generative video world simulator."),
    ]


def test_sections_get_distinct_top_evidence() -> None:
    evs = _mixed_evidence()
    planning = rank_evidence(evs, "Planning and Tree Search", top_k=1)
    latent = rank_evidence(evs, "Latent Dynamics Models", top_k=1)
    video = rank_evidence(evs, "Generative Video Simulators", top_k=1)
    # each section title pulls its own most-relevant snippet, not the same first row
    assert planning[0].evidence_id == "e0"
    assert latent[0].evidence_id == "e1"
    assert video[0].evidence_id == "e2"


# --- taxonomy map-reduce ---------------------------------------------------


def _cards(n: int) -> Cards:
    ideas = [
        "dreamer world model imagination",
        "muzero planning tree search",
        "td-mpc latent continuous control",
        "sora generative video simulator",
        "genie interactive video worlds",
        "cosmos foundation physical ai platform",
    ]
    return Cards(
        topic="World Models",
        cards=[
            PaperCard(paper_id=f"p{i}", title=f"Paper {i}", year=2018 + i, core_idea=ideas[i % len(ideas)])
            for i in range(n)
        ],
    )


def test_taxonomy_map_reduce_covers_all_papers_under_tiny_budget() -> None:
    cards = _cards(6)
    tax = TaxonomyAgent(MockLLM()).build(cards, budget=30)  # tiny -> batches + merge
    covered = {pid for r in tax.roots for pid in r.paper_ids}
    assert covered == {f"p{i}" for i in range(6)}  # every paper survives the merge
    assert tax.roots  # merged taxonomy is non-empty


def test_taxonomy_single_call_path_matches_no_budget() -> None:
    cards = _cards(4)
    big = TaxonomyAgent(MockLLM()).build(cards, budget=100_000)  # everything fits -> single call
    dormant = TaxonomyAgent(MockLLM()).build(cards, budget=None)  # compaction off
    assert {r.name for r in big.roots} == {r.name for r in dormant.roots}
    assert {pid for r in big.roots for pid in r.paper_ids} == {
        pid for r in dormant.roots for pid in r.paper_ids
    }


# --- relevance batch + union ----------------------------------------------


class RelevanceFakeLLM:
    """Keeps every candidate present in the prompt except off-topic 'laughter'
    papers. Deterministic per-batch, so a union across batches must equal the
    single-call result."""

    def chat(self, prompt: str) -> str:
        papers = parse_paper_lines(prompt)
        keep = [p["paper_id"] for p in papers if "laughter" not in p["title"].lower()]
        return json.dumps({"relevant_ids": keep})


def _candidates(n: int) -> list[PaperRef]:
    papers = [
        PaperRef(paper_id=f"p{i}", title=f"World models topic {i}", abstract="world model agent latent planning")
        for i in range(n)
    ]
    papers.append(PaperRef(paper_id="bad", title="A Laughter Study", abstract="humor linguistics"))
    return papers


def test_relevance_batch_union_matches_single_call() -> None:
    papers = _candidates(6)
    llm = RelevanceFakeLLM()
    single = RelevanceAgent(llm).filter("world models", papers, max_keep=100)  # budget None -> one call
    batched = RelevanceAgent(llm).filter("world models", papers, max_keep=100, budget=25)  # forces batching
    assert {p.paper_id for p in single} == {f"p{i}" for i in range(6)}
    assert {p.paper_id for p in single} == {p.paper_id for p in batched}  # union == single call
    assert "bad" not in {p.paper_id for p in batched}  # off-topic dropped in every batch


# --- universal render guard / mock lockstep --------------------------------


def test_render_evidence_block_budget_trims_and_stays_parseable() -> None:
    evs = [
        Evidence(evidence_id=f"e{i}", paper_id="p", claim_type="method",
                 evidence_text=f"Latent world model planning method number {i} " + "x" * 40)
        for i in range(20)
    ]
    full = parse_evidence_block(render_evidence_block(evs))  # no budget -> all rows
    trimmed = parse_evidence_block(render_evidence_block(evs, budget=60))
    assert len(full) == 20
    assert 1 <= len(trimmed) < 20  # trimmed to fit the budget
    ids = {e.evidence_id for e in evs}
    assert all(r["evidence_id"] in ids for r in trimmed)  # mock still parses every row
    assert [r["evidence_id"] for r in trimmed] == [f"e{i}" for i in range(len(trimmed))]  # prefix kept


# --- config knobs ----------------------------------------------------------


def test_settings_expose_compaction_defaults() -> None:
    s = Settings(
        intern_api_base="b", intern_api_endpoint="/e", intern_api_key=None,
        intern_model="m", intern_timeout=1, intern_thinking_mode=False,
        intern_max_retries=1, output_dir=Path("o"), log_dir=Path("l"),
    )
    assert s.compaction_enabled is True
    assert s.llm_prompt_budget_tokens == 12000
    assert s.writer_evidence_top_k == 12
    assert s.writer_rolling_synthesis is False


# --- end-to-end scale simulation (dormant machinery under a low budget) ----


def _offline_pipeline(tmp_path, monkeypatch, **env) -> HarnessPipeline:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    for k in ["INTERN_S2_API_KEY", "INTERN_API_KEY", "INTERN_S2_API_KEYS", "SCIVERSE_API_TOKEN"]:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return HarnessPipeline(offline=True)


def test_offline_pipeline_completes_and_verifies_under_low_budget(tmp_path, monkeypatch) -> None:
    # A very low budget forces aggressive per-prompt trimming; the pipeline must
    # still complete, render, and catch the injected false claim.
    pipeline = _offline_pipeline(tmp_path, monkeypatch, LLM_PROMPT_BUDGET_TOKENS="500")
    paths = pipeline.run_all("World Models", inject_false_claim=True)

    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "World Models" in html

    verified = json.loads((tmp_path / "out" / "verified.json").read_text(encoding="utf-8"))
    injected = [v for v in verified["verdicts"] if v["claim_id"] == "injected-false"]
    assert injected and injected[0]["status"] in {"unsupported", "overclaim"}
    assert verified["summary"].get("supported", 0) > 0  # real grounded claims still verified


def test_offline_pipeline_rolling_synthesis_completes(tmp_path, monkeypatch) -> None:
    # Exercises the opt-in sequential rolling-synthesis branch (each section sees
    # a running summary of prior ones) end-to-end so it can't hide a regression.
    pipeline = _offline_pipeline(tmp_path, monkeypatch, WRITER_ROLLING_SYNTHESIS="true")
    paths = pipeline.run_all("World Models")

    draft = json.loads((tmp_path / "out" / "draft.json").read_text(encoding="utf-8"))
    assert len(draft["sections"]) >= 2 and any(s["claims"] for s in draft["sections"])
    assert Path(paths["html"]).exists()


def test_offline_pipeline_identical_taxonomy_with_compaction_off(tmp_path, monkeypatch) -> None:
    # Dormant guarantee: at the fixture's scale, turning compaction off must not
    # change the taxonomy (compaction is a no-op below budget).
    on = _offline_pipeline(tmp_path / "on", monkeypatch, COMPACTION_ENABLED="true")
    on.run_all("World Models")
    tax_on = json.loads((tmp_path / "on" / "out" / "taxonomy.json").read_text(encoding="utf-8"))

    off = _offline_pipeline(tmp_path / "off", monkeypatch, COMPACTION_ENABLED="false")
    off.run_all("World Models")
    tax_off = json.loads((tmp_path / "off" / "out" / "taxonomy.json").read_text(encoding="utf-8"))

    assert {r["name"] for r in tax_on["roots"]} == {r["name"] for r in tax_off["roots"]}
