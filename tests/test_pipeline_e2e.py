from __future__ import annotations

import json

from src.harness import config
from src.harness.pipeline import HarnessPipeline
from src.harness.schemas import PlanOutput


def _offline_pipeline(tmp_path, monkeypatch) -> HarnessPipeline:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    # A real .env on disk would otherwise leak in via load_dotenv() inside
    # load_settings(), regardless of the delenv calls below (see test_concurrency.py).
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_S2_API_KEYS", raising=False)
    monkeypatch.delenv("SCIVERSE_API_TOKEN", raising=False)
    return HarnessPipeline(offline=True)


def test_run_discover_caps_planner_query_fanout(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    object.__setattr__(pipeline.settings, "discovery_query_limit", 3)
    seen = {}

    class CapturingSource:
        def search_papers(self, queries, limit):
            seen["queries"] = list(queries)
            return []

    pipeline._cached_source = CapturingSource()
    plan = PlanOutput(
        topic="World Models",
        search_queries=["q1", "q2", "q2", "q3", "q4", "q5"],
        outline=["Intro"],
    )

    pipeline.run_discover("World Models", plan=plan)

    assert seen["queries"] == ["q1", "q2", "q3"]


def test_run_discover_backfills_when_relevance_keeps_too_few(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    object.__setattr__(pipeline.settings, "discover_max_papers", 6)

    class SparseRelevance:
        def __init__(self, llm, logger):
            pass

        def filter(self, topic, papers, max_keep, budget=None):
            return papers[:1]

    import src.harness.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "RelevanceAgent", SparseRelevance)
    plan = PlanOutput(topic="World Models", search_queries=["world models"], outline=["Intro"])
    discovery = pipeline.run_discover("World Models", plan=plan)

    assert len(discovery.papers) == 6


def test_run_all_offline_produces_report_and_artifacts(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    paths = pipeline.run_all("World Models", inject_false_claim=True)

    out = tmp_path / "out"
    for name in ["plan.json", "discovery.json", "evidence.jsonl", "cards.json",
                 "taxonomy.json", "draft.json", "verified.json", "report.html", "report.md"]:
        assert (out / name).exists(), f"missing {name}"

    html = (out / "report.html").read_text(encoding="utf-8")
    assert "World Models" in html and "__EVIDENCE__" in html
    assert paths["html"].endswith("report.html")


def test_run_all_offline_flags_injected_false_claim(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    pipeline.run_all("World Models", inject_false_claim=True)

    verified = json.loads((tmp_path / "out" / "verified.json").read_text(encoding="utf-8"))
    injected = [v for v in verified["verdicts"] if v["claim_id"] == "injected-false"]
    assert injected and injected[0]["status"] in {"unsupported", "overclaim"}
    # and there is at least one genuinely supported factual claim too
    assert verified["summary"].get("supported", 0) > 0


def test_evidence_provenance_is_intact_offline(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    pipeline.run_all("World Models")

    out = tmp_path / "out"
    discovery = json.loads((out / "discovery.json").read_text(encoding="utf-8"))
    paper_ids = {p["paper_id"] for p in discovery["papers"]}
    evidence_lines = (out / "evidence.jsonl").read_text(encoding="utf-8").splitlines()
    for line in evidence_lines:
        row = json.loads(line)
        assert row["paper_id"] in paper_ids  # every evidence traces to a real paper


def test_stage_requires_prior_artifacts(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    # running verify before write should raise a clear error
    try:
        pipeline.run_verify("World Models")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as exc:
        assert "write" in str(exc) or "cards" in str(exc)
