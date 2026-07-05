from __future__ import annotations

from src.harness.skills.adapters.survey_review import build_survey_review_tools


def _tools():
    return {tool.name: tool for tool in build_survey_review_tools()}


def test_literature_matrix_defaults_to_review_grade_columns() -> None:
    tool = _tools()["survey_build_literature_matrix"]

    result = tool.handler(
        {
            "records": [
                {
                    "title": "World Models for Robotics",
                    "authors": ["Ada Chen", "Bo Wang"],
                    "year": 2026,
                    "domain": "robotic manipulation",
                    "method": "action-conditioned dynamics model",
                    "representation": "latent state",
                    "evaluation": "manipulation benchmarks",
                    "finding": "World models help anticipate object interactions.",
                    "limitation": "evidence is narrow to simulated tasks",
                    "evidence_ids": ["wm2026#0", "wm2026#1"],
                    "source_ref": "doc-9@120",
                }
            ],
            "matrix_type": "literature_matrix",
        }
    )

    assert result["ok"] is True
    assert result["columns"] == [
        "Citation",
        "Source Ref",
        "Evidence IDs",
        "Domain",
        "Model family",
        "Representation",
        "Task or benchmark",
        "Training paradigm",
        "Key contribution",
        "Limitation",
        "Use in review",
    ]
    row = result["rows"][0]
    assert row["cells"]["Source Ref"] == "doc-9@120"
    assert row["cells"]["Evidence IDs"] == "wm2026#0; wm2026#1"
    assert row["source_ref"] == "doc-9@120"
    assert row["evidence_ids"] == ["wm2026#0", "wm2026#1"]
    assert "| Citation | Source Ref | Evidence IDs |" in result["markdown"]


def test_literature_matrix_groups_records_and_flags_blocking_quality_gaps() -> None:
    tool = _tools()["survey_build_literature_matrix"]

    result = tool.handler(
        {
            "records": [
                {
                    "title": "World Models for Robotics",
                    "authors": ["Ada Chen"],
                    "year": 2026,
                    "doi": "10.1000/wm",
                    "domain": "robotics",
                    "finding": "Models predict action effects.",
                    "evidence_ids": ["E1"],
                },
                {
                    "title": "World Models for Robotics",
                    "authors": ["Ada Chen"],
                    "year": 2026,
                    "doi": "10.1000/wm",
                    "limitation": "Limited real-world transfer.",
                    "evidence_ids": ["E2"],
                },
                {"title": "Untraceable note", "finding": "This should be flagged."},
            ],
            "matrix_type": "literature_matrix",
            "group_by": "source",
            "quality_report": True,
        }
    )

    assert result["row_count"] == 2
    assert result["rows"][0]["evidence_ids"] == ["E1", "E2"]
    quality = result["quality_report"]
    assert quality["rows_without_evidence_ids"] == [1]
    assert quality["missing_source_rows"] == [1]
    assert quality["blocking_issues"] == [
        "1 rows lack traceable source_ref.",
        "1 rows lack evidence_ids.",
    ]
    assert "Add source_ref and evidence_ids before using this matrix in the final survey." in quality["repair_actions"]


def test_literature_matrix_supports_benchmark_and_gap_presets() -> None:
    tool = _tools()["survey_build_literature_matrix"]

    benchmark = tool.handler(
        {
            "matrix_type": "benchmark_matrix",
            "records": [
                {
                    "title": "World Model Benchmark",
                    "benchmark": "Open-world planning suite",
                    "metrics": "success rate; calibration",
                    "task": "planning",
                    "evidence_ids": ["B1"],
                    "source_ref": "bench@42",
                }
            ],
        }
    )
    gap = tool.handler(
        {
            "matrix_type": "evidence_gap_matrix",
            "records": [
                {
                    "theme": "evaluation",
                    "finding": "Benchmarks are fragmented.",
                    "gap": "standardized cross-domain protocols",
                    "evidence_ids": ["G1"],
                    "source_ref": "gap@7",
                }
            ],
        }
    )

    assert "Benchmark or dataset" in benchmark["columns"]
    assert benchmark["rows"][0]["cells"]["Metrics"] == "success rate; calibration"
    assert gap["columns"] == [
        "Theme",
        "Claim",
        "Supporting evidence",
        "Conflict or limitation",
        "Gap",
        "Source Ref",
        "Evidence IDs",
    ]
