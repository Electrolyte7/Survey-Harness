from __future__ import annotations

from run_pipeline import _run_stage


class FakeModel:
    def __init__(self, name: str) -> None:
        self.name = name

    def model_dump(self):
        return {"name": self.name}


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def run_plan(self, topic: str):
        self.calls.append(f"plan:{topic}")
        return FakeModel("plan")

    def run_read(self, topic: str):
        self.calls.append(f"read:{topic}")
        return FakeModel("papers"), FakeModel("evidence")

    def run_synthesize(self, topic: str):
        self.calls.append(f"synthesize:{topic}")
        return FakeModel("synthesis")

    def run_figures(self, topic: str):
        self.calls.append(f"figures:{topic}")
        return FakeModel("figures")

    def run_write(self, topic: str):
        self.calls.append(f"write:{topic}")
        return FakeModel("draft")

    def run_verify(self, topic: str):
        self.calls.append(f"verify:{topic}")
        return FakeModel("verification")

    def run_polish(self, topic: str):
        self.calls.append(f"polish:{topic}")
        return FakeModel("final")

    def run_overview(self, topic: str):
        self.calls.append(f"overview:{topic}")
        return FakeModel("overview")


def test_all_stage_prints_progress_and_runs_in_order(capsys) -> None:
    pipeline = FakePipeline()

    result = _run_stage(pipeline, "World Models", "all")

    assert result.model_dump() == {"name": "final"}
    assert pipeline.calls == [
        "plan:World Models",
        "read:World Models",
        "synthesize:World Models",
        "figures:World Models",
        "write:World Models",
        "verify:World Models",
        "polish:World Models",
        "overview:World Models",
    ]
    err = capsys.readouterr().err
    assert "[1/8] plan..." in err
    assert "[8/8] overview done" in err


def test_single_stage_prints_progress(capsys) -> None:
    pipeline = FakePipeline()

    result = _run_stage(pipeline, "World Models", "plan")

    assert result.model_dump() == {"name": "plan"}
    assert pipeline.calls == ["plan:World Models"]
    err = capsys.readouterr().err
    assert "[1/1] plan..." in err
    assert "[1/1] plan done" in err
