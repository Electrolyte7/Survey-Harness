from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


DEFAULT_RUBRIC = {
    "citation_support": "Claims are supported by cited evidence ids or source references.",
    "source_relevance": "Cited sources are relevant to the statements they support.",
    "coverage": "The review covers the planned scope, major themes, conflicts, and gaps.",
    "synthesis_quality": "The review synthesizes across papers rather than listing summaries.",
    "matrix_quality": "Literature tables preserve source_ref/evidence_ids and use meaningful columns.",
    "organization": "Sections are coherent, non-redundant, and appropriate for an academic survey.",
}


class JudgeError(Exception):
    pass


class OpenAICompatibleJudgeClient:
    def __init__(
        self,
        api_base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
        session: Any | None = None,
    ) -> None:
        load_dotenv(Path(".env"))
        self.api_base_url = (
            api_base_url
            or os.getenv("JUDGE_API_BASE_URL")
            or os.getenv("OPENAI_IMAGE_API_BASE_URL")
            or os.getenv("OPENAI_API_BASE_URL")
            or "https://api.openai.com"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_IMAGE_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("JUDGE_MODEL") or os.getenv("OPENAI_IMAGE_RESPONSE_MODEL") or "gpt-5.5"
        self.timeout = timeout or int(os.getenv("JUDGE_TIMEOUT_SECONDS") or os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS") or "120")
        self.session = session or requests.Session()

    def list_models(self) -> list[str]:
        response = self.session.get(
            f"{_api_root(self.api_base_url)}/models",
            headers=self._headers(),
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise JudgeError(f"Model discovery failed HTTP {response.status_code}: {response.text}")
        data = response.json()
        return [str(item.get("id")) for item in data.get("data", []) if isinstance(item, dict) and item.get("id")]

    def judge_json(self, *, system: str, user: str, temperature: float = 0.0) -> dict[str, Any]:
        if not self.api_key:
            raise JudgeError("JUDGE_API_KEY, OPENAI_IMAGE_API_KEY, or OPENAI_API_KEY is required.")
        response = self.session.post(
            f"{_api_root(self.api_base_url)}/chat/completions",
            headers=self._headers(),
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            },
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise JudgeError(f"Judge call failed HTTP {response.status_code}: {response.text}")
        data = response.json()
        content = _chat_content(data)
        parsed = parse_judge_json(content)
        parsed.setdefault("model", data.get("model") or self.model)
        return parsed

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


def build_survey_judge_payload(
    *,
    topic: str,
    artifacts: dict[str, Any],
    rubric: dict[str, str] | None = None,
) -> dict[str, str]:
    rubric = rubric or DEFAULT_RUBRIC
    rubric_lines = "\n".join(f"- {name}: {description}" for name, description in rubric.items())
    system = f"""You are a strict academic literature review evaluator.
Score only from the provided artifacts. Do not use outside knowledge.
Evaluate with this rubric:
{rubric_lines}

Return JSON with:
- overall_score: integer 1-5
- rubric_scores: object mapping each rubric key to integer 1-5
- findings: list of objects with severity, category, message, evidence_ref
- repair_actions: list of concrete actions such as re-retrieve, add evidence, rewrite claim, fix citation, rebuild literature matrix

Use citation_support and source_relevance checks before judging prose quality.
Check verified claim status, citation_audit findings, and whether overview/figures are clearly labeled and not misleading.
For literature matrix checks, verify each important row has source_ref/evidence_ids and meaningful non-empty columns."""
    user = json.dumps(
        {
            "topic": topic,
            "artifacts": _compact_artifacts(artifacts),
        },
        ensure_ascii=False,
        indent=2,
    )
    return {"system": system, "user": user}


def evaluate_survey_artifacts(
    *,
    run_dir: Path,
    topic: str,
    client: OpenAICompatibleJudgeClient | None = None,
) -> dict[str, Any]:
    artifacts = load_survey_artifacts(run_dir)
    payload = build_survey_judge_payload(topic=topic, artifacts=artifacts)
    judge = (client or OpenAICompatibleJudgeClient()).judge_json(
        system=payload["system"],
        user=payload["user"],
    )
    return {
        "ok": True,
        "topic": topic,
        "run_dir": str(run_dir),
        "loaded_artifacts": list(artifacts.keys()),
        "judge": judge,
    }


def load_survey_artifacts(run_dir: Path) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    if (run_dir / "plan.json").exists():
        artifacts["plan"] = _read_json(run_dir / "plan.json")
    for draft_name in ["report.md", "draft.md", "survey.md"]:
        if (run_dir / draft_name).exists():
            artifacts["draft"] = _truncate_text((run_dir / draft_name).read_text(encoding="utf-8"), 12000)
            break
    for evidence_name in ["evidence.jsonl", "evidence_cards.jsonl"]:
        if (run_dir / evidence_name).exists():
            artifacts["evidence"] = _read_jsonl(run_dir / evidence_name, limit=80)
            break
    for json_name in [
        "discovery.json",
        "cards.json",
        "taxonomy.json",
        "verified.json",
        "figures.json",
        "overview_image.json",
        "citation_audit.json",
        "literature_matrix.json",
        "matrix.json",
    ]:
        path = run_dir / json_name
        if path.exists():
            artifacts[json_name.removesuffix(".json")] = _read_json(path)
    for audit_name in ["audit_findings.json", "citation_audit_findings.json"]:
        if (run_dir / audit_name).exists():
            artifacts[audit_name.removesuffix(".json")] = _read_json(run_dir / audit_name)
    return artifacts


def render_judge_markdown(result: dict[str, Any]) -> str:
    judge = result.get("judge") if isinstance(result.get("judge"), dict) else {}
    lines = [
        f"# Judge Report: {result.get('topic', 'Survey')}",
        "",
        f"- Run directory: `{result.get('run_dir', '')}`",
        f"- Loaded artifacts: {', '.join(result.get('loaded_artifacts', [])) or 'none'}",
        f"- Model: {judge.get('model', 'unknown')}",
        f"- Overall score: {judge.get('overall_score', 'n/a')}",
        "",
        "## Rubric Scores",
        "",
    ]
    scores = judge.get("rubric_scores") if isinstance(judge.get("rubric_scores"), dict) else {}
    if scores:
        for name, score in scores.items():
            lines.append(f"- **{name}**: {score}")
    else:
        lines.append("No rubric scores returned.")
    lines.extend(["", "## Findings", ""])
    findings = judge.get("findings") if isinstance(judge.get("findings"), list) else []
    if findings:
        for item in findings:
            if isinstance(item, dict):
                severity = item.get("severity", "info")
                category = item.get("category", "general")
                message = item.get("message", item.get("reason", ""))
                evidence_ref = item.get("evidence_ref") or item.get("subject") or ""
                suffix = f" (`{evidence_ref}`)" if evidence_ref else ""
                lines.append(f"- **{severity} / {category}**: {message}{suffix}")
            else:
                lines.append(f"- {item}")
    else:
        lines.append("No findings returned.")
    lines.extend(["", "## Repair Actions", ""])
    actions = judge.get("repair_actions") if isinstance(judge.get("repair_actions"), list) else []
    if actions:
        for action in actions:
            lines.append(f"- {action}")
    else:
        lines.append("No repair actions returned.")
    return "\n".join(lines) + "\n"


def parse_judge_json(content: str) -> dict[str, Any]:
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise JudgeError(f"Judge did not return JSON: {content}") from exc
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise JudgeError(f"Judge JSON must be an object: {parsed!r}")
    return parsed


def _chat_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise JudgeError(f"Missing choices in judge response: {data}")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise JudgeError(f"Missing message in judge response: {data}")
    return str(message.get("content") or "")


def _compact_artifacts(artifacts: dict[str, Any]) -> dict[str, Any]:
    compacted = {}
    for key, value in artifacts.items():
        if isinstance(value, str):
            compacted[key] = _truncate_text(value, 12000)
        elif isinstance(value, list):
            compacted[key] = value[:80]
        else:
            compacted[key] = value
    return compacted


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path, *, limit: int) -> list[Any]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
        if len(rows) >= limit:
            break
    return rows


def _truncate_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _api_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"
