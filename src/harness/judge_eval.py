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
        self.model = model or os.getenv("JUDGE_MODEL") or "gpt-5.5"
        self.timeout = timeout or int(os.getenv("JUDGE_TIMEOUT_SECONDS") or os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS") or "120")
        self.session = session or requests.Session()

    def list_models(self) -> list[str]:
        response = self.session.get(
            f"{self.api_base_url}/v1/models",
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
            f"{self.api_base_url}/v1/chat/completions",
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
        parsed = parse_judge_json(_chat_content(data))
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
    artifacts = dict(artifacts)
    artifacts.setdefault("citation_precheck", citation_precheck(artifacts))
    rubric_lines = "\n".join(f"- {name}: {description}" for name, description in rubric.items())
    system = f"""You are a strict academic literature review evaluator following G-Eval, Prometheus-style 1-5 rubric grading, and ALCE/AIS-style attribution checks.
Score only from the provided artifacts. Do not use outside knowledge.
Evaluate with this rubric:
{rubric_lines}

Return JSON with:
- overall_score: integer 1-5
- rubric_scores: object mapping each rubric key to integer 1-5
- findings: list of objects with severity, category, message, evidence_ref
- repair_actions: list of concrete actions such as re-retrieve, add evidence, rewrite claim, fix citation, rebuild literature matrix

Use citation_support and source_relevance checks before judging prose quality.
Use the citation_precheck as deterministic evidence, but still judge semantic support from the cited snippets.
For literature matrix checks, verify each important row has source_ref/evidence_ids and meaningful non-empty columns."""
    user = json.dumps(
        {"topic": topic, "artifacts": _compact_artifacts(artifacts)},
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
    loaded_artifacts = list(artifacts.keys())
    precheck = citation_precheck(artifacts)
    artifacts["citation_precheck"] = precheck
    payload = build_survey_judge_payload(topic=topic, artifacts=artifacts)
    judge = (client or OpenAICompatibleJudgeClient()).judge_json(system=payload["system"], user=payload["user"])
    return {
        "ok": True,
        "topic": topic,
        "run_dir": str(run_dir),
        "loaded_artifacts": loaded_artifacts,
        "precheck": precheck,
        "judge": judge,
    }


def evaluate_and_write_survey_artifacts(
    *,
    run_dir: Path,
    topic: str,
    client: OpenAICompatibleJudgeClient | None = None,
) -> dict[str, Any]:
    result = evaluate_survey_artifacts(run_dir=run_dir, topic=topic, client=client)
    (run_dir / "judge_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "judge_report.md").write_text(render_judge_markdown(result), encoding="utf-8")
    return result


def citation_precheck(artifacts: dict[str, Any]) -> dict[str, Any]:
    evidence_ids = _collect_evidence_ids(artifacts.get("evidence") or [])
    cited_ids = _extract_citation_ids(str(artifacts.get("draft") or ""))
    known = [citation for citation in cited_ids if citation in evidence_ids]
    unknown = _dedupe([citation for citation in cited_ids if citation not in evidence_ids])
    matrix_rows = _matrix_rows(artifacts.get("literature_matrix"))
    missing_source_rows = [index for index, row in enumerate(matrix_rows) if not _matrix_row_source(row)]
    missing_evidence_rows = [index for index, row in enumerate(matrix_rows) if not _matrix_row_evidence_ids(row)]
    return {
        "evidence_count": len(evidence_ids),
        "citation_count": len(cited_ids),
        "known_citation_count": len(known),
        "unknown_citation_ids": unknown,
        "citation_link_precision": (len(known) / len(cited_ids)) if cited_ids else 1.0,
        "matrix_row_count": len(matrix_rows),
        "matrix_rows_missing_source": missing_source_rows,
        "matrix_rows_missing_evidence_ids": missing_evidence_rows,
    }


def render_judge_markdown(result: dict[str, Any]) -> str:
    judge = result.get("judge") if isinstance(result.get("judge"), dict) else {}
    precheck = result.get("precheck") if isinstance(result.get("precheck"), dict) else {}
    lines = [
        "# Judge Report",
        "",
        f"Topic: {result.get('topic', 'unknown')}",
        f"Judge Model: {judge.get('model', 'unknown')}",
        f"Overall Score: {judge.get('overall_score', 'n/a')}/5",
        "",
        "## Rubric Scores",
        "",
    ]
    rubric_scores = judge.get("rubric_scores") if isinstance(judge.get("rubric_scores"), dict) else {}
    if rubric_scores:
        for key, value in rubric_scores.items():
            lines.append(f"- {key}: {value}/5")
    else:
        lines.append("- No rubric scores returned.")
    lines.extend(["", "## Deterministic Precheck", ""])
    for key, value in precheck.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Findings", ""])
    findings = judge.get("findings") if isinstance(judge.get("findings"), list) else []
    if findings:
        for finding in findings:
            if isinstance(finding, dict):
                prefix = f"[{finding.get('severity', 'info')}]"
                category = finding.get("category")
                message = finding.get("message") or finding
                lines.append(f"- {prefix} {category}: {message}")
            else:
                lines.append(f"- {finding}")
    else:
        lines.append("- No findings returned.")
    lines.extend(["", "## Repair Actions", ""])
    repairs = judge.get("repair_actions") if isinstance(judge.get("repair_actions"), list) else []
    if repairs:
        for item in repairs:
            lines.append(f"- {item}")
    else:
        lines.append("- No repair actions returned.")
    return "\n".join(lines) + "\n"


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
    for matrix_name in ["literature_matrix.json", "matrix.json"]:
        if (run_dir / matrix_name).exists():
            artifacts["literature_matrix"] = _read_json(run_dir / matrix_name)
            break
    for audit_name in ["audit_findings.json", "citation_audit_findings.json"]:
        if (run_dir / audit_name).exists():
            artifacts[audit_name.removesuffix(".json")] = _read_json(run_dir / audit_name)
    return artifacts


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


def _collect_evidence_ids(evidence: Any) -> set[str]:
    ids = set()
    if not isinstance(evidence, list):
        return ids
    for item in evidence:
        if not isinstance(item, dict):
            continue
        for key in ["evidence_id", "id"]:
            if item.get(key):
                ids.add(str(item[key]))
    return ids


def _extract_citation_ids(text: str) -> list[str]:
    citation_map = _extract_numeric_citation_map(text)
    body = re.split(r"\n##\s+Appendix:\s+citation map\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    ids = re.findall(r"\bE\d{3,}\b", body)
    ids.extend(re.findall(r"\[([A-Za-z0-9_.:-]+#[0-9]+)\]", body))
    for number in re.findall(r"\[(\d+)\]", body):
        mapped = citation_map.get(int(number))
        ids.append(mapped if mapped else f"[{number}]")
    return ids


def _extract_numeric_citation_map(text: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    pattern = re.compile(r"^-\s*\[(\d+)\]\s+`([^`]+)`\s*$", re.MULTILINE)
    for match in pattern.finditer(text):
        mapping[int(match.group(1))] = match.group(2)
    return mapping


def _matrix_rows(matrix: Any) -> list[dict[str, Any]]:
    if not isinstance(matrix, dict):
        return []
    rows = matrix.get("rows")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _matrix_row_source(row: dict[str, Any]) -> str:
    if row.get("source_ref"):
        return str(row["source_ref"])
    cells = row.get("cells")
    if isinstance(cells, dict) and cells.get("Source"):
        return str(cells["Source"])
    if isinstance(cells, dict) and cells.get("Source Ref"):
        return str(cells["Source Ref"])
    return ""


def _matrix_row_evidence_ids(row: dict[str, Any]) -> list[Any]:
    value = row.get("evidence_ids")
    if isinstance(value, list):
        return value
    cells = row.get("cells")
    if isinstance(cells, dict) and cells.get("Evidence IDs"):
        return [item.strip() for item in str(cells["Evidence IDs"]).split(";") if item.strip()]
    return []


def _dedupe(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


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
