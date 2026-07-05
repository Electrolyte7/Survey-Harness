from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from dotenv import load_dotenv


SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")
DEFAULT_PROMPT = (
    "Create a clean academic visual abstract for a survey on World Models. "
    "Use a high-quality academic survey infographic / graphical abstract style, suitable as a publication-ready overview figure. "
    "Make the figure structured, hierarchical, and modular, with very clear logical partitions. "
    "Use a three-layer composition: a top horizontal process chain with connected arrow or chevron modules; "
    "a middle band for functions and constraints with long horizontal arrows and dark bottleneck-arrow modules; "
    "and a bottom system diagram with a central circle plus an iterative ring of A-F surrounding modules. "
    "The narrative should read from application scenarios, to constraint and bottleneck problems, to an AI solution framework. "
    "Use flat vector illustration with subtle outlines and soft shadows, between a research-paper figure and a polished executive-slide diagram. "
    "Include consistent small icons such as industrial equipment, sensors, AI chips, databases, and network nodes. "
    "Use low-saturation pastel / Morandi academic colors: blue, cyan, green, gray, pale purple, and light orange, with deeper blue for the main title and central theme. "
    "Use formal academic typography, bold module headings, concise explanatory phrases, high information density, tidy layout, and strong readability. "
    "Do not include citations, authors, DOI, fake plots, logos, photorealistic elements, or overly cartoon-like rendering."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone GPT Image 2 smoke test using .env image credentials."
    )
    parser.add_argument("--dotenv", default=".env", help="Path to dotenv file.")
    parser.add_argument("--transport", choices=["sdk", "raw"], default="sdk", help="Call path to test.")
    parser.add_argument("--output", default="outputs/image_test/gpt_image_test.png", help="PNG output path.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Image prompt.")
    parser.add_argument("--model", default=None, help="Image model. Defaults to OPENAI_IMAGE_MODEL or gpt-image-2.")
    parser.add_argument("--size", default=None, help="Image size. Defaults to OPENAI_IMAGE_SIZE or 1536x1024.")
    parser.add_argument("--quality", default=None, help="Image quality. Defaults to OPENAI_IMAGE_QUALITY or medium.")
    parser.add_argument(
        "--response-format",
        choices=["b64_json", "url"],
        default=None,
        help="Image API response format. Defaults to OPENAI_IMAGE_RESPONSE_FORMAT or b64_json.",
    )
    parser.add_argument("--timeout", type=int, default=None, help="Request timeout in seconds.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL. Defaults to OPENAI_IMAGE_API_BASE_URL.")
    parser.add_argument(
        "--style-reference",
        default=None,
        help="Optional local reference image path. Omitted by default to avoid slower image-edit calls.",
    )
    parser.add_argument(
        "--no-output-format",
        action="store_true",
        help="Do not send output_format=png. Useful for diagnosing provider compatibility.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit without calling the API.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dotenv_path = Path(args.dotenv)
    if dotenv_path.exists():
        load_dotenv(dotenv_path)

    key_name, api_key = _image_api_key()
    if not api_key:
        print("ERROR: OPENAI_API_KEY or OPENAI_IMAGE_API_KEY is not set.", file=sys.stderr)
        return 2

    model = args.model or os.getenv("OPENAI_IMAGE_MODEL") or "gpt-image-2"
    size = args.size or os.getenv("OPENAI_IMAGE_SIZE") or "1536x1024"
    quality = args.quality or os.getenv("OPENAI_IMAGE_QUALITY") or "medium"
    response_format = args.response_format or os.getenv("OPENAI_IMAGE_RESPONSE_FORMAT") or "b64_json"
    timeout = args.timeout or int(os.getenv("OPENAI_IMAGE_TIMEOUT") or os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS") or "120")
    base_url = args.base_url if args.base_url is not None else os.getenv("OPENAI_IMAGE_API_BASE_URL")
    style_reference = _optional_path(args.style_reference)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    use_output_format = not args.no_output_format

    _print_config(
        dotenv_path=dotenv_path,
        key_name=key_name,
        transport=args.transport,
        model=model,
        size=size,
        quality=quality,
        timeout=timeout,
        base_url=base_url,
        output_path=output_path,
        use_output_format=use_output_format,
        style_reference=style_reference,
        response_format=response_format,
    )
    if args.dry_run:
        print("DRY RUN: no API request was sent.")
        return 0

    try:
        if args.transport == "sdk":
            saved = _generate_with_sdk(
                api_key=api_key,
                base_url=base_url,
                model=model,
                prompt=args.prompt,
                size=size,
                quality=quality,
                timeout=timeout,
                output_path=output_path,
                use_output_format=use_output_format,
                style_reference=style_reference,
                response_format=response_format,
            )
        else:
            saved = _generate_with_raw_http(
                api_key=api_key,
                base_url=base_url,
                model=model,
                prompt=args.prompt,
                size=size,
                quality=quality,
                timeout=timeout,
                output_path=output_path,
                use_output_format=use_output_format,
                style_reference=style_reference,
                response_format=response_format,
            )
    except Exception as exc:
        print("FAILED:", _safe(str(exc) or exc.__class__.__name__), file=sys.stderr)
        return 1

    print(f"SUCCESS: saved PNG to {saved} ({saved.stat().st_size} bytes)")
    return 0


def _generate_with_sdk(
    *,
    api_key: str,
    base_url: str | None,
    model: str,
    prompt: str,
    size: str,
    quality: str,
    timeout: int,
    output_path: Path,
    use_output_format: bool,
    style_reference: Path | None,
    response_format: str,
) -> Path:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI SDK is not installed. Run: python -m pip install -r requirements.txt") from exc

    kwargs: dict[str, object] = {"api_key": api_key, "timeout": timeout}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)

    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "size": size,
        "quality": quality,
    }
    if use_output_format:
        payload["output_format"] = "png"
    if response_format == "url":
        payload["response_format"] = "url"
    if style_reference is not None:
        with style_reference.open("rb") as image_file:
            result = client.images.edit(image=[image_file], **payload)
    else:
        result = client.images.generate(**payload)
    if response_format == "url":
        image_url = _extract_sdk_url(result)
        output_path.write_bytes(_download_image(image_url, timeout))
    else:
        image_base64 = _extract_sdk_b64(result)
        output_path.write_bytes(base64.b64decode(image_base64))
    return output_path


def _generate_with_raw_http(
    *,
    api_key: str,
    base_url: str | None,
    model: str,
    prompt: str,
    size: str,
    quality: str,
    timeout: int,
    output_path: Path,
    use_output_format: bool,
    style_reference: Path | None,
    response_format: str,
) -> Path:
    root = (base_url or "https://api.openai.com/v1").rstrip("/")
    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "size": size,
        "quality": quality,
    }
    if use_output_format:
        payload["output_format"] = "png"
    if response_format == "url":
        payload["response_format"] = "url"
    if style_reference is not None:
        url = f"{root}/images/edits"
        with style_reference.open("rb") as image_file:
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                data={key: str(value) for key, value in payload.items()},
                files={"image": (style_reference.name, image_file, _mime_type(style_reference))},
                timeout=timeout,
            )
    else:
        url = f"{root}/images/generations"
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code} from {url}: {_safe(response.text[:2000])}")
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Non-JSON response from {url}: {_safe(response.text[:2000])}") from exc
    if response_format == "url":
        output_path.write_bytes(_download_image(_extract_response_url(data), timeout))
    else:
        image_base64 = _extract_response_b64(data)
        output_path.write_bytes(base64.b64decode(image_base64))
    return output_path


def _extract_sdk_b64(result: object) -> str:
    data = getattr(result, "data", None)
    if data and getattr(data[0], "b64_json", None):
        return str(data[0].b64_json)
    if hasattr(result, "model_dump"):
        return _extract_response_b64(result.model_dump())
    raise RuntimeError(f"Response did not contain data[0].b64_json: {_safe(repr(result)[:2000])}")


def _extract_sdk_url(result: object) -> str:
    data = getattr(result, "data", None)
    if data and getattr(data[0], "url", None):
        return str(data[0].url)
    if hasattr(result, "model_dump"):
        return _extract_response_url(result.model_dump())
    raise RuntimeError(f"Response did not contain data[0].url: {_safe(repr(result)[:2000])}")


def _extract_response_b64(data: dict[str, object]) -> str:
    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        image_base64 = items[0].get("b64_json")
        if isinstance(image_base64, str) and image_base64:
            return image_base64
    raise RuntimeError(f"Response did not contain data[0].b64_json: {_safe(json.dumps(data, ensure_ascii=False)[:2000])}")


def _extract_response_url(data: dict[str, object]) -> str:
    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        image_url = items[0].get("url")
        if isinstance(image_url, str) and image_url:
            return image_url
    raise RuntimeError(f"Response did not contain data[0].url: {_safe(json.dumps(data, ensure_ascii=False)[:2000])}")


def _download_image(image_url: str, timeout: int) -> bytes:
    response = requests.get(image_url, timeout=timeout)
    if response.status_code >= 400:
        raise RuntimeError(f"Image URL download returned HTTP {response.status_code}: {_safe(response.text[:1000])}")
    return response.content


def _image_api_key() -> tuple[str, str | None]:
    for name in ("OPENAI_API_KEY", "OPENAI_IMAGE_API_KEY"):
        value = os.getenv(name)
        if value:
            return name, value
    return "", None


def _optional_path(value: str | None) -> Path | None:
    if value is None or not value.strip():
        return None
    path = Path(value.strip())
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists() or not path.is_file():
        raise SystemExit(f"ERROR: style reference image not found: {value}")
    return path


def _mime_type(path: Path) -> str:
    suffix = path.suffix.casefold()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def _print_config(
    *,
    dotenv_path: Path,
    key_name: str,
    transport: str,
    model: str,
    size: str,
    quality: str,
    timeout: int,
    base_url: str | None,
    output_path: Path,
    use_output_format: bool,
    style_reference: Path | None,
    response_format: str,
) -> None:
    print("GPT Image 2 smoke test")
    print(f"dotenv: {dotenv_path} exists={dotenv_path.exists()}")
    print(f"api_key: set via {key_name}")
    print(f"transport: {transport}")
    print(f"base_url: {base_url or 'default OpenAI SDK base URL'}")
    print(f"model: {model}")
    print(f"size: {size}")
    print(f"quality: {quality}")
    print(f"timeout: {timeout}")
    print(f"output_format: {'png' if use_output_format else 'omitted'}")
    print(f"response_format: {response_format}")
    print(f"output: {output_path}")
    print(f"style_reference: {_display_path(style_reference) if style_reference is not None else 'missing'}")
    print("proxy env:")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        value = os.getenv(name) or os.getenv(name.lower())
        print(f"  {name}: {_mask_proxy(value) if value else 'missing'}")


def _mask_proxy(value: str) -> str:
    parsed = urlsplit(value)
    if not parsed.netloc:
        return "set"
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{host}{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _display_path(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def _safe(value: str) -> str:
    return SECRET_RE.sub("sk-***", value)


if __name__ == "__main__":
    raise SystemExit(main())
