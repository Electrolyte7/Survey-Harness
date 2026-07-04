"""Report renderers: self-contained HTML and Markdown."""
from .html import render_html
from .markdown import render_markdown

__all__ = ["render_html", "render_markdown"]
