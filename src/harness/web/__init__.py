"""Interactive web UI for the survey harness (stdlib HTTP, no extra deps)."""

__all__ = ["serve"]


def __getattr__(name: str):
    if name == "serve":
        from .server import serve

        return serve
    raise AttributeError(name)
