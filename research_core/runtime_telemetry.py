from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_RuntimeMarker = Callable[[str], None]
_marker_callback: ContextVar[_RuntimeMarker | None] = ContextVar(
    "research_runtime_marker_callback",
    default=None,
)


@contextmanager
def bind_runtime_marker_callback(callback: _RuntimeMarker) -> Iterator[None]:
    """Bind a per-run callback to runtime markers, including propagated task contexts."""
    token = _marker_callback.set(callback)
    try:
        yield
    finally:
        _marker_callback.reset(token)


def mark_runtime_marker(name: str) -> None:
    """Emit a runtime marker when a research run has registered a callback."""
    callback = _marker_callback.get()
    if callback is not None:
        callback(name)
