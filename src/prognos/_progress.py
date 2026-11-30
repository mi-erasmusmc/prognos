"""Logging configuration and interactive terminal progress display.

``prognos`` follows the Python library logging convention: importing the package attaches
only a `logging.NullHandler` to the ``"prognos"`` logger (unless ``PROGNOS_LOG`` is
set in the environment) and never touches the root logger, so noisy third-party database
drivers remain silent.

In interactive terminals, long-running stages automatically display a single-line live
progress indicator on ``stderr`` once an operation runs longer than a brief threshold, and
erase it cleanly on completion. Progress is automatically disabled in non-interactive
streams, CI environments, and test runs, and can be controlled explicitly with
`configure` or the ``PROGNOS_PROGRESS`` environment variable.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from typing import TextIO

from prognos._errors import SpecError, message

__all__ = [
    "ENV_LOG",
    "ENV_PROGRESS",
    "ProgressAwareHandler",
    "ProgressScope",
    "configure",
    "format_rows",
    "is_progress_enabled",
    "is_sql_optimization_enabled",
    "progress_scope",
    "safe_log_count",
    "safe_outcome_count",
    "warn",
    "write_stderr_line",
]

ENV_LOG = "PROGNOS_LOG"
ENV_PROGRESS = "PROGNOS_PROGRESS"

_LOGGER_NAME = "prognos"
_DEFAULT_DELAY_S = 0.8
_NESTED_GRACE_S = 0.15
_TICK_INTERVAL_S = 0.15
_MIN_REDRAW_INTERVAL_S = 0.05
_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")
_UNICODE_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_ASCII_FRAMES = ("|", "/", "-", "\\")
_TRUTHY = frozenset({"1", "true", "on", "yes"})
_FALSY = frozenset({"0", "false", "off", "no", "none"})

_VALID_LEVELS: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}


def safe_log_count(value: int, *, minimum: int = 5) -> str:
    """Return ``value`` formatted for logs, suppressing counts between 1 and ``minimum - 1``.

    Console logs are frequently copied into issues or emails, so entry and person counts
    obey the same minimum-cell suppression rule as exported summaries.
    """
    if 0 < value < minimum:
        return f"fewer than {minimum}"
    return f"{value:,}"


def safe_outcome_count(n_entries: int, n_outcomes: int, *, minimum: int = 5) -> str:
    """Return an outcome count for logs, suppressing when outcomes or non-outcomes are small."""
    if (0 < n_outcomes < minimum) or (0 < n_entries - n_outcomes < minimum):
        return "a suppressed number of"
    return f"{n_outcomes:,}"


def format_rows(value: int) -> str:
    """Format a large non-patient row count (such as covariate entries) concisely."""
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 10_000:
        return f"{value / 1_000:.0f}k"
    return f"{value:,}"


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if not normalized:
        return None
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    return None


def _is_truthy_env(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    normalized = raw.strip().lower()
    return bool(normalized) and normalized not in _FALSY


def _has_real_fileno(stream: TextIO) -> bool:
    fileno = getattr(stream, "fileno", None)
    if not callable(fileno):
        return False
    try:
        fileno()
    except (OSError, ValueError, io.UnsupportedOperation):
        return False
    return True


def _is_modern_windows_terminal() -> bool:
    return any(
        os.environ.get(var) for var in ("WT_SESSION", "TERM_PROGRAM", "ANSICON", "ConEmuANSI")
    )


def _supports_unicode(stream: TextIO) -> bool:
    encoding = getattr(stream, "encoding", None)
    if not (isinstance(encoding, str) and "utf" in encoding.lower()):
        return False
    if sys.platform == "win32" and _has_real_fileno(stream) and not _is_modern_windows_terminal():
        return False
    return True


def _supports_ansi(stream: TextIO) -> bool:
    if (os.environ.get("TERM") or "").strip().lower() == "dumb":
        return False
    if not _has_real_fileno(stream):
        return False
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        if not isatty():
            return False
    except (OSError, ValueError):
        return False
    if sys.platform == "win32":
        return _is_modern_windows_terminal()
    return True


def _sanitize_message(text: str) -> str:
    return _CONTROL_WS_RE.sub(" ", text)


def _terminal_columns(stream: TextIO | None = None) -> int:
    if stream is not None:
        fileno = getattr(stream, "fileno", None)
        if callable(fileno):
            try:
                return max(20, os.get_terminal_size(fileno()).columns)
            except (OSError, ValueError, io.UnsupportedOperation):
                pass
    try:
        cols = shutil.get_terminal_size((80, 24)).columns
    except OSError:
        cols = 80
    return max(20, cols)


def _format_elapsed(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total = int(seconds)
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m {secs:02d}s"


def _parse_level(level: int | str) -> int:
    if isinstance(level, bool):
        raise SpecError(
            message(
                "Invalid logging level.",
                "Expected a logging level name or integer (for example 'INFO' or logging.DEBUG).",
                "Pass 'DEBUG', 'INFO', 'WARNING', 'ERROR', or a standard logging level integer.",
                level,
            )
        )
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        key = level.strip().upper()
        if key in _VALID_LEVELS:
            return _VALID_LEVELS[key]
    raise SpecError(
        message(
            f"Unknown logging level: {level!r}.",
            "prognos logging accepts standard Python logging level names and integers.",
            "Pass one of 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL', or a logging integer.",
            level,
        )
    )


class _ScopeEntry:
    __slots__ = ("message", "show_after", "started")

    def __init__(self, text: str, started: float, show_after: float) -> None:
        self.message = _sanitize_message(text)
        self.started = started
        self.show_after = show_after


class _ProgressController:
    """Thread-safe coordinator for single-line interactive stderr progress and log output."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._override: bool | None = None
        self._stack: list[_ScopeEntry] = []
        self._stream: TextIO | None = None
        self._delay_s: float = _DEFAULT_DELAY_S
        self._tick_s: float = _TICK_INTERVAL_S
        self._root_started: float = 0.0
        self._visible: bool = False
        self._last_len: int = 0
        self._frame: int = 0
        self._last_draw: float = 0.0
        self._last_update_draw: float = 0.0
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None

    def get_override(self) -> bool | None:
        with self.lock:
            return self._override

    def set_override(self, enabled: bool | None) -> None:
        with self.lock:
            self._override = enabled
            if enabled is False:
                self.clear_line_locked()

    def is_enabled(self, stream: TextIO | None = None) -> bool:
        with self.lock:
            override = self._override
        if override is not None:
            return override
        env_val = _parse_bool_env(ENV_PROGRESS)
        if env_val is not None:
            return env_val
        if _is_truthy_env("CI") or os.environ.get("PYTEST_CURRENT_TEST"):
            return False
        if (os.environ.get("TERM") or "").strip().lower() == "dumb":
            return False
        target = stream if stream is not None else sys.stderr
        isatty = getattr(target, "isatty", None)
        if not callable(isatty):
            return False
        try:
            return bool(isatty())
        except (OSError, ValueError):
            return False

    def _active_entry_locked(self, now: float) -> _ScopeEntry | None:
        for entry in reversed(self._stack):
            if now >= entry.show_after:
                return entry
        return None

    def push(
        self,
        text: str,
        *,
        stream: TextIO | None = None,
        delay: float | None = None,
        tick_interval: float | None = None,
    ) -> _ScopeEntry | None:
        now = time.monotonic()
        with self.lock:
            if not self._stack:
                target = stream if stream is not None else sys.stderr
                if not self.is_enabled(target):
                    return None
                effective_delay = _DEFAULT_DELAY_S if delay is None else max(0.0, float(delay))
                entry = _ScopeEntry(text, now, now + effective_delay)
                self._stack.append(entry)
                self._stream = target
                self._delay_s = effective_delay
                self._tick_s = (
                    _TICK_INTERVAL_S if tick_interval is None else max(0.01, float(tick_interval))
                )
                self._root_started = now
                self._visible = False
                self._last_len = 0
                self._frame = 0
                self._last_draw = 0.0
                self._last_update_draw = 0.0
                stop_event = threading.Event()
                self._stop_event = stop_event
                if self._delay_s == 0.0:
                    self._render_locked(now, advance_frame=False)
                thread = threading.Thread(
                    target=self._run_ticker,
                    args=(stop_event,),
                    name="prognos-progress",
                    daemon=True,
                )
                self._thread = thread
                thread.start()
                return entry
            grace = min(_NESTED_GRACE_S, self._delay_s) if delay is None else max(0.0, float(delay))
            entry = _ScopeEntry(text, now, now + grace)
            self._stack.append(entry)
            if self._visible and grace == 0.0:
                self._render_locked(now, advance_frame=False)
            return entry

    def update(self, entry: _ScopeEntry | None, text: str) -> None:
        if entry is None:
            return
        now = time.monotonic()
        with self.lock:
            if entry not in self._stack:
                return
            entry.message = _sanitize_message(text)
            if (
                self._stack
                and self._stack[-1] is entry
                and (now >= entry.show_after)
                and (now - self._last_update_draw) >= _MIN_REDRAW_INTERVAL_S
            ):
                self._render_locked(now, advance_frame=False, from_update=True)

    def pop(self, entry: _ScopeEntry | None) -> None:
        if entry is None:
            return
        stop_event: threading.Event | None = None
        thread: threading.Thread | None = None
        with self.lock:
            try:
                idx = self._stack.index(entry)
            except ValueError:
                return
            del self._stack[idx]
            if not self._stack:
                stop_event = self._stop_event
                thread = self._thread
                self._stop_event = None
                self._thread = None
                if stop_event is not None:
                    stop_event.set()
                self.clear_line_locked()
                self._stream = None
            elif self._visible:
                self._render_locked(time.monotonic(), advance_frame=False)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)

    def clear_line_locked(self) -> None:
        """Erase the transient progress line if visible. Caller must hold ``self.lock``."""
        if not self._visible or self._stream is None:
            return
        try:
            if _supports_ansi(self._stream):
                self._stream.write("\r\x1b[2K\r")
            else:
                width = max(self._last_len, 1)
                self._stream.write("\r" + (" " * width) + "\r")
            self._stream.flush()
        except (OSError, ValueError):
            pass
        self._visible = False
        self._last_len = 0

    def redraw_locked(self) -> None:
        """Redraw the active progress line after a log record. Caller must hold ``self.lock``."""
        if self._override is False or not self._stack or self._stream is None:
            return
        now = time.monotonic()
        if self._active_entry_locked(now) is not None:
            self._render_locked(now, advance_frame=False, from_update=False)

    def _run_ticker(self, stop_event: threading.Event) -> None:
        while True:
            with self.lock:
                if stop_event.is_set() or self._stop_event is not stop_event:
                    return
                now = time.monotonic()
                if self._stack and self._active_entry_locked(now) is not None:
                    self._render_locked(now, advance_frame=True, from_update=False)
                wait_s = self._tick_s
            if stop_event.wait(wait_s):
                return

    def _render_locked(self, now: float, *, advance_frame: bool, from_update: bool = False) -> None:
        if self._override is False or not self._stack or self._stream is None:
            return
        entry = self._active_entry_locked(now)
        if entry is None:
            return
        frames = _UNICODE_FRAMES if _supports_unicode(self._stream) else _ASCII_FRAMES
        if advance_frame and self._visible:
            self._frame = (self._frame + 1) % len(frames)
        spinner = frames[self._frame % len(frames)]
        elapsed = _format_elapsed(max(0.0, now - entry.started))
        suffix = f"  [{elapsed}]"
        max_width = max(20, _terminal_columns(self._stream) - 1)
        prefix = f"{spinner} "
        budget = max_width - len(prefix) - len(suffix)
        msg = entry.message
        if budget <= 3:
            line = f"{prefix}{elapsed}"[:max_width]
        elif len(msg) > budget:
            line = f"{prefix}{msg[: budget - 3]}...{suffix}"
        else:
            line = f"{prefix}{msg}{suffix}"
        try:
            if _supports_ansi(self._stream):
                self._stream.write("\r" + line + "\x1b[K")
            else:
                pad = max(0, self._last_len - len(line))
                self._stream.write("\r" + line + (" " * pad))
            self._stream.flush()
        except (OSError, ValueError):
            return
        self._visible = True
        self._last_len = len(line)
        self._last_draw = now
        if from_update:
            self._last_update_draw = now


_CONTROLLER = _ProgressController()


class ProgressAwareHandler(logging.StreamHandler[TextIO]):
    """Stream handler that cleanly pauses and restores the live progress line on each record."""

    _prognos_managed: bool = False

    def emit(self, record: logging.LogRecord) -> None:
        with _CONTROLLER.lock:
            _CONTROLLER.clear_line_locked()
            try:
                super().emit(record)
            finally:
                _CONTROLLER.redraw_locked()


class ProgressScope:
    """Handle yielded by `progress_scope` for updating the live progress status."""

    __slots__ = ("_entry",)

    def __init__(self, entry: _ScopeEntry | None) -> None:
        self._entry = entry

    @property
    def active(self) -> bool:
        """Whether live terminal progress is active for this scope."""
        return self._entry is not None

    def update(self, text: str) -> None:
        """Update the displayed status text for the current scope."""
        _CONTROLLER.update(self._entry, text)


@contextmanager
def progress_scope(
    text: str,
    *,
    stream: TextIO | None = None,
    delay: float | None = None,
    tick_interval: float | None = None,
) -> Generator[ProgressScope, None, None]:
    """Display a live single-line progress indicator for the duration of a stage.

    No output is written if progress is disabled or if the stage finishes before ``delay``
    seconds. Nested calls share a single terminal line and restore the enclosing stage's
    status when the inner scope exits.
    """
    entry = _CONTROLLER.push(text, stream=stream, delay=delay, tick_interval=tick_interval)
    scope = ProgressScope(entry)
    try:
        yield scope
    finally:
        _CONTROLLER.pop(entry)


_SQL_OPTIMIZE_OVERRIDE: bool | None = None


def is_progress_enabled(stream: TextIO | None = None) -> bool:
    """Return whether live terminal progress is enabled for ``stream`` (default stderr)."""
    return _CONTROLLER.is_enabled(stream)


def is_sql_optimization_enabled() -> bool:
    """Return whether SQL/execution optimization is enabled via ``configure()`` or env."""
    with _CONTROLLER.lock:
        override = _SQL_OPTIMIZE_OVERRIDE
    if override is not None:
        return override
    env = os.environ.get("PROGNOS_SQLOPT")
    if env is not None and env.strip().lower() in _FALSY:
        return False
    return True


def _disable_logging() -> None:
    """Remove prognos-managed stream handlers and silence package console output."""
    pkg_logger = logging.getLogger(_LOGGER_NAME)
    for handler in list(pkg_logger.handlers):
        if getattr(handler, "_prognos_managed", False):
            pkg_logger.removeHandler(handler)
    pkg_logger.setLevel(logging.NOTSET)
    pkg_logger.propagate = True


def _enable_logging(
    level: int | str = "INFO",
    *,
    stream: TextIO | None = None,
    propagate: bool = False,
) -> logging.Logger:
    """Configure the ``"prognos"`` logger with a single progress-aware stream handler."""
    if not isinstance(propagate, bool):
        raise SpecError(
            message(
                "propagate must be a boolean.",
                "It controls whether prognos log records are also passed to the root logger.",
                "Pass propagate=False (default) or propagate=True.",
                propagate,
            )
        )
    parsed_level = _parse_level(level)
    target = stream if stream is not None else sys.stderr
    pkg_logger = logging.getLogger(_LOGGER_NAME)
    managed = [h for h in pkg_logger.handlers if getattr(h, "_prognos_managed", False)]
    if managed:
        handler = managed[0]
        if isinstance(handler, logging.StreamHandler):
            handler.setStream(target)
        for extra in managed[1:]:
            pkg_logger.removeHandler(extra)
    else:
        handler = ProgressAwareHandler(target)
        handler._prognos_managed = True
        handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
        )
        pkg_logger.addHandler(handler)
    handler.setLevel(parsed_level)
    pkg_logger.setLevel(parsed_level)
    pkg_logger.propagate = propagate
    return pkg_logger


def configure(
    *,
    log_level: int | str | None = None,
    progress: bool | str | None = None,
    optimize_sql: bool | str | None = None,
    stream: TextIO | None = None,
    propagate: bool | None = None,
) -> None:
    """Configure runtime logging, interactive progress, and SQL optimization for ``prognos``.

    Every argument defaults to ``None``, meaning "leave the current setting unchanged".

    Args:
        log_level: Structured console logging level strictly for the ``"prognos"`` logger
            (keeps third-party database drivers quiet). Pass ``"DEBUG"``, ``"INFO"``,
            ``"WARNING"``, ``"ERROR"``, ``"CRITICAL"``, a ``logging`` integer constant, or
            ``"OFF"`` to turn prognos console logging off. Can also be set via the
            ``PROGNOS_LOG`` environment variable before import.
        progress: Control interactive single-line terminal progress indicators on stderr.
            Pass ``True`` to always show progress, ``False`` to silence it, or ``"auto"``
            to restore automatic TTY / ``PROGNOS_PROGRESS`` detection.
        optimize_sql: Control the SQL/execution optimization layer for subsequent database
            connections. Pass ``True`` to enable, ``False`` to disable, or ``"auto"`` to
            restore default / ``PROGNOS_SQLOPT`` detection.
        stream: Output stream for log records when ``log_level`` is enabled. Defaults to
            ``sys.stderr``.
        propagate: Whether ``"prognos"`` log records also propagate to the root logger when
            ``log_level`` is set. Defaults to ``False`` to prevent duplicate lines.

    Raises:
        SpecError: If any argument has an invalid value.

    Example:
        >>> import prognos as pg
        >>> pg.configure(log_level="INFO", progress=True)  # doctest: +SKIP
        >>> pg.configure(log_level="OFF", progress="auto")
    """
    global _SQL_OPTIMIZE_OVERRIDE

    if progress is not None:
        if isinstance(progress, bool):
            progress_override: bool | None = progress
        elif progress == "auto":
            progress_override = None
        else:
            raise SpecError(
                message(
                    "progress must be True, False, or 'auto'.",
                    "Use a boolean to override terminal progress detection, or 'auto' to "
                    "restore automatic TTY detection.",
                    "Call pg.configure(progress=True), pg.configure(progress=False), or "
                    "pg.configure(progress='auto').",
                    progress,
                )
            )
    if optimize_sql is not None:
        if isinstance(optimize_sql, bool):
            sql_override: bool | None = optimize_sql
        elif optimize_sql == "auto":
            sql_override = None
        else:
            raise SpecError(
                message(
                    "optimize_sql must be True, False, or 'auto'.",
                    "Use a boolean to override SQL optimization, or 'auto' to restore default "
                    "PROGNOS_SQLOPT detection.",
                    "Call pg.configure(optimize_sql=True), pg.configure(optimize_sql=False), "
                    "or pg.configure(optimize_sql='auto').",
                    optimize_sql,
                )
            )
    if propagate is not None and not isinstance(propagate, bool):
        raise SpecError(
            message(
                "propagate must be a boolean.",
                "It controls whether prognos log records are also passed to the root logger.",
                "Pass propagate=False or propagate=True.",
                propagate,
            )
        )
    turn_off_logging = isinstance(log_level, str) and log_level.strip().upper() == "OFF"
    if log_level is not None and not turn_off_logging:
        _parse_level(log_level)

    # Apply all validated updates together so partial failures never leave mixed state.
    if progress is not None:
        _CONTROLLER.set_override(progress_override)
    if optimize_sql is not None:
        with _CONTROLLER.lock:
            _SQL_OPTIMIZE_OVERRIDE = sql_override
    if log_level is not None:
        if turn_off_logging:
            _disable_logging()
        else:
            _enable_logging(
                log_level,
                stream=stream,
                propagate=False if propagate is None else propagate,
            )


def write_stderr_line(text: str, *, stream: TextIO | None = None) -> None:
    """Write a line to stderr (or ``stream``) without corrupting an active progress line."""
    target = sys.stderr if stream is None else stream
    with _CONTROLLER.lock:
        _CONTROLLER.clear_line_locked()
        try:
            target.write(text if text.endswith("\n") else text + "\n")
            target.flush()
        except (OSError, ValueError):
            pass
        finally:
            _CONTROLLER.redraw_locked()


def warn(
    text: str,
    category: type[Warning] = UserWarning,
    *,
    stacklevel: int = 2,
) -> None:
    """Emit a Python warning without corrupting an active terminal progress line."""
    with _CONTROLLER.lock:
        _CONTROLLER.clear_line_locked()
        try:
            warnings.warn(text, category, stacklevel=stacklevel + 1)
        finally:
            _CONTROLLER.redraw_locked()


def _get_progress_override() -> bool | None:
    """Return the current explicit progress override (internal helper for CLI restoration)."""
    return _CONTROLLER.get_override()


def _resolve_env_log_level() -> int | None:
    """Parse ``PROGNOS_LOG`` into a logging level integer, or ``None`` if unset/disabled."""
    env_level = os.environ.get(ENV_LOG)
    if env_level is None:
        return None
    normalized = env_level.strip()
    if not normalized or normalized.lower() in _FALSY:
        return None
    key = normalized.upper()
    if key in _VALID_LEVELS:
        return _VALID_LEVELS[key]
    if normalized.lower() in _TRUTHY:
        return logging.INFO
    return None


def _configure_package_logging() -> None:
    """Attach a ``NullHandler`` on import and apply ``PROGNOS_LOG`` when set."""
    pkg_logger = logging.getLogger(_LOGGER_NAME)
    if not any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers):
        pkg_logger.addHandler(logging.NullHandler())
    env_level = os.environ.get(ENV_LOG)
    if env_level is not None:
        normalized = env_level.strip()
        if normalized and normalized.lower() not in _FALSY:
            key = normalized.upper()
            if key in _VALID_LEVELS:
                _enable_logging(_VALID_LEVELS[key])
            elif normalized.lower() in _TRUTHY:
                _enable_logging(logging.INFO)
            else:
                warnings.warn(
                    f"Unrecognized {ENV_LOG} value {env_level!r}; ignoring. "
                    "Expected one of DEBUG, INFO, WARNING, ERROR, CRITICAL, or OFF.",
                    stacklevel=2,
                )
