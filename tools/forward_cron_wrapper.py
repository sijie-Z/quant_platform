"""Cron wrapper for the daily ``tools/forward_update.py`` run.

The frozen forward experiment keeps its ledgers append-only and pins every
month-end target on first sight, so two concurrent ``forward_update`` runs
(or an intraday run that rewrites the panel while the market is open) can
corrupt the experiment. This wrapper adds three guards in front of the
command and then runs it unchanged:

1. ``QUANT_EXCHANGE_HOLIDAYS`` gate -- the env var feeds
   ``utils/exchange_calendar.py`` and can silently move execution dates.
   If it is set and non-empty the wrapper refuses to run (use
   ``--allow-env-holidays`` to override deliberately).
2. Time gate -- on an exchange trading day, refuses to run before 15:05
   Beijing time (UTC+8, independent of the machine timezone). Use
   ``--allow-intraday`` to override deliberately.
3. Cross-process mutex -- an OS byte-range lock (``msvcrt.locking`` on
   Windows, ``fcntl.flock`` fallback elsewhere) on a lock file. The kernel
   releases the lock automatically if the holder crashes, so there are no
   stale PID lockfiles to clean up. A second caller fails immediately with
   exit code 3 and the message "another forward_update is running".

Usage::

    python tools/forward_cron_wrapper.py
    python tools/forward_cron_wrapper.py -- python tools/forward_update.py --skip-refetch
    python tools/forward_cron_wrapper.py --allow-intraday -- python tools/forward_update.py

When no command is given after ``--``, the wrapper runs the default
``<python> tools/forward_update.py``.

Exit codes:
    0        wrapped command succeeded (or --help)
    2        usage error / command could not be started / calendar failure
    3        another forward_update is running (lock held)
    4        refused: trading day before 15:05 Beijing time
    5        refused: QUANT_EXCHANGE_HOLIDAYS is set
    other    the wrapped command's own exit code (passed through)
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = ROOT / ".scratch" / "orchestrate" / "forward_update.lock"
DEFAULT_FORWARD_UPDATE = ROOT / "tools" / "forward_update.py"
BEIJING = dt.timezone(dt.timedelta(hours=8), name="Asia/Shanghai")
GATE_TIME = dt.time(15, 5)
ENV_HOLIDAY_KEY = "QUANT_EXCHANGE_HOLIDAYS"
META_BYTES = 1024

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_LOCKED = 3
EXIT_TOO_EARLY = 4
EXIT_ENV_HOLIDAYS = 5


class LockHeldError(RuntimeError):
    """Another process (or another call in this process) holds the lock."""


# In-process registry: guarantees deterministic same-process exclusion even
# on platforms whose OS lock primitive is per-process rather than per-handle.
_PROCESS_LOCKS: set[str] = set()
_PROCESS_LOCKS_GUARD = threading.Lock()


def _lock_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def read_lock_meta(lock_path: Path | str) -> dict[str, Any]:
    """Return the holder metadata stored in the lock file, or ``{}``."""
    path = Path(lock_path)
    try:
        with open(path, "rb") as handle:
            handle.seek(1)
            raw = handle.read(META_BYTES)
    except OSError:
        return {}
    text = raw.decode("utf-8", "replace").strip()
    end = text.rfind("}")
    if end != -1:
        text = text[: end + 1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _held_message(path: Path) -> str:
    meta = read_lock_meta(path)
    if meta:
        return (
            f"another forward_update is running (lock {path}, "
            f"pid={meta.get('pid', '?')}, started_at={meta.get('started_at', '?')})"
        )
    return f"another forward_update is running (lock {path})"


def _os_lock(handle: Any, path: Path) -> None:
    try:
        import msvcrt
    except ImportError:
        import fcntl

        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined]
        except OSError as exc:
            raise LockHeldError(_held_message(path)) from exc
        return

    # Use the file size rather than reading byte 0: on Windows a byte-range
    # lock held by another process blocks reads of the locked byte too.
    if os.fstat(handle.fileno()).st_size == 0:
        handle.seek(0)
        handle.write(b"\n")
        handle.flush()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise LockHeldError(_held_message(path)) from exc


def _os_unlock(handle: Any) -> None:
    try:
        import msvcrt
    except ImportError:
        import fcntl

        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
        except OSError:
            pass
        return

    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


class ForwardLock:
    """Held cross-process lock. Release with :meth:`release` or ``with``."""

    def __init__(self, path: Path, key: str, handle: Any) -> None:
        self.path = path
        self._key = key
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            _os_unlock(handle)
        finally:
            try:
                handle.close()
            finally:
                with _PROCESS_LOCKS_GUARD:
                    _PROCESS_LOCKS.discard(self._key)

    def __enter__(self) -> ForwardLock:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def __del__(self) -> None:  # pragma: no cover - defensive cleanup only
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


def _encode_meta(meta: Mapping[str, Any]) -> bytes:
    record: dict[str, Any] = dict(meta)
    command = record.get("command")
    if isinstance(command, (list, tuple)):
        parts = [str(part) for part in command]
        if sum(len(part) for part in parts) > 400:
            parts = parts[:2] + ["..."]
        record["command"] = parts
    raw = json.dumps(record, ensure_ascii=False, default=str).encode("utf-8")
    return raw[: META_BYTES - 1]


def acquire_lock(
    lock_path: Path | str,
    meta: Mapping[str, Any] | None = None,
) -> ForwardLock:
    """Try to take the non-blocking cross-process lock at ``lock_path``.

    Raises :class:`LockHeldError` immediately if another call or process
    already holds it. The lock file itself is never deleted.
    """
    path = Path(os.path.abspath(Path(lock_path)))
    key = _lock_key(path)
    with _PROCESS_LOCKS_GUARD:
        if key in _PROCESS_LOCKS:
            raise LockHeldError(
                f"another forward_update is running "
                f"(lock {path} is already held by this process)"
            )
        _PROCESS_LOCKS.add(key)

    handle = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # O_RDWR|O_CREAT (not "a+b", whose O_APPEND would force metadata
        # writes to the end of the file instead of offset 1).
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        fd = os.open(str(path), flags, 0o644)
        handle = os.fdopen(fd, "r+b")
        _os_lock(handle, path)
    except BaseException:
        if handle is not None:
            handle.close()
        with _PROCESS_LOCKS_GUARD:
            _PROCESS_LOCKS.discard(key)
        raise

    lock = ForwardLock(path, key, handle)
    try:
        record: dict[str, Any] = dict(meta or {})
        record.setdefault("pid", os.getpid())
        record.setdefault("acquired_at", dt.datetime.now(BEIJING).isoformat(timespec="seconds"))
        handle.seek(1)
        handle.write(_encode_meta(record).ljust(META_BYTES, b" "))
        handle.flush()
        try:
            handle.truncate(1 + META_BYTES)
        except OSError:
            pass
    except BaseException:
        lock.release()
        raise
    return lock


def beijing_now(now: dt.datetime | None = None) -> dt.datetime:
    """Current time in Beijing (UTC+8). Naive datetimes are assumed Beijing."""
    if now is None:
        return dt.datetime.now(BEIJING)
    if now.tzinfo is None:
        return now.replace(tzinfo=BEIJING)
    return now.astimezone(BEIJING)


def load_is_trading_day(root: Path = ROOT) -> Callable[[dt.date], bool]:
    """Load ``is_trading_day`` from this repository's exchange calendar."""
    calendar = Path(root) / "utils" / "exchange_calendar.py"
    spec = importlib.util.spec_from_file_location("_forward_cron_exchange_calendar", calendar)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load exchange calendar from {calendar}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.is_trading_day


def time_gate_reason(
    now: dt.datetime | None = None,
    is_trading_day: Callable[[dt.date], bool] | None = None,
    root: Path = ROOT,
) -> str | None:
    """Return a refusal reason if ``now`` is before 15:05 on a trading day."""
    moment = beijing_now(now)
    if is_trading_day is None:
        is_trading_day = load_is_trading_day(root)
    if not is_trading_day(moment.date()):
        return None
    if moment.time() < GATE_TIME:
        return (
            f"refusing to run forward_update on trading day {moment:%Y-%m-%d} at "
            f"{moment:%H:%M:%S} Beijing time, before {GATE_TIME:%H:%M}; an intraday "
            "run can corrupt the append-only ledger. Re-run after 15:05 or pass "
            "--allow-intraday"
        )
    return None


def env_holiday_items(env: Mapping[str, str] | None = None) -> list[str]:
    source = os.environ if env is None else env
    raw = source.get(ENV_HOLIDAY_KEY, "") or ""
    return [item.strip() for item in raw.split(",") if item.strip()]


def env_holiday_reason(env: Mapping[str, str] | None = None) -> str | None:
    items = env_holiday_items(env)
    if not items:
        return None
    return (
        f"refusing to run forward_update: {ENV_HOLIDAY_KEY} is set "
        f"({','.join(items)}); it alters the exchange calendar and can shift the "
        "execution dates of the frozen experiment. Unset it, or pass "
        "--allow-env-holidays if the override is intentional"
    )


def default_command() -> list[str]:
    return [sys.executable, str(DEFAULT_FORWARD_UPDATE)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forward_cron_wrapper.py",
        description=(
            "Mutual-exclusion and safety-gate wrapper for the daily "
            "tools/forward_update.py run."
        ),
        epilog=(
            "Exit codes: 0 ok, 2 usage/start failure, 3 lock held by another "
            "forward_update, 4 trading day before 15:05 Beijing time, "
            "5 QUANT_EXCHANGE_HOLIDAYS is set; any other code is the wrapped "
            "command's own exit code."
        ),
    )
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help=f"lock file path (default: {DEFAULT_LOCK})",
    )
    parser.add_argument(
        "--allow-intraday",
        action="store_true",
        help="allow running before 15:05 Beijing time on a trading day",
    )
    parser.add_argument(
        "--allow-env-holidays",
        action="store_true",
        help=f"allow running even when {ENV_HOLIDAY_KEY} is set",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help=(
            "command to run after `--` (default: "
            "[python, tools/forward_update.py])"
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    now: dt.datetime | None = None,
    env: Mapping[str, str] | None = None,
    is_trading_day: Callable[[dt.date], bool] | None = None,
    lock_path: Path | str | None = None,
    runner: Callable[..., Any] | None = None,
) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))

    command = [str(part) for part in args.command]
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        command = default_command()

    environment = os.environ if env is None else env
    holiday_items = env_holiday_items(environment)
    if holiday_items:
        reason = env_holiday_reason(environment)
        if not args.allow_env_holidays:
            print(f"REFUSED: {reason}", file=sys.stderr, flush=True)
            return EXIT_ENV_HOLIDAYS
        print(
            f"WARNING: {ENV_HOLIDAY_KEY}={','.join(holiday_items)} is set; "
            "continuing because --allow-env-holidays was passed",
            file=sys.stderr,
            flush=True,
        )

    try:
        gate_reason = time_gate_reason(now, is_trading_day)
    except Exception as exc:  # noqa: BLE001 - fail closed if calendar unavailable
        print(
            f"REFUSED: cannot evaluate the trading-day gate "
            f"({type(exc).__name__}: {exc})",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_USAGE
    if gate_reason:
        if not args.allow_intraday:
            print(f"REFUSED: {gate_reason}", file=sys.stderr, flush=True)
            return EXIT_TOO_EARLY
        print(
            "WARNING: running before 15:05 Beijing time on a trading day; "
            "continuing because --allow-intraday was passed",
            file=sys.stderr,
            flush=True,
        )

    resolved_lock = Path(lock_path) if lock_path is not None else (
        args.lock_file if args.lock_file is not None else DEFAULT_LOCK
    )
    try:
        lock = acquire_lock(
            resolved_lock,
            meta={
                "pid": os.getpid(),
                "command": command,
                "allow_intraday": bool(args.allow_intraday),
            },
        )
    except LockHeldError as exc:
        print(f"LOCKED: {exc}", file=sys.stderr, flush=True)
        return EXIT_LOCKED

    execute = subprocess.run if runner is None else runner
    try:
        try:
            completed = execute(command, cwd=str(ROOT), check=False)
        except OSError as exc:
            print(
                f"ERROR: could not start command {command!r}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_USAGE
        return int(completed.returncode)
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
