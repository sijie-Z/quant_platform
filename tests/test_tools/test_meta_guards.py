"""Tests for the operational guards ``forward_cron_wrapper.py`` and ``meta_freeze_guard.py``.

Everything runs against temporary directories and injected clocks/calendars;
nothing touches the real ``.scratch`` state or the real clock.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WRAPPER_PATH = REPO_ROOT / "tools" / "forward_cron_wrapper.py"
META_GUARD_PATH = REPO_ROOT / "tools" / "meta_freeze_guard.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def wrapper():
    return _load_module("forward_cron_wrapper_test", WRAPPER_PATH)


@pytest.fixture()
def meta_guard():
    return _load_module("meta_freeze_guard_test", META_GUARD_PATH)


# ---------------------------------------------------------------------------
# forward_cron_wrapper.py
# ---------------------------------------------------------------------------

TRADING_DAY = dt.date(2026, 12, 24)  # Thursday, not a holiday


class RecordingRunner:
    def __init__(self, returncode: int = 0, error: Exception | None = None) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.returncode = returncode
        self.error = error

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), dict(kwargs)))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(returncode=self.returncode)


def _beijing(hour: int, minute: int, second: int = 0, day: int = 24) -> dt.datetime:
    return dt.datetime(2026, 12, day, hour, minute, second)


def _run_wrapper(wrapper, tmp_path, argv, *, now, runner, env=None, is_trading=None):
    return wrapper.main(
        argv,
        now=now,
        env={} if env is None else env,
        is_trading_day=(lambda _day: True) if is_trading is None else is_trading,
        lock_path=tmp_path / "forward_update.lock",
        runner=runner,
    )


def test_lock_conflict_same_process(wrapper, tmp_path):
    lock_path = tmp_path / "forward.lock"
    first = wrapper.acquire_lock(lock_path, meta={"pid": 111, "command": ["x"]})
    try:
        with pytest.raises(wrapper.LockHeldError, match="another forward_update is running"):
            wrapper.acquire_lock(lock_path)
        meta = wrapper.read_lock_meta(lock_path)
        assert meta["pid"] == 111
        assert meta["command"] == ["x"]
    finally:
        first.release()
    # The lock file is kept (never deleted) but can be re-acquired.
    assert lock_path.exists()
    second = wrapper.acquire_lock(lock_path)
    second.release()


CHILD_HOLDER = """
import importlib.util, pathlib, sys, time

wrapper_path, lock_path, ready_path, release_path = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("fcw_child", wrapper_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
lock = module.acquire_lock(pathlib.Path(lock_path), meta={"pid": 4242, "command": ["child"]})
pathlib.Path(ready_path).write_text("locked", encoding="utf-8")
deadline = time.monotonic() + 30
while time.monotonic() < deadline and not pathlib.Path(release_path).exists():
    time.sleep(0.02)
lock.release()
"""


def test_lock_conflict_across_processes(wrapper, tmp_path):
    script = tmp_path / "holder.py"
    script.write_text(CHILD_HOLDER, encoding="utf-8")
    lock_path = tmp_path / "forward.lock"
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(WRAPPER_PATH), str(lock_path),
         str(ready), str(release)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready.exists():
            pytest.fail(f"holder process failed to take the lock (rc={proc.poll()})")
        with pytest.raises(wrapper.LockHeldError) as info:
            wrapper.acquire_lock(lock_path)
        assert "another forward_update is running" in str(info.value)
        assert "4242" in str(info.value)  # holder metadata is reported
    finally:
        release.write_text("go", encoding="utf-8")
        try:
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
    assert proc.returncode == 0
    wrapper.acquire_lock(lock_path).release()


def test_main_refuses_when_lock_already_held(wrapper, tmp_path, capsys):
    lock_path = tmp_path / "forward_update.lock"
    held = wrapper.acquire_lock(lock_path, meta={"pid": 999})
    runner = RecordingRunner()
    try:
        rc = _run_wrapper(
            wrapper, tmp_path, ["--allow-intraday", "--", sys.executable, "-c", "pass"],
            now=_beijing(16, 0), runner=runner,
        )
    finally:
        held.release()
    assert rc == wrapper.EXIT_LOCKED
    assert runner.calls == []
    err = capsys.readouterr().err
    assert "another forward_update is running" in err
    assert "LOCKED" in err


def test_intraday_refused_on_trading_day_before_1505(wrapper, tmp_path, capsys):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--", sys.executable, "-c", "pass"],
        now=_beijing(14, 59, 59), runner=runner,
    )
    assert rc == wrapper.EXIT_TOO_EARLY
    assert runner.calls == []
    err = capsys.readouterr().err
    assert "REFUSED" in err
    assert "15:05" in err
    assert "--allow-intraday" in err


@pytest.mark.parametrize("moment", [
    _beijing(15, 5, 0),      # exactly 15:05 is allowed
    _beijing(15, 5, 1),
    _beijing(16, 0),
])
def test_after_1505_allowed(wrapper, tmp_path, moment):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"], now=moment, runner=runner,
    )
    assert rc == wrapper.EXIT_OK
    assert runner.calls[0][0] == ["cmd"]
    # Lock released after the run.
    wrapper.acquire_lock(tmp_path / "forward_update.lock").release()


def test_non_trading_day_allowed_before_1505(wrapper, tmp_path):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"],
        now=_beijing(10, 0), runner=runner, is_trading=lambda _day: False,
    )
    assert rc == wrapper.EXIT_OK
    assert len(runner.calls) == 1


def test_allow_intraday_override(wrapper, tmp_path, capsys):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--allow-intraday", "--", "cmd"],
        now=_beijing(10, 0), runner=runner,
    )
    assert rc == wrapper.EXIT_OK
    assert len(runner.calls) == 1
    assert "--allow-intraday" in capsys.readouterr().err


def test_naive_time_is_beijing_time(wrapper, tmp_path):
    runner = RecordingRunner()
    assert _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"],
        now=dt.datetime(2026, 12, 24, 14, 0), runner=runner,
    ) == wrapper.EXIT_TOO_EARLY
    assert runner.calls == []
    assert _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"],
        now=dt.datetime(2026, 12, 24, 15, 5), runner=runner,
    ) == wrapper.EXIT_OK
    assert len(runner.calls) == 1


def test_utc_time_converted_to_beijing(wrapper, tmp_path):
    runner = RecordingRunner()
    # 07:00 UTC == 15:00 Beijing -> refused; 07:05 UTC == 15:05 -> allowed.
    assert _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"],
        now=dt.datetime(2026, 12, 24, 7, 0, tzinfo=dt.UTC), runner=runner,
    ) == wrapper.EXIT_TOO_EARLY
    assert runner.calls == []
    assert _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"],
        now=dt.datetime(2026, 12, 24, 7, 5, tzinfo=dt.UTC), runner=runner,
    ) == wrapper.EXIT_OK
    assert len(runner.calls) == 1


def test_env_holidays_blocks_by_default(wrapper, tmp_path, capsys):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--allow-intraday", "--", "cmd"],
        now=_beijing(16, 0), runner=runner,
        env={"QUANT_EXCHANGE_HOLIDAYS": "2026-12-24"},
    )
    assert rc == wrapper.EXIT_ENV_HOLIDAYS
    assert runner.calls == []
    err = capsys.readouterr().err
    assert "QUANT_EXCHANGE_HOLIDAYS" in err
    assert "2026-12-24" in err


@pytest.mark.parametrize("value", ["", "   ", " , , "])
def test_env_holidays_empty_value_allowed(wrapper, tmp_path, value):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--", "cmd"],
        now=_beijing(16, 0), runner=runner,
        env={"QUANT_EXCHANGE_HOLIDAYS": value},
    )
    assert rc == wrapper.EXIT_OK
    assert len(runner.calls) == 1


def test_env_holidays_explicit_override(wrapper, tmp_path, capsys):
    runner = RecordingRunner()
    rc = _run_wrapper(
        wrapper, tmp_path, ["--allow-env-holidays", "--", "cmd"],
        now=_beijing(16, 0), runner=runner,
        env={"QUANT_EXCHANGE_HOLIDAYS": "2026-12-24"},
    )
    assert rc == wrapper.EXIT_OK
    assert len(runner.calls) == 1
    err = capsys.readouterr().err
    assert "WARNING" in err and "QUANT_EXCHANGE_HOLIDAYS" in err


def test_child_exit_code_passthrough_and_lock_release(wrapper, tmp_path):
    runner = RecordingRunner(returncode=7)
    rc = _run_wrapper(
        wrapper, tmp_path, ["--", "mycmd", "--flag"],
        now=_beijing(16, 0), runner=runner,
    )
    assert rc == 7
    assert runner.calls[0][0] == ["mycmd", "--flag"]
    wrapper.acquire_lock(tmp_path / "forward_update.lock").release()


def test_default_command_is_forward_update(wrapper, tmp_path):
    runner = RecordingRunner()
    rc = _run_wrapper(wrapper, tmp_path, [], now=_beijing(16, 0), runner=runner)
    assert rc == wrapper.EXIT_OK
    assert runner.calls[0][0] == wrapper.default_command()
    assert runner.calls[0][0] == [
        sys.executable, str(REPO_ROOT / "tools" / "forward_update.py"),
    ]


def test_unstartable_command_returns_usage_and_releases_lock(wrapper, tmp_path, capsys):
    runner = RecordingRunner(error=FileNotFoundError("no such binary"))
    rc = _run_wrapper(
        wrapper, tmp_path, ["--", "does-not-exist"],
        now=_beijing(16, 0), runner=runner,
    )
    assert rc == wrapper.EXIT_USAGE
    assert "could not start command" in capsys.readouterr().err
    wrapper.acquire_lock(tmp_path / "forward_update.lock").release()


def test_repo_exchange_calendar_loads_from_worktree(wrapper):
    is_trading_day = wrapper.load_is_trading_day(REPO_ROOT)
    assert is_trading_day(TRADING_DAY) is True
    assert is_trading_day(dt.date(2026, 10, 1)) is False  # National Day
    assert is_trading_day(dt.date(2026, 12, 26)) is False  # Saturday


# ---------------------------------------------------------------------------
# meta_freeze_guard.py
# ---------------------------------------------------------------------------

FROZEN_FAKE = {"alpha.py": "0f0f0f0f0f0f0f0f", "beta.py": "1e1e1e1e1e1e1e1e"}


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_root(
    tmp_path: Path,
    *,
    frozen: dict[str, str] | None = None,
    manifest_hashes: list[str] | None = None,
    state=None,
    mirror=None,
    targets: dict[str, str] | None = None,
) -> Path:
    frozen = FROZEN_FAKE if frozen is None else frozen
    root = tmp_path / "repo"
    _write(root / "tools" / "freeze_guard.py", "FROZEN = " + repr(frozen) + "\n")
    _write(
        root / "packages" / "quant_core" / "src" / "quant_core" / "market_impact.py",
        "market impact module\n",
    )
    hashes = list(frozen.values()) if manifest_hashes is None else manifest_hashes
    _write(
        root / "docs" / "research" / "FREEZE_MANIFEST_2026-10-25.md",
        "# manifest\n" + "\n".join(f"| `x` | `{value}` |" for value in hashes) + "\n",
    )
    targets_base = root / "docs" / "research" / "paper_track" / "forward_targets"
    targets_base.mkdir(parents=True, exist_ok=True)
    for relative, content in (targets or {}).items():
        _write(targets_base / relative, content)
    state_path = root / ".scratch" / "orchestrate" / "freeze_guard_state.json"
    if state is not None:
        _write(state_path, state if isinstance(state, str) else json.dumps(state))
    mirror_path = root / "docs" / "research" / "FREEZE_GUARD_STATE_MIRROR.json"
    if mirror is not None:
        _write(mirror_path, mirror if isinstance(mirror, str) else json.dumps(mirror))
    return root


def _pin_expected(meta_guard, monkeypatch, root: Path) -> None:
    monkeypatch.setattr(
        meta_guard, "EXPECTED_FREEZE_GUARD_HASH",
        meta_guard.digest(root / meta_guard.FREEZE_GUARD_RELPATH),
    )
    monkeypatch.setattr(
        meta_guard, "EXPECTED_MARKET_IMPACT_HASH",
        meta_guard.digest(root / meta_guard.MARKET_IMPACT_RELPATH),
    )


def _clean_targets() -> dict[str, str]:
    return {
        "turnover/target_2026-10-23.json": "{}",
        "turnover/target_2026-10-23.csv": "code,weight\n",
        "turnover/superseded/target_2026-10-23_v1.json": "{}",
        "turnover/superseded/target_2026-10-23_v2_incomplete.csv": "x\n",
        "ep_turnover/target_2026-10-23.json": "{}",
        "ep_turnover/target_2026-10-23.csv": "code,weight\n",
    }


STATE_OK = {"targets": {"docs/research/paper_track/forward_targets/turnover/target_2026-10-23.json": "abcd"},
            "docs/research/paper_track/forward_2026/nav.csv": {"lines": 3, "head_hash": "ff"}}


def test_meta_guard_clean_root_passes(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=STATE_OK, mirror=STATE_OK, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[PROBLEM]" not in out
    assert "state mirror matches state" in out
    assert "forward_targets clean" in out
    assert "manifest lists all 2 FROZEN hashes" in out
    assert "RESULT: OK" in out
    # Archived non-target files are scanned and listed as notes, not problems.
    assert "[NOTE]" in out
    assert "target_2026-10-23_v2_incomplete.csv" in out


def test_manifest_missing_hash_is_warning_not_failure(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(
        tmp_path,
        frozen={"alpha.py": "aaaaaaaaaaaaaaaa", "beta.py": "bbbbbbbbbbbbbbbb"},
        manifest_hashes=["aaaaaaaaaaaaaaaa"],  # beta missing
        state=STATE_OK, mirror=STATE_OK, targets=_clean_targets(),
    )
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[PROBLEM]" not in out
    assert "lacks hashes for 1/2 FROZEN entries" in out
    assert "beta.py (bbbbbbbbbbbbbbbb)" in out


def test_manifest_missing_file_is_problem(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=STATE_OK, mirror=STATE_OK, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    (root / meta_guard.MANIFEST_RELPATH).unlink()
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[PROBLEM]" in out and "manifest missing" in out


def test_pinned_hash_drift_fails(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=STATE_OK, mirror=STATE_OK, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    guard = root / meta_guard.FREEZE_GUARD_RELPATH
    guard.write_text(guard.read_text(encoding="utf-8") + "# tampered\n", encoding="utf-8")
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "pinned hash drift: tools/freeze_guard.py" in out


def test_market_impact_hash_drift_fails(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=STATE_OK, mirror=STATE_OK, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    market = root / meta_guard.MARKET_IMPACT_RELPATH
    market.write_text("changed\n", encoding="utf-8")
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "pinned hash drift: packages/quant_core/src/quant_core/market_impact.py" in out


def test_bad_state_json_is_reported_not_raised(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(
        tmp_path, state="{not valid json", mirror=STATE_OK, targets=_clean_targets(),
    )
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[PROBLEM]" in out
    assert "freeze_guard state" in out and "invalid JSON" in out
    assert "Traceback" not in out

    problems, _warnings, _oks = meta_guard.check_mirror(
        root / meta_guard.STATE_RELPATH, root / meta_guard.MIRROR_RELPATH,
    )
    assert any("state" in problem and "invalid JSON" in problem for problem in problems)


def test_bad_mirror_json_is_reported_not_raised(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(
        tmp_path, state=STATE_OK, mirror="[broken", targets=_clean_targets(),
    )
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[PROBLEM]" in out
    assert "state mirror" in out and "invalid JSON" in out
    assert "Traceback" not in out


def test_missing_state_with_mirror_present_alarms(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(
        tmp_path, state=None, mirror=STATE_OK, targets=_clean_targets(),
    )
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[PROBLEM]" in out
    assert "state is missing but a mirror exists" in out
    assert "restore the state from the mirror" in out


def test_state_mirror_mismatch_fails(meta_guard, tmp_path, monkeypatch, capsys):
    other = {"targets": {"t": "zzzz"}, "docs/research/paper_track/forward_2026/nav.csv": {"lines": 9}}
    root = _make_root(tmp_path, state=STATE_OK, mirror=other, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "differs from mirror" in out
    assert "targets" in out


def test_state_and_mirror_both_missing_is_warning(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=None, mirror=None, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[PROBLEM]" not in out
    assert "both absent" in out
    assert "RESULT: OK" in out


def test_update_mirror_copies_state_and_then_passes(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=STATE_OK, mirror=None, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    capsys.readouterr()
    rc = meta_guard.main(["--root", str(root), "--update-mirror"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "mirror updated" in out
    assert "state mirror matches state" in out
    mirror = root / meta_guard.MIRROR_RELPATH
    assert mirror.is_file()
    assert json.loads(mirror.read_text(encoding="utf-8")) == STATE_OK
    assert not mirror.with_name(mirror.name + ".tmp").exists()

    # Running again without --update-mirror still passes.
    rc = meta_guard.main(["--root", str(root)])
    assert rc == 0


def test_update_mirror_refuses_missing_state(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state=None, mirror=None, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root), "--update-mirror"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "cannot update mirror: state file missing" in out
    assert not (root / meta_guard.MIRROR_RELPATH).exists()


def test_update_mirror_refuses_bad_state_and_keeps_old_mirror(meta_guard, tmp_path, monkeypatch, capsys):
    root = _make_root(tmp_path, state="{bad", mirror=STATE_OK, targets=_clean_targets())
    _pin_expected(meta_guard, monkeypatch, root)
    rc = meta_guard.main(["--root", str(root), "--update-mirror"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "cannot update mirror" in out and "invalid JSON" in out
    mirror = root / meta_guard.MIRROR_RELPATH
    assert json.loads(mirror.read_text(encoding="utf-8")) == STATE_OK


def test_scan_flags_stray_json_and_subdirectory_files(meta_guard, tmp_path):
    base = tmp_path / "forward_targets"
    files = {
        "turnover/target_2026-10-23.json": "{}",
        "turnover/target_2026-10-23.csv": "code,weight\n",
        "turnover/stray.json": "{}",
        "turnover/notes.txt": "hello",
        "turnover/superseded/target_2026-10-23_v1.csv": "x\n",
        "ep_turnover/target_2026-10-23.csv": "orphan\n",
        "ep_turnover/other/extra.json": "{}",
    }
    for relative, content in files.items():
        _write(base / relative, content)
    problems, notes, stats = meta_guard.scan_forward_targets(base)
    assert stats["dirs"] == 2
    assert stats["targets"] == 1
    assert stats["companions"] == 1
    assert all(isinstance(item, str) for item in problems)
    assert any("stray.json" in p and "paper_track loads every *.json" in p for p in problems)
    assert any("notes.txt" in p and "unexpected file" in p for p in problems)
    assert any(
        "ep_turnover/target_2026-10-23.csv" in p and "no matching target JSON" in p
        for p in problems
    )
    assert any("unexpected subdirectory" in p and "ep_turnover/other" in p for p in problems)
    assert any(
        "non-target file in subdirectory" in p and "ep_turnover/other/extra.json" in p
        for p in problems
    )
    # Archived non-target files under superseded/ are reported as notes only.
    assert any("superseded" in n and "v1.csv" in n for n in notes)
    assert not any("v1.csv" in p for p in problems)


def test_scan_clean_targets_has_no_problems(meta_guard, tmp_path):
    base = tmp_path / "forward_targets"
    for relative, content in _clean_targets().items():
        _write(base / relative, content)
    problems, notes, stats = meta_guard.scan_forward_targets(base)
    assert problems == []
    assert stats == {"dirs": 2, "targets": 2, "companions": 2, "archived_extra": 1}
    assert any("v2_incomplete.csv" in note for note in notes)


def test_scan_missing_base_is_problem(meta_guard, tmp_path):
    problems, _notes, _stats = meta_guard.scan_forward_targets(tmp_path / "absent")
    assert len(problems) == 1 and "missing" in problems[0]
