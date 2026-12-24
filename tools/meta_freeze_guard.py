"""Read-only meta-guard for the frozen forward experiment.

``tools/freeze_guard.py`` protects the frozen artifacts, but nothing guards
the guard itself or its baseline state. This script only reads (except for
the explicit ``--update-mirror`` action) and checks:

1. ``tools/freeze_guard.py`` matches its pinned sha256[:16] (LF-normalized,
   the same digest convention as ``freeze_guard.digest``).
2. ``packages/quant_core/src/quant_core/market_impact.py`` matches its pinned
   sha256[:16].
3. Every hash in ``freeze_guard.FROZEN`` appears in
   ``docs/research/FREEZE_MANIFEST_2026-10-25.md``. Missing hashes are
   reported as warnings, not failures (the manifest currently lags behind
   the FROZEN list).
4. ``docs/research/paper_track/forward_targets/*/`` contains no unexpected
   files, including inside subdirectories. ``paper_track`` loads *every*
   ``*.json`` directly inside a target directory, so a stray top-level JSON
   is a hard problem; ``target_*.csv`` companions and files archived under
   ``superseded/`` are expected and only listed as notes.
5. ``.scratch/orchestrate/freeze_guard_state.json`` is mirrored outside
   ``.scratch`` at ``docs/research/FREEZE_GUARD_STATE_MIRROR.json``.
   - state present and equal to mirror -> OK
   - state differs from mirror -> PROBLEM
   - state missing while mirror exists -> PROBLEM (restore state from the
     mirror before running freeze_guard, or it would silently rebaseline
     the append-only ledger/target pins)
   - state present, mirror missing -> WARN (run ``--update-mirror``)
   - both missing -> WARN (fresh checkout / worktree; nothing to compare)
   Invalid JSON in either file is reported as a problem, never as an
   uncaught exception.

Exit status: 0 when there are no problems, 1 otherwise. ``--root PATH``
rebases all paths (used by tests); ``--update-mirror`` copies the current
state file to the mirror atomically and then runs the checks.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FREEZE_GUARD_HASH = "92fa72d802be2059"
EXPECTED_MARKET_IMPACT_HASH = "fa870d6108278d1a"
FREEZE_GUARD_RELPATH = "tools/freeze_guard.py"
MARKET_IMPACT_RELPATH = "packages/quant_core/src/quant_core/market_impact.py"
MANIFEST_RELPATH = "docs/research/FREEZE_MANIFEST_2026-10-25.md"
TARGETS_RELPATH = "docs/research/paper_track/forward_targets"
STATE_RELPATH = ".scratch/orchestrate/freeze_guard_state.json"
MIRROR_RELPATH = "docs/research/FREEZE_GUARD_STATE_MIRROR.json"

_MISSING = object()


def digest(path: Path) -> str:
    """sha256[:16] with CRLF->LF normalization for text files (freeze_guard.digest)."""
    data = Path(path).read_bytes()
    if Path(path).suffix != ".parquet":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:16]


def load_frozen(guard_path: Path) -> tuple[dict[str, str] | None, str | None]:
    """Import the FROZEN mapping from ``freeze_guard.py`` without side effects."""
    if not guard_path.is_file():
        return None, f"file missing: {guard_path}"
    try:
        spec = importlib.util.spec_from_file_location("_meta_guard_freeze_guard", guard_path)
        if spec is None or spec.loader is None:
            return None, f"cannot create import spec for {guard_path}"
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - tampered/unparseable guard is a finding
        return None, f"{type(exc).__name__}: {exc}"
    frozen = getattr(module, "FROZEN", None)
    if not isinstance(frozen, dict) or not frozen:
        return None, "no non-empty FROZEN mapping"
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in frozen.items()):
        return None, "FROZEN must map file paths to hash strings"
    return dict(frozen), None


def check_manifest(
    manifest_path: Path,
    frozen: Mapping[str, str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (problems, missing) for FROZEN hashes absent from the manifest text."""
    if not manifest_path.is_file():
        return [f"freeze manifest missing: {manifest_path}"], []
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [
            f"freeze manifest unreadable: {manifest_path} "
            f"({type(exc).__name__}: {exc})"
        ], []
    missing = [
        (relative, expected)
        for relative, expected in frozen.items()
        if expected not in text
    ]
    return [], missing


def _is_target_json(name: str) -> bool:
    return fnmatch.fnmatchcase(name, "target_*.json")


def scan_forward_targets(base: Path) -> tuple[list[str], list[str], dict[str, int]]:
    """Scan ``forward_targets/*/`` (recursively) for unexpected files.

    Returns ``(problems, notes, stats)``. ``paper_track.target_paths_from_dir``
    loads every top-level ``*.json`` in a strategy's target directory, so any
    top-level JSON that is not ``target_*.json`` is a hard problem. Companion
    ``target_*.csv`` files and archived files under ``superseded/`` are
    expected; non-target files in archives are listed as notes.
    """
    problems: list[str] = []
    notes: list[str] = []
    stats = {"dirs": 0, "targets": 0, "companions": 0, "archived_extra": 0}
    if not base.is_dir():
        return [f"forward_targets directory missing: {base}"], notes, stats

    for strategy_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        stats["dirs"] += 1
        entries = sorted(strategy_dir.iterdir())
        target_json_names = {
            entry.name
            for entry in entries
            if entry.is_file() and _is_target_json(entry.name)
        }
        for entry in entries:
            rel = entry.relative_to(base).as_posix()
            if entry.is_dir():
                files = sorted(path for path in entry.rglob("*") if path.is_file())
                if entry.name == "superseded":
                    extras = [path for path in files if not _is_target_json(path.name)]
                    stats["archived_extra"] += len(extras)
                    for extra in extras:
                        notes.append(
                            "archived non-target file under superseded/ "
                            "(not loaded by paper_track): "
                            + extra.relative_to(base).as_posix()
                        )
                else:
                    problems.append(f"unexpected subdirectory in target directory: {rel}")
                    for nested in files:
                        nested_rel = nested.relative_to(base).as_posix()
                        if _is_target_json(nested.name):
                            notes.append(
                                "target JSON in subdirectory (ignored by paper_track): "
                                + nested_rel
                            )
                        else:
                            problems.append(f"non-target file in subdirectory: {nested_rel}")
                continue
            if not entry.is_file():
                continue
            name = entry.name
            if _is_target_json(name):
                stats["targets"] += 1
            elif name.startswith("target_") and entry.suffix == ".csv":
                if entry.with_suffix(".json").name in target_json_names:
                    stats["companions"] += 1
                else:
                    problems.append(f"companion CSV has no matching target JSON: {rel}")
            elif entry.suffix == ".json":
                problems.append(
                    "unexpected JSON in target directory "
                    f"(paper_track loads every *.json here): {rel}"
                )
            else:
                problems.append(f"unexpected file in target directory: {rel}")

    if stats["dirs"] == 0:
        notes.append(f"no strategy directories found under {base}")
    return problems, notes, stats


def _load_json_file(path: Path) -> tuple[Any, str | None]:
    """Return ``(payload, error)``; payload is ``_MISSING`` if the file is absent."""
    if not path.exists():
        return _MISSING, None
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"unreadable ({type(exc).__name__}: {exc})"
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON ({exc})"


def check_mirror(
    state_path: Path,
    mirror_path: Path,
) -> tuple[list[str], list[str], list[str]]:
    """Compare the freeze_guard state against its out-of-.scratch mirror.

    Returns ``(problems, warnings, oks)`` and never raises on bad JSON.
    """
    problems: list[str] = []
    warnings: list[str] = []
    oks: list[str] = []

    state, state_err = _load_json_file(state_path)
    mirror, mirror_err = _load_json_file(mirror_path)
    state_missing = state is _MISSING
    mirror_missing = mirror is _MISSING

    if state_missing and mirror_missing:
        warnings.append(
            "freeze_guard state and mirror are both absent "
            f"({state_path}; {mirror_path}); nothing to compare — on a live "
            "deployment run --update-mirror so a cleared .scratch can be detected"
        )
        return problems, warnings, oks

    if state_missing:
        if mirror_err:
            problems.append(
                "freeze_guard state is missing and the mirror is unusable "
                f"({mirror_path}: {mirror_err})"
            )
        else:
            problems.append(
                "freeze_guard state is missing but a mirror exists at "
                f"{mirror_path}; .scratch may have been cleared — restore the "
                "state from the mirror before running freeze_guard, or it will "
                "silently rebaseline ledger/target pins"
            )
        return problems, warnings, oks

    if state_err:
        problems.append(f"freeze_guard state at {state_path} is {state_err}")
    elif not isinstance(state, dict):
        problems.append(f"freeze_guard state at {state_path} is not a JSON object")

    if mirror_missing:
        warnings.append(
            f"state mirror missing ({mirror_path}); run with --update-mirror to create it"
        )
        return problems, warnings, oks

    if mirror_err:
        problems.append(f"state mirror at {mirror_path} is {mirror_err}")
    elif not isinstance(mirror, dict):
        problems.append(f"state mirror at {mirror_path} is not a JSON object")

    if problems:
        return problems, warnings, oks

    if state == mirror:
        targets = len(state.get("targets") or {})
        oks.append(
            f"state mirror matches state ({targets} pinned targets, "
            f"{len(state) - (1 if 'targets' in state else 0)} ledger entries)"
        )
    else:
        differing = [
            key for key in sorted(set(state) | set(mirror))
            if state.get(key) != mirror.get(key)
        ]
        problems.append(
            f"freeze_guard state differs from mirror {mirror_path}: "
            f"differing keys {differing}"
        )
    return problems, warnings, oks


def update_mirror(state_path: Path, mirror_path: Path) -> str | None:
    """Atomically copy the state file to the mirror. Returns an error or None."""
    payload, err = _load_json_file(state_path)
    if payload is _MISSING:
        return f"cannot update mirror: state file missing: {state_path}"
    if err:
        return f"cannot update mirror: state file at {state_path} is {err}"
    if not isinstance(payload, dict):
        return f"cannot update mirror: state file at {state_path} is not a JSON object"
    try:
        data = state_path.read_bytes()
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = mirror_path.with_name(mirror_path.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(mirror_path)
    except OSError as exc:
        return f"cannot update mirror {mirror_path}: {type(exc).__name__}: {exc}"
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meta_freeze_guard.py",
        description=(
            "Read-only meta-guard: pinned hashes of freeze_guard.py and "
            "market_impact.py, manifest vs FROZEN consistency, forward_targets "
            "hygiene, and freeze_guard state mirror."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="repository root (default: the checkout containing this script)",
    )
    parser.add_argument(
        "--update-mirror",
        action="store_true",
        help=(
            "copy .scratch/orchestrate/freeze_guard_state.json to "
            f"{MIRROR_RELPATH} (atomic), then run all checks"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    root = Path(args.root).resolve() if args.root is not None else ROOT

    state_path = root / STATE_RELPATH
    mirror_path = root / MIRROR_RELPATH
    manifest_path = root / MANIFEST_RELPATH
    targets_base = root / TARGETS_RELPATH
    guard_path = root / FREEZE_GUARD_RELPATH
    market_impact_path = root / MARKET_IMPACT_RELPATH

    problems: list[str] = []
    warnings: list[str] = []
    oks: list[str] = []
    notes: list[str] = []

    if args.update_mirror:
        error = update_mirror(state_path, mirror_path)
        if error:
            problems.append(error)
        else:
            oks.append(f"mirror updated: {mirror_path}")

    for relpath, expected, path in (
        (FREEZE_GUARD_RELPATH, EXPECTED_FREEZE_GUARD_HASH, guard_path),
        (MARKET_IMPACT_RELPATH, EXPECTED_MARKET_IMPACT_HASH, market_impact_path),
    ):
        if not path.is_file():
            problems.append(f"pinned artifact missing: {relpath}")
            continue
        actual = digest(path)
        if actual != expected:
            problems.append(
                f"pinned hash drift: {relpath} expected {expected}, got {actual}"
            )
        else:
            oks.append(f"{relpath} sha256[:16]={actual} matches pinned")

    frozen, frozen_err = load_frozen(guard_path)
    if frozen is None:
        problems.append(f"cannot read FROZEN from {FREEZE_GUARD_RELPATH}: {frozen_err}")
    else:
        manifest_problems, missing = check_manifest(manifest_path, frozen)
        problems.extend(manifest_problems)
        if missing:
            detail = "; ".join(f"{rel} ({value})" for rel, value in missing)
            warnings.append(
                f"{MANIFEST_RELPATH} lacks hashes for {len(missing)}/{len(frozen)} "
                f"FROZEN entries (reported, not fatal): {detail}"
            )
        elif not manifest_problems:
            oks.append(f"manifest lists all {len(frozen)} FROZEN hashes")

    scan_problems, scan_notes, stats = scan_forward_targets(targets_base)
    problems.extend(scan_problems)
    notes.extend(scan_notes)
    if not scan_problems:
        oks.append(
            f"forward_targets clean: {stats['dirs']} strategy dir(s), "
            f"{stats['targets']} target_*.json, {stats['companions']} companion CSV, "
            f"{stats['archived_extra']} archived non-target file(s) under superseded/"
        )

    mirror_problems, mirror_warnings, mirror_oks = check_mirror(state_path, mirror_path)
    problems.extend(mirror_problems)
    warnings.extend(mirror_warnings)
    oks.extend(mirror_oks)

    for line in oks:
        print(f"[OK] {line}")
    for line in notes:
        print(f"[NOTE] {line}")
    for line in warnings:
        print(f"[WARN] {line}")
    for line in problems:
        print(f"[PROBLEM] {line}")
    if problems:
        print(f"RESULT: FAIL ({len(problems)} problem(s), {len(warnings)} warning(s))")
        return 1
    print(f"RESULT: OK ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
