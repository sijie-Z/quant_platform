"""Refresh the Baidu PE(TTM)/PB valuation history for the forward universe.

The vendor publishes a new observation per stock on its own sampling dates
(observed roughly every few days, irregular). The forward pipeline had no
scheduled refresh, so the stored valuation last advanced on 2026-10-24 and
EP inputs kept ffilling stale values.

This tool appends only vendor-dated rows (never invents dates), drops any row
dated after today (causality), writes each asset atomically, and then rebuilds
the merged ``valuation_wide.parquet`` used by ``tools/forward_update.py``.
Re-running the same day is a no-op for assets with no new observations.

Exit codes: 0 = refreshed (or nothing new), 2 = too many failed assets or
the post-refresh vintage is so stale that the EP factor would silently decay.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STOCKS = ROOT / ".scratch" / "wide_sina_2026" / "stocks"
OUT = ROOT / ".scratch" / "valuation_baidu"
PER_ASSET = OUT / "stocks"
MERGED = OUT / "valuation_wide.parquet"

MAX_FAILED_FRACTION = 0.05
MAX_VINTAGE_DAYS = 21


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def universe() -> list[str]:
    return sorted(path.stem for path in STOCKS.glob("*.parquet"))


FETCH_TIMEOUT_SECONDS = 60.0


def fetch(code: str) -> pd.DataFrame:
    import threading

    import akshare as ak

    frames = []
    for indicator, column in (("市盈率(TTM)", "pe_ttm"), ("市净率", "pb_mrq")):
        last_error: Exception | None = None
        for attempt in (1, 2):
            box: dict[str, object] = {}

            def _call(ind: str = indicator) -> None:
                try:
                    box["df"] = ak.stock_zh_valuation_baidu(
                        symbol=code, indicator=ind, period="全部",
                    )
                except Exception as exc:  # noqa: BLE001
                    box["error"] = exc

            worker = threading.Thread(target=_call, daemon=True)
            worker.start()
            worker.join(FETCH_TIMEOUT_SECONDS)
            try:
                if worker.is_alive():
                    raise TimeoutError(
                        f"{indicator} exceeded {FETCH_TIMEOUT_SECONDS:.0f}s"
                    )
                if "error" in box:
                    raise box["error"]  # type: ignore[misc]
                df = box.get("df")
                if not isinstance(df, pd.DataFrame) or df.empty:
                    raise ValueError("empty valuation frame")
                series = df.rename(columns={"date": "date", "value": column})
                series = series[["date", column]].copy()
                series["date"] = pd.to_datetime(series["date"]).dt.normalize()
                series[column] = pd.to_numeric(series[column], errors="coerce")
                series = series.dropna(subset=["date"]).drop_duplicates(
                    subset=["date"], keep="last",
                )
                frames.append(series.set_index("date"))
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(0.8 * attempt)
        else:
            raise RuntimeError(
                f"{indicator} unavailable: {type(last_error).__name__}: {last_error}"
            )
    return pd.concat(frames, axis=1).sort_index()


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary)
    temporary.replace(path)


def atomic_write_text(text: str, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def refresh_asset(code: str, frame: pd.DataFrame, today: dt.date) -> int:
    frame = frame[frame.index.date <= today]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    path = PER_ASSET / f"{code}.parquet"
    if path.is_file():
        existing = pd.read_parquet(path)
        existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()
        existing_idx = existing.set_index("date").sort_index()
        existing_idx = existing_idx[~existing_idx.index.duplicated(keep="last")]
        latest = existing_idx.index.max()
        new_dates = frame[frame.index > latest]
        # Also backfill missing (NaN) columns on already-recorded dates without
        # ever overwriting an existing non-null observation (fixes late-arriving
        # PE/PB single-indicator vendor rows).
        overlap = frame.index.intersection(existing_idx.index)
        backfilled = 0
        if len(overlap):
            for col in ("pe_ttm", "pb_mrq"):
                if col not in existing_idx.columns or col not in frame.columns:
                    continue
                missing_mask = existing_idx.loc[overlap, col].isna() & frame.loc[overlap, col].notna()
                if missing_mask.any():
                    fill_dates = overlap[missing_mask.to_numpy()]
                    existing_idx.loc[fill_dates, col] = frame.loc[fill_dates, col]
                    backfilled += int(len(fill_dates))
        if new_dates.empty and backfilled == 0:
            return 0
        combined = pd.concat([existing_idx, new_dates]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.reset_index()
        combined["asset"] = code
        atomic_write_parquet(combined, path)
        return int(len(new_dates) + backfilled)
    else:
        if frame.empty:
            return 0
        combined = frame.reset_index()
        combined["asset"] = code
        atomic_write_parquet(combined, path)
        return int(len(frame))


def rebuild_merged() -> int:
    allowed = set(universe())
    frames = []
    for path in sorted(PER_ASSET.glob("*.parquet")):
        if path.name.endswith(".tmp") or path.stem not in allowed:
            continue
        frame = pd.read_parquet(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frames.append(frame[["date", "asset", "pe_ttm", "pb_mrq"]])
    if not frames:
        return 0
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "asset"], keep="last")
    merged = merged.set_index(["date", "asset"]).sort_index()
    atomic_write_parquet(merged, MERGED)
    return len(merged)


def vintage_days(today: dt.date) -> dict[str, int]:
    allowed = set(universe())
    latest = {}
    for path in sorted(PER_ASSET.glob("*.parquet")):
        if path.name.endswith(".tmp") or (allowed and path.stem not in allowed):
            continue
        frame = pd.read_parquet(path, columns=["date"])
        if frame.empty:
            continue
        latest[path.stem] = (today - frame["date"].max().date()).days
    return latest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes", default="", help="comma-separated subset for a smoke test")
    args = parser.parse_args()
    codes = args.codes.split(",") if args.codes else universe()
    if not codes:
        log("ERROR: valuation universe is empty")
        return 2
    today = dt.date.today()
    PER_ASSET.mkdir(parents=True, exist_ok=True)

    failed: list[list[str]] = []
    appended = 0
    for index, code in enumerate(codes, 1):
        try:
            new_rows = refresh_asset(code, fetch(code), today)
            appended += new_rows
        except Exception as exc:  # noqa: BLE001
            failed.append([code, f"{type(exc).__name__}: {str(exc)[:120]}"])
        time.sleep(0.15)
        if index % 50 == 0 or index == len(codes):
            log(f"[{index}/{len(codes)}] appended_rows={appended} failed={len(failed)}")

    if args.codes:
        return 0 if not failed else 2

    total_rows = rebuild_merged()
    vintage = vintage_days(today)
    median_vintage = pd.Series(list(vintage.values())).median() if vintage else None
    atomic_write_text(json.dumps({
        "refreshed_at": dt.datetime.now().isoformat(timespec="seconds"),
        "assets": len(vintage),
        "appended_rows": appended,
        "median_vintage_days": None if median_vintage is None else float(median_vintage),
        "max_vintage_days": max(vintage.values()) if vintage else None,
        "vintage": vintage,
        "failed": failed,
    }, indent=2), OUT / "vintage.json")
    log(f"merged rows={total_rows} median_vintage={median_vintage} "
        f"max={max(vintage.values()) if vintage else None}")

    if failed and len(failed) > MAX_FAILED_FRACTION * len(codes):
        log(f"ERROR: {len(failed)}/{len(codes)} assets failed (>5%)")
        return 2
    if median_vintage is not None and median_vintage > MAX_VINTAGE_DAYS:
        log(f"ERROR: median valuation vintage {median_vintage} days exceeds "
            f"{MAX_VINTAGE_DAYS}; EP would silently decay")
        return 2
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
