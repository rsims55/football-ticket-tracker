"""Backfill team form AS OF EACH SNAPSHOT: last-game point differential and W-L record.

Rewrites, in the snapshot CSVs:
    home_last_point_diff_at_snapshot, away_last_point_diff_at_snapshot,
    home_wins_at_snapshot, home_losses_at_snapshot, away_wins_at_snapshot, away_losses_at_snapshot
using only FBS-vs-FBS games (CFBD) that had finished before the snapshot was taken
(kickoff + 4h <= snapshot time). Why:
  * 2026 rows were blank (pipeline bug fixed 2026-12-01: point diffs 0%, records ~4%).
  * 2025 rows held the margin of the game before the PRICED game even when that game came
    after the snapshot -- future information for early snapshots.
Teams with no FBS game finished yet get a 0-0 record and a blank point diff; teams that
can't be matched (FCS opponents) stay blank, as before.

Usage (repo root):
    python scripts/backfill_team_form.py --dry-run
    python scripts/backfill_team_form.py --backup-dir <folder outside the repo>
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TARGETS = [
    REPO / "data" / "daily" / "price_snapshots.csv",
    REPO / "data" / "daily" / "price_snapshots_2026.csv",
    REPO / "data" / "daily" / "archives" / "price_snapshots_2025.csv",
]
COLS = {
    "pd": "{side}_last_point_diff_at_snapshot",
    "W": "{side}_wins_at_snapshot",
    "L": "{side}_losses_at_snapshot",
}
ALIAS = {  # snapshot name (normalized) -> CFBD name
    "unlv rebels": "UNLV", "louisiana lafayette ragin cajuns": "Louisiana",
    "louisiana monroe warhawks": "UL Monroe", "san jose spartans": "San José State",
    "sam houston bearkats": "Sam Houston", "charlotte 49ers": "Charlotte",
}


def _words(x: object) -> list[str]:
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", x.replace("&", " ")).split()


def load_results(seasons: list[int]) -> pd.DataFrame:
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    from fetchers.results_fetcher import fetch_completed_fbs_games
    games = pd.concat([fetch_completed_fbs_games(y) for y in seasons], ignore_index=True)
    games["done"] = pd.to_datetime(games["startDate"], utc=True) + pd.Timedelta(hours=4)
    long = []
    for side, opp in (("home", "away"), ("away", "home")):
        long.append(pd.DataFrame({
            "team": games[f"{side}Team"], "season": games["season"].astype(int), "done": games["done"],
            "pd": pd.to_numeric(games[f"{side}Points"], errors="coerce") - pd.to_numeric(games[f"{opp}Points"], errors="coerce"),
        }))
    L = pd.concat(long).dropna(subset=["pd", "done"]).sort_values("done")
    L["W"] = (L["pd"] > 0).astype(float).groupby([L["team"], L["season"]]).cumsum()
    L["L"] = (L["pd"] < 0).astype(float).groupby([L["team"], L["season"]]).cumsum()
    return L


def build_name_map(snap_names, cfbd_names) -> dict:
    from builders.weekly_update import _canon
    canon = {}
    for n in cfbd_names:
        canon.setdefault(_canon(n), n)
    by_len = sorted(cfbd_names, key=lambda n: -len(_words(n)))
    by_words = {" ".join(_words(n)): n for n in cfbd_names}
    out = {}
    for s in snap_names:
        if s in canon:
            out[s] = canon[s]; continue
        k = " ".join(_words(s))
        if k in ALIAS and " ".join(_words(ALIAS[k])) in by_words:
            out[s] = by_words[" ".join(_words(ALIAS[k]))]; continue
        w = _words(s)
        out[s] = next((n for n in by_len if _words(n) and w[:len(_words(n))] == _words(n)), None)
    return out


def snapshot_times(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    ts = pd.to_datetime(df["date_collected"].astype(str).str.strip() + " " + df["time_collected"].astype(str).str.strip(),
                        errors="coerce", format="mixed")
    ts = ts.dt.tz_localize("America/New_York", nonexistent="NaT", ambiguous="NaT").dt.tz_convert("UTC")
    game = pd.to_datetime(df["date_local"], errors="coerce")
    season = (game.dt.year - (game.dt.month < 3).astype(int)).astype("Int64")
    return ts, season


def backfill(df: pd.DataFrame, L: pd.DataFrame, nmap: dict) -> tuple[pd.DataFrame, dict]:
    ts, season = snapshot_times(df)
    known = set(L["team"])
    stats = {}
    for side in ("home", "away"):
        team = df[f"{side}Team"].map(nmap)
        q = pd.DataFrame({"ts": ts, "season": season, "team": team}).reset_index()
        ok = q["ts"].notna() & q["season"].notna() & q["team"].isin(known)
        q = q[ok].astype({"season": int}).sort_values("ts")
        m = pd.merge_asof(q, L[["done", "team", "season", "pd", "W", "L"]], left_on="ts", right_on="done",
                          by=["team", "season"], direction="backward").set_index("index")
        for k, tmpl in COLS.items():
            col = tmpl.format(side=side)
            new = pd.Series(pd.NA, index=df.index, dtype="Float64")
            new.loc[m.index] = m[k].astype("Float64")
            if k in ("W", "L"):  # matched FBS team with nothing finished yet this season -> 0-0
                new.loc[m.index[m[k].isna()]] = 0.0
            df[col] = [("" if pd.isna(v) else str(float(v))) for v in new]
        stats[f"{side}_matched_pct"] = round(float(ok.mean() * 100), 1)
        stats[f"{side}_pd_filled_pct"] = round(float((df[COLS['pd'].format(side=side)] != "").mean() * 100), 1)
        stats[f"{side}_wl_filled_pct"] = round(float((df[COLS['W'].format(side=side)] != "").mean() * 100), 1)
    return df, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backup-dir", default=None, help="copy each file here before rewriting")
    args = ap.parse_args()

    # every column as text so untouched columns are written back byte-for-byte equivalent
    frames = {p: pd.read_csv(p, dtype=str, keep_default_na=False) for p in TARGETS if p.exists()}
    seasons = sorted({int(s) for df in frames.values() for s in snapshot_times(df)[1].dropna().unique()})
    print(f"files: {[p.name for p in frames]}  seasons: {seasons}")
    L = load_results(seasons)
    names = pd.unique(pd.concat([pd.concat([d["homeTeam"], d["awayTeam"]]) for d in frames.values()]).dropna())
    nmap = build_name_map(names, sorted(set(L["team"])))

    for p, df in frames.items():
        before = {c.format(side=s): float(pd.to_numeric(df.get(c.format(side=s)), errors="coerce").notna().mean() * 100)
                  for s in ("home", "away") for c in COLS.values() if c.format(side=s) in df.columns}
        n0, cols0 = len(df), list(df.columns)
        df, stats = backfill(df, L, nmap)
        assert len(df) == n0 and list(df.columns)[:len(cols0)] == cols0
        print(f"\n{p.relative_to(REPO)}: {n0:,} rows  {stats}")
        print("  filled before:", {k: round(v, 1) for k, v in before.items() if "home" in k})
        if args.dry_run:
            continue
        if args.backup_dir:
            Path(args.backup_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, Path(args.backup_dir) / p.name)
        tmp = p.with_suffix(".csv.tmp_backfill")
        df.to_csv(tmp, index=False, na_rep="")
        os.replace(tmp, p)
        print("  written")


if __name__ == "__main__":
    main()
