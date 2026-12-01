"""Postseason detection shared by the scraper and every analysis consumer.

Postseason = conference championships, bowls and CFP games. They're scraped and
stored like any other game (is_postseason=True) but excluded from modeling,
evaluation and analysis reports, because their pricing behaves differently
(neutral sites, short sale windows, matchups set ~1-3 weeks out).

Why not just the title: TickPick titles championships as a plain
"Georgia Bulldogs vs. Texas Longhorns", and CFBD labels conference
championships seasonType="regular" (week 14/15) -- only its `notes` column
("SEC Championship") gives them away. So the schedule is the primary source:
  - seasonType == "postseason"  (bowls, CFP)
  - notes mentions championship / bowl / playoff / CFP
matched to snapshot rows by game date + unordered team pair. Title keywords are
kept as a fallback (checked on the RAW title, before ':' prefixes get stripped).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

POSTSEASON_TITLE_RE = re.compile(
    r"\b(bowl|playoff|first round|quarterfinal|semifinal|championship|cfp)\b",
    flags=re.IGNORECASE,
)
_POSTSEASON_NOTES_RE = re.compile(
    r"championship|bowl|playoff|\bcfp\b|quarterfinal|semifinal",
    flags=re.IGNORECASE,
)

PathLike = Union[str, Path]


def current_season_year(now: Optional[datetime] = None) -> int:
    """Season a date belongs to: Jan/Feb games (bowls, CFP) are last year's season."""
    now = now or datetime.now()
    return now.year if now.month >= 3 else now.year - 1


def is_postseason_title(title: object) -> bool:
    return isinstance(title, str) and bool(POSTSEASON_TITLE_RE.search(title))


def _game_dates(df: pd.DataFrame) -> pd.Series:
    """Eastern calendar date of each schedule game."""
    col = "startDateEastern" if "startDateEastern" in df.columns else "startDate"
    ts = pd.to_datetime(df[col], errors="coerce", utc=True)
    return ts.dt.tz_convert("America/New_York").dt.date


def load_postseason_schedule(schedule_path: PathLike) -> pd.DataFrame:
    """Postseason games from a full_{year}_schedule.csv (empty frame if unavailable)."""
    try:
        sched = pd.read_csv(schedule_path, low_memory=False)
    except Exception:
        return pd.DataFrame(columns=["homeTeam", "awayTeam", "game_date"])
    is_post = pd.Series(False, index=sched.index)
    if "seasonType" in sched.columns:
        is_post |= sched["seasonType"].astype(str).str.lower().eq("postseason")
    if "notes" in sched.columns:
        is_post |= sched["notes"].fillna("").astype(str).str.contains(_POSTSEASON_NOTES_RE)
    post = sched.loc[is_post, ["homeTeam", "awayTeam"]].copy()
    post["game_date"] = _game_dates(sched.loc[is_post])
    return post


def _norm(name: object) -> str:
    return " ".join(str(name).lower().replace(".", "").split())


def _same_team(a: str, b: str) -> bool:
    """Exact, or one name is a word-prefix of the other: CFBD lists some
    (mostly FCS) teams without a mascot -- "North Dakota State" vs TickPick's
    "North Dakota State Bison". Word-boundary prefix only, so "New Mexico Lobos"
    never matches "New Mexico State Aggies"."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return bool(short) and long_.startswith(short + " ")


def _games_by_date(post: pd.DataFrame) -> dict:
    """date -> list of (teamA, teamB), normalized; +/- 1 day because TickPick's
    local date can differ from Eastern for late kicks."""
    out: dict = {}
    for h, a, d in post[["homeTeam", "awayTeam", "game_date"]].itertuples(index=False):
        if isinstance(h, str) and isinstance(a, str) and isinstance(d, date):
            for off in (-1, 0, 1):
                out.setdefault(d + timedelta(days=off), []).append((_norm(h), _norm(a)))
    return out


def _matches(h: object, a: object, games: list) -> bool:
    h, a = _norm(h), _norm(a)
    return any(
        (_same_team(h, x) and _same_team(a, y)) or (_same_team(h, y) and _same_team(a, x))
        for x, y in games
    )


def flag_postseason(df: pd.DataFrame, schedule_path: Optional[PathLike] = None,
                    raw_titles: Optional[Iterable] = None) -> pd.DataFrame:
    """Set df['is_postseason'] (bool). OR-combines: any existing True flag,
    title keywords (on `raw_titles` if given, else df['title']), and a
    schedule match on (date_local, {homeTeam, awayTeam}). Never un-flags."""
    out = df
    flag = pd.Series(False, index=out.index)
    if "is_postseason" in out.columns:
        flag |= _coerce_bool(out["is_postseason"])
    titles = pd.Series(list(raw_titles), index=out.index) if raw_titles is not None else out.get("title")
    if titles is not None:
        flag |= titles.map(is_postseason_title).astype(bool)

    if schedule_path is not None and {"homeTeam", "awayTeam", "date_local"}.issubset(out.columns):
        by_date = _games_by_date(load_postseason_schedule(schedule_path))
        if by_date:
            dates = pd.to_datetime(out["date_local"], errors="coerce").dt.date
            cand = ~flag & dates.isin(set(by_date))  # only rows on a postseason date
            if cand.any():
                sub = out.loc[cand]
                hit = [
                    _matches(h, a, by_date[d])
                    for h, a, d in zip(sub["homeTeam"], sub["awayTeam"], dates[cand])
                ]
                flag.loc[cand] = hit

    out["is_postseason"] = flag.astype(bool)
    return out


def _coerce_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    low = s.astype(str).str.strip().str.lower()
    return low.isin({"true", "1", "1.0", "yes"})


def is_postseason_row(df: pd.DataFrame) -> pd.Series:
    """Boolean mask for consumers. Uses the stored flag, falling back to title keywords."""
    if "is_postseason" in df.columns:
        flag = _coerce_bool(df["is_postseason"])
    else:
        flag = pd.Series(False, index=df.index)
    if "title" in df.columns:
        flag = flag | df["title"].map(is_postseason_title).astype(bool)
    return flag


def season_has_remaining_games(schedule_path: PathLike, now: Optional[datetime] = None) -> bool:
    """True if the schedule has any game today or later (Eastern)."""
    try:
        sched = pd.read_csv(schedule_path, low_memory=False)
    except Exception:
        return False
    today = (now or datetime.now()).date()
    dates = _game_dates(sched).dropna()
    return bool((dates >= today).any())
