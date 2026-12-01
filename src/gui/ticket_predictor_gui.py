
# src/gui/ticket_predictor_gui.py — Month/Day x-axis; 4x daily bins; month labels; past-games show lowest price text
from __future__ import annotations

import sys
import os
from pathlib import Path
from datetime import datetime
try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

import pandas as pd
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QLabel, QComboBox, QPushButton, QMessageBox, QListView, QSizePolicy, QScrollArea, QHBoxLayout,
    QDialog, QTextBrowser,
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
from matplotlib.ticker import Formatter, NullFormatter
from matplotlib.transforms import blended_transform_factory
import numpy as np

# -----------------------------
_THIS = Path(__file__).resolve()
PROJ_DIR = _THIS.parents[2]  # .../repo root
# Default to current year unless overridden via env var
_NOW_ET = datetime.now(ZoneInfo("America/New_York")) if ZoneInfo else datetime.now()
# Jan/Feb (bowls, CFP) belong to the previous season -- see utils/postseason.py
SEASON_YEAR = int(os.getenv("SEASON_YEAR", str(_NOW_ET.year if _NOW_ET.month >= 3 else _NOW_ET.year - 1)))

REPO_DATA_LOCK = os.getenv("REPO_DATA_LOCK", "1") == "1"
ALLOW_ESCAPE   = os.getenv("REPO_ALLOW_NON_REPO_OUT", "0") == "1"

def _under_repo(p: Path) -> bool:
    try:
        return p.resolve().is_relative_to(PROJ_DIR.resolve())
    except AttributeError:
        return str(p.resolve()).startswith(str(PROJ_DIR.resolve()))

def _resolve_file(env_name: str, default_rel: Path) -> Path:
    env_val = os.getenv(env_name)
    if REPO_DATA_LOCK or not env_val:
        return PROJ_DIR / default_rel
    p = Path(env_val).expanduser()
    if _under_repo(p) or ALLOW_ESCAPE:
        return p
    return PROJ_DIR / default_rel

def _norm_eid(value) -> str:
    """Canonical event_id string.

    The snapshot CSV stores event_id as a float, so self.df carries values like
    7647963.0 / "7647963.0", while favorites.json stores the plain int form
    "7647963". Normalize both to "7647963" so they compare equal.
    """
    if value is None:
        return ""
    try:
        num = float(value)
        if num == num and abs(num) != float("inf"):  # exclude NaN / inf
            return str(int(num))
    except (TypeError, ValueError):
        pass
    return str(value).strip()

# Year-specific file is preferred (faster); all-years combined is the fallback
SNAPSHOT_PATH = _resolve_file("SNAPSHOT_PATH", Path("data/daily/price_snapshots.csv"))
SNAPSHOT_FALLBACK = _resolve_file("SNAPSHOT_PATH_FALLBACK", Path("data/daily") / f"price_snapshots_{SEASON_YEAR}.csv")

# Columns actually used by the GUI and model — loading only these cuts read time significantly.
_SNAPSHOT_COLS_NEEDED = {
    "event_id", "title", "week", "homeTeam", "awayTeam",
    "homeConference", "awayConference", "date_local", "time_local",
    "lowest_price", "stadium", "capacity", "neutralSite", "conferenceGame",
    "isRivalry", "isRankedMatchup", "homeTeamRank", "awayTeamRank",
    "date_collected", "time_collected",
    "home_last_point_diff_at_snapshot", "away_last_point_diff_at_snapshot",
    "startDateEastern", "is_postseason",
    "home_wins_at_snapshot", "home_losses_at_snapshot",
    "away_wins_at_snapshot", "away_losses_at_snapshot",
}
PRED_PATH     = _resolve_file("OUTPUT_PATH",  Path("data/predicted/predicted_prices_optimal.csv"))
MERGED_PATH   = _resolve_file("MERGED_OUT",   Path("data/predicted/predicted_with_context.csv"))

# ---- Time-of-day bin labels (Night 00:00–05:59; Morning 06:00–11:59; Afternoon 12:00–17:59; Evening 18:00–23:59)
def tod_bucket(hour: int) -> str:
    if 6 <= hour <= 11:  return "Morning"
    if 12 <= hour <= 17: return "Afternoon"
    if 18 <= hour <= 23: return "Evening"
    return "Night"

class TODMinorFormatter(Formatter):
    def __call__(self, x, pos=None):
        dt = mdates.num2date(x)
        return tod_bucket(dt.hour)

class DayNoZeroFormatter(mdates.DateFormatter):
    """Formats day-of-month without leading zeros (portable)."""
    def __call__(self, x, pos=None):
        s = super().__call__(x, pos)  # usually '01'..'31'
        return s.lstrip('0')

def _fmt_mtime(p: Path) -> str:
    try:
        ts = p.stat().st_mtime
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except FileNotFoundError:
        return "missing"

def _season_state() -> str:
    now = datetime.now(ZoneInfo("America/New_York")) if ZoneInfo else datetime.now()
    year = now.year
    tz = getattr(now, "tzinfo", None)
    in_season_start = datetime(year, 8, 1, tzinfo=tz)
    in_season_end   = datetime(year + 1, 2, 1, tzinfo=tz)
    pre_season_start = datetime(year, 3, 1, tzinfo=tz)
    if in_season_start <= now < in_season_end:
        return "In-season"
    if pre_season_start <= now < in_season_start:
        return "Pre-season"
    return "Offseason"


def get_status_text() -> str:
    season_state = _season_state()
    return (
        f"{season_state} • Snapshots: {_fmt_mtime(SNAPSHOT_PATH)}   |   "
        f"Predictions: {_fmt_mtime(PRED_PATH)}   |   Postseason excluded"
    )

# =========================================================

class _DataWorker(QThread):
    """Loads snapshot CSV + predictions in a background thread so the UI opens immediately.

    Results are stored as instance attributes (not passed through the signal) to avoid
    PyQt5 marshalling large DataFrames through the event queue, which can hard-crash.
    """
    ready = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        # Populated by run(); read by main thread in the ready slot
        self.snaps = None
        self.snaps_by_event = None
        self.df = None
        self.lookup = None
        self.sched = None

    def run(self):
        try:
            self.snaps, self.snaps_by_event, self.df, self.lookup, self.sched = self._fn()
            self.ready.emit()
        except Exception as e:
            import traceback
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


# =========================================================

class TicketApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎟️ Ticket Price Predictor")
        self.setGeometry(200, 200, 1080, 780)
        self.setStyleSheet("QMainWindow { background-color: #f0f2f5; font-family: Arial; }")

        # empty state — filled by background loader
        self.snapshots = pd.DataFrame()
        self._snaps_by_event: dict = {}
        self.df = pd.DataFrame()
        self.kickoff_lookup: dict = {}
        self.schedule_df = pd.DataFrame()

        # interaction state
        self.current_row = None
        self.current_event_id = None
        self.ax = None
        self.fav_button = None

        # trajectory state
        self.traj_times = []
        self.traj_prices = []
        self.traj_obs_min = np.nan
        self.traj_range = {}   # {"all_buckets": DataFrame, "best": dict} from the
                                # online model's per-game price/timing range, or {}
                                # if unavailable (e.g. CatBoost fallback mode)
        self.playhead_line = None
        self.playhead_marker = None
        self.hover_annot = None
        self._tt_series = None
        self._yy_series = None

        try:
            self.snapshots = self.load_snapshot_data()
            self._snaps_by_event = self._build_snaps_index(self.snapshots)
            self.df = self.load_and_merge_data(snaps=self.snapshots)
            self.kickoff_lookup, self.schedule_df = self._build_kickoff_lookup()
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(None, "Startup Error", f"{e}")
            raise

        self.init_ui()
        self._show_favorites_panel()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_countdown_live)
        self.timer.start(1000)

    # ---------------- Data ----------------
    def _infer_collected_dt(self, snaps: pd.DataFrame) -> pd.Series:
        for c in ["collected_at", "snapshot_datetime", "retrieved_at", "scraped_at", "collected_dt"]:
            if c in snaps.columns:
                ts = pd.to_datetime(snaps[c], errors="coerce")
                if ts.notna().any():
                    return ts
        time_cand = next((c for c in ["time_collected", "collection_time", "snapshot_time", "time_pulled"] if c in snaps.columns), None)
        if "date_collected" in snaps.columns and time_cand:
            combined = snaps["date_collected"].astype(str).str.strip() + " " + snaps[time_cand].astype(str).str.strip()
            try:
                ts = pd.to_datetime(combined, errors="coerce", format="mixed")
            except TypeError:
                ts = pd.to_datetime(combined, errors="coerce")
            if ts.notna().any():
                return ts
        if "date_collected" in snaps.columns:
            ts = pd.to_datetime(snaps["date_collected"], errors="coerce")
            if ts.notna().any():
                return ts
        return pd.Series(pd.NaT, index=snaps.index)

    def _coerce_datetime(self, series: pd.Series) -> pd.Series:
        if series is None:
            return pd.Series(pd.NaT)
        s = series.copy()
        has_tz = s.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})").any()
        if has_tz:
            dt = pd.to_datetime(s, errors="coerce", utc=True)
        else:
            dt = pd.to_datetime(s, errors="coerce")
        if dt.dtype == object:
            dt = pd.to_datetime(s, errors="coerce", utc=True)
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_convert("America/New_York").dt.tz_localize(None)
        return dt

    def _is_postseason_row(self, df: pd.DataFrame) -> pd.Series:
        # Shared definition (stored flag + title fallback) -- see utils/postseason.py
        from utils.postseason import is_postseason_row
        return is_postseason_row(df)

    def _row_is_postseason(self, row: dict) -> bool:
        try:
            return bool(self._is_postseason_row(pd.DataFrame([row])).iloc[0])
        except Exception:
            return False

    def _confidence_label(self, row: dict) -> str:
        # Simple heuristic based on feature completeness and time to game.
        try:
            hours = float(row.get("hours_until_game", np.nan))
        except Exception:
            hours = np.nan
        signals = [
            pd.notna(row.get("capacity")),
            pd.notna(row.get("week")),
            pd.notna(row.get("home_last_point_diff_at_snapshot")),
            pd.notna(row.get("away_last_point_diff_at_snapshot")),
        ]
        completeness = sum(1 for s in signals if s)
        if pd.notna(hours) and hours <= 168 and completeness >= 3:
            return "High"
        if pd.notna(hours) and hours <= 336 and completeness >= 2:
            return "Medium"
        return "Low"

    def _recommended_window(self, predicted_min_time: pd.Timestamp) -> str:
        if pd.isna(predicted_min_time):
            return "—"
        start = predicted_min_time - pd.Timedelta(hours=6)
        end = predicted_min_time + pd.Timedelta(hours=6)
        return f"{start.strftime('%a, %b %d %I:%M %p')} → {end.strftime('%a, %b %d %I:%M %p')}"

    def load_snapshot_data(self) -> pd.DataFrame:
        # Prefer the year-specific file — it's already filtered and smaller.
        # Fall back to the combined all-years file only if the year file is missing.
        if SNAPSHOT_FALLBACK.exists():
            path = SNAPSHOT_FALLBACK
            needs_date_filter = False
        elif SNAPSHOT_PATH.exists():
            path = SNAPSHOT_PATH
            needs_date_filter = True
        else:
            raise FileNotFoundError(f"Could not find snapshot CSV at '{SNAPSHOT_PATH}' or '{SNAPSHOT_FALLBACK}'")

        # Only load columns we actually use — skips ~8 unused columns (team_slug,
        # team_name, team_url, offer_url, highest_price, average_price,
        # listing_count, days_until_game).
        header_cols = pd.read_csv(path, nrows=0).columns.tolist()
        use_cols = [c for c in header_cols if c in _SNAPSHOT_COLS_NEEDED]
        snaps = pd.read_csv(path, usecols=use_cols, low_memory=False)
        snaps["lowest_price"] = pd.to_numeric(snaps.get("lowest_price"), errors="coerce")
        snaps["collected_dt"] = self._infer_collected_dt(snaps)
        if "startDateEastern" not in snaps.columns:
            if "date_local" in snaps.columns:
                if "time_local" in snaps.columns:
                    snaps["startDateEastern"] = pd.to_datetime(snaps["date_local"].astype(str)+" "+snaps["time_local"].astype(str), errors="coerce")
                else:
                    snaps["startDateEastern"] = pd.to_datetime(snaps["date_local"], errors="coerce")
        if "startDateEastern" in snaps.columns:
            snaps["startDateEastern"] = self._coerce_datetime(snaps["startDateEastern"])
        if "homeTeam" not in snaps.columns and "home_team_guess" in snaps.columns:
            snaps = snaps.rename(columns={"home_team_guess": "homeTeam"})
        if "awayTeam" not in snaps.columns and "away_team_guess" in snaps.columns:
            snaps = snaps.rename(columns={"away_team_guess": "awayTeam"})
        # Postseason games stay in: shown with prices only, no prediction (see
        # render_postseason). The model itself never trains on them.
        # Date filter only needed when loading the all-years combined file.
        # The year-specific file is already scoped to this season.
        if needs_date_filter and "date_local" in snaps.columns:
            game_date = pd.to_datetime(snaps["date_local"], errors="coerce")
            start = pd.Timestamp(f"{SEASON_YEAR}-03-01")
            end = pd.Timestamp(f"{SEASON_YEAR+1}-02-01")
            snaps = snaps[(game_date >= start) & (game_date < end)]
        return snaps

    def load_and_merge_data(self, snaps: "pd.DataFrame | None" = None) -> pd.DataFrame:
        if MERGED_PATH.exists():
            merged = pd.read_csv(MERGED_PATH)
        else:
            if PRED_PATH.exists():
                pred = pd.read_csv(PRED_PATH)
            else:
                pred = None

            if pred is not None and "startDateEastern" in pred.columns:
                pred["startDateEastern"] = self._coerce_datetime(pred["startDateEastern"])

            if pred is not None:
                if "observed_lowest_price_num" not in pred.columns:
                    pred["observed_lowest_price_num"] = np.nan
                pred["observed_lowest_price_num"] = pd.to_numeric(pred["observed_lowest_price_num"], errors="coerce")

            if pred is not None and "observed_lowest_dt" not in pred.columns:
                pred["observed_lowest_dt"] = ""

            def _parse_iso(s):
                try:
                    return pd.to_datetime(s, errors="coerce")
                except Exception:
                    return pd.NaT

            if pred is not None:
                pred["observed_lowest_dt_parsed"] = pred["observed_lowest_dt"].apply(_parse_iso)

            if pred is not None and "event_id" not in pred.columns:
                raise KeyError("Predictions must contain 'event_id'.")

            if snaps is None:
                snaps = getattr(self, "snapshots", None)

            if snaps is not None and "event_id" in snaps.columns:
                # Deduplicate to one row per event (latest snapshot) before merging.
                # Full history stays in self.snapshots for chart use; self.df only
                # needs one row per event for dropdowns, details, and lookups.
                snaps_latest = (
                    snaps.sort_values("collected_dt", na_position="first")
                         .drop_duplicates(subset="event_id", keep="last")
                         .reset_index(drop=True)
                )
                if pred is not None and "event_id" in pred.columns:
                    merged = snaps_latest.merge(pred, on="event_id", how="left", suffixes=("", "_pred"))
                else:
                    merged = snaps_latest.copy()
            else:
                merged = pred if pred is not None else pd.DataFrame()

        # Final cleanups
        if "startDateEastern" in merged.columns:
            merged["startDateEastern"] = self._coerce_datetime(merged["startDateEastern"])
        if "week" in merged.columns:
            merged["week"] = pd.to_numeric(merged["week"], errors="coerce").astype("Int64")
        for tcol in ("homeTeam", "awayTeam"):
            if tcol not in merged.columns:
                merged[tcol] = pd.NA
        if "predicted_lowest_price" not in merged.columns and "predicted_lowest_price_num" in merged.columns:
            merged["predicted_lowest_price"] = pd.to_numeric(merged["predicted_lowest_price_num"], errors="coerce")
        return merged

    def _build_kickoff_lookup(self):
        weekly_dir = PROJ_DIR / "data" / "weekly"
        files = sorted(weekly_dir.glob("full_*_schedule.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            return {}, pd.DataFrame()
        f = files[0]
        try:
            cols = pd.read_csv(f, nrows=1).columns
            use_cols = [c for c in ["id", "homeTeam", "awayTeam", "startDateEastern", "kickoffTimeStr", "startDate", "game_date"] if c in cols]
            df = pd.read_csv(f, usecols=use_cols)
        except Exception:
            return {}, pd.DataFrame()
        if "id" not in df.columns:
            return {}, pd.DataFrame()
        df["id"] = df["id"].astype(str)
        lookup = {}
        for _, r in df.iterrows():
            lookup[str(r.get("id"))] = {
                "kickoffTimeStr": r.get("kickoffTimeStr"),
                "startDateEastern": r.get("startDateEastern"),
                "startDate": r.get("startDate"),
                "game_date": r.get("game_date"),
            }
        return lookup, df

    # ---------------- Data helpers ----------------

    def _build_snaps_index(self, snaps: pd.DataFrame) -> dict:
        """Build event_id → DataFrame dict for O(1) per-event lookups."""
        if "event_id" not in snaps.columns:
            return {}
        return {
            str(eid): grp.reset_index(drop=True)
            for eid, grp in snaps.groupby(snaps["event_id"].astype(str))
        }

    def _find_schedule_match(self, row):
        if self.schedule_df is None or self.schedule_df.empty:
            return None
        home = row.get("homeTeam")
        away = row.get("awayTeam")
        if not home or not away:
            return None
        df = self.schedule_df
        # Base matchup filter
        m = (df["homeTeam"] == home) & (df["awayTeam"] == away)
        if not m.any():
            # fallback: swapped home/away (neutral site or inconsistent sources)
            m = (df["homeTeam"] == away) & (df["awayTeam"] == home)
        cand = df[m]
        if cand.empty:
            return None

        # Try to match on date if available
        date_val = None
        for dcol in ("date_local", "startDateEastern", "startDate", "game_date"):
            if dcol in row and pd.notna(row[dcol]):
                date_val = pd.to_datetime(row[dcol], errors="coerce")
                if pd.notna(date_val):
                    date_val = date_val.date()
                    break
        if date_val is not None:
            def _row_date(x):
                dt = pd.to_datetime(x, errors="coerce")
                return dt.date() if pd.notna(dt) else None
            if "startDateEastern" in cand.columns:
                cand = cand.copy()
                cand["_date"] = cand["startDateEastern"].apply(_row_date)
                exact = cand[cand["_date"] == date_val]
                if not exact.empty:
                    return exact.iloc[0]
        return cand.iloc[0] if not cand.empty else None


    # ---------------- UI ----------------
    def init_ui(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)
        self.central_widget.setLayout(main_layout)

        self.setStyleSheet("""
            QMainWindow { background-color: #f3f5f7; font-family: "Segoe UI", Arial, sans-serif; }
            QLabel { color: #1f2933; }
            QComboBox { font-size: 14px; padding: 2px 8px; border: 1px solid #cbd2d9; border-radius: 6px; background: #ffffff; }
            QComboBox::drop-down { width: 26px; border: 0px; }
            QComboBox::down-arrow { width: 10px; height: 10px; }
            QPushButton { background-color: #1a73e8; color: white; padding: 10px 12px; font-size: 14px; font-weight: 700; border: none; border-radius: 8px; }
            QPushButton:hover { background-color: #1669c1; }
        """)

        # Top panel (controls + details)
        top_panel = QWidget()
        top_layout = QVBoxLayout()
        top_layout.setSpacing(10)
        top_panel.setLayout(top_layout)
        top_panel.setStyleSheet("""
            background-color: #ffffff;
            border-radius: 12px;
            padding: 16px;
            border: 1px solid #e4e7eb;
        """)
        main_layout.addWidget(top_panel, stretch=3)

        title = QLabel("🎟️ Ticket Price Predictor")
        title.setAlignment(Qt.AlignLeft)
        title.setStyleSheet("QLabel { font-size: 24px; font-weight: 800; margin-bottom: 4px; }")
        top_layout.addWidget(title)

        status = QLabel(get_status_text())
        status.setStyleSheet("QLabel { font-size: 12px; color: #52606d; }")
        top_layout.addWidget(status)

        # Controls row (compact)
        controls_row = QHBoxLayout()
        controls_row.setSpacing(12)

        self.home_combo = QComboBox(); self.home_combo.setView(QListView())
        self.home_combo.addItem("Select Home Team")
        homes = sorted(self.df["homeTeam"].dropna().unique())
        self.home_combo.addItems(homes)
        self.home_combo.currentIndexChanged.connect(self.update_away_teams)
        
        self.home_combo.setMinimumHeight(50)
        self.home_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.away_combo = QComboBox(); self.away_combo.setView(QListView())
        self.away_combo.addItem("Select Away Team")
        self.away_combo.setMinimumHeight(50)
        self.away_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.predict_button = QPushButton()
        self.predict_button.setText("Run Prediction")
        self.predict_button.clicked.connect(self.get_prediction)
        self.predict_button.setFixedHeight(50)
        self.predict_button.setMinimumWidth(180)
        self.predict_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.predict_button.setStyleSheet(
            "QPushButton { background-color: #1a73e8; color: #ffffff; font-size: 14px; font-weight: 700; "
            "border: none; border-radius: 8px; padding: 8px 14px; }"
            "QPushButton:hover { background-color: #1669c1; }"
        )

        self.fav_button = QPushButton("☆ Favorite")
        self.fav_button.setFixedHeight(50)
        self.fav_button.setMinimumWidth(110)
        self.fav_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.fav_button.setStyleSheet(
            "QPushButton { background-color: #f5f5f5; color: #333; font-size: 14px; font-weight: 700; "
            "border: 1px solid #ccc; border-radius: 8px; padding: 8px 14px; }"
            "QPushButton:hover { background-color: #ffe082; border-color: #f9a825; }"
        )
        self.fav_button.clicked.connect(self.toggle_favorite)

        self.show_favs_button = QPushButton("⭐ My Games")
        self.show_favs_button.setFixedHeight(50)
        self.show_favs_button.setMinimumWidth(120)
        self.show_favs_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.show_favs_button.setStyleSheet(
            "QPushButton { background-color: #fff8e1; color: #6d4c00; font-size: 14px; font-weight: 700; "
            "border: 1px solid #f9a825; border-radius: 8px; padding: 8px 14px; }"
            "QPushButton:hover { background-color: #ffe082; }"
        )
        self.show_favs_button.clicked.connect(self._open_favorites_dialog)

        controls_row.addWidget(self.home_combo, 1)
        controls_row.addWidget(self.away_combo, 1)
        controls_row.addWidget(self.predict_button, 1)
        controls_row.addWidget(self.fav_button, 0)
        controls_row.addWidget(self.show_favs_button, 0)
        top_layout.addLayout(controls_row)

        # Details panel — QTextBrowser supports rich HTML, link clicks, and scrolling natively
        self.details_label = QTextBrowser()
        self.details_label.setOpenLinks(False)
        self.details_label.setStyleSheet(
            "QTextBrowser { background-color: #fafafa; border: 1px solid #e4e7eb; padding: 12px;"
            " font-size: 14px; border-radius: 8px; }"
        )
        self.details_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.details_label.anchorClicked.connect(lambda url: self._load_favorite_by_event_id(url.toString()))
        top_layout.addWidget(self.details_label, stretch=1)

        # Countdown
        self.countdown_label = QLabel(""); self.countdown_label.setTextFormat(Qt.RichText); self.countdown_label.setAlignment(Qt.AlignLeft)
        self.countdown_label.setStyleSheet("QLabel { font-size: 13px; color: #52606d; padding: 2px 0 8px 2px; }")
        top_layout.addWidget(self.countdown_label, stretch=0)

        # Bottom panel (chart)
        chart_panel = QWidget()
        chart_layout = QVBoxLayout()
        chart_layout.setSpacing(8)
        chart_panel.setLayout(chart_layout)
        chart_panel.setStyleSheet("""
            background-color: #ffffff;
            border-radius: 12px;
            padding: 12px;
            border: 1px solid #e4e7eb;
        """)
        main_layout.addWidget(chart_panel, stretch=2)

        # Chart
        self.chart_canvas = FigureCanvas(Figure(constrained_layout=True))
        self.chart_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.chart_canvas.setMinimumHeight(300)
        self.ax = self.chart_canvas.figure.add_subplot(111)
        chart_layout.addWidget(self.chart_canvas, stretch=1)

        # Hover
        self.chart_canvas.mpl_connect("motion_notify_event", self.on_mouse_move)

    # ---------------- Dropdowns ----------------
    def update_away_teams(self):
        selected_home = self.home_combo.currentText()
        if selected_home.startswith("--"):
            self.away_combo.clear(); self.away_combo.addItem("-- Select Away Team --"); return
        df_home = self.df[self.df["homeTeam"] == selected_home].sort_values("startDateEastern")
        seen, ordered = set(), []
        for away in df_home["awayTeam"]:
            if pd.isna(away): continue
            if away not in seen: ordered.append(away); seen.add(away)
        self.away_combo.clear(); self.away_combo.addItem("-- Select Away Team --"); self.away_combo.addItems(ordered)

    # ---------------- Format helpers ----------------
    def _fmt_ampm_no_sec(self, val: str) -> str:
        if val is None or str(val).strip() == "" or str(val).strip().upper() == "TBD": return "TBD"
        s = str(val).strip()
        try:
            t = pd.to_datetime(s).time()
            return datetime.strptime(t.strftime("%H:%M"), "%H:%M").strftime("%I:%M %p").lstrip("0")
        except Exception:
            for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"):
                try:
                    t = datetime.strptime(s, fmt).time()
                    return datetime.strptime(t.strftime("%H:%M"), "%H:%M").strftime("%I:%M %p").lstrip("0")
                except Exception:
                    continue
            return "TBD"

    def _fmt_full_date(self, dt_like) -> str:
        try:
            dt = pd.to_datetime(dt_like); return dt.strftime("%A, %B %d, %Y")
        except Exception:
            return "TBD"

    def _parse_time_hhmm(self, t_str: str):
        if not t_str: return None
        try:
            return pd.to_datetime(str(t_str)).time()
        except Exception:
            for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"):
                try: return datetime.strptime(str(t_str), fmt).time()
                except Exception: continue
            return None

    def _humanize_delta(self, td: pd.Timedelta) -> str:
        total = int(td.total_seconds()); sign = "-" if total < 0 else ""; total = abs(total)
        d = total // 86400; h = (total % 86400) // 3600; m = (total % 3600) // 60; s = total % 60
        parts = []
        if d: parts.append(f"{d}d")
        if h or d: parts.append(f"{h}h")
        parts.append(f"{m}m"); parts.append(f"{s}s")
        return sign + " ".join(parts)

    def _to_eastern(self, ts_like):
        t = pd.to_datetime(ts_like, errors="coerce")
        if pd.isna(t):
            return t
        if ZoneInfo is None:
            return t
        try:
            if t.tzinfo is None:
                return t.tz_localize(ZoneInfo("America/New_York"))
            return t.tz_convert(ZoneInfo("America/New_York"))
        except Exception:
            return t

    def _fmt_time_from_dt(self, dt_like) -> str:
        dt = self._to_eastern(dt_like)
        try:
            if pd.isna(dt):
                return "TBD"
            t = pd.to_datetime(dt).time()
            return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")
        except Exception:
            return "TBD"

    def _format_kickoff(self, row) -> str:
        # Check schedule lookup by event_id/id first
        event_id = row.get("event_id") or row.get("id")
        if event_id is not None:
            ref = self.kickoff_lookup.get(str(event_id))
            if ref:
                for cand in ("kickoffTimeStr",):
                    v = ref.get(cand)
                    if pd.notna(v) and str(v).strip():
                        t = self._parse_time_hhmm(str(v))
                        if t:
                            return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")
                for dt_key in ("startDateEastern", "startDate", "game_date"):
                    v = ref.get(dt_key)
                    if pd.notna(v):
                        dt = self._to_eastern(v)
                        if pd.notna(dt):
                            t = pd.to_datetime(dt).time()
                            if t and not (t.minute == 0 and t.hour in (0, 3, 4, 5)):
                                return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")

        # Fallback: match by teams/date in schedule file
        sched = self._find_schedule_match(row)
        if sched is not None:
            v = sched.get("kickoffTimeStr")
            if pd.notna(v) and str(v).strip():
                t = self._parse_time_hhmm(str(v))
                if t:
                    return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")
            for dt_key in ("startDateEastern", "startDate", "game_date"):
                if dt_key in sched and pd.notna(sched[dt_key]):
                    dt = self._to_eastern(sched[dt_key])
                    if pd.notna(dt):
                        t = pd.to_datetime(dt).time()
                        if t and not (t.minute == 0 and t.hour in (0, 3, 4, 5)):
                            return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")

        # Prefer explicit time fields first (avoid placeholder midnight/3am)
        for cand in ("kickoffTimeStr", "kickoff_time", "time_local", "start_time", "startTime", "startTimeEastern"):
            if cand in row and pd.notna(row[cand]) and str(row[cand]).strip():
                t = self._parse_time_hhmm(str(row[cand]))
                if t:
                    return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")

        # Fall back to datetime fields
        base_dt = None
        for dt_key in ("startDateEastern", "start_date", "startDate", "date_local", "gameDate"):
            if dt_key in row and pd.notna(row[dt_key]):
                base_dt = self._to_eastern(row[dt_key])
                if pd.notna(base_dt):
                    break

        if base_dt is not None and pd.notna(base_dt):
            t = pd.to_datetime(base_dt).time()
            if t and not (t.minute == 0 and t.hour in (0, 3, 4, 5)):
                return datetime.strptime(f"{t.hour:02d}:{t.minute:02d}", "%H:%M").strftime("%I:%M %p").lstrip("0")
        return "TBD"

    # Favorites helpers

    def _favorites_path(self) -> Path:
        return PROJ_DIR / "data" / "permanent" / "favorites.json"

    def _load_favorites(self) -> list:
        import json
        p = self._favorites_path()
        if not p.exists():
            return []
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f).get("favorites", [])
        except Exception:
            return []

    def _save_favorites(self, favs: list) -> None:
        import json
        p = self._favorites_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"favorites": favs}, f, indent=2, default=str)

    def _df_rows_for_eid(self, eid) -> pd.DataFrame:
        """self.df rows whose event_id matches `eid`, tolerant of the float form
        ('7647963.0') the snapshot CSV produces vs the int form favorites.json stores."""
        df = self.df
        if df is None or "event_id" not in getattr(df, "columns", []):
            return pd.DataFrame()
        target = _norm_eid(eid)
        if not target:
            return pd.DataFrame()
        col = df["event_id"]
        num = pd.to_numeric(col, errors="coerce")
        norm = num.astype("Int64").astype("string")
        norm = norm.where(num.notna(), col.astype("string").str.strip())
        return df[norm == target]

    def _resolve_fav_dt(self, fav: dict) -> pd.Timestamp:
        """Best-effort tz-naive kickoff Timestamp for a favorite: prefer a match in
        self.df, fall back to the startDateEastern stored on the favorite. NaT if unknown."""
        eid = _norm_eid(fav.get("event_id", ""))
        match = self._df_rows_for_eid(eid)
        if not match.empty:
            r = match.sort_values("startDateEastern").iloc[0].to_dict()
            dt = pd.to_datetime(self._to_eastern(r.get("startDateEastern")), errors="coerce")
            if pd.notna(dt):
                return dt.tz_localize(None) if getattr(dt, "tzinfo", None) else dt
        raw = fav.get("startDateEastern", "")
        if raw and str(raw) not in ("NaT", ""):
            dt = pd.to_datetime(raw, errors="coerce")
            if pd.notna(dt):
                return dt.tz_localize(None) if getattr(dt, "tzinfo", None) else dt
        return pd.NaT

    def _prune_past_favorites(self) -> list:
        """Drop favorites whose game date is before today and persist the change.
        Favorites with an unknown date are always kept. Returns the surviving list."""
        favs = self._load_favorites()
        today = pd.Timestamp.now().normalize()
        kept, removed = [], 0
        for fav in favs:
            dt = self._resolve_fav_dt(fav)
            if pd.notna(dt) and dt < today:
                removed += 1
            else:
                kept.append(fav)
        if removed:
            self._save_favorites(kept)
        return kept

    def _is_favorited(self, event_id) -> bool:
        target = _norm_eid(event_id)
        return any(_norm_eid(f.get("event_id")) == target for f in self._load_favorites())

    def _update_fav_button(self) -> None:
        if self.fav_button is None:
            return
        event_id = getattr(self, "current_event_id", None)
        if event_id and self._is_favorited(event_id):
            self.fav_button.setText("★ Favorited")
            self.fav_button.setStyleSheet(
                "QPushButton { background-color: #ffe082; color: #333; font-size: 14px; font-weight: 700; "
                "border: 1px solid #f9a825; border-radius: 8px; padding: 8px 14px; }"
                "QPushButton:hover { background-color: #ffd740; }"
            )
        else:
            self.fav_button.setText("☆ Favorite")
            self.fav_button.setStyleSheet(
                "QPushButton { background-color: #f5f5f5; color: #333; font-size: 14px; font-weight: 700; "
                "border: 1px solid #ccc; border-radius: 8px; padding: 8px 14px; }"
                "QPushButton:hover { background-color: #ffe082; border-color: #f9a825; }"
            )

    def toggle_favorite(self) -> None:
        row = getattr(self, "current_row", None)
        event_id = getattr(self, "current_event_id", None)
        if not event_id or not row:
            return
        favs = self._load_favorites()
        target = _norm_eid(event_id)
        if self._is_favorited(event_id):
            favs = [f for f in favs if _norm_eid(f.get("event_id")) != target]
        else:
            favs.append({
                "event_id": target,
                "homeTeam": row.get("homeTeam", ""),
                "awayTeam": row.get("awayTeam", ""),
                "startDateEastern": str(row.get("startDateEastern", "")),
            })
        self._save_favorites(favs)
        self._update_fav_button()

    def _favorite_entries(self) -> list:
        """Prune past favorites, then return display tuples for the survivors,
        sorted by kickoff (unknown dates last).

        Tuple: (game_dt, eid, home, away, date_str, kickoff_str)
        """
        favs = self._prune_past_favorites()
        entries = []
        for fav in favs:
            eid = _norm_eid(fav.get("event_id", ""))
            home = fav.get("homeTeam", "?")
            away = fav.get("awayTeam", "?")
            date_str, kickoff_str = "—", "TBD"
            match = self._df_rows_for_eid(eid)
            game_dt = self._resolve_fav_dt(fav)
            if not match.empty:
                kickoff_str = self._format_kickoff(
                    match.sort_values("startDateEastern").iloc[0].to_dict()
                )
            if pd.notna(game_dt):
                date_str = game_dt.strftime("%a, %b %d, %Y")
            entries.append((game_dt, eid, home, away, date_str, kickoff_str))
        entries.sort(key=lambda x: x[0] if pd.notna(x[0]) else pd.Timestamp.max)
        return entries

    def _favorites_empty_html(self, pad: str) -> str:
        # Distinguish "never favorited anything" from "everything favorited has passed".
        had_any = bool(self._load_favorites())
        msg = (
            "All your favorited games have already passed."
            if had_any
            else "No favorites yet. Run a prediction and click ☆ to save a game."
        )
        return f"<div style='padding:{pad}; color:#555; font-size:14px;'>{msg}</div>"

    def _favorites_items_html(self, entries: list) -> str:
        items = ""
        for _, eid, home, away, date_str, kickoff_str in entries:
            kick_part = (
                f"&nbsp;·&nbsp; {kickoff_str}"
                if kickoff_str and kickoff_str != "TBD"
                else ""
            )
            items += (
                f"<div style='padding:7px 0; border-bottom:1px solid #eee;'>"
                f"<a href='{eid}' style='font-size:15px; font-weight:700; color:#1a73e8; text-decoration:none;'>"
                f"{home} vs {away}</a><br>"
                f"<span style='font-size:12px; color:#666;'>{date_str}{kick_part}</span>"
                f"</div>"
            )
        return items

    def _show_favorites_panel(self):
        entries = self._favorite_entries()
        if not entries:
            self.details_label.setHtml(self._favorites_empty_html("12px"))
            return
        html = (
            "<div style='font-size:15px; line-height:1.5;'>"
            "<h2 style='margin-bottom:4px;'>⭐ My Favorites</h2>"
            "<p style='color:#888; font-size:12px; margin:0 0 6px 0;'>Click a game to load its price chart.</p>"
            f"<div style='margin-top:10px;'>{self._favorites_items_html(entries)}</div>"
            "</div>"
        )
        self.details_label.setHtml(html)

    def _open_favorites_dialog(self):
        """Open favorites in a separate dialog so game details stay visible."""
        entries = self._favorite_entries()
        dlg = QDialog(self)
        dlg.setWindowTitle("⭐ My Favorite Games")
        dlg.resize(520, 480)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        browser = QTextBrowser()
        browser.setOpenLinks(False)
        if not entries:
            browser.setHtml(self._favorites_empty_html("16px"))
        else:
            browser.setHtml(
                "<div style='font-size:15px;line-height:1.5;padding:4px;'>"
                "<h2 style='margin:0 0 4px 0;'>⭐ My Favorites</h2>"
                "<p style='color:#888;font-size:12px;margin:0 0 4px;'>Click a game to load its chart.</p>"
                f"<div style='margin-top:10px;'>{self._favorites_items_html(entries)}</div>"
                "</div>"
            )

        def _on_link(eid):
            dlg.accept()
            self._load_favorite_by_event_id(eid)

        browser.anchorClicked.connect(lambda url: _on_link(url.toString()))
        layout.addWidget(browser)

        close_btn = QPushButton("Close")
        close_btn.setFixedHeight(36)
        close_btn.setStyleSheet(
            "QPushButton { background-color: #e0e0e0; color:#333; font-size:13px; font-weight:600;"
            " border:none; border-radius:6px; padding:4px 16px; }"
            "QPushButton:hover { background-color:#bdbdbd; }"
        )
        close_btn.clicked.connect(dlg.accept)
        layout.addWidget(close_btn)
        dlg.exec_()

    def _load_favorite_by_event_id(self, event_id: str):
        match = self._df_rows_for_eid(event_id)
        if match.empty:
            return
        r = match.sort_values("startDateEastern").iloc[0]
        home = str(r.get("homeTeam", ""))
        away = str(r.get("awayTeam", ""))
        idx = self.home_combo.findText(home)
        if idx >= 0:
            self.home_combo.setCurrentIndex(idx)
        idx2 = self.away_combo.findText(away)
        if idx2 >= 0:
            self.away_combo.setCurrentIndex(idx2)
        self.get_prediction()

    def _fmt_money(self, x) -> str:
        try:
            return f"${float(x):,.2f}"
        except Exception:
            return "—"

    def _fmt_dt(self, ts_like) -> str:
        try:
            ts = self._to_eastern(ts_like)
            if pd.isna(ts):
                return "—"
            return pd.to_datetime(ts).strftime("%A, %B %d, %Y %I:%M %p").lstrip("0").replace(" 0", " ")
        except Exception:
            return "—"

    # ---------------- Prediction & rendering ----------------
    def get_prediction(self):
        try:
            home = self.home_combo.currentText(); away = self.away_combo.currentText()
            if home.startswith("--") or away.startswith("--"):
                self.details_label.setHtml("<b>❌ Please select both a home and away team.</b>"); self.countdown_label.setText(""); return

            match = self.df[(self.df["homeTeam"] == home) & (self.df["awayTeam"] == away)].copy()
            match["startDateEastern"] = self._coerce_datetime(match["startDateEastern"])
            match = match.sort_values("startDateEastern")
            if match.empty:
                self.details_label.setHtml("<b>❌ No prediction found for this matchup.</b>"); self.countdown_label.setText(""); return

            now = pd.Timestamp.now(); upcoming = match[match["startDateEastern"] >= now]
            row = (upcoming.iloc[0] if not upcoming.empty else match.iloc[0]).to_dict()

            self.current_row = row; self.current_event_id = row.get("event_id")

            # Refresh prediction-relevant fields from the most recent snapshot for
            # this event so current_price and win/loss stats are up to date.
            event_id_str = str(row.get("event_id")) if row.get("event_id") is not None else None
            if event_id_str and "event_id" in match.columns and "date_collected" in match.columns:
                event_snaps = match[match["event_id"].astype(str) == event_id_str]
                if not event_snaps.empty:
                    latest = event_snaps.sort_values("date_collected", ascending=False).iloc[0].to_dict()
                    for k in ("lowest_price", "home_last_point_diff_at_snapshot",
                              "away_last_point_diff_at_snapshot", "home_wins_at_snapshot",
                              "home_losses_at_snapshot", "away_wins_at_snapshot",
                              "away_losses_at_snapshot", "homeTeamRank", "awayTeamRank",
                              "isRankedMatchup"):
                        if k in latest and pd.notna(latest.get(k)):
                            row[k] = latest[k]

            # price_prev/price_roll3_mean/price_delta_pct for the online model --
            # without these EVERY _missing flag fires and the prediction collapses
            # toward the (very large) coefficient the model learned for "no price
            # history at all" -- meant to fire only for an event's literal
            # first-ever snapshot. predict_price.py hit this exact bug earlier
            # (see [[pricing-redesign]]); this call site was missed at the time.
            row.update(self._price_history_features(self.current_event_id))
            self.current_row = row

            self.update_countdown_live()
            self._update_fav_button()

            kickoff = pd.to_datetime(row.get("startDateEastern"))
            if pd.notna(kickoff) and kickoff < now:
                # Game is in the past → show text-only lowest price
                self.render_past_lowest(self.current_event_id, kickoff, row)
                return

            if self._row_is_postseason(row):
                # Conf. championship / bowl / CFP: prices only, no model output
                self.render_postseason(self.current_event_id, row)
                return

            # Build trajectory via model (natural timestamps; no snapping)
            self.traj_times, self.traj_prices, self.traj_obs_min, warn = self.build_trajectory(row)
            self.traj_range = self._predicted_range(row)
            if warn: self._set_details_with_warning(row, warn)
            else:    self.render_details(row)

            self.render_chart(self.current_event_id, reuse_axes=False)

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not fetch prediction.\n{e}")

    def _price_history_features(self, event_id) -> dict:
        """price_prev/price_roll3_mean/price_delta_pct for the online model,
        computed from the full per-event snapshot history already cached in
        self._snaps_by_event -- cheap (no reload), and matches the leak-fixed
        definition in train_catboost_min._add_price_history_features (rolling
        stats computed on prices STRICTLY BEFORE the latest snapshot)."""
        out = {"price_prev": np.nan, "price_roll3_mean": np.nan, "price_delta_pct": np.nan}
        if not event_id:
            return out
        ev = self._snaps_by_event.get(str(event_id), pd.DataFrame())
        if ev.empty or "lowest_price" not in ev.columns or "collected_dt" not in ev.columns:
            return out
        s = ev.copy()
        s["lowest_price"] = pd.to_numeric(s["lowest_price"], errors="coerce")
        s["collected_dt"] = pd.to_datetime(s["collected_dt"], errors="coerce")
        s = s.dropna(subset=["lowest_price", "collected_dt"]).sort_values("collected_dt")
        prices = s["lowest_price"].to_numpy()
        if len(prices) < 2:
            return out  # first-ever snapshot -- genuinely no history, leave as NaN
        prev = float(prices[-2])
        out["price_prev"] = prev
        out["price_delta_pct"] = (float(prices[-1]) - prev) / prev if prev else np.nan
        window = prices[max(0, len(prices) - 4):-1]   # up to 3 prices strictly before the latest
        if len(window):
            out["price_roll3_mean"] = float(np.mean(window))
        return out

    def _predicted_range(self, row: dict) -> dict:
        """Price + timing range from the online model (see [[pricing-redesign]]):
        every time-bucket's own model is evaluated for this game and whichever
        bucket predicts the lowest price is "best" -- its own span is a genuinely
        per-game buy-by-when window, its RLS prediction interval is the price range.
        Returns {} if the online model isn't active (CatBoost fallback mode) or the
        game's kickoff can't be resolved -- callers should treat that as "no range
        available" and fall back to the single point estimate, not an error."""
        try:
            from gui.predict_trajectory import get_online_state
            from modeling.online_price_model import predict_price_range_online
            state = get_online_state()
            if state is None:
                return {}
            return predict_price_range_online(row, state, z=1.0)
        except Exception:
            return {}

    def _set_details_with_warning(self, row, warn: str):
        base = self._details_html(row, forecast_min_text="—")
        self.details_label.setHtml(base + f"<div style='margin-top:8px;color:#b00020;'>⚠️ {warn}</div>")

    def render_details(self, row):
        # Predicted floor = minimum of model trajectory
        predicted_min_price = np.nan
        if self.traj_prices:
            predicted_min_price = float(np.nanmin(
                pd.to_numeric(pd.Series(self.traj_prices), errors="coerce")
            ))
        kickoff = pd.to_datetime(row.get("startDateEastern"), errors="coerce")
        if pd.notna(kickoff) and kickoff < pd.Timestamp.now():
            predicted_min_price = np.nan
        self.details_label.setHtml(self._details_html(row, "—", predicted_min_price, pd.NaT))

    def _details_html(self, row, forecast_min_text: str, predicted_min_price=np.nan,
                       predicted_min_time=pd.NaT, concluded: bool = False,
                       postseason: bool = False) -> str:
        game_dt = self._to_eastern(row["startDateEastern"])
        stadium = row.get("stadium", "Unknown Venue")
        kickoff = self._format_kickoff(row)
        opt_time_str = self._fmt_ampm_no_sec(row.get("optimal_purchase_time"))
        opt_date_iso = row.get("optimal_purchase_date", "")
        opt_date_fmt = self._fmt_full_date(opt_date_iso)
        week_str = int(row["week"]) if pd.notna(row.get("week")) else "—"

        # --- Predicted from model (CSV fields) ---
        predicted_price = predicted_min_price if pd.notna(predicted_min_price) else row.get("predicted_lowest_price", np.nan)

        # --- Observed (ever) from CSV or snapshots ---
        observed_price, obs_ts = self._observed_lowest(self.current_event_id, row=row, cutoff_dt=None)

        # --- Most recent snapshot price (most recent non-NaN lowest_price) ---
        current_price, current_price_ts = np.nan, pd.NaT
        ev_id = row.get("event_id")
        if ev_id is not None:
            snap_df = self._snaps_by_event.get(str(ev_id), pd.DataFrame())
            if not snap_df.empty and "collected_dt" in snap_df.columns:
                _s = snap_df.copy()
                _s["lowest_price"] = pd.to_numeric(_s["lowest_price"], errors="coerce")
                _valid = _s[_s["lowest_price"].notna() & _s["collected_dt"].notna()]
                if not _valid.empty:
                    _latest = _valid.sort_values("collected_dt").iloc[-1]
                    current_price = float(_latest["lowest_price"])
                    current_price_ts = _latest["collected_dt"]
        # Fallback to row values if snaps index had no valid price
        if pd.isna(current_price):
            current_price = pd.to_numeric(row.get("lowest_price"), errors="coerce")
            current_price_ts = pd.to_datetime(row.get("collected_dt"), errors="coerce")

        confidence = self._confidence_label(row)
        rec_window = "Post-Kickoff" if forecast_min_text == "Post-Kickoff" else self._recommended_window(predicted_min_time)

        # --- Predicted floor: range (online model) if available, else a single point ---
        best_bucket = (self.traj_range or {}).get("best")

        # Banner if observed < predicted (compare against the low end of the range,
        # when there is one, so the warning matches what's actually displayed).
        # Doesn't apply to a concluded game -- there's no "prediction" to have beaten.
        warn_html = ""
        if not concluded and not postseason:
            try:
                floor_for_warning = best_bucket["price_low"] if best_bucket else predicted_price
                if float(observed_price) < float(floor_for_warning):
                    warn_html = (
                        "<div style='margin:0 0 8px 0; padding:6px 10px; "
                        "background:#fdecea; color:#b00020; border:1px solid #f5c6cb; "
                        "border-radius:6px; font-weight:700;'>"
                        "⚠️ Cheaper price already observed than the model’s predicted minimum."
                        "</div>"
                    )
            except Exception:
                pass

        # A handful of games (~1%) have never had a single valid price snapshot --
        # the model still returns a technically-valid near-$0 range for these (it
        # has nothing else to anchor to), which reads as broken rather than "no
        # data yet". Say that plainly instead.
        no_price_data = pd.isna(current_price) and pd.isna(observed_price)

        if postseason and not concluded:
            floor_color = "#888"
            floor_html = "🏈 Postseason game &mdash; prices tracked only, no prediction"
            buy_window_html = ""
        elif concluded:
            floor_color = "#2e7d32"
            floor_html = f"🏁 Game Concluded &mdash; Final Lowest Price: {self._fmt_money(observed_price)}"
            buy_window_html = ""
        elif best_bucket and no_price_data:
            floor_color = "#888"
            floor_html = "Predicted Floor: no price data yet"
            buy_window_html = ""
        elif best_bucket:
            floor_color = "#6a1b9a"
            floor_html = (
                f"Predicted Floor: {self._fmt_money(best_bucket['price_low'])} "
                f"&ndash; {self._fmt_money(best_bucket['price_high'])}"
            )
            ws, we = best_bucket.get("window_start"), best_bucket.get("window_end")
            buy_window_html = (
                "<div style='margin-top:4px; font-size:13px; color:#444;'>"
                f"<b>Best time to buy:</b> {self._fmt_dt(ws)} &rarr; {self._fmt_dt(we)}"
                "</div>"
            ) if pd.notna(ws) and pd.notna(we) else ""
        else:
            floor_color = "#6a1b9a"
            floor_html = f"Predicted Floor: {self._fmt_money(predicted_price)}"
            buy_window_html = ""

        return f"""
            <div style="font-size: 15px; line-height: 1.6;">
                <h2 style="margin-bottom: 2px;">{row.get('homeTeam','?')} vs {row.get('awayTeam','?')}</h2>

                {warn_html}

                <div style="font-size: 16px; font-weight: 700; color: {floor_color}; margin: 4px 0 4px 0;">
                    {floor_html}
                </div>
                {buy_window_html}

                <div style="margin-top:8px;">
                    <b>Most Recent Price:</b> {self._fmt_money(current_price)}<br>
                    &nbsp;&nbsp;As of:&nbsp;{self._fmt_dt(current_price_ts)}
                </div>

                <div style="margin-top:4px;">
                    <b>Lowest Observed Price:</b> {self._fmt_money(observed_price)}<br>
                    &nbsp;&nbsp;When:&nbsp;{self._fmt_dt(obs_ts)}
                </div>

                <div style="margin-top:10px; padding-top:10px; border-top:1px dashed #ddd;">
                    <b>Game Week:</b> {week_str}<br>
                    <b>Game Date:</b> {game_dt.strftime('%A, %B %d, %Y') if pd.notna(game_dt) else '—'}<br>
                    <b>Kickoff Time:</b> {kickoff}<br>
                    <b>Venue:</b> {stadium}<br>
                </div>
            </div>
        """

    def build_trajectory(self, row: dict):
        """Return (times, prices, obs_min, warn).

        times/prices: model predictions at each time point from now to kickoff
        obs_min: lowest observed price across all snapshots for this event
        """
        from gui.predict_trajectory import predict_for_times
        warn = ""
        event_id = row.get("event_id")
        kickoff = pd.to_datetime(row.get("startDateEastern"))
        now = pd.Timestamp.now()
        if pd.isna(kickoff):
            return [], [], np.nan, "Missing kickoff datetime for this event."
        start = max(now, now.floor("T"))
        end = kickoff
        if end <= start:
            start = end - pd.Timedelta(hours=6)

        # Three-phase time grid:
        #   Phase 1 — now → Aug 1: weekly points
        #   Phase 2 — Aug 1 → kickoff-7d: daily points
        #   Phase 3 — kickoff-7d → kickoff: 4 time-of-day points per day (00/06/12/18)
        season_start = pd.Timestamp(f"{kickoff.year}-08-01")
        pre_final = kickoff - pd.Timedelta(days=7)
        phase1_end = min(season_start, end)
        phase2_end = min(pre_final, end)
        times_list = []

        if start < phase1_end:
            times_list.extend(pd.date_range(start=start, end=phase1_end, freq="W-MON"))
        phase2_start = max(start, season_start)
        if phase2_start < phase2_end:
            times_list.extend(pd.date_range(
                start=phase2_start.normalize(), end=phase2_end.normalize(), freq="D"
            ))
        phase3_start = max(start, pre_final)
        if phase3_start < end:
            bucket_range = pd.date_range(start=phase3_start.normalize(), end=end, freq="6H")
            times_list.extend(bucket_range[bucket_range.hour.isin([0, 6, 12, 18])])

        times_list = sorted(set([start, end] + list(times_list)))
        times = pd.DatetimeIndex(times_list)
        if len(times) < 2:
            times = pd.DatetimeIndex([start, end])

        # Lowest observed price across all snapshots for this event
        obs_min = np.nan
        if event_id is not None:
            ev = self._snaps_by_event.get(str(event_id), pd.DataFrame())
            if not ev.empty:
                obs_prices = pd.to_numeric(ev.get("lowest_price", pd.Series(dtype=float)), errors="coerce")
                if obs_prices.notna().any():
                    obs_min = float(obs_prices.min())

        try:
            prices = predict_for_times(row, list(times))
            return list(times), list(prices), obs_min, warn
        except Exception as e:
            warn = f"Prediction failed: {e}"
            return [], [], obs_min, warn

    # ---------------- Chart + hover interactions ----------------
    def render_chart(self, event_id, reuse_axes: bool = True):
        import matplotlib.dates as mdates
        from matplotlib.transforms import blended_transform_factory

        if reuse_axes and self.ax is not None:
            self.ax.clear(); ax = self.ax
        else:
            self.chart_canvas.figure.clear()
            ax = self.chart_canvas.figure.add_subplot(111)
            self.ax = ax

        # Build daily-average historical prices from snapshots for this event
        event_id = getattr(self, "current_event_id", None)
        hist_tt, hist_yy = pd.Series(dtype="datetime64[ns]"), pd.Series(dtype=float)
        ev = self._snaps_by_event.get(str(event_id), pd.DataFrame()) if event_id is not None else pd.DataFrame()
        if not ev.empty:
            ev = ev.copy()
            if "date_collected" in ev.columns:
                ev["_dt"] = pd.to_datetime(ev["date_collected"], errors="coerce").dt.normalize()
                ev["lowest_price"] = pd.to_numeric(ev["lowest_price"], errors="coerce")
                daily = ev.dropna(subset=["_dt", "lowest_price"]).groupby("_dt")["lowest_price"].mean()
                hist_tt = pd.to_datetime(daily.index)
                hist_yy = daily.values

        if len(hist_tt) == 0:
            ax.set_title("No price history available yet")
            ax.set_xlabel("Date"); ax.set_ylabel("Price ($)")
            self.chart_canvas.draw_idle(); return

        # Plot daily-average observed prices
        ax.plot(hist_tt, hist_yy, linewidth=2.0, color="#1565c0", label="Avg observed price (daily)")
        ax.scatter(hist_tt, hist_yy, s=36, color="#1565c0", alpha=0.9, zorder=5)

        # Observed minimum: a subtle reference line for reading the exact value off
        # the y-axis, PLUS a star right on the point where it actually happened.
        obs_min = getattr(self, "traj_obs_min", np.nan)
        if obs_min is not None and not pd.isna(obs_min) and np.isfinite(float(obs_min)):
            ax.axhline(float(obs_min), linestyle=":", color="#e65100", linewidth=1.2, alpha=0.6)
        if len(hist_yy):
            idx_min = int(np.nanargmin(hist_yy))
            ax.scatter(
                [hist_tt[idx_min]], [hist_yy[idx_min]],
                marker="*", s=420, color="#ffca28", edgecolor="#e65100", linewidth=1.3,
                zorder=6, label=f"Lowest observed: ${hist_yy[idx_min]:,.0f} on {hist_tt[idx_min].strftime('%b %d')}",
            )

        # Predicted floor reference line (min of model trajectory)
        if self.traj_prices:
            floor = float(np.nanmin(pd.to_numeric(pd.Series(self.traj_prices), errors="coerce")))
            if np.isfinite(floor):
                ax.axhline(floor, linestyle="--", color="#c62828", linewidth=1.5,
                           label=f"Predicted floor: ${floor:,.0f}", alpha=0.85)

        # X-axis: weekly labels
        x_min = hist_tt.min().normalize()
        x_max = hist_tt.max().normalize() + pd.Timedelta(days=1)
        ax.set_xlim(x_min, x_max)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
        ax.tick_params(axis="x", which="major", labelsize=9, pad=4, bottom=True, labelbottom=True)

        # Gridlines
        ax.grid(True, which="major", axis="both", alpha=0.28)

        ax.set_xlabel("Date"); ax.set_ylabel("Price ($)")
        ax.legend(loc="best")

        # Autoscale Y
        ax.relim(); ax.autoscale(axis='y', tight=False)

        # Month separators and labels
        trans = blended_transform_factory(ax.transData, ax.get_xaxis_transform())
        months = pd.date_range(x_min, x_max, freq="MS")
        for m in months:
            ax.axvline(m, color="gray", linestyle="--", alpha=0.65, linewidth=1.0, zorder=0)
            ax.text(
                m, -0.25, m.strftime("%b"),
                ha="center", va="top", fontsize=12, fontweight="bold", color="gray",
                transform=trans, clip_on=False,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.95),
                zorder=5
            )

        # Title -- flag concluded games plainly rather than calling stale data a "forecast"
        row_ref = getattr(self, "current_row", {})
        home = row_ref.get("homeTeam", "?"); away = row_ref.get("awayTeam", "?")
        kickoff_dt = pd.to_datetime(row_ref.get("startDateEastern"), errors="coerce")
        concluded = pd.notna(kickoff_dt) and kickoff_dt < pd.Timestamp.now()
        subtitle = "🏁 Game Concluded" if concluded else "Price Forecast"
        ax.set_title(f"{home} vs {away} — {subtitle}", fontsize=12, fontweight="bold")

        # Keep series for hover
        self._tt_series = pd.Series(hist_tt).reset_index(drop=True)
        self._yy_series = pd.Series(hist_yy).reset_index(drop=True)
        self.playhead_line = None
        self.playhead_marker = None
        if self.hover_annot is not None:
            self.hover_annot.set_visible(False)

        # **Critical fix:** disable constrained layout and add padding
        self.chart_canvas.figure.set_constrained_layout(False)
        self.chart_canvas.figure.subplots_adjust(bottom=0.1)

        self.chart_canvas.draw_idle()


    def _update_title_and_marker(self, idx: int):
        idx = max(0, min(idx, len(self._tt_series)-1))
        ts = self._tt_series.iloc[idx]; pr = float(self._yy_series.iloc[idx])
        bucket = tod_bucket(ts.hour)
        title = f"Forecasted Price: ${pr:,.2f} — {ts.strftime('%a %b %d, %Y')} ({bucket})"
        self.ax.set_title(title)

        if self.playhead_line is not None: self.playhead_line.set_xdata([ts])
        if self.playhead_marker is not None:
            self.playhead_marker.set_xdata([ts]); self.playhead_marker.set_ydata([pr])

        self.ax.relim(); self.ax.autoscale(axis='y', tight=False)
        self.chart_canvas.draw_idle()

    def on_mouse_move(self, event):
        if event.inaxes != self.ax or self._tt_series is None:
            if self.hover_annot:
                self.hover_annot.set_visible(False); self.chart_canvas.draw_idle()
            return
        xdata = event.xdata
        if xdata is None: return
        xs = mdates.date2num(self._tt_series.dt.to_pydatetime())
        idx = int(np.argmin(np.abs(xs - xdata)))
        ts = self._tt_series.iloc[idx]; pr = float(self._yy_series.iloc[idx])

        # within ~4 hours of a point (since spacing is 6h)
        if abs(xs[idx] - xdata) < (1.0/6.0):
            self.hover_annot.xy = (ts, pr)
            self.hover_annot.set_text(f"${pr:,.2f}\n{tod_bucket(ts.hour)}")
            self.hover_annot.set_visible(True)
            self._update_title_and_marker(idx)
            self.chart_canvas.draw_idle()
        else:
            if self.hover_annot.get_visible():
                self.hover_annot.set_visible(False); self.chart_canvas.draw_idle()

    # ---------------- Past game text-only summary ----------------
    def render_past_lowest(self, event_id, kickoff: pd.Timestamp, row: dict):
        """Concluded game: show the real price-history chart (not a live model
        prediction -- there's nothing left to forecast) with the lowest point
        starred, plus the final lowest price in place of "Predicted Floor"."""
        observed_price, _obs_ts = self._observed_lowest(event_id, row=row, cutoff_dt=None)

        # Clear any prediction state left over from a previously-selected (future)
        # game -- render_chart/_details_html read these directly, and a concluded
        # game has no live prediction of its own to show.
        self.traj_times, self.traj_prices, self.traj_range = [], [], {}
        self.traj_obs_min = observed_price

        self.render_chart(event_id, reuse_axes=False)
        self.details_label.setHtml(self._details_html(row, forecast_min_text="—", concluded=True))

    def render_postseason(self, event_id, row: dict):
        """Upcoming postseason game: real price history only. The model is trained
        on regular-season games, so no floor/range/buy window is shown."""
        observed_price, _obs_ts = self._observed_lowest(event_id, row=row, cutoff_dt=None)
        self.traj_times, self.traj_prices, self.traj_range = [], [], {}
        self.traj_obs_min = observed_price
        self.countdown_label.setText("")
        self.render_chart(event_id, reuse_axes=False)
        self.details_label.setHtml(self._details_html(row, forecast_min_text="—", postseason=True))

    def _observed_from_snapshots(self, event_id, cutoff_dt=None):
        try:
            df = self._snaps_by_event.get(str(event_id) if event_id is not None else "", pd.DataFrame()).copy()
            if df.empty:
                return (np.nan, pd.NaT)
            df["collected_dt"] = pd.to_datetime(df.get("collected_dt"), errors="coerce")
            df["lowest_price"] = pd.to_numeric(df.get("lowest_price"), errors="coerce")
            if cutoff_dt is not None and df["collected_dt"].notna().any():
                df = df[df["collected_dt"] <= cutoff_dt]
            if df["lowest_price"].notna().any():
                idx = df["lowest_price"].idxmin()
                return (df.loc[idx, "lowest_price"], df.loc[idx, "collected_dt"])
        except Exception:
            return (np.nan, pd.NaT)
        return (np.nan, pd.NaT)

    def _observed_lowest(self, event_id, row=None, cutoff_dt=None):
        observed_price = np.nan
        obs_ts = pd.NaT
        if row is not None:
            observed_price = pd.to_numeric(row.get("observed_lowest_price_num", np.nan), errors="coerce")
            obs_ts = row.get("observed_lowest_dt_parsed", pd.NaT)
            if pd.isna(obs_ts) and "observed_lowest_dt" in row:
                obs_ts = pd.to_datetime(row.get("observed_lowest_dt"), errors="coerce")
        if (pd.isna(observed_price) or pd.isna(obs_ts)) and event_id:
            snap_price, snap_dt = self._observed_from_snapshots(event_id, cutoff_dt=cutoff_dt)
            if pd.isna(observed_price) and pd.notna(snap_price):
                observed_price = snap_price
            if pd.isna(obs_ts) and pd.notna(snap_dt):
                obs_ts = snap_dt
        if pd.isna(observed_price) and row is not None:
            for k in ("actual_lowest_price", "observed_lowest_price", "final_lowest_price"):
                if k in row and pd.notna(row[k]):
                    try:
                        observed_price = float(row[k])
                        break
                    except Exception:
                        continue
        return observed_price, obs_ts

    # ---------------- Live countdown ----------------
    def update_countdown_live(self):
        if not self.current_row: return
        opt_date_iso = self.current_row.get("optimal_purchase_date", "")
        parsed_time = self._parse_time_hhmm(self.current_row.get("optimal_purchase_time"))
        if not opt_date_iso or not parsed_time: self.countdown_label.setText(""); return
        opt_dt = pd.to_datetime(f"{opt_date_iso} {parsed_time.strftime('%H:%M:%S')}", errors="coerce")
        if pd.isna(opt_dt): self.countdown_label.setText(""); return
        now_dt = pd.Timestamp.now(); delta = opt_dt - now_dt; human = self._humanize_delta(delta)
        html = '<div style="font-weight:700; color:#c62828;">PAST OPTIMAL DATE</div>' if delta.total_seconds() < 0 else f'<div style="color:#2e7d32;">Countdown to Optimal Ticket Price: {human}</div>'
        self.countdown_label.setText(html)

# =========================================================

def main():
    app = QApplication(sys.argv)
    win = TicketApp(); win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
