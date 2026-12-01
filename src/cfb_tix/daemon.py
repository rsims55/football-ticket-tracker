from __future__ import annotations

import argparse
import ctypes
import datetime
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from platformdirs import user_log_dir
from zoneinfo import ZoneInfo


# Optional Sync Disable
def _sync_disabled() -> bool:
    """
    Sync is DISABLED by default.
    Enable it explicitly with CFB_TIX_ENABLE_SYNC=1, or disable with CFB_TIX_DISABLE_SYNC=1,
    or by creating a sentinel file .cfb_tix.NOSYNC in the repo root.
    """
    if os.getenv("CFB_TIX_ENABLE_SYNC", "0") == "1":
        return False
    if os.getenv("CFB_TIX_DISABLE_SYNC", "1") == "1":
        return True
    try:
        repo = detect_paths().repo_root
        if (repo / ".cfb_tix.NOSYNC").exists():
            return True
    except Exception:
        pass
    return True


# Sync mode switch (default 'perjob', alternative 'twice_daily')
def _sync_mode() -> str:
    return os.getenv("CFB_TIX_SYNC_MODE", "perjob").strip().lower()


# Paths and logging

APP_NAME = "cfb-tix"
TZ = ZoneInfo("America/New_York")


@dataclass
class Paths:
    repo_root: Path
    app_root: Path
    logs_dir: Path
    log_file: Path
    py_exe: Path


def detect_paths() -> Paths:
    """Resolve paths whether running from source or from installed copy."""
    here = Path(__file__).resolve()
    # Source layout: .../src/cfb_tix/daemon.py -> repo_root has pyproject.toml
    repo: Optional[Path] = None
    for i in range(1, 6):
        p = here.parents[i]
        if (p / "pyproject.toml").exists():
            repo = p
            break
    if repo is None:
        # Fallback to LocalAppData layout if pyproject isn't found
        repo = Path(os.getenv("LOCALAPPDATA", "")) / APP_NAME / "app"

    # Use appauthor=False so we DON'T get the doubled "cfb-tix\\cfb-tix\\Logs"
    logs_dir = Path(user_log_dir(APP_NAME, appauthor=False))
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "cfb_tix.log"
    return Paths(
        repo_root=repo,
        app_root=repo,      # app_root == repo_root for this project
        logs_dir=logs_dir,
        log_file=log_file,
        py_exe=Path(sys.executable),
    )


def setup_logging(log_file: Path) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        root.addHandler(fh)


# Single-instance lock
_LOCKFILE_PATH: Path | None = None


def _pid_is_alive(pid: int) -> bool:
    """Return True if a process with this PID is currently running (Windows-safe)."""
    import ctypes
    SYNCHRONIZE = 0x00100000
    handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if handle == 0:
        return False
    # WaitForSingleObject with timeout 0: WAIT_OBJECT_0 (0) means process exited
    result = ctypes.windll.kernel32.WaitForSingleObject(handle, 0)
    ctypes.windll.kernel32.CloseHandle(handle)
    return result != 0  # non-zero (WAIT_TIMEOUT=258) means still running


def _acquire_lock(paths: Paths) -> bool:
    """Prevent multiple daemon instances: create an exclusive lock file.

    If a stale lock exists (PID no longer running), it is removed and the
    lock is re-acquired so restarts after a crash don't block startup.
    """
    global _LOCKFILE_PATH
    lock_path = paths.logs_dir / "daemon.lock"

    # Staleness check: if lock exists, verify the stored PID is still alive
    if lock_path.exists():
        try:
            stored_pid = int(lock_path.read_text(encoding="utf-8").strip())
            if _pid_is_alive(stored_pid):
                logging.info(
                    "Another daemon instance is running (PID %d, lock present). Exiting.",
                    stored_pid,
                )
                return False
            else:
                logging.warning(
                    "Stale lock file found (PID %d is dead); removing and taking over.",
                    stored_pid,
                )
                lock_path.unlink(missing_ok=True)
        except Exception as e:
            logging.warning("Could not read stale lock file (%s); removing it.", e)
            lock_path.unlink(missing_ok=True)

    try:
        # O_EXCL ensures failure if file already exists (race-safe)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")
        _LOCKFILE_PATH = lock_path
        logging.info("Acquired daemon lock: %s (PID %d)", lock_path, os.getpid())
        return True
    except FileExistsError:
        logging.info(
            "Another daemon instance appears to be running (lock present). Exiting."
        )
        return False
    except Exception as e:
        logging.warning("Could not create lock file (%s); continuing without lock.", e)
        return True  # fallback: don't block startup if filesystem oddity


def _release_lock():
    """Remove the lock file on shutdown."""
    global _LOCKFILE_PATH
    try:
        if _LOCKFILE_PATH and _LOCKFILE_PATH.exists():
            _LOCKFILE_PATH.unlink(missing_ok=True)
            logging.info("Released daemon lock: %s", _LOCKFILE_PATH)
    except Exception:
        pass


# Helpers

def notify(title: str, msg: str) -> None:
    """Best-effort user notification (non-blocking)."""
    import threading
    def _notify() -> None:
        try:
            if sys.platform == "win32":
                MB_TOPMOST = 0x00040000
                ctypes.windll.user32.MessageBoxW(0, msg, title, 0x00000040 | MB_TOPMOST)
            elif sys.platform.startswith("linux"):
                subprocess.run(["notify-send", title, msg], check=False)
        except Exception:
            pass
    threading.Thread(target=_notify, daemon=True).start()


def _popen(cmd: list[str], cwd: Optional[Path] = None) -> tuple[int, str]:
    """Run a process and return (exitcode, combined_output)."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        shell=False,
    )
    out, _ = proc.communicate()
    return proc.returncode, out


# Safe push-only git helpers

def _run_git(args: list[str], cwd: Path, check: bool = True) -> tuple[int, str, str]:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.returncode, proc.stdout, proc.stderr


def _detect_upstream(repo: Path) -> str | None:
    try:
        _, out, _ = _run_git(
            ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], cwd=repo
        )
        return out.strip()
    except Exception:
        return None


def _commit_if_dirty(
    repo_root: Path, label: str, scope: list[str] | None = None
) -> bool:
    """
    Stage and commit changes within 'scope' only (default: data/** and models/**).
    Returns True if a commit was created.
    """
    scope = scope or ["data", "models"]
    # Stage only whitelisted paths that exist
    existing = [str((repo_root / p)) for p in scope if (repo_root / p).exists()]
    if not existing:
        return False

    _run_git(["add", "--", *existing], cwd=repo_root, check=False)

    _, status, _ = _run_git(["status", "--porcelain"], cwd=repo_root, check=False)
    if not status.strip():
        return False

    # Allow exact manual message override
    custom = os.getenv("CFB_TIX_COMMIT_MESSAGE")
    msg = custom if custom else f"automated snapshot sync ({label})"

    _run_git(["commit", "-m", msg], cwd=repo_root, check=False)
    return True


def _git_sync_push_only(repo: Path, label: str) -> None:
    """
    Push-only sync:
      - fetch to inspect remote state
      - if local is ahead: push
      - if remote is ahead or diverged: SKIP (never pulling), log a warning
    """
    upstream = _detect_upstream(repo)
    if not upstream:
        logging.warning(
            "[%s] No upstream tracking branch set; skipping push."
            " (Run 'git push -u origin <branch>')",
            label,
        )
        return

    _run_git(["fetch", "--quiet"], cwd=repo, check=False)

    # Compare ahead/behind
    try:
        _, out, _ = _run_git(
            ["rev-list", "--left-right", "--count", f"{upstream}...HEAD"],
            cwd=repo,
            check=False,
        )
        behind, ahead = [int(x) for x in out.strip().split()]
    except Exception:
        behind, ahead = 0, 0

    if behind > 0 and ahead == 0:
        logging.warning(
            "[%s] Remote is ahead by %d commit(s). Push skipped (never pulling).",
            label,
            behind,
        )
        return
    if behind > 0 and ahead > 0:
        logging.warning(
            "[%s] Branch diverged (ahead=%d, behind=%d). Push skipped (never pulling).",
            label,
            ahead,
            behind,
        )
        return
    if ahead == 0:
        logging.info("[%s] Nothing to push.", label)
        return

    try:
        _run_git(["push"], cwd=repo, check=True)
        logging.info("[%s] Pushed %d commit(s).", label, ahead)
        _record_push_success(label)
    except Exception as e:
        logging.error("[%s] Push failed: %s", label, e)
        _record_push_failure(label, str(e))


# Failure alert throttling
#
# Each failed push used to pop its own message box. During a network outage
# (e.g. "Could not resolve host: github.com", Nov 12-20 2026) that meant ~40
# popups a day -- while the scraper failures that actually lost data went
# unreported. Now every alert source (git push, each pipeline job) goes
# through one keyed throttle:
#   - stay quiet until the problem has persisted (network errors: _NETWORK_GRACE;
#     job failures: 2 consecutive failed runs) so one-off blips don't alert
#   - then at most one alert per _REALERT_EVERY per key while it keeps failing
#   - one "recovered" notice once it works again, if we alerted

import threading as _threading

_NETWORK_ERROR_MARKERS = (
    "could not resolve host",
    "failed to connect",
    "could not connect to server",
    "timed out",
    "connection reset",
    "connection was reset",
    "network is unreachable",
    "ssl_connect",
    "unable to access",
    "nameresolutionerror",
    "getaddrinfo failed",
    "max retries exceeded",
)
_NETWORK_GRACE = datetime.timedelta(hours=2)
_REALERT_EVERY = datetime.timedelta(hours=12)

_alert_lock = _threading.Lock()
_alert_state: dict[str, dict] = {}


def _is_network_error(err: str) -> bool:
    low = err.lower()
    return any(m in low for m in _NETWORK_ERROR_MARKERS)


def _record_failure(key: str, title: str, describe, err: str, min_failures: int = 1) -> None:
    """Record a failure for `key`; notify only if it has persisted and we
    haven't alerted for it recently. `describe(failures, hours, network)`
    builds the popup text."""
    now = datetime.datetime.now()
    network = _is_network_error(err)
    with _alert_lock:
        st = _alert_state.setdefault(
            key, {"first_failure": None, "last_alert": None, "failures": 0}
        )
        if st["first_failure"] is None:
            st["first_failure"] = now
        st["failures"] += 1
        failing_for = now - st["first_failure"]
        failures = st["failures"]

        if failures < min_failures:
            return
        if network and failing_for < _NETWORK_GRACE:
            return  # likely a transient blip; stay quiet
        if st["last_alert"] is not None and now - st["last_alert"] < _REALERT_EVERY:
            return  # already alerted for this outage recently
        st["last_alert"] = now

    msg = describe(failures, failing_for.total_seconds() / 3600, network)
    notify(title, msg + "\nYou won't be alerted about this again for 12h.")


def _record_success(key: str, title: str, msg: str) -> None:
    with _alert_lock:
        st = _alert_state.pop(key, None)
    if not st:
        return
    logging.info("[%s] Recovered after %d failed attempt(s).", key, st["failures"])
    if st["last_alert"] is not None:
        notify(title, msg)


def _record_push_failure(label: str, err: str) -> None:
    def describe(failures: int, hours: float, network: bool) -> str:
        if network:
            return (
                f"Can't reach GitHub (network/DNS) — {failures} push attempt(s) "
                f"failed over {hours:.1f}h.\nCommits are saved locally and will "
                "push automatically once the connection is back."
            )
        return (
            f"git push failed ({label}) — {failures} attempt(s) over {hours:.1f}h."
            "\nSee daemon log."
        )

    _record_failure("git_push", "CFB-Tix sync failed", describe, err)


def _record_push_success(label: str) -> None:
    _record_success("git_push", "CFB-Tix sync recovered", "git push is working again.")


# Scripts that record their outcome in data/permanent/pipeline_status.json
# (via utils.status.write_status). For these, a "failed" status written during
# the run counts as a failure even if the process exited 0 -- e.g.
# daily_snapshot.py exits cleanly with "No snapshot CSV produced." when it
# can't reach the ticket site.
_SCRIPT_STATUS_KEYS = {
    "daily_snapshot.py": "daily_snapshot",
    "weekly_update.py": "weekly_update",
    "train_catboost_min.py": "model_train",
    "predict_price.py": "predict_price",
}


def _script_failure(script_rel: str, cwd: Path, started: datetime.datetime, rc: int) -> str | None:
    """Return a failure description for this run, or None if it succeeded."""
    if rc != 0:
        return f"exited with code {rc}"
    key = _SCRIPT_STATUS_KEYS.get(Path(script_rel).name)
    if not key:
        return None
    try:
        import json
        status_path = cwd / "data" / "permanent" / "pipeline_status.json"
        entry = json.loads(status_path.read_text(encoding="utf-8")).get(key) or {}
        updated = datetime.datetime.strptime(entry.get("updated_at", ""), "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None  # can't tell; don't raise false alarms
    if updated < started.replace(microsecond=0):
        return None  # status not written by this run
    if entry.get("status") == "failed":
        return str(entry.get("detail") or "status: failed")
    return None


def _record_job_result(script_rel: str, failure: str | None) -> None:
    name = Path(script_rel).stem
    key = f"job:{name}"
    if failure is None:
        _record_success(key, f"CFB-Tix {name} recovered", f"{name} is running successfully again.")
        return
    logging.error("[%s] Job failed: %s", name, failure)

    def describe(failures: int, hours: float, network: bool) -> str:
        cause = "Network/DNS problem — can't reach the internet.\n" if network else ""
        return (
            f"{name} has failed {failures} run(s) in a row over {hours:.1f}h.\n"
            f"{cause}Last error: {failure[:200]}"
        )

    _record_failure(key, f"CFB-Tix {name} failing", describe, failure, min_failures=2)

    # Offline? Queue the job to re-run once the connection is back. Checked
    # directly because scripts often swallow the network cause (daily_snapshot
    # just reports "No snapshot CSV produced.").
    catchup = _CATCHUP_JOBS.get(Path(script_rel).name)
    if catchup and (_is_network_error(failure) or not _internet_ok()):
        with _catchup_lock:
            if catchup[1] not in _pending_catchup:
                logging.warning("[catchup] Offline — %s queued to re-run on reconnect.", catchup[1])
            _pending_catchup[catchup[1]] = catchup[0]


# Catch-up after reconnect
#
# Script that failed -> (run order, job function to re-run). A failed near-term
# scrape queues the full daily snapshot (a superset). Each job is queued at most
# once no matter how many runs failed, so a long outage = one catch-up pass.
_CATCHUP_JOBS = {
    "weekly_update.py": (0, "job_weekly_update"),
    "daily_snapshot.py": (1, "job_daily_snapshot"),
    "train_catboost_min.py": (2, "job_train_model"),
    "predict_price.py": (2, "job_train_model"),
    "evaluate_predictions.py": (3, "job_evaluate_predictions"),
}
_catchup_lock = _threading.Lock()
_pending_catchup: dict[str, int] = {}

# One lock per script so a catch-up run never overlaps a scheduled run of the
# same script (they'd both rewrite the same CSVs).
_script_locks: dict[str, _threading.Lock] = {}
_script_locks_guard = _threading.Lock()


def _script_lock(script_rel: str) -> _threading.Lock:
    with _script_locks_guard:
        return _script_locks.setdefault(Path(script_rel).name, _threading.Lock())


def _internet_ok(timeout: float = 5.0) -> bool:
    import socket
    for host in ("github.com", "www.google.com"):
        try:
            socket.create_connection((host, 443), timeout=timeout).close()
            return True
        except OSError:
            continue
    return False


def job_catchup_watch(paths: Paths) -> None:
    """Every few minutes: if jobs are waiting on the network and it's back, run them."""
    with _catchup_lock:
        if not _pending_catchup:
            return
    if not _internet_ok():
        return
    with _catchup_lock:
        pending = sorted(_pending_catchup.items(), key=lambda kv: kv[1])
        _pending_catchup.clear()
    names = [n for n, _ in pending]
    logging.info("[catchup] Connection restored — re-running: %s", ", ".join(names))
    for name, _ in pending:
        if name == "job_daily_snapshot" and _script_lock("daily_snapshot.py").locked():
            logging.info("[catchup] %s skipped — a scrape is already running.", name)
            continue
        try:
            globals()[name](paths)
        except Exception:
            logging.exception("[catchup] %s failed", name)
    logging.info("[catchup] Done.")


# Child env

def _child_env_for_repo(paths: Paths) -> dict:
    """Environment for child scripts: repo-locked and with src on PYTHONPATH."""
    env = os.environ.copy()
    # Force repo-lock defaults unless caller explicitly overrides
    env.setdefault("REPO_DATA_LOCK", "1")
    env.setdefault("REPO_ALLOW_NON_REPO_OUT", "0")
    # Full run by default — override with DAILY_TEST_MODE=1 for 3-team test runs
    env.setdefault("DAILY_TEST_MODE", "0")
    # Season year for every child script: Jan/Feb (bowls, CFP title game) belong to
    # the previous season. Without this, scripts default to the calendar year and
    # would roll to next season's (nonexistent) schedule on Jan 1.
    # Same rule as utils.postseason.current_season_year.
    _now = datetime.datetime.now()
    env.setdefault("SEASON_YEAR", str(_now.year if _now.month >= 3 else _now.year - 1))
    # Force UTF-8 output on Windows (prevents crashes from emoji in print statements)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Helpful for scripts that import via repo/src
    src_dir = str(paths.repo_root / "src")
    existing = env.get("PYTHONPATH", "")
    if src_dir not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (src_dir + (os.pathsep + existing if existing else ""))
    return env


def run_py_script(script_rel: str, cwd: Path, env: Optional[dict] = None) -> int:
    """Run a Python script via the current interpreter."""
    script = cwd / script_rel
    if not script.exists():
        logging.info("Script missing, skipping: %s", script_rel)
        return 0
    cmd = [sys.executable, str(script)]
    logging.info("Running: %s", " ".join(cmd))
    try:
        with _script_lock(script_rel):
            started = datetime.datetime.now()
            cp = subprocess.run(cmd, cwd=str(cwd), env=env or os.environ.copy())
    except Exception as e:
        logging.exception("Error running %s: %s", script_rel, e)
        notify("CFB-Tix job failed", f"{script_rel}\n{e}")
        return 1
    try:
        _record_job_result(script_rel, _script_failure(script_rel, cwd, started, cp.returncode))
    except Exception:
        logging.exception("[%s] failure check errored", script_rel)
    return cp.returncode


# Sync orchestration (push-only; optional release sync guarded)

def do_sync(paths: Paths, label: str) -> None:
    """
    Push-only sync for daemon jobs.
    Disabled by default unless CFB_TIX_ENABLE_SYNC=1 (or sentinel removed/var toggled).
    Commits only whitelisted paths (default: data,models). Never pulls.
    Optional GitHub Release asset sync can be enabled with CFB_TIX_USE_RELEASE_SYNC=1.
    """
    if _sync_disabled():
        logging.info(
            "[%s] sync skipped (sync disabled by default; set CFB_TIX_ENABLE_SYNC=1 to allow)",
            label,
        )
        return

    repo = paths.repo_root
    scope_env = os.getenv("CFB_TIX_COMMIT_SCOPE", "data,models")
    scope = [s.strip() for s in scope_env.split(",") if s.strip()]

    # Commit scoped changes, if any
    made_commit = _commit_if_dirty(repo, label, scope=scope)
    if not made_commit:
        logging.info("[%s] No changes to commit in scope: %s", label, scope)

    # Optional: release asset sync (guarded)
    if os.getenv("CFB_TIX_USE_RELEASE_SYNC", "0") == "1":
        try:
            # Prefer src path if available, otherwise package import
            try:
                from src.cfb_tix.windows.data_sync import pull_then_push  # type: ignore
            except Exception:
                from cfb_tix.windows.data_sync import pull_then_push  # type: ignore
            updated, pushed = pull_then_push(verbose=False)
            logging.info(
                "[%s] release sync -> updated=%s, pushed=%s", label, updated, pushed
            )
        except Exception as e:
            logging.info("[%s] release sync unavailable or failed: %s", label, e)

    # Push-only; never pull
    _git_sync_push_only(repo, label)


# Jobs

def job_daily_snapshot(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/builders/daily_snapshot.py", paths.app_root, env=env)
        # Update the online price model (Stage 2 of the pricing redesign) BEFORE the
        # favorites report/alerts, so they read the freshest state. NOT wired into
        # job_near_term_snapshot below (every ~2h) -- online_price_update.py currently
        # reloads + re-enriches the full multi-season snapshot history every run
        # (~10-20 min), which is fine at this job's ~4x/day cadence but too heavy to
        # run every 2 hours until that load path is narrowed to just recently-touched
        # events. See [[pricing-redesign]] in project memory.
        run_py_script("src/modeling/online_price_update.py", paths.app_root, env=env)
        # Send favorites report after each snapshot (silently skips if no favorites)
        run_py_script("src/reports/favorites_report.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "daily_snapshot")
        else:
            logging.info("[daily_snapshot] per-job sync skipped (twice_daily mode)")


def job_near_term_snapshot(paths: Paths) -> None:
    """Scrape only teams with a game kicking off within 7 days (fast, runs every 2 hours)."""
    env = _child_env_for_repo(paths)
    env["NEAR_TERM_ONLY"] = "1"
    try:
        run_py_script("src/builders/daily_snapshot.py", paths.app_root, env=env)
        run_py_script("src/reports/favorites_report.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "daily_snapshot")
        else:
            logging.info("[near_term_snapshot] per-job sync skipped (twice_daily mode)")


def job_train_model(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/modeling/train_catboost_min.py", paths.app_root, env=env)
        # Run predictions immediately after training so they always use the fresh model.
        run_py_script("src/modeling/predict_price.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "train_model")
        else:
            logging.info("[train_model] per-job sync skipped (twice_daily mode)")


def job_predict_price(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/modeling/predict_price.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "predict_price")
        else:
            logging.info("[predict_price] per-job sync skipped (twice_daily mode)")


def job_weekly_update(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        # Prefer your current location: src/preparation/weekly_update.py
        if (paths.app_root / "src/preparation/weekly_update.py").exists():
            run_py_script("src/preparation/weekly_update.py", paths.app_root, env=env)
        elif (paths.app_root / "src/builders/weekly_update.py").exists():
            run_py_script("src/builders/weekly_update.py", paths.app_root, env=env)
        else:
            # Last resort (older report generator)
            run_py_script(
                "src/reports/generate_weekly_report.py", paths.app_root, env=env
            )
        # Note: weekly_update.py already calls save_completed_fbs_games and
        # RankingsApiFetcher internally — no separate results_fetcher call needed here.
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "weekly_update")
        else:
            logging.info("[weekly_update] per-job sync skipped (twice_daily mode)")


def job_annual_setup(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/builders/annual_setup.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "annual_setup")
        else:
            logging.info("[annual_setup] per-job sync skipped (twice_daily mode)")


def job_daily_pull_push(paths: Paths) -> None:
    try:
        do_sync(paths, "daily_pull_push")
    except Exception as e:
        logging.warning("Daily pull/push failed: %s", e)


# Evening push job
def job_evening_pull_push(paths: Paths) -> None:
    try:
        do_sync(paths, "evening_pull_push")
    except Exception as e:
        logging.warning("Evening pull/push failed: %s", e)


def job_hourly_sync(paths: Paths) -> None:
    try:
        do_sync(paths, "hourly_sync")
    except Exception as e:
        logging.warning("Hourly sync failed: %s", e)


# Optional: run evaluation after predictions (enable schedule if desired)
def job_evaluate_predictions(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/modeling/evaluate_predictions.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "evaluate_predictions")
        else:
            logging.info("[evaluate_predictions] per-job sync skipped")


def job_weekly_report(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/reports/generate_weekly_report.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "generate weekly report")
        else:
            logging.info("[generate weekly report] per-job sync skipped")


def job_send_report(paths: Paths) -> None:
    env = _child_env_for_repo(paths)
    try:
        run_py_script("src/reports/send_email.py", paths.app_root, env=env)
    finally:
        if _sync_mode() == "perjob":
            do_sync(paths, "send report")
        else:
            logging.info("[sendreport] per-job sync skipped")


# Randomized snapshot scheduling

import random as _random


def _hours_to_nearest_game(paths: Paths, tz) -> float:
    """Return hours until the nearest upcoming game kickoff, or inf if none found."""
    import glob as _glob
    import re as _re
    pattern = str(paths.repo_root / "data" / "weekly" / "full_*_schedule.csv")
    files = sorted(_glob.glob(pattern), key=lambda p: Path(p).stat().st_mtime, reverse=True)
    if not files:
        return float("inf")
    try:
        import pandas as _pd
        df = _pd.read_csv(files[0], usecols=lambda c: c in ("startDateEastern", "startTimeTBD"), low_memory=False)
        if "startDateEastern" not in df.columns:
            return float("inf")
        now = datetime.datetime.now(tz)
        kickoffs = _pd.to_datetime(df["startDateEastern"], errors="coerce", utc=True)
        kickoffs = kickoffs.dropna()
        upcoming = kickoffs[kickoffs > _pd.Timestamp(now)]
        if upcoming.empty:
            return float("inf")
        nearest = upcoming.min()
        return (nearest.to_pydatetime() - now).total_seconds() / 3600.0
    except Exception:
        return float("inf")


def _pick_snapshot_times(tz, prior_day_run3: "datetime.datetime | None" = None) -> list:
    """Pick 4 full-scrape times randomized within 6-hour buckets [0,6,12,18]."""
    today = datetime.datetime.now(tz).date()
    bucket_hours = [0, 6, 12, 18]
    scrape_plus_gap = 2.5
    bucket_width = 6

    times = []
    prev_start = prior_day_run3
    for h in bucket_hours:
        bucket_start = datetime.datetime.combine(today, datetime.time(h, 0), tzinfo=tz)
        bucket_end   = bucket_start + datetime.timedelta(hours=bucket_width) - datetime.timedelta(seconds=1)
        if prev_start is not None:
            min_dt = max(bucket_start, prev_start + datetime.timedelta(hours=scrape_plus_gap))
        else:
            min_dt = bucket_start
        if min_dt >= bucket_end:
            chosen = min_dt
        else:
            span_s = (bucket_end - min_dt).total_seconds()
            chosen = min_dt + datetime.timedelta(seconds=_random.uniform(0, span_s))
        times.append(chosen)
        prev_start = chosen
    return times


def _pick_near_term_times(tz) -> list:
    """Pick 12 candidate near-term times in 2-hour buckets; caller drops slots that overlap a full scrape."""
    today = datetime.datetime.now(tz).date()
    times = []
    prev_start = None
    for h in range(0, 24, 2):
        bucket_start = datetime.datetime.combine(today, datetime.time(h, 0), tzinfo=tz)
        bucket_end   = bucket_start + datetime.timedelta(hours=2) - datetime.timedelta(seconds=1)
        if prev_start is not None:
            min_dt = max(bucket_start, prev_start + datetime.timedelta(hours=1.5))
        else:
            min_dt = bucket_start
        if min_dt >= bucket_end:
            chosen = min_dt
        else:
            span_s = (bucket_end - min_dt).total_seconds()
            chosen = min_dt + datetime.timedelta(seconds=_random.uniform(0, span_s))
        times.append(chosen)
        prev_start = chosen
    return times


def _schedule_snapshot_day(sched: BackgroundScheduler, paths: Paths, tz) -> None:
    """Schedule snapshot jobs for today.

    Always: 4 full scrapes (all teams) in randomized 6-hour buckets.
    When a game is ≤7 days away: also 12 near-term scrapes (≤7-day games only)
    in randomized 2-hour buckets, giving those games ~2-hourly coverage.
    """
    from apscheduler.triggers.date import DateTrigger

    hours_to_game = _hours_to_nearest_game(paths, tz)
    now = datetime.datetime.now(tz)

    # Capture prior day's last full-scrape time for gap enforcement
    prior_day_run3 = None
    try:
        job_last = sched.get_job("job_daily_snapshot_3")
        if job_last and job_last.next_run_time:
            prior_day_run3 = job_last.next_run_time
    except Exception:
        pass

    # Clear old jobs of both types
    for i in range(4):
        try:
            sched.remove_job(f"job_daily_snapshot_{i}")
        except Exception:
            pass
    for i in range(12):
        try:
            sched.remove_job(f"job_near_term_snapshot_{i}")
        except Exception:
            pass

    # --- Full scrapes: always 4x/day ---
    full_times = _pick_snapshot_times(tz, prior_day_run3=prior_day_run3)
    full_fmt = ", ".join(t.strftime("%H:%M") for t in full_times)
    logging.info("[snapshot_scheduler] Full scrapes (4): %s", full_fmt)
    for i, run_time in enumerate(full_times):
        if run_time <= now:
            logging.info("[snapshot_scheduler] Skipping past full-scrape slot %d: %s", i, run_time.strftime("%H:%M"))
            continue
        sched.add_job(
            lambda p=paths: job_daily_snapshot(p),
            DateTrigger(run_date=run_time),
            id=f"job_daily_snapshot_{i}",
            name=f"job_daily_snapshot_{i}",
            replace_existing=True,
        )

    # --- Near-term scrapes: only when a game is within 7 days ---
    if hours_to_game <= 7 * 24:
        near_times_all = _pick_near_term_times(tz)
        # Drop any near-term slot within 45 min of a full scrape — full scrape covers it
        merge_window = datetime.timedelta(minutes=45)
        near_times = [
            t for t in near_times_all
            if not any(abs((t - ft).total_seconds()) < merge_window.total_seconds() for ft in full_times)
        ]
        near_fmt = ", ".join(t.strftime("%H:%M") for t in near_times)
        logging.info(
            "[snapshot_scheduler] Near-term scrapes (%d, %.0fh to game): %s",
            len(near_times), hours_to_game, near_fmt,
        )
        for i, run_time in enumerate(near_times):
            if run_time <= now:
                logging.info("[snapshot_scheduler] Skipping past near-term slot %d: %s", i, run_time.strftime("%H:%M"))
                continue
            sched.add_job(
                lambda p=paths: job_near_term_snapshot(p),
                DateTrigger(run_date=run_time),
                id=f"job_near_term_snapshot_{i}",
                name=f"job_near_term_snapshot_{i}",
                replace_existing=True,
            )
    else:
        logging.info("[snapshot_scheduler] No near-term games (%.0fh away) — skipping near-term schedule.", hours_to_game)


# Main

def schedule_all(sched: BackgroundScheduler, paths: Paths) -> None:
    mode = _sync_mode()
    logging.info("Scheduling with sync mode: %s", mode)

    # Daily snapshots: randomized within each 6-hour bucket, re-picked each day at 00:01
    sched.add_job(
        lambda: _schedule_snapshot_day(sched, paths, TZ),
        CronTrigger(hour=0, minute=1, timezone=TZ),
        id="job_reschedule_snapshots",
        name="job_reschedule_snapshots",
        replace_existing=True,
    )

    # 06:45 and 18:45 — train & predict are separate jobs
    sched.add_job(
        lambda: job_train_model(paths),
        CronTrigger(hour="6,18", minute="45", timezone=TZ),
        id="job_train_model",
        name="job_train_model",
        replace_existing=True,
    )

    # Weekly: Sunday at 08:00
    sched.add_job(
        lambda: job_evaluate_predictions(paths),
        CronTrigger(hour="8", minute="00", timezone=TZ),
        id="job_evaluate_predictions",
        name="job_evaluate_predictions",
        replace_existing=True,
    )

    sched.add_job(
        lambda: job_weekly_report(paths),
        CronTrigger(day_of_week="mon", hour="8", minute="15", timezone=TZ),
        id="job_weekly_report",
        name="job_weekly_report",
        replace_existing=True,
    )

    sched.add_job(
        lambda: job_send_report(paths),
        CronTrigger(day_of_week="mon", hour="8", minute="20", timezone=TZ),
        id="job_send_report",
        name="job_send_report",
        replace_existing=True,
    )

    # Mon 05:30 — captures the AP poll released Sunday night after game weekends.
    # Wed 05:30 — mid-week refresh for schedule changes, rankings, completed results.
    sched.add_job(
        lambda: job_weekly_update(paths),
        CronTrigger(day_of_week="mon,wed", hour=5, minute=30, timezone=TZ),
        id="job_weekly_update",
        name="job_weekly_update",
        replace_existing=True,
    )

    # Annual: May 1 at 05:00
    sched.add_job(
        lambda: job_annual_setup(paths),
        CronTrigger(month=5, day=1, hour=5, minute=0, timezone=TZ),
        id="job_annual_setup",
        name="job_annual_setup",
        replace_existing=True,
    )

    # Every 5 min: re-run jobs that failed while offline, once the network is back
    sched.add_job(
        lambda: job_catchup_watch(paths),
        CronTrigger(minute="*/5", timezone=TZ),
        id="job_catchup_watch",
        name="job_catchup_watch",
        replace_existing=True,
    )

    # Push scheduling depends on mode
    if mode == "twice_daily":
        # Morning GH push at 07:10
        sched.add_job(
            lambda: job_daily_pull_push(paths),
            CronTrigger(hour=7, minute=10, timezone=TZ),
            id="job_daily_pull_push",
            name="job_daily_pull_push",
            replace_existing=True,
        )
        # Evening GH push at 19:10
        sched.add_job(
            lambda: job_evening_pull_push(paths),
            CronTrigger(hour=19, minute=10, timezone=TZ),
            id="job_evening_pull_push",
            name="job_evening_pull_push",
            replace_existing=True,
        )
    else:
        # Per-job push mode: keep an hourly safety push (quarter past)
        sched.add_job(
            lambda: job_hourly_sync(paths),
            CronTrigger(minute=15, timezone=TZ),
            id="job_hourly_sync",
            name="job_hourly_sync",
            replace_existing=True,
        )


def log_next_runs(sched: BackgroundScheduler) -> None:
    for j in sched.get_jobs():
        next_run = j.next_run_time.astimezone(TZ) if j.next_run_time else "n/a"
        logging.info("JOB %-22s next: %s", j.id.replace("job_", ""), next_run)


def main(argv: Optional[list[str]] = None) -> int:
    args = argparse.ArgumentParser(prog="cfb-tix")
    sub = args.add_subparsers(dest="cmd")
    p_run = sub.add_parser("run", help="Run daemon (with --no-gui for headless)")
    p_run.add_argument("--no-gui", action="store_true", help="Do not launch the GUI")
    parsed = args.parse_args(argv)

    paths = detect_paths()
    setup_logging(paths.log_file)
    logging.info("CFB-Tix daemon starting up (root=%s)", paths.app_root)

    # Single-instance guard
    if not _acquire_lock(paths):
        return 0

    # Initial push behavior depends on mode
    mode = _sync_mode()
    logging.info("Sync mode: %s", mode)
    if mode == "perjob":
        logging.info("Initial sync phase (perjob mode).")
        try:
            do_sync(paths, "initial_sync")
        except Exception as e:
            logging.info("Initial sync skipped/fallback failed: %s", e)
    else:
        logging.info("Initial sync skipped (twice_daily mode).")

    # Coalesce late runs, prevent overlap, allow small grace
    sched = BackgroundScheduler(
        timezone=TZ,
        job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 900},
    )
    schedule_all(sched, paths)
    logging.info("Scheduling jobs…")
    sched.start()

    # Pick random snapshot times for today immediately on startup
    _schedule_snapshot_day(sched, paths, TZ)

    # Kickoff: run full pipeline sequentially on first start.
    # Each step waits for the previous to complete before starting.
    def _kickoff_sequence(p: Paths) -> None:
        logging.info(
            "[kickoff] Starting first-run sequence:"
            " annual -> weekly -> snapshot -> train -> report -> email"
        )
        job_annual_setup(p)
        job_weekly_update(p)
        job_daily_snapshot(p)
        job_train_model(p)
        job_weekly_report(p)
        job_send_report(p)
        logging.info("[kickoff] First-run sequence complete.")

    from apscheduler.triggers.date import DateTrigger
    base = datetime.datetime.now(TZ) + datetime.timedelta(seconds=5)
    sched.add_job(
        lambda: _kickoff_sequence(paths),
        DateTrigger(run_date=base),
        id="kickoff_sequence",
        replace_existing=True,
    )
    logging.info(
        "Kickoff sequence scheduled"
        " (annual -> weekly -> results -> snapshot -> train -> report -> email)."
    )

    logging.info("Scheduler started")
    log_next_runs(sched)

    # Optionally launch GUI unless --no-gui
    if parsed.cmd == "run" and not p_run.parse_known_args(sys.argv[2:])[0].no_gui:
        gui_script = paths.app_root / "src/gui/ticket_predictor_gui.py"
        if gui_script.exists():
            try:
                env = _child_env_for_repo(paths)
                subprocess.Popen(
                    [sys.executable, str(gui_script)],
                    cwd=str(paths.app_root),
                    env=env,
                )
            except Exception as e:
                logging.warning("GUI failed to launch: %s", e)

    try:
        import time
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sched.shutdown(wait=False)
        except Exception:
            pass
        _release_lock()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
