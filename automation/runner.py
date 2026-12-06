#!/usr/bin/env python3
"""
runner.py - run a list of experiment scripts, then commit & push the results.

Daily loop:
  1. git pull                  (get the latest code you pushed from your laptop)
  2. read jobs.txt             (ordered list of scripts to run)
  3. run each script FROM ITS OWN FOLDER, logging to runs/<timestamp>/
       - STOP IMMEDIATELY if a script fails (fail-fast)
  4. git add -A + commit + push ONCE at the end
       - the commit message records success, or the script that failed

You launch this once (via run.bat) and can then disconnect AnyDesk; it keeps
running and pushes by itself when finished.

Unattended mode (--unattended), for long batches that nobody watches:
  - a failed script is logged and the next one starts (no fail-fast)
  - commit + push after EVERY job, so finished results reach GitHub even if the
    machine stops later (a push that fails is retried with the next job)
  - resume: jobs that finished ok in an earlier launch of the same jobs file are
    skipped, so after a crash or a restart you launch the same command again
    (record kept in automation/_tmp_state_<jobs file>.json, not committed)
  - between jobs: a short pause, then the GPU memory in use is logged; while a
    job runs, its peak GPU memory is logged (both read with nvidia-smi)
  - on Windows: the PC is kept from sleeping while the runner runs, and QuickEdit
    is switched off in this console window (a click in it cannot pause the run)

Usage (from the repo root):
  python automation/runner.py                             # uses jobs.txt at the repo root
  python automation/runner.py my_list.txt                 # use a different jobs file
  python automation/runner.py my_list.txt --unattended    # see above

jobs.txt format (one job per line):
  # blank lines and #comments are ignored
  # use FORWARD slashes; quote any path containing spaces
  code/homogeneous_pe/baseline_pinn/pinn1d_transport_simple_baseline.py
  code/heterogeneous/pino_heterogeneous/pinn1d_heterogeneous_parametric_neural_operator.py --epochs 2000

Set the env var RUNNER_NO_GIT=1 to skip pull/commit/push (handy for a local dry run).
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import pathlib
import shlex
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parent.parent   # automation/ -> repo root
NO_GIT = os.environ.get("RUNNER_NO_GIT") == "1"

PAUSE_BETWEEN_JOBS_S = 30   # unattended: wait after a job, so its GPU memory is released before the next
GPU_POLL_S = 5              # unattended: how often the GPU memory is read while a job runs


def git(*args: str) -> int:
    """Run a git command at the repo root. Returns its exit code (0 if skipped)."""
    if NO_GIT:
        print(f"  (skip) git {' '.join(args)}")
        return 0
    print(f"  $ git {' '.join(args)}")
    return subprocess.run(["git", *args], cwd=str(REPO)).returncode


def read_jobs(jobs_file: pathlib.Path):
    """Parse jobs.txt into a list of (script_path, [extra_args])."""
    jobs = []
    for n, raw in enumerate(jobs_file.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            parts = shlex.split(line)
        except ValueError as e:
            sys.exit(f"jobs file line {n}: cannot parse ({e}): {line}")
        jobs.append((parts[0], parts[1:]))
    return jobs


# --------------------------------------------------------------------------- unattended helpers
def job_label(script: str, extra) -> str:
    """Short name of a job: the folder name of its --out-dir, else the script name."""
    if "--out-dir" in extra:
        i = extra.index("--out-dir")
        if i + 1 < len(extra):
            return pathlib.PurePosixPath(extra[i + 1].replace("\\", "/")).name
    return pathlib.PurePosixPath(script.replace("\\", "/")).stem


def gpu_memory():
    """(used MiB, total MiB) of the first GPU, read with nvidia-smi, or None if not available."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        used, total = out.stdout.strip().splitlines()[0].split(",")
        return int(float(used)), int(float(total))
    except Exception:
        return None


def fmt_mem(m) -> str:
    return f"{m[0]} of {m[1]} MiB" if m else "n/a (nvidia-smi not available)"


class GpuPeak:
    """Reads the GPU memory every few seconds in a background thread and keeps the highest value."""

    def __init__(self, every_s: float):
        self.peak = None
        self._every = every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            m = gpu_memory()
            if m is not None and (self.peak is None or m[0] > self.peak[0]):
                self.peak = m
            self._stop.wait(self._every)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=60)
        return False


def keep_awake() -> bool:
    """Windows: keep the PC from going to sleep while this process runs (no admin rights needed)."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        f = ctypes.windll.kernel32.SetThreadExecutionState
        f.argtypes = [ctypes.c_uint32]
        f.restype = ctypes.c_uint32
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return f(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) != 0
    except Exception:
        return False


def quickedit_off() -> bool:
    """Windows: switch QuickEdit off in this console, so a click in the window cannot pause the run."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.GetStdHandle.argtypes = [wintypes.DWORD]
        k.GetStdHandle.restype = wintypes.HANDLE
        k.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k.GetStdHandle(0xFFFFFFF6)                      # STD_INPUT_HANDLE
        mode = wintypes.DWORD()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        ENABLE_QUICK_EDIT_MODE, ENABLE_EXTENDED_FLAGS = 0x0040, 0x0080
        return bool(k.SetConsoleMode(h, (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS))
    except Exception:
        return False


def state_file(jobs_file: pathlib.Path) -> pathlib.Path:
    return REPO / "automation" / f"_tmp_state_{jobs_file.stem}.json"   # _tmp_* is git-ignored


def load_done(path: pathlib.Path) -> set:
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).get("done", []))
    except Exception:
        return set()


def save_done(path: pathlib.Path, done: set) -> None:
    try:
        path.write_text(json.dumps({"done": sorted(done)}, indent=1) + "\n", encoding="utf-8")
    except Exception as e:
        print(f"  WARNING: could not write {path.name} ({e}); resume will not know this job.")


def commit_and_push(msg: str) -> None:
    """git add -A, commit and push; if the push is rejected, pull (rebase) and push once more. Never raises."""
    if NO_GIT:
        print(f"  (skip) git commit / push: {msg}")
        return
    try:
        git("add", "-A")
        if subprocess.run(["git", "commit", "-q", "-m", msg], cwd=str(REPO)).returncode != 0:
            print("  (nothing new to commit)")
        if git("push") == 0:
            return
        print("  push failed; pulling (rebase) and trying once more ...")
        if git("pull", "--rebase", "--autostash") != 0:
            subprocess.run(["git", "rebase", "--abort"], cwd=str(REPO), capture_output=True)
        elif git("push") == 0:
            return
        print("  WARNING: push failed; the results stay committed here and go with the next push.")
    except Exception as e:
        print(f"  WARNING: git step failed ({e}); going on.")


# --------------------------------------------------------------------------- one job
def run_script(idx: int, script: str, extra, run_dir: pathlib.Path, note: str | None = None,
               monitor: bool = False):
    """Run one script from its own folder, tee output to a log.
    Returns (returncode, duration, peak GPU memory or None)."""
    script_path = (REPO / script).resolve()
    log_path = run_dir / f"{idx:02d}_{script_path.stem}.log"
    start = _dt.datetime.now()

    if not script_path.exists():
        log_path.write_text(f"Script not found: {script_path}\n", encoding="utf-8")
        print(f"   {idx}. MISSING  {script}")
        return 127, _dt.timedelta(0), None

    try:
        rel = script_path.relative_to(REPO)
    except ValueError:
        rel = script_path
    print(f"   {idx}. {rel}   (log: runs/{run_dir.name}/{log_path.name})")

    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        logf.write(f"# {script} {' '.join(extra)}\n"
                   f"# started {start:%Y-%m-%d %H:%M:%S}\n"
                   f"# cwd {script_path.parent}\n")
        if note:
            logf.write(f"# {note}\n")
        logf.write("\n")
        logf.flush()
        # Force the child to emit UTF-8 and flush promptly, so live echo + logs stay clean.
        child_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            [sys.executable, script_path.name, *extra],
            cwd=str(script_path.parent),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        with (GpuPeak(GPU_POLL_S) if monitor else contextlib.nullcontext()) as mon:
            for line in proc.stdout:
                sys.stdout.write(line)        # echo live, in case you are watching
                logf.write(line)
            proc.wait()
        peak = mon.peak if monitor else None
        dur = _dt.datetime.now() - start
        if monitor:
            logf.write(f"\n# peak GPU memory in use during the job: {fmt_mem(peak)}"
                       f" (nvidia-smi, every {GPU_POLL_S} s)")
        logf.write(f"\n# exit {proc.returncode} after {dur}\n")
    return proc.returncode, dur, peak


def summary_text(ts, jobs_file, code, rows, n_jobs, n_ok, failed, n_skip, unattended, finished):
    if not unattended:      # fail-fast: same summary as before
        return (f"run {ts}\n"
                f"jobs file: {jobs_file.name}\n"
                f"result: {('FAILED at ' + failed[0]) if failed else ('all ' + str(n_jobs) + ' ok')}\n"
                f"{n_ok}/{n_jobs} script(s) succeeded\n\n"
                "  #        status   elapsed  script\n"
                + "\n".join(f"{i:02d}  {st:>12}  {el:>8}  {name}" for i, st, el, _, name in rows) + "\n")
    state = "finished" if finished else f"running, {len(rows)} of {n_jobs} jobs so far"
    return (f"run {ts}  [unattended, {state}]\n"
            f"jobs file: {jobs_file.name}\n"
            f"code: {code}\n"
            f"result: {n_ok} ok, {len(failed)} failed, {n_skip} skipped (finished in an earlier run)\n"
            + (f"failed: {', '.join(failed)}\n" if failed else "")
            + "\n  #          status   elapsed  peak GPU MiB  job\n"
            + "\n".join(f"{i:02d}  {st:>14}  {el:>8}  {pk:>12}  {name}" for i, st, el, pk, name in rows)
            + "\n")


# --------------------------------------------------------------------------- main
def main() -> int:
    # Make console output robust on Windows (avoid UnicodeEncodeError on, e.g., tqdm bars).
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = sys.argv[1:]
    unattended = "--unattended" in args
    unknown = [a for a in args if a.startswith("--") and a != "--unattended"]
    if unknown:
        sys.exit(f"unknown option(s): {' '.join(unknown)}  (the only option is --unattended)")
    names = [a for a in args if not a.startswith("--")]
    jobs_file = REPO / (names[0] if names else "jobs.txt")
    if not jobs_file.exists():
        sys.exit(f"jobs file not found: {jobs_file}")

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPO / "runs" / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"== runner {ts} ==  (repo: {REPO})" + ("  [unattended]" if unattended else ""))
    if unattended:
        print("   PC kept awake while the runner runs: " + ("yes" if keep_awake() else "no (not Windows)"))
        print("   QuickEdit off in this window: " + ("yes" if quickedit_off() else "no (not a Windows console)"))

    # 1) latest code
    print("[1/4] Pulling latest code ...")
    if git("pull", "--rebase", "--autostash") != 0:
        print("   WARNING: git pull failed; continuing with the code currently on disk.")
    try:
        code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO),
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        code = "unknown"

    # 2) job list
    jobs = read_jobs(jobs_file)
    if not jobs:
        sys.exit(f"No scripts listed in {jobs_file.name} (all blank/comments).")
    print(f"[2/4] {len(jobs)} job(s) queued from {jobs_file.name}:")
    for i, (s, a) in enumerate(jobs, 1):
        print(f"   {i}. {s} {' '.join(a)}".rstrip())
    sfile = state_file(jobs_file)
    done = load_done(sfile) if unattended else set()
    if unattended:
        n_prev = sum(1 for s, a in jobs if " ".join([s, *a]) in done)
        if n_prev:
            print(f"   resume: {n_prev} job(s) finished ok in an earlier run and are skipped")

    # 3) run
    if unattended:
        print("[3/4] Running (unattended: keep going after a failure, push after every job) ...")
    else:
        print("[3/4] Running ...")
    rows, n_ok, n_skip, failed = [], 0, 0, []
    ran_before = False
    for i, (script, extra) in enumerate(jobs, 1):
        key = " ".join([script, *extra])
        label = job_label(script, extra)
        if unattended and key in done:
            print(f"   {i}. skipped (finished ok in an earlier run): {label}")
            rows.append((i, "skipped", "", "", label))
            n_skip += 1
            continue
        note = None
        if unattended:
            if ran_before:
                print(f"      waiting {PAUSE_BETWEEN_JOBS_S} s so the GPU memory of the last job is released ...")
                time.sleep(PAUSE_BETWEEN_JOBS_S)
            note = f"GPU memory in use before the job: {fmt_mem(gpu_memory())}"
            print(f"      {note}")
        try:
            rc, dur, peak = run_script(i, script, extra, run_dir, note=note, monitor=unattended)
        except Exception as e:        # in unattended mode the runner itself must not stop
            if not unattended:
                raise
            print(f"      runner error while starting the job: {e}")
            rc, dur, peak = -1, _dt.timedelta(0), None
        ran_before = True
        status = "ok" if rc == 0 else f"FAILED(rc={rc})"
        rows.append((i, status, str(dur).split(".")[0], str(peak[0]) if peak else "n/a",
                     label if unattended else script))
        if rc == 0:
            n_ok += 1
            if unattended:
                done.add(key)
                save_done(sfile, done)
        else:
            failed.append(label if unattended else script)
            if not unattended:
                print(f"      -> {status}; stopping (fail-fast).")
                break
            print(f"      -> {status}; going on with the next job.")
        if unattended:
            (run_dir / "summary.txt").write_text(
                summary_text(ts, jobs_file, code, rows, len(jobs), n_ok, failed, n_skip, True, False),
                encoding="utf-8")
            commit_and_push(f"run {ts} job {i}/{len(jobs)} {status}: {label}")

    # summary file
    head = summary_text(ts, jobs_file, code, rows, len(jobs), n_ok, failed, n_skip, unattended, True)
    (run_dir / "summary.txt").write_text(head, encoding="utf-8")
    print("---- summary ----")
    print(head)

    # 4) commit & push
    print("[4/4] Committing and pushing results ...")
    if unattended:
        commit_and_push(f"run {ts}: {n_ok} ok, {len(failed)} failed, {n_skip} skipped ({len(jobs)} jobs)")
    else:
        msg = (f"run {ts}: FAILED at {failed[0]} ({n_ok}/{len(jobs)} ok)"
               if failed else f"run {ts}: {len(jobs)}/{len(jobs)} ok")
        git("add", "-A")
        if NO_GIT:
            print("  (skip) git commit / push")
        else:
            if subprocess.run(["git", "commit", "-m", msg], cwd=str(REPO)).returncode != 0:
                print("  (nothing new to commit)")
            git("push")

    if failed:
        if unattended:
            print(f"DONE - {n_ok} ok, {len(failed)} FAILED ({', '.join(failed)}).  See runs/{ts}/ for logs.")
        else:
            print(f"DONE - with a FAILURE: {failed[0]}.  See runs/{ts}/ for logs.")
        return 1
    print(f"DONE - {n_ok} ok" + (f", {n_skip} skipped" if n_skip else "") + f".  See runs/{ts}/ for logs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
