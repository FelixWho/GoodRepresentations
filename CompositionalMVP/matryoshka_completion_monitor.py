"""Watch an existing campaign and publish its reports; never train or alter it."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def runner_alive(pid, campaign_name):
    result = subprocess.run(
        ["/bin/ps", "-p", str(pid), "-o", "command="],
        text=True, capture_output=True, check=False,
    )
    if result.returncode == 1 and not result.stdout.strip():
        return False
    if result.returncode != 0:
        raise RuntimeError("Cannot inspect campaign process: " + result.stderr.strip())
    return "matryoshka_train.py run" in result.stdout and campaign_name in result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--verification-output", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    here = Path(__file__).resolve().parent
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reporter = here / "matryoshka_report.py"
    verifier = here / "verify_matryoshka_outputs.py"
    watched = {str(p): digest(p) for p in (manifest_path, reporter, verifier, Path(__file__))}
    folders = [out / "runs" / family / condition / f"seed_{seed}"
               for family in manifest["families"]
               for condition in manifest["conditions"]
               for seed in manifest["seeds"]]
    provenance = {
        "started_utc": stamp(), "runner_pid": args.pid, "monitor_pid": os.getpid(),
        "expected_runs": len(folders), "watched_sha256": watched,
        "verification_output": str(args.verification_output.resolve()),
        "scope": "Observe file completion, regenerate the frozen report, run independent verification. No training changes or automatic restarts.",
    }
    write_json(out / "completion_monitor.json", provenance)
    last_report = 0
    try:
        while True:
            for path, expected in watched.items():
                if digest(path) != expected:
                    raise RuntimeError("A monitored analysis source changed: " + path)
            final_files = sum((folder / "final.pt").exists() and
                              (folder / "training_complete.json").exists() for folder in folders)
            evaluations = sum((folder / "evaluation.json").exists() for folder in folders)
            alive = runner_alive(args.pid, out.name)
            finished = evaluations == len(folders) and (out / "runner_finished.json").exists()
            progress = {
                "updated_utc": stamp(), "runner_alive": alive,
                "observed_final_checkpoint_files": final_files,
                "observed_evaluation_files": evaluations,
                "expected_runs": len(folders),
                "note": "File counts are progress only. Published report and independent verification validate the evidence.",
            }
            write_json(out / "execution_progress.json", progress)
            if (evaluations == 1 and last_report == 0) or evaluations >= last_report + 5 or finished or not alive:
                subprocess.run([sys.executable, str(reporter), "--out", str(out)], check=True)
                last_report = evaluations
                print(json.dumps(progress), flush=True)
            if finished or not alive:
                result = subprocess.run([
                    sys.executable, str(verifier), "--out", str(out),
                    "--output", str(args.verification_output.resolve()), "--require-complete",
                ], check=False)
                summary = json.loads((out / "summary.json").read_text())
                accepted = bool(finished and result.returncode == 0 and summary["complete"])
                final = provenance | progress | {
                    "completed_utc": stamp(), "status": "verified_complete" if accepted else "incomplete_or_failed",
                    "verification_exit_code": result.returncode,
                    "published_summary_complete": summary["complete"],
                }
                write_json(out / "completion_verification.json", final)
                print(json.dumps({"completion": final["status"], "verification": str(args.verification_output)}), flush=True)
                return 0 if accepted else 2
            time.sleep(30)
    except Exception as exc:
        write_json(out / "completion_verification.json", provenance | {
            "completed_utc": stamp(), "status": "monitor_error",
            "error": f"{type(exc).__name__}: {exc}",
            "note": "The monitor has stopped. It did not stop or change the scientific runner.",
        })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
