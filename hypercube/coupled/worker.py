"""Two single-GPU workers with a shared, resumable queue on a lock-capable filesystem."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    name: str
    owner: str
    commands: list
    needs: tuple = ()
    pilot: Path | None = None


def jobs(root, data):
    out = root / "results"
    archive = root / "archive"
    plan = []

    def command(module, *args):
        return [sys.executable, "-u", "-m", "hypercube.coupled." + module, *map(str, args)]

    for owner, methods in (("baseline", ("M0", "M1", "M2")), ("diffusion", ("M3", "M4"))):
        synthetic = []
        for domain in ("binary", "continuous", "cifar10", "shapes-A", "shapes-B"):
            is_synthetic = domain in ("binary", "continuous")
            dataset = data / "shapes3d" if domain.startswith("shapes") else data
            needs = ()
            pilot_args = []
            if owner == "diffusion":
                pilot = out / f"pilot-{domain}.json"
                name = "pilot-" + domain
                inputs = (
                    []
                    if domain == "binary"
                    else [
                        "--data",
                        archive / "exp2_factorization/inputs" if domain == "continuous" else dataset,
                    ]
                )
                cmd = command("pilot", domain, "--device", "cuda", "--output", pilot, *inputs)
                plan.append(Job(name, owner, [cmd], () if is_synthetic else tuple(synthetic), pilot))
                needs = (name,)
                pilot_args = ["--pilot", pilot]

            for method in methods:
                if domain == "binary" and method in ("M2", "M4"):
                    continue
                prefix = f"{domain}-{method}"

                def image_run(seed, smoke=False):
                    args = [domain, method, seed, "--data", dataset, "--output", out, "--device", "cuda"]
                    if smoke:
                        args.append("--smoke")
                    return [
                        command("images", "train", *args, *pilot_args),
                        command("images", "evaluate", *args),
                    ]

                required = needs
                if domain.startswith("shapes"):
                    smoke = f"smoke-{prefix}"
                    plan.append(Job(smoke, owner, image_run(0, smoke=True), needs))
                    required = (smoke,)
                for seed in range(5 if is_synthetic else 3):
                    name = f"{prefix}-{seed}"
                    if is_synthetic:
                        cmds = [
                            command(
                                "synthetic",
                                domain,
                                method,
                                seed,
                                "--archive",
                                archive,
                                "--output",
                                out,
                                "--device",
                                "cuda",
                                *pilot_args,
                            )
                        ]
                        synthetic.append(name)
                    else:
                        cmds = image_run(seed)
                    plan.append(Job(name, owner, cmds, required))
    plan.append(Job("report", "either", [command("report", "--output", out)]))
    return plan



def long_methods(root):
    scope = root / "scope.json"
    return json.loads(scope.read_text())["methods"] if scope.exists() else ["M0", "M1", "M2", "M3", "M4"]


def long_jobs(root, data):
    methods = long_methods(root)
    domains = ("shapes-A", "shapes-B", "cifar10")
    gate = tuple(f"{d}-{m}-0" for d in domains[:2] for m in methods)
    plan = []
    for seed in range(3):
        for method in methods:
            for domain in domains:
                dataset = data if domain == "cifar10" else data / "shapes3d"
                cmd = [sys.executable, "-u", "-m", "hypercube.coupled.long_images",
                       domain, method, str(seed), str(dataset), str(root)]
                needs = gate if seed and domain != "cifar10" else ()
                plan.append(Job(f"{domain}-{method}-{seed}", "either", [cmd], needs))
    plan.append(Job("report", "either", [[sys.executable, "-m", "hypercube.coupled.worker",
                                          "summary", str(root), str(data), "--long-images"]]))
    return plan


def long_summary(root):
    from hypercube.shared.report import table

    methods = long_methods(root)
    expected = {(d, m, s, e) for d in ("cifar10", "shapes-A", "shapes-B")
                for m in methods for s in range(3) for e in ("7.5", "15")}
    found = set()
    rows = []
    for path in sorted((root / "results").glob("*/*/seed-*/epoch-*/metrics.json")):
        cfg = json.loads((path.parent / "config.json").read_text())
        key = (cfg["domain"], cfg["method"], cfg["seed"], cfg["checkpoint_epoch"])
        if key not in expected:
            continue
        if key in found:
            raise ValueError(f"Duplicate checkpoint evaluation: {key}")
        found.add(key)
        rows.append(dict(domain=cfg["domain"], method=cfg["method"], seed=cfg["seed"],
                         epoch=cfg["checkpoint_epoch"], **json.loads(path.read_text())))
    table(root / "per_checkpoint.csv", rows)
    if found != expected:
        raise ValueError(f"Missing checkpoint evaluations: {sorted(expected-found)}")


def locked(file, blocking):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return True
    except BlockingIOError:
        return False


def pick(plan, queue, owner, locks, held=()):
    # The job lock lives through execution. A disconnected worker releases it.
    active = set()
    for name, row in queue.items():
        if row["status"] == "running":
            with (locks / name).open("a") as check:
                if locked(check, False):
                    row["status"] = "pending"
                else:
                    active.add(name)
    blocked = set()
    for job in plan:
        if any(n in blocked or queue[n]["status"] == "failed" for n in job.needs):
            blocked.add(job.name)
            queue[job.name]["status"] = "blocked"
    pending = [j for j in plan if j.name != "report" and queue[j.name]["status"] == "pending"]
    ready = [j for j in pending if j.name not in held and all(queue[n]["status"] == "done" for n in j.needs)]
    own = [j for j in pending if j.owner == owner]
    if own:
        ready = [j for j in ready if j.owner == owner]
    if ready:
        return ready[0], False
    if pending:
        return None, True
    if not active and queue["report"]["status"] == "pending":
        return plan[-1], False
    return None, False


def worker(owner, root, data, long_images=False):
    plan = long_jobs(root, data) if long_images else jobs(root, data)
    locks, logs = root / "locks", root / "logs"
    for directory in (locks, logs, root / "results"):
        directory.mkdir(exist_ok=True, parents=True)
    scope_path = root / "scope.json"
    scope = json.loads(scope_path.read_text()) if long_images and scope_path.exists() else {}
    if scope:
        os.environ["GR_SCOPED_WORKER"] = "1"
    state = root / "queue.json"
    finished = None
    pod = os.environ.get("RUNPOD_POD_ID", owner)
    with (locks / "queue").open("a") as guard:
        while True:
            locked(guard, True)
            queue = (
                json.loads(state.read_text())
                if state.exists()
                else {j.name: {"status": "pending", "assigned": j.owner} for j in plan}
            )
            if finished:
                name, status, claim = finished
                queue[name].update(status=status, ended=time.time())
                claim.close()
                finished = None
            migrating = any(not (root / f"{pid}.adopted").exists() for pid in scope.get("legacy_pods", []))
            held = scope.get("handoff_jobs", []) if migrating else ()
            job, wait = pick(plan, queue, owner, locks, held)
            if job:
                claim = (locks / job.name).open("a")
                locked(claim, True)
                queue[job.name].update(status="running", pod=pod, started=time.time())
            tmp = state.with_suffix(".tmp")
            tmp.write_text(json.dumps(queue, indent=2) + "\n")
            tmp.replace(state)
            fcntl.flock(guard, fcntl.LOCK_UN)

            if job is None:
                if wait:
                    time.sleep(5)
                    continue
                return
            print(f"Starting {job.name}", flush=True)
            with (logs / (job.name + ".log")).open("a", buffering=1) as log:
                try:
                    for cmd in job.commands:
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                    if job.pilot and not json.loads(job.pilot.read_text())["checks_passed"]:
                        raise ValueError("Diffusion mechanism checks failed")
                    status = "done"
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    print(error, file=log)
                    status = "failed"
            print(f"{job.name} {status}", flush=True)
            finished = job.name, status, claim


def adopt_legacy_claim(root, domain, method, seed, data):
    """Complete the inherited claim before switching this device to the reduced plan."""
    pod = os.environ["RUNPOD_POD_ID"]
    scope = json.loads((root / "scope.json").read_text())
    owner = scope["legacy_pods"][pod]
    name = f"{domain}-{method}-{seed}"
    os.environ["GR_SCOPED_WORKER"] = "1"
    (root / f"{pod}.adopted").touch()
    result = subprocess.run([sys.executable, "-u", "-m", "hypercube.coupled.long_images",
                             domain, method, str(seed), str(data), str(root)])
    with (root / "locks/queue").open("a") as guard:
        locked(guard, True)
        state = root / "queue.json"
        q = json.loads(state.read_text())
        row = q[name]
        if row["status"] != "running" or row["pod"] != pod:
            raise RuntimeError(f"Lost inherited claim for {name}")
        row.update(status="failed" if result.returncode else "done", training_job_ended=time.time())
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(q, indent=2) + "\n")
        tmp.replace(state)
    data_root = data if domain == "cifar10" else data.parent
    worker(owner, root, data_root, long_images=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner", choices=("baseline", "diffusion", "summary"))
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--long-images", action="store_true")
    args = parser.parse_args()
    if args.owner == "summary":
        long_summary(args.root)
    else:
        worker(args.owner, args.root, args.data, args.long_images)
