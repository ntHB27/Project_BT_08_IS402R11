"""
Region latency experiment for Fed-LCCF (rubric 3.3: latency when the server is placed in another region).

For every server (one per Azure region) this script, run from the cinemas' side (the laptop):
  1. network : /health round-trip latency (x30) and download of the global V without gzip (x7)
  2. training: launches the 4 real client agents against that server for N rounds and parses
               the per-round "Total" (communication + waiting + local training) and "Train" times
               from their logs; communication overhead = Total - Train

Requirements: each server must be freshly started (current_round == 1). Restart it with
  sudo systemctl restart fedlccf-server
Client models are written to a temporary directory, so the local Store API models are untouched.

Usage (from repo root):
  python -m orchestrator.region_latency \
      --server eastasia=http://20.205.138.153:8000 \
      --server centralindia=http://20.204.47.225:8000 \
      --rounds 20 --dp-sigma 0.05 --dp-count-sigma 5
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from orchestrator.io_benchmark import http_get  # noqa: E402

ROUND_RE = re.compile(r"Client (\d) \[Round (\d+)/\d+\].*Train=([\d.]+)s \| Total=([\d.]+)s")
RMSE_RE = re.compile(r"Client (\d) \[FINAL TEST EVAL\] RMSE=([\d.]+)")


def current_round(url: str) -> int:
    with urllib.request.urlopen(f"{url}/health", timeout=15) as r:
        return int(json.loads(r.read())["current_round"])


def measure_network(url: str, health_n: int, download_n: int) -> Dict[str, Any]:
    health = sorted(http_get(f"{url}/health", True)["ms"] for _ in range(health_n))
    dl = [http_get(f"{url}/api/v1/fl/get_global_factors/0", False) for _ in range(download_n)]
    return {
        "health_ms_median": round(statistics.median(health), 1),
        "health_ms_p95": round(health[int(0.95 * (len(health) - 1))], 1),
        "health_ms_min": round(health[0], 1),
        "download_v_ms_median": round(statistics.median(d["ms"] for d in dl), 1),
        "download_v_bytes": dl[-1]["wire_bytes"],
    }


def run_training(url: str, rounds: int, extra: List[str], log_dir: Path) -> Dict[str, Any]:
    model_dir = Path(tempfile.mkdtemp(prefix="fedlccf-region-models-"))
    procs, logs = [], []
    t0 = time.perf_counter()
    for cid in range(1, 5):
        log = log_dir / f"client_{cid}.log"
        logs.append(log)
        cmd = [sys.executable, "-m", "client_ml.client_agent", "--client-id", str(cid),
               "--db-path", str(_ROOT / "data" / f"client_{cid}.db"), "--server-url", url,
               "--rounds", str(rounds), "--model-dir", str(model_dir), *extra]
        procs.append(subprocess.Popen(cmd, cwd=_ROOT, stdout=log.open("w"), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    wall = time.perf_counter() - t0

    per_round: Dict[int, List[Dict[str, float]]] = {}
    rmse: Dict[int, float] = {}
    for log in logs:
        for line in log.read_text().splitlines():
            m = ROUND_RE.search(line)
            if m:
                per_round.setdefault(int(m[2]), []).append({"client": int(m[1]), "train": float(m[3]), "total": float(m[4])})
            m = RMSE_RE.search(line)
            if m:
                rmse[int(m[1])] = float(m[2])

    # A round ends when the slowest cinema has its new global V: use the max Total per round.
    round_total = [max(x["total"] for x in per_round[r]) for r in sorted(per_round)]
    round_train = [max(x["train"] for x in per_round[r]) for r in sorted(per_round)]
    comm = [t - tr for t, tr in zip(round_total, round_train)]
    return {
        "exit_codes": codes,
        "rounds_completed": len(round_total),
        "wall_seconds": round(wall, 2),
        "round_total_s_median": round(statistics.median(round_total), 3),
        "round_total_s_mean": round(statistics.mean(round_total), 3),
        "round_train_s_median": round(statistics.median(round_train), 3),
        "round_comm_s_median": round(statistics.median(comm), 3),
        "round_total_s": [round(x, 2) for x in round_total],
        "client_rmse": rmse,
        "logs": str(log_dir),
    }


def plot(results: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["region"] for r in results]
    colors = ["#1f5fa8", "#d9822b", "#2e7d4f", "#7b3fa0"][: len(names)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=150)
    panels = [
        ("Độ trễ /health (trung vị)", "ms", [r["network"]["health_ms_median"] for r in results]),
        ("Tải V 1.1 MB (trung vị)", "ms", [r["network"]["download_v_ms_median"] for r in results]),
        ("Thời gian 1 round (trung vị)", "s", [r["training"]["round_total_s_median"] for r in results]),
        ("Tổng 20 round", "s", [r["training"]["wall_seconds"] for r in results]),
    ]
    for ax, (title, unit, vals) in zip(axes[:4], panels):
        bars = ax.bar(names, vals, color=colors, width=0.55)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(unit)
        ax.margins(y=0.18)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Độ trễ khi đặt server ở các region khác nhau (client ở Việt Nam)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    for r, c in zip(results, colors):
        ys = r["training"]["round_total_s"]
        ax.plot(range(1, len(ys) + 1), ys, marker="o", ms=3, color=c, label=r["region"])
    ax.set_xlabel("Round")
    ax.set_ylabel("Thời gian round (s)")
    ax.set_title("Thời gian từng round theo region")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path.with_name(path.stem + "_rounds.png"))
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fed-LCCF region latency experiment (rubric 3.3)")
    p.add_argument("--server", action="append", required=True, help="name=url, repeat for each region")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--health-n", type=int, default=30)
    p.add_argument("--download-n", type=int, default=7)
    p.add_argument("--dp-sigma", type=float, default=0.0)
    p.add_argument("--dp-count-sigma", type=float, default=0.0)
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--output", type=str, default=str(_ROOT / "region_latency.json"))
    p.add_argument("--plot", type=str, default=str(_ROOT / "region_latency.png"))
    args = p.parse_args(argv)

    extra = []
    if args.dp_sigma > 0:
        extra += ["--dp-sigma", str(args.dp_sigma)]
    if args.dp_count_sigma > 0:
        extra += ["--dp-count-sigma", str(args.dp_count_sigma)]

    servers = [s.split("=", 1) for s in args.server]
    if not args.skip_training:
        busy = [(n, u, current_round(u)) for n, u in servers if current_round(u) != 1]
        if busy:
            for n, u, r in busy:
                print(f"Server {n} ({u}) is at round {r}; restart it first: sudo systemctl restart fedlccf-server")
            return 2

    results = []
    run_dir = Path(tempfile.mkdtemp(prefix="fedlccf-region-logs-"))
    for name, url in servers:
        print(f"\n== {name}: {url}")
        res: Dict[str, Any] = {"region": name, "url": url, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        res["network"] = measure_network(url, args.health_n, args.download_n)
        print(f"   /health median {res['network']['health_ms_median']} ms, download V {res['network']['download_v_ms_median']} ms")
        if not args.skip_training:
            log_dir = run_dir / name
            log_dir.mkdir(parents=True)
            res["training"] = run_training(url, args.rounds, extra, log_dir)
            t = res["training"]
            print(f"   {t['rounds_completed']} rounds in {t['wall_seconds']} s; round median {t['round_total_s_median']} s "
                  f"(train {t['round_train_s_median']} s + comm/wait {t['round_comm_s_median']} s)")
        results.append(res)

    Path(args.output).write_text(json.dumps({"rounds": args.rounds, "dp_sigma": args.dp_sigma,
                                             "dp_count_sigma": args.dp_count_sigma, "results": results},
                                            indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.skip_training:
        plot(results, Path(args.plot))
        base = results[0]
        print(f"\n{'region':14s} {'health ms':>10s} {'V ms':>8s} {'round s':>8s} {'20 rounds s':>12s}")
        for r in results:
            print(f"{r['region']:14s} {r['network']['health_ms_median']:10.1f} {r['network']['download_v_ms_median']:8.1f} "
                  f"{r['training']['round_total_s_median']:8.2f} {r['training']['wall_seconds']:12.1f}")
        for r in results[1:]:
            print(f"{r['region']} vs {base['region']}: health x{r['network']['health_ms_median']/base['network']['health_ms_median']:.2f}, "
                  f"round x{r['training']['round_total_s_median']/base['training']['round_total_s_median']:.2f}, "
                  f"20 rounds x{r['training']['wall_seconds']/base['training']['wall_seconds']:.2f}")
        print(f"\nSaved {args.output}, {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
