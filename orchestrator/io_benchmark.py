"""
I/O & performance benchmark for Fed-LCCF (rubric 1.3, 3.1, 3.4).

Measures, on the machine it runs on:
  1. storage  : size + write/read time of one cinema's ratings in SQLite / CSV / JSON / NPZ
  2. access   : SQLite -> training arrays, SQLite -> CSR sparse matrix, CSR vs dense memory
  3. payload  : size + encode/decode time of the uploaded item factors V (dense/sparse, JSON/gzip/binary)
  4. network  : (optional, --server-url) /health latency and download of V with / without gzip
  5. compute  : one local training round per cinema, and a full 20-round Fed-LCCF run

Run it on a laptop and on the Azure VM, then compare:
  python -m orchestrator.io_benchmark --label laptop   --server-url http://20.205.138.153:8000
  python -m orchestrator.io_benchmark --label azure-vm --server-url http://localhost:8000
  python -m orchestrator.io_benchmark --compare io_benchmark_laptop.json io_benchmark_azure-vm.json

Only GET requests are sent: the benchmark never changes the server's training state.

Cloud storage (rubric 3.1): if $ETL_STORAGE_CONNECTION holds the connection string of the ETL storage
account, the same files are also uploaded to / downloaded from Azure Blob Storage (container `iobench`,
blobs deleted afterwards). Needs `pip install azure-storage-blob`.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import platform
import sqlite3
import statistics
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import scipy.sparse as sp

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from client_ml.local_mf import DEFAULT_NUM_ITEMS, DEFAULT_NUM_USERS, MatrixFactorization  # noqa: E402
from data.client_data_loader import ClientDataLoader  # noqa: E402

DATA_DIR = _ROOT / "data"
LATENT_DIM = 32


# ------------------------------------------------------------------ helpers
def timed(fn: Callable[[], Any], repeats: int) -> Dict[str, float]:
    """Run fn `repeats` times, return median / min milliseconds and the last result."""
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {"ms_median": round(statistics.median(times), 3), "ms_min": round(min(times), 3), "_result": result}


def strip(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def read_ratings(db: Path) -> np.ndarray:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT user_id, item_id, rating, timestamp FROM ratings").fetchall()
    finally:
        con.close()
    return np.asarray(rows, dtype=np.float64)


# ------------------------------------------------------------------ 1. storage formats
def bench_storage(client_id: int, repeats: int, tmp: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Write/read one cinema's ratings in each format on the local disk. Files stay in `tmp`
    (each row records its path) so bench_blob can reuse them."""
    src = DATA_DIR / f"client_{client_id}.db"
    arr = read_ratings(src)
    n = len(arr)
    out: List[Dict[str, Any]] = []
    tmp = tmp or Path(tempfile.mkdtemp(prefix="fedlccf-io-"))

    def sqlite_write(p: Path) -> None:
        if p.exists():
            p.unlink()
        con = sqlite3.connect(p)
        try:
            with con:
                con.execute("CREATE TABLE ratings (user_id INTEGER, item_id INTEGER, rating REAL, timestamp INTEGER)")
                con.executemany("INSERT INTO ratings VALUES (?,?,?,?)",
                                [(int(u), int(i), float(r), int(t)) for u, i, r, t in arr])
                con.execute("CREATE INDEX idx_user ON ratings(user_id)")
        finally:
            con.close()

    def sqlite_read(p: Path) -> int:
        con = sqlite3.connect(p)
        try:
            return len(con.execute("SELECT user_id, item_id, rating FROM ratings").fetchall())
        finally:
            con.close()

    def csv_write(p: Path) -> None:
        np.savetxt(p, arr, fmt="%d,%d,%.1f,%d", header="user_id,item_id,rating,timestamp", comments="")

    def csv_read(p: Path) -> int:
        return len(np.loadtxt(p, delimiter=",", skiprows=1))

    def json_write(p: Path) -> None:
        p.write_text(json.dumps([{"user_id": int(u), "item_id": int(i), "rating": float(r), "timestamp": int(t)}
                                 for u, i, r, t in arr]))

    def json_read(p: Path) -> int:
        return len(json.loads(p.read_text()))

    def npz_write(p: Path) -> None:
        np.savez_compressed(p, user_id=arr[:, 0].astype(np.int32), item_id=arr[:, 1].astype(np.int32),
                            rating=arr[:, 2].astype(np.float32), timestamp=arr[:, 3].astype(np.int64))

    def npz_read(p: Path) -> int:
        with np.load(p) as z:
            return len(z["rating"])

    def csr_write(p: Path) -> None:
        m = sp.csr_matrix((arr[:, 2].astype(np.float32), (arr[:, 0].astype(np.int32), arr[:, 1].astype(np.int32))),
                          shape=(DEFAULT_NUM_USERS, DEFAULT_NUM_ITEMS))
        sp.save_npz(p, m, compressed=True)

    def csr_read(p: Path) -> int:
        return sp.load_npz(p).nnz

    for name, ext, w, r in [
        ("SQLite (+index)", ".db", sqlite_write, sqlite_read),
        ("CSV", ".csv", csv_write, csv_read),
        ("JSON", ".json", json_write, json_read),
        ("NPZ (columns, compressed)", ".npz", npz_write, npz_read),
        ("CSR sparse (.npz)", ".csr.npz", csr_write, csr_read),
    ]:
        p = tmp / f"ratings{ext}"
        wt = timed(lambda: w(p), max(1, repeats // 2))
        rt = timed(lambda: r(p), repeats)
        out.append({"client": client_id, "format": name, "rows": n, "bytes": p.stat().st_size,
                    "write_ms": wt["ms_median"], "read_ms": rt["ms_median"], "_path": p})
    return out


# ------------------------------------------------------------------ 1b. cloud storage (Azure Blob)
BLOB_CONN_ENV = "ETL_STORAGE_CONNECTION"
BLOB_CONTAINER = "iobench"


def bench_blob(storage_rows: List[Dict[str, Any]], repeats: int) -> Optional[Dict[str, Any]]:
    """Upload / download the same files as bench_storage to Azure Blob Storage.

    Uses the connection string in $ETL_STORAGE_CONNECTION (the ETL storage account). Blobs go to a
    private container `iobench`; they are deleted afterwards. Returns None when the variable is unset.
    """
    conn = os.environ.get(BLOB_CONN_ENV)
    if not conn:
        return None
    from azure.core.exceptions import ResourceExistsError
    from azure.storage.blob import BlobServiceClient

    svc = BlobServiceClient.from_connection_string(conn)
    container = svc.get_container_client(BLOB_CONTAINER)
    try:
        container.create_container()
    except ResourceExistsError:
        pass

    ping = [timed(lambda: container.get_container_properties(), 1)["ms_median"] for _ in range(max(repeats * 2, 10))]
    rows: List[Dict[str, Any]] = []
    try:
        for s in storage_rows:
            data = s["_path"].read_bytes()
            blob = container.get_blob_client(f"{platform.node() or 'machine'}-{s['_path'].name}")
            up = timed(lambda: blob.upload_blob(data, overwrite=True), max(1, repeats // 2))
            down = timed(lambda: blob.download_blob().readall(), repeats)
            assert len(down["_result"]) == len(data)
            blob.delete_blob()
            rows.append({"format": s["format"], "bytes": len(data),
                         "upload_ms": up["ms_median"], "download_ms": down["ms_median"]})
    finally:
        svc.close()
    return {"account": svc.account_name, "container": BLOB_CONTAINER,
            "ping_ms_median": round(statistics.median(ping), 2), "files": rows}


# ------------------------------------------------------------------ 2. data access
def bench_access(repeats: int) -> List[Dict[str, Any]]:
    out = []
    for cid in range(1, 5):
        loader = ClientDataLoader(DATA_DIR / f"client_{cid}.db")
        samples = timed(loader.get_train_samples, repeats)
        csr = timed(lambda: loader.load_sparse_matrix(DEFAULT_NUM_USERS, DEFAULT_NUM_ITEMS), repeats)
        m: sp.csr_matrix = csr["_result"]
        csr_bytes = m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        dense_bytes = DEFAULT_NUM_USERS * DEFAULT_NUM_ITEMS * 4
        out.append({
            "client": cid, "ratings": int(m.nnz),
            "db_bytes": (DATA_DIR / f"client_{cid}.db").stat().st_size,
            "sqlite_to_arrays_ms": samples["ms_median"], "sqlite_to_csr_ms": csr["ms_median"],
            "csr_memory_bytes": int(csr_bytes), "dense_memory_bytes": int(dense_bytes),
            "density_pct": round(100.0 * m.nnz / (DEFAULT_NUM_USERS * DEFAULT_NUM_ITEMS), 3),
        })
    return out


# ------------------------------------------------------------------ 3. upload payload
def bench_payload(repeats: int) -> List[Dict[str, Any]]:
    out = []
    for cid in (1, 4):
        loader = ClientDataLoader(DATA_DIR / f"client_{cid}.db")
        mf = MatrixFactorization(client_id=cid, latent_dim=LATENT_DIM, random_state=42)
        mf.set_interaction_counts(loader.get_interaction_counts(DEFAULT_NUM_ITEMS))
        u, i, r = loader.get_train_samples()
        mf.fit(u, i, r, epochs=1)
        dense = mf.get_upload_payload_dict(round_num=1, client_id=cid, sparse=False)
        sparse = mf.get_upload_payload_dict(round_num=1, client_id=cid, sparse=True)
        v = mf.get_item_factors().astype(np.float32)

        def npy_bytes(x: np.ndarray) -> bytes:
            buf = io.BytesIO()
            np.save(buf, x)
            return buf.getvalue()

        variants = [
            ("Dense JSON", lambda: json.dumps(dense).encode(), lambda b: json.loads(b)),
            ("Dense JSON + gzip", lambda: gzip.compress(json.dumps(dense).encode()), lambda b: json.loads(gzip.decompress(b))),
            ("Sparse JSON", lambda: json.dumps(sparse).encode(), lambda b: json.loads(b)),
            ("Sparse JSON + gzip", lambda: gzip.compress(json.dumps(sparse).encode()), lambda b: json.loads(gzip.decompress(b))),
            ("Binary float32 (.npy)", lambda: npy_bytes(v), lambda b: np.load(io.BytesIO(b))),
            ("Binary float16 (.npy)", lambda: npy_bytes(v.astype(np.float16)), lambda b: np.load(io.BytesIO(b))),
        ]
        for name, enc, dec in variants:
            e = timed(enc, repeats)
            blob = e["_result"]
            d = timed(lambda: dec(blob), repeats)
            out.append({"client": cid, "format": name, "bytes": len(blob),
                        "encode_ms": e["ms_median"], "decode_ms": d["ms_median"],
                        "observed_items": int((loader.get_interaction_counts(DEFAULT_NUM_ITEMS) > 0).sum())})
    return out


# ------------------------------------------------------------------ 4. network
def http_get(url: str, gzip_ok: bool) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip" if gzip_ok else "identity"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
        enc = resp.headers.get("Content-Encoding", "")
    t_net = (time.perf_counter() - t0) * 1000.0
    body = gzip.decompress(raw) if enc == "gzip" else raw
    json.loads(body)
    return {"ms": t_net, "wire_bytes": len(raw), "body_bytes": len(body), "encoding": enc or "identity"}


def bench_network(server: str, repeats: int) -> Dict[str, Any]:
    server = server.rstrip("/")
    health = [http_get(f"{server}/health", True)["ms"] for _ in range(max(repeats * 4, 20))]
    hs = sorted(health)
    res: Dict[str, Any] = {
        "server": server,
        "health_ms_median": round(statistics.median(hs), 2),
        "health_ms_p95": round(hs[int(0.95 * (len(hs) - 1))], 2),
        "health_ms_min": round(hs[0], 2),
        "downloads": [],
    }
    for gz in (False, True):
        runs = [http_get(f"{server}/api/v1/fl/get_global_factors/0", gz) for _ in range(repeats)]
        res["downloads"].append({
            "what": "GET global V (round 0)", "gzip": gz,
            "wire_bytes": runs[-1]["wire_bytes"], "body_bytes": runs[-1]["body_bytes"],
            "ms_median": round(statistics.median(r["ms"] for r in runs), 2),
        })
    try:
        runs = [http_get(f"{server}/api/v1/model/items/49/similar?k=10", True) for _ in range(repeats)]
        res["recommend_api_ms_median"] = round(statistics.median(r["ms"] for r in runs), 2)
    except Exception as exc:  # recommend API not deployed / no model yet
        res["recommend_api_ms_median"] = None
        res["recommend_api_error"] = str(exc)
    return res


# ------------------------------------------------------------------ 5. compute
def bench_compute(repeats: int, rounds: int) -> Dict[str, Any]:
    per_client = []
    for cid in range(1, 5):
        loader = ClientDataLoader(DATA_DIR / f"client_{cid}.db")
        u, i, r = loader.get_train_samples()

        def one_round() -> None:
            mf = MatrixFactorization(client_id=cid, latent_dim=LATENT_DIM, random_state=42)
            mf.set_interaction_counts(loader.get_interaction_counts(DEFAULT_NUM_ITEMS))
            mf.fit(u, i, r, epochs=5)

        t = timed(one_round, max(1, repeats // 2))
        per_client.append({"client": cid, "ratings": int(len(r)), "local_round_5_epochs_ms": t["ms_median"]})

    from orchestrator.benchmark import BenchmarkRunner  # heavy import (Leiden), keep local

    runner = BenchmarkRunner(rounds=rounds, seed=42)
    t0 = time.perf_counter()
    last = runner.run_scenario_fed_lccf()[-1]
    return {"local_round": per_client,
            "fed_lccf_full_run": {"rounds": rounds, "seconds": round(time.perf_counter() - t0, 3),
                                  "global_rmse": round(float(last["global_rmse"]), 4)}}


# ------------------------------------------------------------------ report
def machine_info(label: str) -> Dict[str, Any]:
    return {"label": label, "hostname": platform.node(), "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(), "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def print_report(rep: Dict[str, Any]) -> None:
    m = rep["machine"]
    print(f"\n=== I/O benchmark: {m['label']} ({m['os']}, {m['machine']}, {m['cpu_count']} CPU, Python {m['python']}) ===")
    print("\n[1] Storage formats (Client 1, ratings table)")
    print(f"  {'format':28s} {'size KB':>9s} {'write ms':>10s} {'read ms':>9s}")
    for s in rep["storage"]:
        print(f"  {s['format']:28s} {s['bytes']/1024:9.1f} {s['write_ms']:10.2f} {s['read_ms']:9.2f}")
    b = rep.get("blob")
    if b:
        print(f"\n[1b] Azure Blob Storage ({b['account']}/{b['container']}), ping median {b['ping_ms_median']} ms")
        print(f"  {'format':28s} {'size KB':>9s} {'upload ms':>10s} {'download ms':>12s}")
        for f in b["files"]:
            print(f"  {f['format']:28s} {f['bytes']/1024:9.1f} {f['upload_ms']:10.2f} {f['download_ms']:12.2f}")
    else:
        print(f"\n[1b] Azure Blob Storage: skipped (set ${BLOB_CONN_ENV} to measure)")
    print("\n[2] Data access per cinema")
    print(f"  {'client':6s} {'ratings':>8s} {'DB KB':>8s} {'->arrays ms':>12s} {'->CSR ms':>9s} {'CSR KB':>8s} {'dense KB':>9s} {'density%':>9s}")
    for a in rep["access"]:
        print(f"  {a['client']:<6d} {a['ratings']:8d} {a['db_bytes']/1024:8.0f} {a['sqlite_to_arrays_ms']:12.2f} "
              f"{a['sqlite_to_csr_ms']:9.2f} {a['csr_memory_bytes']/1024:8.0f} {a['dense_memory_bytes']/1024:9.0f} {a['density_pct']:9.2f}")
    print("\n[3] Upload payload of V (1682 x 32)")
    print(f"  {'client':6s} {'format':24s} {'size KB':>9s} {'encode ms':>10s} {'decode ms':>10s}")
    for p in rep["payload"]:
        print(f"  {p['client']:<6d} {p['format']:24s} {p['bytes']/1024:9.1f} {p['encode_ms']:10.2f} {p['decode_ms']:10.2f}")
    if rep.get("network"):
        n = rep["network"]
        print(f"\n[4] Network -> {n['server']}")
        print(f"  /health latency: median {n['health_ms_median']} ms, p95 {n['health_ms_p95']} ms, min {n['health_ms_min']} ms")
        for d in n["downloads"]:
            print(f"  {d['what']} gzip={str(d['gzip']):5s}: {d['wire_bytes']/1024:8.1f} KB on wire, {d['ms_median']} ms")
        print(f"  /api/v1/model/items/49/similar: {n.get('recommend_api_ms_median')} ms")
    c = rep["compute"]
    print("\n[5] Compute")
    for lr in c["local_round"]:
        print(f"  Client {lr['client']} ({lr['ratings']} ratings): one local round (5 epochs) = {lr['local_round_5_epochs_ms']:.1f} ms")
    f = c["fed_lccf_full_run"]
    print(f"  Fed-LCCF {f['rounds']} rounds (in-process, 1 epoch/round): {f['seconds']} s, global RMSE {f['global_rmse']}")


def compare(paths: List[str], out_png: Path, out_md: Optional[Path] = None) -> None:
    """Combine result JSON files (e.g. laptop vs Azure VM) into a table, a Markdown file and a 3x3 chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = [json.loads(Path(p).read_text()) for p in paths]
    labels = [r["machine"]["label"] for r in reps]

    def storage(fmt_prefix: str, key: str) -> Callable[[Dict[str, Any]], float]:
        return lambda r: next(s for s in r["storage"] if s["format"].startswith(fmt_prefix))[key]

    def blob(fmt_prefix: str, key: str) -> Callable[[Dict[str, Any]], Optional[float]]:
        return lambda r: next((f[key] for f in (r.get("blob") or {}).get("files", []) if f["format"].startswith(fmt_prefix)), None)

    def download(gz: bool) -> Callable[[Dict[str, Any]], Optional[float]]:
        return lambda r: next((d["ms_median"] for d in (r.get("network") or {}).get("downloads", []) if d["gzip"] == gz), None)

    # (group, Vietnamese title, unit, extractor)
    rows = [
        ("Đọc ghi dữ liệu", "Đọc SQLite (Rạp 1)", "ms", storage("SQLite", "read_ms")),
        ("Đọc ghi dữ liệu", "Ghi SQLite (Rạp 1)", "ms", storage("SQLite", "write_ms")),
        ("Đọc ghi dữ liệu", "SQLite → ma trận CSR (Rạp 1)", "ms", lambda r: r["access"][0]["sqlite_to_csr_ms"]),
        ("Blob Storage", "Ghi SQLite lên Blob (Rạp 1)", "ms", blob("SQLite", "upload_ms")),
        ("Blob Storage", "Đọc SQLite từ Blob (Rạp 1)", "ms", blob("SQLite", "download_ms")),
        ("Blob Storage", "Đọc CSR từ Blob (Rạp 1)", "ms", blob("CSR", "download_ms")),
        ("Tính toán", "Train 1 round Rạp 1 (5 epoch)", "ms", lambda r: r["compute"]["local_round"][0]["local_round_5_epochs_ms"]),
        ("Tính toán", "Fed-LCCF 20 round", "s", lambda r: r["compute"]["fed_lccf_full_run"]["seconds"]),
        ("Tính toán", "Nén V bằng gzip", "ms", lambda r: next(p for p in r["payload"] if p["client"] == 1 and p["format"] == "Dense JSON + gzip")["encode_ms"]),
        ("Mạng", "Độ trễ /health (trung vị)", "ms", lambda r: (r.get("network") or {}).get("health_ms_median")),
        ("Mạng", "Tải V không nén", "ms", download(False)),
        ("Mạng", "Tải V có gzip", "ms", download(True)),
    ]

    table = []
    for group, name, unit, fn in rows:
        vals = []
        for r in reps:
            try:
                vals.append(fn(r))
            except Exception:
                vals.append(None)
        table.append((group, name, unit, vals))

    print(f"\n{'metric':40s} " + " ".join(f"{lab:>14s}" for lab in labels))
    for group, name, unit, vals in table:
        print(f"{name + ' (' + unit + ')':40s} " + " ".join(f"{(v if v is not None else '-'):>14}" for v in vals))
    for r in reps:
        m = r["machine"]
        print(f"  {m['label']}: {m['os']} {m['machine']}, {m['cpu_count']} CPU, Python {m['python']}")

    if out_md is not None:
        lines = ["| Nhóm | Phép đo | " + " | ".join(labels) + " |", "|---|---|" + "---:|" * len(labels)]
        for group, name, unit, vals in table:
            lines.append(f"| {group} | {name} ({unit}) | " + " | ".join("-" if v is None else f"{v:g}" for v in vals) + " |")
        lines.append("")
        for r in reps:
            m = r["machine"]
            lines.append(f"- **{m['label']}**: {m['os']}, {m['machine']}, {m['cpu_count']} CPU, Python {m['python']}, đo lúc {m['time']}")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved {out_md}")

    plotted = [t for t in table if all(x is not None for x in t[3])]
    ncols = 3
    nrows = (len(plotted) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.1 * nrows), dpi=150)
    colors = ["#1f5fa8", "#d9822b", "#2e7d4f", "#7b3fa0"]
    flat = np.atleast_1d(axes).ravel()
    for ax, (group, name, unit, vals) in zip(flat, plotted):
        bars = ax.bar(range(len(vals)), vals, color=colors[: len(vals)], width=0.6)
        ax.set_xticks(range(len(vals)), labels, fontsize=9)
        ax.set_title(f"{group}: {name}", fontsize=9)
        ax.set_ylabel(unit, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.margins(y=0.18)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    for ax in flat[len(plotted):]:
        ax.axis("off")
    fig.suptitle("So sánh " + " và ".join(labels) + " (thấp hơn = nhanh hơn)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved {out_png}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Fed-LCCF I/O & performance benchmark")
    p.add_argument("--label", type=str, default=platform.node() or "machine")
    p.add_argument("--server-url", type=str, default=None, help="Measure network against this server (GET only)")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--rounds", type=int, default=20, help="Rounds for the full Fed-LCCF compute run")
    p.add_argument("--output", type=str, default=None, help="JSON output (default io_benchmark_<label>.json)")
    p.add_argument("--compare", nargs="+", default=None, help="Compare several result JSON files")
    p.add_argument("--compare-plot", type=str, default=str(_ROOT / "io_benchmark_compare.png"))
    p.add_argument("--compare-md", type=str, default=str(_ROOT / "io_benchmark_compare.md"))
    args = p.parse_args(argv)

    if args.compare:
        compare(args.compare, Path(args.compare_plot), Path(args.compare_md))
        return 0

    rep: Dict[str, Any] = {"machine": machine_info(args.label)}
    storage = bench_storage(1, args.repeats)
    rep["storage"] = [strip(s) for s in storage]
    rep["blob"] = bench_blob(storage, args.repeats)
    rep["access"] = bench_access(args.repeats)
    rep["payload"] = bench_payload(args.repeats)
    rep["network"] = bench_network(args.server_url, args.repeats) if args.server_url else None
    rep["compute"] = bench_compute(args.repeats, args.rounds)

    out = Path(args.output) if args.output else _ROOT / f"io_benchmark_{args.label}.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print_report(rep)
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
