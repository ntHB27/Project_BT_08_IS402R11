"""
Fed-LCCF ETL core (rubric 3.2): Extract -> Transform -> Load, independent of where files live.

  Extract   : download the MovieLens 100K archive from its public source into  raw/ml-100k.zip
              (skipped when the source has not changed: same SHA-256 as the stored copy)
  Transform : unzip, then run data/preprocess_data.py:run_pipeline (0-based remap, 80/20 split,
              Non-IID partition into 4 cinemas, SQLite databases, item mapping)
  Load      : write client_1..4.db, test.db, test.csv, item_mapping.json and manifest.json to processed/

Storage is abstracted behind a tiny interface so the same code runs:
  - on Azure Functions with Azure Blob Storage (BlobStore, see function_app.py)
  - locally on a folder (LocalStore) for testing:  python -m etl_function.etl_core --local-root /tmp/etl
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import sqlite3
import ssl
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Protocol

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CTX = ssl.create_default_context()

try:  # deployed package: preprocess_data.py is copied next to this file by prepare.sh
    from preprocess_data import run_pipeline
except ImportError:  # running from the repository
    from data.preprocess_data import run_pipeline

logger = logging.getLogger("fedlccf.etl")

SOURCE_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
RAW_CONTAINER = "raw"
PROCESSED_CONTAINER = "processed"
RAW_BLOB = "ml-100k.zip"
OUTPUT_FILES = ["client_1.db", "client_2.db", "client_3.db", "client_4.db", "test.db", "test.csv", "item_mapping.json"]


class Store(Protocol):
    def get(self, container: str, name: str) -> Optional[bytes]: ...
    def put(self, container: str, name: str, data: bytes, metadata: Optional[Dict[str, str]] = None) -> None: ...
    def metadata(self, container: str, name: str) -> Optional[Dict[str, str]]: ...
    def list(self, container: str) -> list: ...


class LocalStore:
    """Folder-backed store: <root>/<container>/<name> plus <name>.meta.json."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _p(self, container: str, name: str) -> Path:
        return self.root / container / name

    def get(self, container, name):
        p = self._p(container, name)
        return p.read_bytes() if p.exists() else None

    def put(self, container, name, data, metadata=None):
        p = self._p(container, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        p.with_name(p.name + ".meta.json").write_text(json.dumps(metadata or {}))

    def metadata(self, container, name):
        m = self._p(container, name).with_name(name + ".meta.json")
        return json.loads(m.read_text()) if m.exists() else None

    def list(self, container):
        d = self.root / container
        return sorted(p.name for p in d.iterdir() if not p.name.endswith(".meta.json")) if d.exists() else []


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ Extract
def extract(store: Store, source_url: str = SOURCE_URL, force: bool = False) -> Dict[str, object]:
    """Download the source archive into raw/. Returns what happened (uploaded or skipped)."""
    t0 = time.perf_counter()
    with urllib.request.urlopen(source_url, timeout=60, context=_SSL_CTX) as resp:
        data = resp.read()
    digest = sha256(data)
    existing = store.metadata(RAW_CONTAINER, RAW_BLOB) or {}
    if not force and existing.get("sha256") == digest:
        logger.info("Extract: source unchanged (sha256 %s), skip", digest[:12])
        return {"uploaded": False, "sha256": digest, "bytes": len(data), "seconds": round(time.perf_counter() - t0, 2)}
    store.put(RAW_CONTAINER, RAW_BLOB, data, {"sha256": digest, "source_url": source_url, "fetched_at": now_iso()})
    logger.info("Extract: uploaded %s (%d bytes, sha256 %s)", RAW_BLOB, len(data), digest[:12])
    return {"uploaded": True, "sha256": digest, "bytes": len(data), "seconds": round(time.perf_counter() - t0, 2)}


# ------------------------------------------------------------------ Transform + Load
def _rows(db: Path) -> int:
    con = sqlite3.connect(db)
    try:
        return int(con.execute("SELECT COUNT(*) FROM ratings").fetchone()[0])
    finally:
        con.close()


def transform_load(store: Store, raw_name: str = RAW_BLOB, seed: int = 42) -> Dict[str, object]:
    """Run the preprocessing pipeline on raw/<raw_name> and write all outputs to processed/."""
    started = now_iso()
    t0 = time.perf_counter()
    archive = store.get(RAW_CONTAINER, raw_name)
    if archive is None:
        raise FileNotFoundError(f"{RAW_CONTAINER}/{raw_name} not found")
    digest = sha256(archive)

    with tempfile.TemporaryDirectory(prefix="fedlccf-etl-") as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            zf.extractall(tmp / "src")
        raw_dirs = [p.parent for p in (tmp / "src").rglob("u.data")]
        if not raw_dirs:
            raise ValueError(f"{raw_name} does not contain MovieLens u.data")
        t_tr = time.perf_counter()
        run_pipeline(raw_dir=raw_dirs[0], output_dir=tmp / "out", seed=seed)
        transform_s = time.perf_counter() - t_tr

        files = {}
        t_ld = time.perf_counter()
        for name in OUTPUT_FILES:
            p = tmp / "out" / name
            data = p.read_bytes()
            info = {"bytes": len(data), "sha256": sha256(data)}
            if name.endswith(".db"):
                info["rows"] = _rows(p)
            files[name] = info
            store.put(PROCESSED_CONTAINER, name, data, {"sha256": info["sha256"], "source_sha256": digest})
        load_s = time.perf_counter() - t_ld

    manifest = {
        "pipeline": "Fed-LCCF ETL (Extract -> Transform -> Load)",
        "source_blob": f"{RAW_CONTAINER}/{raw_name}",
        "source_sha256": digest,
        "seed": seed,
        "started_at": started,
        "finished_at": now_iso(),
        "transform_seconds": round(transform_s, 2),
        "load_seconds": round(load_s, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "files": files,
    }
    store.put(PROCESSED_CONTAINER, "manifest.json", json.dumps(manifest, indent=2).encode(), {"source_sha256": digest})
    logger.info("Transform+Load: %s done in %.1fs", raw_name, manifest["total_seconds"])
    return manifest


def needs_processing(store: Store, raw_name: str = RAW_BLOB) -> bool:
    """True when raw/<raw_name> exists and differs from what processed/manifest.json was built from."""
    raw_meta = store.metadata(RAW_CONTAINER, raw_name)
    if raw_meta is None and store.get(RAW_CONTAINER, raw_name) is None:
        return False
    raw_sha = (raw_meta or {}).get("sha256") or sha256(store.get(RAW_CONTAINER, raw_name) or b"")
    done = (store.metadata(PROCESSED_CONTAINER, "manifest.json") or {}).get("source_sha256")
    return raw_sha != done


def run_etl(store: Store, source_url: str = SOURCE_URL, force: bool = False) -> Dict[str, object]:
    """Full E -> T -> L. Transform+Load only runs when the raw archive changed (or force)."""
    ext = extract(store, source_url, force=force)
    if force or needs_processing(store):
        return {"extract": ext, "transform_load": transform_load(store)}
    return {"extract": ext, "transform_load": "skipped (processed/ already up to date)"}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run the Fed-LCCF ETL against a local folder (test mode)")
    ap.add_argument("--local-root", type=Path, required=True)
    ap.add_argument("--source-url", default=SOURCE_URL)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    print(json.dumps(run_etl(LocalStore(a.local_root), a.source_url, a.force), indent=2, default=str))
