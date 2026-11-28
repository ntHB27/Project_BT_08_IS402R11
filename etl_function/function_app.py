"""
Azure Functions app (Python v2 programming model) for the Fed-LCCF ETL pipeline (rubric 3.2).

Functions:
  etl_collect   Timer, every day 02:00 UTC   Extract the source archive into raw/; if it changed,
                                             Transform + Load into processed/
  etl_sweep     Timer, every 10 minutes      If raw/ml-100k.zip was replaced by someone (manual upload),
                                             Transform + Load it
  etl_run       HTTP  GET/POST /api/etl/run  Run the whole ETL now (?force=1 to rebuild)
  etl_status    HTTP  GET /api/etl/status    Return processed/manifest.json

Storage connection (first match wins):
  ETL_STORAGE_CONNECTION  connection string of the storage account holding raw/ and processed/
  AzureWebJobsStorage     connection string (the Function App's own storage account)
  AzureWebJobsStorage__accountName + managed identity (needs "Storage Blob Data Contributor")

No Event Grid subscription is needed (the sweep timer replaces a blob trigger), so the app works
with permissions limited to a resource group.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

import azure.functions as func
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContentSettings

import etl_core

app = func.FunctionApp()


class BlobStore:
    """etl_core.Store implementation backed by Azure Blob Storage."""

    def __init__(self) -> None:
        conn = os.environ.get("ETL_STORAGE_CONNECTION") or os.environ.get("AzureWebJobsStorage")
        if conn and any(k in conn for k in ("AccountKey=", "SharedAccessSignature=", "UseDevelopmentStorage=")):
            self.svc = BlobServiceClient.from_connection_string(conn)
        else:
            from azure.identity import DefaultAzureCredential

            account = os.environ["AzureWebJobsStorage__accountName"]
            self.svc = BlobServiceClient(f"https://{account}.blob.core.windows.net", credential=DefaultAzureCredential())
        for c in (etl_core.RAW_CONTAINER, etl_core.PROCESSED_CONTAINER):
            try:
                self.svc.create_container(c)
            except ResourceExistsError:
                pass

    def _blob(self, container: str, name: str):
        return self.svc.get_blob_client(container, name)

    def get(self, container: str, name: str) -> Optional[bytes]:
        try:
            return self._blob(container, name).download_blob().readall()
        except ResourceNotFoundError:
            return None

    def put(self, container: str, name: str, data: bytes, metadata: Optional[Dict[str, str]] = None) -> None:
        ctype = "application/json" if name.endswith(".json") else "text/csv" if name.endswith(".csv") else "application/octet-stream"
        self._blob(container, name).upload_blob(data, overwrite=True, metadata=metadata or {},
                                                content_settings=ContentSettings(content_type=ctype))

    def metadata(self, container: str, name: str) -> Optional[Dict[str, str]]:
        try:
            return dict(self._blob(container, name).get_blob_properties().metadata or {})
        except ResourceNotFoundError:
            return None

    def list(self, container: str) -> list:
        return sorted(b.name for b in self.svc.get_container_client(container).list_blobs())


@app.timer_trigger(arg_name="timer", schedule="0 0 2 * * *", run_on_startup=False, use_monitor=True)
def etl_collect(timer: func.TimerRequest) -> None:
    result = etl_core.run_etl(BlobStore(), os.environ.get("ETL_SOURCE_URL", etl_core.SOURCE_URL))
    logging.info("etl_collect: %s", json.dumps(result, default=str)[:2000])


@app.timer_trigger(arg_name="timer", schedule="0 */10 * * * *", run_on_startup=False, use_monitor=True)
def etl_sweep(timer: func.TimerRequest) -> None:
    store = BlobStore()
    if etl_core.needs_processing(store):
        manifest = etl_core.transform_load(store)
        logging.info("etl_sweep: processed new raw archive in %.1fs", manifest["total_seconds"])
    else:
        logging.info("etl_sweep: nothing new in raw/")


@app.route(route="etl/run", methods=["GET", "POST"], auth_level=func.AuthLevel.FUNCTION)
def etl_run(req: func.HttpRequest) -> func.HttpResponse:
    force = req.params.get("force") in ("1", "true", "yes")
    result = etl_core.run_etl(BlobStore(), os.environ.get("ETL_SOURCE_URL", etl_core.SOURCE_URL), force=force)
    return func.HttpResponse(json.dumps(result, indent=2, default=str), mimetype="application/json")


@app.route(route="etl/status", methods=["GET"], auth_level=func.AuthLevel.FUNCTION)
def etl_status(req: func.HttpRequest) -> func.HttpResponse:
    data = BlobStore().get(etl_core.PROCESSED_CONTAINER, "manifest.json")
    if data is None:
        return func.HttpResponse('{"status": "no ETL run yet"}', status_code=404, mimetype="application/json")
    return func.HttpResponse(data, mimetype="application/json")
