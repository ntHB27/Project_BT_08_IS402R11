"""Pytest session config: keep model snapshots written by tests out of data/models."""
import os
import tempfile

# Subprocesses (server / client agents launched by the orchestrator tests) inherit this,
# so test runs never overwrite the real trained snapshots used by the web demo.
os.environ.setdefault("FEDLCCF_MODEL_DIR", tempfile.mkdtemp(prefix="fedlccf-test-models-"))
