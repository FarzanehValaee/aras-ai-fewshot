"""
Standalone synthetic pool generation using the same checkpointed code.
"""

import os
from pathlib import Path

from .artifacts import read_json, fingerprint, write_json
from .dataset import SpiderDataset
from .llm import RouterClient
from .pools import pool_identity, load_synthetic_pool
from .run_state import RunState, run_lock
from .runner import ROOT, prepare_synthetic_pool, export_auxiliary_calls


def prepare_pool(settings, output, *, router=None):
    """Resume partial pool generation or reuse a verified completed JSON."""
    s = {**settings, "synthetic_pool_json": None}
    data = SpiderDataset(ROOT/s["data_dir"], s["split"])
    # Build for the entire split, so later limit/k changes can reuse the pool.
    dbs = sorted({row["db_id"] for row in data.records})
    output = Path(output).resolve()
    work = output.parent / (output.stem + "_checkpoint")
    work.mkdir(parents=True, exist_ok=True)
    with run_lock(work):
        if output.exists():
            load_synthetic_pool(output, s, data, dbs)
            print("Pool already complete:", output)
            return output
        identity = pool_identity(s, data, dbs)
        state = RunState(work, {"pool": identity,
                               "router": fingerprint(os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:8101"))})
        own_router = router is None and s["question_mode"] != "template"
        if own_router:
            token = os.getenv("ROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
            if not token:
                raise RuntimeError("Set ROUTER_API_KEY in .env")
            router = RouterClient(os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:8101"),
                                  token, timeout=s["api_timeout"], connect_timeout=s["connect_timeout"])
        try:
            with state.track_time("synthetic_pool"):
                prepare_synthetic_pool(state, work, s, data, dbs, router)
            bundle = read_json(work/"pools"/"synthetic_pool.json")
            bundle["offline_active_seconds"] = state.active_seconds("synthetic_pool")
            write_json(output, bundle)
        finally:
            export_auxiliary_calls(state, work)
            if own_router:
                router.close()
        print("Pool saved:", output)
        return output
