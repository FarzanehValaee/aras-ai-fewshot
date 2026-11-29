"""Build and reuse static or SQLite-validated demonstration pools."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from aras_text2sql.pools.synthetic import (
    candidates_to_items,
    generate_candidates,
    prepare_schema,
    schema_summary,
    validate_candidates,
)
from aras_text2sql.pools.rephrase import rephrase_sql_to_questions
from ..config import load
from ..inference.router import DownstreamError

from ..datasets import ROOT, Dataset, read_json
from ..artifacts import atomic_bytes, file_hash, fingerprint, write_json
from .static import load_frozen


def profile_settings(name, config=None):
    cfg = config or load()
    if name not in cfg["profiles"]:
        raise ValueError(f"Unknown profile: {name}")
    return {**cfg["profiles"][name], "seed": cfg["seed"]}


@dataclass
class Pool:
    rows: list[dict]
    stats: dict


class Pools:
    """Run-scoped cache. Both synthetic text variants derive from one SQL base."""

    def __init__(self, dataset: Dataset, *, router=None, output=None, saved_run=None, base_run=None, retry_failed=False):
        self.dataset = dataset
        self.router = router
        self.output = output
        self.bases = {}
        self.variants = {}
        self.state = None
        self.retry_failed = retry_failed
        self.saved_run = saved_run
        self.base_run = base_run
        self.saved_manifest = read_json(saved_run / "manifest.json") if saved_run else None
        self.base_manifest = read_json(base_run / "manifest.json") if base_run else None
        if self.saved_manifest and (self.saved_manifest["dataset"], self.saved_manifest["split"]) != (
            dataset.name, dataset.split,
        ):
            raise ValueError("The saved pools belong to another dataset or split.")
        if self.base_manifest and (self.base_manifest["dataset"], self.base_manifest["split"]) != (
            dataset.name, dataset.split,
        ):
            raise ValueError("The saved SQL bases belong to another dataset or split.")

    def validate_origin(self, model, prompt_version, files, inputs):
        for manifest in (self.saved_manifest, self.base_manifest):
            if manifest is None:
                continue
            if manifest.get("completed") is False or manifest.get("subset") != self.dataset.subset:
                raise ValueError("Saved pools are incomplete or use another subset.")
            for key, value in manifest.get("input_sha256", {}).items():
                if key.startswith("db:") and key in inputs and inputs[key] != value:
                    raise ValueError(f"Saved pool database changed: {key[3:]}.")
            recorded = manifest.get("pool_code")
            self._check_code(recorded, files, "synthesis")
        self.rephrase_identity = (model, prompt_version, files)

    @staticmethod
    def _check_code(recorded, current, key):
        if recorded and recorded.get(key) != current[key]:
            raise ValueError(f"Saved pool {key} settings changed. Build a fresh pool.")

    def _base(self, db_id):
        if db_id not in self.bases:
            if self.state:
                self.state.schedule("pool_base", [("", db_id)])
            checkpoint = self.state.get("pool_base", "", db_id)[1] if self.state else None
            if checkpoint:
                self._publish_base(db_id, checkpoint)
                return self.bases[db_id]
            if self.base_run:
                name = f"{db_id}_base.json"
                folder = self.base_run / "pools"
                if not folder.is_dir():
                    folder = self.base_run / "fewshot_pools"
                payload = read_json(folder / name)
                expected = {stats.get("base_sha256") for group in self.base_manifest["pools"].values()
                            for key, stats in group.items() if key == db_id}
                if fingerprint(payload["items"]) not in expected:
                    raise ValueError(f"SQL base hash does not match the source run for {db_id}")
                with closing(sqlite3.connect(self.dataset.database(db_id).as_uri() + "?mode=ro", uri=True)) as conn:
                    payload["schema"] = schema_summary(prepare_schema(conn=conn))
                if self.state:
                    self.state.save("pool_base", "", db_id, payload)
                self._publish_base(db_id, payload)
                return self.bases[db_id]
            start = perf_counter()
            path = self.dataset.database(db_id)
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
                schema = prepare_schema(conn=conn)
                candidates = generate_candidates(schema)
                generated_at = perf_counter()
                valid = validate_candidates(candidates, conn=conn)
                rows = candidates_to_items(db_id, valid)
            stats = {
                "base_sha256": fingerprint(rows),
                "candidate_count": len(candidates),
                "validated_count": len(valid),
                "generation_seconds": round(generated_at - start, 6),
                "validation_seconds": round(perf_counter() - generated_at, 6),
            }
            checkpoint = {"items": rows, "schema": schema_summary(schema), "stats": stats}
            if self.state:
                self.state.save("pool_base", "", db_id, checkpoint)
            self._publish_base(db_id, checkpoint)
        return self.bases[db_id]

    def _publish_base(self, db_id, checkpoint):
        if self.output:
            write_json(self.output / f"{db_id}_base.json", {
                key: checkpoint[key] for key in ("stats", "items")
            })
        self.bases[db_id] = checkpoint["items"], checkpoint["schema"], checkpoint["stats"]

    def get(self, profile, db_id):
        source = profile["pool_source"]
        if source == "none":
            return Pool([], {"mode": "disabled", "size": 0, "sha256": fingerprint([])})
        if source == "static":
            configured_path = Path(profile["pool"])
            path = (ROOT / configured_path).resolve()
            if self.saved_run:
                known = next((stats for group in self.saved_manifest["pools"].values()
                              for stats in group.values()
                              if stats.get("configured_path") == configured_path.as_posix()), None)
                if known is None and configured_path == Path("assets/pools/fewshot_pool_strict_en.json"):
                    expected = file_hash(path)
                    known = next((stats for group in self.saved_manifest["pools"].values()
                                  for stats in group.values() if stats.get("sha256") == expected), None)
                if known is None:
                    raise ValueError(f"No saved snapshot for static pool {path}")
                folder = self.saved_run / "pools"
                if not folder.is_dir():
                    folder = self.saved_run / "fewshot_pools"
                path = folder / f"static_{known['sha256']}.json"
                if file_hash(path) != known["sha256"]:
                    raise ValueError(f"Saved static pool hash does not match {path}")
            if path not in self.variants:
                start = perf_counter()
                checkpoint = self.state.get("pool_static", "", str(path))[1] if self.state else None
                snapshot = checkpoint["data"].encode() if checkpoint else None
                rows, data, digest = load_frozen(path, snapshot=snapshot)
                if self.saved_run and digest != known["sha256"]:
                    raise ValueError(f"Saved static pool hash does not match {path}")
                stats = checkpoint["stats"] if checkpoint else {
                    "mode": "static_pool", "size": len(rows),
                    "source": known["source"] if self.saved_run else str(path), "sha256": digest,
                    "configured_path": configured_path.as_posix(),
                    "load_seconds": round(perf_counter() - start, 6),
                }
                if self.state and checkpoint is None:
                    self.state.save("pool_static", "", str(path), {"data": data.decode(), "stats": stats})
                if self.output:
                    name = self.output / f"static_{digest}.json"
                    if not name.exists() or file_hash(name) != digest:
                        atomic_bytes(name, data)
                self.variants[path] = Pool(rows, stats)
            return self.variants[path]
        rephrase = profile["rephrase"]
        key = (db_id, rephrase)
        if key not in self.variants:
            suffix = "" if rephrase else "_no_rephrase"
            name = f"{db_id}{suffix}.json"
            if self.state:
                self.state.schedule("pool_variant", [("", name)])
                status, checkpoint = self.state.get("pool_variant", "", name)
                if status == "failed" and not self.retry_failed:
                    raise RuntimeError(f"Pool rephrasing failed for {db_id}. Resume with --retry-failed.")
                if status == "done":
                    self._base(db_id) if not self.saved_run else self._read_variant(db_id, name)
                    if self.output:
                        write_json(self.output / name, checkpoint)
                    self.variants[key] = Pool(checkpoint["items"], checkpoint["stats"])
                    return self.variants[key]
            if self.saved_run:
                self.variants[key] = self._read_variant(db_id, name)
                return self.variants[key]
            base, schema, stats = self._base(db_id)
            timings = []
            try:
                rows = rephrase_sql_to_questions(
                    base, schema, self.router, use_llm_rephrase=rephrase,
                    state=self.state, checkpoint=f"{name}:{stats['base_sha256']}", timings=timings,
                )
            except DownstreamError as exc:
                self.state.save("pool_variant", "", name,
                                {"error_kind": "infrastructure", "http_status": exc.status_code}, status="failed")
                raise RuntimeError(f"Pool rephrasing infrastructure failed for {db_id}. Resume with --retry-failed.") from None
            count = sum(bool(row["llm_rephrased"]) for row in rows)
            mode = "template_only"
            if rephrase:
                mode = "router_rephrase_requested" if self.router is not None else "offline_template_preview"
            variant_stats = {
                **stats, "size": len(rows), "mode": mode, "sha256": fingerprint(rows),
                "llm_rephrased": count, "template_fallbacks": len(rows) - count if rephrase else 0,
                "rephrase_seconds": round(sum(timings), 6),
            }
            if self.output:
                checkpoint = {"stats": variant_stats, "items": rows}
                if self.state:
                    self.state.save("pool_variant", "", name, checkpoint)
                write_json(self.output / name, checkpoint)
            self.variants[key] = Pool(rows, variant_stats)
        return self.variants[key]

    def _read_variant(self, db_id, name):
        folder = self.saved_run / "pools"
        if not folder.is_dir():
            folder = self.saved_run / "fewshot_pools"
        variant = read_json(folder / name)
        base_name = f"{db_id}_base.json"
        base = read_json(folder / base_name)
        stats, rows = variant["stats"], variant["items"]
        if stats["mode"] == "router_rephrase_requested" and hasattr(self, "rephrase_identity"):
            model, prompt_version, files = self.rephrase_identity
            if self.saved_manifest.get("model") != model or self.saved_manifest.get("prompt_version") != prompt_version:
                raise ValueError("Saved question rewrites use a different model or prompt. Use --base-pools-from to regenerate them.")
            self._check_code(self.saved_manifest.get("pool_code"), files, "rephrase")
        known = [entry for group in self.saved_manifest["pools"].values()
                 for key, entry in group.items() if key == db_id]
        if not any(entry["sha256"] == fingerprint(rows) == stats["sha256"]
                   and entry["base_sha256"] == fingerprint(base["items"]) == stats["base_sha256"]
                   for entry in known):
            raise ValueError(f"Saved pool hashes do not match the manifest for {name}")
        columns = ("id", "sql")
        if [tuple(row[k] for k in columns) for row in rows] != [
            tuple(row[k] for k in columns) for row in base["items"]
        ]:
            raise ValueError(f"Saved variant changed base SQL or IDs in {name}")
        if self.output:
            write_json(self.output / base_name, base)
            write_json(self.output / name, variant)
        return Pool(rows, stats)
