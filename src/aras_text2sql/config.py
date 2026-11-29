"""Dataset locations and effective research settings."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import yaml

from aras_text2sql.artifacts import fingerprint


def project_root():
    explicit = os.environ.get("ARAS_PROJECT_ROOT")
    if explicit:
        return Path(explicit).resolve()
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for path in (start, *start.parents):
            if (path / "configs" / "spider_1.yaml").is_file():
                return path
    return Path.cwd()


ROOT = project_root()
PROFILES = (
    "zero_shot_clean", "baseline_clean", "random_clean", "jaccard_clean",
    "deterministic_ring_sql", "deterministic_no_rephrase",
)
_SETTINGS = ContextVar("aras_experiment_settings", default=None)


def read_yaml(path):
    contents = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(contents, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return contents


def dataset_config(name, root=ROOT):
    path = root / "configs" / f"{name}.yaml"
    if not path.is_file():
        path = ROOT / "configs" / f"{name}.yaml"
    config = read_yaml(path)
    if not isinstance(config.get("splits"), dict):
        raise ValueError(f"Missing split paths in {path}")
    return config


def load(path=None):
    """Resolve defaults or an alternate study YAML. Scoped stages share one snapshot."""
    active = _SETTINGS.get()
    if path is None and active is not None:
        return active
    from aras_text2sql.retrieval import STRATEGIES

    source = Path(path or ROOT / "configs" / "spider_1.yaml").resolve()
    defaults = dataset_config("spider_1")["experiment"]
    study = {**defaults, **read_yaml(source).get("experiment", {})}
    profiles_path = source.parent / study["profiles_file"]
    if not profiles_path.is_file() and not Path(study["profiles_file"]).is_absolute():
        profiles_path = ROOT / "configs" / study["profiles_file"]
    model_cfg = read_yaml(ROOT / "configs" / "models.yaml")
    raw_profiles = read_yaml(profiles_path)
    profiles = {}
    for name, values in raw_profiles.items():
        if not isinstance(values, dict):
            raise ValueError(f"Expected profile settings for {name}")
        base = values.get("extends")
        if base is not None and (base not in raw_profiles or raw_profiles[base].get("extends")):
            raise ValueError(f"Profile {name} must extend a directly defined profile.")
        recipe = {**raw_profiles.get(base, {}), **values}
        kind = recipe["pool_source"]
        strategy = recipe["strategy"]
        if kind not in {"none", "static", "in_domain_deterministic"} or strategy not in {*STRATEGIES, "none"}:
            raise ValueError(f"Invalid pool source or selector in profile {name}")
        if (kind == "none") != (strategy == "none") or (kind == "static" and not recipe.get("pool")):
            raise ValueError(f"Inconsistent pool settings in profile {name}")
        mode = recipe.get("question_generation", "original" if kind in {"static", "none"} else ("llm_rephrase" if recipe.get("rephrase") else "template"))
        if mode not in {"original", "template", "llm_rephrase", "llm_direct"}:
            raise ValueError(f"Unknown question_generation in {name}: {mode}")
        if (kind == "in_domain_deterministic") != (mode != "original"):
            raise ValueError(f"Original uses existing labeled examples; synthetic pools require a generated question in {name}.")
        profiles[name] = {
            "pool_source": kind, "strategy": strategy, "pool": recipe.get("pool", ""),
            "k": 0 if kind == "none" else int(recipe.get("k", study["k"])),
            "question_generation": mode,
            "rephrase": mode in {"llm_rephrase", "llm_direct"},
        }
        if profiles[name]["k"] < 0:
            raise ValueError(f"Negative k in profile {name}")
    if set(PROFILES) - profiles.keys():
        raise ValueError("profiles.yaml must define the six paper profiles.")
    resolved = {
        "chat_model": os.environ.get("SPIDER_CHAT_MODEL") or str(study.get("model", model_cfg["model"])),
        "seed": int(os.environ.get("SPIDER_EVAL_SEED") or study["seed"]),
        "k": int(os.environ.get("FEWSHOT_RAG_TOP_K") or study["k"]),
        "k_cap": int(study["k_cap"]),
        "mixed_band_cap": int(study["mixed_band_cap"]),
        "temperature": {name: float(study["temperature"][name]) for name in ("sql", "planner", "grounding")},
        "similarity": study["similarity"],
        "sql_timeout": int(os.environ.get("SQL_TIMEOUT_SECONDS") or study["sql_timeout"]),
        "profiles": profiles,
        "max_tokens": int(study.get("max_tokens", model_cfg["max_tokens"])),
        "inference": {**{"planner": True, "repair": True, "schema_slicing": True, "ranking_hint": True}, **study.get("inference", {})},
    }
    if min(resolved[key] for key in ("k", "k_cap", "mixed_band_cap")) < 0 or resolved["sql_timeout"] < 1:
        raise ValueError("Experiment limits are out of range.")
    return {**resolved, "config_hash": fingerprint(resolved), "config_path": str(source)}


@contextmanager
def use_settings(settings):
    token = _SETTINGS.set(settings)
    try:
        yield
    finally:
        _SETTINGS.reset(token)
