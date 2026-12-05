"""Uniform pool descriptors and CLI selection."""

from pathlib import Path
import re


POOL_KINDS = ("original", "icrl", "deterministic")


def adaptive_pool_pairs(specs):
    """Pair ICRL and LLM-generated deterministic pools by generator model."""
    pairs = {}
    for icrl_name, icrl in specs.items():
        if icrl["kind"] != "icrl":
            continue
        for det_name, det in specs.items():
            if (det["kind"] == "deterministic" and det["question_mode"] != "template"
                    and det["model"] == icrl["model"]):
                pairs[f"{icrl_name}+{det_name}"] = {
                    "kind": "adaptive_pair",
                    "model": icrl["model"],
                    "question_mode": det["question_mode"],
                    "members": {"icrl": icrl_name, "deterministic": det_name},
                }
    return pairs


def validate_specs(specs, root):
    if not isinstance(specs, dict):
        raise ValueError("pools must be a dictionary of named pool specifications")
    paths = set()
    for alias, spec in specs.items():
        if not isinstance(alias, str) or alias == "none" or not re.fullmatch(r"[A-Za-z0-9_-]+", alias):
            raise ValueError(f"Invalid or reserved pool alias: {alias!r}")
        if not isinstance(spec, dict) or spec.get("kind") not in POOL_KINDS or not isinstance(spec.get("path"), str) or not spec["path"]:
            raise ValueError(f"Invalid pool specification: {alias}")
        path = (Path(root)/spec["path"]).resolve()
        if path in paths:
            raise ValueError(f"Duplicate pool file path: {path}")
        paths.add(path)
        kind, model, mode = spec["kind"], spec.get("model"), spec.get("question_mode")
        if kind == "deterministic" and mode not in {"template", "llm_rephrase", "llm_direct"}:
            raise ValueError(f"Invalid question_mode: {alias}")
        if kind != "deterministic" and mode is not None:
            raise ValueError(f"question_mode only applies to deterministic pools: {alias}")
        needs_llm = kind == "icrl" or (kind == "deterministic" and mode != "template")
        if needs_llm and (not isinstance(model, str) or not model.strip()):
            raise ValueError(f"Specify a generator model: {alias}")
        if not needs_llm and model is not None:
            raise ValueError(f"No generator model should be specified: {alias}")


def add_pool_options(parser, specs, defaults):
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pool", choices=list(specs), action="append",
                           help="Select one or more named pools (default: "+", ".join(defaults)+")")
    selection.add_argument("--all-pools", action="store_true", help="Select all configured pools")


def select_pools(specs, defaults, args):
    names = list(specs) if args.all_pools else (args.pool or list(defaults))
    if len(names) != len(set(names)) or set(names)-set(specs):
        raise ValueError("Unknown or duplicate pool selection")
    return {name:specs[name] for name in names}


def generator_settings(settings, spec):
    """Resolve only the generation-specific model/mode from a named variant."""
    return {**settings, "question_model":spec.get("model"),
            "question_mode":spec.get("question_mode", "template")}
