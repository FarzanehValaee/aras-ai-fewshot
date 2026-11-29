"""Select demonstrations with the existing strategy and expose rank evidence."""

from aras_text2sql.pools.rephrase import items_to_examples
from aras_text2sql.retrieval.strategies import last_selection_meta, select_fewshots
from ..config import load, use_settings


def select(question, examples, *, strategy, k, seed, draft_sql=None, catalog=None):
    if k <= 0:
        return [], {}
    with use_settings(load()):
        selected = select_fewshots(
            question, examples, strategy=strategy, k=k, seed=seed,
            draft_sql=draft_sql, catalog=catalog,
        )
    return selected, last_selection_meta() or {}


def inspect(question, pool, *, strategy, k, seed, draft_sql=None, catalog=None):
    examples = items_to_examples(pool) if k else []
    picked, metadata = select(
        question, examples, strategy=strategy, k=k, seed=seed,
        draft_sql=draft_sql, catalog=catalog,
    )
    return {
        "draft_sql": draft_sql,
        "strategy": strategy if k else "disabled",
        "pool_size": len(examples),
        "selection": metadata,
        "examples": [
            {"id": ex.id, "question": ex.user_question, "sql": ex.ideal_sql}
            for ex in picked
        ],
    }
