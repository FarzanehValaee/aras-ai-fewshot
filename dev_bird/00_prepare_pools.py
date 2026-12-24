"""Build matched BIRD pools with the existing deterministic generator and checkpoints."""
import argparse
from common import ROOT, MODELS, SPECS, BirdSchema, examples, generation, private_module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cli = private_module("aras_text2sql.bird_pool", "src/aras_text2sql/pool_cli.py")
    cli.SpiderDataset = BirdSchema
    settings = generation()
    if args.check:
        data = BirdSchema()
        for db in sorted(data.tables):
            base = cli.synthesize(data, db, max_per_template=settings["max_per_template"],
                                  timeout=settings["sql_timeout"])
            print(db, len(examples(base["rows"], db)), "validated templates", flush=True)
    for model in args.model:
        spec = SPECS["deterministic_" + model]
        cli.prepare_pool(cli.generator_settings(settings, spec), ROOT / spec["path"],
                         "deterministic", check_only=args.check)


if __name__ == "__main__":
    main()
