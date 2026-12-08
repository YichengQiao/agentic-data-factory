"""Command-line entry point. No service credentials or network access required."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .factory import RunStore, audit, export, generate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "status", "export", "audit", "all"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", type=Path, required=True)
        if name in ("generate", "all"):
            p.add_argument("--train", type=int, default=2500)
            p.add_argument("--dev", type=int, default=200)
            p.add_argument("--test", type=int, default=200)
            p.add_argument("--seed", type=int, default=20261202)
            p.add_argument("--limit", type=int)
            p.add_argument("--retry-errors", action="store_true")
        if name == "export":
            p.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    root = args.run_dir
    if args.command in ("generate", "all"):
        result = generate(root, {"train": args.train, "dev": args.dev, "test": args.test}, args.seed, args.limit, args.retry_errors)
        if args.command == "all":
            manifest = export(root)
            result = {"summary": result, "splits": manifest["splits"], "audit": audit(root)}
    elif args.command == "status":
        if not (root / "jobs.sqlite3").is_file():
            parser.error("run does not exist")
        result = RunStore(root / "jobs.sqlite3").summary()
    elif args.command == "export":
        result = export(root, args.allow_partial)
    else:
        result = audit(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get("passed") is False or result.get("audit", {}).get("passed") is False)


if __name__ == "__main__":
    raise SystemExit(main())
