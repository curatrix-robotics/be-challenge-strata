from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata Horizontal Pipeline Worker")
    parser.add_argument("--db-path", default="strata.db", help="Shared SQLite/database path")
    parser.add_argument("--worker-id", default="worker-1", help="Unique worker identifier")
    args = parser.parse_args()
    print(
        f"strata-worker stub (worker_id={args.worker_id}, db_path={args.db_path}) — "
        "implement multi-worker lease claiming and stage execution here.",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
