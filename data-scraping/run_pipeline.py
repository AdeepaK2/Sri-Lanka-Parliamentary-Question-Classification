"""Run every stage in order.

python run_pipeline.py              collect missing pages, then parse and clean
python run_pipeline.py --offline    parse and clean the pages already saved
python run_pipeline.py --limit 100  collect a small pilot first
"""
import argparse

import clean
import collect
import parse

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if not args.offline:
        collect.main(args.limit)
    parse.main()
    clean.main()
