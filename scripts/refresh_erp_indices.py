"""Update observation timing in an existing cache; do not redo FK or raycasts."""

import argparse
import json

from md_pmg.data import refresh_erp_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--erp-cache", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(refresh_erp_indices(args.cache, args.erp_cache, args.output), indent=2))


if __name__ == "__main__":
    main()
