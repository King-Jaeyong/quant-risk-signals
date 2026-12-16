"""Read daily OHLCV data and print the most recent diagnostic."""
import argparse
from dataclasses import asdict
import json

import pandas as pd

from quant import compute_risk_latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--market", choices=("CN", "US"), required=True)
    args = parser.parse_args()
    try:
        row = compute_risk_latest(pd.read_csv(args.csv), args.market,
                                  model_status_override="RESEARCH_DEMO")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
