# Quant Risk Signals

Analyze daily stock OHLCV files for unusually large opening gaps, changes in volatility, drawdowns, and other drivers of risk. The local Python CLI supports separate China and US configurations and reports the latest score as JSON.

## Synthetic demo results

| Configuration | Risk percentile | Tier |
| --- | ---: | --- |
| China (CN) | 61.1 | Elevated |
| United States (US) | 82.5 | High |

Both results use the same fictional price history and their respective factor sets. The example illustrates the output format. Market performance remains unmeasured.

## Run locally

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python test_quant.py
python risk_cli.py synthetic.csv --market CN
```

Use completed daily bars with consistent split and dividend treatment. CSV columns are `Date,Open,High,Low,Close,Volume`. The CN configuration uses
volatility, opening gaps, volume asymmetry and price extension. The US
configuration uses volatility, drawdowns and opening gaps. Each day's score
uses an earlier trailing reference window. Short histories return no score.
The one-day CN and five-day US labels identify the configurations.

The fixture is synthetic. Release checks cover execution, input handling and
look-ahead regression. No historical market data or holdout performance is
included. Diagnostic only · not a forecast · not an official rating.

## License

MIT. See [LICENSE](LICENSE).
