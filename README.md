# Quant Risk Signals

Offline OHLCV diagnostics for the historical CN and US factor configurations.
The published extract contains the calculation engine and input validation. Include
only completed daily bars with consistent split and dividend treatment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python test_quant.py
python risk_cli.py synthetic.csv --market CN
```

CSV columns are `Date,Open,High,Low,Close,Volume`. The CN configuration uses
volatility, opening gaps, volume asymmetry and price extension. The US
configuration uses volatility, drawdowns and opening gaps. Each day's score
uses an earlier trailing reference window. Short histories return no score.
The one-day CN and five-day US labels identify the configurations.

The fixture is synthetic. Release checks cover execution, input handling and
look-ahead regression. No historical market data or holdout performance is
included. Diagnostic only · not a forecast · not an official rating.
