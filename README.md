# Market Automation

Vectorized full-market breakout scanner for A-shares.

- Scans ~5200 stocks daily (using cached JSON data)
- Technical conditions: price > MA60, volume ratio ≥1.5, MACD golden cross, RSI 50-80, daily gain ≥3%, no similar breakout in past 60 days, turnover ≥ 30M
- Excludes ST/*ST stocks
- Outputs HTML briefing to `webui/workspace/briefing.html` and JSON to `jobs/breakouts_vectorized_*.json`

Run:
```
python scripts/full_market_scanner_vectorized.py
```

Schedule: daily at 9:05 AM via crontab.
