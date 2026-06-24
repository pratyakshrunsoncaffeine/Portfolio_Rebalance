# Limitations

This project is intentionally exploratory.

## Main limitations

- Data-provider dependency:
  sector and market proxy quality depends on Google Finance access and symbol coverage.
- Proxy risk:
  some sectors are represented through proxies rather than direct investable sleeves.
- Mapping risk:
  stock and mutual-fund classification can be imperfect, especially when metadata is sparse.
- Coverage risk:
  if too many sectors lack usable history, cross-sectional comparisons become weaker.
- Backtest / signal fragility:
  signals can look sensible in a research setting and still fail in live conditions.
- No execution layer:
  the notebook generates review signals, not real trade instructions with brokerage integration.
- No guarantee of returns:
  this is not a return-maximization engine and should not be represented as one.

## Intended interpretation

This notebook should be read as a transparent decision-support and learning framework for sector allocation and monthly rebalancing logic.
