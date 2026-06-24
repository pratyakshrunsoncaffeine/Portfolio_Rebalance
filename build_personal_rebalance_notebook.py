import json
import textwrap
from pathlib import Path


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": textwrap.dedent(source).strip("\n"),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(source).strip("\n"),
    }


cells = [
    md(
        r"""
        # Personal India Portfolio Rebalancing Engine

        This notebook is a first-draft personal monthly rebalancing engine built from the logic blueprint in `port_rebal_india.ipynb`.

        It is designed to:

        - load your holdings file from `Book1.xlsx` by default, while also supporting `.csv`
        - standardize the columns safely and recompute all derived fields
        - map holdings into sectors with editable manual rules and conservative fallbacks
        - fetch India market and sector proxy history with the Google Finance Python client
        - build transparent monthly sector scores using only trailing data
        - detect `Bull`, `Sideways`, or `Bear` regimes using a 3-state HMM when possible, or a percentile fallback when history is too short
        - compare your current sector sleeve against target sector weights
        - flag weak stocks and mutual funds with explicit numeric reasons
        - produce tables, charts, and a concise monthly action summary

        The notebook is intentionally not a black box. Every recommendation is tied back to a visible formula, a signal score, a regime tag, and an explicit gap versus target.
        """
    ),
    md(
        r"""
        ## Transparent Rules Used

        ### Holdings cleanup

        For each row:

        - `Invested = Avg Price × QTY`
        - `Invested Now = LTP × QTY`
        - `P/L % = (LTP - Avg Price) / Avg Price`
        - `Portfolio Share % = Invested Now / Total Portfolio Value`

        ### Monthly sector signals

        Each model sector gets five trailing signals:

        - `M3`: 3-month momentum
        - `M6`: 6-month momentum
        - `MR`: mean reversion versus 12-month SMA
        - `VR`: volatility regime signal from short-vol versus long-vol
        - `MP`: macro signal from monthly change in 10Y yield when available, else a documented fallback

        Each signal is normalized to the same scale before combining:

        - rolling time-series z-score, shifted so the normalization uses only information available before the month being scored
        - optional cross-sectional z-scoring across sectors for comparability

        The default composite score is:

        - `Composite Score = 0.20*M3 + 0.20*M6 + 0.20*MR + 0.20*VR + 0.20*MP`

        Optional IC-based weights are supported, but equal weights remain the default.

        ### Regime detection

        - Market proxy: `^NSEI` conceptually, implemented through Google Finance symbol candidates for Nifty 50
        - Preferred model: 3-state Gaussian HMM on monthly market returns
        - Fallback: percentile-based `Bear / Sideways / Bull` split if the HMM cannot be fit stably

        ### Target sector weights

        For each sector:

        - `Raw Tilted Weight = Base Weight × (1 + Tilt Strength × Regime Scalar × Composite Score)`
        - then apply sector-specific lower and upper bounds for the detected regime
        - then project the result back to a 100% weight vector

        ### Rebalance rule

        - `Gap = Target Weight - Current Sector Weight`
        - if `Gap > threshold`, sector action is `Increase`
        - if `Gap < -threshold`, sector action is `Decrease`
        - otherwise action is `Hold`

        This notebook uses partial monthly rebalancing by default, not full turnover:

        - `Partial Trade Weight = Rebalance Fraction × Gap`
        - estimated transaction cost = `|Trade Weight| × Cost Assumption`

        ### Stock and mutual fund review rules

        Stocks are flagged using:

        - trailing `3M`, `6M`, and `1Y` returns
        - relative strength versus sector peers
        - relative strength versus the sector proxy
        - whether the sector itself is strong or weak

        Mutual funds are flagged using:

        - trailing `3M`, `6M`, and `1Y` returns
        - category peers when enough peers exist
        - category or benchmark proxy when one is available
        - conservative `insufficient data` handling when benchmarking is unreliable
        """
    ),
    code(
        r"""
        import importlib
        import subprocess
        import sys


        REQUIRED_PACKAGES = [
            ("pandas", "pandas", True),
            ("numpy", "numpy", True),
            ("matplotlib", "matplotlib", True),
            ("seaborn", "seaborn", True),
            ("scipy", "scipy", True),
            ("openpyxl", "openpyxl", True),
            ("requests", "requests", True),
            ("googlefinance.get", "googlefinance.get", True),
        ]

        OPTIONAL_PACKAGES = [
            ("hmmlearn", "hmmlearn", False),
        ]


        def ensure_package(import_name: str, pip_name: str | None = None, required: bool = True) -> bool:
            pip_name = pip_name or import_name
            try:
                importlib.import_module(import_name)
                return True
            except Exception:
                print(f"Installing missing package: {pip_name}")
                try:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
                    importlib.import_module(import_name)
                    return True
                except Exception as exc:
                    if required:
                        raise RuntimeError(
                            f"Required package '{pip_name}' could not be installed automatically."
                        ) from exc
                    print(f"Optional package '{pip_name}' unavailable: {exc}")
                    return False


        package_status = []
        for import_name, pip_name, required in REQUIRED_PACKAGES + OPTIONAL_PACKAGES:
            ok = ensure_package(import_name, pip_name, required=required)
            package_status.append(
                {
                    "import_name": import_name,
                    "pip_name": pip_name,
                    "required": required,
                    "available": ok,
                }
            )

        print("Package bootstrap completed.")
        """
    ),
    code(
        r"""
        import math
        import os
        import re
        import time
        import warnings
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import requests
        import seaborn as sns
        from IPython.display import Markdown, display
        from scipy.optimize import minimize

        from googlefinance.get import get_datum

        try:
            from hmmlearn.hmm import GaussianHMM
            HMMLEARN_AVAILABLE = True
        except Exception:
            GaussianHMM = None
            HMMLEARN_AVAILABLE = False

        warnings.filterwarnings("ignore")
        sns.set_theme(style="whitegrid")
        pd.set_option("display.max_columns", 200)
        pd.set_option("display.width", 160)

        INPUT_PATH = Path("Book1.xlsx")
        OUTPUT_DIR = Path("notebook_outputs")
        CACHE_DIR = OUTPUT_DIR / "googlefinance_cache"
        OUTPUT_DIR.mkdir(exist_ok=True)
        CACHE_DIR.mkdir(exist_ok=True)

        EPSILON = 1e-12
        BOUND_TOL = 1e-6

        REBALANCE_THRESHOLD = 0.03
        PARTIAL_REBALANCE_FRACTION = 0.60
        TRANSACTION_COST = 0.001
        SIGNAL_WEIGHT_MODE = "equal"      # "equal" or "ic_abs"
        BASE_WEIGHT_MODE = "inverse_vol"  # "inverse_vol" or "equal_weight"
        GOOGLE_HISTORY_PERIODS = ["10Y", "5Y", "3Y", "2Y", "1Y"]
        GOOGLE_INTERVAL_SECONDS = 24 * 60 * 60
        MIN_PROXY_HISTORY_MONTHS = 13
        MIN_HOLDING_HISTORY_MONTHS = 7
        CROSS_SECTIONAL_STANDARDIZE = True
        TILT_STRENGTH = 0.25
        Z_WINDOW = 24
        Z_MIN_PERIODS = 12
        LOOKBACK_3M = 3
        LOOKBACK_6M = 6
        LOOKBACK_SMA = 12
        VOL_SHORT = 6
        VOL_LONG = 18
        HMM_STATES = 3
        HMM_SEEDS = [7, 13, 42, 99]
        HMM_ITER = 1000
        ENABLE_OPTIONAL_GOOGLE_SECTOR_SCRAPE = False
        GOOGLE_REQUEST_SLEEP_SECONDS = 0.25
        REFRESH_CACHE = False

        EVENT_LOG = []


        def log_event(stage: str, level: str, message: str) -> None:
            EVENT_LOG.append(
                {
                    "timestamp": pd.Timestamp.utcnow().tz_localize(None),
                    "stage": stage,
                    "level": level,
                    "message": message,
                }
            )


        MODEL_SECTORS = [
            "IT",
            "Financials",
            "Energy",
            "Pharma",
            "FMCG",
            "Auto",
            "Metals",
            "Realty",
            "Infra",
        ]

        MARKET_PROXY_CANDIDATES = [
            "NSE:NIFTYBEES",
            "NIFTYBEES",
            "NSE:MOMENTUM30",
            "MOMENTUM30",
            "INDEXNSE:NIFTY_50",
            "INDEXNSE: NIFTY_50",
            "NSE:NIFTY_50",
            "NIFTY_50",
        ]

        SECTOR_PROXY_CANDIDATES = {
            "IT": ["INDEXNSE:NIFTY_IT", "NSE:ITBEES", "ITBEES"],
            "Financials": ["INDEXNSE:NIFTY_BANK", "NSE:BANKBEES", "BANKBEES", "NSE:PSUBNKBEES", "NSE:BFSI"],
            "Energy": ["INDEXNSE:NIFTY_ENERGY", "NSE:OILIETF", "OILIETF", "NSE:MOENERGY", "MOENERGY"],
            "Pharma": ["INDEXNSE:NIFTY_PHARMA", "NSE:PHARMABEES", "PHARMABEES"],
            "FMCG": ["INDEXNSE:NIFTY_FMCG", "NSE:FMCGIETF", "FMCGIETF"],
            "Auto": ["INDEXNSE:NIFTY_AUTO", "NSE:AUTOBEES", "AUTOBEES", "NSE:AUTOIETF"],
            "Metals": ["INDEXNSE:NIFTY_METAL", "NSE:METALIETF", "METALIETF"],
            "Realty": ["INDEXNSE:NIFTY_REALTY", "NSE:MOREALTY", "MOREALTY"],
            "Infra": ["INDEXNSE:NIFTY_INFRASTRUCTURE", "NSE:INFRABEES", "INFRABEES"],
        }

        BROAD_MARKET_BENCHMARKS = [
            "NSE:NIFTYBEES",
            "NIFTYBEES",
            "NSE:MOMENTUM30",
            "MOMENTUM30",
            "INDEXNSE:NIFTY_50",
            "INDEXNSE: NIFTY_50",
            "NSE:NIFTY_50",
        ]

        MIDCAP_BENCHMARKS = [
            "NSE:MID150BEES",
            "INDEXNSE:NIFTY_MIDCAP_150",
            "NSE:MIDCAPETF",
        ]

        DEBT_BENCHMARKS = [
            "NSE:LIQUIDBEES",
            "LIQUIDBEES",
        ]

        MANUAL_SECTOR_MAP = {
            "CASH": "Cash",
            "NSE:IDEA": "Telecom",
            "IDEA": "Telecom",
            "NSE:CASTROLIND": "Energy",
            "CASTROLIND": "Energy",
            "NSE:SAIL": "Metals",
            "SAIL": "Metals",
            "NSE:OILIETF": "Energy",
            "OILIETF": "Energy",
            "NSE:PSUBNKBEES": "Financials",
            "PSUBNKBEES": "Financials",
            "NSE:BFSI": "Financials",
            "BFSI": "Financials",
            "NSE:MOMENTUM30": "Diversified",
            "MOMENTUM30": "Diversified",
            "NSE:INFY": "IT",
            "INFY": "IT",
            "NSE:TCS": "IT",
            "TCS": "IT",
            "NSE:HDFCBANK": "Financials",
            "HDFCBANK": "Financials",
            "NSE:ICICIBANK": "Financials",
            "ICICIBANK": "Financials",
            "NSE:RELIANCE": "Energy",
            "RELIANCE": "Energy",
            "NSE:SUNPHARMA": "Pharma",
            "SUNPHARMA": "Pharma",
            "NSE:DRREDDY": "Pharma",
            "DRREDDY": "Pharma",
            "NSE:ITC": "FMCG",
            "ITC": "FMCG",
            "NSE:HINDUNILVR": "FMCG",
            "HINDUNILVR": "FMCG",
            "NSE:MARUTI": "Auto",
            "MARUTI": "Auto",
            "NSE:TATAMOTORS": "Auto",
            "TATAMOTORS": "Auto",
            "NSE:HINDALCO": "Metals",
            "HINDALCO": "Metals",
            "NSE:TATASTEEL": "Metals",
            "TATASTEEL": "Metals",
            "NSE:DLF": "Realty",
            "DLF": "Realty",
            "NSE:LT": "Infra",
            "LT": "Infra",
        }

        MANUAL_FUND_CATEGORY_MAP = {
            "MUTF_IN:KOTA_CORP_BOND_EXV9GY": "Debt",
            "MUTF_IN:KOTA_MULT_ASSE_1015XBZ": "Hybrid",
            "MUTF_IN:PARA_PARI_FLEX_17J17OL": "Diversified",
            "MUTF_IN:EDEL_NIFT_MDCP_SCP3MY": "Index",
        }

        KEYWORD_SECTOR_RULES = {
            "IT": ["it", "technology", "software", "digital", "tech"],
            "Financials": ["bank", "financial", "finance", "bfsi", "nbfc", "psu bank"],
            "Energy": ["oil", "gas", "energy", "petrol", "petroleum", "castrol", "refinery"],
            "Pharma": ["pharma", "health", "healthcare", "hospital", "drug", "biotech"],
            "FMCG": ["fmcg", "consumer", "staple", "food", "beverage", "soap", "hygiene"],
            "Auto": ["auto", "motor", "vehicle", "tyre", "tractor"],
            "Metals": ["metal", "steel", "mining", "aluminium", "copper", "iron", "sail"],
            "Realty": ["realty", "real estate", "property", "housing", "reit"],
            "Infra": ["infra", "infrastructure", "construction", "capital goods", "industrial", "engineering"],
            "Telecom": ["telecom", "wireless", "idea", "vodafone", "bharti", "airtel"],
            "Diversified": ["momentum", "nifty 200", "nifty 50", "index", "midcap", "multicap", "flexi cap", "multi asset"],
        }

        FUND_CATEGORY_KEYWORDS = {
            "Debt": ["bond", "gilt", "liquid", "debt", "income", "corporate bond", "short duration", "ultra short"],
            "Hybrid": ["hybrid", "balanced", "multi asset", "asset allocator", "aggressive hybrid"],
            "Index": ["index", "etf", "nifty", "sensex", "midcap 150", "momentum"],
            "Sectoral/Thematic": ["pharma", "bank", "financial", "energy", "infra", "fmcg", "auto", "realty", "metal", "technology", "it", "thematic"],
            "Diversified": ["flexi cap", "large cap", "midcap", "small cap", "multicap", "focused", "opportunities"],
        }

        SIGNAL_WEIGHTS_DEFAULT = {"M3": 0.20, "M6": 0.20, "MR": 0.20, "VR": 0.20, "MP": 0.20}
        REGIME_SCALAR = {"Bull": 1.10, "Sideways": 1.00, "Bear": 0.85}
        REGIME_BOUNDS = {
            "IT": {"Bull": (0.20, 0.30), "Base": (0.15, 0.25), "Bear": (0.10, 0.18)},
            "Financials": {"Bull": (0.18, 0.28), "Base": (0.15, 0.22), "Bear": (0.08, 0.15)},
            "Energy": {"Bull": (0.10, 0.18), "Base": (0.08, 0.14), "Bear": (0.06, 0.10)},
            "Pharma": {"Bull": (0.08, 0.12), "Base": (0.10, 0.14), "Bear": (0.14, 0.20)},
            "FMCG": {"Bull": (0.08, 0.12), "Base": (0.10, 0.15), "Bear": (0.15, 0.22)},
            "Auto": {"Bull": (0.08, 0.15), "Base": (0.06, 0.12), "Bear": (0.04, 0.08)},
            "Metals": {"Bull": (0.08, 0.15), "Base": (0.06, 0.12), "Bear": (0.03, 0.08)},
            "Realty": {"Bull": (0.08, 0.15), "Base": (0.06, 0.12), "Bear": (0.04, 0.08)},
            "Infra": {"Bull": (0.05, 0.10), "Base": (0.05, 0.08), "Bear": (0.03, 0.06)},
            "Generic": {"Bull": (0.05, 0.18), "Base": (0.05, 0.16), "Bear": (0.04, 0.14)},
        }

        MACRO_YIELD_CSV_CANDIDATES = [
            Path("data/in10y_yield.csv"),
            Path("data/india_10y_yield.csv"),
            Path("data/us10y_yield.csv"),
            Path("data/ten_year_yield.csv"),
        ]

        print(f"Notebook input path: {INPUT_PATH.resolve()}")
        print(f"HMM available      : {HMMLEARN_AVAILABLE}")
        print("Editable manual sector map preview:")
        display(pd.DataFrame(sorted(MANUAL_SECTOR_MAP.items()), columns=["key", "sector"]).head(12))
        """
    ),
    md(
        r"""
        ## 1. Input Loading and Validation

        The loader below supports both `.xlsx` and `.csv`, validates the core fields, standardizes slightly messy headers, and recomputes every derived numeric field from the raw price and quantity columns.
        """
    ),
    code(
        r"""
        COLUMN_ALIASES = {
            "serial_no": ["s no", "s no.", "s.no", "s.no.", "serial no", "sr no", "sno"],
            "stock_name": ["stock name", "name", "security name", "holding name"],
            "symbol": ["symbol", "ticker", "code"],
            "avg_price": ["avg price", "average price", "avg buy price", "buy price"],
            "qty": ["qty", "quantity", "units"],
            "ltp": ["ltp", "ltp rs", "last traded price", "current price", "market price"],
            "ltp_change": ["ltp change", "price change", "change"],
            "pl_pct": ["p l", "p l percent", "pl", "pnl", "gain loss percent", "p/l %", "pl %"],
            "portfolio_share_pct": ["portfolio share", "portfolio share percent", "portfolio weight", "weight", "portfolio share %"],
            "invested": ["invested", "cost value", "book value"],
            "invested_now": ["invested now", "current value", "market value", "investednow"],
            "return_1m": ["1 month return", "1 month returns", "1m return", "1m returns"],
            "return_15d": ["15 days", "15d", "15 day return", "15 day returns"],
            "return_5d": ["5 days", "5d", "5 day return", "5 day returns"],
            "return_3m": ["3m return", "3 month return", "3 month returns", "quarter return"],
            "return_6m": ["6m return", "6 month return", "6 month returns"],
            "return_1y": ["1y return", "1 year return", "1 year returns"],
            "return_5y": ["5y return", "5 year return", "5 year returns"],
        }

        REQUIRED_BASE_COLUMNS = ["stock_name", "symbol", "avg_price", "qty", "ltp"]
        OPTIONAL_COLUMNS = [
            "serial_no",
            "ltp_change",
            "pl_pct",
            "portfolio_share_pct",
            "invested",
            "invested_now",
            "return_1m",
            "return_15d",
            "return_5d",
            "return_3m",
            "return_6m",
            "return_1y",
            "return_5y",
        ]


        def canonicalize_label(label: str) -> str:
            s = str(label).strip().lower()
            s = s.replace("₹", " ")
            s = s.replace("%", " percent ")
            s = re.sub(r"[^a-z0-9]+", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            return s


        def build_alias_lookup(alias_map: dict) -> dict:
            lookup = {}
            for canonical, aliases in alias_map.items():
                for alias in aliases:
                    lookup[canonicalize_label(alias)] = canonical
            return lookup


        ALIAS_LOOKUP = build_alias_lookup(COLUMN_ALIASES)


        def clean_numeric(series: pd.Series) -> pd.Series:
            if series is None:
                return pd.Series(dtype=float)
            return (
                series.astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("₹", "", regex=False)
                .str.replace("%", "", regex=False)
                .str.replace(r"\(([^)]+)\)", r"-\1", regex=True)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
                .pipe(pd.to_numeric, errors="coerce")
            )


        def read_holdings_file(path: Path) -> pd.DataFrame:
            if not path.exists():
                raise FileNotFoundError(f"Holdings file not found: {path}")
            suffix = path.suffix.lower()
            if suffix in {".xlsx", ".xls"}:
                return pd.read_excel(path)
            if suffix == ".csv":
                return pd.read_csv(path)
            raise ValueError(f"Unsupported file type: {suffix}")


        def standardize_holdings_columns(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            renamed = {}
            diagnostics = []
            for original in raw_df.columns:
                canonical_input = canonicalize_label(original)
                canonical_output = ALIAS_LOOKUP.get(canonical_input)
                diagnostics.append(
                    {
                        "original_column": original,
                        "canonical_input": canonical_input,
                        "mapped_to": canonical_output,
                    }
                )
                if canonical_output and canonical_output not in renamed.values():
                    renamed[original] = canonical_output

            df = raw_df.rename(columns=renamed).copy()

            missing_required = [col for col in REQUIRED_BASE_COLUMNS if col not in df.columns]
            if missing_required:
                raise ValueError(
                    "Missing required base columns after standardization: "
                    + ", ".join(missing_required)
                )

            for col in OPTIONAL_COLUMNS:
                if col not in df.columns:
                    df[col] = np.nan

            return df, pd.DataFrame(diagnostics)


        holdings_raw = read_holdings_file(INPUT_PATH)
        holdings, column_diagnostics = standardize_holdings_columns(holdings_raw)

        text_cols = ["serial_no", "stock_name", "symbol"]
        for col in text_cols:
            if col in holdings.columns:
                holdings[col] = holdings[col].astype(str).replace({"nan": "", "None": ""}).str.strip()

        numeric_cols = [
            "avg_price",
            "qty",
            "ltp",
            "ltp_change",
            "pl_pct",
            "portfolio_share_pct",
            "invested",
            "invested_now",
            "return_1m",
            "return_15d",
            "return_5d",
            "return_3m",
            "return_6m",
            "return_1y",
            "return_5y",
        ]
        for col in numeric_cols:
            holdings[col] = clean_numeric(holdings[col])

        holdings["avg_price"] = holdings["avg_price"].fillna(0.0)
        holdings["qty"] = holdings["qty"].fillna(0.0)
        holdings["ltp"] = holdings["ltp"].fillna(0.0)

        holdings["invested"] = holdings["avg_price"] * holdings["qty"]
        holdings["invested_now"] = holdings["ltp"] * holdings["qty"]
        holdings["pl_pct"] = np.where(
            holdings["avg_price"] > 0,
            (holdings["ltp"] - holdings["avg_price"]) / holdings["avg_price"],
            np.nan,
        )

        total_portfolio_value = float(holdings["invested_now"].sum())
        if total_portfolio_value <= 0:
            raise ValueError("Total portfolio value is not positive after cleaning.")

        holdings["portfolio_share_pct"] = holdings["invested_now"] / total_portfolio_value
        holdings["holding_id"] = np.arange(1, len(holdings) + 1)

        blank_symbol_mask = holdings["symbol"].astype(str).str.strip().eq("")
        if blank_symbol_mask.any():
            missing_symbol_rows = holdings.loc[blank_symbol_mask, ["stock_name", "symbol"]]
            raise ValueError(
                "One or more rows have blank symbols. Fix the holdings file first.\n"
                + missing_symbol_rows.to_string(index=False)
            )

        holdings_validation = pd.DataFrame(
            {
                "metric": [
                    "rows_loaded",
                    "total_portfolio_value",
                    "positive_value_rows",
                    "zero_value_rows",
                    "symbols_present",
                ],
                "value": [
                    len(holdings),
                    total_portfolio_value,
                    int((holdings["invested_now"] > 0).sum()),
                    int((holdings["invested_now"] <= 0).sum()),
                    int(holdings["symbol"].astype(str).str.strip().ne("").sum()),
                ],
            }
        )

        print("Holdings loaded and standardized.")
        display(column_diagnostics)
        display(holdings_validation)
        display(
            holdings[
                [
                    "stock_name",
                    "symbol",
                    "avg_price",
                    "qty",
                    "ltp",
                    "invested",
                    "invested_now",
                    "pl_pct",
                    "portfolio_share_pct",
                ]
            ]
        )
        """
    ),
    md(
        r"""
        ## 2. Asset Classification and Sector Mapping

        Mapping hierarchy used for each holding:

        1. editable manual sector map for known symbols  
        2. optional Google Finance quote-page sector scrape if enabled  
        3. keyword-based fallback from the holding name  
        4. `Unknown` or `Diversified` when the mapping is not reliable

        Mutual funds are classified separately as `Equity`, `Debt`, `Hybrid`, `Index`, `Sectoral/Thematic`, or `Diversified`.
        """
    ),
    code(
        r"""
        def normalize_symbol(symbol: str) -> str:
            return str(symbol or "").strip().upper()


        def normalize_name(name: str) -> str:
            return str(name or "").strip().lower()


        def detect_asset_type(row: pd.Series) -> str:
            symbol = normalize_symbol(row["symbol"])
            name = normalize_name(row["stock_name"])
            if symbol == "CASH" or name == "cash":
                return "Cash"
            if symbol.startswith("MUTF_IN:"):
                return "Mutual Fund"
            if "etf" in name or symbol.endswith("BEES") or symbol.endswith("ETF"):
                return "ETF"
            return "Stock"


        def classify_fund_category(row: pd.Series) -> tuple[str, str]:
            symbol = normalize_symbol(row["symbol"])
            name = normalize_name(row["stock_name"])
            if symbol in MANUAL_FUND_CATEGORY_MAP:
                return MANUAL_FUND_CATEGORY_MAP[symbol], "manual"
            for category, keywords in FUND_CATEGORY_KEYWORDS.items():
                if any(keyword in name for keyword in keywords):
                    return category, "keyword"
            return "Diversified", "fallback"


        def infer_sector_from_keywords(text: str) -> tuple[str, str]:
            lower_text = normalize_name(text)
            for sector, keywords in KEYWORD_SECTOR_RULES.items():
                if any(keyword in lower_text for keyword in keywords):
                    return sector, "keyword"
            return "Unknown", "fallback"


        def google_quote_candidates(symbol: str) -> list[str]:
            s = normalize_symbol(symbol)
            if not s:
                return []
            if s.startswith("NSE:"):
                return [f"https://www.google.com/finance/quote/{s.split(':', 1)[1]}:NSE"]
            if s.startswith("BOM:"):
                return [f"https://www.google.com/finance/quote/{s.split(':', 1)[1]}:BOM"]
            return []


        def try_google_sector_lookup(symbol: str) -> tuple[str | None, str | None]:
            if not ENABLE_OPTIONAL_GOOGLE_SECTOR_SCRAPE:
                return None, None
            for url in google_quote_candidates(symbol):
                try:
                    response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
                    text = response.text
                    for sector in MODEL_SECTORS + ["Telecom", "Financials", "Energy", "Pharma", "FMCG"]:
                        if sector.lower() in text.lower():
                            return sector, url
                except Exception:
                    continue
            return None, None


        def assign_sector(row: pd.Series) -> tuple[str, str]:
            symbol = normalize_symbol(row["symbol"])
            name = str(row["stock_name"])
            asset_type = row["asset_type"]

            if symbol in MANUAL_SECTOR_MAP:
                return MANUAL_SECTOR_MAP[symbol], "manual"

            if asset_type == "Cash":
                return "Cash", "manual"

            if asset_type == "Mutual Fund":
                category = row["fund_category"]
                if category == "Sectoral/Thematic":
                    return infer_sector_from_keywords(name)
                if category in {"Debt", "Hybrid", "Index", "Diversified"}:
                    return "Diversified", "fund-category"
                return "Unknown", "fund-category"

            google_sector, google_source = try_google_sector_lookup(symbol)
            if google_sector:
                return google_sector, f"google:{google_source}"

            sector, source = infer_sector_from_keywords(name)
            return sector, source


        def build_google_symbol_candidates(row: pd.Series) -> list[str]:
            symbol = normalize_symbol(row["symbol"])
            name = str(row["stock_name"]).strip()
            asset_type = row["asset_type"]
            candidates = []

            if symbol:
                candidates.append(symbol)

            base = symbol.split(":", 1)[-1] if ":" in symbol else symbol

            if asset_type in {"Stock", "ETF"}:
                if base:
                    candidates.extend([f"NSE:{base}", f"BOM:{base}", base])
            elif asset_type == "Mutual Fund":
                if symbol.startswith("MUTF_IN:"):
                    candidates.append(symbol)
                if base:
                    candidates.extend([f"MUTF_IN:{base}", base])

            if name:
                compact_name = re.sub(r"[^A-Za-z0-9]+", "", name).upper()
                if compact_name:
                    candidates.append(compact_name)

            deduped = []
            seen = set()
            for candidate in candidates:
                if candidate and candidate not in seen:
                    deduped.append(candidate)
                    seen.add(candidate)
            return deduped


        holdings["asset_type"] = holdings.apply(detect_asset_type, axis=1)
        fund_info = holdings.apply(
            lambda row: classify_fund_category(row) if row["asset_type"] == "Mutual Fund" else ("Not Fund", "not-applicable"),
            axis=1,
            result_type="expand",
        )
        holdings["fund_category"] = fund_info[0]
        holdings["fund_category_source"] = fund_info[1]

        sector_info = holdings.apply(assign_sector, axis=1, result_type="expand")
        holdings["sector"] = sector_info[0]
        holdings["sector_source"] = sector_info[1]
        holdings["google_symbol_candidates"] = holdings.apply(build_google_symbol_candidates, axis=1)
        holdings["model_sector"] = np.where(holdings["sector"].isin(MODEL_SECTORS), holdings["sector"], np.nan)
        holdings["sector_model_eligible"] = holdings["model_sector"].notna()

        holdings["review_bucket"] = np.select(
            [
                holdings["asset_type"].eq("Cash"),
                holdings["asset_type"].eq("Mutual Fund"),
                holdings["sector_model_eligible"],
            ],
            [
                "Cash",
                holdings["fund_category"],
                holdings["model_sector"],
            ],
            default="Off-model / Unknown",
        )

        unknown_sector_value = holdings.loc[
            holdings["sector"].isin(["Unknown"]) & (holdings["invested_now"] > 0), "invested_now"
        ].sum()
        if unknown_sector_value > 0:
            log_event(
                "mapping",
                "warning",
                f"Unknown sector mapping still covers ₹{unknown_sector_value:,.2f} of current value.",
            )

        print("Asset classification completed.")
        display(
            holdings[
                [
                    "stock_name",
                    "symbol",
                    "asset_type",
                    "fund_category",
                    "sector",
                    "sector_source",
                    "sector_model_eligible",
                    "invested_now",
                    "portfolio_share_pct",
                ]
            ]
        )

        mapping_summary = (
            holdings.groupby(["asset_type", "sector"], dropna=False)["invested_now"]
            .sum()
            .reset_index()
            .sort_values("invested_now", ascending=False)
        )
        display(mapping_summary)
        """
    ),
    md(
        r"""
        ## 3. Google Finance Data Enrichment

        This notebook uses the Google Finance Python client for historical prices.  
        It fetches:

        - Nifty 50 market proxy candidates for regime detection
        - India sector proxy candidates for the sector model
        - holding-level histories where available, so stock and fund review can use trailing data up to the rebalance date

        If a symbol cannot be resolved, the notebook logs the failure and either:

        - fails loudly when the missing data is critical for the sector model, or
        - falls back conservatively for non-critical stock or fund review
        """
    ),
    md(
        r"""
        ### What "Sector Coverage" Means

        `Sector coverage` is the share of model sectors for which the notebook can fetch usable monthly proxy history.

        A sector counts as covered only if:

        - a proxy symbol resolves, and
        - it returns enough month-end observations for monthly trailing signals

        Formula:

        - `Sector Coverage Ratio = Covered Model Sectors / Total Model Sectors`

        Why the notebook checks it:

        - the target-weight engine is cross-sectional across sectors
        - low coverage distorts z-scores, peer comparisons, and relative signal ranking
        - if too many sectors are missing, the model is no longer describing the India sector opportunity set in a stable way

        So this is a model-quality gate, not just a data warning.
        """
    ),
    code(
        r"""
        def safe_slug(text: str) -> str:
            return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))


        def normalize_google_symbol(symbol: str) -> str:
            cleaned = re.sub(r"\s+", " ", str(symbol or "").strip().upper())
            cleaned = cleaned.replace(": ", ":").replace(" :", ":")
            return cleaned


        def expand_google_symbol_candidates(symbol_candidates: list[str]) -> list[str]:
            expanded = []
            seen = set()

            def add(candidate: str) -> None:
                value = normalize_google_symbol(candidate)
                if value and value not in seen:
                    expanded.append(value)
                    seen.add(value)

            for original in symbol_candidates:
                base = normalize_google_symbol(original)
                if not base:
                    continue

                add(base)
                add(base.replace("_", " "))
                add(base.replace(" ", "_"))

                if ":" in base:
                    exchange, ticker = base.split(":", 1)
                    add(ticker)
                    if exchange == "INDEXNSE":
                        add(f"NSE:{ticker}")
                    if exchange == "NSE":
                        add(f"INDEXNSE:{ticker}")

            return expanded


        def trailing_return_from_series(price_series: pd.Series, months: int) -> float:
            clean = pd.to_numeric(price_series, errors="coerce").dropna()
            if len(clean) < months + 1:
                return np.nan
            return float(clean.iloc[-1] / clean.iloc[-months - 1] - 1.0)


        def last_complete_month_end(reference_date: pd.Timestamp | None = None) -> pd.Timestamp:
            reference_date = pd.Timestamp(reference_date or pd.Timestamp.today()).tz_localize(None)
            return (reference_date.to_period("M") - 1).to_timestamp("M")


        def parse_google_history_df(df: pd.DataFrame) -> pd.Series | None:
            if df is None or len(df) == 0:
                return None

            working = df.copy()
            working.columns = [str(col).strip().lower() for col in working.columns]

            date_col = None
            for candidate in ["date", "datetime", "timestamp", "time"]:
                if candidate in working.columns:
                    date_col = candidate
                    break

            close_col = None
            for candidate in ["close", "adj close", "price"]:
                if candidate in working.columns:
                    close_col = candidate
                    break

            if date_col is None or close_col is None:
                return None

            series = pd.Series(
                pd.to_numeric(working[close_col], errors="coerce").values,
                index=pd.to_datetime(working[date_col], errors="coerce"),
                name="close",
            ).dropna()

            if len(series) == 0:
                return None

            series = series[~series.index.duplicated(keep="last")].sort_index()
            monthly = series.resample("ME").last().dropna()
            return monthly if len(monthly) else None


        def load_cached_monthly_series(cache_key: str) -> pd.Series | None:
            cache_path = CACHE_DIR / f"{safe_slug(cache_key)}.csv"
            if not cache_path.exists() or REFRESH_CACHE:
                return None
            try:
                df = pd.read_csv(cache_path)
                if {"date", "close"} - set(df.columns):
                    return None
                series = pd.Series(
                    pd.to_numeric(df["close"], errors="coerce").values,
                    index=pd.to_datetime(df["date"]),
                    name="close",
                ).dropna()
                return series.sort_index()
            except Exception:
                return None


        def save_cached_monthly_series(cache_key: str, monthly_series: pd.Series) -> None:
            cache_path = CACHE_DIR / f"{safe_slug(cache_key)}.csv"
            cache_df = monthly_series.rename("close").reset_index()
            cache_df.columns = ["date", "close"]
            cache_df.to_csv(cache_path, index=False)


        def fetch_google_history(label: str, symbol_candidates: list[str], min_months: int = 24) -> tuple[pd.Series | None, str | None, list[dict], int, bool]:
            errors = []
            expanded_candidates = expand_google_symbol_candidates(symbol_candidates)
            best_series = None
            best_candidate = None
            best_months = 0
            for candidate in expanded_candidates:
                cache_key = f"{label}_{candidate}"
                cached = load_cached_monthly_series(cache_key)
                if cached is not None:
                    cached_months = int(len(cached))
                    if cached_months > best_months:
                        best_series = cached
                        best_candidate = candidate
                        best_months = cached_months
                    if cached_months >= min_months:
                        return cached, candidate, errors, cached_months, True

                for period in GOOGLE_HISTORY_PERIODS:
                    try:
                        time.sleep(GOOGLE_REQUEST_SLEEP_SECONDS)
                        raw_df = get_datum(candidate, period=period, interval=GOOGLE_INTERVAL_SECONDS)
                        monthly = parse_google_history_df(raw_df)
                        if monthly is not None:
                            month_count = int(len(monthly))
                            if month_count > best_months:
                                best_series = monthly
                                best_candidate = candidate
                                best_months = month_count
                            if month_count >= min_months:
                                save_cached_monthly_series(cache_key, monthly)
                                return monthly, candidate, errors, month_count, True
                    except Exception as exc:
                        errors.append(
                            {
                                "candidate": candidate,
                                "period": period,
                                "error": str(exc),
                            }
                        )
            return best_series, best_candidate, errors, best_months, False


        def fetch_symbol_table(label_map: dict[str, list[str]], min_months: int) -> tuple[pd.DataFrame, pd.DataFrame]:
            resolved_rows = []
            data = {}
            for label, candidates in label_map.items():
                series, matched_symbol, errors, best_months, usable = fetch_google_history(label, candidates, min_months=min_months)
                resolved_rows.append(
                    {
                        "label": label,
                        "matched_symbol": matched_symbol,
                        "history_found": usable,
                        "best_months_seen": best_months,
                        "tried_candidates": ", ".join(expand_google_symbol_candidates(candidates)[:8]),
                        "error_count": len(errors),
                    }
                )
                if series is not None and usable:
                    data[label] = series.rename(label)
                else:
                    if best_months > 0:
                        log_event(
                            "googlefinance",
                            "warning",
                            f"{label}: symbol resolved but only {best_months} month-end points were available; need at least {min_months}.",
                        )
                    else:
                        log_event("googlefinance", "warning", f"{label}: no usable history found.")

            resolution_df = pd.DataFrame(resolved_rows).sort_values(["history_found", "label"], ascending=[False, True])
            if not data:
                return pd.DataFrame(), resolution_df

            price_df = pd.concat(data, axis=1).sort_index()
            price_df.columns = list(data.keys())
            return price_df, resolution_df
        """
    ),
    code(
        r"""
        sector_proxy_prices, sector_proxy_resolution = fetch_symbol_table(
            SECTOR_PROXY_CANDIDATES,
            min_months=MIN_PROXY_HISTORY_MONTHS,
        )

        total_model_sectors = len(SECTOR_PROXY_CANDIDATES)
        covered_model_sectors = int(sector_proxy_resolution["history_found"].sum()) if not sector_proxy_resolution.empty else 0
        coverage_ratio = 0.0 if sector_proxy_resolution.empty else float(sector_proxy_resolution["history_found"].mean())
        sectors_found = int(sector_proxy_prices.shape[1])

        sector_proxy_resolution = sector_proxy_resolution.copy()
        sector_proxy_resolution["coverage_status"] = np.where(
            sector_proxy_resolution["history_found"],
            "usable",
            np.where(
                sector_proxy_resolution["best_months_seen"] > 0,
                "resolved_but_too_short",
                "not_resolved",
            ),
        )

        sector_coverage_summary = pd.DataFrame(
            {
                "metric": [
                    "total_model_sectors",
                    "covered_model_sectors",
                    "coverage_ratio",
                    "minimum_required_ratio",
                    "minimum_required_month_end_points",
                    "proxy_price_columns_loaded",
                ],
                "value": [
                    total_model_sectors,
                    covered_model_sectors,
                    coverage_ratio,
                    0.70,
                    MIN_PROXY_HISTORY_MONTHS,
                    sectors_found,
                ],
            }
        )

        print("Sector proxy coverage diagnostics")
        display(sector_coverage_summary)
        display(sector_proxy_resolution)

        if coverage_ratio < 0.70 or sectors_found < 5:
            raise ValueError(
                "Sector proxy coverage is too sparse for a stable recommendation. "
                f"Coverage ratio={coverage_ratio:.1%}, covered_sectors={covered_model_sectors}/{total_model_sectors}, "
                f"price_columns_loaded={sectors_found}. Check the coverage_status column above."
            )
        """
    ),
    code(
        r"""
        market_proxy_monthly, market_proxy_symbol, market_errors, market_proxy_months, market_proxy_usable = fetch_google_history(
            "Nifty50MarketProxy",
            MARKET_PROXY_CANDIDATES + BROAD_MARKET_BENCHMARKS,
            min_months=MIN_PROXY_HISTORY_MONTHS,
        )

        if market_proxy_monthly is None or not market_proxy_usable:
            market_proxy_monthly = sector_proxy_prices.mean(axis=1).rename("SectorAverageMarketProxy").dropna()
            market_proxy_symbol = "fallback:sector_average"
            log_event(
                "googlefinance",
                "warning",
                f"Could not fetch a usable Nifty 50 Google Finance history with at least {MIN_PROXY_HISTORY_MONTHS} month-end points. Regime detection will use the equal-weight average of fetched sector proxies instead.",
            )

        if market_proxy_monthly is None or market_proxy_monthly.empty:
            raise ValueError(
                "Could not build any market proxy series. Google Finance failed for Nifty candidates and the sector proxy table is empty."
            )

        rebalance_date = min(last_complete_month_end(), sector_proxy_prices.index.max(), market_proxy_monthly.index.max())
        sector_proxy_prices = sector_proxy_prices.loc[:rebalance_date].sort_index()
        market_proxy_monthly = market_proxy_monthly.loc[:rebalance_date].sort_index()

        market_proxy_summary = pd.DataFrame(
            {
                "metric": [
                    "market_proxy_symbol_used",
                    "market_proxy_best_months_seen",
                    "market_proxy_usable",
                    "rebalance_date",
                ],
                "value": [
                    market_proxy_symbol,
                    market_proxy_months,
                    market_proxy_usable,
                    rebalance_date.date(),
                ],
            }
        )

        print("Market proxy diagnostics")
        display(market_proxy_summary)
        if market_errors:
            display(pd.DataFrame(market_errors).head(20))
        """
    ),
    code(
        r"""
        holding_candidate_map = {
            f"{row.holding_id}__{row.stock_name}": row.google_symbol_candidates
            for row in holdings.itertuples(index=False)
            if row.asset_type != "Cash"
        }
        holding_price_history, holding_history_resolution = fetch_symbol_table(
            holding_candidate_map,
            min_months=MIN_HOLDING_HISTORY_MONTHS,
        )
        holding_price_history = holding_price_history.loc[:rebalance_date].sort_index()

        available_proxy_months = int(len(sector_proxy_prices.index))
        EFFECTIVE_LOOKBACK_SMA = min(LOOKBACK_SMA, max(6, available_proxy_months - 1))
        EFFECTIVE_VOL_LONG = min(VOL_LONG, max(6, available_proxy_months - 1))
        EFFECTIVE_VOL_SHORT = min(VOL_SHORT, max(3, min(6, EFFECTIVE_VOL_LONG // 2)))
        EFFECTIVE_Z_WINDOW = min(Z_WINDOW, max(12, available_proxy_months - 1))
        EFFECTIVE_Z_MIN_PERIODS = min(Z_MIN_PERIODS, max(6, EFFECTIVE_Z_WINDOW // 2))

        if EFFECTIVE_Z_WINDOW < Z_WINDOW or EFFECTIVE_VOL_LONG < VOL_LONG:
            log_event(
                "googlefinance",
                "warning",
                f"Adaptive windowing used because Google Finance only provided {available_proxy_months} monthly observations. "
                f"z_window={EFFECTIVE_Z_WINDOW}, vol_long={EFFECTIVE_VOL_LONG}, sma={EFFECTIVE_LOOKBACK_SMA}.",
            )

        holding_history_summary = pd.DataFrame(
            {
                "metric": [
                    "holdings_requiring_history",
                    "holdings_with_usable_history",
                    "holding_history_coverage_ratio",
                    "available_proxy_months",
                    "effective_sma_window",
                    "effective_vol_short",
                    "effective_vol_long",
                    "effective_z_window",
                    "effective_z_min_periods",
                ],
                "value": [
                    len(holding_candidate_map),
                    int(holding_history_resolution["history_found"].sum()) if not holding_history_resolution.empty else 0,
                    float(holding_history_resolution["history_found"].mean()) if not holding_history_resolution.empty else 0.0,
                    available_proxy_months,
                    EFFECTIVE_LOOKBACK_SMA,
                    EFFECTIVE_VOL_SHORT,
                    EFFECTIVE_VOL_LONG,
                    EFFECTIVE_Z_WINDOW,
                    EFFECTIVE_Z_MIN_PERIODS,
                ],
            }
        )

        print(f"Rebalance date locked to last completed month-end: {rebalance_date.date()}")
        print(f"Market proxy symbol used: {market_proxy_symbol}")
        print("Holding history diagnostics")
        display(holding_history_summary)
        display(holding_history_resolution)
        """
    ),
    code(
        r"""
        def read_yield_series_from_csv(path: Path) -> pd.Series | None:
            df = pd.read_csv(path)
            lowered = {str(col).lower(): col for col in df.columns}

            date_col = None
            for candidate in ["date", "datetime", "timestamp"]:
                if candidate in lowered:
                    date_col = lowered[candidate]
                    break

            value_col = None
            for candidate in ["yield", "close", "value", "tnx", "us10y"]:
                if candidate in lowered:
                    value_col = lowered[candidate]
                    break

            if date_col is None or value_col is None:
                return None

            series = pd.Series(
                pd.to_numeric(df[value_col], errors="coerce").values,
                index=pd.to_datetime(df[date_col], errors="coerce"),
                name="yield",
            ).dropna()
            if len(series) == 0:
                return None

            return series.sort_index()


        def build_macro_proxy(index_like: pd.Index, market_returns: pd.Series) -> tuple[pd.Series, pd.Series, str]:
            for path in MACRO_YIELD_CSV_CANDIDATES:
                if path.exists():
                    try:
                        yield_series = read_yield_series_from_csv(path)
                        if yield_series is not None and len(yield_series) >= 12:
                            monthly_yield = yield_series.resample("ME").last().ffill()
                            macro = -monthly_yield.diff().reindex(index_like).ffill().fillna(0.0)
                            return macro, monthly_yield.reindex(index_like).ffill().bfill(), f"local:{path}"
                    except Exception as exc:
                        log_event("macro", "warning", f"Failed to load {path}: {exc}")

            fallback = -market_returns.reindex(index_like).ffill().fillna(0.0)
            log_event(
                "macro",
                "warning",
                "10Y yield data unavailable. Macro signal fell back to inverse monthly Nifty 50 return.",
            )
            return fallback, pd.Series(np.nan, index=index_like), "fallback:market_inverse"


        market_returns_monthly = market_proxy_monthly.pct_change(fill_method=None).dropna()
        macro_proxy_monthly, yield_10y_monthly, macro_source = build_macro_proxy(
            sector_proxy_prices.index,
            market_returns_monthly,
        )

        print(f"Macro source used: {macro_source}")
        """
    ),
    md(
        r"""
        ## 4. Monthly Signal Generation and Regime Detection

        This section mirrors the Part 2 logic from the reference notebook:

        - rolling normalized trailing signals
        - optional IC-based calibration
        - robust 3-state regime detection with a fallback when the HMM is not stable
        """
    ),
    code(
        r"""
        def rolling_z_df(df: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
            mu = df.rolling(window=window, min_periods=min_periods).mean().shift(1)
            sigma = df.rolling(window=window, min_periods=min_periods).std(ddof=0).shift(1)
            return (df - mu) / (sigma + EPSILON)


        def cross_sectional_z_df(df: pd.DataFrame) -> pd.DataFrame:
            mu = df.mean(axis=1)
            sigma = df.std(axis=1, ddof=0).replace(0.0, np.nan)
            return df.sub(mu, axis=0).div(sigma, axis=0).fillna(0.0)


        def build_signal_frames(prices_df: pd.DataFrame, macro_series: pd.Series) -> tuple[dict, dict]:
            monthly_returns = prices_df.pct_change(fill_method=None)
            m3 = prices_df.pct_change(LOOKBACK_3M, fill_method=None)
            m6 = prices_df.pct_change(LOOKBACK_6M, fill_method=None)
            sma_12 = prices_df.rolling(EFFECTIVE_LOOKBACK_SMA, min_periods=max(min(EFFECTIVE_LOOKBACK_SMA, 6), 3)).mean()
            mr = -(prices_df - sma_12) / (sma_12.clip(lower=1.0) + EPSILON)
            mr = mr.clip(-2.0, 2.0)
            vr_ratio = monthly_returns.rolling(EFFECTIVE_VOL_SHORT).std() / (monthly_returns.rolling(EFFECTIVE_VOL_LONG).std() + EPSILON)
            vr = -(vr_ratio - 1.0)

            macro_vector = macro_series.reindex(prices_df.index).ffill().fillna(0.0).values
            mp = pd.DataFrame(
                np.repeat(macro_vector[:, None], prices_df.shape[1], axis=1),
                index=prices_df.index,
                columns=prices_df.columns,
            )

            raw = {"M3": m3, "M6": m6, "MR": mr, "VR": vr, "MP": mp}
            ts_norm = {
                name: rolling_z_df(frame.astype(float), EFFECTIVE_Z_WINDOW, EFFECTIVE_Z_MIN_PERIODS).fillna(0.0)
                for name, frame in raw.items()
            }
            if CROSS_SECTIONAL_STANDARDIZE:
                norm = {name: cross_sectional_z_df(frame) for name, frame in ts_norm.items()}
            else:
                norm = ts_norm
            return raw, norm


        def cross_sectional_ic(signal_row: pd.Series, future_row: pd.Series, method: str = "spearman") -> float:
            df = pd.concat(
                [
                    pd.to_numeric(signal_row, errors="coerce").rename("signal"),
                    pd.to_numeric(future_row, errors="coerce").rename("return"),
                ],
                axis=1,
            ).dropna()
            if len(df) < 3:
                return np.nan
            return float(df["signal"].corr(df["return"], method=method))


        def estimate_signal_weights(norm_components: dict, future_returns: pd.DataFrame, mode: str, min_obs: int = 12) -> tuple[pd.DataFrame, pd.Series]:
            keys = ["M3", "M6", "MR", "VR", "MP"]
            equal = pd.Series(1.0 / len(keys), index=keys)

            if mode == "equal":
                report = pd.DataFrame(
                    {
                        "signal": keys,
                        "n_obs": 0,
                        "mean_ic": np.nan,
                        "abs_mean_ic": np.nan,
                        "ic_std": np.nan,
                        "ic_ir": np.nan,
                        "weight": equal.values,
                        "weight_note": "equal-weight default",
                    }
                ).set_index("signal")
                return report, equal

            rows = []
            for key in keys:
                ic_values = []
                component = norm_components[key].reindex(future_returns.index)
                for dt in component.index:
                    ic = cross_sectional_ic(component.loc[dt], future_returns.loc[dt])
                    if np.isfinite(ic):
                        ic_values.append(ic)
                ic_series = pd.Series(ic_values, dtype=float)
                mean_ic = float(ic_series.mean()) if len(ic_series) else np.nan
                abs_mean_ic = float(ic_series.abs().mean()) if len(ic_series) else np.nan
                ic_std = float(ic_series.std(ddof=1)) if len(ic_series) > 1 else np.nan
                ic_ir = float(mean_ic / ic_std) if np.isfinite(ic_std) and abs(ic_std) > EPSILON else np.nan
                rows.append(
                    {
                        "signal": key,
                        "n_obs": int(len(ic_series)),
                        "mean_ic": mean_ic,
                        "abs_mean_ic": abs_mean_ic,
                        "ic_std": ic_std,
                        "ic_ir": ic_ir,
                    }
                )

            report = pd.DataFrame(rows).set_index("signal")
            if (report["n_obs"] >= min_obs).all():
                raw_weights = report["abs_mean_ic"].clip(lower=0.0).fillna(0.0)
                weights = raw_weights / raw_weights.sum() if raw_weights.sum() > EPSILON else equal.copy()
                note = "absolute cross-sectional IC calibrated"
            else:
                weights = equal.copy()
                note = "equal-weight fallback because IC sample is too short"

            report["weight"] = weights
            report["weight_note"] = note
            return report, weights


        def compose_signal(norm_components: dict, weights: pd.Series) -> pd.DataFrame:
            composite = None
            for name, weight in weights.items():
                piece = float(weight) * norm_components[name]
                composite = piece if composite is None else composite.add(piece, fill_value=0.0)
            return composite.clip(-1.0, 1.0).fillna(0.0)


        def build_transition_matrix_from_regimes(regime_series: pd.Series) -> pd.DataFrame:
            ordered = ["Bear", "Sideways", "Bull"]
            trans_counts = pd.DataFrame(0.0, index=ordered, columns=ordered)
            cleaned = regime_series.dropna().astype(str)
            for prev_rg, next_rg in zip(cleaned.iloc[:-1], cleaned.iloc[1:]):
                if prev_rg in ordered and next_rg in ordered:
                    trans_counts.loc[prev_rg, next_rg] += 1.0
            trans = trans_counts.copy()
            for regime in ordered:
                row_sum = trans.loc[regime].sum()
                if row_sum > 0:
                    trans.loc[regime] = trans.loc[regime] / row_sum
                else:
                    trans.loc[regime, regime] = 1.0
            return trans


        def heuristic_regime_fallback(market_returns: pd.Series, reason: str) -> tuple[dict, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            ordered = ["Bear", "Sideways", "Bull"]
            clean = market_returns.dropna().astype(float)
            if len(clean) == 0:
                raise ValueError("Market return series is empty after dropping NaNs.")

            q1 = float(clean.quantile(1 / 3))
            q2 = float(clean.quantile(2 / 3))

            def label(value: float) -> str:
                if value <= q1:
                    return "Bear"
                if value >= q2:
                    return "Bull"
                return "Sideways"

            regimes = clean.apply(label).rename("regime")
            probs = pd.DataFrame(0.0, index=clean.index, columns=ordered)
            for regime in ordered:
                probs.loc[regimes == regime, regime] = 1.0

            diag_rows = []
            for state_id, regime in enumerate(ordered):
                subset = clean.loc[regimes == regime]
                diag_rows.append(
                    {
                        "state_id": state_id,
                        "regime": regime,
                        "mean_return": float(subset.mean()) if len(subset) else np.nan,
                        "volatility": float(subset.std(ddof=0)) if len(subset) else np.nan,
                        "count": int(len(subset)),
                    }
                )

            meta = {
                "model_type": "heuristic_fallback",
                "reason": reason,
                "n_obs": int(len(clean)),
                "q1": q1,
                "q2": q2,
            }
            return meta, regimes, probs, pd.DataFrame(diag_rows), build_transition_matrix_from_regimes(regimes)


        def fit_hmm_regime_robust(market_returns: pd.Series) -> tuple[object, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            clean = market_returns.dropna().astype(float)
            min_obs = max(12, HMM_STATES * 4)

            if not HMMLEARN_AVAILABLE:
                return heuristic_regime_fallback(clean, "hmmlearn unavailable")

            if len(clean) < min_obs:
                return heuristic_regime_fallback(clean, f"short history: {len(clean)} observations, need about {min_obs}")

            standardized = (clean - clean.mean()) / (clean.std(ddof=0) + EPSILON)
            X = standardized.values.reshape(-1, 1)

            best_model = None
            best_ll = -np.inf
            for seed in HMM_SEEDS:
                try:
                    model = GaussianHMM(
                        n_components=HMM_STATES,
                        covariance_type="full",
                        n_iter=HMM_ITER,
                        random_state=seed,
                    )
                    model.fit(X)
                    ll = model.score(X)
                    if ll > best_ll:
                        best_model = model
                        best_ll = ll
                except Exception:
                    continue

            if best_model is None:
                return heuristic_regime_fallback(clean, "GaussianHMM fitting failed for all seeds")

            states = best_model.predict(X)
            probs = best_model.predict_proba(X)

            tmp = pd.DataFrame({"return": clean.values, "state": states}, index=clean.index)
            state_mean = tmp.groupby("state")["return"].mean()
            state_vol = tmp.groupby("state")["return"].std(ddof=0)
            state_count = tmp.groupby("state")["return"].size()

            ordered_states = state_mean.sort_values().index.tolist()
            regime_names = {ordered_states[0]: "Bear", ordered_states[1]: "Sideways", ordered_states[2]: "Bull"}
            regimes = pd.Series(states, index=clean.index).map(regime_names).rename("regime")

            probability_df = pd.DataFrame(probs, index=clean.index)
            probability_df.columns = [regime_names.get(i, str(i)) for i in range(HMM_STATES)]
            probability_df = probability_df.T.groupby(level=0).sum().T
            for missing in ["Bear", "Sideways", "Bull"]:
                if missing not in probability_df.columns:
                    probability_df[missing] = 0.0
            probability_df = probability_df[["Bear", "Sideways", "Bull"]]

            diag = pd.DataFrame(
                {
                    "state_id": list(state_mean.index),
                    "regime": [regime_names.get(i, str(i)) for i in state_mean.index],
                    "mean_return": [state_mean.get(i, np.nan) for i in state_mean.index],
                    "volatility": [state_vol.get(i, np.nan) for i in state_mean.index],
                    "count": [state_count.get(i, 0) for i in state_mean.index],
                }
            ).sort_values("mean_return")

            trans = pd.DataFrame(
                best_model.transmat_,
                index=[regime_names.get(i, str(i)) for i in range(HMM_STATES)],
                columns=[regime_names.get(i, str(i)) for i in range(HMM_STATES)],
            )
            trans = trans.groupby(level=0).sum().T.groupby(level=0).sum().T
            trans = trans.reindex(index=["Bear", "Sideways", "Bull"], columns=["Bear", "Sideways", "Bull"]).fillna(0.0)
            meta = {"model_type": "GaussianHMM", "log_likelihood": best_ll, "n_obs": int(len(clean))}
            return meta, regimes, probability_df, diag, trans


        sector_signal_raw, sector_signal_norm = build_signal_frames(sector_proxy_prices, macro_proxy_monthly)
        future_sector_returns = sector_proxy_prices.pct_change(fill_method=None).shift(-1)
        signal_weight_report, active_signal_weights = estimate_signal_weights(
            sector_signal_norm,
            future_sector_returns,
            mode=SIGNAL_WEIGHT_MODE,
            min_obs=12,
        )
        composite_scores = compose_signal(sector_signal_norm, active_signal_weights)

        regime_meta, regime_series, regime_probabilities, regime_diagnostics, regime_transition = fit_hmm_regime_robust(
            market_returns_monthly.loc[:rebalance_date]
        )
        latest_regime = str(regime_series.iloc[-1])
        latest_signal_date = composite_scores.index.max()

        print("Signal weights in use:")
        display(signal_weight_report)
        print("Regime diagnostics:")
        display(regime_diagnostics)
        if regime_meta.get("model_type") != "GaussianHMM":
            print(f"Fallback regime method used: {regime_meta.get('reason')}")
        print(f"Latest regime: {latest_regime}")
        """
    ),
    md(
        r"""
        ## 5. Target Weight Construction and Current-vs-Target Comparison

        The target sector logic follows the same idea as the reference notebook:

        - start from a stable base allocation
        - tilt it by transparent signal strength
        - clip the result to regime-aware sector bounds
        - normalize back to 100%

        The comparison is run on the **modeled sector sleeve only**.  
        Broad market funds, diversified funds, hybrid funds, cash, and off-model sectors are shown separately so we do not mix unlike exposures.
        """
    ),
    code(
        r"""
        def inverse_vol_weights_from_prices(prices_df: pd.DataFrame) -> pd.Series:
            returns = prices_df.pct_change(fill_method=None).dropna(how="all")
            if len(returns) < 2:
                return pd.Series(1.0 / prices_df.shape[1], index=prices_df.columns)
            vol = returns.std(ddof=1).replace(0.0, np.nan)
            inv_vol = (1.0 / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if inv_vol.sum() <= EPSILON:
                return pd.Series(1.0 / prices_df.shape[1], index=prices_df.columns)
            return inv_vol / inv_vol.sum()


        def pick_base_weights(prices_df: pd.DataFrame, mode: str = "inverse_vol") -> pd.Series:
            if mode == "inverse_vol":
                return inverse_vol_weights_from_prices(prices_df).reindex(prices_df.columns).fillna(0.0)
            if mode == "equal_weight":
                return pd.Series(1.0 / prices_df.shape[1], index=prices_df.columns)
            raise ValueError(f"Unsupported base weight mode: {mode}")


        def get_regime_bounds(sectors: list[str], regime: str) -> tuple[pd.Series, pd.Series]:
            regime_key = {"Bull": "Bull", "Sideways": "Base", "Bear": "Bear"}.get(regime, "Base")
            lower = pd.Series(index=sectors, dtype=float)
            upper = pd.Series(index=sectors, dtype=float)
            for sector in sectors:
                lo, hi = REGIME_BOUNDS.get(sector, REGIME_BOUNDS["Generic"])[regime_key]
                lower[sector] = lo
                upper[sector] = hi
            if lower.sum() > 1.0 or upper.sum() < 1.0:
                lower[:] = 0.0
                upper[:] = 1.0
            return lower, upper


        def repair_box_simplex(weights: np.ndarray, lb: np.ndarray, ub: np.ndarray, max_iter: int = 200) -> np.ndarray:
            working = np.clip(weights, lb, ub)
            for _ in range(max_iter):
                gap = 1.0 - working.sum()
                if abs(gap) < EPSILON:
                    return working
                room = (ub - working) if gap > 0 else (working - lb)
                feasible = room > EPSILON
                if not np.any(feasible):
                    break
                allocation = np.zeros_like(working)
                allocation[feasible] = gap * (room[feasible] / room[feasible].sum())
                working = np.clip(working + allocation, lb, ub)
            return working


        def project_to_box_simplex(target: pd.Series, lower: pd.Series, upper: pd.Series) -> pd.Series:
            idx = target.index
            t = target.reindex(idx).fillna(0.0).values.astype(float)
            lb = lower.reindex(idx).values.astype(float)
            ub = upper.reindex(idx).values.astype(float)

            def objective(weights: np.ndarray) -> float:
                return float(np.sum((weights - t) ** 2))

            x0 = repair_box_simplex(np.clip(t, lb, ub), lb, ub)
            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
            bounds = list(zip(lb, ub))
            result = minimize(
                objective,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 600, "ftol": EPSILON},
            )
            if result.success:
                fitted = result.x
            else:
                fitted = repair_box_simplex(x0, lb, ub)
            return pd.Series(fitted, index=idx)


        def compute_target_weights(base_weights: pd.Series, score_row: pd.Series, regime: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
            score = score_row.reindex(base_weights.index).fillna(0.0).clip(-1.0, 1.0)
            scalar = REGIME_SCALAR.get(regime, 1.0)
            raw = base_weights * (1.0 + TILT_STRENGTH * scalar * score)
            raw = raw.clip(lower=EPSILON)
            raw = raw / raw.sum()
            lb, ub = get_regime_bounds(list(base_weights.index), regime)
            target = project_to_box_simplex(raw, lb, ub)
            return target, lb, ub, raw


        modeled_holdings = holdings.loc[
            holdings["sector_model_eligible"] & (holdings["invested_now"] > 0)
        ].copy()
        if modeled_holdings.empty:
            raise ValueError("No holdings are eligible for the modeled sector sleeve.")

        model_sector_columns = [col for col in sector_proxy_prices.columns if col in MODEL_SECTORS]
        modeled_holdings = modeled_holdings.loc[modeled_holdings["model_sector"].isin(model_sector_columns)].copy()
        model_sleeve_value = float(modeled_holdings["invested_now"].sum())
        if model_sleeve_value <= 0:
            raise ValueError("Modeled sector sleeve value is not positive.")

        current_sector_value = (
            modeled_holdings.groupby("model_sector")["invested_now"]
            .sum()
            .reindex(model_sector_columns, fill_value=0.0)
        )
        current_sector_weight_model = current_sector_value / model_sleeve_value
        current_sector_weight_total = current_sector_value / total_portfolio_value

        latest_scores = composite_scores.loc[:rebalance_date].iloc[-1].reindex(model_sector_columns).fillna(0.0)
        base_weights = pick_base_weights(sector_proxy_prices[model_sector_columns], mode=BASE_WEIGHT_MODE)
        target_sector_weight, lower_bounds, upper_bounds, raw_target = compute_target_weights(
            base_weights,
            latest_scores,
            latest_regime,
        )

        if not np.isclose(float(current_sector_weight_model.sum()), 1.0, atol=1e-4):
            raise ValueError("Current modeled sector weights do not sum to 100%.")
        if not np.isclose(float(target_sector_weight.sum()), 1.0, atol=1e-4):
            raise ValueError("Target sector weights do not sum to 100%.")

        sector_gap = target_sector_weight - current_sector_weight_model.reindex(target_sector_weight.index).fillna(0.0)
        partial_trade_weight = PARTIAL_REBALANCE_FRACTION * sector_gap
        partial_trade_value = partial_trade_weight * model_sleeve_value
        turnover_notional_pct = float(partial_trade_weight.abs().sum())
        turnover_pct = 0.5 * turnover_notional_pct
        tx_cost_pct = turnover_notional_pct * TRANSACTION_COST
        tx_cost_value = model_sleeve_value * tx_cost_pct

        def sector_action(gap: float) -> str:
            if gap > REBALANCE_THRESHOLD:
                return "Increase"
            if gap < -REBALANCE_THRESHOLD:
                return "Decrease"
            return "Hold"


        sector_table = pd.DataFrame(
            {
                "sector": model_sector_columns,
                "current_weight_model": current_sector_weight_model.reindex(model_sector_columns).values,
                "current_weight_total": current_sector_weight_total.reindex(model_sector_columns).values,
                "current_value": current_sector_value.reindex(model_sector_columns).values,
                "base_weight": base_weights.reindex(model_sector_columns).values,
                "target_weight": target_sector_weight.reindex(model_sector_columns).values,
                "gap": sector_gap.reindex(model_sector_columns).values,
                "signal_score": latest_scores.reindex(model_sector_columns).values,
                "lower_bound": lower_bounds.reindex(model_sector_columns).values,
                "upper_bound": upper_bounds.reindex(model_sector_columns).values,
                "partial_trade_value": partial_trade_value.reindex(model_sector_columns).values,
                "regime": latest_regime,
            }
        )
        sector_table["action"] = sector_table["gap"].apply(sector_action)
        sector_table["reason"] = sector_table.apply(
            lambda row: (
                f"Current {row.current_weight_model:.1%}, target {row.target_weight:.1%}, "
                f"gap {row.gap:+.1%}, score {row.signal_score:+.2f}, "
                f"bounds [{row.lower_bound:.1%}, {row.upper_bound:.1%}]"
            ),
            axis=1,
        )
        sector_table = sector_table.sort_values(["action", "gap"], ascending=[True, False]).reset_index(drop=True)

        non_modeled_holdings = holdings.loc[~holdings["sector_model_eligible"] & (holdings["invested_now"] > 0)].copy()
        non_modeled_summary = (
            non_modeled_holdings.groupby(["asset_type", "review_bucket"])["invested_now"]
            .sum()
            .reset_index()
            .assign(portfolio_weight=lambda df: df["invested_now"] / total_portfolio_value)
            .sort_values("invested_now", ascending=False)
        )

        sector_summary_checks = pd.DataFrame(
            {
                "metric": [
                    "rebalance_date",
                    "model_sleeve_value",
                    "model_sleeve_share_of_portfolio",
                    "partial_turnover_pct",
                    "tx_cost_pct_on_model_sleeve",
                    "tx_cost_value",
                ],
                "value": [
                    rebalance_date.date(),
                    model_sleeve_value,
                    model_sleeve_value / total_portfolio_value,
                    turnover_pct,
                    tx_cost_pct,
                    tx_cost_value,
                ],
            }
        )

        display(sector_summary_checks)
        display(sector_table)
        display(non_modeled_summary)
        """
    ),
    md(
        r"""
        ## 6. Stock-Level and Mutual-Fund-Level Ranking

        The review engine below separates:

        - sector-model stock and ETF holdings
        - diversified or category-driven mutual funds

        It tries to use fetched trailing history when available, and falls back to the holdings file return columns when external history is not available.
        """
    ),
    code(
        r"""
        holding_label_lookup = {
            f"{row.holding_id}__{row.stock_name}": row.holding_id
            for row in holdings.itertuples(index=False)
            if row.asset_type != "Cash"
        }
        history_by_holding_id = {
            holding_label_lookup[column]: holding_price_history[column]
            for column in holding_price_history.columns
            if column in holding_label_lookup
        }


        def get_holding_history(row: pd.Series) -> pd.Series | None:
            return history_by_holding_id.get(row["holding_id"])


        def coalesce_return(row: pd.Series, history: pd.Series | None, months: int, fallback_col: str) -> float:
            fetched = trailing_return_from_series(history.loc[:rebalance_date], months) if history is not None else np.nan
            if np.isfinite(fetched):
                return fetched
            return float(row[fallback_col]) if pd.notna(row[fallback_col]) else np.nan


        def sector_proxy_return(sector: str, months: int) -> float:
            if sector not in sector_proxy_prices.columns:
                return np.nan
            return trailing_return_from_series(sector_proxy_prices[sector].loc[:rebalance_date], months)


        def sector_trend_strength(sector: str) -> float:
            if sector not in sector_proxy_prices.columns:
                return np.nan
            series = sector_proxy_prices[sector].loc[:rebalance_date].dropna()
            if len(series) < LOOKBACK_SMA:
                return np.nan
            sma = series.rolling(LOOKBACK_SMA).mean().iloc[-1]
            if not np.isfinite(sma) or sma == 0:
                return np.nan
            return float(series.iloc[-1] / sma - 1.0)


        enriched_rows = []
        for _, row in holdings.iterrows():
            history = get_holding_history(row)
            r3 = coalesce_return(row, history, 3, "return_3m")
            r6 = coalesce_return(row, history, 6, "return_6m")
            r12 = coalesce_return(row, history, 12, "return_1y")
            sector = row["model_sector"] if pd.notna(row["model_sector"]) else row["sector"]
            sector_3m = sector_proxy_return(sector, 3)
            sector_6m = sector_proxy_return(sector, 6)
            trend_strength = sector_trend_strength(sector)
            rel_strength = r6 - sector_6m if np.isfinite(r6) and np.isfinite(sector_6m) else np.nan
            enriched_rows.append(
                {
                    "holding_id": row["holding_id"],
                    "trailing_3m": r3,
                    "trailing_6m": r6,
                    "trailing_1y": r12,
                    "sector_proxy_3m": sector_3m,
                    "sector_proxy_6m": sector_6m,
                    "sector_trend_strength": trend_strength,
                    "relative_strength_vs_sector": rel_strength,
                }
            )

        enriched_returns = pd.DataFrame(enriched_rows)
        holdings = holdings.merge(enriched_returns, on="holding_id", how="left")
        sector_action_map = sector_table.set_index("sector")["action"].to_dict()
        sector_signal_map = sector_table.set_index("sector")["signal_score"].to_dict()

        stock_like = holdings.loc[
            holdings["asset_type"].isin(["Stock", "ETF"]) & (holdings["invested_now"] > 0)
        ].copy()

        def rank_within_group(series: pd.Series, ascending: bool = False) -> pd.Series:
            return series.rank(method="average", pct=True, ascending=ascending)


        if not stock_like.empty:
            stock_like["sector_for_rank"] = stock_like["sector"].fillna("Unknown")
            stock_like["rank_3m"] = stock_like.groupby("sector_for_rank")["trailing_3m"].transform(rank_within_group)
            stock_like["rank_6m"] = stock_like.groupby("sector_for_rank")["trailing_6m"].transform(rank_within_group)
            stock_like["rank_1y"] = stock_like.groupby("sector_for_rank")["trailing_1y"].transform(rank_within_group)
            stock_like["rank_rel"] = stock_like.groupby("sector_for_rank")["relative_strength_vs_sector"].transform(rank_within_group)
            stock_like["peer_count"] = stock_like.groupby("sector_for_rank")["holding_id"].transform("count")
            stock_like["sector_median_3m"] = stock_like.groupby("sector_for_rank")["trailing_3m"].transform("median")
            stock_like["sector_median_6m"] = stock_like.groupby("sector_for_rank")["trailing_6m"].transform("median")

            stock_like["stock_score"] = (
                0.25 * stock_like["rank_3m"].fillna(0.5)
                + 0.30 * stock_like["rank_6m"].fillna(0.5)
                + 0.25 * stock_like["rank_1y"].fillna(0.5)
                + 0.20 * stock_like["rank_rel"].fillna(0.5)
            )
            stock_like["relative_rank"] = stock_like.groupby("sector_for_rank")["stock_score"].transform(rank_within_group)
            stock_like["sector_action"] = stock_like["sector_for_rank"].map(sector_action_map).fillna("Hold")
            stock_like["sector_signal_score"] = stock_like["sector_for_rank"].map(sector_signal_map)
            stock_like["weak_momentum"] = (stock_like["trailing_3m"] < 0) & (stock_like["trailing_6m"] < 0)
            stock_like["underperforming"] = np.where(
                stock_like["peer_count"] >= 2,
                (stock_like["relative_rank"] <= 0.40)
                & stock_like["weak_momentum"]
                & (stock_like["sector_signal_score"].fillna(0.0) <= 0.25),
                stock_like["weak_momentum"] & (stock_like["relative_strength_vs_sector"].fillna(0.0) < 0),
            )
            stock_like["trim_candidate"] = (
                stock_like["sector_action"].eq("Decrease")
                & (stock_like["relative_rank"] <= 0.50)
                & (stock_like["trailing_3m"] < stock_like["sector_median_3m"])
                & (stock_like["trailing_6m"] < stock_like["sector_median_6m"])
            )
            stock_like["hold_add_candidate"] = (
                stock_like["sector_action"].eq("Increase")
                & (stock_like["relative_rank"] >= 0.60)
                & (stock_like["stock_score"] >= stock_like.groupby("sector_for_rank")["stock_score"].transform("median"))
            )

            stock_like["action_suggestion"] = np.select(
                [
                    stock_like["trim_candidate"],
                    stock_like["underperforming"],
                    stock_like["hold_add_candidate"],
                ],
                [
                    "Trim Candidate",
                    "Underperforming / Review",
                    "Hold / Add Candidate",
                ],
                default="Hold",
            )
            stock_like["reason"] = stock_like.apply(
                lambda row: (
                    f"3M {row.trailing_3m:+.1%}, 6M {row.trailing_6m:+.1%}, 1Y {row.trailing_1y:+.1%}, "
                    f"peer rank {row.relative_rank:.0%}, rel-vs-sector {row.relative_strength_vs_sector:+.1%}, "
                    f"sector action {row.sector_action}"
                ),
                axis=1,
            )
        else:
            stock_like = pd.DataFrame()


        supplemental_benchmark_candidates = {
            "Broad Market": BROAD_MARKET_BENCHMARKS,
            "Midcap": MIDCAP_BENCHMARKS,
            "Debt": DEBT_BENCHMARKS,
        }
        supplemental_benchmark_prices, supplemental_benchmark_resolution = fetch_symbol_table(
            supplemental_benchmark_candidates,
            min_months=MIN_HOLDING_HISTORY_MONTHS,
        )
        supplemental_benchmark_prices = supplemental_benchmark_prices.loc[:rebalance_date].sort_index()


        def benchmark_series_for_fund(row: pd.Series) -> tuple[str | None, pd.Series | None]:
            category = row["fund_category"]
            name = normalize_name(row["stock_name"])
            sector = row["sector"]

            if category == "Sectoral/Thematic" and sector in sector_proxy_prices.columns:
                return sector, sector_proxy_prices[sector]
            if category in {"Diversified", "Equity", "Index"}:
                if "midcap" in name and "Midcap" in supplemental_benchmark_prices.columns:
                    return "Midcap", supplemental_benchmark_prices["Midcap"]
                if "Broad Market" in supplemental_benchmark_prices.columns:
                    return "Broad Market", supplemental_benchmark_prices["Broad Market"]
                return None, None
            if category == "Debt":
                if "Debt" in supplemental_benchmark_prices.columns:
                    return "Debt", supplemental_benchmark_prices["Debt"]
                return None, None
            if category == "Hybrid":
                broad = supplemental_benchmark_prices["Broad Market"] if "Broad Market" in supplemental_benchmark_prices.columns else None
                debt = supplemental_benchmark_prices["Debt"] if "Debt" in supplemental_benchmark_prices.columns else None
                if broad is not None and debt is not None:
                    aligned = pd.concat([broad.rename("broad"), debt.rename("debt")], axis=1).dropna()
                    combo = 0.60 * aligned["broad"] + 0.40 * aligned["debt"]
                    return "60/40 Hybrid", combo
                return None, None
            return None, None


        funds = holdings.loc[
            holdings["asset_type"].eq("Mutual Fund") & (holdings["invested_now"] > 0)
        ].copy()

        if not funds.empty:
            fund_rows = []
            for _, row in funds.iterrows():
                benchmark_name, benchmark_series = benchmark_series_for_fund(row)
                peer_group = funds.loc[funds["fund_category"].eq(row["fund_category"])]
                peer_count = int(len(peer_group))
                benchmark_3m = trailing_return_from_series(benchmark_series.loc[:rebalance_date], 3) if benchmark_series is not None else np.nan
                benchmark_6m = trailing_return_from_series(benchmark_series.loc[:rebalance_date], 6) if benchmark_series is not None else np.nan
                benchmark_1y = trailing_return_from_series(benchmark_series.loc[:rebalance_date], 12) if benchmark_series is not None else np.nan

                gap_3m = row["trailing_3m"] - benchmark_3m if np.isfinite(row["trailing_3m"]) and np.isfinite(benchmark_3m) else np.nan
                gap_6m = row["trailing_6m"] - benchmark_6m if np.isfinite(row["trailing_6m"]) and np.isfinite(benchmark_6m) else np.nan
                gap_1y = row["trailing_1y"] - benchmark_1y if np.isfinite(row["trailing_1y"]) and np.isfinite(benchmark_1y) else np.nan

                fund_rows.append(
                    {
                        "holding_id": row["holding_id"],
                        "benchmark_name": benchmark_name,
                        "peer_count": peer_count,
                        "benchmark_gap_3m": gap_3m,
                        "benchmark_gap_6m": gap_6m,
                        "benchmark_gap_1y": gap_1y,
                    }
                )

            fund_eval = pd.DataFrame(fund_rows)
            funds = funds.merge(fund_eval, on="holding_id", how="left")
            funds["fund_score"] = (
                0.30 * funds["benchmark_gap_3m"].fillna(0.0)
                + 0.35 * funds["benchmark_gap_6m"].fillna(0.0)
                + 0.35 * funds["benchmark_gap_1y"].fillna(0.0)
            )
            funds["peer_rank"] = funds.groupby("fund_category")["fund_score"].rank(method="average", pct=True, ascending=False)
            funds["has_reliable_benchmark"] = funds[["benchmark_gap_3m", "benchmark_gap_6m", "benchmark_gap_1y"]].notna().sum(axis=1) >= 2
            funds["underperforming"] = (
                funds["has_reliable_benchmark"]
                & (funds["benchmark_gap_3m"].fillna(0.0) < 0)
                & (funds["benchmark_gap_6m"].fillna(0.0) < 0)
                & (funds["benchmark_gap_1y"].fillna(0.0) < 0)
            )
            funds["action_suggestion"] = np.select(
                [
                    ~funds["has_reliable_benchmark"],
                    funds["underperforming"],
                    funds["fund_score"] > 0,
                ],
                [
                    "Insufficient data",
                    "Underperforming / Review",
                    "Hold / Add Candidate",
                ],
                default="Hold",
            )
            funds["reason"] = funds.apply(
                lambda row: (
                    f"Category {row.fund_category}, benchmark {row.benchmark_name or 'NA'}, "
                    f"3M gap {row.benchmark_gap_3m:+.1%} | 6M gap {row.benchmark_gap_6m:+.1%} | 1Y gap {row.benchmark_gap_1y:+.1%}"
                    if row["has_reliable_benchmark"]
                    else "Benchmarking not reliable enough from available data."
                ),
                axis=1,
            )
        else:
            funds = pd.DataFrame()

        stock_output_table = stock_like[
            [
                "stock_name",
                "symbol",
                "sector_for_rank",
                "invested_now",
                "portfolio_share_pct",
                "trailing_3m",
                "trailing_6m",
                "trailing_1y",
                "relative_rank",
                "relative_strength_vs_sector",
                "action_suggestion",
                "reason",
            ]
        ].rename(columns={"sector_for_rank": "sector"}) if not stock_like.empty else pd.DataFrame()

        fund_output_table = funds[
            [
                "stock_name",
                "symbol",
                "fund_category",
                "invested_now",
                "portfolio_share_pct",
                "trailing_3m",
                "trailing_6m",
                "trailing_1y",
                "peer_rank",
                "benchmark_name",
                "action_suggestion",
                "reason",
            ]
        ] if not funds.empty else pd.DataFrame()

        display(stock_output_table)
        display(fund_output_table)
        """
    ),
    md(
        r"""
        ## 7. Final Tables, Charts, and Monthly Action Summary

        The outputs below are the monthly review pack:

        1. clean portfolio summary  
        2. current-vs-target sector table  
        3. stock-level review table  
        4. mutual-fund review table  
        5. charts for allocation, gaps, concentration, and underperformance  
        6. concise monthly action summary
        """
    ),
    code(
        r"""
        def fmt_pct(series: pd.Series) -> pd.Series:
            return series.map(lambda x: f"{x:.2%}" if pd.notna(x) else "NA")


        portfolio_summary = pd.DataFrame(
            {
                "metric": [
                    "Total portfolio value",
                    "Stocks / ETFs / Mutual Funds / Cash rows",
                    "Modeled sector sleeve value",
                    "Modeled sleeve share of portfolio",
                    "Off-model share of portfolio",
                    "Latest rebalance date",
                    "Latest detected regime",
                    "Signal weight mode",
                    "Base weight mode",
                    "Macro source",
                    "Estimated partial turnover",
                    "Estimated transaction cost drag",
                ],
                "value": [
                    f"₹{total_portfolio_value:,.2f}",
                    (
                        f"{int(holdings['asset_type'].eq('Stock').sum() + holdings['asset_type'].eq('ETF').sum())}"
                        f" / {int(holdings['asset_type'].eq('Mutual Fund').sum())}"
                        f" / {int(holdings['asset_type'].eq('Cash').sum())}"
                    ),
                    f"₹{model_sleeve_value:,.2f}",
                    f"{model_sleeve_value / total_portfolio_value:.2%}",
                    f"{1 - (model_sleeve_value / total_portfolio_value):.2%}",
                    str(rebalance_date.date()),
                    latest_regime,
                    SIGNAL_WEIGHT_MODE,
                    BASE_WEIGHT_MODE,
                    macro_source,
                    f"{turnover_pct:.2%}",
                    f"₹{tx_cost_value:,.2f}",
                ],
            }
        )

        display(portfolio_summary)

        sector_display = sector_table.copy()
        for column in [
            "current_weight_model",
            "current_weight_total",
            "base_weight",
            "target_weight",
            "gap",
            "lower_bound",
            "upper_bound",
        ]:
            sector_display[column] = fmt_pct(sector_display[column])
        sector_display["signal_score"] = sector_table["signal_score"].map(lambda x: f"{x:+.2f}")
        sector_display["current_value"] = sector_table["current_value"].map(lambda x: f"₹{x:,.2f}")
        sector_display["partial_trade_value"] = sector_table["partial_trade_value"].map(lambda x: f"₹{x:,.2f}")
        display(sector_display)

        if not stock_output_table.empty:
            stock_display = stock_output_table.copy()
            stock_display["invested_now"] = stock_display["invested_now"].map(lambda x: f"₹{x:,.2f}")
            for col in ["portfolio_share_pct", "trailing_3m", "trailing_6m", "trailing_1y", "relative_rank", "relative_strength_vs_sector"]:
                stock_display[col] = fmt_pct(stock_display[col])
            display(stock_display)

        if not fund_output_table.empty:
            fund_display = fund_output_table.copy()
            fund_display["invested_now"] = fund_display["invested_now"].map(lambda x: f"₹{x:,.2f}")
            for col in ["portfolio_share_pct", "trailing_3m", "trailing_6m", "trailing_1y", "peer_rank"]:
                fund_display[col] = fmt_pct(fund_display[col])
            display(fund_display)

        fig, axes = plt.subplots(2, 2, figsize=(18, 12))

        plot_sector = sector_table.sort_values("target_weight", ascending=False)
        x = np.arange(len(plot_sector))
        width = 0.38
        axes[0, 0].bar(x - width / 2, plot_sector["current_weight_model"] * 100, width=width, label="Current")
        axes[0, 0].bar(x + width / 2, plot_sector["target_weight"] * 100, width=width, label="Target")
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(plot_sector["sector"], rotation=25, ha="right")
        axes[0, 0].set_title("Current vs Target Sector Allocation")
        axes[0, 0].set_ylabel("Weight (%)")
        axes[0, 0].legend()

        gap_colors = ["#198754" if gap > 0 else "#dc3545" if gap < 0 else "#6c757d" for gap in plot_sector["gap"]]
        axes[0, 1].bar(plot_sector["sector"], plot_sector["gap"] * 100, color=gap_colors)
        axes[0, 1].axhline(REBALANCE_THRESHOLD * 100, color="black", linestyle="--", linewidth=1.0)
        axes[0, 1].axhline(-REBALANCE_THRESHOLD * 100, color="black", linestyle="--", linewidth=1.0)
        axes[0, 1].axhline(0, color="black", linewidth=0.8)
        axes[0, 1].set_title("Sector Overweight / Underweight Gaps")
        axes[0, 1].set_ylabel("Gap (%)")
        axes[0, 1].tick_params(axis="x", rotation=25)

        concentration = holdings.loc[holdings["invested_now"] > 0, ["stock_name", "portfolio_share_pct"]].sort_values("portfolio_share_pct", ascending=False)
        axes[1, 0].bar(concentration["stock_name"], concentration["portfolio_share_pct"] * 100, color="#0d6efd")
        axes[1, 0].set_title("Portfolio Concentration by Holding")
        axes[1, 0].set_ylabel("Portfolio Weight (%)")
        axes[1, 0].tick_params(axis="x", rotation=50)

        weakness_rows = []
        if not stock_like.empty:
            weakness_rows.extend(
                [
                    {"name": row["stock_name"], "score": row["stock_score"], "type": "Stock / ETF"}
                    for _, row in stock_like.sort_values("stock_score", ascending=True).head(8).iterrows()
                ]
            )
        if not funds.empty:
            weakness_rows.extend(
                [
                    {"name": row["stock_name"], "score": row["fund_score"], "type": "Mutual Fund"}
                    for _, row in funds.sort_values("fund_score", ascending=True).head(8).iterrows()
                ]
            )
        weakness_df = pd.DataFrame(weakness_rows)
        if not weakness_df.empty:
            weakness_df = weakness_df.sort_values("score", ascending=True).head(10)
            bar_colors = weakness_df["type"].map({"Stock / ETF": "#dc3545", "Mutual Fund": "#fd7e14"}).fillna("#6c757d")
            axes[1, 1].barh(weakness_df["name"], weakness_df["score"], color=bar_colors)
            axes[1, 1].axvline(0, color="black", linewidth=0.8)
            axes[1, 1].set_title("Underperformance Ranking")
            axes[1, 1].set_xlabel("Lower score = weaker trailing profile")
        else:
            axes[1, 1].text(0.5, 0.5, "No underperformance ranking available", ha="center", va="center")
            axes[1, 1].set_axis_off()

        plt.tight_layout()
        plt.show()

        strongest_increase = sector_table.loc[sector_table["action"].eq("Increase")].sort_values("gap", ascending=False)
        strongest_decrease = sector_table.loc[sector_table["action"].eq("Decrease")].sort_values("gap")
        stock_reviews = stock_like.loc[
            stock_like["action_suggestion"].isin(["Trim Candidate", "Underperforming / Review", "Hold / Add Candidate"])
        ].copy() if not stock_like.empty else pd.DataFrame()
        fund_reviews = funds.loc[
            funds["action_suggestion"].isin(["Underperforming / Review", "Hold / Add Candidate", "Insufficient data"])
        ].copy() if not funds.empty else pd.DataFrame()

        summary_lines = [
            f"### Monthly rebalance summary for {rebalance_date.date()}",
            "",
            f"- Regime detected: **{latest_regime}**",
            f"- Modeled sector sleeve: **₹{model_sleeve_value:,.2f}** ({model_sleeve_value / total_portfolio_value:.1%} of total portfolio)",
            f"- Partial monthly rebalance assumption: **{PARTIAL_REBALANCE_FRACTION:.0%}** of the gap with estimated transaction cost drag of **₹{tx_cost_value:,.2f}**",
            "",
            "### What to do this month",
        ]

        if not strongest_increase.empty:
            for _, row in strongest_increase.head(3).iterrows():
                summary_lines.append(
                    f"- Increase **{row['sector']}** because current weight is {row['current_weight_model']:.1%} versus target {row['target_weight']:.1%}, gap {row['gap']:+.1%}, signal {row['signal_score']:+.2f}."
                )

        if not strongest_decrease.empty:
            for _, row in strongest_decrease.head(3).iterrows():
                summary_lines.append(
                    f"- Reduce **{row['sector']}** because current weight is {row['current_weight_model']:.1%} versus target {row['target_weight']:.1%}, gap {row['gap']:+.1%}, signal {row['signal_score']:+.2f}."
                )

        if strongest_increase.empty and strongest_decrease.empty:
            summary_lines.append(
                f"- No sector gap exceeds the {REBALANCE_THRESHOLD:.0%} threshold, so the sector sleeve is a **Hold** this month."
            )

        if not stock_reviews.empty:
            summary_lines.append("")
            summary_lines.append("### Stock / ETF review")
            for _, row in stock_reviews.head(5).iterrows():
                summary_lines.append(
                    f"- **{row['stock_name']}**: {row['action_suggestion']} because 3M is {row['trailing_3m']:+.1%}, 6M is {row['trailing_6m']:+.1%}, 1Y is {row['trailing_1y']:+.1%}, and peer rank is {row['relative_rank']:.0%}."
                )

        if not fund_reviews.empty:
            summary_lines.append("")
            summary_lines.append("### Mutual fund review")
            for _, row in fund_reviews.head(5).iterrows():
                summary_lines.append(f"- **{row['stock_name']}**: {row['action_suggestion']}. {row['reason']}")

        if not non_modeled_summary.empty:
            summary_lines.append("")
            summary_lines.append("### Non-modeled sleeve note")
            for _, row in non_modeled_summary.head(5).iterrows():
                summary_lines.append(
                    f"- {row['review_bucket']}: ₹{row['invested_now']:,.2f} ({row['portfolio_weight']:.1%} of total portfolio) is shown outside the sector-tilt denominator so diversified or non-sector assets are not forced into a single-sector call."
                )

        display(Markdown("\n".join(summary_lines)))

        if EVENT_LOG:
            event_log_df = pd.DataFrame(EVENT_LOG).sort_values(["level", "timestamp"], ascending=[True, True])
            display(event_log_df)
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.x",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


output_path = Path("personal_portfolio_rebal_india_engine.ipynb")
output_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(output_path.resolve())
