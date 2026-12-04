"""The symbol universe. A cross-sectional model is defined by its universe, so the
list lives in the package (not the fetch script) and both sides read it.

V8 is the original 99-name list, kept verbatim so v8 results stay reproducible
and so v9 can be scored on exactly the names v8 was scored on.

V9 adds ~200 liquid US large caps with long histories, chosen across every
sector. The docs named universe size as the top lever: at 99 names the median
day had only ~70 tradeable symbols, so 5 names per side was a thin book and
each day's rank IC was a noisy ~70-point correlation.

Survivorship: both lists are names that were listed when they were written, so
a backtest over them carries survivorship bias. The cross-sectional residual
target blunts it (the bias is mostly in the *level* of returns, which demeaning
removes), but it does not remove it. Names acquired or taken private during
2024-26 were left out because they fetch empty; BK, MMC and CTRA were
dropped after returning no data in the 2026-12 CI fetch.
"""

from __future__ import annotations

V8 = (
    # fmt: off
    "AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "META", "NVDA", "JPM", "V", "WMT",
    "JNJ", "PG", "MA", "UNH", "HD", "DIS", "BAC", "VZ", "ADBE", "CMCSA",
    "NFLX", "PFE", "INTC", "KO", "PEP", "CSCO", "ABT", "CRM", "T", "ABBV",
    "CVX", "NKE", "MRK", "MCD", "MDT", "TXN", "HON", "BA", "UNP", "AMGN",
    "IBM", "QCOM", "ORCL", "SBUX", "GS", "MMM", "CAT", "GE", "F", "GM",
    "C", "TGT", "LMT", "DE", "LOW", "UPS", "USB", "AXP", "MS", "WFC",
    "COP", "SLB", "EOG", "OXY", "VLO", "MPC", "PSX", "KMI", "WMB", "NEE",
    "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "PEG", "WEC", "AMT",
    "PLD", "CCI", "EQIX", "PSA", "DLR", "O", "WELL", "SPG", "AVB", "VRTX",
    "REGN", "ISRG", "SYK", "ZTS", "BSX", "EW", "GILD", "BIIB", "ILMN",
    # fmt: on
)

_V9_ADDITIONS = (
    # fmt: off
    # Technology
    "AVGO", "AMD", "MU", "AMAT", "LRCX", "KLAC", "ADI", "MCHP", "NXPI", "ON",
    "MRVL", "SNPS", "CDNS", "INTU", "NOW", "PANW", "FTNT", "ADSK", "CTSH", "ACN",
    "HPQ", "NTAP", "WDC", "STX", "GLW", "APH", "TEL", "KEYS", "ZBRA", "FFIV",
    "AKAM", "EBAY", "PYPL", "ADP", "PAYX", "FIS", "GPN", "IT", "CDW", "TYL",
    "ROP", "VRSN", "BR", "JKHY",
    # Communication
    "TMUS", "CHTR", "TTWO", "OMC", "FOXA", "NWSA", "LYV", "MTCH",
    # Consumer discretionary
    "BKNG", "TJX", "ROST", "ORLY", "AZO", "CMG", "YUM", "DRI", "MAR", "HLT",
    "LVS", "WYNN", "MGM", "RCL", "CCL", "BBY", "DG", "DLTR", "TSCO", "ULTA",
    "LULU", "GPC", "POOL", "DHI", "LEN", "PHM", "NVR", "HAS", "WHR", "TPR",
    "RL", "KMX", "EXPE", "LKQ", "BWA",
    # Consumer staples
    "COST", "MDLZ", "MO", "PM", "CL", "KMB", "GIS", "HSY", "KHC", "STZ",
    "SYY", "KR", "ADM", "TSN", "CAG", "CPB", "SJM", "HRL", "MKC", "CHD",
    "CLX", "EL", "KDP", "MNST", "TAP", "BG",
    # Health care
    "LLY", "TMO", "DHR", "BMY", "CVS", "CI", "ELV", "HUM", "MCK", "COR",
    "CAH", "HCA", "BDX", "BAX", "IQV", "A", "MTD", "WAT", "IDXX", "RMD",
    "DXCM", "ALGN", "STE", "ZBH", "COO", "CNC", "MOH", "INCY", "LH", "DGX",
    "TECH", "CRL", "WST", "PODD",
    # Financials
    "BLK", "SCHW", "SPGI", "MCO", "ICE", "CME", "CB", "PGR", "ALL", "TRV",
    "AIG", "MET", "PRU", "AFL", "AON", "AJG", "PNC", "TFC", "COF",
    "STT", "NTRS", "FITB", "KEY", "RF", "HBAN", "MTB", "SYF", "AMP",
    "TROW", "BEN", "IVZ", "RJF", "CINF", "L", "HIG", "PFG", "NDAQ", "MSCI",
    "BRO", "WRB", "GL", "AIZ",
    # Industrials
    "RTX", "NOC", "GD", "LHX", "TXT", "HII", "ETN", "EMR", "ITW", "PH",
    "ROK", "DOV", "CMI", "PCAR", "FDX", "CSX", "NSC", "WM", "RSG", "GWW",
    "FAST", "URI", "JCI", "TT", "LUV", "DAL", "UAL", "ODFL", "JBHT", "CHRW",
    "EXPD", "SWK", "SNA", "XYL", "AME", "ROL", "CTAS", "PWR", "J", "MAS",
    "NDSN", "IEX", "WAB", "LDOS", "EFX", "VRSK", "CPRT",
    # Energy
    "XOM", "DVN", "FANG", "HAL", "BKR", "APA", "OKE", "TRGP", "EQT",
    # Materials
    "LIN", "APD", "SHW", "ECL", "DD", "NEM", "FCX", "NUE", "STLD", "VMC",
    "MLM", "PPG", "IFF", "ALB", "CF", "MOS", "BALL", "PKG", "IP", "AVY",
    "CE", "EMN", "LYB",
    # Utilities
    "ED", "ES", "ETR", "FE", "PPL", "CMS", "DTE", "AEE", "CNP", "NI",
    "ATO", "LNT", "EIX", "PCG", "AWK", "NRG",
    # Real estate
    "EXR", "VTR", "MAA", "EQR", "ESS", "UDR", "ARE", "BXP", "KIM", "REG",
    "HST", "IRM", "SBAC",
    # fmt: on
)

V9 = V8 + _V9_ADDITIONS

UNIVERSES = {"v8": V8, "v9": V9}


def get(name: str) -> tuple[str, ...]:
    try:
        return UNIVERSES[name]
    except KeyError:
        raise ValueError(f"unknown universe {name!r}; choose from {sorted(UNIVERSES)}") from None
