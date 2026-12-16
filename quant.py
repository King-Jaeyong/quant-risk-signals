from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from boundary import validate_ohlcv as boundary_validate
import numpy as np
import pandas as pd

# ─── 상수 (LOCK — 임의 변경 금지) ──────────────────────────────────────────────

TRAILING_WINDOW = 126          # 정규화 트레일링 윈도우 (거래일)
MIN_TRAILING_OBS = 100         # 트레일링 윈도우 내 최소 유효 관측치

TIER_BOUNDARIES = (            # (하한 포함, 상한 미포함, tier명) — 마지막 구간만 상한 포함
    (0.0, 20.0, "LOW"),
    (20.0, 60.0, "NORMAL"),
    (60.0, 80.0, "ELEVATED"),
    (80.0, 100.0, "HIGH"),
)

MARKET_CONFIG = {
    "CN": {"horizon": "1D", "model_status": "RESEARCH_DEMO"},
    "US": {"horizon": "5D", "model_status": "RESEARCH_DEMO"},
}

REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")


# ─── 출력 표현 ────────────────────────────────────────────────────────────────

@dataclass
class RiskResult:
    """Risk Engine의 단일 시점(보통 최신 거래일) 출력."""
    ticker: Optional[str]
    market: str                        # "US" | "CN"
    as_of_date: Optional[str]          # "YYYY-MM-DD" (해당 거래일 데이터 기준)
    risk_percentile: Optional[float]   # 0~100, None이면 insufficient_history
    risk_tier: Optional[str]           # "LOW"|"NORMAL"|"ELEVATED"|"HIGH", None이면 insufficient_history
    horizon: str                       # "1D" | "5D"
    model_status: str                  # "VALIDATED" | "PROVISIONAL"
    insufficient_history: bool         # True면 위 두 값은 None
    components: Dict[str, Optional[float]] = field(default_factory=dict)  # 근거용 개별 feature percentile
    warnings: List[str] = field(default_factory=list)  # 조용한 fallback 금지 — 이상 상황은 여기에 기록
    related_validated_listing: Optional[str] = None  # 정보성 전용(2026.08.24) — 이중상장 참고, risk_tier/risk_percentile 미반영
    dual_listing_note: Optional[str] = None          # 정보성 전용 — pipeline/universe.py DUAL_LISTING_MAP 참조


# ─── 내부: 원시값(badness) 계산 ─────────────────────────────────────────────────

def _daily_returns(close: pd.Series) -> pd.Series:
    """ret = Close[t] / Close[t-1] - 1"""
    return close.pct_change()


def _volatility_regime_badness(close: pd.Series) -> pd.Series:
    """realized_vol_20 = ret의 20일 rolling std × sqrt(252) × 100 (연환산 %). badness = 그대로."""
    ret = _daily_returns(close)
    realized_vol_20 = ret.rolling(window=20).std() * np.sqrt(252) * 100
    return realized_vol_20


def _gap_risk_badness(open_: pd.Series, close: pd.Series) -> pd.Series:
    """gap_pct_raw = |(Open[t]-prev_close)/prev_close| × 100. badness = 그대로."""
    prev_close = close.shift(1)
    gap_pct_raw = ((open_ - prev_close) / prev_close).abs() * 100
    return gap_pct_raw


def _volume_asymmetry(close: pd.Series, volume: pd.Series) -> pd.Series:
    """vol_asymmetry_20 = up_vol_20 / down_vol_20 (방향 미적용, raw ratio)."""
    ret = _daily_returns(close)
    up_vol = volume.where(ret > 0, 0.0)
    down_vol = volume.where(ret < 0, 0.0)
    up_vol_20 = up_vol.rolling(window=20).sum()
    down_vol_20 = down_vol.rolling(window=20).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        asymmetry = up_vol_20 / down_vol_20
    return asymmetry


def _volume_risk_badness(close: pd.Series, volume: pd.Series, market: str) -> pd.Series:
    """
    CN: badness = vol_asymmetry_20 그대로 (매수우위 쏠림이 클수록 위험)
    US: badness = -vol_asymmetry_20 (매도우위 쏠림이 클수록 위험) — CN 프로덕션에만 사용, US는 미사용
    """
    asymmetry = _volume_asymmetry(close, volume)
    if market == "CN":
        return asymmetry
    elif market == "US":
        return -asymmetry
    raise ValueError(f"지원하지 않는 market: {market!r}")


def _price_structure_badness(close: pd.Series) -> pd.Series:
    """
    ma50 = Close 50일 rolling mean (min_periods=25)
    extension = (Close - ma50)/ma50 × 100
    badness = extension을 0 이하는 0으로 클리핑 (이동평균 위 이격만 위험으로 봄)
    """
    ma50 = close.rolling(window=50, min_periods=25).mean()
    extension = (close - ma50) / ma50 * 100
    return extension.clip(lower=0.0)


def _drawdown_family_raw(close: pd.Series) -> Dict[str, pd.Series]:
    """
    US 전용. 두 개의 독립 badness 시리즈를 반환 (각각 별도로 percentile화한 뒤 평균낼 것).
    roll_peak_126 = Close 126일 rolling max (min_periods=20) → current_dd → current_dd_badness = -current_dd
    roll_peak_60  = Close 60일 rolling max (min_periods=10) → dd_ratio_60 → max_dd_60(60일 rolling min, min_periods=10)
      → max_dd_badness = -max_dd_60
    """
    roll_peak_126 = close.rolling(window=126, min_periods=20).max()
    current_dd = (close / roll_peak_126 - 1) * 100

    roll_peak_60 = close.rolling(window=60, min_periods=10).max()
    dd_ratio_60 = (close / roll_peak_60 - 1) * 100
    max_dd_60 = dd_ratio_60.rolling(window=60, min_periods=10).min()

    return {
        "current_dd_badness": -current_dd,
        "max_dd_badness": -max_dd_60,
    }


# ─── 정규화: 126일 트레일링 백분위 ─────────────────────────────────────────────

def _trailing_percentile(
    badness: pd.Series,
    window: int = TRAILING_WINDOW,
    min_obs: int = MIN_TRAILING_OBS,
) -> pd.Series:
    """
    각 시점 t: t 이전(현재 제외) 최대 `window`거래일 중 badness[t]보다 작은 값의 비율 × 100.
    미래 데이터 절대 미참조. 유효 관측치(비-NaN) < min_obs 이면 NaN.
    """
    values = badness.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan)

    for t in range(n):
        current = values[t]
        if np.isnan(current):
            continue
        lo = max(0, t - window)
        hist = values[lo:t]  # t 자신은 제외
        hist_valid = hist[~np.isnan(hist)]
        if hist_valid.size < min_obs:
            continue
        out[t] = 100.0 * np.mean(hist_valid < current)

    return pd.Series(out, index=badness.index)


# ─── Tier 매핑 ────────────────────────────────────────────────────────────────

def _percentile_to_tier(pct: Optional[float]) -> Optional[str]:
    if pct is None or (isinstance(pct, float) and np.isnan(pct)):
        return None
    for lo, hi, name in TIER_BOUNDARIES:
        if name == "HIGH":
            if lo <= pct <= hi:
                return name
        elif lo <= pct < hi:
            return name
    # pct가 범위를 벗어나는 경우(이론상 0~100 밖) — 조용히 넘기지 않고 명시적으로 실패
    raise ValueError(f"risk_percentile이 유효 범위(0~100)를 벗어남: {pct}")


# ─── 입력 검증 ────────────────────────────────────────────────────────────────

def _validate_ohlcv(ohlcv: pd.DataFrame, market: str) -> pd.DataFrame:
    if market not in MARKET_CONFIG:
        raise ValueError(f"market은 'US' 또는 'CN'이어야 함, 받은 값: {market!r}")

    missing = [c for c in REQUIRED_COLUMNS if c not in ohlcv.columns]
    if missing:
        raise ValueError(f"OHLCV 필수 컬럼 누락: {missing}")

    df = boundary_validate(ohlcv)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("OHLCV에 중복된 Date가 있음 — 소스 데이터 확인 필요")

    return df


# ─── 메인: 전체 시계열 계산 ─────────────────────────────────────────────────────

def compute_risk_series(
    ohlcv: pd.DataFrame,
    market: str,
    model_status_override: Optional[str] = None,
) -> pd.DataFrame:
    """
    OHLCV 전체 이력에 대해 risk_percentile / risk_tier 시계열을 계산.
    회귀 테스트·백테스트·과거 종목 검증용. 프로덕션 단일 조회는 compute_risk_latest() 사용.

    model_status_override: 지정하면 MARKET_CONFIG 기본 model_status 대신 이 값을 그대로 노출
      (예: 검증 유니버스 밖 신규 종목 → "COVERAGE-UNVALIDATED" 계열). 계산 로직에는 전혀 영향 없음
      — CN/US 판정에 따른 feature 조합·정규화·tier 경계는 유니버스 소속 여부와 무관하게 동일 적용.

    반환 DataFrame (Date 기준 오름차순, 원본과 같은 행 수):
      Date, risk_percentile, risk_tier, horizon, model_status, insufficient_history,
      + 개별 feature percentile 컬럼(vol_pct, gap_pct, volume_pct, structure_pct 또는 drawdown_family_pct)
    """
    df = _validate_ohlcv(ohlcv, market)
    config = MARKET_CONFIG[market]

    vol_badness = _volatility_regime_badness(df["Close"])
    gap_badness = _gap_risk_badness(df["Open"], df["Close"])

    vol_pct = _trailing_percentile(vol_badness)
    gap_pct = _trailing_percentile(gap_badness)

    out = pd.DataFrame({"Date": df["Date"]})
    out["vol_pct"] = vol_pct
    out["gap_pct"] = gap_pct

    if market == "CN":
        volume_badness = _volume_risk_badness(df["Close"], df["Volume"], market="CN")
        structure_badness = _price_structure_badness(df["Close"])
        out["volume_pct"] = _trailing_percentile(volume_badness)
        out["structure_pct"] = _trailing_percentile(structure_badness)

        components = out[["vol_pct", "gap_pct", "volume_pct", "structure_pct"]]
        out["risk_percentile"] = components.mean(axis=1, skipna=False)

    else:  # US
        dd_raw = _drawdown_family_raw(df["Close"])
        current_dd_pct = _trailing_percentile(dd_raw["current_dd_badness"])
        max_dd_pct = _trailing_percentile(dd_raw["max_dd_badness"])
        out["drawdown_family_pct"] = (current_dd_pct + max_dd_pct) / 2.0

        components = out[["vol_pct", "gap_pct", "drawdown_family_pct"]]
        out["risk_percentile"] = components.mean(axis=1, skipna=False)

    out["risk_tier"] = out["risk_percentile"].apply(
        lambda p: _percentile_to_tier(None if pd.isna(p) else float(p))
    )
    out["insufficient_history"] = out["risk_percentile"].isna()
    out["horizon"] = config["horizon"]
    out["model_status"] = model_status_override if model_status_override is not None else config["model_status"]

    return out


# ─── 메인: 최신 시점 단일 조회 (프로덕션 진입점) ────────────────────────────────

def compute_risk_latest(
    ohlcv: pd.DataFrame,
    market: str,
    ticker: Optional[str] = None,
    model_status_override: Optional[str] = None,
    related_validated_listing: Optional[str] = None,
    dual_listing_note: Optional[str] = None,
) -> RiskResult:
    """
    프로덕션 진입점. OHLCV 이력(최소 126거래일 이상 트레일링 권장) 중
    가장 최근 거래일 기준 RiskResult 하나를 반환.

    model_status_override: compute_risk_series() 참조 — 유니버스 소속 여부에 따른
      COVERAGE-UNVALIDATED 계열 표기 주입용. 계산 로직에는 영향 없음.

    related_validated_listing / dual_listing_note: pipeline/universe.py의
      DUAL_LISTING_MAP에서 그대로 주입받아 RiskResult에 실어 보내기만 하는 정보성
      전용 필드(2026.08.24) — risk_percentile/risk_tier 계산에는 전혀 관여하지 않는다.
    """
    series = compute_risk_series(ohlcv, market, model_status_override=model_status_override)
    last = series.iloc[-1]

    warnings: List[str] = []
    if market == "CN":
        component_cols = ["vol_pct", "gap_pct", "volume_pct", "structure_pct"]
    else:
        component_cols = ["vol_pct", "gap_pct", "drawdown_family_pct"]

    components = {c: (None if pd.isna(last[c]) else float(last[c])) for c in component_cols}

    # volume asymmetry 분모=0(20일 내 하락일 거래량 0) → inf badness는 수식대로 유효한 값이지만
    # 조용히 넘기지 않고 근거로 남긴다.
    if market == "CN":
        volume_badness_last = _volume_risk_badness(
            _validate_ohlcv(ohlcv, market)["Close"],
            _validate_ohlcv(ohlcv, market)["Volume"],
            market="CN",
        ).iloc[-1]
        if np.isinf(volume_badness_last):
            warnings.append(
                "volume_asymmetry_undefined: 최근 20거래일 내 하락일 거래량 합이 0 — "
                "vol_asymmetry_20이 inf, 수식대로 최고위험 방향으로 처리됨"
            )

    insufficient = bool(pd.isna(last["risk_percentile"]))
    if insufficient:
        warnings.append(
            f"insufficient_history: 트레일링 윈도우 내 유효 관측치 {MIN_TRAILING_OBS}개 미만 — "
            "risk_percentile/risk_tier 산출 불가"
        )

    return RiskResult(
        ticker=ticker,
        market=market,
        as_of_date=last["Date"].strftime("%Y-%m-%d"),
        risk_percentile=None if insufficient else float(last["risk_percentile"]),
        risk_tier=None if insufficient else last["risk_tier"],
        horizon=last["horizon"],
        model_status=last["model_status"],
        insufficient_history=insufficient,
        components=components,
        warnings=warnings,
        related_validated_listing=related_validated_listing,
        dual_listing_note=dual_listing_note,
    )
