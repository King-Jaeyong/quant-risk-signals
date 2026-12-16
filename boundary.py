import pandas as pd
import numpy as np

def validate_ohlcv(frame):
    required=('Date','Open','High','Low','Close','Volume')
    if any(c not in frame.columns for c in required):raise ValueError('INVALID_OHLCV_MISSING_COLUMNS')
    if frame.empty:raise ValueError('INVALID_OHLCV_EMPTY')
    df=frame.copy()
    try:
        df['Date']=pd.to_datetime(df['Date'],errors='raise')
        if df.Date.isna().any() or df.Date.duplicated().any():raise ValueError('date')
        numeric=df[list(required[1:])].apply(pd.to_numeric,errors='raise')
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():raise ValueError('nonfinite')
    except (TypeError,ValueError,OverflowError) as e:raise ValueError('INVALID_OHLCV_DATE_OR_NONFINITE') from e
    if (numeric[['Open','High','Low','Close']]<=0).any().any():raise ValueError('INVALID_OHLCV_PRICE')
    if (numeric.Volume<0).any():raise ValueError('INVALID_OHLCV_VOLUME')
    if ((numeric.High<numeric[['Open','Low','Close']].max(axis=1))|(numeric.Low>numeric[['Open','High','Close']].min(axis=1))).any():raise ValueError('INVALID_OHLCV_RELATIONSHIP')
    df[list(required[1:])]=numeric
    return df.sort_values('Date').reset_index(drop=True)
