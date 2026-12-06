
from __future__ import annotations

import logging
import os
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
try:
    from tensorflow.keras.utils import pad_sequences          # type: ignore
except ImportError:
    from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore

logger = logging.getLogger(__name__)



MAX_LEN = 179                             

INTERNAL_DOMAIN = "dtaa.com"               


_LOGON_CODES   = frozenset({1, 3})
_LOGOFF_CODES  = frozenset({2, 4})

# Notebook: AFTER_HOURS_CODES = {3, 4, 6, 8, 10, 12, 14}
_AFTER_HOURS_CODES = frozenset({3, 4, 6, 8, 10, 12, 14})

# Feature columns used for sequences
_FEATURE_COLS = [
    "event_code", "time_delta", "after_hours",
    "priv", "ident", "leak",
    "vol_anomaly", "speed_anomaly"
]



PRIVILEGE_KEYWORDS = {

    "admin", "root", "sudo", "keylogger",
    "unauthoriz", "privilege", "escalat", "bypass", "exploit",
    "malware", "executable", "registry", "system32",
}
IDENTITY_KEYWORDS = {
    "keylog", "impersonat", "spoof", "phish", "hijack", "stolen",
    "forgery", "fake", "credential", "authentication", "bypass",
}
LEAKAGE_KEYWORDS = {
    "wikileaks", "dropbox", "pastebin", "mediafire", "gdrive",
    "linkedin", "resume", "careers", "indeed", "monster", "glassdoor",
    "competitor", "confidential", "proprietary", "resignation",
    "exfil", "secret", "leak",
}
NON_WORK_EMAIL_KEYWORDS = {
    "job", "resign", "linkedin", "resume", "competitor", "personal",
    "confidential", "secret", "leak", "wikileaks", "dropbox", "pastebin",
}

# Pre-compiled regex for vectorised flag computation
_RE_PRIV  = re.compile(r"\b(" + "|".join(re.escape(k) for k in PRIVILEGE_KEYWORDS)      + r")\b", re.IGNORECASE)
_RE_IDENT = re.compile(r"\b(" + "|".join(re.escape(k) for k in IDENTITY_KEYWORDS)       + r")\b", re.IGNORECASE)
_RE_LEAK  = re.compile(r"\b(" + "|".join(re.escape(k) for k in LEAKAGE_KEYWORDS)        + r")\b", re.IGNORECASE)
_RE_NWRK  = re.compile(r"\b(" + "|".join(re.escape(k) for k in NON_WORK_EMAIL_KEYWORDS) + r")\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# ECOD anomaly models (optional — zero-fills if not found)
# ---------------------------------------------------------------------------

_MODELS_DIR     = os.path.join(os.path.dirname(__file__), "models")
_ecod_vol        = None
_ecod_speed      = None

try:
    _ecod_vol   = joblib.load(os.path.join(_MODELS_DIR, "ecod_vol.pkl"))
    logger.info("ecod_vol.pkl loaded.")
except FileNotFoundError:
    logger.warning("ecod_vol.pkl not found — vol_anomaly will be 0.")

try:
    _ecod_speed = joblib.load(os.path.join(_MODELS_DIR, "ecod_speed.pkl"))
    logger.info("ecod_speed.pkl loaded.")
except FileNotFoundError:
    logger.warning("ecod_speed.pkl not found — speed_anomaly will be 0.")


# ---------------------------------------------------------------------------
# Notebook keyword function (scalar version for live events)
# ---------------------------------------------------------------------------

def _get_keyword_flags(text: str) -> tuple[int, int, int]:
    """Mirrors notebook get_keyword_flags(): substring search, lowercase."""
    if not isinstance(text, str) or not text.strip():
        return 0, 0, 0
    t = text.lower()
    p = int(any(kw in t for kw in PRIVILEGE_KEYWORDS))
    i = int(any(kw in t for kw in IDENTITY_KEYWORDS))
    l = int(any(kw in t for kw in LEAKAGE_KEYWORDS))
    return p, i, l


def _is_working_hours(dt: datetime) -> bool:
    """Notebook: WORK_START=08:00 <= t <= WORK_END=18:00, weekday < 5."""
    t = dt.time()
    from datetime import time as _time
    return dt.weekday() < 5 and _time(8, 0) <= t <= _time(18, 0)


# ---------------------------------------------------------------------------
# Date parsing — robust for messy CSV formats
# ---------------------------------------------------------------------------

def _parse_dates(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace(r"[{}]", "", regex=True)
    cleaned = cleaned.str.replace(r"\s+", " ", regex=True)
    # Fix dot-separated time: 11.09.26 → 11:09:26
    cleaned = cleaned.str.replace(
        r"(\d{1,2})\.(\d{2})(?:\.(\d{2}))?(\s?[AP]M)?$",
        lambda m: f"{m.group(1)}:{m.group(2)}:{m.group(3) or '00'}{m.group(4) or ''}",
        regex=True,
        case=False,
    )
    return pd.to_datetime(cleaned, dayfirst=True, errors="coerce")


def _normalise_user(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def _work_hours_vec(dt_series: pd.Series) -> pd.Series:
    return (
        (dt_series.dt.weekday < 5)
        & (dt_series.dt.hour >= 8)
        & (dt_series.dt.hour <= 18)
    )


def _flag_vec(text_series: pd.Series, pattern: re.Pattern) -> pd.Series:
    return text_series.fillna("").str.contains(pattern, regex=True).astype(np.int8)


# ---------------------------------------------------------------------------
# Per-source processors (batch CSV)
# ---------------------------------------------------------------------------

def _process_logon(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df.columns = df.columns.astype(str).str.replace("\ufeff", "").str.strip().str.lower()
    if "user" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()
    d = df[["user", "date", "activity"]].copy() if "activity" in df.columns else df[["user", "date"]].copy()
    d["date"] = _parse_dates(d["date"])
    d = d[d["date"].notna()].copy()
    d["user"] = _normalise_user(d["user"])
    d = d[d["user"].ne("")].copy()
    if d.empty:
        return pd.DataFrame()
    wh  = _work_hours_vec(d["date"])
    act = d["activity"].astype(str).str.strip() if "activity" in d.columns else pd.Series("", index=d.index)
    is_logon  = act.str.lower() == "logon"
    is_logoff = act.str.lower() == "logoff"
    d["event_code"] = np.where(is_logon,  np.where(wh, 1, 3),
                      np.where(is_logoff, np.where(wh, 2, 4), -1))
    d = d[d["event_code"] != -1].copy()
    d["priv"] = np.int8(0); d["ident"] = np.int8(0); d["leak"] = np.int8(0)
    return d[["user", "date", "event_code", "priv", "ident", "leak"]]


def _process_device(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df.columns = df.columns.astype(str).str.replace("\ufeff", "").str.strip().str.lower()
    if "user" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()
    d = df[["user", "date"] + (["activity"] if "activity" in df.columns else [])].copy()
    d["date"] = _parse_dates(d["date"])
    d = d[d["date"].notna()].copy()
    d["user"] = _normalise_user(d["user"])
    if "activity" in d.columns:
        d = d[d["activity"].astype(str).str.strip().str.lower().isin(["connect", "disconnect"])].copy()
    d = d[d["user"].ne("")].copy()
    if d.empty:
        return pd.DataFrame()
    wh = _work_hours_vec(d["date"])
    d["event_code"] = np.where(wh, 5, 6)
    d["priv"] = np.int8(0); d["ident"] = np.int8(0); d["leak"] = np.int8(0)
    return d[["user", "date", "event_code", "priv", "ident", "leak"]]


def _process_http(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df.columns = df.columns.astype(str).str.replace("\ufeff", "").str.strip().str.lower()
    if "user" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()
    wanted = ["user", "date", "url", "content"]
    d = df[[c for c in wanted if c in df.columns]].copy()
    d["date"] = _parse_dates(d["date"])
    d = d[d["date"].notna()].copy()
    d["user"] = _normalise_user(d["user"])
    d = d[d["user"].ne("")].copy()
    if d.empty:
        return pd.DataFrame()
    url_col     = d["url"].fillna("").astype(str)     if "url"     in d.columns else pd.Series("", index=d.index)
    content_col = d["content"].fillna("").astype(str) if "content" in d.columns else pd.Series("", index=d.index)
    text = url_col + " " + content_col
    wh = _work_hours_vec(d["date"])
    d["event_code"] = np.where(wh, 7, 8)
    d["priv"]  = _flag_vec(text, _RE_PRIV)
    d["ident"] = _flag_vec(text, _RE_IDENT)
    d["leak"]  = _flag_vec(text, _RE_LEAK)
    return d[["user", "date", "event_code", "priv", "ident", "leak"]]


def _process_file(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df.columns = df.columns.astype(str).str.replace("\ufeff", "").str.strip().str.lower()
    if "user" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()
    wanted = ["user", "date", "filename", "content"]
    d = df[[c for c in wanted if c in df.columns]].copy()
    d["date"] = _parse_dates(d["date"])
    d = d[d["date"].notna()].copy()
    d["user"] = _normalise_user(d["user"])
    d = d[d["user"].ne("")].copy()
    if d.empty:
        return pd.DataFrame()
    fn_col      = d["filename"].fillna("").astype(str) if "filename" in d.columns else pd.Series("", index=d.index)
    content_col = d["content"].fillna("").astype(str)  if "content"  in d.columns else pd.Series("", index=d.index)
    text = fn_col + " " + content_col
    wh = _work_hours_vec(d["date"])
    d["event_code"] = np.where(wh, 9, 10)
    d["priv"]  = _flag_vec(text, _RE_PRIV)
    d["ident"] = _flag_vec(text, _RE_IDENT)
    d["leak"]  = _flag_vec(text, _RE_LEAK)
    return d[["user", "date", "event_code", "priv", "ident", "leak"]]


def _process_email(df: pd.DataFrame) -> pd.DataFrame:
    """
    Notebook: to+cc+bcc+content for keyword scanning.
    Email code logic: internal=(to ends with INTERNAL_DOMAIN), non-work=(NON_WORK_KWS in content).
    """
    if df.empty:
        return pd.DataFrame()
    df.columns = df.columns.astype(str).str.replace("\ufeff", "").str.strip().str.lower()
    if "user" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()
    wanted = ["user", "date", "to", "cc", "bcc", "content"]
    d = df[[c for c in wanted if c in df.columns]].copy()
    d["date"] = _parse_dates(d["date"])
    d = d[d["date"].notna()].copy()
    d["user"] = _normalise_user(d["user"])
    d = d[d["user"].ne("")].copy()
    if d.empty:
        return pd.DataFrame()
    to_col      = d["to"].fillna("").astype(str)      if "to"      in d.columns else pd.Series("", index=d.index)
    cc_col      = d["cc"].fillna("").astype(str)      if "cc"      in d.columns else pd.Series("", index=d.index)
    bcc_col     = d["bcc"].fillna("").astype(str)     if "bcc"     in d.columns else pd.Series("", index=d.index)
    content_col = d["content"].fillna("").astype(str) if "content" in d.columns else pd.Series("", index=d.index)
    text = to_col + " " + cc_col + " " + bcc_col + " " + content_col
    to_internal = to_col.str.lower().str.contains(INTERNAL_DOMAIN.lower(), regex=False)
    has_nonwork = content_col.str.contains(_RE_NWRK)
    d["event_code"] = np.select(
        [to_internal & ~has_nonwork, to_internal & has_nonwork, ~to_internal & ~has_nonwork],
        [11, 12, 13],
        default=14,
    )
    d["priv"]  = _flag_vec(text, _RE_PRIV)
    d["ident"] = _flag_vec(text, _RE_IDENT)
    d["leak"]  = _flag_vec(text, _RE_LEAK)
    return d[["user", "date", "event_code", "priv", "ident", "leak"]]


# ---------------------------------------------------------------------------
# Master event builder
# ---------------------------------------------------------------------------

def _build_master_events_df(logon_df, device_df, file_df, http_df, email_df) -> pd.DataFrame:
    parts = []
    for name, df, fn in [
        ("logon",  logon_df,  _process_logon),
        ("device", device_df, _process_device),
        ("http",   http_df,   _process_http),
        ("file",   file_df,   _process_file),
        ("email",  email_df,  _process_email),
    ]:
        try:
            r = fn(df)
            if not r.empty:
                parts.append(r)
                logger.info("[%s] %d events, %d users", name, len(r), r["user"].nunique())
            else:
                logger.warning("[%s] 0 events after parsing — check column names / date format", name)
        except Exception as exc:
            logger.exception("[%s] processing failed: %s", name, exc)

    if not parts:
        raise ValueError("All sources produced 0 events. Check date format and column names.")

    all_events = pd.concat(parts, ignore_index=True)
    all_events.sort_values(["user", "date"], kind="mergesort", inplace=True)
    all_events.reset_index(drop=True, inplace=True)

    # 1. after_hours flag
    all_events["after_hours"] = all_events["event_code"].isin(list(_AFTER_HOURS_CODES)).astype(np.int8)

    # 2. time_delta (capped at 86400, scaled to [0,1])
    deltas = all_events.groupby("user")["date"].diff().dt.total_seconds().fillna(0)
    all_events["time_delta"] = (deltas.clip(upper=86400) / 86400.0).astype(np.float32)

    # 3. vol_anomaly (calculated on true daily volume)
    all_events["day"] = all_events["date"].dt.date
    if _ecod_vol is not None:
        try:
            daily_vol = all_events.groupby(["user", "day"]).size().reset_index(name="daily_volume")
            daily_vol["vol_anomaly"] = _ecod_vol.predict(daily_vol[["daily_volume"]].values).astype(np.int8)
            all_events = all_events.merge(daily_vol[["user", "day", "vol_anomaly"]], on=["user", "day"], how="left")
            all_events["vol_anomaly"] = all_events["vol_anomaly"].fillna(0).astype(np.int8)
        except Exception as exc:
            logger.exception("Failed to compute vol_anomaly: %s", exc)
            all_events["vol_anomaly"] = np.int8(0)
    else:
        all_events["vol_anomaly"] = np.int8(0)

    # 4. speed_anomaly (calculated on time_delta directly)
    if _ecod_speed is not None:
        try:
            all_events["speed_anomaly"] = _ecod_speed.predict(all_events[["time_delta"]].values).astype(np.int8)
        except Exception as exc:
            logger.exception("Failed to compute speed_anomaly: %s", exc)
            all_events["speed_anomaly"] = np.int8(0)
    else:
        all_events["speed_anomaly"] = np.int8(0)

    logger.info("Total events: %d | unique users: %d", len(all_events), all_events["user"].nunique())
    return all_events


# ---------------------------------------------------------------------------
# Sequence Padding logic
# ---------------------------------------------------------------------------

def _pad(sequences: list[list[float]]) -> np.ndarray:
    """Pad sequences using Keras pad_sequences to match training exactly."""
    return pad_sequences(
        sequences, maxlen=MAX_LEN, padding='post', truncating='post',
        dtype='float32', value=0.0
    )


# ---------------------------------------------------------------------------
# Public builders (batch CSV)
# ---------------------------------------------------------------------------

def build_user_sequences(logon_df, device_df, file_df, http_df, email_df) -> dict[str, np.ndarray]:
    """PRIVILEGE ABUSE — one (MAX_LEN, 8) array per user (full history)."""
    all_events = _build_master_events_df(logon_df, device_df, file_df, http_df, email_df)
    out: dict[str, np.ndarray] = {}
    for user, grp in all_events.groupby("user", sort=False):
        seq = grp[_FEATURE_COLS].values.tolist()
        out[str(user)] = _pad([seq])[0]
    logger.info("[privilege_abuse] %d users", len(out))
    return out


def build_daily_sequences(logon_df, device_df, file_df, http_df, email_df) -> dict[str, list[np.ndarray]]:
    """DATA LEAKAGE — one (MAX_LEN, 8) array per user × calendar-day."""
    all_events = _build_master_events_df(logon_df, device_df, file_df, http_df, email_df)
    out: dict[str, list[np.ndarray]] = {}
    total = 0
    for (user, day), grp in all_events.groupby(["user", "day"], sort=False):
        if len(grp) < 2:
            continue
        seq = grp[_FEATURE_COLS].values.tolist()
        out.setdefault(str(user), []).append(_pad([seq])[0])
        total += 1
    logger.info("[data_leakage] %d users | %d user-day sequences", len(out), total)
    return out


def build_session_sequences(logon_df, device_df, file_df, http_df, email_df) -> dict[str, list[np.ndarray]]:
    """
    IDENTITY THEFT — one (MAX_LEN, 8) array per Logon→Logoff session.
    Matches notebook session rules: MIN_SESSION_LEN=2.
    """
    all_events = _build_master_events_df(logon_df, device_df, file_df, http_df, email_df)
    out: dict[str, list[np.ndarray]] = {}
    total = 0
    for user, grp in all_events.groupby("user", sort=False):
        grp = grp.reset_index(drop=True)
        codes = grp["event_code"].values
        sessions = []
        start = None
        for i, code in enumerate(codes):
            if code in _LOGON_CODES:
                if start is not None and (i - start) >= 2:
                    sessions.append(grp.iloc[start:i][_FEATURE_COLS].values.tolist())
                start = i
            elif code in _LOGOFF_CODES:
                if start is not None:
                    end = i + 1
                    if (end - start) >= 2:
                        sessions.append(grp.iloc[start:end][_FEATURE_COLS].values.tolist())
                    start = None
        if start is not None and (len(grp) - start) >= 2:
            sessions.append(grp.iloc[start:][_FEATURE_COLS].values.tolist())
        
        if sessions:
            padded = _pad(sessions)
            out[str(user)] = [padded[i] for i in range(len(padded))]
            total += len(sessions)
    logger.info("[identity_theft] %d users | %d sessions", len(out), total)
    return out


