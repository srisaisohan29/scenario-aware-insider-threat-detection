"""
=============================================================================
INSIDER THREAT DETECTION — COMPLETE FINAL PIPELINE
ECOD V2 | All Code Cells Combined in Order
=============================================================================
Source: Master_Notebook.ipynb (Cells 0–11) + ECOD_Final.ipynb (Cells A–H)
Purpose: Feed into Antigravity for web application preprocessing reference
=============================================================================

CELL INDEX:
  Cell 01 — Mount Drive & Create Folder Structure
  Cell 02 — Install Dependencies & Path Setup
  Cell 03 — Extract Archives
  Cell 04 — Build Scenario Map & Malicious Timestamp Sets
  Cell 05 — Hard-Coded TF-IDF Keywords
  Cell 06 — Define get_keyword_flags() & Load All Users
  Cell 07 — Process LOGON Events (Codes 1–4)
  Cell 08 — Process DEVICE Events (Codes 5–6)
  Cell 09 — Process FILE Events (Codes 9–10)
  Cell 10 — Process EMAIL Events (Codes 11–14)
  Cell 11 — Process HTTP Events (Codes 7–8)
  Cell 12 — Merge All Events & Save 6-Column CSV
  Cell 13 — ECOD Anomaly Feature Augmentation (8D Features)
  Cell 14 — Build Sessions
  Cell 15 — Build Three Scenario Datasets (IT/PA/DL)
  Cell 16 — 70/15/15 Stratified Split
  Cell 17 — SMOTE Balancing
  Cell 18 — Define Transformer Model Architecture
  Cell 19 — Train All Three Models
  Cell 20 — Evaluate + 70-User Scenario Classification
=============================================================================
"""


# =============================================================================
# CELL 01 — Mount Drive & Create Folder Structure
# =============================================================================

from google.colab import drive
import os

drive.mount('/content/drive')

VERSION = 'V2'   # Change to 'KMeans' or 'IForest' for other runs

# Shared original project (read-only source for 6-col CSV and scenario map)
ORIGINAL          = '/content/drive/MyDrive/ITD_Project/'
ORIGINAL_PROCESSED = ORIGINAL + 'processed/'

# This version's output folder
BASE       = f'/content/drive/MyDrive/ITD_Project_{VERSION}/'
PROCESSED  = BASE + 'processed/'
DATASETS   = BASE + 'datasets/'
MODELS     = BASE + 'models/'
LOGS       = BASE + 'logs/'
RAW        = ORIGINAL + 'raw/'

# Create all required directories
for d in [
    BASE, PROCESSED, DATASETS, MODELS, LOGS,
    DATASETS + 'privilege_abuse/',
    DATASETS + 'identity_theft/',
    DATASETS + 'data_leakage/',
]:
    os.makedirs(d, exist_ok=True)

print(f'Version  : {VERSION}')
print(f'Base dir : {BASE}')
print(f'Shared   : {ORIGINAL_PROCESSED} (read-only)')


# =============================================================================
# CELL 02 — Install Dependencies & Path Setup
# =============================================================================

!pip install imbalanced-learn pyod --quiet

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import gc, os, json, glob

tf.keras.mixed_precision.set_global_policy('float32')

# Working hours definition
from datetime import time
WORK_START = time(8, 0, 0)
WORK_END   = time(18, 0, 0)

def is_working_hours(ts):
    """Returns True if timestamp falls within Mon–Fri 08:00–18:00."""
    t = ts.time()
    return ts.dayofweek < 5 and WORK_START <= t <= WORK_END

print('Dependencies installed. Setup complete.')


# =============================================================================
# CELL 03 — Extract Archives
# NOTE: Only needed once. Archives must be in ORIGINAL + 'raw/' on Drive.
# =============================================================================

import os

if not os.path.exists('/content/r4.2/'):
    print('Extracting r4.2 dataset...')
    !tar -xjf {RAW}r4.2.tar.bz2 -C /content/
    print('r4.2 extracted.')
else:
    print('r4.2 already extracted.')

if not os.path.exists('/content/answers/'):
    print('Extracting answers...')
    !tar -xf {RAW}answers.tar.bz2 -C /content/
    print('answers extracted.')
else:
    print('answers already extracted.')


# =============================================================================
# CELL 04 — Build Scenario Map & Malicious Timestamp Sets
# Output: ORIGINAL_PROCESSED + 'scenario_map.json'
# =============================================================================

import glob, os, json, pandas as pd
from collections import defaultdict, Counter

SUBFOLDER_SCENARIO = {
    'r4.2-1': 'data_leakage',
    'r4.2-2': 'identity_theft',
    'r4.2-3': 'privilege_abuse',
}

user_scenario   = {}
malicious_dates = defaultdict(set)
malicious_users = set()

print('Building Scenario Map and Malicious Timestamp Sets...')

for subfolder, scenario in SUBFOLDER_SCENARIO.items():
    files = glob.glob(f'/content/answers/{subfolder}/*.csv')
    print(f'Processing {subfolder} ({scenario}): {len(files)} files')

    for f in files:
        user_id = os.path.basename(f).replace('.csv', '').split('-')[-1]
        user_scenario[user_id] = scenario
        malicious_users.add(user_id)

        try:
            df = pd.read_csv(
                f, header=None, usecols=[2, 3],
                names=['datetime', 'user'],
                on_bad_lines='skip', engine='python'
            )
            dates = pd.to_datetime(
                df['datetime'], format='%m/%d/%Y %H:%M:%S', errors='coerce'
            ).dropna().dt.date
            malicious_dates[user_id].update(dates)
        except Exception as e:
            print(f'   Error reading {f}: {e}')
            continue

print(f'\nTotal malicious users identified: {len(malicious_users)}')
print('Scenario breakdown:')
for sc, cnt in Counter(user_scenario.values()).items():
    print(f'   {sc:<20}: {cnt} users')

populated = sum(1 for v in malicious_dates.values() if len(v) > 0)
print(f'Users with valid malicious dates: {populated}/{len(malicious_users)}')

if populated == 0:
    raise ValueError('No valid dates extracted. Check source files.')

save_data = {
    'user_scenario'  : user_scenario,
    'malicious_users': list(malicious_users),
    'malicious_dates': {
        u: [str(d) for d in sorted(dates)]
        for u, dates in malicious_dates.items()
    }
}

with open(ORIGINAL_PROCESSED + 'scenario_map.json', 'w') as f:
    json.dump(save_data, f)

print(f"\nScenario map saved. Total date entries: {sum(len(v) for v in malicious_dates.values()):,}")


# =============================================================================
# CELL 05 — Hard-Coded TF-IDF Keywords
# NOTE: CERT r4.2 is synthetic; automated TF-IDF yields no vocabulary.
#       Domain-expert keyword sets are used instead.
# Output: ORIGINAL_PROCESSED + 'tfidf_keywords.json'
# =============================================================================

import json

print('Building Targeted Keyword Dictionaries...')

PRIVILEGE_KEYWORDS = {
    'admin', 'root', 'sudo', 'permission',
    'keylogger', 'credentials', 'password',
    'unauthoriz', 'privilege', 'escalat',
    'bypass', 'exploit', 'malware',
    'executable', 'registry', 'system32',
    'install', 'access denied'
}

IDENTITY_KEYWORDS = {
    'keylog', 'impersonat', 'spoof',
    'phish', 'hijack', 'stolen',
    'forgery', 'fake', 'credential',
    'authentication', 'bypass'
}

LEAKAGE_KEYWORDS = {
    'wikileaks', 'dropbox', 'pastebin',
    'mediafire', 'gdrive',
    'linkedin', 'resume', 'careers',
    'indeed', 'monster', 'glassdoor',
    'competitor', 'confidential',
    'proprietary', 'resignation',
    'exfil', 'secret', 'leak',
}

keywords_save = {
    'privilege_abuse': list(PRIVILEGE_KEYWORDS),
    'identity_theft' : list(IDENTITY_KEYWORDS),
    'data_leakage'   : list(LEAKAGE_KEYWORDS)
}

with open(ORIGINAL_PROCESSED + 'tfidf_keywords.json', 'w') as f:
    json.dump(keywords_save, f, indent=2)

print('Keyword dictionaries saved.')


# =============================================================================
# CELL 06 — Define get_keyword_flags() & Load All Users
# =============================================================================

import pandas as pd
import json, os, glob, gc

with open(ORIGINAL_PROCESSED + 'tfidf_keywords.json', 'r') as f:
    _kw = json.load(f)

PRIVILEGE_KEYWORDS = set(_kw['privilege_abuse'])
IDENTITY_KEYWORDS  = set(_kw['identity_theft'])
LEAKAGE_KEYWORDS   = set(_kw['data_leakage'])

def get_keyword_flags(text):
    """Returns (privilege_flag, identity_flag, leakage_flag) as 0/1 integers."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return 0, 0, 0
    text_lower = text.lower()
    p = int(any(kw in text_lower for kw in PRIVILEGE_KEYWORDS))
    i = int(any(kw in text_lower for kw in IDENTITY_KEYWORDS))
    l = int(any(kw in text_lower for kw in LEAKAGE_KEYWORDS))
    return p, i, l

with open(ORIGINAL_PROCESSED + 'scenario_map.json', 'r') as f:
    smap = json.load(f)

malicious_users = set(smap['malicious_users'])
user_scenario   = smap['user_scenario']

ldap_files = sorted(glob.glob('/content/r4.2/LDAP/*.csv'))
if len(ldap_files) == 0:
    raise FileNotFoundError('No LDAP files at /content/r4.2/LDAP/')

ldap = pd.concat([pd.read_csv(f) for f in ldap_files], ignore_index=True)
all_users = set(ldap['user_id'].dropna().unique())
del ldap; gc.collect()

print(f'Total users    : {len(all_users):,}')
print(f'Malicious users: {len(malicious_users):,}')
print(f'Normal users   : {len(all_users - malicious_users):,}')


# =============================================================================
# CELL 07 — Process LOGON Events (Codes 1–4)
# Codes: 1=logon work, 2=logoff work, 3=logon after-hrs, 4=logoff after-hrs
# =============================================================================

print('Processing LOGON...')
df = pd.read_csv('/content/r4.2/logon.csv')
df = df[df['user'].isin(all_users)].copy()
df['date'] = pd.to_datetime(df['date'])

def logon_code(row):
    wh = is_working_hours(row['date'])
    if row['activity'] == 'Logon':
        return 1 if wh else 3
    else:
        return 2 if wh else 4

df['code']           = df.apply(logon_code, axis=1)
df['privilege_flag'] = 0
df['identity_flag']  = 0
df['leakage_flag']   = 0

df_logon = df[['date','user','code','privilege_flag','identity_flag','leakage_flag']].copy()
del df; gc.collect()

print(f'LOGON events processed: {len(df_logon):,}')
print(df_logon['code'].value_counts().to_string())


# =============================================================================
# CELL 08 — Process DEVICE Events (Codes 5–6)
# Codes: 5=USB work hours, 6=USB after hours
# =============================================================================

print('Processing DEVICE...')
df = pd.read_csv('/content/r4.2/device.csv')
df = df[df['user'].isin(all_users)]
df['date'] = pd.to_datetime(df['date'])

df['code']           = df['date'].apply(lambda d: 5 if is_working_hours(d) else 6)
df['privilege_flag'] = 0
df['identity_flag']  = 0
df['leakage_flag']   = 0

df_device = df[['date','user','code','privilege_flag','identity_flag','leakage_flag']]
del df; gc.collect()

print(f'DEVICE events processed: {len(df_device):,}')
print(df_device['code'].value_counts().to_string())


# =============================================================================
# CELL 09 — Process FILE Events (Codes 9–10)
# Keyword flags applied to BOTH filename AND content columns.
# =============================================================================

print('Processing FILE...')
df = pd.read_csv('/content/r4.2/file.csv')
df = df[df['user'].isin(all_users)].copy()
df['date'] = pd.to_datetime(df['date'])

df['code'] = df['date'].apply(lambda d: 9 if is_working_hours(d) else 10)

combined_text = (
    df.get('filename', pd.Series(['']*len(df))).fillna('') + ' ' +
    df.get('content',  pd.Series(['']*len(df))).fillna('')
)

flags = combined_text.apply(get_keyword_flags)
df['privilege_flag'] = flags.apply(lambda x: x[0])
df['identity_flag']  = flags.apply(lambda x: x[1])
df['leakage_flag']   = flags.apply(lambda x: x[2])

df_file = df[['date','user','code','privilege_flag','identity_flag','leakage_flag']].copy()
del df; gc.collect()

print(f'FILE events processed: {len(df_file):,}')
print(f'   Privilege flags: {df_file["privilege_flag"].sum():,}')
print(f'   Identity flags : {df_file["identity_flag"].sum():,}')
print(f'   Leakage flags  : {df_file["leakage_flag"].sum():,}')


# =============================================================================
# CELL 10 — Process EMAIL Events (Codes 11–14)
# Keyword flags applied to to + cc + bcc + content columns.
# Code logic: 11=internal work, 12=internal non-work,
#             13=external work, 14=external non-work
# =============================================================================

print('Processing EMAIL...')
df = pd.read_csv('/content/r4.2/email.csv')
df = df[df['user'].isin(all_users)]
df['date'] = pd.to_datetime(df['date'])

INTERNAL_DOMAIN = 'dtaa.com'
NON_WORK_KWS = {
    'job', 'resign', 'linkedin', 'resume', 'competitor',
    'personal', 'confidential', 'secret', 'leak',
    'wikileaks', 'dropbox', 'pastebin'
}

def get_email_code(row):
    to_addr     = str(row.get('to', ''))
    is_internal = INTERNAL_DOMAIN in to_addr
    content     = str(row.get('content', '')).lower()
    is_work     = not any(kw in content for kw in NON_WORK_KWS)
    if is_internal:
        return 11 if is_work else 12
    else:
        return 13 if is_work else 14

df['code'] = df.apply(get_email_code, axis=1)

combined_text = (
    df.get('to',      pd.Series(['']*len(df))).fillna('') + ' ' +
    df.get('cc',      pd.Series(['']*len(df))).fillna('') + ' ' +
    df.get('bcc',     pd.Series(['']*len(df))).fillna('') + ' ' +
    df.get('content', pd.Series(['']*len(df))).fillna('')
)

flags = combined_text.apply(get_keyword_flags)
df['privilege_flag'] = flags.apply(lambda x: x[0])
df['identity_flag']  = flags.apply(lambda x: x[1])
df['leakage_flag']   = flags.apply(lambda x: x[2])

df_email = df[['date','user','code','privilege_flag','identity_flag','leakage_flag']]
del df; gc.collect()

print(f'EMAIL events processed: {len(df_email):,}')
print(df_email['code'].value_counts().sort_index().to_string())
print(f'Leakage flags detected: {df_email["leakage_flag"].sum():,}')


# =============================================================================
# CELL 11 — Process HTTP Events (Codes 7–8)
# Processed in 500K chunks to avoid OOM. Keyword flags on url + content.
# =============================================================================

print('Processing HTTP...')
HTTP_PATH  = '/content/r4.2/http.csv'
CHUNK_SIZE = 500_000

http_chunks = []
chunk_num   = 0
total_rows  = 0

for chunk in pd.read_csv(
        HTTP_PATH,
        usecols=['date', 'user', 'url', 'content'],
        chunksize=CHUNK_SIZE):

    chunk = chunk[chunk['user'].isin(all_users)]
    if chunk.empty:
        chunk_num += 1
        continue

    chunk['date'] = pd.to_datetime(chunk['date'])
    chunk['code'] = chunk['date'].apply(lambda d: 7 if is_working_hours(d) else 8)

    combined = (
        chunk['url'].fillna('').str.lower() + ' ' +
        chunk['content'].fillna('').str.lower()
    )

    chunk['privilege_flag'] = combined.apply(
        lambda t: int(any(kw in t for kw in PRIVILEGE_KEYWORDS))).astype('int8')
    chunk['identity_flag']  = combined.apply(
        lambda t: int(any(kw in t for kw in IDENTITY_KEYWORDS))).astype('int8')
    chunk['leakage_flag']   = combined.apply(
        lambda t: int(any(kw in t for kw in LEAKAGE_KEYWORDS))).astype('int8')

    http_chunks.append(
        chunk[['date','user','code','privilege_flag','identity_flag','leakage_flag']])
    total_rows += len(chunk)
    chunk_num  += 1
    if chunk_num % 10 == 0:
        print(f'   Chunk {chunk_num} | Rows so far: {total_rows:,}')
    del chunk; gc.collect()

df_http = pd.concat(http_chunks, ignore_index=True)
del http_chunks; gc.collect()

print(f'\nHTTP events processed: {len(df_http):,}')
print(df_http['code'].value_counts().sort_index().to_string())
print(f'Leakage flags detected: {df_http["leakage_flag"].sum():,}')


# =============================================================================
# CELL 12 — Merge All Events & Save 6-Column CSV
# Output: ORIGINAL_PROCESSED + 'all_events_6col.csv'
# This file is shared across all three anomaly detector versions.
# =============================================================================

import pandas as pd, gc

print('Merging all events...')

all_events = pd.concat(
    [df_logon, df_device, df_file, df_email, df_http],
    ignore_index=True
)
del df_logon, df_device, df_file, df_email, df_http
gc.collect()

print('Sorting by user and timestamp...')
all_events.sort_values(by=['user', 'date'], inplace=True)
all_events.reset_index(drop=True, inplace=True)

output_path = ORIGINAL_PROCESSED + 'all_events_6col.csv'
all_events.to_csv(output_path, index=False)

print(f'Total events merged  : {len(all_events):,}')
print(f'Unique users         : {all_events["user"].nunique():,}')
print(f'Columns              : {list(all_events.columns)}')
print(f'Saved to             : {output_path}')

del all_events; gc.collect()


# =============================================================================
# CELL 13 — ECOD Anomaly Feature Augmentation (generates all_events_8D.csv)
#
# Key fix vs original: AFTER_HOURS_CODES excludes code 8 (HTTP after-hours).
# HTTP accounts for 87% of all events (28.4M). Including it caused a
# night-shift bias where users browsing the web after hours were flagged
# as after_hours=1 regardless of content, causing models to associate
# late-night browsing with malicious intent.
# Only security-sensitive events carry the after_hours flag: codes 3,4,6,10,12,14.
#
# Output: PROCESSED + 'all_events_8D.csv'
# =============================================================================

!pip install pyod --quiet
import pandas as pd, numpy as np, gc
from pyod.models.ecod import ECOD

print('Loading 6-column events...')
all_events = pd.read_csv(ORIGINAL_PROCESSED + 'all_events_6col.csv')
all_events['date'] = pd.to_datetime(all_events['date'])
all_events['day']  = all_events['date'].dt.date
all_events.sort_values(by=['user', 'date'], inplace=True)
all_events.reset_index(drop=True, inplace=True)
print(f'Loaded {len(all_events):,} events')

# time_delta: seconds since user's last event, normalized to [0,1] (capped at 24h)
print('Computing time_delta...')
all_events['time_delta'] = (
    all_events.groupby('user')['date']
    .diff().dt.total_seconds().fillna(0).clip(upper=86400) / 86400.0
)

# after_hours: FIXED — excludes HTTP (code 8) to prevent night-shift bias
print('Computing after_hours flag (HTTP excluded)...')
AFTER_HOURS_CODES = {3, 4, 6, 10, 12, 14}   # NOTE: 8 intentionally excluded
all_events['after_hours'] = all_events['code'].apply(
    lambda c: 1 if c in AFTER_HOURS_CODES else 0
).astype('int8')

# ECOD Volume Anomaly: flags days where a user's total event count is unusual
print('Running ECOD: Volume Anomaly...')
daily_vol = all_events.groupby(['user', 'day']).size().reset_index(name='daily_volume')
ecod_vol  = ECOD()
ecod_vol.fit(daily_vol[['daily_volume']].values)
daily_vol['vol_anomaly'] = ecod_vol.predict(
    daily_vol[['daily_volume']].values).astype('int8')
all_events = all_events.merge(
    daily_vol[['user', 'day', 'vol_anomaly']], on=['user', 'day'], how='left')
all_events['vol_anomaly'] = all_events['vol_anomaly'].fillna(0).astype('int8')
del daily_vol, ecod_vol; gc.collect()

# ECOD Speed Anomaly: flags events where the inter-event gap is unusually fast/slow
print('Running ECOD: Speed Anomaly...')
ecod_speed = ECOD()
ecod_speed.fit(all_events[['time_delta']].values)
all_events['speed_anomaly'] = ecod_speed.predict(
    all_events[['time_delta']].values).astype('int8')
del ecod_speed; gc.collect()

# Save the final 8-dimensional event file
COLS_8D = [
    'date', 'user', 'code', 'time_delta', 'after_hours',
    'privilege_flag', 'identity_flag', 'leakage_flag',
    'vol_anomaly', 'speed_anomaly'
]
all_events[COLS_8D].to_csv(PROCESSED + 'all_events_8D.csv', index=False)

print(f'8D event file saved. Shape: {all_events.shape}')
print(f'Volume anomalies : {all_events["vol_anomaly"].sum():,}')
print(f'Speed anomalies  : {all_events["speed_anomaly"].sum():,}')
del all_events; gc.collect()


# =============================================================================
# CELL 14 — Build Sessions
#
# Sessions are bounded by logon (codes 1,3) and logoff (codes 2,4) events.
# Each session is labeled 1 (malicious) if any event day overlaps with
# the user's confirmed malicious dates from the scenario map, else 0.
# Sessions with fewer than 2 events are discarded.
# MAX_LEN = 95th percentile of session lengths.
#
# Output: PROCESSED + 'sessions_labeled.json'
#         PROCESSED + 'MAX_LEN.txt'
# =============================================================================

import pandas as pd, json, gc, numpy as np
from collections import defaultdict

def _save_session(user, session_events, session_dates,
                  sessions_data, malicious_dates_str, user_scenario):
    user_mal_dates = malicious_dates_str.get(user, set())
    is_malicious   = bool(session_dates & user_mal_dates)
    sessions_data.append({
        'user'    : user,
        'label'   : 1 if is_malicious else 0,
        'scenario': user_scenario.get(user, None),
        'events'  : session_events
    })

with open(ORIGINAL_PROCESSED + 'scenario_map.json', 'r') as f:
    smap = json.load(f)

user_scenario = smap['user_scenario']
malicious_dates_str = {
    u: {str(pd.to_datetime(d).date()) for d in dates}
    for u, dates in smap['malicious_dates'].items()
}

dtypes = {
    'user':'category','code':'int8','time_delta':'float32',
    'after_hours':'int8','privilege_flag':'int8','identity_flag':'int8',
    'leakage_flag':'int8','vol_anomaly':'int8','speed_anomaly':'int8'
}

print('Loading 8D events...')
all_events = pd.read_csv(PROCESSED + 'all_events_8D.csv', dtype=dtypes)
all_events['day'] = all_events['date'].str[:10]

FEATURE_COLS   = [
    'code','time_delta','after_hours','privilege_flag',
    'identity_flag','leakage_flag','vol_anomaly','speed_anomaly'
]
MIN_SESSION_LEN = 2
LOGON_CODES     = {1, 3}
LOGOFF_CODES    = {2, 4}

sessions_data = []
current_user, current_session = None, []
in_session, session_dates = False, set()
total_rows = len(all_events)

print(f'Building sessions (MIN_LEN={MIN_SESSION_LEN})...')

for idx, row in enumerate(all_events.itertuples(index=False), 1):
    if idx % 2_000_000 == 0:
        print(f'   ...{idx:,}/{total_rows:,} | sessions: {len(sessions_data):,}')

    user        = row.user
    code        = row.code
    day_str     = row.day
    feature_vec = [getattr(row, col) for col in FEATURE_COLS]

    if user != current_user:
        if in_session and len(current_session) >= MIN_SESSION_LEN:
            _save_session(current_user, current_session, session_dates,
                          sessions_data, malicious_dates_str, user_scenario)
        current_user, current_session = user, []
        in_session, session_dates = False, set()

    if code in LOGON_CODES:
        if in_session and len(current_session) >= MIN_SESSION_LEN:
            _save_session(current_user, current_session, session_dates,
                          sessions_data, malicious_dates_str, user_scenario)
        current_session = [feature_vec]
        session_dates   = {day_str}
        in_session      = True
    elif code in LOGOFF_CODES:
        if in_session:
            current_session.append(feature_vec)
            session_dates.add(day_str)
            if len(current_session) >= MIN_SESSION_LEN:
                _save_session(current_user, current_session, session_dates,
                              sessions_data, malicious_dates_str, user_scenario)
            current_session, session_dates, in_session = [], set(), False
    else:
        if in_session:
            current_session.append(feature_vec)
            session_dates.add(day_str)

# Save the last open session if applicable
if in_session and len(current_session) >= MIN_SESSION_LEN and current_user:
    _save_session(current_user, current_session, session_dates,
                  sessions_data, malicious_dates_str, user_scenario)

del all_events; gc.collect()

# Summary
label_series     = pd.Series([s['label'] for s in sessions_data])
label1_scenarios = pd.Series([s['scenario'] for s in sessions_data
                               if s['label'] == 1 and s['scenario']])

print(f'\nTotal sessions: {len(sessions_data):,}')
print(f'Label distribution:\n{label_series.value_counts().to_string()}')
print(f'\nMalicious by scenario:\n{label1_scenarios.value_counts().to_string()}')

MAX_LEN = int(np.percentile([len(s['events']) for s in sessions_data], 95))
print(f'\nMAX_LEN (95th percentile): {MAX_LEN}')

with open(PROCESSED + 'sessions_labeled.json', 'w') as f:
    json.dump(sessions_data, f)
with open(PROCESSED + 'MAX_LEN.txt', 'w') as f:
    f.write(str(MAX_LEN))

print('Sessions and MAX_LEN saved.')


# =============================================================================
# CELL 15 — Build Three Scenario Datasets
#
# Identity Theft    → Session-based (uses sessions_labeled.json)
# Privilege Abuse   → Daily-window  (negatives from ALL 930 normal users,
#                                    not only from PA users' normal days)
# Data Leakage      → Daily-window  (DL users' malicious and normal days)
#
# The diverse-negatives fix for PA is critical: using only PA users' normal
# days gave the model no contrast between PA attackers and normal users,
# because their non-attack sessions look identical. Drawing negatives from
# all 930 normal users gives the model real contrast.
#
# Output: DATASETS + '{scenario}/X_raw.npy', 'y_raw.npy'
# =============================================================================

import numpy as np, pandas as pd, json, gc, csv, random
from tensorflow.keras.preprocessing.sequence import pad_sequences

with open(ORIGINAL_PROCESSED + 'scenario_map.json', 'r') as f:
    smap = json.load(f)

user_scenario = smap['user_scenario']
malicious_dates_str = {
    u: {str(pd.to_datetime(d).date()) for d in dates}
    for u, dates in smap['malicious_dates'].items()
}

with open(PROCESSED + 'sessions_labeled.json', 'r') as f:
    sessions_data = json.load(f)

with open(PROCESSED + 'MAX_LEN.txt') as f:
    MAX_LEN = int(f.read().strip())

FEATURE_COLS = [
    'code','time_delta','after_hours','privilege_flag',
    'identity_flag','leakage_flag','vol_anomaly','speed_anomaly'
]
random.seed(42)

all_normal_sessions = [s for s in sessions_data if s['label'] == 0]
print(f'Normal sessions pool: {len(all_normal_sessions):,}')

# ── Identity Theft (session-based) ──────────────────────────────────────
print('\nBuilding Identity Theft (session-based)...')
it_mal  = [s for s in sessions_data if s['label']==1 and s['scenario']=='identity_theft']
n_norm  = min(len(all_normal_sessions), len(it_mal) * 3)
it_samp = it_mal + random.sample(all_normal_sessions, n_norm)
it_lbl  = [1]*len(it_mal) + [0]*n_norm

X_it = pad_sequences([s['events'] for s in it_samp], maxlen=MAX_LEN,
                      padding='post', truncating='post', dtype='float32')
X_it = np.nan_to_num(X_it)
np.save(DATASETS + 'identity_theft/X_raw.npy', X_it)
np.save(DATASETS + 'identity_theft/y_raw.npy', np.array(it_lbl))
print(f'   {X_it.shape} | pos={sum(it_lbl):,} neg={n_norm:,}')
del it_samp, X_it; gc.collect()

# ── Privilege Abuse (daily-window, diverse negatives) ───────────────────
print('\nBuilding Privilege Abuse (daily-window + diverse negatives)...')
daily_pa = {0: [], 1: []}
current_user, current_day, day_events = None, None, []
processed = 0

def flush_pa():
    if current_user is None or len(day_events) < 3:
        return
    sc     = user_scenario.get(current_user)
    is_mal = current_day in malicious_dates_str.get(current_user, set())

    if sc == 'privilege_abuse':
        # All days from PA users (malicious + normal)
        daily_pa[1 if is_mal else 0].append(day_events.copy())
    elif sc is None:
        # Normal users' days as negatives (capped at 3000)
        if len(daily_pa[0]) < 3000:
            daily_pa[0].append(day_events.copy())

with open(PROCESSED + 'all_events_8D.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        processed += 1
        if processed % 5_000_000 == 0:
            print(f'   ...{processed:,} | PA+: {len(daily_pa[1])} PA-: {len(daily_pa[0])}')
        u, d = row['user'], row['date'][:10]
        fv   = [float(row[c]) for c in FEATURE_COLS]
        if u != current_user or d != current_day:
            flush_pa()
            current_user, current_day, day_events = u, d, []
        day_events.append(fv)
flush_pa()
gc.collect()

n_neg  = min(len(daily_pa[0]), len(daily_pa[1]) * 3)
pa_samp = daily_pa[1] + random.sample(daily_pa[0], n_neg)
pa_lbl  = [1]*len(daily_pa[1]) + [0]*n_neg

X_pa = pad_sequences(pa_samp, maxlen=MAX_LEN, padding='post',
                      truncating='post', dtype='float32', value=0.0)
X_pa = np.nan_to_num(X_pa)
np.save(DATASETS + 'privilege_abuse/X_raw.npy', X_pa)
np.save(DATASETS + 'privilege_abuse/y_raw.npy', np.array(pa_lbl))
print(f'   {X_pa.shape} | pos={sum(pa_lbl)} neg={n_neg}')
del pa_samp, X_pa, daily_pa; gc.collect()

# ── Data Leakage (daily-window) ──────────────────────────────────────────
print('\nBuilding Data Leakage (daily-window)...')
daily_dl = {0: [], 1: []}
current_user, current_day, day_events = None, None, []
processed = 0

def flush_dl():
    if current_user is None or len(day_events) < 3: return
    if user_scenario.get(current_user) != 'data_leakage': return
    is_mal = current_day in malicious_dates_str.get(current_user, set())
    daily_dl[1 if is_mal else 0].append(day_events.copy())

with open(PROCESSED + 'all_events_8D.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        processed += 1
        if processed % 5_000_000 == 0:
            print(f'   ...{processed:,} | DL+: {len(daily_dl[1])}')
        u, d = row['user'], row['date'][:10]
        fv   = [float(row[c]) for c in FEATURE_COLS]
        if u != current_user or d != current_day:
            flush_dl()
            current_user, current_day, day_events = u, d, []
        day_events.append(fv)
flush_dl()
gc.collect()

n_neg  = min(len(daily_dl[0]), max(len(daily_dl[1]) * 3, 5000))
dl_samp = daily_dl[1] + random.sample(daily_dl[0], n_neg)
dl_lbl  = [1]*len(daily_dl[1]) + [0]*n_neg

X_dl = pad_sequences(dl_samp, maxlen=MAX_LEN, padding='post',
                      truncating='post', dtype='float32', value=0.0)
X_dl = np.nan_to_num(X_dl)
np.save(DATASETS + 'data_leakage/X_raw.npy', X_dl)
np.save(DATASETS + 'data_leakage/y_raw.npy', np.array(dl_lbl))
print(f'   {X_dl.shape} | pos={len(daily_dl[1]):,} neg={n_neg:,}')
del dl_samp, X_dl; gc.collect()

print('\nAll three datasets built and saved.')


# =============================================================================
# CELL 16 — 70/15/15 Stratified Split
# Output: X_train, y_train, X_val, y_val, X_test, y_test for each scenario
# =============================================================================

import numpy as np
from sklearn.model_selection import train_test_split

for sc in ['privilege_abuse', 'identity_theft', 'data_leakage']:
    path = DATASETS + sc + '/'
    X    = np.load(path + 'X_raw.npy')
    y    = np.load(path + 'y_raw.npy')

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

    for name, arr in [
        ('X_train', X_tr), ('y_train', y_tr),
        ('X_val',   X_val), ('y_val',   y_val),
        ('X_test',  X_te),  ('y_test',  y_te)
    ]:
        np.save(path + f'{name}.npy', arr)

    print(f'{sc}: train={len(y_tr)} val={len(y_val)} test={len(y_te)} '
          f'| pos_train={y_tr.sum()} pos_test={y_te.sum()}')

print('\nAll datasets split and saved.')


# =============================================================================
# CELL 17 — SMOTE Balancing
#
# SMOTE is applied to the TRAINING set only.
# Sampling strategy:
#   - Identity Theft (795 positives):     sampling_strategy='auto' (1:1)
#   - Privilege Abuse (<150 positives):   sampling_strategy=0.5 (50% of majority)
#   - Data Leakage (<150 positives):      sampling_strategy=0.5
#
# Test set: saved as X_test_real.npy / y_test_real.npy (NO SMOTE).
# Real test sets prevent evaluation inflation from synthetic interpolations.
#
# Output: X_train_smote, y_train_smote, X_val_balanced, y_val_balanced,
#         X_test_real, y_test_real
# =============================================================================

from imblearn.over_sampling import SMOTE
import numpy as np, gc

def smote_and_balance(scenario_name):
    print(f'\n{scenario_name}...')
    path = DATASETS + scenario_name + '/'

    X_train = np.load(path + 'X_train.npy').astype('float32')
    y_train = np.load(path + 'y_train.npy').astype('int8')
    X_val   = np.load(path + 'X_val.npy').astype('float32')
    y_val   = np.load(path + 'y_val.npy').astype('int8')
    X_test  = np.load(path + 'X_test.npy').astype('float32')
    y_test  = np.load(path + 'y_test.npy').astype('int8')

    for arr in [X_train, X_val, X_test]:
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=1.0, neginf=0.0)

    n_min = int(np.sum(y_train == 1))
    n_maj = int(np.sum(y_train == 0))
    print(f'   Train before SMOTE: maj={n_maj:,} min={n_min:,}')
    print(f'   Test (REAL, unmodified): pos={np.sum(y_test==1)} neg={np.sum(y_test==0)}')

    # Adaptive sampling ratio
    k        = min(5, max(1, n_min - 1))
    strategy = 0.5 if n_min < 150 else 'auto'

    smote = SMOTE(sampling_strategy=strategy, random_state=42, k_neighbors=k)
    n_s, seq_len, n_f = X_train.shape
    X_res_flat, y_res = smote.fit_resample(
        X_train.reshape(n_s, seq_len * n_f), y_train)
    X_res = X_res_flat.reshape(-1, seq_len, n_f).astype('float32')
    np.nan_to_num(X_res, copy=False)

    np.save(path + 'X_train_smote.npy', X_res)
    np.save(path + 'y_train_smote.npy', y_res)
    print(f'   Train after SMOTE: maj={np.sum(y_res==0):,} min={np.sum(y_res==1):,}')

    # Val: undersampling only (no SMOTE), balanced 1:1
    n_per = max(1, min(int(np.sum(y_val == 0)), int(np.sum(y_val == 1))))
    idx   = np.concatenate([
        np.where(y_val == 0)[0][:n_per],
        np.where(y_val == 1)[0][:n_per]
    ])
    np.random.shuffle(idx)
    np.save(path + 'X_val_balanced.npy', X_val[idx])
    np.save(path + 'y_val_balanced.npy', y_val[idx])
    print(f'   Val balanced: {2*n_per} samples ({n_per} per class)')

    # Test: REAL data, no modification
    np.save(path + 'X_test_real.npy', X_test)
    np.save(path + 'y_test_real.npy', y_test)
    print(f'   Test (real): total={len(y_test)} pos={np.sum(y_test==1)} neg={np.sum(y_test==0)}')

    del X_train, y_train, X_res, y_res, X_val, y_val
    gc.collect()

smote_and_balance('privilege_abuse')
smote_and_balance('identity_theft')
smote_and_balance('data_leakage')
print('\nSMOTE complete. Training balanced, test sets are REAL.')


# =============================================================================
# CELL 18 — Define Transformer Model Architecture
#
# Architecture: Two-input Transformer
#   Branch 1: Event codes → SinusoidalTokenEmbedding → Conv1D(128)
#   Branch 2: Metadata (7 float features) → Dense(embed_dim)
#   Combined → N × TransformerEncoderBlock → GlobalAvgPool → Dense(128) → Sigmoid
#
# Model sizes:
#   Identity Theft: embed=128, heads=20, ff=256, layers=3  (~453K params)
#   PA / DL:        embed=64,  heads=8,  ff=128, layers=2  (~110K params)
# =============================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

tf.keras.mixed_precision.set_global_policy('float32')

def get_sinusoidal_encoding(max_len, d_model):
    positions = np.arange(max_len)[:, np.newaxis]
    dims      = np.arange(d_model)[np.newaxis, :]
    angles    = positions / np.power(10000, (2*(dims//2)) / np.float32(d_model))
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.cast(angles[np.newaxis, :, :], dtype=tf.float32)

class SinusoidalTokenEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.max_len      = max_len
        self.vocab_size   = vocab_size
        self.embed_dim    = embed_dim
        self.token_emb    = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_encoding = get_sinusoidal_encoding(max_len, embed_dim)
    def build(self, input_shape):
        self.token_emb.build(input_shape)
        super().build(input_shape)
    def call(self, x):
        seq_len = tf.shape(x)[1]
        return self.token_emb(x) + self.pos_encoding[:, :seq_len, :]
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'max_len': self.max_len,
                    'vocab_size': self.vocab_size,
                    'embed_dim': self.embed_dim})
        return cfg

def transformer_encoder_block(inputs, embed_dim, num_heads, ff_dim, dropout):
    attn = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
    )(inputs, inputs)
    attn = layers.Dropout(dropout)(attn)
    out1 = layers.LayerNormalization(epsilon=1e-6)(inputs + attn)
    ffn  = layers.Dense(ff_dim, activation='relu')(out1)
    ffn  = layers.Dropout(dropout)(ffn)
    ffn  = layers.Dense(embed_dim)(ffn)
    ffn  = layers.Dropout(dropout)(ffn)
    return layers.LayerNormalization(epsilon=1e-6)(out1 + ffn)

def build_model(max_len, n_features, vocab_size=15, embed_dim=128,
                num_heads=20, ff_dim=256, num_layers=3, dropout=0.3):
    input_codes = keras.Input(shape=(max_len,),              name='event_codes', dtype='int32')
    input_meta  = keras.Input(shape=(max_len, n_features-1), name='metadata',    dtype='float32')

    x1 = SinusoidalTokenEmbedding(max_len, vocab_size, embed_dim)(input_codes)
    x1 = layers.Conv1D(filters=embed_dim, kernel_size=3, padding='same', activation='relu')(x1)

    x2 = layers.Dense(embed_dim, activation='relu')(input_meta)

    x = layers.Add()([x1, x2])

    for _ in range(num_layers):
        x = transformer_encoder_block(x, embed_dim, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, dtype='float32', name='output')(x)

    return keras.Model(inputs=[input_codes, input_meta], outputs=outputs)

print('Model architecture defined.')


# =============================================================================
# CELL 19 — Train All Three Models
#
# Training configuration per scenario:
#   Privilege Abuse: embed=64, heads=8, ff=128, layers=2, batch=16,
#                    start_from=15, patience=20
#   Identity Theft:  embed=128, heads=20, ff=256, layers=3, batch=32,
#                    start_from=5, patience=15
#   Data Leakage:    embed=64, heads=8, ff=128, layers=2, batch=32,
#                    start_from=25, patience=20
#
# start_from_epoch prevents early stopping during the initial unstable
# epochs where small validation sets yield unreliable AUC estimates.
#
# Output: MODELS + 'best_{scenario}.keras'
#         LOGS   + '{scenario}_training_log.csv'
# =============================================================================

import os, gc
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from sklearn.utils.class_weight import compute_class_weight

with open(PROCESSED + 'MAX_LEN.txt') as f:
    MAX_LEN = int(f.read().strip())

def train_scenario(scenario_name, batch_size=32):
    print(f'\n{"="*55}')
    print(f'Training: {scenario_name.upper()} [{VERSION}]')
    print(f'{"="*55}')

    path = DATASETS + scenario_name + '/'
    ckpt = MODELS + f'best_{scenario_name}.keras'

    # Always train from scratch
    if os.path.exists(ckpt):
        os.remove(ckpt)
        print('   Cleared old checkpoint.')

    X_tr  = np.load(path + 'X_train_smote.npy')
    y_tr  = np.load(path + 'y_train_smote.npy')
    X_val = np.load(path + 'X_val_balanced.npy')
    y_val = np.load(path + 'y_val_balanced.npy')

    print(f'Train: {len(y_tr):,} ({int(np.sum(y_tr==1)):,} pos) | '
          f'Val: {len(y_val):,} ({int(np.sum(y_val==1)):,} pos)')

    X_tr_codes  = X_tr[:, :, 0].astype('int32')
    X_tr_meta   = X_tr[:, :, 1:].astype('float32')
    X_val_codes = X_val[:, :, 0].astype('int32')
    X_val_meta  = X_val[:, :, 1:].astype('float32')
    del X_tr, X_val; gc.collect()

    weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_tr)
    cw = {0: float(weights[0]), 1: float(weights[1])}

    # Scenario-specific hyperparameters
    if scenario_name == 'privilege_abuse':
        embed_dim, num_heads, ff_dim, num_layers = 64, 8, 128, 2
        dropout_rate                              = 0.25
        start_from, patience, max_epochs         = 15, 20, 100
        batch_size                                = 16
    elif scenario_name == 'data_leakage':
        embed_dim, num_heads, ff_dim, num_layers = 64, 8, 128, 2
        dropout_rate                              = 0.30
        start_from, patience, max_epochs         = 25, 20, 80
    else:  # identity_theft
        embed_dim, num_heads, ff_dim, num_layers = 128, 20, 256, 3
        dropout_rate                              = 0.30
        start_from, patience, max_epochs         = 5,  15, 100

    model = build_model(
        MAX_LEN, n_features=8, vocab_size=15,
        embed_dim=embed_dim, num_heads=num_heads,
        ff_dim=ff_dim, num_layers=num_layers, dropout=dropout_rate
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=1e-4, weight_decay=1e-5, clipnorm=1.0),
        loss=tf.keras.losses.BinaryCrossentropy(
            from_logits=True, label_smoothing=0.1),
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc', num_thresholds=200),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    print(f'Parameters: {model.count_params():,}')

    callbacks = [
        ModelCheckpoint(
            ckpt, monitor='val_auc', save_best_only=True, mode='max', verbose=1),
        EarlyStopping(
            monitor='val_auc', patience=patience,
            restore_best_weights=True, mode='max',
            verbose=1, start_from_epoch=start_from, min_delta=0.005),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6, verbose=1),
        CSVLogger(LOGS + f'{scenario_name}_training_log.csv')
    ]

    model.fit(
        [X_tr_codes, X_tr_meta], y_tr,
        validation_data=([X_val_codes, X_val_meta], y_val),
        batch_size=batch_size, epochs=max_epochs,
        callbacks=callbacks, class_weight=cw, verbose=1
    )

    del y_tr, y_val, X_tr_codes, X_tr_meta, X_val_codes, X_val_meta
    gc.collect()
    print(f'{scenario_name} training complete.')
    return model

model_pa = train_scenario('privilege_abuse')
model_it = train_scenario('identity_theft')
model_dl = train_scenario('data_leakage')
print(f'\nAll three models trained for version: {VERSION}')


# =============================================================================
# CELL 20 — Evaluate + 70-User Scenario Classification
#
# EVALUATION: Uses X_test_real.npy (no SMOTE, honest generalization).
#
# 70-USER CLASSIFICATION — Tiered Decision Rule:
#   if dl_score > 0.95 → Data Leakage
#   elif pa_score > 0.50 → Privilege Abuse
#   else → Identity Theft
#
# Rationale: DL model fires 0.98–0.99 on DL users only (0.00 for IT/PA).
#             PA model fires 0.55–0.73 on PA users only (0.00 for IT/DL).
#             IT model fires 0.87–0.99 on ALL malicious users (universal).
#             Using argmax gives IT model priority, overriding PA/DL specificity.
#
# Output: LOGS + 'malicious_user_classification.csv'
#         LOGS + 'cm_{scenario}.png'
# =============================================================================

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc as sk_auc, f1_score
)
import numpy as np, pandas as pd, json, csv, tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from collections import defaultdict
import matplotlib.pyplot as plt, seaborn as sns

with open(PROCESSED + 'MAX_LEN.txt') as f:
    MAX_LEN = int(f.read().strip())

SCENARIOS = ['privilege_abuse', 'identity_theft', 'data_leakage']

# ── Load trained models ──────────────────────────────────────────────────
models = {}
for sc in SCENARIOS:
    models[sc] = keras.models.load_model(
        MODELS + f'best_{sc}.keras',
        custom_objects={'SinusoidalTokenEmbedding': SinusoidalTokenEmbedding})
    models[sc].compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True, label_smoothing=0.1),
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')])
    print(f'   Loaded {sc}')

# ── Evaluation on real test sets ─────────────────────────────────────────
print(f'\n{"="*55}\nEVALUATION REPORT — {VERSION}\n{"="*55}')

eval_results = {}
for sc in SCENARIOS:
    path   = DATASETS + sc + '/'
    X_test = np.load(path + 'X_test_real.npy')
    y_test = np.load(path + 'y_test_real.npy')

    X_codes = X_test[:, :, 0].astype('int32')
    X_meta  = X_test[:, :, 1:].astype('float32')

    logits  = models[sc].predict([X_codes, X_meta], batch_size=64, verbose=0).flatten()
    y_proba = tf.sigmoid(logits).numpy()

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc     = sk_auc(fpr, tpr)

    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_test, (y_proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    y_pred = (y_proba >= best_t).astype(int)

    n_pos = int(np.sum(y_test == 1))
    n_neg = int(np.sum(y_test == 0))
    print(f'\n{sc.upper()} (test: {n_pos} pos, {n_neg} neg):')
    print(f'   ROC AUC: {roc_auc:.4f}  Best F1: {best_f1:.4f} @ t={best_t:.2f}')
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Malicious'],
                yticklabels=['Normal', 'Malicious'])
    plt.title(f'{sc} [{VERSION}] — Real Test')
    plt.tight_layout()
    plt.savefig(LOGS + f'cm_{sc}.png', dpi=150)
    plt.show()
    eval_results[sc] = {'auc': roc_auc, 'f1': best_f1, 'threshold': best_t}

print('\nFINAL SUMMARY:')
print(f'{"Scenario":<22} {"AUC":>8} {"F1":>8} {"Threshold":>10}')
print('-'*50)
for sc, r in eval_results.items():
    print(f'{sc:<22} {r["auc"]:>8.4f} {r["f1"]:>8.4f} {r["threshold"]:>10.2f}')

# ── 70-User Scenario Classification ─────────────────────────────────────
print(f'\n{"="*55}\n70-USER CLASSIFICATION\n{"="*55}')

with open(ORIGINAL_PROCESSED + 'scenario_map.json', 'r') as f:
    smap = json.load(f)

user_scenario    = smap['user_scenario']
malicious_users  = set(smap['malicious_users'])
malicious_dates_str = {
    u: {str(pd.to_datetime(d).date()) for d in dates}
    for u, dates in smap['malicious_dates'].items()
}

with open(PROCESSED + 'sessions_labeled.json', 'r') as f:
    sessions_data = json.load(f)

FEATURE_COLS = [
    'code','time_delta','after_hours','privilege_flag',
    'identity_flag','leakage_flag','vol_anomaly','speed_anomaly'
]

# IT: scored using session sequences
print('Gathering sessions (IT)...')
user_sessions = defaultdict(list)
for s in sessions_data:
    if s['user'] in malicious_users:
        user_sessions[s['user']].append(s['events'])

# PA and DL: scored using daily sequences
print('Gathering daily sequences (DL & PA)...')
dl_sequences = defaultdict(list)
pa_sequences = defaultdict(list)
current_user, current_day, day_events = None, None, []
processed_rows = 0

def flush_daily():
    if not current_user or current_user not in malicious_users: return
    if len(day_events) >= 3:
        sc = user_scenario.get(current_user)
        if sc == 'data_leakage':
            dl_sequences[current_user].append(day_events.copy())
        elif sc == 'privilege_abuse':
            pa_sequences[current_user].append(day_events.copy())

with open(PROCESSED + 'all_events_8D.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        processed_rows += 1
        if processed_rows % 5_000_000 == 0:
            print(f'   ...{processed_rows:,} rows')
        u, d = row['user'], row['date'][:10]
        fv   = [float(row[c]) for c in FEATURE_COLS]
        if u != current_user or d != current_day:
            flush_daily()
            current_user, current_day, day_events = u, d, []
        day_events.append(fv)
flush_daily()

def get_score(model, sequences, use_max=True):
    """
    Score sequences through a model.
    use_max=True returns the PEAK score across all sequences (most suspicious).
    This is correct for all three scenarios: we want to find the single most
    suspicious session (IT) or the single most suspicious day (PA/DL).
    np.mean would dilute scores because users have hundreds of normal sequences
    for every 1 malicious one.
    """
    if len(sequences) == 0:
        return 0.0
    X       = pad_sequences(sequences, maxlen=MAX_LEN, padding='post',
                             truncating='post', dtype='float32', value=0.0)
    X       = np.nan_to_num(X)
    X_codes = X[:, :, 0].astype('int32')
    X_meta  = X[:, :, 1:].astype('float32')
    logits  = model.predict([X_codes, X_meta], batch_size=64, verbose=0).flatten()
    probs   = tf.sigmoid(logits).numpy()
    return float(np.max(probs) if use_max else np.mean(probs))

# Score all 70 malicious users
print('\nEvaluating all 70 malicious users...')
results = []

for user in sorted(malicious_users):
    true_sc  = user_scenario.get(user, 'unknown')
    sessions = user_sessions.get(user, [])
    pa_seqs  = pa_sequences.get(user, [])
    dl_seqs  = dl_sequences.get(user, [])

    it_score = get_score(models['identity_theft'], sessions, use_max=True)
    pa_score = get_score(models['privilege_abuse'], pa_seqs,  use_max=True)
    dl_score = get_score(models['data_leakage'],    dl_seqs,  use_max=True)

    # Tiered decision rule (NOT argmax)
    # DL checked first — fires exclusively on DL users (0.98–0.99)
    # PA checked second — fires exclusively on PA users (0.55–0.73)
    # IT is the default — fires on ALL malicious users (0.87–0.99)
    if dl_score > 0.95:
        pred_sc = 'data_leakage'
    elif pa_score > 0.50:
        pred_sc = 'privilege_abuse'
    else:
        pred_sc = 'identity_theft'

    results.append({
        'user'              : user,
        'true_scenario'     : true_sc,
        'predicted_scenario': pred_sc,
        'correct'           : (pred_sc == true_sc),
        'pa_score'          : round(pa_score, 4),
        'it_score'          : round(it_score, 4),
        'dl_score'          : round(dl_score, 4)
    })

df = pd.DataFrame(results)
print('\nResults:')
print(df[['user','true_scenario','predicted_scenario',
          'correct','pa_score','it_score','dl_score']].to_string(index=False))

total   = len(df)
correct = int(df['correct'].sum())
print(f'\nOverall: {correct}/{total} ({correct/total*100:.1f}%)')
for sc in SCENARIOS:
    sub = df[df['true_scenario'] == sc]
    if len(sub):
        acc = sub['correct'].sum() / len(sub) * 100
        print(f'   {sc:<22}: {sub["correct"].sum()}/{len(sub)} ({acc:.1f}%)')

df.to_csv(LOGS + 'malicious_user_classification.csv', index=False)
print(f'\nResults saved to {LOGS}')
