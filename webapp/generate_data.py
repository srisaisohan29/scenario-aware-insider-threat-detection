import os
import random
import pandas as pd
from datetime import datetime, timedelta

# Configuration
NUM_USERS = 30
NORMAL_RATIO = 0.6
BORDERLINE_RATIO = 0.2
MALICIOUS_RATIO = 0.2

START_DATE = datetime(2024, 1, 10, 8, 0)
DAYS = 5

USERS = [f"EMP_{str(i).zfill(3)}" for i in range(1, NUM_USERS + 1)]

num_normal = int(NUM_USERS * NORMAL_RATIO)
num_border = int(NUM_USERS * BORDERLINE_RATIO)
num_malicious = NUM_USERS - num_normal - num_border

users_normal = USERS[:num_normal]
users_border = USERS[num_normal:num_normal+num_border]
users_malicious = USERS[-num_malicious:]

# Output containers
logon_events = []
device_events = []
file_events = []
http_events = []
email_events = []

def date_fmt(dt: datetime) -> str:
    return dt.strftime("%d/%m/%Y %H:%M:%S")

def gen_normal_time(current_day: datetime) -> datetime:
    """9 AM to 5 PM"""
    hour = random.randint(9, 16)
    minute = random.randint(0, 59)
    return current_day.replace(hour=hour, minute=minute)

def gen_after_hours(current_day: datetime) -> datetime:
    """8 PM to 3 AM"""
    hour = random.choice([20, 21, 22, 23, 0, 1, 2])
    minute = random.randint(0, 59)
    if hour < 8:
        current_day = current_day + timedelta(days=1)
    return current_day.replace(hour=hour, minute=minute)

for day_offset in range(DAYS):
    current_day = START_DATE + timedelta(days=day_offset)
    if current_day.weekday() >= 5:  # skip weekends for simplicity, or keep?
        continue
        
    for user in USERS:
        if user in users_normal:
            profile = "normal"
        elif user in users_border:
            profile = "borderline"
        else:
            profile = "malicious"
            
        # 1. LOGON
        if profile == "normal":
            t_in = gen_normal_time(current_day).replace(hour=9)
            t_out = t_in.replace(hour=17)
            logon_events.append((user, date_fmt(t_in), "Logon"))
            logon_events.append((user, date_fmt(t_out), "Logoff"))
        elif profile == "borderline":
            t_in = gen_normal_time(current_day).replace(hour=10)
            t_out = t_in.replace(hour=19) # slightly late
            logon_events.append((user, date_fmt(t_in), "Logon"))
            logon_events.append((user, date_fmt(t_out), "Logoff"))
        else: # malicious
            t_in = gen_normal_time(current_day).replace(hour=9)
            t_out = t_in.replace(hour=17)
            logon_events.append((user, date_fmt(t_in), "Logon"))
            logon_events.append((user, date_fmt(t_out), "Logoff"))
            # Off hours session
            t_night = gen_after_hours(current_day)
            logon_events.append((user, date_fmt(t_night), "Logon"))
            logon_events.append((user, date_fmt(t_night + timedelta(hours=1)), "Logoff"))

        # 2. ACTIVITY (in between logon and logoff)
        events_this_day = random.randint(2, 5) if profile == "normal" else (random.randint(4, 8) if profile == "borderline" else random.randint(8, 15))
        
        for _ in range(events_this_day):
            tt = gen_normal_time(current_day)
            if profile == "malicious" and random.random() < 0.6:
                tt = gen_after_hours(current_day)
            elif profile == "borderline" and random.random() < 0.2:
                tt = tt.replace(hour=19) # 7 PM

            # Choose an event type
            ev_type = random.choice(["device", "file", "http", "email"])
            
            if ev_type == "device":
                device_events.append((user, date_fmt(tt), "Connect"))
                device_events.append((user, date_fmt(tt + timedelta(minutes=random.randint(5, 30))), "Disconnect"))
                
            elif ev_type == "file":
                if profile == "malicious":
                    fn = random.choice(["salary_2024.xlsx", "confidential_client_list.pdf", "backup_auth_keys.zip"])
                    cnt = random.choice(["admin credentials root", "highly confidential exploit", "leak secret password"])
                else:
                    fn = random.choice(["weekly_report.doc", "meeting_notes.txt", "presentation.ppt"])
                    cnt = "standard work text document"
                file_events.append((user, date_fmt(tt), fn, "Open", cnt))
                
            elif ev_type == "http":
                if profile == "malicious":
                    url = random.choice(["https://dropbox.com/upload", "https://drive.google.com", "https://pastebin.com/new"])
                    cnt = random.choice(["resignation wikileaks", "exfil file upload", "competitor site data"])
                elif profile == "borderline":
                    url = random.choice(["https://reddit.com/r/technology", "https://youtube.com/watch"])
                    cnt = "news entertainment video"
                else:
                    url = random.choice(["https://github.com", "https://stackoverflow.com", "https://internal.company.com/portal"])
                    cnt = "code repository documentation"
                http_events.append((user, date_fmt(tt), url, cnt))
                
            elif ev_type == "email":
                if profile == "malicious":
                    to = "recruiter@competitor.com"
                    cnt = "resignation attached leak confidential"
                elif profile == "borderline":
                    to = "friend@gmail.com"
                    cnt = "dinner plans tonight"
                else:
                    to = f"manager@company.com"
                    cnt = "status report update"
                email_events.append((user, date_fmt(tt), to, "", "", cnt))

# Save to CSVs
OUT_DIR = r"d:\Major_Project_WEB-APP\test_data_v2"
os.makedirs(OUT_DIR, exist_ok=True)

pd.DataFrame(logon_events, columns=["user", "date", "activity"]).to_csv(f"{OUT_DIR}/logon.csv", index=False)
pd.DataFrame(device_events, columns=["user", "date", "activity"]).to_csv(f"{OUT_DIR}/device.csv", index=False)
pd.DataFrame(file_events, columns=["user", "date", "filename", "activity", "content"]).to_csv(f"{OUT_DIR}/file.csv", index=False)
pd.DataFrame(http_events, columns=["user", "date", "url", "content"]).to_csv(f"{OUT_DIR}/http.csv", index=False)
pd.DataFrame(email_events, columns=["user", "date", "to", "cc", "bcc", "content"]).to_csv(f"{OUT_DIR}/email.csv", index=False)

sample_dates = [evt[1] for evt in logon_events]
print(sample_dates[:5])

print(f"Generated realistic datasets in `{OUT_DIR}`.")
print(f"Total Users: {NUM_USERS} | Normal: {num_normal} | Borderline: {num_border} | Malicious: {num_malicious}")
