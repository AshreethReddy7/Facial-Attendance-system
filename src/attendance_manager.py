"""
CSV-based attendance logging.

One CSV file per day lives under data/attendance/ (e.g. 2026-07-23.csv),
with one row per person marked present that day. A person can only be
marked once per day, no matter how many times they're recognized.
"""
import os
from datetime import datetime

import pandas as pd

from config import ATTENDANCE_DIR

COLUMNS = ["Name", "Date", "Time", "Status"]


class AttendanceManager:
    def __init__(self):
        os.makedirs(ATTENDANCE_DIR, exist_ok=True)

    def _path_for(self, date: str) -> str:
        return os.path.join(ATTENDANCE_DIR, f"{date}.csv")

    def mark_attendance(self, name: str) -> bool:
        """
        Marks `name` present for today, unless already marked today.
        Returns True if a new record was written, False if the person
        was already marked present today.
        """
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        path = self._path_for(date_str)

        if os.path.exists(path):
            df = pd.read_csv(path)
            if name in df["Name"].values:
                return False
        else:
            df = pd.DataFrame(columns=COLUMNS)

        new_row = pd.DataFrame([[name, date_str, time_str, "Present"]], columns=COLUMNS)
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(path, index=False)
        return True

    def get_attendance(self, date: str = None) -> pd.DataFrame:
        date = date or datetime.now().strftime("%Y-%m-%d")
        path = self._path_for(date)
        if not os.path.exists(path):
            return pd.DataFrame(columns=COLUMNS)
        return pd.read_csv(path)

    def get_all_records(self) -> pd.DataFrame:
        """Concatenates every daily CSV into a single DataFrame."""
        if not os.path.isdir(ATTENDANCE_DIR):
            return pd.DataFrame(columns=COLUMNS)

        frames = [
            pd.read_csv(os.path.join(ATTENDANCE_DIR, fname))
            for fname in sorted(os.listdir(ATTENDANCE_DIR))
            if fname.endswith(".csv")
        ]
        if not frames:
            return pd.DataFrame(columns=COLUMNS)
        return pd.concat(frames, ignore_index=True)
