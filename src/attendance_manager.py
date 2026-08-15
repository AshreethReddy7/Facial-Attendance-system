"""
CSV-based attendance logging with morning/evening sessions.

A single CSV (attendance_records.csv) holds one row per person per day,
with separate morning/evening check-in and check-out timestamps and a
computed Total_Hours column — matching the design and source code in the
project report (Chapter 5, "Source Codes").
"""
import os
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from config import ATTENDANCE_CSV_PATH

COLUMNS = ['Name', 'Date', 'Morning_In', 'Morning_Out', 'Evening_In', 'Evening_Out', 'Total_Hours']


class AttendanceManager:
    """Manages attendance records in CSV format"""

    def __init__(self, csv_path: str = None):
        self.csv_path = csv_path or ATTENDANCE_CSV_PATH
        self.initialize_csv()

    def initialize_csv(self):
        if not os.path.exists(self.csv_path):
            df = pd.DataFrame(columns=COLUMNS)
            df.to_csv(self.csv_path, index=False)

    def _read_csv(self) -> pd.DataFrame:
        # dtype=str + keep_default_na=False keeps empty Morning/Evening
        # In/Out cells as '' (as the '' checks below expect) instead of
        # NaN/float64 — on recent pandas, writing a time string into a
        # float64 column (which is what an all-empty column gets inferred
        # as) raises a casting error, so this keeps every column string-typed.
        return pd.read_csv(self.csv_path, dtype=str, keep_default_na=False)

    def mark_attendance(self, name: str, session: str = "auto") -> Dict[str, str]:
        current_time = datetime.now()
        current_date = current_time.strftime("%Y-%m-%d")
        current_time_str = current_time.strftime("%H:%M:%S")
        current_hour = current_time.hour

        if session == "auto":
            session = "morning" if 6 <= current_hour < 14 else "evening"

        df = self._read_csv()
        today_record = df[(df['Name'] == name) & (df['Date'] == current_date)]

        if today_record.empty:
            new_record = {
                'Name': name,
                'Date': current_date,
                'Morning_In': '',
                'Morning_Out': '',
                'Evening_In': '',
                'Evening_Out': '',
                'Total_Hours': ''
            }
            if session == "morning":
                new_record['Morning_In'] = current_time_str
                status = f"Morning check-in recorded for {name}"
            else:
                new_record['Evening_In'] = current_time_str
                status = f"Evening check-in recorded for {name}"
            df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
        else:
            index = today_record.index[0]
            if session == "morning":
                if pd.isna(df.loc[index, 'Morning_In']) or df.loc[index, 'Morning_In'] == '':
                    df.loc[index, 'Morning_In'] = current_time_str
                    status = f"Morning check-in recorded for {name}"
                elif pd.isna(df.loc[index, 'Morning_Out']) or df.loc[index, 'Morning_Out'] == '':
                    df.loc[index, 'Morning_Out'] = current_time_str
                    status = f"Morning check-out recorded for {name}"
                else:
                    status = f"Morning attendance already completed for {name}"
            else:
                if pd.isna(df.loc[index, 'Evening_In']) or df.loc[index, 'Evening_In'] == '':
                    df.loc[index, 'Evening_In'] = current_time_str
                    status = f"Evening check-in recorded for {name}"
                elif pd.isna(df.loc[index, 'Evening_Out']) or df.loc[index, 'Evening_Out'] == '':
                    df.loc[index, 'Evening_Out'] = current_time_str
                    status = f"Evening check-out recorded for {name}"
                else:
                    status = f"Evening attendance already completed for {name}"

            self._calculate_total_hours(df, index)

        df.to_csv(self.csv_path, index=False)

        return {
            'status': status,
            'name': name,
            'date': current_date,
            'time': current_time_str,
            'session': session
        }

    def _calculate_total_hours(self, df: pd.DataFrame, index: int):
        try:
            morning_in = df.loc[index, 'Morning_In']
            morning_out = df.loc[index, 'Morning_Out']
            evening_in = df.loc[index, 'Evening_In']
            evening_out = df.loc[index, 'Evening_Out']

            total_minutes = 0
            if morning_in and morning_out and morning_in != '' and morning_out != '':
                morning_in_time = datetime.strptime(morning_in, "%H:%M:%S")
                morning_out_time = datetime.strptime(morning_out, "%H:%M:%S")
                total_minutes += (morning_out_time - morning_in_time).total_seconds() / 60
            if evening_in and evening_out and evening_in != '' and evening_out != '':
                evening_in_time = datetime.strptime(evening_in, "%H:%M:%S")
                evening_out_time = datetime.strptime(evening_out, "%H:%M:%S")
                total_minutes += (evening_out_time - evening_in_time).total_seconds() / 60

            if total_minutes > 0:
                df.loc[index, 'Total_Hours'] = f"{total_minutes / 60:.2f}"
        except Exception as e:
            print(f"Error calculating total hours: {e}")

    def get_attendance_records(self, name: Optional[str] = None, date: Optional[str] = None) -> pd.DataFrame:
        df = self._read_csv()
        if name:
            df = df[df['Name'] == name]
        if date:
            df = df[df['Date'] == date]
        return df

    def get_today_attendance(self) -> pd.DataFrame:
        today = datetime.now().strftime("%Y-%m-%d")
        return self.get_attendance_records(date=today)

    def get_weekly_attendance(self, name: str) -> pd.DataFrame:
        df = self.get_attendance_records(name=name)
        if df.empty:
            return df
        df['Date'] = pd.to_datetime(df['Date'])
        week_ago = datetime.now() - pd.Timedelta(days=7)
        df = df[df['Date'] >= week_ago]
        return df.sort_values('Date', ascending=False)

    def generate_attendance_summary(self) -> Dict:
        df = self._read_csv()
        if df.empty:
            return {
                'total_records': 0,
                'unique_persons': 0,
                'today_attendance': 0,
                'average_hours': 0
            }

        today = datetime.now().strftime("%Y-%m-%d")
        today_records = df[df['Date'] == today]
        df['Total_Hours'] = pd.to_numeric(df['Total_Hours'], errors='coerce')
        avg_hours = df['Total_Hours'].mean() if not df['Total_Hours'].isna().all() else 0

        return {
            'total_records': len(df),
            'unique_persons': df['Name'].nunique(),
            'today_attendance': len(today_records),
            'average_hours': round(avg_hours, 2) if not pd.isna(avg_hours) else 0
        }

    def export_monthly_report(self, month: str, year: str) -> str:
        df = self._read_csv()
        df['Date'] = pd.to_datetime(df['Date'])
        # NOTE: the report's own source listing combined these two Series with
        # `and`, which raises "truth value of a Series is ambiguous" at
        # runtime. Combined with `&` here so the filter actually executes.
        month_filter = (df['Date'].dt.month == int(month)) & (df['Date'].dt.year == int(year))
        monthly_df = df[month_filter]
        if monthly_df.empty:
            return f"No records found for {month}/{year}"
        export_path = f"attendance_report_{year}_{str(month).zfill(2)}.csv"
        monthly_df.to_csv(export_path, index=False)
        return f"Monthly report exported to {export_path}"
