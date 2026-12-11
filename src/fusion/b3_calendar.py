from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter


def holidays(year):
    pascoa = easter(year)
    days = {date(year, 1, 1), pascoa - timedelta(days=48), pascoa - timedelta(days=47), pascoa - timedelta(days=2),
            date(year, 4, 21), date(year, 5, 1), pascoa + timedelta(days=60), date(year, 9, 7), date(year, 10, 12),
            date(year, 11, 2), date(year, 11, 15), date(year, 12, 24), date(year, 12, 25), date(year, 12, 31)}
    if year >= 2024:
        days.add(date(year, 11, 20))
    return days


def sessions(start, end):
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    closed = set()
    for year in range(start.year - 1, end.year + 2):
        closed |= holidays(year)
    return pd.DatetimeIndex([d for d in pd.bdate_range(start, end) if d.date() not in closed])


def close_at(session):
    return pd.Timestamp(session).tz_localize("America/Sao_Paulo") + pd.Timedelta(hours=17)


def next_session(session):
    day = pd.Timestamp(session).normalize() + pd.Timedelta(days=1)
    while True:
        if len(sessions(day, day)):
            return day
        day += pd.Timedelta(days=1)


def decision_window(session, delay_minutes=30):
    opens = pd.Timestamp(next_session(session)).tz_localize("America/Sao_Paulo") + pd.Timedelta(hours=9)
    return close_at(session) + pd.Timedelta(minutes=delay_minutes), opens


def weekly_decision_dates(first, count):
    first = pd.Timestamp(first)
    monday = first - pd.Timedelta(days=first.weekday())
    dates = []
    for week in range(count):
        start = monday + pd.Timedelta(weeks=week)
        week_sessions = sessions(start, start + pd.Timedelta(days=4))
        if len(week_sessions):
            dates.append(week_sessions[-1])
    return pd.DatetimeIndex(dates)
