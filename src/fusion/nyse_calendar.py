from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter


def nth_weekday(year, month, weekday, n):
    first = date(year, month, 1)
    shift = (weekday - first.weekday()) % 7
    return first + timedelta(days=shift + 7 * (n - 1))


def last_weekday(year, month, weekday):
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def observed(day):
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def holidays(year):
    days = {nth_weekday(year, 1, 0, 3), nth_weekday(year, 2, 0, 3), easter(year) - timedelta(days=2),
            last_weekday(year, 5, 0), nth_weekday(year, 9, 0, 1), nth_weekday(year, 11, 3, 4),
            observed(date(year, 7, 4)), observed(date(year, 12, 25))}
    if year >= 2022:
        days.add(observed(date(year, 6, 19)))
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:
        days.add(observed(new_year))
    return days


def sessions(start, end):
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    closed = set()
    for year in range(start.year - 1, end.year + 2):
        closed |= holidays(year)
    days = pd.bdate_range(start, end)
    return pd.DatetimeIndex([d for d in days if d.date() not in closed])


def close_at(session):
    return pd.Timestamp(session).tz_localize("America/New_York") + pd.Timedelta(hours=16)


def next_session(session):
    day = pd.Timestamp(session).normalize() + pd.Timedelta(days=1)
    while True:
        if len(sessions(day, day)):
            return day
        day += pd.Timedelta(days=1)


def decision_window(session, delay_minutes=30):
    opens = pd.Timestamp(next_session(session)).tz_localize("America/New_York") + pd.Timedelta(hours=9)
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
