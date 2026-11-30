"""Shared origin-by-horizon event features for Row C."""

import os

import numpy as np
import pandas as pd

import common as C

NAMES = ["earnings_day", "earnings_days_to_next", "earnings_days_since",
         "fomc_day", "fomc_days_to_next", "fomc_day_after"]
DISTANCE_CAP = 20
# The scheduled March 18 statement was cancelled on Sunday, March 15.
CANCELLATIONS = {"2020-03-18": "2020-03-15"}


def distances(sessions, events):
    """Inclusive distances in trading sessions, capped at DISTANCE_CAP."""
    next_i = np.searchsorted(events, sessions)
    prev_i = np.searchsorted(events, sessions, side="right")
    to_next = np.r_[events, len(sessions) + DISTANCE_CAP][next_i] - sessions
    since = sessions - np.r_[-DISTANCE_CAP, events][prev_i]
    return np.minimum(to_next, DISTANCE_CAP), np.minimum(since, DISTANCE_CAP)


def load_event_inputs(dates, tickers):
    """Return historical (T, ticker, feature) and decoder (T, ticker, h, feature).

    Earnings event days proxy for dates known in advance under the outline's
    stated calendar assumption. The source contains realized releases only.
    Scheduled FOMC cancellations apply from their announcement date onward.
    """
    calendar = pd.DatetimeIndex(pd.read_csv(
        os.path.join(C.BASE_DIR, "trading_calendar.csv"), parse_dates=["date"]).date)
    positions = calendar.get_indexer(dates)
    sessions = np.arange(len(calendar))
    targets = positions[:, None] + np.arange(1, C.H_MAX + 1)
    if (positions < 0).any() or not np.all(np.diff(positions) == 1) or targets.max() >= len(calendar):
        raise ValueError("Trading calendar must cover the panel and decoder horizon")

    def event_positions(frame):
        idx = calendar.get_indexer(frame.event_day)
        in_calendar = frame.event_day.between(calendar[0], calendar[-1])
        if (idx[in_calendar] < 0).any():
            raise ValueError("An event day is missing from the trading calendar")
        return np.unique(idx[idx >= 0])

    data = os.path.join(C.BASE_DIR, "data")
    earnings = pd.read_parquet(os.path.join(data, "earnings_events.parquet"))
    fomc = pd.read_parquet(os.path.join(data, "fomc_events.parquet"))
    scheduled = event_positions(fomc[fomc.scheduled])
    held = event_positions(fomc[fomc.scheduled & fomc.held])
    cancelled = fomc[fomc.scheduled & ~fomc.held]
    observed_cancellations = set(cancelled.event_day.dt.strftime("%Y-%m-%d"))
    if observed_cancellations != CANCELLATIONS.keys():
        raise ValueError("Missing announcement date for a scheduled FOMC cancellation")

    history = np.empty((len(dates), len(tickers), len(NAMES)), dtype=np.float32)
    future = np.empty((len(dates), len(tickers), C.H_MAX, len(NAMES)), dtype=np.float32)
    for ti, ticker in enumerate(tickers):
        events = event_positions(earnings[earnings.ticker == ticker])
        if not len(events):
            raise ValueError(f"No earnings events for {ticker}")
        to_next, since = distances(sessions, events)
        features = np.column_stack((to_next == 0, to_next / DISTANCE_CAP,
                                    since / DISTANCE_CAP))
        history[:, ti, :3] = features[positions]
        future[:, ti, :, :3] = features[targets]

    def fomc_features(events):
        to_next, since = distances(sessions, events)
        return np.column_stack((to_next == 0, to_next / DISTANCE_CAP, since == 1))

    features = fomc_features(scheduled)
    history[:, :, 3:] = features[positions, None, :]
    future[:, :, :, 3:] = features[targets][:, None, :, :]
    for event_day, announcement in sorted(CANCELLATIONS.items(), key=lambda item: item[1]):
        scheduled = scheduled[scheduled != calendar.get_loc(event_day)]
        features = fomc_features(scheduled)
        after = dates >= pd.Timestamp(announcement)
        history[after, :, 3:] = features[positions[after], None, :]
        future[after, :, :, 3:] = features[targets[after]][:, None, :, :]
    assert np.array_equal(scheduled, held)
    return history, future
