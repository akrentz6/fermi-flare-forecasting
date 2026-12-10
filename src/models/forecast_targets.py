import numpy as np

ONSET_TARGET = "target_onset_90d"
WATCH_TARGET, WATCH_DAYS = "target_watch_90d", 90
TRIGGER_TARGET, TRIGGER_DAYS = "target_trigger_onset_45d", 45
MIN_FLARE_OBSERVATIONS = 2
TASKS = {
    "onset": (ONSET_TARGET, WATCH_DAYS),
    "watch": (WATCH_TARGET, WATCH_DAYS),
    "trigger": (TRIGGER_TARGET, TRIGGER_DAYS),
}


def event_bin_ranges(times, starts, ends):
    """Return event starts and half-open indices of their covered bin centres."""
    valid = starts <= ends
    starts, ends = starts[valid], ends[valid]
    return starts, np.searchsorted(times, starts), np.searchsorted(times, ends, side="right")
