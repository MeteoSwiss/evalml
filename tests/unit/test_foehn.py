import numpy as np
import pandas as pd

from events.foehn import foehn_hours, foehn_windows


def _hourly(dp_hpa, dd_alt, start="2025-03-21T01:00"):
    n = len(dp_hpa)
    idx = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame(
        {
            "PMSL_LUG": 101_000 + np.asarray(dp_hpa, float) * 100,
            "PMSL_ALT": np.full(n, 101_000.0),
            "DD_10M_ALT": np.asarray(dd_alt, float),
        },
        index=idx,
    )


def test_needs_both_pressure_gradient_and_south_wind():
    h = foehn_hours(_hourly([6, 6, 2, 6, np.nan, 6], [180, 20, 180, 225, 180, 180]))

    # 6 hPa + S | 6 hPa but N wind | S but weak gradient | edge of sector | missing
    assert h["foehn"].tolist() == [True, False, False, True, False, True]
    assert h["dp_hpa"].iloc[0] == 6


def test_window_needs_three_foehn_hours_and_ends_at_the_window_end():
    # 12 hours from 01 UTC: window ending 06 UTC has 2 foehn hours, the one ending
    # 12 UTC has 4.
    dp = [6, 6, 0, 0, 0, 0] + [6, 6, 6, 6, 0, 0]
    win = foehn_windows(foehn_hours(_hourly(dp, [180] * 12)))

    assert list(win.index.strftime("%H")) == ["06", "12"]
    assert win["foehn_hours"].tolist() == [2, 4]
    assert win["label"].tolist() == ["", "foehn"]
    assert win["dp_max_hpa"].tolist() == [6, 6]
