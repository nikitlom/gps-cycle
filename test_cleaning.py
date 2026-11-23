import json
import unittest
from pathlib import Path

import pandas as pd

from main import (
    COURSE,
    HEIGHT,
    SPEED,
    acceleration_outside_limits,
    clean_segment,
    interpolate_short,
)

CONFIG = json.loads(
    Path(__file__).with_name("config.json").read_text(encoding="utf-8-sig")
)


class TestCleaning(unittest.TestCase):
    def test_short_gap_is_filled_and_long_gap_stays_empty(self):
        """Разрыв 10 секунд заполняется, разрыв 12 секунд остаётся."""
        grid = pd.date_range("2022-11-01", periods=12, freq="2s")
        speed = pd.Series([0.0, 10.0, 22.0], index=grid[[0, 5, 11]])

        result = interpolate_short(speed, grid, pd.Timedelta(seconds=10))

        self.assertEqual(result.iloc[:6].tolist(), [0, 2, 4, 6, 8, 10])
        self.assertTrue(result.iloc[6:11].isna().all())
        self.assertEqual(result.iloc[11], 22.0)

    def test_acceleration_limits(self):
        """Граничные значения допустимы, выход за пределы отмечается."""
        acceleration = pd.Series([-4.6, -4.5, 0.0, 2.0, 2.1])

        result = acceleration_outside_limits(acceleration, CONFIG)

        self.assertEqual(result.tolist(), [True, False, False, False, True])

    def test_height_spike_is_removed(self):
        """Одиночный скачок со 100 до 130 м заменяется высотой соседей."""
        step = pd.Timedelta(seconds=CONFIG["step_seconds"])
        max_gap = pd.Timedelta(seconds=CONFIG["max_gap_seconds"])
        times = pd.date_range("2022-11-01", periods=11, freq=step)
        raw = pd.DataFrame(
            {
                "Широта": 55.75,
                "Долгота": 37.62,
                "Спутники": 8,
                "hdop": 1.0,
                "mdas9_err": 0,
                SPEED: 0.0,
                HEIGHT: [100.0] * 5 + [130.0] + [100.0] * 5,
                COURSE: 90.0,
            },
            index=times,
        )

        cleaned, _, _ = clean_segment(raw, CONFIG, step, max_gap)

        self.assertEqual(cleaned[HEIGHT].tolist(), [100.0] * 11)


if __name__ == "__main__":
    unittest.main()