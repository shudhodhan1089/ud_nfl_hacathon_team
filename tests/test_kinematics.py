"""Synthetic unit tests for src/kinematics.py covering all mandatory physics & edge cases."""

from __future__ import annotations

import unittest

import numpy as np

from src.kinematics import circular_diff_deg, extract_attempt_kinematics, prepare_attempt_frames


class TestKinematicsSynthetic(unittest.TestCase):
    def test_out_of_order_exact_dup_and_conflict(self) -> None:
        t = np.array([0.2, 0.0, 0.1, 0.1])
        x = np.array([1.0, 0.0, 0.5, 0.5])
        y = np.zeros(4)
        s = np.array([5.0, 5.0, 5.0, 5.0])
        d = np.array([90.0, 90.0, 90.0, 90.0])
        prep = prepare_attempt_frames(t, x, y, s, d)
        self.assertEqual(prep.qc_flag, "PASS")
        self.assertTrue(prep.input_out_of_order)
        self.assertEqual(prep.n_exact_dup_collapsed, 1)
        self.assertEqual(len(prep.segments[0]["t"]), 3)

        # Conflicting duplicate at t=0.1 must quarantine
        x_bad = np.array([1.0, 0.0, 0.5, 9.9])
        prep_bad = prepare_attempt_frames(t, x_bad, y, s, d)
        self.assertEqual(prep_bad.qc_flag, "QUARANTINED")
        self.assertEqual(prep_bad.rejection_reason, "DUPLICATE_CONFLICT")

    def test_gap_segmentation_non_0_1_dt_and_no_bridge(self) -> None:
        # First segment 12 frames at dt=0.1, then 0.5s gap, then 4 frames
        t1 = np.arange(12) * 0.1
        t2 = 1.6 + np.arange(4) * 0.1
        t = np.concatenate([t1, t2])
        x = t * 5.0
        y = np.zeros_like(t)
        s = np.full_like(t, 5.0)
        d = np.full_like(t, 90.0)
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertEqual(feat["qc_flag"], "SEGMENTED_GAP")
        self.assertEqual(feat["n_gaps"], 1)
        self.assertTrue(feat["valid_attempt"])
        self.assertEqual(feat["n_valid_frames"], 12)
        self.assertAlmostEqual(feat["path_length_yd"], 5.5, places=5)

    def test_stationary_path_zero_denominator(self) -> None:
        t = np.arange(15) * 0.1
        x = np.full_like(t, 10.0)
        y = np.full_like(t, 20.0)
        s = np.zeros_like(t)
        d = np.linspace(0.0, 350.0, 15)  # noisy heading while stationary
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertFalse(feat["valid_attempt"])
        self.assertEqual(feat["attempt_reason"], "STATIONARY_OR_NO_START")
        self.assertIsNone(feat["path_efficiency"])
        self.assertEqual(feat["total_active_turn_deg"], 0.0)

    def test_constant_speed_straight_path(self) -> None:
        t = np.arange(20) * 0.1
        x = t * 6.0
        y = np.zeros_like(t)
        s = np.full_like(t, 6.0)
        d = np.full_like(t, 90.0)
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertTrue(feat["valid_attempt"])
        self.assertAlmostEqual(feat["path_efficiency"], 1.0, places=6)
        self.assertIsNone(feat["burst_accel_p80_yd_s2"])  # zero acceleration -> insufficient phase
        self.assertEqual(feat["burst_reason"], "INSUFFICIENT_PHASE")
        self.assertIsNone(feat["turn_duration_s"])
        self.assertEqual(feat["turn_reason"], "NO_TURN_EVENT")

    def test_known_acceleration_and_braking_sequences(self) -> None:
        # Linear accel 0 -> 8 yd/s over 2.0s (a=+4.0), then linear decel 8 -> 2 yd/s over 1.5s (a=-4.0)
        t = np.arange(36) * 0.1
        s = np.where(t <= 2.0, 4.0 * t, np.maximum(2.0, 8.0 - 4.0 * (t - 2.0)))
        x = np.cumsum(np.r_[0.0, 0.5 * (s[1:] + s[:-1]) * 0.1])
        y = np.zeros_like(t)
        d = np.full_like(t, 90.0)
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertTrue(feat["valid_attempt"])
        self.assertAlmostEqual(feat["burst_accel_p80_yd_s2"], 4.0, places=2)
        self.assertAlmostEqual(feat["decel_mag_median_yd_s2"], 4.0, places=2)

    def test_heading_wrap_around_and_reflection_invariance(self) -> None:
        diff = circular_diff_deg(np.array([359.0, 1.0, 359.0]))
        self.assertAlmostEqual(diff[0], 2.0, places=6)
        self.assertAlmostEqual(diff[1], -2.0, places=6)

        # 90-degree turn + recovery trajectory, compare original vs translated & reflected
        t = np.arange(40) * 0.1
        s = np.concatenate([
            np.linspace(1.0, 8.0, 12),
            np.linspace(8.0, 3.0, 6),
            np.linspace(3.0, 7.5, 22),
        ])
        d = np.concatenate([
            np.full(12, 0.0),
            np.linspace(0.0, 90.0, 6),
            np.full(22, 90.0),
        ])
        rad = np.deg2rad(d)
        dx = s * np.sin(rad) * 0.1
        dy = s * np.cos(rad) * 0.1
        x = np.cumsum(np.r_[0.0, dx[:-1]])
        y = np.cumsum(np.r_[0.0, dy[:-1]])

        f1 = extract_attempt_kinematics(t, x, y, s, d)
        # Translate + reflect across y-axis (x -> -x + 25, dir -> (360 - dir) % 360)
        d_refl = (360.0 - d) % 360.0
        f2 = extract_attempt_kinematics(t, -x + 25.0, y - 10.0, s, d_refl)

        self.assertTrue(f1["valid_attempt"])
        self.assertAlmostEqual(f1["path_length_yd"], f2["path_length_yd"], places=5)
        self.assertAlmostEqual(f1["burst_accel_p80_yd_s2"], f2["burst_accel_p80_yd_s2"], places=5)
        self.assertAlmostEqual(f1["speed_retention_ratio"], f2["speed_retention_ratio"], places=5)
        self.assertAlmostEqual(f1["signed_net_turn_deg"], -f2["signed_net_turn_deg"], places=5)

    def test_censored_recovery_is_null_not_zero(self) -> None:
        # Pre-turn 8.0 -> sharp 90-deg turn slowing to 2.0, ends at 4.0 (< 0.8 * 8.0 = 6.4)
        t = np.arange(22) * 0.1
        s = np.concatenate([
            np.linspace(2.0, 8.0, 10),
            np.linspace(8.0, 2.0, 6),
            np.linspace(2.0, 4.0, 6),
        ])
        d = np.concatenate([
            np.full(10, 0.0),
            np.linspace(0.0, 90.0, 6),
            np.full(6, 90.0),
        ])
        x = np.cumsum(np.r_[0.0, s[:-1] * 0.1])
        y = np.zeros_like(t)
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertIsNotNone(feat["turn_duration_s"])
        self.assertIsNone(feat["time_to_recover_80pct_s"])
        self.assertEqual(feat["reaccel_reason"], "CENSORED")

    def test_irregular_sampling_intervals_use_actual_dt(self) -> None:
        # Irregular valid sampling steps (0.08, 0.12, 0.09, 0.11, ... <= 0.15s) with exact v(t) = 4.0 * t
        dts = np.array([0.08, 0.12, 0.09, 0.11, 0.13, 0.07, 0.10, 0.12, 0.08, 0.11, 0.09, 0.12, 0.08, 0.10])
        t = np.r_[0.0, np.cumsum(dts)]
        s = 4.0 * t
        x = np.cumsum(np.r_[0.0, 0.5 * (s[1:] + s[:-1]) * dts])
        y = np.zeros_like(t)
        d = np.full_like(t, 90.0)
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertTrue(feat["valid_attempt"])
        self.assertEqual(feat["n_gaps"], 0)
        # Actual elapsed time gradient should stay close to true 4.0 yd/s^2
        self.assertAlmostEqual(feat["raw_burst_accel_p80_yd_s2"], 4.0, places=2)
        self.assertAlmostEqual(feat["duration_s"], float(t[-1]), places=5)

    def test_non_finite_frames_dropped_and_split_cleanly(self) -> None:
        t = np.arange(15) * 0.1
        s = np.linspace(1.0, 6.0, 15)
        x = np.cumsum(np.r_[0.0, s[:-1] * 0.1])
        y = np.zeros_like(t)
        d = np.full_like(t, 90.0)
        # Inject NaN at frame 2 (creating a 12-frame valid segment 3..14 across 0.2s gap)
        x[2] = np.nan
        feat = extract_attempt_kinematics(t, x, y, s, d)
        self.assertTrue(feat["valid_attempt"])
        self.assertEqual(feat["n_gaps"], 1)
        self.assertEqual(feat["n_valid_frames"], 12)


if __name__ == "__main__":
    unittest.main()
