"""Run:  python -m unittest tests.test_simulator -v"""
import unittest
from datetime import datetime

import numpy as np

from simulator.vehicle_simulator import VehicleSimulator

START = datetime(2026, 1, 1, 9, 0, 0)
FIELDS = {
    "timestamp", "speed_kmh", "rpm", "engine_temp_c", "fuel_level_pct",
    "battery_voltage_v", "acceleration_ms2", "distance_km",
    "fuel_efficiency_kmpl", "driving_mode", "gear", "label", "data_source",
}


def run(n=3000, **kw):
    return VehicleSimulator(seed=7, start_time=START, **kw).generate(n)


class TestSimulator(unittest.TestCase):
    def test_fields_and_label(self):
        r = run(1)[0]
        self.assertEqual(set(r), FIELDS)
        self.assertEqual(r["data_source"], "SIMULATED DATA")

    def test_reproducible(self):
        self.assertEqual(run(200), run(200))

    def test_ranges_normal(self):
        for r in run():
            self.assertTrue(0 <= r["speed_kmh"] <= 140)
            self.assertTrue(700 <= r["rpm"] <= 6500)
            self.assertTrue(60 <= r["engine_temp_c"] <= 100)
            self.assertTrue(0 <= r["fuel_level_pct"] <= 100)
            self.assertTrue(13.0 <= r["battery_voltage_v"] <= 14.8)
            self.assertTrue(-4 <= r["acceleration_ms2"] <= 4)
            self.assertEqual(r["label"], "normal")

    def test_distance_and_fuel_monotonic(self):
        d = run(500)
        dist = [r["distance_km"] for r in d]
        fuel = [r["fuel_level_pct"] for r in d]
        self.assertEqual(dist, sorted(dist))
        self.assertEqual(fuel, sorted(fuel, reverse=True))

    def test_timestamps_one_second_apart(self):
        d = run(3)
        self.assertEqual(d[0]["timestamp"], "2026-01-01 09:00:01")
        self.assertEqual(d[2]["timestamp"], "2026-01-01 09:00:03")

    def test_normal_efficiency_realistic(self):
        eff = [r["fuel_efficiency_kmpl"] for r in run() if r["fuel_efficiency_kmpl"] > 0]
        self.assertTrue(8 <= np.mean(eff) <= 25, np.mean(eff))

    def test_overheating_fault(self):
        d = run(1500, fault="overheating", fault_start_step=100, fault_ramp_steps=600)
        late = np.mean([r["engine_temp_c"] for r in d[-200:]])
        early = np.mean([r["engine_temp_c"] for r in d[:100]])
        self.assertGreater(late, early + 8)
        self.assertIn("overheating", {r["label"] for r in d})

    def test_battery_fault(self):
        d = run(1500, fault="battery_weak", fault_start_step=100, fault_ramp_steps=600)
        self.assertLess(np.mean([r["battery_voltage_v"] for r in d[-100:]]), 12.6)

    def test_fuel_fault_uses_more_fuel(self):
        good = run(1500)[-1]["fuel_level_pct"]
        bad = run(1500, fault="fuel_inefficiency", fault_start_step=0, fault_ramp_steps=300)[-1]["fuel_level_pct"]
        self.assertLess(bad, good)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            VehicleSimulator(fault="banana")
        with self.assertRaises(ValueError):
            VehicleSimulator(initial_fuel_pct=150)
        with self.assertRaises(ValueError):
            VehicleSimulator().generate(-1)

    def test_fuel_never_negative(self):
        d = run(2000, initial_fuel_pct=0.05)
        self.assertTrue(all(r["fuel_level_pct"] >= 0 for r in d))


if __name__ == "__main__":
    unittest.main()
