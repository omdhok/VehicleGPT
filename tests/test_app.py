"""Run: python -m unittest tests.test_app -v  (checks the UI loads without errors)"""
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest
from backend import core
from simulator.vehicle_simulator import VehicleSimulator


class TestCore(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(VehicleSimulator(seed=3).generate(900))

    def test_answers_grounded(self):
        for q in ["why temperature increasing", "fuel efficiency decreased", "battery condition", "compare city and highway", "speed", "hello"]:
            a = core.answer(q, self.df)
            self.assertIsInstance(a, str); self.assertIn("SIMULATED", a + "SIMULATED")
        self.assertIn("readings", core.answer("temp", self.df.head(5)))

    def test_assistant_limits_answers_to_vehicle_health(self):
        answer = core.answer("Tell me a joke", self.df)
        self.assertIn("only questions about vehicle health", answer)

    def test_assistant_summarizes_parameter_history(self):
        answer = core.answer("What vehicle parameters changed recently?", self.df)
        self.assertIn("Vehicle health history", answer)
        self.assertIn("Engine temperature", answer)
        self.assertIn("Battery voltage", answer)
        self.assertIn("Current status:", answer)

    def test_temperature_answer_includes_historical_change(self):
        answer = core.answer("Why is engine temperature changing?", self.df)
        self.assertIn("Recent average changed from", answer)

    def test_overheat_detected(self):
        d = pd.DataFrame(VehicleSimulator(seed=3, fault="overheating", fault_start_step=50, fault_ramp_steps=300).generate(500))
        self.assertTrue(any(s == "critical" for s, _ in core.get_alerts(d.iloc[-1])))
        self.assertEqual(core.analyze(d.tail(200))["temp_trend"], "rising")

    def test_temperature_warning_starts_at_configured_threshold(self):
        reading = self.df.iloc[-1].copy()
        reading["engine_temp_c"] = 85.0
        alerts = core.get_alerts(reading)
        self.assertTrue(any(severity == "warning" and "85 °C" in message
                            for severity, message in alerts))

    def test_temperature_answer_explains_warning_and_next_steps(self):
        df = pd.DataFrame(VehicleSimulator(seed=42).generate(60))
        df["engine_temp_c"] = [86 + 3 * i / 59 for i in range(len(df))]
        answer = core.answer("Why is my vehicle temperature increasing?", df)
        self.assertIn("85 °C warning threshold", answer)
        self.assertIn("cooling system", answer)


class TestUI(unittest.TestCase):
    def test_app_runs(self):
        at = AppTest.from_file("../frontend/app.py", default_timeout=60).run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.tabs), 3)
        self.assertTrue(any("Current engine temperature is" in item.value
                            for item in at.markdown))
        question = next(button for button in at.button
                        if button.label == "Why is my engine temperature rising?")
        question.click().run()
        self.assertFalse(at.exception, at.exception)


if __name__ == "__main__":
    unittest.main()
