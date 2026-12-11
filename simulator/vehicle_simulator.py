"""
Vehicle Data Simulator for VehicleGPT.

ALL values produced here are SIMULATED DATA - no real vehicle or hardware is
connected. The simulator uses a simple physics-inspired model:

  * driving mode (idle / city / traffic / highway) sets a target speed
  * speed moves toward the target with limited acceleration
  * RPM comes from speed and gear
  * engine load drives heat and fuel use
  * temperature = heating from load - cooling from thermostat + airflow
  * battery voltage depends on the alternator (RPM)

Optional fault injection (for testing alerts and training a model later):
  "overheating"        -> cooling system slowly degrades, temperature climbs
  "battery_weak"       -> charging voltage slowly drops
  "fuel_inefficiency"  -> fuel use slowly increases
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

VALID_FAULTS = (None, "overheating", "battery_weak", "fuel_inefficiency")

# (min_target, max_target, min_duration_s, max_duration_s) per mode
MODES = {
    "idle":    (0, 0, 10, 30),
    "traffic": (5, 25, 30, 90),
    "city":    (30, 55, 60, 180),
    "highway": (80, 110, 120, 300),
}
# Which mode may follow which (keeps driving realistic)
MODE_TRANSITIONS = {
    "idle":    ["city", "traffic"],
    "traffic": ["city", "idle", "traffic"],
    "city":    ["traffic", "highway", "city", "idle"],
    "highway": ["city", "highway"],
}
# RPM per km/h in each gear
GEAR_RATIOS = {1: 120, 2: 70, 3: 48, 4: 35, 5: 27, 6: 22}
IDLE_RPM = 800
MAX_ACCEL_KMH_S = 9.0     # ~2.5 m/s^2
MAX_DECEL_KMH_S = 12.0


def _gear_for_speed(speed: float) -> int:
    if speed < 1:
        return 0  # neutral / stopped
    for gear, limit in ((1, 15), (2, 30), (3, 45), (4, 65), (5, 90)):
        if speed < limit:
            return gear
    return 6


class VehicleSimulator:
    """Generates one reading per call to step(). dt is 1 simulated second."""

    def __init__(
        self,
        seed: Optional[int] = None,
        fault: Optional[str] = None,
        fault_start_step: int = 120,
        fault_ramp_steps: int = 600,
        start_time: Optional[datetime] = None,
        ambient_temp_c: float = config.AMBIENT_TEMP_C,
        initial_fuel_pct: float = 85.0,
        warm_engine: bool = True,
    ) -> None:
        if fault not in VALID_FAULTS:
            raise ValueError(f"fault must be one of {VALID_FAULTS}, got {fault!r}")
        if fault_ramp_steps <= 0:
            raise ValueError("fault_ramp_steps must be positive")
        if not 0 <= initial_fuel_pct <= 100:
            raise ValueError("initial_fuel_pct must be between 0 and 100")

        self.rng = np.random.default_rng(seed)
        self.fault = fault
        self.fault_start_step = fault_start_step
        self.fault_ramp_steps = fault_ramp_steps
        self.ambient = ambient_temp_c
        self.clock = start_time or datetime.now().replace(microsecond=0)

        self.step_count = 0
        self.speed = 0.0
        self.temp = 85.0 if warm_engine else ambient_temp_c + 8
        self.fuel_l = config.TANK_CAPACITY_L * initial_fuel_pct / 100.0
        self.distance_km = 0.0

        self.mode = "idle"
        self.target_speed = 0.0
        self.mode_steps_left = 10

    # ------------------------------------------------------------------ helpers
    def _fault_severity(self) -> float:
        """0.0 (no fault) -> 1.0 (fully developed)."""
        if self.fault is None or self.step_count < self.fault_start_step:
            return 0.0
        progress = (self.step_count - self.fault_start_step) / self.fault_ramp_steps
        return float(min(1.0, max(0.0, progress)))

    def _pick_next_mode(self) -> None:
        self.mode = str(self.rng.choice(MODE_TRANSITIONS[self.mode]))
        lo, hi, dmin, dmax = MODES[self.mode]
        self.target_speed = float(self.rng.uniform(lo, hi)) if hi > 0 else 0.0
        self.mode_steps_left = int(self.rng.integers(dmin, dmax + 1))

    # --------------------------------------------------------------------- step
    def step(self) -> Dict[str, object]:
        """Advance one simulated second and return one reading (dict)."""
        severity = self._fault_severity()

        # 1. Driving mode and speed
        if self.mode_steps_left <= 0:
            self._pick_next_mode()
        self.mode_steps_left -= 1
        # small wobble in target so speed is not perfectly flat
        wobble = float(self.rng.normal(0, 1.5)) if self.target_speed > 0 else 0.0
        desired = max(0.0, self.target_speed + wobble)
        delta = desired - self.speed
        delta = max(-MAX_DECEL_KMH_S, min(MAX_ACCEL_KMH_S, delta))
        prev_speed = self.speed
        self.speed = max(0.0, self.speed + delta)
        accel_ms2 = (self.speed - prev_speed) / 3.6          # km/h per s -> m/s^2

        # 2. Gear, RPM, load
        gear = _gear_for_speed(self.speed)
        rpm = IDLE_RPM if gear == 0 else max(IDLE_RPM, self.speed * GEAR_RATIOS[gear])
        load = 0.15 + 0.5 * max(accel_ms2, 0.0) / 2.5 + (self.speed / 180.0) ** 2
        load = float(min(1.0, max(0.0, load + self.rng.normal(0, 0.02))))
        rpm = float(min(6500, rpm * (1 + 0.15 * load) + self.rng.normal(0, 20)))

        # 3. Temperature (thermostat + airflow + optional cooling fault)
        heat = 0.10 + 0.45 * load
        thermostat = 1.0 / (1.0 + math.exp(-(self.temp - 88.0) / 2.0))
        k_cool = 0.0018 + 0.0035 * thermostat + 0.00001 * self.speed
        if self.fault == "overheating":
            k_cool *= 1.0 - 0.55 * severity                   # lose up to 55 % cooling
        self.temp += heat - k_cool * (self.temp - self.ambient)
        self.temp += float(self.rng.normal(0, 0.05))
        temp_reading = self.temp + float(self.rng.normal(0, 0.15))

        # 4. Fuel
        fuel_rate_lph = 0.9 + 14.0 * (load ** 1.4)
        if self.fault == "fuel_inefficiency":
            fuel_rate_lph *= 1.0 + 0.5 * severity
        self.fuel_l = max(0.0, self.fuel_l - fuel_rate_lph / 3600.0)
        fuel_pct = 100.0 * self.fuel_l / config.TANK_CAPACITY_L
        efficiency = self.speed / fuel_rate_lph if self.speed > 5 else 0.0

        # 5. Distance
        self.distance_km += self.speed / 3600.0

        # 6. Battery voltage (alternator charging)
        voltage = 13.7 + 0.5 * min(1.0, rpm / 2500.0)
        if self.fault == "battery_weak":
            voltage -= 2.0 * severity                          # drops to ~11.7-12.2 V
        voltage += float(self.rng.normal(0, 0.04))

        # 7. Timestamp and label
        self.clock += timedelta(seconds=1)
        self.step_count += 1
        label = self.fault if (self.fault and severity >= 0.3) else "normal"

        return {
            "timestamp": self.clock.isoformat(sep=" "),
            "speed_kmh": round(self.speed, 1),
            "rpm": int(round(rpm)),
            "engine_temp_c": round(temp_reading, 1),
            "fuel_level_pct": round(fuel_pct, 2),
            "battery_voltage_v": round(voltage, 2),
            "acceleration_ms2": round(accel_ms2, 2),
            "distance_km": round(self.distance_km, 3),
            "fuel_efficiency_kmpl": round(efficiency, 1),
            "driving_mode": self.mode,
            "gear": gear,
            "label": label,
            "data_source": config.DATA_SOURCE_LABEL,
        }

    def generate(self, n_steps: int) -> list[dict]:
        """Return n_steps readings."""
        if n_steps < 0:
            raise ValueError("n_steps must be >= 0")
        return [self.step() for _ in range(n_steps)]


if __name__ == "__main__":
    sim = VehicleSimulator(seed=42)
    print("*** SIMULATED DATA - no real vehicle connected ***")
    for reading in sim.generate(5):
        print(reading)
