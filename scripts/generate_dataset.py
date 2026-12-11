"""
Create a labelled CSV of SIMULATED vehicle data (for training the model later).

Usage:  python scripts/generate_dataset.py --rows-per-run 3000 --runs-per-class 6
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
from simulator.vehicle_simulator import VehicleSimulator

CLASSES = [None, "overheating", "battery_weak", "fuel_inefficiency"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows-per-run", type=int, default=3000)
    p.add_argument("--runs-per-class", type=int, default=6)
    p.add_argument("--out", type=Path, default=config.DATASET_CSV)
    args = p.parse_args()

    frames, seed = [], 1000
    for fault in CLASSES:
        for run in range(args.runs_per_class):
            seed += 1
            sim = VehicleSimulator(
                seed=seed,
                fault=fault,
                fault_start_step=int(args.rows_per_run * 0.15),
                fault_ramp_steps=int(args.rows_per_run * 0.5),
                ambient_temp_c=25 + (seed % 15),
                initial_fuel_pct=60 + (seed % 40),
            )
            df = pd.DataFrame(sim.generate(args.rows_per_run))
            df.insert(0, "run_id", f"{fault or 'normal'}_{run}")
            frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"Saved {len(data)} rows (SIMULATED DATA) to {args.out}")
    print(data["label"].value_counts())


if __name__ == "__main__":
    main()
