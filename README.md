# VehicleGPT (college prototype) - Phase 1
All data is SIMULATED. No real vehicle/hardware integration is claimed.
Setup:  pip install -r requirements.txt
Test:   python -m unittest tests.test_simulator -v
Demo:   python simulator/vehicle_simulator.py
Dashboard:  streamlit run frontend/app.py
Data:   python scripts/generate_dataset.py

The dashboard opens with a 300-reading simulated overheating demo so the temperature alert
and data-grounded assistant response are visible immediately. All readings are simulated;
the assistant uses rule-based analysis and no vehicle hardware or external AI service.
