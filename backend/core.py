"""VehicleGPT core: SQLite storage, analytics, alerts, data-grounded assistant.
Every number the assistant states comes from stored readings - nothing is invented."""
import sqlite3
import re
import numpy as np
import pandas as pd
import config

COLS = ["timestamp", "speed_kmh", "rpm", "engine_temp_c", "fuel_level_pct",
        "battery_voltage_v", "acceleration_ms2", "distance_km",
        "fuel_efficiency_kmpl", "driving_mode", "gear", "label", "data_source"]


def get_conn(path=config.DB_PATH):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS readings (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                 "timestamp TEXT, speed_kmh REAL, rpm INTEGER, engine_temp_c REAL, fuel_level_pct REAL, "
                 "battery_voltage_v REAL, acceleration_ms2 REAL, distance_km REAL, fuel_efficiency_kmpl REAL, "
                 "driving_mode TEXT, gear INTEGER, label TEXT, data_source TEXT)")
    conn.commit()
    return conn


def save(conn, reading):
    conn.execute(f"INSERT INTO readings ({','.join(COLS)}) VALUES ({','.join(':' + c for c in COLS)})", reading)
    conn.commit()


def load(conn, n=300):
    df = pd.read_sql_query("SELECT * FROM readings ORDER BY id DESC LIMIT ?", conn, params=(int(n),))
    return df.iloc[::-1].reset_index(drop=True)


def clear(conn):
    conn.execute("DELETE FROM readings")
    conn.commit()


def analyze(df, th=config.THRESHOLDS):
    if len(df) < 30:
        return {"ready": False, "n": len(df)}
    d = df.tail(300)
    slope = float(np.polyfit(np.arange(len(d)), d.engine_temp_c, 1)[0] * 60)   # deg C per minute
    mov = d[d.speed_kmh > 5]
    h = len(mov) // 2
    eff_a = float(mov.fuel_efficiency_kmpl.iloc[:h].mean()) if h >= 10 else None
    eff_b = float(mov.fuel_efficiency_kmpl.iloc[h:].mean()) if h >= 10 else None
    bm, bmin = float(d.battery_voltage_v.mean()), float(d.battery_voltage_v.min())
    bstat = "LOW" if bm < th["battery_low_v"] else "HIGH" if bm > th["battery_high_v"] else "Normal"
    return {"ready": True, "n": len(d), "temp_now": float(d.engine_temp_c.iloc[-1]), "temp_mean": float(d.engine_temp_c.mean()),
            "temp_slope": slope, "temp_trend": "rising" if slope > 0.8 else "falling" if slope < -0.8 else "stable",
            "eff_a": eff_a, "eff_b": eff_b,
            "eff_change_pct": (eff_b - eff_a) / eff_a * 100 if eff_a else None,
            "batt_mean": bm, "batt_min": bmin, "batt_status": bstat,
            "speed_mean": float(d.speed_kmh.mean()), "speed_max": float(d.speed_kmh.max()),
            "accel_max": float(d.acceleration_ms2.max()), "decel_max": float(d.acceleration_ms2.min()),
            "mode_share": (d.driving_mode.value_counts(normalize=True) * 100).round(0).to_dict()}


def get_alerts(r, th=config.THRESHOLDS):
    a = []
    if r["engine_temp_c"] >= th["engine_temp_critical_c"]:
        a.append(("critical", f"Engine temperature {r['engine_temp_c']:.1f} °C is above critical limit {th['engine_temp_critical_c']:.0f} °C"))
    elif r["engine_temp_c"] >= th["engine_temp_warn_c"]:
        a.append(("warning", f"Engine temperature {r['engine_temp_c']:.1f} °C is high (warn limit {th['engine_temp_warn_c']:.0f} °C)"))
    if r["fuel_level_pct"] <= th["fuel_low_pct"]:
        a.append(("warning", f"Fuel level low: {r['fuel_level_pct']:.1f} %"))
    if r["battery_voltage_v"] < th["battery_low_v"]:
        a.append(("critical", f"Battery/charging voltage low: {r['battery_voltage_v']:.2f} V"))
    elif r["battery_voltage_v"] > th["battery_high_v"]:
        a.append(("warning", f"Battery voltage high: {r['battery_voltage_v']:.2f} V"))
    if 0 < r["fuel_efficiency_kmpl"] < th["efficiency_low_kmpl"] and r["speed_kmh"] > 40:
        a.append(("warning", f"Fuel efficiency low: {r['fuel_efficiency_kmpl']:.1f} km/l at {r['speed_kmh']:.0f} km/h"))
    return a


def status_of(alerts):
    sev = {s for s, _ in alerts}
    return "CRITICAL" if "critical" in sev else "WARNING" if "warning" in sev else "HEALTHY"


def compare_periods(df, column):
    """Compare averages in the earlier and recent halves of the latest readings."""
    window = df.tail(300)
    if len(window) < 2:
        return None
    midpoint = len(window) // 2
    earlier = float(window[column].iloc[:midpoint].mean())
    recent = float(window[column].iloc[midpoint:].mean())
    return earlier, recent, recent - earlier


def answer(q, df, th=config.THRESHOLDS):
    """Rule-based, data-grounded answers (a local llama.cpp model can replace this later)."""
    q = q.lower()
    words = set(re.findall(r"\b[a-z]+\b", q))
    health_terms = {
        "vehicle", "car", "engine", "temperature", "temp", "hot", "heat", "overheat", "cool",
        "coolant", "fuel", "efficiency", "mileage", "mpg", "battery", "voltage", "charge",
        "alternator", "speed", "rpm", "acceleration", "brake", "driving", "city", "highway",
        "health", "healthy", "condition", "status", "system", "warning", "alert", "fault",
        "issue", "problem", "trend", "trends", "history", "historical", "reading", "readings",
        "sensor", "obd", "change", "changed", "changing", "parameter", "parameters",
        "diagnose", "diagnosis", "normal",
    }
    if not words.intersection(health_terms):
        return ("I can answer only questions about vehicle health and the simulated readings. "
                "Ask about engine temperature, battery, fuel, driving performance, alerts, "
                "parameter changes, trends, or history.")
    A = analyze(df, th)
    if not A["ready"]:
        return f"I only have {len(df)} readings so far. Start the simulation and give me about 30 seconds of data."
    src = "\n\n*Source: last {} readings of SIMULATED DATA.*".format(A["n"])
    history_requested = bool(words.intersection(
        {"trend", "trends", "history", "historical", "change", "changed", "changing", "recently", "recent"}
    ))
    parameter_terms = {
        "temperature", "temp", "hot", "heat", "overheat", "cool", "coolant", "fuel",
        "efficiency", "mileage", "mpg", "battery", "voltage", "charge", "alternator",
        "speed", "rpm", "acceleration", "brake", "driving", "city", "highway",
    }
    if history_requested and not words.intersection(parameter_terms):
        labels = [
            ("engine_temp_c", "Engine temperature", "°C"),
            ("rpm", "Engine RPM", "RPM"),
            ("fuel_level_pct", "Fuel level", "%"),
            ("battery_voltage_v", "Battery voltage", "V"),
            ("speed_kmh", "Speed", "km/h"),
        ]
        changes = []
        for column, label, unit in labels:
            comparison = compare_periods(df, column)
            if comparison is not None:
                earlier, recent, delta = comparison
                changes.append(f"- **{label}:** {earlier:.1f} → {recent:.1f} {unit} ({delta:+.1f} {unit})")
        current = df.iloc[-1]
        alerts = get_alerts(current, th)
        alert_text = "; ".join(message for _, message in alerts) if alerts else "No active alerts."
        return (
            f"**Vehicle health history** — comparing the earlier and recent halves of the latest "
            f"{min(len(df), 300)} readings:\n\n" + "\n\n".join(changes) +
            f"\n\nCurrent status: **{status_of(alerts)}**. {alert_text}" + src
        )
    if any(k in q for k in ["temp", "hot", "heat", "overheat", "cool"]):
        t = f"Current engine temperature is **{A['temp_now']:.1f} °C** (average {A['temp_mean']:.1f} °C). The trend is **{A['temp_trend']}** at {A['temp_slope']:+.2f} °C/min. "
        comparison = compare_periods(df, "engine_temp_c")
        if comparison:
            earlier, recent, delta = comparison
            t += f"Recent average changed from {earlier:.1f} °C to {recent:.1f} °C ({delta:+.1f} °C). "
        if A["temp_now"] >= th["engine_temp_critical_c"]:
            t += "This is above the critical limit - stop and let the engine cool. "
        elif A["temp_now"] >= th["engine_temp_warn_c"]:
            t += f"This is above your {th['engine_temp_warn_c']:.0f} °C warning threshold. High engine load or hot weather may contribute; monitor the trend and check the cooling system if it keeps rising. "
        else:
            t += "This is within the normal operating band. "
        t += f"Average speed was {A['speed_mean']:.0f} km/h; driving mix: {A['mode_share']}. "
        if A["temp_trend"] == "rising":
            t += "A steady rise that does not follow the driving mix can indicate reduced cooling (coolant level, fan, thermostat) - worth checking."
        else:
            t += "Temperature changes here match driving load, so no cooling problem is visible in the data."
        return t + src
    if any(k in q for k in ["fuel", "efficien", "mileage", "mpg", "km/l"]):
        if A["eff_change_pct"] is None:
            return "Not enough moving data yet to compare fuel efficiency." + src
        t = (f"Efficiency was **{A['eff_a']:.1f} km/l** in the first half of the window and **{A['eff_b']:.1f} km/l** in the second half "
             f"(**{A['eff_change_pct']:+.1f} %**). ")
        t += ("That is a meaningful drop. Efficiency also falls with traffic and hard acceleration, so compare equal driving modes before blaming the engine. "
               if A["eff_change_pct"] < -10 else "No significant drop is visible. ")
        return t + f"Fuel level is {df.fuel_level_pct.iloc[-1]:.1f} %." + src
    if any(k in q for k in ["batter", "volt", "charg", "alternator"]):
        comparison = compare_periods(df, "battery_voltage_v")
        change_text = ""
        if comparison:
            earlier, recent, delta = comparison
            change_text = f" Recent average changed from {earlier:.2f} V to {recent:.2f} V ({delta:+.2f} V)."
        return (f"Battery/charging voltage averages **{A['batt_mean']:.2f} V** (minimum {A['batt_min']:.2f} V). Condition: **{A['batt_status']}**."
                f"{change_text} Healthy charging is about {th['battery_low_v']:.1f}-{th['battery_high_v']:.1f} V while running." + src)
    if any(k in q for k in ["compar", "city", "highway"]):
        m = df.tail(600)
        m = m[m.speed_kmh > 5].groupby("driving_mode").agg(speed=("speed_kmh", "mean"), rpm=("rpm", "mean"), eff=("fuel_efficiency_kmpl", "mean"), temp=("engine_temp_c", "mean"))
        if not {"city", "highway"} <= set(m.index):
            return f"I need both city and highway driving in the data. So far I have: {', '.join(m.index) or 'none'}. Keep the simulation running." + src
        c, h = m.loc["city"], m.loc["highway"]
        return (f"**City:** {c.speed:.0f} km/h, {c.rpm:.0f} RPM, {c.eff:.1f} km/l, {c.temp:.1f} °C.\n\n"
                f"**Highway:** {h.speed:.0f} km/h, {h.rpm:.0f} RPM, {h.eff:.1f} km/l, {h.temp:.1f} °C.\n\n"
                f"Highway efficiency is {(h.eff - c.eff) / c.eff * 100:+.0f} % versus city." + src)
    if any(k in q for k in ["speed", "accel", "brak", "driving"]):
        comparison = compare_periods(df, "speed_kmh")
        change_text = ""
        if comparison:
            earlier, recent, delta = comparison
            change_text = f" Average speed changed from {earlier:.1f} to {recent:.1f} km/h ({delta:+.1f} km/h)."
        return (f"Average speed {A['speed_mean']:.0f} km/h, top speed {A['speed_max']:.0f} km/h. Strongest acceleration {A['accel_max']:.2f} m/s², "
                f"hardest braking {A['decel_max']:.2f} m/s². Driving mix: {A['mode_share']}.{change_text}" + src)
    r = df.iloc[-1]
    alerts = get_alerts(r, th)
    alert_text = "; ".join(message for _, message in alerts) if alerts else "No active alerts."
    return (f"**Current vehicle health: {status_of(alerts)}.** Engine temperature {r.engine_temp_c:.1f} °C; "
            f"battery {r.battery_voltage_v:.2f} V; fuel {r.fuel_level_pct:.1f} %; "
            f"speed {r.speed_kmh:.0f} km/h; {int(r.rpm)} RPM. {alert_text}" + src)
