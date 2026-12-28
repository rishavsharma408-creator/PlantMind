"""Local copper-line process simulator with separate telemetry and truth."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import random
from typing import Any


FAULTS: dict[str, dict[str, Any]] = {
    "crusher_bearing_wear": {
        "label": "Primary crusher · bearing wear",
        "area": "Crusher",
        "equipment": "CR-101",
        "line_specific": False,
    },
    "primary_feeder_blockage": {
        "label": "Primary crusher · feeder blockage",
        "area": "Crusher",
        "equipment": "FD-101",
        "line_specific": False,
    },
    "secondary_crusher_bearing_wear": {
        "label": "Concentrator · secondary crusher bearing wear",
        "area": "Concentrator",
        "equipment": "CR-Lx-201",
        "line_specific": True,
    },
    "flotation_air_loss": {
        "label": "Concentrator · flotation air loss",
        "area": "Concentrator",
        "equipment": "FL-Lx-301",
        "line_specific": True,
    },
    "reagent_underfeed": {
        "label": "Concentrator · reagent underfeed",
        "area": "Concentrator",
        "equipment": "RP-Lx-301",
        "line_specific": True,
    },
    "furnace_blower_degradation": {
        "label": "Furnace · process-air blower degradation",
        "area": "Furnace",
        "equipment": "BL-401",
        "line_specific": False,
    },
    "baghouse_fouling": {
        "label": "Furnace · filter / baghouse fouling",
        "area": "Furnace",
        "equipment": "BF-402",
        "line_specific": False,
    },
    "cooling_pump_degradation": {
        "label": "Furnace · cooling-water pump degradation",
        "area": "Furnace",
        "equipment": "PU-403",
        "line_specific": False,
    },
    "electrolyte_pump_degradation": {
        "label": "Refinery · electrolyte pump degradation",
        "area": "Refinery",
        "equipment": "PU-501",
        "line_specific": False,
    },
    "rectifier_current_imbalance": {
        "label": "Refinery · rectifier current imbalance",
        "area": "Refinery",
        "equipment": "REC-501",
        "line_specific": False,
    },
    "acid_sensor_drift": {
        "label": "Refinery · acid-concentration sensor drift",
        "area": "Refinery",
        "equipment": "AIT-503",
        "line_specific": False,
    },
}


TAG_UNITS: dict[str, str] = {
    "CRS.FEED_RATE_TPH": "t/h",
    "CRS.TRANSFER_BELT_RATE_TPH": "t/h",
    "CRS.MTR101.CURRENT_PCT": "% rated",
    "CRS.MTR101.BEARING_TEMP_C": "deg C",
    "CRS.MTR101.VIBRATION_MMS": "mm/s",
    "CRS.LUBE_PRESSURE_KPA": "kPa",
    "CRS.DISCHARGE_SIZE_MM": "mm",
    "FUR.CONCENTRATE_FEED_TPH": "t/h",
    "FUR.TEMPERATURE_C": "deg C",
    "FUR.BLOWER_FLOW_PCT": "% nominal",
    "FUR.BLOWER_CURRENT_PCT": "% rated",
    "FUR.FILTER_DP_KPA": "kPa",
    "FUR.OFFGAS_DRAFT_PCT": "% nominal",
    "FUR.COOLING_FLOW_M3H": "m3/h",
    "FUR.COOLING_RETURN_TEMP_C": "deg C",
    "FUR.ANODE_COPPER_TPH": "t/h",
    "REF.RECTIFIER_CURRENT_PCT": "% nominal",
    "REF.RECTIFIER_IMBALANCE_PCT": "%",
    "REF.ELECTROLYTE_FLOW_M3H": "m3/h",
    "REF.ACID_CONC_MEASURED_GL": "g/L",
    "REF.CELL_TEMP_C": "deg C",
    "REF.ACID_MIST_FAN_CURRENT_PCT": "% rated",
    "REF.CATHODE_RATE_TPH": "t/h",
    "REF.CATHODE_PURITY_PCT": "%",
    "LINE.ORE_FEED_TPH": "t/h",
    "LINE.CONCENTRATE_TPH": "t/h",
    "LINE.ANODE_COPPER_TPH": "t/h",
    "LINE.CATHODE_COPPER_TPH": "t/h",
}
for _line in range(1, 4):
    _prefix = f"CONC.L{_line}"
    TAG_UNITS.update({
        f"{_prefix}.FEEDER_RATE_TPH": "t/h",
        f"{_prefix}.CRUSHER_CURRENT_PCT": "% rated",
        f"{_prefix}.CRUSHER_VIBRATION_MMS": "mm/s",
        f"{_prefix}.PRODUCT_SIZE_MM": "mm",
        f"{_prefix}.SLURRY_FLOW_M3H": "m3/h",
        f"{_prefix}.FLOTATION_AIR_PCT": "% nominal",
        f"{_prefix}.REAGENT_FEED_PCT": "% nominal",
        f"{_prefix}.CELL_LEVEL_PCT": "%",
        f"{_prefix}.RECOVERY_PCT": "%",
        f"{_prefix}.CONCENTRATE_GRADE_PCT": "% Cu",
        f"{_prefix}.TAILINGS_CU_PCT": "% Cu",
        f"{_prefix}.CONCENTRATE_RATE_TPH": "t/h",
    })


class CopperLineSimulator:
    """A small, deterministic-seed dynamic process model.

    Only telemetry and native alarms are exposed through `telemetry_rows` and
    `alarm_rows`. Injected-fault identity and timing remain in `truth_rows`, a
    separate evaluation stream that a future read-only controller must not use.
    """

    def __init__(self, seed: int = 17) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.started_at = datetime.now(timezone.utc).replace(microsecond=0)
        self.elapsed_minutes = 0
        self.telemetry_rows: list[dict[str, Any]] = []
        self.alarm_rows: list[dict[str, Any]] = []
        self.truth_rows: list[dict[str, Any]] = []
        self.active_fault: dict[str, Any] | None = None
        self._alarm_active: dict[str, dict[str, Any]] = {}
        self.step()

    def inject_fault(self, fault_id: str, *, severity: float = 0.7, line: int | None = None) -> None:
        if self.active_fault is not None:
            raise ValueError("Clear the active fault before injecting another in v1.")
        if fault_id not in FAULTS:
            raise ValueError(f"Unknown fault: {fault_id}")
        if FAULTS[fault_id]["line_specific"] and line not in {1, 2, 3}:
            raise ValueError("Concentrator faults require target line 1, 2, or 3.")
        if not FAULTS[fault_id]["line_specific"]:
            line = None
        fault = {
            "fault_id": fault_id,
            "area": FAULTS[fault_id]["area"],
            "equipment": FAULTS[fault_id]["equipment"].replace("Lx", f"L{line}") if line else FAULTS[fault_id]["equipment"],
            "line": line,
            "severity": min(1.0, max(0.1, float(severity))),
            "start_minute": self.elapsed_minutes,
            "end_minute": None,
        }
        self.active_fault = fault
        self.truth_rows.append(dict(fault))

    def clear_fault(self) -> None:
        if self.active_fault is None:
            return
        self.active_fault["end_minute"] = self.elapsed_minutes
        for truth in reversed(self.truth_rows):
            if truth["end_minute"] is None and truth["start_minute"] == self.active_fault["start_minute"]:
                truth["end_minute"] = self.elapsed_minutes
                break
        self.active_fault = None

    def step(self) -> dict[str, Any]:
        """Advance one simulated minute and return the new telemetry row."""
        self.elapsed_minutes += 1
        t = self.elapsed_minutes
        fault = self.active_fault or {}
        fault_id = fault.get("fault_id")
        severity = float(fault.get("severity", 0.0))
        fault_line = fault.get("line")

        def active(key: str, line: int | None = None) -> bool:
            return fault_id == key and (line is None or fault_line == line)

        ore_grade = 0.009 + 0.00025 * math.sin(t / 27.0) + self.rng.gauss(0.0, 0.00008)
        ore_feed = 96.0 + 2.8 * math.sin(t / 13.0) + self.rng.gauss(0.0, 0.8)
        if active("primary_feeder_blockage"):
            ore_feed *= 1.0 - 0.72 * severity
        crusher_factor = 1.0
        crusher_current = 78.0 + 2.0 * math.sin(t / 9.0) + self.rng.gauss(0.0, 0.8)
        crusher_temp = 62.0 + 1.2 * math.sin(t / 19.0) + self.rng.gauss(0.0, 0.4)
        crusher_vibration = 2.2 + self.rng.gauss(0.0, 0.15)
        lube_pressure = 420.0 + self.rng.gauss(0.0, 3.0)
        discharge_size = 24.0 + self.rng.gauss(0.0, 0.8)
        if active("crusher_bearing_wear"):
            crusher_factor -= 0.22 * severity
            crusher_current += 18.0 * severity
            crusher_temp += 25.0 * severity
            crusher_vibration += 5.0 * severity
            lube_pressure -= 35.0 * severity
            discharge_size += 5.0 * severity
        ore_feed *= crusher_factor
        transfer_rate = max(0.0, ore_feed * (0.985 + self.rng.gauss(0.0, 0.004)))

        line_rows: list[dict[str, float]] = []
        line_feed_weights = [0.335, 0.333, 0.332]
        for line in range(1, 4):
            prefix = f"CONC.L{line}"
            feed = transfer_rate * line_feed_weights[line - 1]
            current = 71.0 + self.rng.gauss(0.0, 1.0)
            vibration = 2.0 + self.rng.gauss(0.0, 0.12)
            product_size = 0.75 + self.rng.gauss(0.0, 0.04)
            air_pct = 96.0 + self.rng.gauss(0.0, 1.2)
            reagent_pct = 100.0 + self.rng.gauss(0.0, 1.0)
            cell_level = 55.0 + 2.0 * math.sin((t + line * 4) / 10.0) + self.rng.gauss(0.0, 0.5)
            recovery = 89.0 + 0.7 * math.sin((t + line) / 20.0) + self.rng.gauss(0.0, 0.25)
            if active("secondary_crusher_bearing_wear", line):
                feed *= 1.0 - 0.18 * severity
                current += 16.0 * severity
                vibration += 4.4 * severity
                product_size += 0.45 * severity
            if active("flotation_air_loss", line):
                air_pct *= 1.0 - 0.62 * severity
                recovery -= 17.0 * severity
            if active("reagent_underfeed", line):
                reagent_pct *= 1.0 - 0.65 * severity
                recovery -= 14.0 * severity
            recovery = min(97.0, max(20.0, recovery))
            grade = 25.0 + 0.4 * math.sin(t / 29.0) - max(0.0, 88.0 - recovery) * 0.035
            concentrate_rate = feed * ore_grade * (recovery / 100.0) / (grade / 100.0)
            tailings_cu = max(0.05, (1.0 - recovery / 100.0) * ore_grade * 100.0)
            slurry_flow = feed * 1.7 + self.rng.gauss(0.0, 1.5)
            values = {
                f"{prefix}.FEEDER_RATE_TPH": feed,
                f"{prefix}.CRUSHER_CURRENT_PCT": current,
                f"{prefix}.CRUSHER_VIBRATION_MMS": vibration,
                f"{prefix}.PRODUCT_SIZE_MM": product_size,
                f"{prefix}.SLURRY_FLOW_M3H": slurry_flow,
                f"{prefix}.FLOTATION_AIR_PCT": air_pct,
                f"{prefix}.REAGENT_FEED_PCT": reagent_pct,
                f"{prefix}.CELL_LEVEL_PCT": cell_level,
                f"{prefix}.RECOVERY_PCT": recovery,
                f"{prefix}.CONCENTRATE_GRADE_PCT": grade,
                f"{prefix}.TAILINGS_CU_PCT": tailings_cu,
                f"{prefix}.CONCENTRATE_RATE_TPH": concentrate_rate,
            }
            line_rows.append(values)

        concentrate_rate = sum(
            line_row[f"CONC.L{line_number}.CONCENTRATE_RATE_TPH"]
            for line_number, line_row in enumerate(line_rows, start=1)
        )
        copper_in_concentrate = concentrate_rate * 0.25
        furnace_feed = concentrate_rate

        blower_flow = 100.0 + self.rng.gauss(0.0, 1.2)
        blower_current = 78.0 + self.rng.gauss(0.0, 1.0)
        filter_dp = 1.35 + 0.06 * math.sin(t / 17.0) + self.rng.gauss(0.0, 0.025)
        offgas_draft = 96.0 + self.rng.gauss(0.0, 1.1)
        cooling_flow = 115.0 + self.rng.gauss(0.0, 2.0)
        cooling_return_temp = 34.0 + self.rng.gauss(0.0, 0.5)
        furnace_temp = 1220.0 + 14.0 * math.sin(t / 31.0) + self.rng.gauss(0.0, 2.0)
        furnace_capacity = 1.0
        if active("furnace_blower_degradation"):
            blower_flow *= 1.0 - 0.58 * severity
            blower_current += 18.0 * severity
            offgas_draft *= 1.0 - 0.35 * severity
            furnace_temp -= 75.0 * severity
            furnace_capacity -= 0.28 * severity
        if active("baghouse_fouling"):
            filter_dp += 2.8 * severity
            blower_current += 12.0 * severity
            offgas_draft *= 1.0 - 0.25 * severity
            furnace_capacity -= 0.20 * severity
        if active("cooling_pump_degradation"):
            cooling_flow *= 1.0 - 0.60 * severity
            cooling_return_temp += 18.0 * severity
            furnace_temp += 55.0 * severity
            furnace_capacity -= 0.25 * severity
        furnace_feed = max(0.0, furnace_feed * max(0.35, furnace_capacity))
        anode_copper = copper_in_concentrate * max(0.0, 0.96 * furnace_capacity)

        rectifier_current = 100.0 + self.rng.gauss(0.0, 0.8)
        rectifier_imbalance = 1.5 + self.rng.gauss(0.0, 0.25)
        electrolyte_flow = 120.0 + self.rng.gauss(0.0, 2.2)
        acid_true = 165.0 + 1.3 * math.sin(t / 41.0) + self.rng.gauss(0.0, 0.6)
        acid_measured = acid_true + self.rng.gauss(0.0, 0.8)
        cell_temp = 58.0 + 1.1 * math.sin(t / 23.0) + self.rng.gauss(0.0, 0.3)
        mist_fan_current = 76.0 + self.rng.gauss(0.0, 1.0)
        refinery_factor = 1.0
        purity = 99.99 + self.rng.gauss(0.0, 0.002)
        if active("electrolyte_pump_degradation"):
            electrolyte_flow *= 1.0 - 0.62 * severity
            cell_temp += 9.0 * severity
            refinery_factor -= 0.22 * severity
            purity -= 0.045 * severity
        if active("rectifier_current_imbalance"):
            rectifier_current *= 1.0 - 0.18 * severity
            rectifier_imbalance += 22.0 * severity
            refinery_factor -= 0.20 * severity
            purity -= 0.035 * severity
        if active("acid_sensor_drift"):
            acid_measured += 35.0 * severity
        cathode_rate = max(0.0, anode_copper * max(0.4, refinery_factor) * 0.995)

        timestamp = (self.started_at + timedelta(minutes=t)).isoformat()
        row: dict[str, Any] = {
            "timestamp_utc": timestamp,
            "simulation_minute": t,
            "CRS.FEED_RATE_TPH": ore_feed,
            "CRS.TRANSFER_BELT_RATE_TPH": transfer_rate,
            "CRS.MTR101.CURRENT_PCT": crusher_current,
            "CRS.MTR101.BEARING_TEMP_C": crusher_temp,
            "CRS.MTR101.VIBRATION_MMS": crusher_vibration,
            "CRS.LUBE_PRESSURE_KPA": lube_pressure,
            "CRS.DISCHARGE_SIZE_MM": discharge_size,
            "FUR.CONCENTRATE_FEED_TPH": furnace_feed,
            "FUR.TEMPERATURE_C": furnace_temp,
            "FUR.BLOWER_FLOW_PCT": blower_flow,
            "FUR.BLOWER_CURRENT_PCT": blower_current,
            "FUR.FILTER_DP_KPA": filter_dp,
            "FUR.OFFGAS_DRAFT_PCT": offgas_draft,
            "FUR.COOLING_FLOW_M3H": cooling_flow,
            "FUR.COOLING_RETURN_TEMP_C": cooling_return_temp,
            "FUR.ANODE_COPPER_TPH": anode_copper,
            "REF.RECTIFIER_CURRENT_PCT": rectifier_current,
            "REF.RECTIFIER_IMBALANCE_PCT": rectifier_imbalance,
            "REF.ELECTROLYTE_FLOW_M3H": electrolyte_flow,
            "REF.ACID_CONC_MEASURED_GL": acid_measured,
            "REF.CELL_TEMP_C": cell_temp,
            "REF.ACID_MIST_FAN_CURRENT_PCT": mist_fan_current,
            "REF.CATHODE_RATE_TPH": cathode_rate,
            "REF.CATHODE_PURITY_PCT": purity,
            "LINE.ORE_FEED_TPH": ore_feed,
            "LINE.CONCENTRATE_TPH": concentrate_rate,
            "LINE.ANODE_COPPER_TPH": anode_copper,
            "LINE.CATHODE_COPPER_TPH": cathode_rate,
        }
        for line_values in line_rows:
            row.update(line_values)
        self.telemetry_rows.append(row)
        self._update_alarms(row)
        return dict(row)

    def _update_alarms(self, row: dict[str, Any]) -> None:
        t = int(row["simulation_minute"])
        now = row["timestamp_utc"]
        line_conditions = [
            (f"conc_l{line}_vibration", row[f"CONC.L{line}.CRUSHER_VIBRATION_MMS"] > 4.8,
             "Concentrator PLC", "analog_limit", "CONC_CRUSHER_VIB_HIGH", f"CONC.L{line}.CRUSHER_VIBRATION_MMS", 4.8)
            for line in range(1, 4)
        ]
        line_conditions.extend([
            (f"conc_l{line}_air_low", row[f"CONC.L{line}.FLOTATION_AIR_PCT"] < 75.0,
             "Concentrator PLC", "analog_limit", "FLOTATION_AIR_LOW", f"CONC.L{line}.FLOTATION_AIR_PCT", 75.0)
            for line in range(1, 4)
        ])
        line_conditions.extend([
            (f"conc_l{line}_reagent_low", row[f"CONC.L{line}.REAGENT_FEED_PCT"] < 75.0,
             "Concentrator PLC", "analog_limit", "REAGENT_FEED_LOW", f"CONC.L{line}.REAGENT_FEED_PCT", 75.0)
            for line in range(1, 4)
        ])
        conditions = [
            ("crusher_vibration", row["CRS.MTR101.VIBRATION_MMS"] > 5.0,
             "Crusher motor protection relay", "protection_relay", "MPR_CR101_VIB_WARN", "CRS.MTR101.VIBRATION_MMS", 5.0),
            ("crusher_feed_low", row["CRS.FEED_RATE_TPH"] < 50.0,
             "Crusher PLC", "analog_limit", "CRS_FEED_RATE_LOW", "CRS.FEED_RATE_TPH", 50.0),
            *line_conditions,
            ("furnace_blower_flow", row["FUR.BLOWER_FLOW_PCT"] < 70.0,
             "Furnace DCS", "priority_state", "FUR_BLOWER_FLOW_LOW", "FUR.BLOWER_FLOW_PCT", 70.0),
            ("furnace_filter_dp", row["FUR.FILTER_DP_KPA"] > 2.4,
             "Furnace DCS", "priority_state", "FUR_FILTER_DP_HIGH", "FUR.FILTER_DP_KPA", 2.4),
            ("furnace_cooling_flow", row["FUR.COOLING_FLOW_M3H"] < 70.0,
             "Furnace DCS", "priority_state", "FUR_COOL_WATER_FLOW_LOW", "FUR.COOLING_FLOW_M3H", 70.0),
            ("refinery_electrolyte_flow", row["REF.ELECTROLYTE_FLOW_M3H"] < 75.0,
             "Refinery tankhouse control system", "priority_state", "REF_ELECTROLYTE_FLOW_LOW", "REF.ELECTROLYTE_FLOW_M3H", 75.0),
            ("refinery_rectifier_imbalance", row["REF.RECTIFIER_IMBALANCE_PCT"] > 10.0,
             "Refinery tankhouse control system", "priority_state", "REF_RECTIFIER_IMBALANCE_HIGH", "REF.RECTIFIER_IMBALANCE_PCT", 10.0),
            ("refinery_purity", row["REF.CATHODE_PURITY_PCT"] < 99.95,
             "Refinery laboratory / quality system", "lab_result", "REF_CATHODE_PURITY_OOS", "REF.CATHODE_PURITY_PCT", 99.95),
            ("refinery_acid_sensor_high", row["REF.ACID_CONC_MEASURED_GL"] > 185.0,
             "Refinery laboratory / quality system", "lab_result", "REF_ACID_CONC_HIGH", "REF.ACID_CONC_MEASURED_GL", 185.0),
        ]
        current_keys = set()
        for key, condition, source, source_format, native_code, tag, limit in conditions:
            if not condition:
                continue
            current_keys.add(key)
            if key in self._alarm_active:
                continue
            value = float(row[tag])
            if source_format == "protection_relay":
                native = {"relay_id": "MPR-CR101", "trip_code": "VIB_WARN", "phase": "warning", "measured": value}
            elif source_format == "analog_limit":
                native = {
                    "point": tag,
                    "limit_type": "HIGH" if value > limit else "LOW",
                    "reading": value,
                    "setpoint": limit,
                    "quality": "GOOD",
                }
            elif source_format == "priority_state":
                native = {"point_id": tag, "alarm_state": "HIGH" if value > limit else "LOW", "priority": "P2", "value": value, "limit": limit}
            else:
                native = {"sample_id": f"LAB-{t:07d}", "analyte": "cathode copper purity", "result": value, "unit": "%", "specification_min": limit}
            event = {
                "alarm_id": f"ALM-{t:07d}-{native_code}",
                "timestamp_utc": now,
                "simulation_minute": t,
                "area": "Concentrator" if key.startswith("conc_") else (
                    "Furnace" if key.startswith("furnace_") else (
                        "Refinery" if key.startswith("refinery_") else "Crusher"
                    )
                ),
                "source_system": source,
                "source_format": source_format,
                "native_code": native_code,
                "severity": "warning" if source_format == "protection_relay" else ("major" if source_format in {"priority_state", "lab_result"} else "warning"),
                "state": "active",
                "message": f"{tag} crossed its simulated alarm limit ({value:.3f}, limit {limit:.3f}).",
                "tags": [tag],
                "native_payload": native,
            }
            self.alarm_rows.append(event)
            self._alarm_active[key] = event

        for key in list(self._alarm_active):
            if key in current_keys:
                continue
            original = self._alarm_active.pop(key)
            self.alarm_rows.append({
                **original,
                "timestamp_utc": now,
                "simulation_minute": t,
                "state": "cleared",
                "message": original["message"] + " Condition cleared.",
            })

    def telemetry_csv(self) -> bytes:
        """Controller-readable measurements only; fault truth is excluded."""
        if not self.telemetry_rows:
            return b""
        keys = list(self.telemetry_rows[0])
        lines = [",".join(keys)]
        for row in self.telemetry_rows:
            fields = []
            for key in keys:
                value = row.get(key, "")
                text = str(value)
                if any(ch in text for ch in ',"\n'):
                    text = '"' + text.replace('"', '""') + '"'
                fields.append(text)
            lines.append(",".join(fields))
        return ("\n".join(lines) + "\n").encode("utf-8")
