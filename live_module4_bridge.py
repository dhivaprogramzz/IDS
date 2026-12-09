"""Continuously infer Module III live-window CSVs and write Module IV results."""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import signal
import tempfile
import time
from typing import Any
import uuid

import joblib
import numpy as np
import pandas as pd

from src.threat_analysis import (
    BehavioralThreatAnalyzer,
    ThreatAnalysisConfig,
    ThreatAnalyzer,
)


LOGGER = logging.getLogger("live_module4")
WINDOW_PATTERN = re.compile(r"^window_(\d+)_(\d{8}_\d{6})\.csv$")
MODULE3_RULE_KEYS = ("portscan", "dos", "bruteforce", "web_attack")
MODULE3_ATTACK_LABELS = {
    "portscan": "Port Scan",
    "dos": "DoS",
    "bruteforce": "Brute Force",
    "web_attack": "Web Attack",
}
MAX_OUTPUT_RECORDS = 1000
STATUS_MATCH_TOLERANCE_SECONDS = 30


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _file_key(path: Path) -> tuple[int, str]:
    return path.stat().st_mtime_ns, path.name


def _atomic_json_write(path: Path, payload: Any, create_parent: bool = True) -> None:
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.parent.is_dir():
        raise FileNotFoundError(f"Output directory is unavailable: {path.parent}")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(payload, output_file, indent=2, ensure_ascii=False, allow_nan=False)
            output_file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def _default_shared_output() -> Path:
    candidates = (
        Path("/mnt/hgfs/IDS_Shared/threat_analysis.json"),
        Path(r"D:\FYP\IDS_Shared\threat_analysis.json"),
    )
    for candidate in candidates:
        if candidate.parent.is_dir():
            return candidate
    raise FileNotFoundError(
        "The shared dashboard folder was not found. Expected "
        "/mnt/hgfs/IDS_Shared or D:\\FYP\\IDS_Shared; refusing to write to a "
        "local file that the dashboard may not read."
    )


class LiveModule4Bridge:
    """Consume only new Module III windows and preserve model/rule evidence."""

    def __init__(
        self,
        project_root: Path,
        input_dir: Path,
        status_file: Path,
        output_file: Path,
        window_size: int = 20,
    ) -> None:
        self.project_root = project_root.resolve()
        self.input_dir = input_dir
        self.status_file = status_file
        self.output_file = output_file
        self.results_dir = self.project_root / "results"
        self.state_file = self.results_dir / "module4" / "live_bridge_state.json"
        self.health_file = self.results_dir / "module4" / "live_bridge_health.json"
        self.lock_file = self.results_dir / "module4" / "live_bridge.lock"
        self.analyzer = ThreatAnalyzer(ThreatAnalysisConfig(window_size=window_size))
        self.stable_signatures: dict[str, tuple[int, int]] = {}
        self.empty_signatures: dict[str, tuple[int, int]] = {}
        self.retry_after: dict[str, float] = {}
        self.last_error: str | None = None
        self.last_successful_update: str | None = None
        self._last_health_write = 0.0
        self._last_discovered_name: str | None = None
        self.behavior_history: list[dict[str, Any]] = []
        self.pending_behavior_history: dict[str, Any] | None = None

        models_dir = self.project_root / "models"
        self.model = joblib.load(models_dir / "final_model.pkl")
        self.label_encoder = joblib.load(models_dir / "label_encoder.pkl")
        self.imputer = joblib.load(models_dir / "imputer.pkl")
        self.selected_features = _read_json(models_dir / "selected_features.json")
        self.input_features = _read_json(models_dir / "input_features.json")
        self.imputer_features = _read_json(models_dir / "imputer_features.json")

        if not isinstance(self.selected_features, list) or not self.selected_features:
            raise ValueError("models/selected_features.json must contain a non-empty list")
        if not isinstance(self.input_features, list) or not isinstance(self.imputer_features, list):
            raise ValueError("Saved Module 1 feature metadata must be lists")
        if self.input_features != self.imputer_features:
            raise ValueError(
                "Saved imputer feature order does not match the saved Module 1 input feature order"
            )
        if self.imputer.n_features_in_ != len(self.imputer_features):
            raise ValueError("Saved imputer feature count does not match imputer_features.json")
        if any(name not in self.input_features for name in self.selected_features):
            raise ValueError("Selected features are not a subset of input_features.json")
        if any(name not in self.imputer_features for name in self.selected_features):
            raise ValueError("A selected feature is absent from imputer_features.json")
        if getattr(self.model, "n_features_in_", None) != len(self.selected_features):
            raise ValueError("Saved model feature count does not match selected_features.json")

        expected_classes = np.arange(len(self.label_encoder.classes_))
        model_classes = np.asarray(getattr(self.model, "classes_", []), dtype=int)
        if not np.array_equal(model_classes, expected_classes):
            raise ValueError("Saved model classes do not align with the label encoder")

        self.imputer_medians = dict(
            zip(self.imputer_features, np.asarray(self.imputer.statistics_, dtype=float))
        )
        self.processed_windows: dict[str, dict[str, Any]] = {}
        self.baseline_window_key = self._load_or_initialize_state()
        self.behavior_analyzer = BehavioralThreatAnalyzer(history=self.behavior_history)

    def _live_window_files(self) -> list[Path]:
        if not self.input_dir.is_dir():
            return []
        files = []
        for path in self.input_dir.glob("window_*.csv"):
            if not path.is_file():
                continue
            if WINDOW_PATTERN.fullmatch(path.name) is None:
                LOGGER.warning("Ignoring CSV with unsupported window name: %s", path.name)
                continue
            files.append(path)
        return sorted(files, key=self._window_sort_key)

    @staticmethod
    def _window_sort_key(path: Path) -> tuple[datetime, int, str]:
        window_number, timestamp = LiveModule4Bridge._parse_window_file(path)
        return timestamp, window_number, path.name

    def _load_or_initialize_state(self) -> tuple[datetime, int, str]:
        existing = self._live_window_files()
        state: dict[str, Any] = {}
        if self.state_file.exists():
            state = _read_json(self.state_file)
            if not isinstance(state, dict):
                raise ValueError(f"Invalid live bridge state file: {self.state_file}")
            processed = state.get("processed_windows", {})
            if not isinstance(processed, dict):
                raise ValueError(f"Invalid processed_windows in state file: {self.state_file}")
            self.processed_windows = {
                str(name): details
                for name, details in processed.items()
                if isinstance(details, dict)
            }
            stored_behavior_history = state.get("behavior_history", [])
            if isinstance(stored_behavior_history, list):
                self.behavior_history = [
                    item
                    for item in stored_behavior_history
                    if isinstance(item, dict)
                    and isinstance(item.get("metrics"), dict)
                ][-5:]
            self.last_successful_update = state.get("last_successful_update")
            baseline = state.get("baseline_window_key")
            if isinstance(baseline, dict):
                try:
                    return (
                        datetime.fromisoformat(str(baseline["timestamp"])),
                        int(baseline["window"]),
                        str(baseline["filename"]),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid baseline_window_key in {self.state_file}") from exc

            # Migrate the old mtime cursor into a chronological filename baseline.
            cursor_mtime_ns = int(state.get("cursor_mtime_ns", -1))
            cursor_filename = str(state.get("cursor_filename", ""))
            if cursor_mtime_ns >= 0:
                cursor_path = self.input_dir / cursor_filename
                if WINDOW_PATTERN.fullmatch(cursor_filename):
                    baseline_key = self._window_sort_key(cursor_path)
                else:
                    baseline_key = (
                        self._window_sort_key(existing[-1])
                        if existing
                        else (datetime.now(), -1, "")
                    )
                self.processed_windows.setdefault(cursor_filename, {
                    "mtime_ns": cursor_mtime_ns,
                    "migrated_from_cursor": True,
                })
                state["baseline_window_key"] = {
                    "timestamp": baseline_key[0].isoformat(),
                    "window": baseline_key[1],
                    "filename": baseline_key[2],
                }
                state["processed_windows"] = self.processed_windows
                state["behavior_history"] = self.behavior_history
                _atomic_json_write(self.state_file, state)
                return baseline_key

        baseline = (
            self._window_sort_key(existing[-1])
            if existing
            else (datetime.now(), -1, "")
        )
        _atomic_json_write(
            self.state_file,
            {
                "baseline_window_key": {
                    "timestamp": baseline[0].isoformat(),
                    "window": baseline[1],
                    "filename": baseline[2],
                },
                "processed_windows": self.processed_windows,
                "behavior_history": self.behavior_history,
                "initialized_at": _utc_now(),
                "startup_policy": (
                    "Existing windows are treated as history; only files newer than "
                    "the startup baseline are eligible."
                ),
            },
        )
        if existing:
            LOGGER.info(
                "Startup baseline set to newest existing CSV %s; skipping %d pre-existing window(s).",
                existing[-1].name,
                len(existing),
            )
        else:
            LOGGER.info("No existing Module III windows; waiting for windows newer than startup.")
        return baseline

    def _save_processed_window(
        self,
        path: Path,
        expected_signature: tuple[int, int],
    ) -> None:
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != expected_signature:
            raise RuntimeError(
                f"CSV window changed while being processed: {path.name}; it remains pending."
            )
        processed_windows = dict(self.processed_windows)
        processed_windows[path.name] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "processed_at": _utc_now(),
        }
        last_successful_update = processed_windows[path.name]["processed_at"]
        _atomic_json_write(
            self.state_file,
            {
                "baseline_window_key": {
                    "timestamp": self.baseline_window_key[0].isoformat(),
                    "window": self.baseline_window_key[1],
                    "filename": self.baseline_window_key[2],
                },
                "processed_windows": processed_windows,
                "behavior_history": self.behavior_analyzer.history_with(
                    self.pending_behavior_history
                ),
                "last_successful_update": last_successful_update,
            },
        )
        if self.pending_behavior_history is not None:
            self.behavior_analyzer.commit(self.pending_behavior_history)
            self.pending_behavior_history = None
        self.processed_windows = processed_windows
        self.last_successful_update = last_successful_update

    def _write_health(self, state: str, error: str | None = None) -> None:
        self.last_error = error
        payload = {
            "state": state,
            "pid": os.getpid(),
            "updated_at": _utc_now(),
            "newest_csv_discovered": self._last_discovered_name,
            "last_processed_window": (
                max(
                    self.processed_windows,
                    key=lambda name: self.processed_windows[name].get("processed_at", ""),
                )
                if self.processed_windows
                else None
            ),
            "last_successful_update": self.last_successful_update,
            "last_error": self.last_error,
            "output_file": str(self.output_file),
        }
        _atomic_json_write(self.health_file, payload)
        self._last_health_write = time.monotonic()

    @staticmethod
    def _parse_window_file(path: Path) -> tuple[int, datetime]:
        match = WINDOW_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(
                f"Unsupported Module III window filename {path.name!r}; expected "
                "window_<number>_YYYYMMDD_HHMMSS.csv"
            )
        window_number = int(match.group(1))
        file_timestamp = datetime.strptime(match.group(2), "%Y%m%d_%H%M%S")
        return window_number, file_timestamp

    def _matching_module3_evidence(
        self,
        window_number: int,
        file_timestamp: datetime,
    ) -> tuple[dict[str, Any], bool]:
        if not self.status_file.is_file():
            return (
                {
                    "status": "not_available",
                    "reason": f"Module III status file is missing: {self.status_file}",
                },
                False,
            )

        status = _read_json(self.status_file)
        if not isinstance(status, dict):
            raise ValueError(f"Module III status must be a JSON object: {self.status_file}")
        try:
            status_window = int(status.get("window"))
            status_timestamp = datetime.strptime(status["timestamp"], "%Y-%m-%d %H:%M:%S")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Module III status lacks a valid window/timestamp: {self.status_file}"
            ) from exc

        if status_window != window_number:
            return (
                {
                    "status": "not_available",
                    "reason": (
                        f"Status window {status_window} does not match CSV window "
                        f"{window_number}; rule evidence was not attached."
                    ),
                },
                False,
            )
        if abs((status_timestamp - file_timestamp).total_seconds()) > STATUS_MATCH_TOLERANCE_SECONDS:
            return (
                {
                    "status": "not_available",
                    "reason": (
                        "Module III status timestamp does not match this window CSV; "
                        "rule evidence was not attached."
                    ),
                },
                False,
            )

        rules = {key: status.get(key, {"detected": False}) for key in MODULE3_RULE_KEYS}
        fired = [
            name
            for name, evidence in rules.items()
            if isinstance(evidence, dict) and evidence.get("detected") is True
        ]
        detection = {
            "status": "ATTACK_DETECTED" if fired else "NO_ALERT",
            "window": status_window,
            "timestamp": status["timestamp"],
            "rules": rules,
            "fired_rules": fired,
        }
        return detection, bool(fired)

    def _prepare_model_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        actual_columns = list(frame.columns)
        if actual_columns != self.selected_features:
            missing = [name for name in self.selected_features if name not in actual_columns]
            unexpected = [name for name in actual_columns if name not in self.selected_features]
            raise ValueError(
                "Live window columns do not exactly match the saved selected-feature order. "
                f"Missing={missing}; unexpected={unexpected}; order_matches="
                f"{not missing and not unexpected and actual_columns == self.selected_features}"
            )

        try:
            prepared = frame.loc[:, self.selected_features].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Live window contains a non-numeric model feature") from exc
        prepared = prepared.replace([np.inf, -np.inf], np.nan)
        for feature in self.selected_features:
            prepared[feature] = prepared[feature].fillna(self.imputer_medians[feature])
        values = prepared.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Live window still contains NaN or infinite model features after imputation")
        return prepared

    @staticmethod
    def _rule_evidence_summary(
        rule_key: str,
        evidence: dict[str, Any],
    ) -> str:
        fields = {
            "portscan": (
                ("unique_ports", "unique destination ports"),
                ("syn_packets", "SYN packets"),
            ),
            "dos": (
                ("syn_packets", "SYN packets"),
                ("forward_packets", "forward packets"),
                ("protocols", "protocols"),
            ),
            "bruteforce": (
                ("failed_authentications", "failed SSH authentications"),
                ("service", "service"),
            ),
            "web_attack": (
                ("suspicious_requests", "suspicious requests"),
                ("indicators", "indicators"),
            ),
        }
        details = []
        for field, label in fields[rule_key]:
            value = evidence.get(field)
            if value is None or value == "" or value == []:
                continue
            if isinstance(value, list):
                value = ", ".join(str(item) for item in value)
            details.append(f"{value} {label}")
        for field, label in (("source_ip", "source IP"), ("target_ip", "target IP")):
            value = evidence.get(field)
            if value:
                details.append(f"{label} {value}")
        label = MODULE3_ATTACK_LABELS[rule_key]
        return f"{label}: {', '.join(details)}" if details else label

    @classmethod
    def _apply_rule_priority(
        cls,
        record: dict[str, Any],
        window_number: int,
    ) -> None:
        detection = record.get("module3_detection")
        if not isinstance(detection, dict):
            return

        if detection.get("status") is not None and detection.get("status") != "ATTACK_DETECTED":
            return

        rules = detection.get("rules", detection)
        if not isinstance(rules, dict):
            return
        evidence_window = detection.get("window", record.get("window"))
        if evidence_window is None:
            source_file = record.get("module3_window_file")
            if source_file is None:
                input_source = record.get("input_source")
                source_file = input_source if isinstance(input_source, str) else None
            if isinstance(source_file, str):
                match = WINDOW_PATTERN.fullmatch(Path(source_file).name)
                if match is not None:
                    evidence_window = int(match.group(1))
        if evidence_window is None:
            flow_id = record.get("flow_id")
            if isinstance(flow_id, str):
                match = re.match(r"^window_(\d+)_\d{8}_\d{6}-row-\d+$", flow_id)
                if match is not None:
                    evidence_window = int(match.group(1))
        try:
            if int(evidence_window) != window_number:
                return
        except (TypeError, ValueError):
            return

        fired_rules = [
            key
            for key in MODULE3_RULE_KEYS
            if isinstance(rules.get(key), dict)
            and rules[key].get("detected") is True
        ]
        if not fired_rules:
            return

        attack_labels = [MODULE3_ATTACK_LABELS[key] for key in fired_rules]
        evidence = [
            cls._rule_evidence_summary(key, rules[key])
            for key in fired_rules
        ]
        record["combined_predicted_class"] = ", ".join(attack_labels)
        record["rule_based_attack_types"] = attack_labels
        record["rule_based_alert"] = True
        current_status = record.get("combined_threat_status")
        if current_status not in ("HIGH", "CRITICAL"):
            record["combined_threat_status"] = "HIGH"
        record["combined_threat_reason"] = (
            "Module III rule-priority override for this matching live window: "
            + "; ".join(evidence)
        )

    def _infer_window(self, path: Path) -> list[dict[str, Any]]:
        window_number, file_timestamp = self._parse_window_file(path)
        frame = pd.read_csv(path)
        if frame.empty:
            LOGGER.info("Skipping empty live window %s.", path.name)
            return []

        prepared = self._prepare_model_features(frame)
        probabilities = np.asarray(self.model.predict_proba(prepared), dtype=float)
        if probabilities.shape != (len(prepared), len(self.label_encoder.classes_)):
            raise ValueError(
                f"Model returned unexpected probability shape {probabilities.shape} "
                f"for {len(prepared)} live flows"
            )
        if not np.isfinite(probabilities).all():
            raise ValueError("Model returned NaN or infinite prediction probabilities")

        detection, rule_alert = self._matching_module3_evidence(
            window_number,
            file_timestamp,
        )
        observation_timestamp = detection.get(
            "timestamp",
            file_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        )
        behavioral_threat, self.pending_behavior_history = (
            self.behavior_analyzer.analyze_window(
                frame.to_dict(orient="records"),
                window_number,
                str(observation_timestamp),
            )
        )
        class_names = [str(name) for name in self.label_encoder.classes_]
        results = []
        for row_index, row in prepared.iterrows():
            probability_row = probabilities[prepared.index.get_loc(row_index)]
            class_index = int(np.argmax(probability_row))
            class_name = class_names[class_index]
            confidence = float(probability_row[class_index])
            timestamp = str(observation_timestamp)
            analyzed_at = _utc_now()
            flow_id = f"live-{path.stem}-row-{prepared.index.get_loc(row_index) + 1}"
            features = {
                name: float(row[name])
                for name in self.selected_features
            }
            result = self.analyzer.analyze(
                {
                    "flow_id": flow_id,
                    "timestamp": timestamp,
                    "integration_source": "live_module3",
                    "input_source": {
                        "type": "live_module3",
                        "module": "Module III",
                        "window": window_number,
                        "window_file": path.name,
                        "row_number": int(prepared.index.get_loc(row_index)) + 1,
                        "observation_timestamp": timestamp,
                        "analyzed_at": analyzed_at,
                    },
                    "prediction": {
                        "class_index": class_index,
                        "class_name": class_name,
                        "confidence": confidence,
                        "probabilities": {
                            name: float(probability_row[index])
                            for index, name in enumerate(class_names)
                        },
                    },
                    "flow_metadata": {
                        "source_port": features.get("Source Port"),
                        "destination_port": features.get("Destination Port"),
                        "protocol": features.get("Protocol"),
                    },
                    "flow_features": features,
                    "module3_detection": detection,
                    "rule_based_alert": rule_alert,
                    "window": window_number,
                },
                integration_source="live_module3",
            )
            result["window"] = window_number
            result["module3_window_file"] = path.name
            result["analyzed_at"] = analyzed_at
            result["behavioral_threat"] = behavioral_threat
            result["behavioral_threat_score"] = behavioral_threat["score"]
            result["behavioral_threat_status"] = behavioral_threat["status"]
            result["behavioral_evidence"] = behavioral_threat["evidence"]
            combined_score = max(
                float(result.get("combined_threat_score", 0.0)),
                float(behavioral_threat["score"]),
            )
            result["combined_threat_score"] = round(combined_score, 2)
            severity_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
            current_status = str(result.get("combined_threat_status", "LOW"))
            if severity_rank.get(behavioral_threat["status"], 0) > severity_rank.get(
                current_status, 0
            ):
                result["combined_threat_status"] = behavioral_threat["status"]
                result["combined_threat_reason"] = "; ".join(
                    behavioral_threat["evidence"]
                )
            self._apply_rule_priority(result, window_number)
            results.append(result)

        fired_rules = detection.get("fired_rules", [])
        if rule_alert and fired_rules:
            rules = detection.get("rules", {})
            source_values = {
                str(rules[key].get("source_ip"))
                for key in fired_rules
                if isinstance(rules.get(key), dict) and rules[key].get("source_ip")
            }
            target_values = {
                str(rules[key].get("target_ip"))
                for key in fired_rules
                if isinstance(rules.get(key), dict) and rules[key].get("target_ip")
            }
            results[0]["security_event"] = {
                "event_id": (
                    f"module3-window-{window_number}-"
                    f"{'-'.join(sorted(str(key) for key in fired_rules))}"
                ),
                "event_type": "confirmed_attack",
                "classification": results[0].get("combined_predicted_class"),
                "timestamp": str(observation_timestamp),
                "source_ip": next(iter(source_values)) if len(source_values) == 1 else None,
                "target_ip": next(iter(target_values)) if len(target_values) == 1 else None,
                "evidence": detection,
            }
        return results

    def _write_output(self, new_records: list[dict[str, Any]]) -> None:
        existing_records: list[dict[str, Any]] = []
        if self.output_file.exists():
            payload = _read_json(self.output_file)
            if isinstance(payload, dict):
                payload = [payload]
            if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
                raise ValueError(
                    f"Existing Module IV output is not a JSON object/list: {self.output_file}"
                )
            existing_records = [
                record
                for record in payload
                if self._is_live_record(record)
            ]
            removed = len(payload) - len(existing_records)
            if removed:
                LOGGER.warning(
                    "Removing %d non-live record(s) from the shared dashboard output; "
                    "offline dataset results are not live detections.",
                    removed,
                )

        records_by_flow_id: dict[str, dict[str, Any]] = {}
        for record in existing_records + new_records:
            flow_id = record.get("flow_id")
            if flow_id is None:
                raise ValueError("A live Module IV record is missing flow_id")
            records_by_flow_id[str(flow_id)] = record
        combined_records = list(records_by_flow_id.values())[-MAX_OUTPUT_RECORDS:]
        _atomic_json_write(self.output_file, combined_records, create_parent=False)

    @staticmethod
    def _is_live_record(record: dict[str, Any]) -> bool:
        source = record.get("integration_source")
        input_source = record.get("input_source")
        if source == "live_module3":
            return (
                isinstance(input_source, dict)
                and input_source.get("type") == "live_module3"
            )
        if source == "live_module3_csv" and isinstance(input_source, str):
            return WINDOW_PATTERN.fullmatch(Path(input_source).name) is not None
        return False

    def process_file(self, path: Path) -> int:
        if not self.output_file.parent.is_dir():
            raise FileNotFoundError(
                f"Shared output directory is unavailable: {self.output_file.parent}"
            )
        initial_stat = path.stat()
        initial_signature = (initial_stat.st_size, initial_stat.st_mtime_ns)
        records = self._infer_window(path)
        if records:
            current_stat = path.stat()
            if (current_stat.st_size, current_stat.st_mtime_ns) != initial_signature:
                raise RuntimeError(
                    f"CSV window changed during inference; output was not published: {path.name}"
                )
            self._write_output(records)
            LOGGER.info(
                "Processed %d live flow(s) from %s; newest flow_id=%s prediction=%s confidence=%.4f",
                len(records),
                path.name,
                records[-1]["flow_id"],
                records[-1]["predicted_class"],
                records[-1]["confidence"],
            )
            if records[-1].get("rule_based_alert"):
                LOGGER.info(
                    "Combined threat=%s status=%s",
                    records[-1].get("combined_predicted_class"),
                    records[-1].get("combined_threat_status"),
                )
        else:
            LOGGER.warning("CSV window %s is empty; it will not be marked processed.", path.name)
        return len(records)

    def run(self, poll_interval: float) -> None:
        last_no_input_log = 0.0
        last_progress_log = time.monotonic()
        self._write_health("running")
        while True:
            files = self._live_window_files()
            processed_file = False
            output_available = self.output_file.parent.is_dir()
            if not output_available:
                message = f"Shared output directory is unavailable: {self.output_file.parent}"
                if self.last_error != message:
                    LOGGER.error(message)
                    self._write_health("shared_output_unavailable", message)
                elif time.monotonic() - self._last_health_write >= 15:
                    self._write_health("shared_output_unavailable", message)
            elif self.last_error and self.last_error.startswith("Shared output directory is unavailable:"):
                LOGGER.info("Shared output directory is available again: %s", self.output_file.parent)
                self.last_error = None

            if not self.input_dir.is_dir() and time.monotonic() - last_no_input_log >= 15:
                LOGGER.warning(
                    "Module III live input directory is missing: %s; waiting without "
                    "overwriting the current dashboard output.",
                    self.input_dir,
                )
                last_no_input_log = time.monotonic()

            if files:
                newest_name = files[-1].name
                if newest_name != self._last_discovered_name:
                    self._last_discovered_name = newest_name
                    LOGGER.info("Newest Module III CSV discovered: %s", newest_name)

            for path in files:
                if path.name in self.processed_windows:
                    continue
                stat = path.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                if self._window_sort_key(path) <= self.baseline_window_key:
                    continue

                previous = self.stable_signatures.get(str(path))
                self.stable_signatures[str(path)] = signature
                if signature != previous:
                    continue

                if signature in (self.empty_signatures.get(str(path)),):
                    continue
                if time.monotonic() < self.retry_after.get(path.name, 0):
                    break

                try:
                    processed_count = self.process_file(path)
                    if processed_count == 0:
                        self.empty_signatures[str(path)] = signature
                        continue
                    self._save_processed_window(path, signature)
                except (OSError, json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
                    message = f"{path.name}: {type(exc).__name__}: {exc}"
                    self.retry_after[path.name] = time.monotonic() + 10
                    LOGGER.exception("Failed to process Module III window %s; it remains pending.", path.name)
                    self._write_health("shared_output_unavailable" if not self.output_file.parent.is_dir() else "error", message)
                    break

                self.stable_signatures.pop(str(path), None)
                self.empty_signatures.pop(str(path), None)
                self.retry_after.pop(path.name, None)
                processed_file = True

            if processed_file:
                last_progress_log = time.monotonic()
                self.last_error = None
                self._write_health("running")
            elif time.monotonic() - last_progress_log >= 15:
                if self.last_error:
                    LOGGER.error("Bridge remains unhealthy: %s", self.last_error)
                    self._write_health(
                        "shared_output_unavailable"
                        if not self.output_file.parent.is_dir()
                        else "error",
                        self.last_error,
                    )
                else:
                    LOGGER.info("Waiting for new live windows; last success=%s", self.last_successful_update or "none")
                    self._write_health("waiting")
                last_progress_log = time.monotonic()

            time.sleep(poll_interval)


def _bridge_process_identity(pid: int, project_root: Path) -> bool | None:
    proc_dir = Path("/proc") / str(pid)
    if not proc_dir.is_dir():
        if os.name == "nt":
            try:
                os.kill(pid, 0)
            except OSError as exc:
                if isinstance(exc, ProcessLookupError) or getattr(exc, "winerror", None) == 87:
                    return False
                if isinstance(exc, PermissionError) or getattr(exc, "winerror", None) == 5:
                    return None
                return None
            return None
        return False

    try:
        command = (proc_dir / "cmdline").read_bytes().decode("utf-8", errors="replace")
        working_directory = (proc_dir / "cwd").resolve()
    except (OSError, PermissionError):
        return None

    root = project_root.resolve()
    arguments = [argument for argument in command.split("\0") if argument]
    for argument in arguments:
        if Path(argument).name in {"run_live_module4.py", "live_module4_bridge.py"}:
            script_path = Path(argument)
            if not script_path.is_absolute():
                script_path = working_directory / script_path
            try:
                if script_path.resolve().is_relative_to(root):
                    return True
            except (OSError, ValueError):
                continue
    return False


def _acquire_single_instance_lock(
    lock_path: Path,
    project_root: Path,
) -> tuple[int, dict[str, Any]]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                contents = lock_path.read_text(encoding="utf-8").strip()
                try:
                    existing = json.loads(contents)
                except json.JSONDecodeError:
                    existing = {"pid": int(contents)}
                owner_pid = int(existing["pid"])
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot verify existing live Module 4 lock {lock_path}; "
                    "inspect or remove it manually."
                ) from exc

            identity = _bridge_process_identity(owner_pid, project_root)
            if identity is None:
                raise RuntimeError(
                    f"Cannot verify process identity for PID {owner_pid}; "
                    "refusing to remove its lock."
                )
            if identity:
                raise RuntimeError(
                    f"Another live Module 4 runner is active (pid={owner_pid}, lock={lock_path})."
                )
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            continue

        owner = {
            "pid": os.getpid(),
            "project_root": str(project_root.resolve()),
            "script": "run_live_module4.py/live_module4_bridge.py",
            "token": uuid.uuid4().hex,
            "started_at": _utc_now(),
        }
        try:
            os.write(lock_fd, json.dumps(owner).encode("utf-8"))
            os.fsync(lock_fd)
        except OSError:
            os.close(lock_fd)
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            raise
        return lock_fd, owner
    raise RuntimeError(f"Could not acquire live Module 4 lock after stale-lock cleanup: {lock_path}")


def _release_single_instance_lock(
    lock_path: Path,
    lock_fd: int | None,
    owner: dict[str, Any] | None,
) -> None:
    if lock_fd is not None:
        try:
            os.close(lock_fd)
        except OSError:
            LOGGER.exception("Could not close live Module 4 lock descriptor")
    if owner is None:
        return
    try:
        current = _read_json(lock_path)
        if isinstance(current, dict) and current.get("token") == owner.get("token"):
            lock_path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        LOGGER.exception("Could not release live Module 4 lock %s", lock_path)


def main(argv: list[str] | None = None) -> int:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Continuously process new Module III live-window CSVs with the saved IDS model."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "results" / "live_windows",
        help="Module III live-window CSV directory",
    )
    parser.add_argument(
        "--status-file",
        type=Path,
        default=project_root / "results" / "ids_status.json",
        help="Module III per-window detection evidence JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Shared dashboard output path; defaults to /mnt/hgfs/IDS_Shared/threat_analysis.json",
    )
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--window-size", type=int, default=20)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.poll_interval <= 0:
        parser.error("--poll-interval must be greater than zero")
    if args.window_size < 1:
        parser.error("--window-size must be at least one")

    lock_fd: int | None = None
    lock_owner: dict[str, Any] | None = None
    bridge: LiveModule4Bridge | None = None
    output_file: Path | None = None
    try:
        output_file = args.output or _default_shared_output()
        lock_path = project_root / "results" / "module4" / "live_bridge.lock"
        lock_fd, lock_owner = _acquire_single_instance_lock(lock_path, project_root)
        _atomic_json_write(
            project_root / "results" / "module4" / "live_bridge_health.json",
            {
                "state": "starting",
                "pid": os.getpid(),
                "updated_at": _utc_now(),
                "last_error": None,
                "output_file": str(output_file),
            },
        )
        bridge = LiveModule4Bridge(
            project_root=project_root,
            input_dir=args.input_dir,
            status_file=args.status_file,
            output_file=output_file,
            window_size=args.window_size,
        )
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
        LOGGER.error("Live Module 4 startup failed: %s", exc)
        if bridge is not None:
            try:
                bridge._write_health("failed", str(exc))
            except OSError:
                LOGGER.exception("Could not write bridge startup failure status")
        elif output_file is not None and lock_owner is not None:
            health_file = project_root / "results" / "module4" / "live_bridge_health.json"
            try:
                _atomic_json_write(
                    health_file,
                    {
                        "state": "failed",
                        "pid": os.getpid(),
                        "updated_at": _utc_now(),
                        "last_error": str(exc),
                        "output_file": str(output_file),
                    },
                )
            except OSError:
                LOGGER.exception("Could not write bridge startup failure status")
        _release_single_instance_lock(
            project_root / "results" / "module4" / "live_bridge.lock",
            lock_fd,
            lock_owner,
        )
        return 1

    previous_sigterm_handler = signal.getsignal(signal.SIGTERM)

    def _stop_on_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop_on_sigterm)
    try:
        LOGGER.info("Watching live Module III windows: %s", args.input_dir)
        LOGGER.info("Matching Module III rule evidence: %s", args.status_file)
        LOGGER.info("Writing live Module IV analyses: %s", output_file)
        bridge.run(args.poll_interval)
    except KeyboardInterrupt:
        LOGGER.info("Live Module 4 runner stopped.")
        bridge._write_health("stopped")
    except (OSError, json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
        LOGGER.exception("Live Module 4 processing stopped with an error: %s", exc)
        try:
            bridge._write_health(
                "shared_output_unavailable"
                if not output_file.parent.is_dir()
                else "failed",
                str(exc),
            )
        except OSError:
            LOGGER.exception("Could not write bridge failure status")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm_handler)
        _release_single_instance_lock(bridge.lock_file, lock_fd, lock_owner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
