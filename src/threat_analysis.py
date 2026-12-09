"""Transparent, bounded threat analysis for Module 1/2 prediction results."""

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any


def _status_from_score(score: float, config: "ThreatAnalysisConfig") -> str:
    if score >= config.critical_threshold:
        return "CRITICAL"
    if score >= config.high_threshold:
        return "HIGH"
    if score >= config.medium_threshold:
        return "MEDIUM"
    return "LOW"


def _iter_status_flags(value: Any) -> list[str]:
    if value is None:
        return []
    statuses: list[str] = []
    if isinstance(value, str):
        statuses.append(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            statuses.extend(_iter_status_flags(item))
    elif isinstance(value, dict):
        for key in ("status", "state", "threat_status", "classification"):
            if key in value:
                statuses.extend(_iter_status_flags(value[key]))
        for key in ("alert", "detected", "attack"):
            if key in value and value[key] is not None:
                statuses.extend(_iter_status_flags(value[key]))
    return [str(item).strip() for item in statuses if str(item).strip()]


def _evidence_score(value: Any) -> tuple[float, str]:
    if value is None:
        return 0.0, "No additional evidence"
    if isinstance(value, dict):
        if any(value.get(key) is True for key in ("alert", "detected", "is_attack")):
            return 25.0, "Evidence explicitly flagged suspicious activity"
        status_flags = _iter_status_flags(value)
        if not status_flags:
            return 0.0, "No actionable evidence"
        normalized = [flag.casefold() for flag in status_flags]
        if any("critical" in flag or "attack" in flag or "malicious" in flag or "anomaly" in flag for flag in normalized):
            return 35.0, "Module evidence reported a critical or attack-like condition"
        if any("high" in flag or "suspicious" in flag or "threat" in flag or "alert" in flag for flag in normalized):
            return 20.0, "Module evidence reported a suspicious or high-risk state"
        if any("medium" in flag or "warning" in flag for flag in normalized):
            return 10.0, "Module evidence reported a medium-risk warning"
        return 0.0, "Module evidence was not classified as attack-like"
    if isinstance(value, (list, tuple)):
        if not value:
            return 0.0, "No evidence entries"
        aggregate = 0.0
        reasons = []
        for item in value:
            partial_score, partial_reason = _evidence_score(item)
            aggregate = max(aggregate, partial_score)
            reasons.append(partial_reason)
        return aggregate, "; ".join(reasons)
    if isinstance(value, bool):
        return (25.0 if value else 0.0), ("Rule-based alert raised" if value else "Rule-based alert not active")
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            score = max(0.0, min(100.0, float(value)))
            return score, "Numeric module evidence provided"
    if isinstance(value, str):
        normalized = value.casefold()
        if any(token in normalized for token in ("attack", "malicious", "critical", "alert", "suspicious", "anomaly")):
            return 20.0, "String evidence indicates an attack or alert condition"
    return 0.0, "No actionable evidence"


@dataclass(frozen=True)
class ThreatAnalysisConfig:
    """Configuration for the recent-flow window and threat scoring rules."""

    window_size: int = 20
    repeat_saturation_count: int = 3
    confidence_weight: float = 0.60
    attack_ratio_weight: float = 0.20
    class_frequency_weight: float = 0.10
    repetition_weight: float = 0.10
    medium_threshold: float = 25.0
    high_threshold: float = 50.0
    critical_threshold: float = 75.0
    normal_labels: tuple[str, ...] = ("Normal",)

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be at least 1")
        if self.repeat_saturation_count < 1:
            raise ValueError("repeat_saturation_count must be at least 1")
        weights = (
            self.confidence_weight,
            self.attack_ratio_weight,
            self.class_frequency_weight,
            self.repetition_weight,
        )
        if any(weight < 0 for weight in weights) or not math.isclose(sum(weights), 1.0):
            raise ValueError("Threat-likelihood weights must be non-negative and sum to 1")
        if not 0 <= self.medium_threshold < self.high_threshold < self.critical_threshold <= 100:
            raise ValueError("Status thresholds must satisfy 0 <= medium < high < critical <= 100")
        if not self.normal_labels:
            raise ValueError("normal_labels must contain at least one class label")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _records(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if hasattr(value, "to_dict"):
        value = value.to_dict(orient="records")
    if isinstance(value, dict):
        value = value.get("features", [])
    if not isinstance(value, (list, tuple)):
        raise TypeError("Explanation features must be a list of records or a dataframe")
    records = []
    for record in value:
        if not isinstance(record, dict):
            raise TypeError("Each explanation feature must be a mapping")
        records.append(_jsonable(record))
    return records


def _feature_map(payload: dict[str, Any]) -> dict[str, Any]:
    features = payload.get("flow_features")
    if isinstance(features, dict):
        return _jsonable(features)

    input_data = payload.get("input", {})
    if isinstance(input_data, dict):
        names = input_data.get("feature_names", [])
        values = input_data.get("feature_values", [])
        if names or values:
            if len(names) != len(values):
                raise ValueError("input.feature_names and input.feature_values must have equal lengths")
            return {str(name): _jsonable(value) for name, value in zip(names, values)}
    return {}


def _lookup_feature(features: dict[str, Any], *names: str) -> Any:
    normalized = {str(key).strip().casefold(): value for key, value in features.items()}
    for name in names:
        if name.casefold() in normalized:
            return normalized[name.casefold()]
    return None


def _activity_counts(events: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts = Counter(str(event[key]) for event in events if event.get(key) is not None)
    return dict(sorted(counts.items()))


def _confirmed_rule_alert(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, dict):
        if any(value.get(key) is True for key in ("alert", "detected", "is_attack")):
            return True
        return any(_confirmed_rule_alert(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_confirmed_rule_alert(item) for item in value)
    return False


class ThreatAnalyzer:
    """Analyze already-produced predictions without training or altering a model."""

    def __init__(self, config: ThreatAnalysisConfig | None = None) -> None:
        self.config = config or ThreatAnalysisConfig()
        self._history: deque[dict[str, Any]] = deque(maxlen=self.config.window_size)

    def reset(self) -> None:
        """Clear the bounded history between independent analysis sessions."""
        self._history.clear()

    def analyze(self, module2_result: dict[str, Any], integration_source: str = "test/demo") -> dict[str, Any]:
        """Analyze one Module 2-compatible result and return a JSON-ready record."""
        if not isinstance(module2_result, dict):
            raise TypeError("Module 4 input must be a mapping")

        prediction = module2_result.get("prediction", module2_result)
        if not isinstance(prediction, dict):
            raise TypeError("prediction must be a mapping")
        predicted_class = prediction.get("class_name", prediction.get("predicted_class"))
        if not isinstance(predicted_class, str) or not predicted_class.strip():
            raise ValueError("Module 4 input requires prediction.class_name or predicted_class")
        confidence = float(prediction.get("confidence"))
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("prediction confidence must be a finite number between 0 and 1")

        feature_data = _feature_map(module2_result)
        metadata = module2_result.get("flow_metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("flow_metadata must be a mapping")

        def value_from(name: str, *feature_names: str) -> Any:
            value = module2_result.get(name, metadata.get(name))
            return _jsonable(value if value is not None else _lookup_feature(feature_data, *feature_names))

        timestamp = module2_result.get("timestamp", metadata.get("timestamp"))
        if timestamp is None:
            timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        elif hasattr(timestamp, "isoformat"):
            timestamp = timestamp.isoformat()

        event = {
            "flow_id": _jsonable(module2_result.get("flow_id", metadata.get("flow_id"))),
            "timestamp": str(timestamp),
            "predicted_class": predicted_class.strip(),
            "confidence": confidence,
            "source_ip": value_from("source_ip", "Source IP", "Src IP"),
            "destination_ip": value_from("destination_ip", "Destination IP", "Dst IP"),
            "source_port": value_from("source_port", "Source Port", "Src Port"),
            "destination_port": value_from("destination_port", "Destination Port", "Dst Port"),
            "protocol": value_from("protocol", "Protocol"),
        }
        is_attack = predicted_class.casefold() not in {
            label.casefold() for label in self.config.normal_labels
        }
        event["is_attack"] = is_attack
        self._history.append(event)
        recent = list(self._history)

        attack_events = [item for item in recent if item["is_attack"]]
        attack_frequency = Counter(item["predicted_class"] for item in attack_events)
        most_frequent_attack = (
            min(attack_frequency, key=lambda label: (-attack_frequency[label], label.casefold()))
            if attack_frequency
            else None
        )
        current_repetition = 0
        if is_attack:
            for item in reversed(recent):
                if item["predicted_class"].casefold() != predicted_class.casefold():
                    break
                current_repetition += 1

        total = len(recent)
        attack_ratio = len(attack_events) / total
        class_frequency = attack_frequency.get(predicted_class, 0) / total if is_attack else 0.0
        repetition_score = min(current_repetition / self.config.repeat_saturation_count, 1.0)
        current_confidence_score = confidence if is_attack else 0.0
        likelihood = (
            self.config.confidence_weight * current_confidence_score
            + self.config.attack_ratio_weight * attack_ratio
            + self.config.class_frequency_weight * class_frequency
            + self.config.repetition_weight * repetition_score
        )
        threat_score = likelihood * 100.0

        status = _status_from_score(threat_score, self.config)

        shap_explanation = module2_result.get("shap")
        if shap_explanation is None:
            shap_explanation = {"features": _records(module2_result.get("shap_summary"))}
        lime_explanation = module2_result.get("lime")
        if lime_explanation is None:
            lime_explanation = {"features": _records(module2_result.get("lime_summary"))}
        shap_explanation = _jsonable(shap_explanation)
        lime_explanation = _jsonable(lime_explanation)
        shap_features = _records(shap_explanation)
        lime_features = _records(lime_explanation)

        module3_detection = module2_result.get("module3_detection")
        if module3_detection is None:
            module3_detection = metadata.get("module3_detection")
        rule_based_alert = module2_result.get("rule_based_alert")
        if rule_based_alert is None:
            rule_based_alert = metadata.get("rule_based_alert")

        evidence_score = 0.0
        evidence_reason = "No additional Module III evidence"
        if module3_detection is not None:
            detection_score, detection_reason = _evidence_score(module3_detection)
            evidence_score = max(evidence_score, detection_score)
            evidence_reason = detection_reason
        if rule_based_alert is not None:
            rule_score, rule_reason = _evidence_score(rule_based_alert)
            evidence_score = max(evidence_score, rule_score)
            if rule_score > 0:
                evidence_reason = f"{rule_reason}; {evidence_reason}"

        combined_score = min(100.0, max(threat_score, threat_score * 0.85 + evidence_score * 0.15))
        rule_alert_confirmed = _confirmed_rule_alert(rule_based_alert)
        if rule_alert_confirmed:
            combined_score = max(combined_score, self.config.high_threshold)
        combined_status = _status_from_score(combined_score, self.config)
        if rule_alert_confirmed:
            if is_attack:
                combined_reason = (
                    "The model predicted an attack and a Module III rule also fired. "
                    f"Model score={threat_score:.2f}; rule alert applies the documented "
                    f"HIGH-score floor of {self.config.high_threshold:.2f}."
                )
            else:
                combined_reason = (
                    "Model prediction is preserved as Normal, but a Module III rule alert "
                    "fired for this window. The combined status uses the documented "
                    f"HIGH-score floor of {self.config.high_threshold:.2f}; inspect the "
                    "rule evidence for the disagreement."
                )
        elif evidence_score <= 0:
            combined_reason = "Model prediction is the main signal; no additional Module III detection evidence was provided."
        else:
            combined_reason = (
                "Model prediction and available Module III/threshold evidence were combined. "
                f"Model score={threat_score:.2f}, evidence score={evidence_score:.2f}."
            )

        return {
            "timestamp": event["timestamp"],
            "flow_id": event["flow_id"],
            "integration_source": integration_source,
            "input_source": _jsonable(module2_result.get("input_source", {"type": integration_source})),
            "predicted_class": predicted_class.strip(),
            "confidence": confidence,
            "is_attack": is_attack,
            "threat_likelihood": likelihood,
            "potential_threat_score": round(threat_score, 2),
            "threat_status": status,
            "flow_metadata": {
                key: event[key]
                for key in ("source_ip", "destination_ip", "source_port", "destination_port", "protocol")
                if event[key] is not None
            },
            "flow_features": feature_data,
            "recent_behaviour": {
                "total_recent_flows": total,
                "normal_flows": total - len(attack_events),
                "attack_flows": len(attack_events),
                "attack_ratio": attack_ratio,
                "attack_frequency": dict(sorted(attack_frequency.items())),
                "most_frequent_attack": most_frequent_attack,
                "current_attack_repetition": current_repetition,
                "average_confidence": sum(item["confidence"] for item in recent) / total,
                "recent_prediction_sequence": [
                    {key: item[key] for key in ("flow_id", "timestamp", "predicted_class", "confidence")}
                    for item in recent
                ],
                "source_activity": _activity_counts(recent, "source_ip"),
                "destination_activity": _activity_counts(recent, "destination_ip"),
                "port_activity": {
                    "source_ports": _activity_counts(recent, "source_port"),
                    "destination_ports": _activity_counts(recent, "destination_port"),
                    "protocols": _activity_counts(recent, "protocol"),
                },
            },
            "component_scores": {
                "current_attack_confidence": round(current_confidence_score * 100, 2),
                "recent_attack_ratio": round(attack_ratio * 100, 2),
                "current_class_frequency": round(class_frequency * 100, 2),
                "repetition": round(repetition_score * 100, 2),
                "threat_likelihood": round(likelihood * 100, 2),
                "module3_evidence": round(evidence_score, 2),
            },
            "scoring": {
                "method": "weighted deterministic rule; not a calibrated probability",
                "weights": {
                    "current_attack_confidence": self.config.confidence_weight,
                    "recent_attack_ratio": self.config.attack_ratio_weight,
                    "current_class_frequency": self.config.class_frequency_weight,
                    "repetition": self.config.repetition_weight,
                },
                "repeat_saturation_count": self.config.repeat_saturation_count,
                "status_thresholds": {
                    "medium": self.config.medium_threshold,
                    "high": self.config.high_threshold,
                    "critical": self.config.critical_threshold,
                },
                "combined_score_rule": (
                    "An explicit Module III rule alert applies a floor at the HIGH threshold; "
                    "the model prediction and model threat score remain unchanged."
                ),
            },
            "module3_detection": _jsonable(module3_detection if module3_detection is not None else {"status": "not_available", "reason": "No Module III detection evidence was supplied."}),
            "rule_based_alert": _jsonable(rule_based_alert),
            "combined_threat_score": round(combined_score, 2),
            "combined_threat_status": combined_status,
            "combined_threat_reason": combined_reason,
            "shap_explanation": shap_explanation,
            "shap_features": shap_features,
            "lime_explanation": lime_explanation,
            "lime_features": lime_features,
        }


class BehavioralThreatAnalyzer:
    """Score observable live-window behaviour independently of model predictions."""

    def __init__(
        self,
        window_size: int = 5,
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window_size = window_size
        self.history: deque[dict[str, Any]] = deque(maxlen=window_size)
        if history:
            for item in history[-window_size:]:
                if isinstance(item, dict) and isinstance(item.get("metrics"), dict):
                    self.history.append(_jsonable(item))

    @staticmethod
    def _number(row: dict[str, Any], *names: str) -> float | None:
        for name in names:
            value = row.get(name)
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                return number
        return None

    @staticmethod
    def _median(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    def analyze_window(
        self,
        rows: list[dict[str, Any]],
        window_number: int,
        timestamp: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return a window-level risk result and a history item to commit on success."""
        if any(not isinstance(row, dict) for row in rows):
            raise TypeError("Live behavioural rows must be mappings")

        destination_ports = set()
        syn_flows = 0
        forward_packets = 0.0
        forward_rates = []
        durations = []
        for row in rows:
            port = self._number(row, "Destination Port")
            if port is not None and port.is_integer() and 1 <= port <= 65535:
                destination_ports.add(int(port))

            syn_flags = self._number(row, "SYN Flag Count")
            if syn_flags is not None and syn_flags > 0:
                syn_flows += 1

            packet_count = self._number(
                row,
                "Subflow Fwd Packets",
                "Total Fwd Packets",
            )
            if packet_count is not None and packet_count > 0:
                forward_packets += packet_count

            packet_rate = self._number(row, "Fwd Packetss", "Fwd Packets/s")
            if packet_rate is not None and packet_rate >= 0:
                forward_rates.append(packet_rate)

            duration = self._number(row, "Flow Duration")
            if duration is not None and duration >= 0:
                durations.append(duration)

        flow_count = len(rows)
        syn_flow_ratio = syn_flows / flow_count if flow_count else 0.0
        mean_forward_rate = (
            sum(forward_rates) / len(forward_rates) if forward_rates else None
        )
        median_flow_duration = self._median(durations)
        metrics = {
            "flow_count": flow_count,
            "unique_destination_ports": len(destination_ports),
            "syn_flows": syn_flows,
            "syn_flow_ratio": round(syn_flow_ratio, 4),
            "forward_packets": round(forward_packets, 2),
            "mean_forward_packets_per_second": (
                round(mean_forward_rate, 2) if mean_forward_rate is not None else None
            ),
            "median_flow_duration_feature_value": (
                round(median_flow_duration, 2)
                if median_flow_duration is not None
                else None
            ),
        }

        recent = list(self.history)

        def prior_median(metric: str) -> float | None:
            return self._median(
                [
                    float(item["metrics"][metric])
                    for item in recent
                    if isinstance(item.get("metrics"), dict)
                    and isinstance(item["metrics"].get(metric), (int, float))
                    and math.isfinite(float(item["metrics"][metric]))
                ]
            )

        indicators: list[str] = []
        evidence: list[str] = []
        score = 0.0
        unique_ports = len(destination_ports)
        baseline_ports = prior_median("unique_destination_ports")
        port_growth = (
            flow_count >= 5
            and unique_ports >= 3
            and baseline_ports is not None
            and unique_ports >= baseline_ports + 2
            and syn_flow_ratio >= 0.5
        )

        if (
            port_growth
            or (
                flow_count >= 5
                and unique_ports >= 4
                and (syn_flow_ratio >= 0.5 or (unique_ports >= 8 and flow_count >= 10))
            )
        ):
            points = 45.0 if unique_ports >= 8 else 35.0 if unique_ports >= 4 else 25.0
            score += points
            indicators.append("destination_port_probing")
            if port_growth and unique_ports < 4:
                evidence.append(
                    f"Destination-port diversity increased from a recent median of "
                    f"{baseline_ports:g} to {unique_ports} across {flow_count} flows"
                )
            else:
                evidence.append(
                    f"{unique_ports} distinct destination ports across {flow_count} flows"
                )

        baseline_flows = prior_median("flow_count")
        if (
            baseline_flows is not None
            and baseline_flows >= 3
            and flow_count >= 10
            and flow_count >= baseline_flows * 2
            and flow_count - baseline_flows >= 5
        ):
            score += 25.0
            indicators.append("connection_volume_increase")
            evidence.append(
                f"{flow_count} flow records in this window versus a recent median of "
                f"{baseline_flows:g}"
            )

        if flow_count >= 8 and syn_flows >= 8 and syn_flow_ratio >= 0.75:
            score += 20.0
            indicators.append("syn_concentration")
            evidence.append(
                f"{syn_flows} of {flow_count} flows contain SYN flags "
                f"({syn_flow_ratio:.0%})"
            )

        baseline_rate = prior_median("mean_forward_packets_per_second")
        if (
            mean_forward_rate is not None
            and baseline_rate is not None
            and baseline_rate > 0
            and mean_forward_rate >= baseline_rate * 3
            and mean_forward_rate - baseline_rate >= 10
        ):
            score += 25.0
            indicators.append("forward_packet_rate_spike")
            evidence.append(
                f"Mean forward packet rate increased from {baseline_rate:.2f} "
                f"to {mean_forward_rate:.2f} packets/second"
            )

        baseline_duration = prior_median("median_flow_duration_feature_value")
        if (
            flow_count >= 5
            and median_flow_duration is not None
            and baseline_duration is not None
            and baseline_duration > 0
            and median_flow_duration <= baseline_duration * 0.5
        ):
            score += 20.0
            indicators.append("shorter_flow_duration_shift")
            evidence.append(
                "Median flow duration fell to at most half of its recent baseline"
            )

        previous_indicators = {
            indicator
            for item in recent[-2:]
            for indicator in item.get("indicators", [])
        }
        persistent = sorted(previous_indicators.intersection(indicators))
        if persistent:
            score += 10.0
            evidence.append(
                "Behaviour persisted across consecutive windows: "
                + ", ".join(persistent)
            )
        if len(indicators) >= 2:
            score += 10.0
            evidence.append("Multiple independent behavioural indicators correlated")

        if not indicators and recent:
            previous_score = float(recent[-1].get("score", 0.0))
            if previous_score >= 25:
                score = previous_score * 0.75
                evidence.append(
                    "Risk is decaying after the latest suspicious indicators subsided"
                )

        score = round(min(100.0, score), 2)
        status = _status_from_score(score, ThreatAnalysisConfig())
        result = {
            "window": window_number,
            "timestamp": timestamp,
            "score": score,
            "status": status,
            "classification": "potential_threat" if score >= 25 else "normal",
            "indicators": indicators,
            "evidence": evidence,
            "metrics": metrics,
        }
        history_item = {
            "window": window_number,
            "timestamp": timestamp,
            "score": score,
            "indicators": indicators,
            "metrics": metrics,
        }
        return result, history_item

    def history_with(self, item: dict[str, Any] | None) -> list[dict[str, Any]]:
        """Return bounded history including an uncommitted observation, if present."""
        items = list(self.history)
        if item is not None:
            items.append(_jsonable(item))
        return items[-self.window_size:]

    def commit(self, item: dict[str, Any]) -> None:
        """Add a successfully published observation to the bounded baseline."""
        self.history.append(_jsonable(item))