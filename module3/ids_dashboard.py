import glob
import json
import os
import re
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.expanduser("~/IDS_Project")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LIVE_WINDOWS_DIR = os.path.join(RESULTS_DIR, "live_windows")
STATUS_FILE = os.path.join(RESULTS_DIR, "ids_status.json")
MODULE4_HEALTH_FILE = os.path.join(RESULTS_DIR, "module4", "live_bridge_health.json")
MODULE4_FILE = "/mnt/hgfs/IDS_Shared/threat_analysis.json"


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
)

st.markdown("""
<style>
:root {
    color-scheme: dark;
    --navy: #0b1220;
    --navy-raised: #111c2e;
    --panel: #142238;
    --panel-soft: #192b43;
    --border: #2b405b;
    --text: #f1f5f9;
    --muted: #a8b7c9;
    --blue: #2563eb;
    --cyan: #06b6d4;
    --purple: #8b5cf6;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(37, 99, 235, .16), transparent 34%),
        radial-gradient(ellipse at 88% 8%, rgba(139, 92, 246, .12), transparent 30%),
        var(--navy);
    color: var(--text);
}
[data-testid="stHeader"] { background: rgba(11, 18, 32, .82); }
html, body, [class*="st-"] {
    font-family: Inter, "Segoe UI", sans-serif;
    color: var(--text);
}
h1, h2, h3, h4 {
    color: var(--text);
    font-weight: 700;
    letter-spacing: -.025em;
}
h1 { text-shadow: 0 0 24px rgba(6, 182, 212, .16); }
[data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] p {
    color: var(--muted);
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, var(--panel-soft), var(--navy-raised));
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 15px 16px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, .2);
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4n+1) [data-testid="stMetric"] {
    border-top: 2px solid var(--blue);
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4n+2) [data-testid="stMetric"] {
    border-top: 2px solid var(--cyan);
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4n+3) [data-testid="stMetric"] {
    border-top: 2px solid var(--purple);
}
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4n) [data-testid="stMetric"] {
    border-top: 2px solid var(--green);
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--text); font-weight: 700; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--border);
    border-radius: 13px;
    overflow: hidden;
}
[data-testid="stPlotlyChart"] {
    border: 1px solid rgba(43, 64, 91, .75);
    border-radius: 14px;
    padding: 6px;
    background: rgba(17, 28, 46, .58);
}
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #0e7490);
    color: #f8fafc;
    border: 1px solid rgba(6, 182, 212, .55);
    border-radius: 10px;
    font-weight: 600;
    transition: filter .18s ease, box-shadow .18s ease;
}
.stButton > button:hover {
    filter: brightness(1.12);
    box-shadow: 0 0 18px rgba(6, 182, 212, .22);
    color: #fff;
}
hr { border-color: var(--border); }
.status-shell {
    border-radius: 18px;
    padding: 30px 26px;
    margin: 16px 0 24px;
    text-align: center;
    border: 1px solid;
    background: linear-gradient(145deg, rgba(25, 43, 67, .96), rgba(17, 28, 46, .96));
}
.status-normal {
    border-color: rgba(16, 185, 129, .72);
    box-shadow: 0 0 26px rgba(16, 185, 129, .12);
}
.status-alert {
    border-color: rgba(239, 68, 68, .78);
    box-shadow: 0 0 28px rgba(239, 68, 68, .16);
}
.status-threat {
    border-color: rgba(245, 158, 11, .8);
    box-shadow: 0 0 28px rgba(245, 158, 11, .16);
}
.status-signal { font-size: 52px; line-height: 1; margin-bottom: 12px; }
.status-title {
    font-size: 30px;
    font-weight: 750;
    letter-spacing: .04em;
    color: var(--text);
}
.status-detail { font-size: 16px; margin-top: 9px; color: var(--muted); }
</style>
""", unsafe_allow_html=True)


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_dict(value):
    return value if isinstance(value, dict) else {}


def load_json_file(path):
    """Read a JSON file without crashing the dashboard."""
    if not os.path.isfile(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def load_status():
    """Read the current Module 3 / IDS status file."""
    return load_json_file(STATUS_FILE)


def load_module4_output():
    """Read the latest saved Module 4 output and report I/O/JSON errors."""
    if not os.path.isfile(MODULE4_FILE):
        return None, f"Output file does not exist: {MODULE4_FILE}"
    try:
        with open(MODULE4_FILE, "r", encoding="utf-8") as file:
            return json.load(file), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def load_module4_health():
    return load_json_file(MODULE4_HEALTH_FILE)


def get_window_files():
    if not os.path.isdir(LIVE_WINDOWS_DIR):
        return []

    files = glob.glob(
        os.path.join(LIVE_WINDOWS_DIR, "window_*.csv")
    )

    return sorted(
        files,
        key=os.path.getmtime,
        reverse=True,
    )


@st.cache_data(ttl=5, show_spinner=False)
def load_latest_window_cached(latest_path, latest_mtime):
    if not latest_path:
        return None

    try:
        return pd.read_csv(latest_path)
    except Exception:
        return None


@st.cache_data(ttl=5, show_spinner=False)
def load_history_cached(file_signature):
    history = []

    for path, mtime in file_signature:
        try:
            window_df = pd.read_csv(path)
            filename = os.path.basename(path)
            window = int(filename.split("_")[1])

            flow_count = len(window_df)

            fwd = pd.to_numeric(
                window_df.get(
                    "Total Fwd Packets",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ).fillna(0)

            bwd = pd.to_numeric(
                window_df.get(
                    "Total Backward Packets",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ).fillna(0)

            if len(fwd) or len(bwd):
                packet_volume = int((fwd + bwd).sum())
            else:
                packet_volume = int(len(window_df))

            history.append({
                "Window": window,
                "Packets": packet_volume,
                "Completed Flows": flow_count,
            })

        except (OSError, ValueError, IndexError, TypeError):
            continue

    return history


def show_system_status(active_alerts, latest_threat_record=None):
    if active_alerts:
        names = " • ".join(active_alerts)

        st.markdown(
            f"""
            <div class="status-shell status-alert">
                <div class="status-signal">🚨</div>
                <div class="status-title">ATTACK DETECTED</div>
                <div class="status-detail">{names}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    threat = safe_dict(safe_dict(latest_threat_record).get("behavioral_threat"))
    score = threat.get("score", 0)
    if not isinstance(score, (int, float)):
        score = 0
    timestamp = module4_timestamp_key(latest_threat_record)
    age_seconds = (datetime.now(timezone.utc) - timestamp).total_seconds()
    is_current_threat = (
        0 <= age_seconds <= 60
        and score >= 25
        and threat.get("classification") == "potential_threat"
    )
    if is_current_threat:
        st.markdown(
            """
            <div class="status-shell status-threat">
                <div class="status-signal">⚠️</div>
                <div class="status-title">THREAT DETECTED</div>
                <div class="status-detail">Suspicious behaviour requires review</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric(
            "Behavioural risk score",
            f"{score:.0f}/100",
            str(threat.get("status", "MEDIUM")),
        )
        st.caption(f"Observed at: {threat.get('timestamp', 'Not provided')}")
        evidence = threat.get("evidence")
        if isinstance(evidence, list) and evidence:
            st.write("Evidence: " + "; ".join(str(item) for item in evidence))
        for label, key in (("Source IP", "source_ip"), ("Target IP", "target_ip")):
            value = threat.get(key)
            if value:
                st.write(f"**{label}:** {value}")
    else:
        current_low_score = score if 0 <= age_seconds <= 60 and 0 <= score < 25 else 0
        st.markdown(
            """
            <div class="status-shell status-normal">
                <div class="status-signal">🟢</div>
                <div class="status-title">SYSTEM NORMAL</div>
                <div class="status-detail">
                    No active attack or behavioural threat detected
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Current behavioural risk score", f"{current_low_score:.0f}/100")


# ============================================================
# MODULE 4 HELPERS
# ============================================================

def get_nested_value(data, *path):
    """Return a value from a nested dictionary."""
    current = data

    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]

    return current


def find_value(data, possible_names):
    """
    Search nested dictionaries for a matching field name.
    This supports common output schemas, but cannot guarantee
    that every project's field names will match.
    """
    if isinstance(data, dict):
        for name in possible_names:
            if name in data and data[name] is not None:
                return data[name]

        for value in data.values():
            found = find_value(value, possible_names)
            if found is not None:
                return found

    elif isinstance(data, list):
        for item in reversed(data):
            found = find_value(item, possible_names)
            if found is not None:
                return found

    return None


def get_analysis_records(data):
    """
    Convert a Module 4 JSON object or list into a list of records.
    Handles common wrappers such as results, analyses, and records.
    """
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]

    if not isinstance(data, dict):
        return []

    for key in ("results", "analyses", "records", "threat_analyses"):
        value = data.get(key)

        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]

    return [data]


MODULE3_ATTACK_LABELS = {
    "portscan": "Port Scan",
    "dos": "DoS",
    "bruteforce": "Brute Force",
    "web_attack": "Web Attack",
}


def module3_detection_rules(record):
    detection = safe_dict(record.get("module3_detection"))
    rules = detection.get("rules")
    if isinstance(rules, dict):
        return rules
    return {
        key: detection[key]
        for key in MODULE3_ATTACK_LABELS
        if isinstance(detection.get(key), dict)
    }


def detected_module3_rules(record):
    rules = module3_detection_rules(record)
    return [
        (key, rules[key])
        for key in MODULE3_ATTACK_LABELS
        if isinstance(rules.get(key), dict)
        and rules[key].get("detected") is True
    ]


def module3_rule_evidence_text(record, detected_rules):
    descriptions = {
        "portscan": (("unique_ports", "unique destination ports"), ("syn_packets", "SYN packets")),
        "dos": (("syn_packets", "SYN packets"), ("forward_packets", "forward packets")),
        "bruteforce": (("failed_authentications", "failed SSH authentications"), ("service", "service")),
        "web_attack": (("suspicious_requests", "suspicious requests"), ("indicators", "indicators")),
    }
    parts = []
    for key, evidence in detected_rules:
        details = [
            f"{evidence[field]} {label}"
            for field, label in descriptions[key]
            if evidence.get(field) not in (None, "", [])
        ]
        for field, label in (("source_ip", "source IP"), ("target_ip", "target IP")):
            value = evidence.get(field)
            if value:
                details.append(f"{label} {value}")
        parts.append(
            f"{MODULE3_ATTACK_LABELS[key]}: {', '.join(details)}"
            if details
            else MODULE3_ATTACK_LABELS[key]
        )
    return "; ".join(parts)


def is_live_module4_record(record):
    input_source = record.get("input_source")
    source_type = record.get("integration_source")
    valid_input = (
        source_type == "live_module3"
        and isinstance(input_source, dict)
        and input_source.get("type") == "live_module3"
    )
    if source_type == "live_module3_csv" and isinstance(input_source, str):
        valid_input = re.fullmatch(
            r"window_\d+_\d{8}_\d{6}\.csv",
            os.path.basename(input_source),
        ) is not None
    return (
        valid_input
        and not str(record.get("flow_id", "")).casefold().startswith("dataset-row-")
    )


def module4_timestamp_key(record):
    record = safe_dict(record)
    value = record.get("observation_timestamp", record.get("timestamp"))
    if not isinstance(value, str):
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


def latest_live_module4_record(data):
    records = [
        item
        for item in get_analysis_records(data)
        if is_live_module4_record(item)
    ]
    return max(records, key=module4_timestamp_key) if records else None


def display_feature_table(record, section_name):
    """Display SHAP or LIME features when present in the output."""
    explanation = record.get(section_name)

    if not isinstance(explanation, dict):
        return

    features = explanation.get("features")

    if isinstance(features, list) and features:
        st.markdown(f"**{section_name.upper()} explanation**")
        frame = pd.DataFrame(features)
        st.dataframe(frame, use_container_width=True, hide_index=True)


def show_module4_analysis(data, bridge_health=None, output_error=None):
    st.subheader("🧠 Threat Analysis")

    health = safe_dict(bridge_health)
    health_state = health.get("state")
    health_error = health.get("last_error")
    health_updated = health.get("updated_at")
    health_age = None
    if isinstance(health_updated, str):
        try:
            parsed_health_time = datetime.fromisoformat(
                health_updated.replace("Z", "+00:00")
            )
            if parsed_health_time.tzinfo is None:
                parsed_health_time = parsed_health_time.replace(tzinfo=timezone.utc)
            health_age = (
                datetime.now(timezone.utc) - parsed_health_time.astimezone(timezone.utc)
            ).total_seconds()
        except ValueError:
            health_age = None

    if health_state in ("failed", "error"):
        st.error(f"Threat analysis could not start: {health_error or 'See bridge logs.'}")
    elif health_state == "shared_output_unavailable":
        st.error(
            "Threat-analysis output is unavailable. Check the shared-folder "
            f"mount. {health_error or ''}"
        )
    elif health_state in ("starting", "running", "waiting") and health_age is not None and health_age > 30:
        st.error(
            f"Threat-analysis status is stale ({health_age:.0f}s); the service may have stopped. "
            f"Last reported state: {health_state}."
        )

    if data is None:
        if output_error and "does not exist" not in output_error:
            st.error(f"Threat-analysis output cannot be read: {output_error}")
        elif not os.path.isdir(os.path.dirname(MODULE4_FILE)):
            st.error(
                "Threat-analysis output is unavailable. Check that "
                "`/mnt/hgfs/IDS_Shared` is mounted."
            )
        elif health_state not in ("failed", "error", "shared_output_unavailable"):
            st.info(
                "Waiting for new live traffic and the first threat-analysis result. "
                f"Expected shared file: `{MODULE4_FILE}`"
            )
        return

    records = get_analysis_records(data)

    if not records:
        st.warning(
            "The threat-analysis file exists, but it does not contain "
            "a supported JSON object or list of objects."
        )
        with st.expander("Inspect threat-analysis JSON"):
            st.json(data)
        return

    records = sorted(
        (item for item in records if is_live_module4_record(item)),
        key=module4_timestamp_key,
    )
    if not records:
        if health_state not in ("failed", "error", "shared_output_unavailable"):
            st.info(
                "Waiting for new live traffic. Dataset predictions are not shown as live "
                "detections. Start the live network monitor and threat-analysis service."
            )
        return

    record = records[-1]
    age_seconds = (
        datetime.now(timezone.utc) - module4_timestamp_key(record)
    ).total_seconds()
    if age_seconds > 60:
        st.warning(
            f"The latest live threat-analysis result is stale ({age_seconds:.0f} seconds old). "
            "Check the network monitor and threat-analysis service."
        )

    prediction = safe_dict(record.get("prediction"))
    detected_rules = detected_module3_rules(record)
    rule_based_alert = record.get("rule_based_alert") is True or bool(detected_rules)
    combined_attack_class = record.get("combined_predicted_class")
    if isinstance(combined_attack_class, list):
        combined_attack_class = ", ".join(str(name) for name in combined_attack_class)
    if not combined_attack_class and detected_rules:
        combined_attack_class = ", ".join(
            MODULE3_ATTACK_LABELS[key] for key, _ in detected_rules
        )

    model_threat_score = record.get(
        "potential_threat_score",
        record.get("threat_score", record.get("risk_score", record.get("score"))),
    )
    combined_threat_score = record.get("combined_threat_score")

    severity = find_value(
        record,
        ("combined_threat_status", "threat_status", "severity", "threat_level", "risk_level"),
    )

    attack_class = prediction.get("class_name")

    if attack_class is None:
        attack_class = find_value(
            record,
            ("predicted_class", "class_name", "attack_type"),
        )

    confidence = prediction.get("confidence")

    if confidence is None:
        confidence = find_value(
            record,
            ("prediction_confidence", "confidence"),
        )

    flow_id = record.get("flow_id")

    if flow_id is None:
        flow_id = find_value(record, ("flow_id", "id"))

    timestamp = find_value(
        record,
        ("timestamp", "analyzed_at", "created_at"),
    )

    st.markdown("### Behavioural Threat and Attack Evidence")
    if rule_based_alert:
        st.error(f"**Confirmed attack: {combined_attack_class or 'Attack detected'}**")
        evidence_text = module3_rule_evidence_text(record, detected_rules)
        if evidence_text:
            st.caption(f"Evidence: {evidence_text}")
        elif record.get("combined_threat_reason"):
            st.caption(f"Evidence: {record['combined_threat_reason']}")
    else:
        behavioral_threat = safe_dict(record.get("behavioral_threat"))
        behavioral_score = behavioral_threat.get("score", 0)
        behavioral_status = behavioral_threat.get("status", "LOW")
        if (
            0 <= age_seconds <= 60
            and behavioral_threat.get("classification") == "potential_threat"
        ):
            st.warning(
                f"**Potential threat: {behavioral_status} — "
                f"risk score {behavioral_score}/100**"
            )
            for item in behavioral_threat.get("evidence", []):
                st.caption(f"Evidence: {item}")
        else:
            st.info("No current behaviour-based threat indicators.")

    st.markdown("### ML Prediction")

    # Main metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        if isinstance(model_threat_score, (int, float)):
            st.metric("Model-derived Threat Score", f"{model_threat_score:.2f}")
        else:
            st.metric("Model-derived Threat Score", "Not provided")

    with col2:
        if isinstance(combined_threat_score, (int, float)):
            st.metric("Combined Threat Score", f"{combined_threat_score:.2f}")
        else:
            st.metric("Combined Threat Score", "Not provided")

    with col3:
        st.metric(
            "Combined Threat Status",
            str(severity) if severity is not None else "Not provided",
        )

    with col4:
        st.metric(
            "ML Prediction",
            str(attack_class) if attack_class is not None
            else "Not provided",
        )

    with col5:
        if isinstance(confidence, (int, float)):
            # Show as a percentage only if it looks like a probability.
            if 0 <= confidence <= 1:
                st.metric("Prediction Confidence", f"{confidence:.2%}")
            else:
                st.metric("Prediction Confidence", f"{confidence:.4g}")
        else:
            st.metric("Prediction Confidence", "Not provided")

    # Metadata
    metadata_col1, metadata_col2 = st.columns(2)

    with metadata_col1:
        st.write("**Flow ID:**", str(flow_id or "Not provided"))

    with metadata_col2:
        st.write("**Analysis timestamp:**", str(timestamp or "Not provided"))
    st.write(
        "**Data source:**",
        "Live network traffic"
        if is_live_module4_record(record)
        else "Offline analysis",
    )

    # Explanation tables
    display_feature_table(record, "shap")
    display_feature_table(record, "lime")

    # Some Module 4 versions may put explanations inside nested fields.
    explanation = record.get("explanation")

    if isinstance(explanation, dict):
        for name in ("shap", "lime"):
            if name not in record and name in explanation:
                display_feature_table(
                    {"shap": explanation[name]},
                    "shap",
                ) if name == "shap" else display_feature_table(
                    {"lime": explanation[name]},
                    "lime",
                )

    # Show the full record to aid schema verification.
    with st.expander("View complete threat-analysis record"):
        st.json(record)

    if len(records) > 1:
        st.caption(
            f"Loaded {len(records)} threat-analysis records. "
            "The metrics above show the final record in the file."
        )


# ============================================================
# HEADER
# ============================================================

st.title("🛡️ Network Intrusion Detection System")
st.caption("Real-Time Network Security Monitoring Dashboard")


# ============================================================
# LOAD MODULE 3 STATUS AND MODULE 4 OUTPUT
# ============================================================

status = load_status()
module4_output, module4_output_error = load_module4_output()
module4_health = load_module4_health()

if status is None:
    st.warning("Waiting for the IDS engine...")
    st.info(
        "Start your existing flow extractor / IDS engine "
        "to create results/ids_status.json."
    )

    # Module 4 can still be inspected while Module 3 is not running.
    show_module4_analysis(module4_output, module4_health, module4_output_error)

    time.sleep(1)
    st.rerun()


# ============================================================
# TOP STATUS
# ============================================================

window_number = status.get("window", 0)
timestamp = status.get("timestamp", "-")
packets = status.get("packets", 0)
flows = status.get("flows", 0)

st.write(
    f"**IDS Window:** {window_number}   "
    f"**Last Update:** {timestamp}"
)


# ============================================================
# EXISTING ATTACK STATUS
# ============================================================

portscan = safe_dict(status.get("portscan"))
dos = safe_dict(status.get("dos"))
bruteforce = safe_dict(status.get("bruteforce"))
web_attack = safe_dict(status.get("web_attack"))

portscan_detected = bool(portscan.get("detected", False))
dos_detected = bool(dos.get("detected", False))
bruteforce_detected = bool(bruteforce.get("detected", False))
web_detected = bool(web_attack.get("detected", False))

active_alerts = []

if portscan_detected:
    active_alerts.append("Port Scan Attack Detected")

if bruteforce_detected:
    active_alerts.append("Brute Force Attack Detected")

if dos_detected:
    active_alerts.append("DoS Attack Detected")

if web_detected:
    active_alerts.append("Web Attack Detected")


# ============================================================
# SECURITY STATUS
# ============================================================

st.subheader("🚨 Security Status")
latest_threat_record = latest_live_module4_record(module4_output)
show_system_status(active_alerts, latest_threat_record)


# ============================================================
# LIVE ALERT EVIDENCE
# ============================================================

st.subheader("🔎 Live Alert Evidence")

if not active_alerts:
    st.info("No active alerts in the latest IDS status window.")
else:
    if portscan_detected:
        with st.expander(
            "🚨 Port Scan — Observed Evidence",
            expanded=True,
        ):
            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Unique Destination Ports",
                portscan.get("unique_ports")
                if portscan.get("unique_ports") is not None
                else "Not provided",
            )
            c2.metric(
                "SYN Packets",
                portscan.get("syn_packets")
                if portscan.get("syn_packets") is not None
                else "Not provided",
            )
            if portscan.get("source_ip"):
                c3.write("**Source IP**")
                c3.code(str(portscan["source_ip"]), language=None)
            if portscan.get("target_ip"):
                c4.write("**Target IP**")
                c4.code(str(portscan["target_ip"]), language=None)

    if bruteforce_detected:
        with st.expander(
            "🔐 Brute Force — Observed Evidence",
            expanded=True,
        ):
            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Failed Authentications",
                bruteforce.get("failed_authentications")
                if bruteforce.get("failed_authentications") is not None
                else "Not provided",
            )
            if bruteforce.get("service"):
                c2.write("**Service**")
                c2.code(str(bruteforce["service"]), language=None)
            if bruteforce.get("source_ip"):
                c3.write("**Source IP**")
                c3.code(str(bruteforce["source_ip"]), language=None)
            if bruteforce.get("target_ip"):
                c4.write("**Target IP**")
                c4.code(str(bruteforce["target_ip"]), language=None)

    if dos_detected:
        with st.expander(
            "⚡ DoS — Observed Evidence",
            expanded=True,
        ):
            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "SYN Packets",
                dos.get("syn_packets")
                if dos.get("syn_packets") is not None
                else "Not provided",
            )
            c2.metric(
                "Forward Packets",
                dos.get("forward_packets")
                if dos.get("forward_packets") is not None
                else "Not provided",
            )
            c3.write("**Protocols**")
            c3.code(
                ", ".join(str(x) for x in dos.get("protocols", []))
                if dos.get("protocols")
                else "Not provided",
                language=None,
            )
            if dos.get("target_ip"):
                c4.write("**Target IP**")
                c4.code(str(dos["target_ip"]), language=None)

    if web_detected:
        with st.expander(
            "🌐 Web Attack — Observed Evidence",
            expanded=True,
        ):
            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Suspicious Requests",
                web_attack.get("suspicious_requests")
                if web_attack.get("suspicious_requests") is not None
                else "Not provided",
            )
            if web_attack.get("source_ip"):
                c2.write("**Source IP**")
                c2.code(str(web_attack["source_ip"]), language=None)
            if web_attack.get("target_ip"):
                c3.write("**Target IP**")
                c3.code(str(web_attack["target_ip"]), language=None)
            c4.write("**Indicators**")
            indicators = web_attack.get("indicators", [])
            c4.code(
                ", ".join(str(x) for x in indicators)
                if indicators
                else "Not provided",
                language=None,
            )


# ============================================================
# MODULE 4 — THREAT ANALYSIS
# ============================================================

show_module4_analysis(module4_output, module4_health, module4_output_error)


# ============================================================
# LIVE NETWORK METRICS
# ============================================================

st.subheader("📊 Live Network Metrics")

metrics = st.columns(4)

with metrics[0]:
    st.metric("Packets", packets)

with metrics[1]:
    st.metric("Completed Flows", flows)

with metrics[2]:
    st.metric("Active Alerts", len(active_alerts))

with metrics[3]:
    st.metric("IDS Window", window_number)


# ============================================================
# LATEST TRAFFIC WINDOW
# ============================================================

window_files = get_window_files()
latest_file = window_files[0] if window_files else None

latest_mtime = (
    os.path.getmtime(latest_file) if latest_file else 0
)

latest_df = load_latest_window_cached(
    latest_file,
    latest_mtime,
)


# ============================================================
# TRAFFIC ACTIVITY HISTORY
# ============================================================

st.subheader("📈 Traffic Activity History")

file_signature = tuple(
    (path, os.path.getmtime(path))
    for path in window_files
)

history = load_history_cached(file_signature)

if history:
    history_df = pd.DataFrame(history).sort_values("Window")

    history_long = history_df.melt(
        id_vars=["Window"],
        value_vars=["Packets", "Completed Flows"],
        var_name="Metric",
        value_name="Count",
    )

    fig_history = px.line(
        history_long,
        x="Window",
        y="Count",
        color="Metric",
        markers=True,
        title="Traffic Volume and Flow Activity",
    )

    fig_history.update_layout(
        height=400,
        xaxis_title="IDS Window",
        yaxis_title="Count",
    )

    st.plotly_chart(
        fig_history,
        use_container_width=True,
    )
else:
    st.info("No traffic-window CSV files are available yet.")


# ============================================================
# CURRENT TRAFFIC FILE
# ============================================================

if latest_file:
    st.caption(
        "Latest traffic window: " + os.path.basename(latest_file)
    )

    if latest_df is not None:
        with st.expander("Preview latest traffic window"):
            st.dataframe(
                latest_df.head(20),
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# AUTO REFRESH
# ============================================================

time.sleep(1)
st.rerun()
