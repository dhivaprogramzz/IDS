import unittest

from src.threat_analysis import BehavioralThreatAnalyzer


def make_rows(count, ports=None, syn_flags=0, packet_rate=1.0):
    ports = ports or [443]
    return [
        {
            "Destination Port": ports[index % len(ports)],
            "SYN Flag Count": syn_flags,
            "Subflow Fwd Packets": 2,
            "Fwd Packetss": packet_rate,
            "Flow Duration": 1000,
        }
        for index in range(count)
    ]


class BehavioralThreatAnalysisTests(unittest.TestCase):
    def test_ordinary_single_port_window_is_low_risk(self):
        analyzer = BehavioralThreatAnalyzer()

        result, history_item = analyzer.analyze_window(
            make_rows(3),
            window_number=1,
            timestamp="2026-10-20 12:00:00",
        )

        self.assertEqual(result["score"], 0)
        self.assertEqual(result["status"], "LOW")
        self.assertEqual(result["classification"], "normal")
        self.assertEqual(history_item["metrics"]["flow_count"], 3)

    def test_port_probing_with_syn_activity_is_flagged_independently(self):
        analyzer = BehavioralThreatAnalyzer()

        result, _ = analyzer.analyze_window(
            make_rows(5, ports=[20, 21, 22, 23, 24], syn_flags=1),
            window_number=2,
            timestamp="2026-10-20 12:00:02",
        )

        self.assertGreaterEqual(result["score"], 25)
        self.assertEqual(result["classification"], "potential_threat")
        self.assertIn("destination_port_probing", result["indicators"])
        self.assertTrue(any("distinct destination ports" in item for item in result["evidence"]))

    def test_gradual_port_diversity_increase_is_detected_before_four_ports(self):
        analyzer = BehavioralThreatAnalyzer()
        _, baseline_item = analyzer.analyze_window(
            make_rows(5, ports=[443], syn_flags=1),
            window_number=1,
            timestamp="2026-10-20 12:00:00",
        )
        analyzer.commit(baseline_item)

        result, _ = analyzer.analyze_window(
            make_rows(5, ports=[80, 443, 8080], syn_flags=1),
            window_number=2,
            timestamp="2026-10-20 12:00:02",
        )

        self.assertEqual(result["score"], 25)
        self.assertEqual(result["status"], "MEDIUM")
        self.assertIn("destination_port_probing", result["indicators"])
        self.assertTrue(any("increased" in item for item in result["evidence"]))

    def test_flow_count_increase_uses_recent_window_baseline(self):
        analyzer = BehavioralThreatAnalyzer()
        baseline, baseline_item = analyzer.analyze_window(
            make_rows(4),
            window_number=1,
            timestamp="2026-10-20 12:00:00",
        )
        self.assertEqual(baseline["score"], 0)
        analyzer.commit(baseline_item)

        result, _ = analyzer.analyze_window(
            make_rows(12),
            window_number=2,
            timestamp="2026-10-20 12:00:02",
        )

        self.assertIn("connection_volume_increase", result["indicators"])
        self.assertEqual(result["status"], "MEDIUM")

    def test_packet_rate_spike_uses_recent_baseline(self):
        analyzer = BehavioralThreatAnalyzer()
        _, baseline_item = analyzer.analyze_window(
            make_rows(5, packet_rate=2),
            window_number=1,
            timestamp="2026-10-20 12:00:00",
        )
        analyzer.commit(baseline_item)

        result, _ = analyzer.analyze_window(
            make_rows(5, packet_rate=20),
            window_number=2,
            timestamp="2026-10-20 12:00:02",
        )

        self.assertIn("forward_packet_rate_spike", result["indicators"])
        self.assertEqual(result["status"], "MEDIUM")

    def test_duration_shift_is_reported_relative_to_baseline(self):
        analyzer = BehavioralThreatAnalyzer()
        _, baseline_item = analyzer.analyze_window(
            make_rows(5),
            window_number=1,
            timestamp="2026-10-20 12:00:00",
        )
        analyzer.commit(baseline_item)
        shorter_rows = make_rows(5)
        for row in shorter_rows:
            row["Flow Duration"] = 400

        result, _ = analyzer.analyze_window(
            shorter_rows,
            window_number=2,
            timestamp="2026-10-20 12:00:02",
        )

        self.assertIn("shorter_flow_duration_shift", result["indicators"])

    def test_risk_decays_when_indicators_subside(self):
        analyzer = BehavioralThreatAnalyzer()
        threat, history_item = analyzer.analyze_window(
            make_rows(5, ports=[20, 21, 22, 23, 24], syn_flags=1),
            window_number=1,
            timestamp="2026-10-20 12:00:00",
        )
        analyzer.commit(history_item)

        decayed, _ = analyzer.analyze_window(
            make_rows(2),
            window_number=2,
            timestamp="2026-10-20 12:00:02",
        )

        self.assertLess(decayed["score"], threat["score"])
        self.assertEqual(decayed["status"], "MEDIUM")
        self.assertIn("decaying", decayed["evidence"][0])

    def test_persisted_history_is_bounded(self):
        history = [
            {"window": index, "metrics": {"flow_count": index}}
            for index in range(1, 8)
        ]

        analyzer = BehavioralThreatAnalyzer(window_size=3, history=history)

        self.assertEqual(len(analyzer.history), 3)
        self.assertEqual(analyzer.history[0]["window"], 5)

    def test_invalid_rows_are_rejected(self):
        analyzer = BehavioralThreatAnalyzer()

        with self.assertRaises(TypeError):
            analyzer.analyze_window(
                [{"Destination Port": 80}, "not-a-row"],
                window_number=1,
                timestamp="2026-10-20 12:00:00",
            )


if __name__ == "__main__":
    unittest.main()
