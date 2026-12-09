"""Offline threat analysis for explicit Module 1/2-compatible JSON input."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from src.threat_analysis import ThreatAnalysisConfig, ThreatAnalyzer


def _is_dataset_record(record: dict) -> bool:
    input_source = record.get("input_source", {})
    source_type = input_source.get("type") if isinstance(input_source, dict) else None
    flow_id = str(record.get("flow_id", ""))
    return (
        str(source_type).casefold() == "dataset"
        or flow_id.casefold().startswith("dataset-row-")
    )


def _is_shared_dashboard_output(path: Path) -> bool:
    return (
        path.name.casefold() == "threat_analysis.json"
        and path.parent.name.casefold() == "ids_shared"
    )


def main() -> int:
    project_root = Path(__file__).parent.resolve()
    default_output = project_root / "results" / "module4" / "offline_threat_analysis.json"

    parser = argparse.ArgumentParser(
        description="Analyze Module 1/2 prediction results."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Explicit offline Module 2-compatible result JSON (one result or a list)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Offline output path (defaults to results/module4/offline_threat_analysis.json)",
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=20,
        help="Bounded recent-flow history size",
    )

    args = parser.parse_args()
    input_path = args.input

    try:
        with input_path.open("r", encoding="utf-8") as input_file:
            input_data = json.load(input_file)

        if isinstance(input_data, dict):
            flows = [input_data]
            return_single = True
        elif isinstance(input_data, list):
            flows = input_data
            return_single = False
        else:
            raise ValueError(
                "Input JSON must contain one result object or a list of result objects"
            )

        if any(not isinstance(flow, dict) for flow in flows):
            raise TypeError("Every input result must be a JSON object")
        if any(_is_dataset_record(flow) for flow in flows) and _is_shared_dashboard_output(args.output):
            raise ValueError(
                "Dataset predictions cannot be written to the shared live dashboard output. "
                "Use the local offline output path or run run_live_module4.py for live windows."
            )

        analyzer = ThreatAnalyzer(ThreatAnalysisConfig(window_size=args.window_size))
        results = [
            analyzer.analyze(
                flow,
                integration_source=flow.get("integration_source", "test/demo"),
            )
            for flow in flows
        ]

        output_data = results[0] if return_single and results else results

        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp_output = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(args.output.parent),
                prefix=f"{args.output.name}.",
                suffix=".tmp",
                delete=False,
            ) as output_file:
                tmp_output = Path(output_file.name)
                json.dump(
                    output_data,
                    output_file,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                output_file.write("\n")

            tmp_output.replace(args.output)
        finally:
            if tmp_output is not None and tmp_output.exists():
                tmp_output.unlink()

    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(f"Module 4 error: {exc}", file=sys.stderr)
        return 1

    print(f"Module 4 threat analysis written to: {args.output}")
    print(f"Analyzed flows: {len(results)}")
    print(f"Input source: {input_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())