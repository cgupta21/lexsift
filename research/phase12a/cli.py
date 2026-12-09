"""CLI for running Phase 12A reproducible detection quality benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.pipeline import RobertaOnnxEngine
from research.phase12a.report import build_report_payload, write_reports
from research.phase12a.runner import run_benchmark_records, verify_browser_parity
from research.phase12a.schema import (
    BenchmarkRecord,
    validate_record,
    validate_split_isolation,
)

ROOT = Path(__file__).resolve().parent.parent.parent


def load_records(path: Path) -> list[BenchmarkRecord]:
    records: list[BenchmarkRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            records.append(validate_record(json.loads(s)))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LEXSIFT Phase 12A Detection Quality Benchmark")
    parser.add_argument("--input", required=True, help="Path to versioned JSONL dataset.")
    parser.add_argument("--dataset-version", default="dev-fixture-v1", help="Dataset version label.")
    parser.add_argument(
        "--split",
        default="development",
        choices=["development", "calibration", "validation", "final_holdout", "all"],
        help="Split to evaluate (final_holdout blocked by default).",
    )
    parser.add_argument(
        "--allow-holdout-audit",
        action="store_true",
        help="Explicitly unlock final_holdout evaluation (restricted).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "research" / "results" / "phase12a"),
        help="Output directory for JSON and CSV reports.",
    )
    args = parser.parse_args(argv)

    all_records = load_records(Path(args.input))
    isolation_errors = validate_split_isolation(all_records)
    if isolation_errors:
        print("Split isolation errors detected:", file=sys.stderr)
        for err in isolation_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    if args.split == "final_holdout" and not args.allow_holdout_audit:
        print(
            "ERROR: final_holdout is blocked from routine development/tuning commands.",
            file=sys.stderr,
        )
        return 3

    if args.split == "all":
        selected = [
            r for r in all_records if args.allow_holdout_audit or r.split != "final_holdout"
        ]
    else:
        selected = [r for r in all_records if r.split == args.split]

    engine = RobertaOnnxEngine()
    engine.load()
    parity = verify_browser_parity(
        engine, ROOT / "research" / "fixtures" / "browser_parity_fixtures.json"
    )
    predictions = run_benchmark_records(engine, selected)
    payload = build_report_payload(
        dataset_version=args.dataset_version,
        records=selected,
        predictions=predictions,
        parity=parity,
        split_isolation_errors=isolation_errors,
    )
    paths = write_reports(payload, Path(args.out_dir))
    print(
        json.dumps(
            {
                "status": "ok",
                "recordsEvaluated": len(selected),
                "parity": parity,
                "overallBinary": payload["overallBinary"],
                "reports": {k: str(v) for k, v in paths.items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
