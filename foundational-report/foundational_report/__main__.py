"""``python -m foundational_report RUN_DIR [--out report.html] [--json report.json]``"""
import argparse

from .report import write_report


def main():
    ap = argparse.ArgumentParser(prog="foundational_report")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="report.html")
    ap.add_argument("--json", dest="json_out", default="report.json")
    args = ap.parse_args()
    rec = write_report(args.run_dir, args.out, args.json_out)
    n_fail = sum(1 for c in rec["checks"] if c["status"] == "fail")
    print(f"report -> {args.out} (+{args.json_out}); "
          f"{len(rec['checks'])} checks, {n_fail} failing, "
          f"decode={rec['decode']['status']}")


if __name__ == "__main__":
    main()
