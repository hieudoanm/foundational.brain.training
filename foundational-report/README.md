# foundational-report

Run reporting — `foundational_report`: signal QC checks, event-alignment
checks, an evoked-response probe, and a self-contained HTML + JSON report
for any preprocessed run directory. Inspired by neuroai's `neuralreport`.

```bash
PYTHONPATH=foundational-fetch:foundational-set:foundational-train:foundational-bench:foundational-report \
  python -m foundational_report data/ucl_opm_auditory/preprocessed/run-001 \
  --out report.html --json report.json
```
