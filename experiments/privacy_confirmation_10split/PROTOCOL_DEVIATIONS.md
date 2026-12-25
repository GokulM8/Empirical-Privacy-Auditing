# Protocol Deviations

Timestamped entries. None at freeze (2026-10-26T05:08:10Z UTC).

## 2026-10-26T05:09:38Z: smoke checker fix (no protocol change)

The first smoke run reported `finite: false`. The cause was the checker in `run_pc10.smoke_checks`, not the data: it included the repaired-MPS configuration columns, which are blank by design for the other methods. All metric columns were finite. The checker now excludes those configuration columns, and the smoke run is repeated. Metrics, endpoints and generators are unchanged.
