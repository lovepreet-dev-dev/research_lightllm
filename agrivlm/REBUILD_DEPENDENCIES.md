# Rebuild dependencies

Downloadable libraries were removed to free disk space. Source code was not touched.
Run the command below from **this folder** before working on the project again.

## `.venv/` (236 MB) — removed 2026-11-01

```bash
python3.14 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

