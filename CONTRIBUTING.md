# Contributing

```bash
pip install -e ".[dev,otel]"
make lint typecheck test security
python scripts/production_readiness.py
```

Ground rules:

1. **Determinism**: no unseeded randomness, no wall-clock values in hashed records, deterministic tie-breaks.
2. **Fail closed**: new gates and checks must BLOCK on missing evidence or exceptions; add a test proving it.
3. **No silent fallbacks**: if something can degrade, it must be explicit in config and visible in telemetry.
4. **Schemas**: if you change a public model, run `make schemas` and commit `schemas/`; CI fails on stale schemas.
5. Keep coverage at or above 90%, keep `mypy --strict` and `ruff` clean, and keep `bandit -lll` with no findings.
