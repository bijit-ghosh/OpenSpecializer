# Notes for coding agents

* Run `make lint typecheck test` before proposing changes; `python scripts/production_readiness.py` must stay green.
* Never weaken a gate to make a test pass. If a gate blocks, fix the cause or change the config explicitly.
* Public contracts live in `openspecializer/core/schemas.py`; regenerate `schemas/` with `make schemas`.
* The transition table in `core/states.py` is the single source of truth for legal moves.
