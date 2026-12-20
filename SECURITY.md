# Security Policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately via GitHub Security Advisories
("Report a vulnerability" on the repository's Security tab). Do not open public issues for security reports. We aim
to acknowledge within 3 business days.

## Security model

See [docs/DESIGN.md#threat-model-abridged](docs/DESIGN.md#threat-model-abridged). In short:

* Auditor verdicts are Ed25519-signed; the pipeline only holds the public key.
* Transition logs are hash-chained; artifacts are content-addressed and write-once.
* The engine refuses to run without an auditor key, a budget for every stage, or a valid config.
* PII is scrubbed at ingest and re-verified by the Auditor before training and promotion.

## Supported versions

Only the latest minor release receives security fixes.
