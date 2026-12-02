# Public Evidence Redactions

The original research archives remain unchanged and retain their
original published SHA-256 checksums.

Five public setup.log copies were modified solely to replace
internal 10.x.x.x network addresses with:

[PRIVATE_IP_REDACTED]

The affected stages are A, B0, B1, C1, and C2.

The JSON measurements and completion manifests were not modified.

SHA256SUMS.txt records the hashes of the public evidence copies,
including the sanitized logs. It is separate from the original
archive checksums in REPRODUCIBILITY.md.

The experiments were not rerun.
## JSON hostname anonymization

The twelve public rank JSON reports have been anonymized.

Three original hostnames were consistently replaced with:
- research-node-1
- research-node-2
- research-node-3

Both hostname fields within each report remain consistent.

The mapping preserves relationships between measurement sets
without publishing the original machine identifiers.

The original archived JSON reports remain unchanged.

Numerical measurements, run identifiers, rank assignments,
and experimental results were not intentionally modified.

Numerical equivalence with the archived originals must be
verified independently before publication.
