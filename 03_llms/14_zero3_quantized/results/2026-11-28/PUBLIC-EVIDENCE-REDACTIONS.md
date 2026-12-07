# Public Evidence Redactions

## Setup logs

The public `setup.log` copies for stages A, B0, B1, C1, and C2 replace private
IPv4 address strings in `10.0.0.0/8` with `[PRIVATE_IP_REDACTED]`. All other
bytes in those five logs match the archived originals.

## Rank reports

The twelve public rank JSON reports replace only `rank_assignments[0].hostname`
and `rank_assignments[1].hostname`. Each of the three recorded hostnames maps
to one distinct label, `research-node-1`, `research-node-2`, or `research-node-3`.
The same hostname receives the same label across all runs and ranks. The
original hostname strings and their lookup table are private.

An earlier public copy assigned one label to all three hosts. The corrected
labels restore the host relationships recorded in the archives. Every other
byte of each rank report, including its run identifiers and measurements, matches
the archived original. All six completion manifests match byte for byte.

## Checksums

`SHA256SUMS.txt` covers the public evidence, including the redacted files and
this note. The original archives retain the SHA-256 hashes recorded in
[REPRODUCIBILITY.md](../../REPRODUCIBILITY.md). The correction used the original
records without rerunning the experiments.
