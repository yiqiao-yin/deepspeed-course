# ZeRO-3 BF16 and NF4 evidence manifest

The hardware-validated source is commit `2f7bd0ad73f69c436068e8255756d2bccc09a5c3` on `feature/zero3-quantization`. The two DeepSpeed configs are byte-identical across arms and archives. The archived `uv.lock` SHA-256 is `8f4831474ee9d1b7ad0d0585a0ed8a3b82b5a91b347953858a85ba09bd27b8ed`.

## Original evidence

| Archive | SHA-256 |
| --- | --- |
| `A-20261128T005453Z.tar.gz` | `1c2cdcd6d1e165948d0c980bfc01b8429b19a2fe860e82bb9b8e2f0852a6e10e` |
| `Stage-B-comparison.tar.gz` | `711ae04c11023dea30b3008c222704871acf580e745c2e02410c9cfa93376a75` |
| `Stage-C-comparison.tar.gz` | `400dacd5fa77d2bd83cbfa1e0dac4bdc86ae850f864502b56b61ec4d91dd0c3e` |

These filenames and digests identify the original reviewer-held archives. Each has a companion `.sha256` sidecar. Validate the digest before inspecting the contents. The archives contain raw infrastructure details and are separate from this manifest.

| Model | Recorded Hugging Face checkpoint revision |
| --- | --- |
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |

| Evidence directory | Run ID | Model | Arm | GPU pair | Launcher coverage |
| --- | --- | --- | --- | --- | --- |
| `A-20261128T005453Z` | `bf16-88vk6z4g` | 0.6B | BF16 | A | Archived, exit 0, 20 s |
| `B0-20261128T012943Z` | `bf16-6afirxf8` | 0.6B | BF16 | B | Archived, exit 0, 16 s |
| `B1-20261128T013755Z` | `nf4-lyz09vug` | 0.6B | NF4 | B | Archived, exit 0, 18 s |
| `C1-20261128T020616Z` | `bf16-kigzgn31` | 4B | BF16 | C | Archived, exit 0, 23 s |
| `C1-20261128T020616Z` | `bf16-q6x075dz` | 4B | BF16 | C (reported) | Complete rank files, launcher and timing unverified |
| `C2-20261128T021640Z` | `nf4-j0_ir2gd` | 4B | NF4 | C | Archived, exit 0, 26 s |

A, B, and C represent distinct pairs of NVIDIA A40 GPUs (46,068 MiB per device, NVIDIA driver 595.112.07). The observed launch topology was one Linux node with two ranks. The rank probe passed NCCL checks. The logs show image NCCL package 2.25.1-1 and an installed Python wheel for NCCL 2.28.9. The runtime library version was not recorded. GPU identities and other infrastructure details remain in the original evidence.

The pinned checkpoint repositories include Apache-2.0 license files. The patch references these models without distributing checkpoint weights.

## Measurement sources

- For each run, inspect `runs/<run-id>/measurements_complete.json` and both `<arm>_rank*.json` files. Compare the three parameter snapshots and join matching rows by parameter name, allowing for the PEFT wrapper. Check `logical_elements`, `quant_shape`, `ds_numel`, `shard_elements`, `shard_dtype`, `shard_device`, and `ds_padding_elements`. Derive memory values from `gpu_memory` and sum `after_engine.parameter_details[].shard_bytes`.
- For source, checkpoint, and environment provenance, inspect `git-sha.txt`, `branch.txt`, `model-revision.txt`, `snapshot.txt` or `environment-checkpoint.log`, `hardware.txt`, `rank-device-probe.log`, both configs, `setup.log`, and `uv.lock`. The rank reports include library versions. The snapshot records support the checkpoint provenance, while the launch command itself does not pin a revision.
- For run coverage, compare `stdout.log`, `stderr.log`, `start-utc.txt`, `end-utc.txt`, `runtime-seconds.txt`, and `exit-code.txt` with the manifests. Keep C1's `validation-initial-error.log` alongside `validation.log`. The first validator expected one run directory and failed to unpack two. The later validation covered both result sets. Only `bf16-kigzgn31` is named in the archived C1 launch log.

## Raw memory values

All values are integer bytes per rank. Each paired rank report agrees. The BF16 result sets have the same values within each checkpoint, including the extra C1 set with incomplete launch provenance.

| Evidence | Allocated before load | Allocated after engine | Peak allocated through engine init | All backing shards after engine |
| --- | ---: | ---: | ---: | ---: |
| A and B0 | 0 | 638670848 | 1095325696 | 606142464 |
| B1 | 0 | 278244352 | 1182095360 | 270794752 |
| C1 (both result sets) | 0 | 4077547008 | 5211516416 | 4055498240 |
| C2 | 0 | 1387291136 | 4299681792 | 1313996288 |

Convert with `Decimal(byte_count) / Decimal(2**20)` and round once to two places, ties to even. For changes, compute `100 * (NF4 - BF16) / BF16` from the integer bytes before rounding. For 4B backing shards the exact values are 3867.625 MiB and 1253.125 MiB. The display values are 3867.62 MiB and 1253.12 MiB.

## Recreate an initialization run

Use a separate checkout at the hardware-validated commit and run `uv sync --locked` from the lab directory on the two-GPU Linux host. Verify the full Git SHA and a clean working tree. Set `HF_HOME` to a new private cache directory. The following example prepares Qwen3-4B. For the 0.6B control, substitute its model ID and revision from the table.

```bash
export HF_HOME="$(mktemp -d)"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=0
export MODEL=Qwen/Qwen3-4B
export MODEL_REVISION=1cfa9a7208912126459214e8b04321603b3df60c
uv run --locked python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

revision = os.environ["MODEL_REVISION"]
snapshot = Path(snapshot_download(os.environ["MODEL"], revision=revision))
assert snapshot.name == revision
assert (snapshot / "config.json").is_file()
# The experiment passes a model ID, which resolves the cached "main" ref.
ref = snapshot.parent.parent / "refs" / "main"
ref.parent.mkdir(exist_ok=True)
ref.write_text(revision, encoding="utf-8")
PY
export HF_HUB_OFFLINE=1
uv run --locked python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

snapshot = Path(snapshot_download(os.environ["MODEL"], local_files_only=True))
assert snapshot.name == os.environ["MODEL_REVISION"]
print(snapshot.name)
PY
# Launch separately, retaining stdout, stderr, and exit status for each arm.
uv run --locked deepspeed --num_gpus=2 train_zero3.py \
  --arm bf16 --model "$MODEL" --output-dir results/bf16
uv run --locked deepspeed --num_gpus=2 train_zero3.py \
  --arm nf4 --model "$MODEL" --output-dir results/nf4
```

Proceed to the GPU launches only if both Python commands exit successfully. The offline resolution check is a reproducibility procedure for future runs. The archived evidence records snapshot verification and launch arguments, but does not establish that this exact cache-preparation procedure was used.
