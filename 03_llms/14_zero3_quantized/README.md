# ZeRO-3 parameter partitioning with BF16 and NF4

## What this demonstrates

[Issue #124](https://github.com/yiqiao-yin/deepspeed-course/issues/124) asked whether NF4 prevents ZeRO-3 from partitioning Qwen3-4B base-model parameters. The original working hypothesis was that the quantized model would bypass partitioning and leave packed weights replicated across ranks. Once the BF16 control shows half-size shards, finding half of each NF4 packed payload in its primary backing shard on each rank would falsify the replication prediction for this setup.

**Baseline:** Stage-matched BF16 ZeRO-3 on each checkpoint. The 0.6B BF16 control was run on two GPU pairs before interpreting the NF4 comparison. The 4B BF16 control provides the baseline for the primary 4B comparison.

**Budget:** Two NVIDIA A40 GPUs on one node with one rank per GPU. Each launch loads one checkpoint, attaches LoRA, and initializes ZeRO-3 with zero training steps. Each NF4 setting has one documented launch.

The archives contain six complete measurement sets and independently preserved execution records for five launches. The extra 4B BF16 set lacks its own launcher log and timing record.

The diagnostic builds on [ZeRO](https://arxiv.org/abs/1910.02054), [LoRA](https://arxiv.org/abs/2106.09685), and [QLoRA](https://arxiv.org/abs/2305.14314), which introduced NF4. It follows the course’s [QLoRA lab](https://github.com/yiqiao-yin/deepspeed-course/tree/main/03_llms/13_qlora) for adapter and quantization setup, and uses the course’s MIT-licensed RunPod tooling.

## Configuration and measurements

The hardware-validated commit is `2f7bd0ad73f69c436068e8255756d2bccc09a5c3`. The publication revision adds a CPU preflight and an explicit CPU plan mode. The GPU measurement procedure and configurations are unchanged. The manual RunPod runs used two NVIDIA A40 GPUs per node, 46,068 MiB reported per GPU, and driver 595.112.07. The rank probe recorded distinct GPUs and successful NCCL checks. Launcher logs report image NCCL package 2.25.1-1, while the locked Python environment installed `nvidia-nccl-cu12==2.28.9`. The logs do not identify the NCCL library loaded at runtime. The environment used Python 3.12, uv 0.13.4, Torch 2.11.0+cu128, DeepSpeed 0.20.0, Transformers 5.16.1, bitsandbytes 0.50.2, PEFT 0.20.0, and huggingface-hub 1.33.0.

Both arms used ZeRO-3, BF16 compute, microbatch size 1 per GPU, gradient accumulation 4, and LoRA rank 8, alpha 16, dropout 0, with no bias. The NF4 arm used double quantization, block size 64, and packed `uint8` weights. The models were `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-4B`. Checkpoint revisions, run IDs, archive checksums, and raw integer byte counts are in the [reproducibility manifest](REPRODUCIBILITY.md).

The rank reports record three snapshots:

1. `before_lora` after loading the model.
2. `before_engine` after attaching LoRA and freezing base weights.
3. `after_engine` after `deepspeed.initialize()`.

The projection cohort contains q, k, v, o, gate, up, and down weights in every transformer layer. Identify all seven by name and verify they are frozen after LoRA. The BF16 weights can still be trainable at the first snapshot. Compare the same projection names across stages, accounting for the PEFT wrapper. Report embeddings, normalization, and adapters separately. Logical NF4 counts use the product of the original quantization shape. BF16 counts use the uncompressed element count. Shard bytes use the backing tensor's element size.

For a partitioned weight, `local_elements` counts the transient parameter view. That view can be empty outside a gather or expose the full payload during a gather. In the after-engine reports, the views have zero elements while the backing shards are present. Use the backing shard capacity (`ds_tensor.numel()`) relative to the full representation size that ZeRO partitions (`ds_numel`) and account for padding to measure the per-rank share. The eligible rows have zero padding, so the ratio is exactly 1/2 for BF16 logical elements and NF4 packed elements. The NF4 logical count comes from the original quantization shape.

## Initialization pathways

```mermaid
flowchart LR
    subgraph BF["BF16"]
        direction TB
        BLoad["Load BF16 model<br/>Half-size shards per rank"]
        BLoRA["Attach LoRA<br/>Base shards retained"]
        BEngine["Initialize DeepSpeed engine<br/>Base shards retained"]
        BFinal["Final BF16 backing shards<br/>Rank 0: half · Rank 1: half"]
        BLoad --> BLoRA --> BEngine --> BFinal
    end

    subgraph NF["NF4"]
        direction TB
        NLoad["Load NF4 model<br/>Full packed payload/rank"]
        NLoRA["Attach LoRA<br/>Full packed payload/rank"]
        NEngine["Initialize DeepSpeed engine<br/>Split packed payload"]
        NFinal["Final NF4 backing shards<br/>Rank 0: half · Rank 1: half"]
        NLoad --> NLoRA --> NEngine --> NFinal
    end

    BF ~~~ NF

    classDef deep   fill:#08182a,stroke:#2d5a86,stroke-width:1.5px,color:#ffffff
    classDef dark   fill:#0a1f33,stroke:#2d5a86,stroke-width:1.5px,color:#ffffff
    classDef base   fill:#16324f,stroke:#3f6f9f,stroke-width:1.5px,color:#ffffff
    classDef bright fill:#1e5f8f,stroke:#63a3d0,stroke-width:1.5px,color:#ffffff
    classDef steel  fill:#28527a,stroke:#6aa2cd,stroke-width:1.5px,color:#ffffff

    class BLoad,NLoad,BEngine base
    class BLoRA,NLoRA steel
    class NEngine bright
    class BF,NF,BFinal,NFinal deep
```

NF4 partitioning first appears at engine initialization in the tested two-rank runs. Each half refers to its arm’s full projection-weight representation: BF16 elements or NF4 packed bytes. The diagram follows the base projection weights that are frozen at LoRA attachment. LoRA parameters and separate quantization state are outside its scope.

## Verified observations

| Model | Frozen projections | Logical projection elements | BF16 backing elements per rank at all three snapshots | NF4 packed bytes per rank at first two snapshots | NF4 backing bytes per rank after engine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 196 | 440,401,920 | 220,200,960 | 220,200,960 | 110,100,480 |
| Qwen3-4B | 252 | 3,633,315,840 | 1,816,657,920 | 1,816,657,920 | 908,328,960 |

- **Before LoRA and before engine.** BF16 already held half of the logical projection elements in backing shards on each rank. NF4 held the full packed payload in each rank's parameter views, with no ZeRO backing shards. BF16 base weights remained BF16 during LoRA attachment. NF4 preparation promoted nonquantized parameters to FP32 at the before-engine snapshot.
- **After engine.** All eligible projections had an available backing shard on the rank's CUDA device with zero padding. BF16 retained half of the logical elements per rank. NF4 held half of the full packed payload per rank. Each packed byte represents two logical weights, so each NF4 shard has one byte per four logical weights. The parameter views had zero local elements in both arms at this snapshot.
- **Other parameters.** The after-engine reports contain 702 sharded named tensors at 0.6B and 902 at 4B per rank. The projection cohort is a subset. Embeddings and normalization weights have BF16 backing shards. The named-parameter inventory has no independent output-head entry. Only LoRA adapters are trainable after attachment, with 5,046,272 logical parameters at 0.6B and 16,515,072 at 4B. Adapter shards are FP32 in BF16 runs and BF16 in NF4 runs.
- **Coverage.** At all three snapshots, every report has zero unknown logical counts and zero missing shards among ZeRO-managed tensors. The pre-engine NF4 tensors are unmanaged, so they do not count as missing shards in those snapshots.

| Model | Arm | End allocated MiB/rank | Peak allocated MiB/rank | Backing shard MiB/rank | `unknown_logical_parameter_tensors` per rank at each snapshot |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | BF16 | 609.08 | 1,044.58 | 578.06 | 0 |
| Qwen3-0.6B | NF4 | 265.35 | 1,127.33 | 258.25 | 0 |
| Qwen3-4B | BF16 | 3,888.65 | 4,970.09 | 3,867.62 | 0 |
| Qwen3-4B | NF4 | 1,323.02 | 4,100.50 | 1,253.12 | 0 |

The PyTorch allocator baseline was zero on each rank. The peak spans the interval from before loading through engine initialization. Backing shard bytes sum all named parameter shards and exclude separate quantization state. Allocated bytes omit reserved allocator memory and other device allocations outside PyTorch. Convert raw bytes by dividing by 1,048,576 and rounding once to two decimals with ties to even. Compute percentage changes from the raw byte counts. Despite a 56.43% lower end allocation, **0.6B NF4 increased peak allocated memory by 82.75 MiB per rank (7.92%)**. The 4B NF4 end and peak allocations decreased by 65.98% and 17.50%, respectively.

## Interpretation and limitations

In the tested two-GPU environment, NF4 quantization did not prevent ZeRO-3 from partitioning frozen projection weight payloads after DeepSpeed engine initialization. This contradicts the original replication hypothesis within the measured initialization-time scope.

Shard sizes and metadata establish the observed local payload partitioning. The evidence does not establish complementary shard contents, numerical reconstruction, quantization-state partitioning, successful distributed training, or compatibility beyond the tested configurations. The single peak reading cannot locate the operation behind the 0.6B increase. The arms differ in both model loading and PEFT preparation, so allocator differences apply to the implemented paths as a whole.

The 0.6B BF16 rank reports match across different GPU pairs after accounting for run ID and rank-assignment metadata. Both C1 BF16 result sets match after accounting for run ID. C1's first validator failed when it expected one run directory and found two. Its second validation covered both, but only one result set has a matching launcher log and timing record. Each NF4 arm has one run, so cross-rank agreement does not establish repeatability. Archived snapshot checks report the checkpoint revisions, while the launcher passes model IDs and the loader leaves the revision argument unset.

## Future Research Directions

This experiment establishes initialization-time parameter partitioning behavior under the tested two-GPU configurations. Additional experiments are necessary to determine whether these observations extend to broader distributed computing environments.

| Research direction | What remains unverified |
|---|---|
| Multi-GPU scalability | Whether NF4 partitioning follows the expected shard-size relationship across four or more GPUs. |
| Distributed training | Whether partitioning remains correct throughout forward passes, backward propagation, and optimizer updates. |
| Numerical reconstruction | Whether distributed shards can reconstruct the original quantized weight payload without numerical discrepancies. |
| Quantization-state partitioning | Whether auxiliary NF4 quantization metadata is distributed or replicated across ranks. |
| Alternative quantization methods | Whether INT8 and other quantization formats exhibit similar initialization behavior. |
| Model generalizability | Whether the findings extend beyond the tested Qwen3 checkpoints. |
| Initialization memory profiling | Which specific operations contributed to the increased peak memory observed in the Qwen3-0.6B NF4 configuration. |
| Experimental repeatability | Whether additional independent NF4 runs reproduce the observed partitioning and memory measurements. |
| Software compatibility | Whether the observed behavior persists across different versions of DeepSpeed, Transformers, PEFT, and bitsandbytes. |
| Training performance | Whether combining NF4 and ZeRO-3 affects throughput, convergence, computational overhead, or model quality. |

These directions represent proposed experiments rather than established findings. The current results should not be generalized beyond the configurations and initialization stages examined.

## Hardware requirements

Use Linux and two BF16-capable NVIDIA GPUs on one host, with a driver compatible with the locked CUDA 12.8 PyTorch build. Each rank needs its own visible device. Use a filesystem accessible to both ranks for results.

The current planning settings are 24 GB VRAM per GPU and 80 GB disk in the RunPod registry, and 64 GB host RAM, eight CPUs, and a two-hour wall-time limit in the SLURM launcher. These are planning estimates. The measured A40 runs do not establish minimum VRAM or disk requirements. Allow disk space for the model cache and locked dependencies. CPU-only machines can run the configuration plans and CPU regression tests. Set `ALLOW_CPU=1` to select the same configuration-only plan without passing `--plan`. Unset it before a GPU launch. GPU measurement requires two CUDA devices.

## Environment & Local Testing

Run the setup from this lab directory using the committed lockfile. The lab's `.python-version` selects the Python 3.12 minor version used by the locked lab and the CPU runner. The `src/` directory contains an unused scaffold stub. The current entry point `measure_zero3.py` performs only the initialization diagnostic. The hardware-tested commit used `train_zero3.py`. The publication rename and annotations were validated offline. The project locks PyTorch (CUDA 12.8), DeepSpeed, Transformers, PEFT, bitsandbytes, and their dependencies.

```bash
uv sync --locked
```

Run both lightweight plans with Python 3.12. They read the local config and need no package installation, model download, or GPU allocation.

```bash
python3 measure_zero3.py --arm bf16 --plan
python3 measure_zero3.py --arm nf4 --plan
./run_deepspeed.sh bf16 --plan
./run_deepspeed.sh nf4 --plan
./run_deepspeed.sh bf16 --plan --model Qwen/Qwen3-0.6B
./run_deepspeed.sh nf4 --plan --model Qwen/Qwen3-0.6B
bash -n run_deepspeed.sh
```

Both plans print the model, arm, and ZeRO stage, followed by this observed output:

```text
PASS: configuration structure valid. GPU measurements: NOT PERFORMED
```

Run all four lab suites on a Linux CPU host with the same command used in CI. The runner uses the CPU build of the lab’s PyTorch release and the same Transformers version as the lab lock. It checks synthetic tensors, stubbed GPU commands, mocked engine calls, and Transformers source. Use the locked project environment for GPU runs.

```bash
bash run_cpu_tests.sh
```

## Running it

Before running either arm, record the Git commit, resolved Hugging Face checkpoint revision, hardware and driver, and whether the model and dependencies were already cached. Pre-cache the exact revisions in the reproducibility manifest in an isolated Hugging Face cache. Use offline mode for both arms and verify that the model ID resolves to the intended cached revision. The loader resolves a model ID and does not pass a revision to Transformers. Each rank report records the selected model ID. Dependency locking covers the Python environment. Match GPU type, rank topology, and launch conditions across arms.

### Direct Linux launch

From the lab directory, run one arm per launch:

```bash
# Primary comparison (Qwen/Qwen3-4B is the default)
./run_deepspeed.sh bf16 --model Qwen/Qwen3-4B
./run_deepspeed.sh nf4 --model Qwen/Qwen3-4B

# Smaller control (run BF16 first and inspect its partitioning)
./run_deepspeed.sh bf16 --model Qwen/Qwen3-0.6B
./run_deepspeed.sh nf4 --model Qwen/Qwen3-0.6B
```

The launcher defaults to the BF16 arm. It and `measure_zero3.py` accept one `--model MODEL` argument, with choices `Qwen/Qwen3-4B` and `Qwen/Qwen3-0.6B`. Invoke `--plan` directly on the CPU or login node. It exits before GPU checks and model loading.

Run the 0.6B BF16 control first. After engine initialization, check each rank for partitioned base tensors, zero tensors classified as missing a DeepSpeed shard, and backing shard capacity consistent with the partition world size after accounting for padding. If the control fails, stop and diagnose the harness before attempting the NF4 or 4B runs. If the control passes, run 0.6B NF4 against the same revision and assess whether partitioning differs. Report matching partitioning as evidence against the hypothesis for that checkpoint. A 0.6B result qualifies the harness on the smaller checkpoint. The Qwen3-4B question requires both arms on Qwen3-4B.

### CoreWeave SLURM

Run `uv sync --locked` on the login node. Set `HF_HOME` to site-approved shared scratch so the same model cache is available on compute nodes. From this lab directory, submit one arm at a time. Choose a site-approved partition and wall-time limit suitable for initialization.

```bash
sbatch run_deepspeed.sh bf16
squeue -u "$USER"
job_id=12345  # Replace with the ID printed by sbatch.
tail -f "zero3_${job_id}.out"
# If you need to cancel: scancel "$job_id"
# After the first job and artifact check, submit the second arm:
sbatch run_deepspeed.sh nf4
```

Errors go to `zero3_<job-id>.err`. An expired or canceled job is incomplete. The batch script requests GPUs even if it receives `--plan`, so use the direct plan command for the no-allocation check.

### RunPod

The Stage A–C evidence comes from manual launches on two-GPU RunPod instances. Two GPUs are required to distinguish a one-half shard from a full local payload. Run both arms directly at the verified revision, retain the per-rank JSONs and launcher logs, and copy the evidence off the pod before terminating it.

The tested commit already includes the [RunPod API migration in PR #128](https://github.com/yiqiao-yin/deepspeed-course/pull/128). The following automated template selects BF16. Provisioning, artifact collection, and termination via this template were not exercised for this lab. Review the recommendation before launching. The 300-second dry-run cap bounds the launch and excludes setup. The `run` helper derives the persistent volume from the 80 GB registry estimate. Container disk is a separate allocation. The explicit 1,800-second collector wait includes setup and can be raised with `--wait-seconds` if the download and installation need more time.

```bash
uv run runpod/runpod_ctl.py recommend 03_llms/14_zero3_quantized
uv run runpod/runpod_ctl.py run 03_llms/14_zero3_quantized \
  --repo https://github.com/hallleedustin-alt/deepspeed-course \
  --branch feature/zero3-quantization \
  --dry-run --collect --wait --terminate --yes --wait-seconds 1800
uv run runpod/runpod_ctl.py pods
```

Set `RUNPOD_API_KEY` locally and confirm the branch resolves to the intended revision before launching. Verify shutdown in the RunPod console or with the final `pods` command, including after a failed run. The offline collector tests check that rank files match the manifest and that the collector writes the manifest only after retrieving both reports. The automated collector sends logs and rank reports through the repository’s public notification service. Use private transfer when these files contain infrastructure details that require restricted access.

### Reading the results

Each launcher invocation writes a unique `results/<arm>/<run-id>/` directory. A complete two-rank run contains `<arm>_rank0.json`, `<arm>_rank1.json`, and `measurements_complete.json`. Compare the per-rank `before_lora`, `before_engine` (after LoRA), and `after_engine` snapshots. Inspect ZeRO management, partition classification, and primary shard capacity alongside parameter-view size and shard payload bytes. Gathered views and padding can obscure partitioning if judged by size alone. Unknown logical counts appear as `null`. Packed elements describe storage and cannot substitute for logical counts.

Treat a nonzero exit, timeout, missing manifest, or missing or mismatched rank report as unsuccessful or incomplete. Verify that the manifest and rank reports agree on run ID, arm, and world size. The manifest records collection completion. It does not establish replication, cross-rank agreement, or scientific validity. Retain logs and any partial output with its failure status.

The Stage A launcher emitted this completion line. The excerpt omits the pod-local directory prefix.

```text
All rank measurements saved in …/runs/bf16-88vk6z4g
```

<!-- BEGIN PR125 RECORDED EVIDENCE -->
# Recorded benchmark evidence — PR #125

> These original records were recovered from the three checksum-verified private evidence archives. The links below point to per-run files checked against the archived originals.

This layout follows the accepted `03_llms/13_qlora/README.md` section **Recorded benchmark evidence**: direct file links to JSON measurements and available execution logs, rather than only an archive checksum.

| Stage | Model | Arm | Rank 0 JSON | Rank 1 JSON | Completion manifest | Execution log | Note |
|---|---|---|---|---|---|---|---|
| A | Qwen3-0.6B | BF16 | [Rank 0](results/2026-11-28/A-20261128T005453Z/runs/bf16-88vk6z4g/bf16_rank0.json) | [Rank 1](results/2026-11-28/A-20261128T005453Z/runs/bf16-88vk6z4g/bf16_rank1.json) | [Manifest](results/2026-11-28/A-20261128T005453Z/runs/bf16-88vk6z4g/measurements_complete.json) | [View stdout](results/2026-11-28/A-20261128T005453Z/stdout.log) | control |
| B0 | Qwen3-0.6B | BF16 | [Rank 0](results/2026-11-28/B0-20261128T012943Z/runs/bf16-6afirxf8/bf16_rank0.json) | [Rank 1](results/2026-11-28/B0-20261128T012943Z/runs/bf16-6afirxf8/bf16_rank1.json) | [Manifest](results/2026-11-28/B0-20261128T012943Z/runs/bf16-6afirxf8/measurements_complete.json) | [View stdout](results/2026-11-28/B0-20261128T012943Z/stdout.log) | matched small-model baseline |
| B1 | Qwen3-0.6B | NF4 | [Rank 0](results/2026-11-28/B1-20261128T013755Z/runs/nf4-lyz09vug/nf4_rank0.json) | [Rank 1](results/2026-11-28/B1-20261128T013755Z/runs/nf4-lyz09vug/nf4_rank1.json) | [Manifest](results/2026-11-28/B1-20261128T013755Z/runs/nf4-lyz09vug/measurements_complete.json) | [View stdout](results/2026-11-28/B1-20261128T013755Z/stdout.log) | matched small-model NF4 |
| C1 (primary) | Qwen3-4B | BF16 | [Rank 0](results/2026-11-28/C1-20261128T020616Z/runs/bf16-kigzgn31/bf16_rank0.json) | [Rank 1](results/2026-11-28/C1-20261128T020616Z/runs/bf16-kigzgn31/bf16_rank1.json) | [Manifest](results/2026-11-28/C1-20261128T020616Z/runs/bf16-kigzgn31/measurements_complete.json) | [View stdout](results/2026-11-28/C1-20261128T020616Z/stdout.log) | 4B baseline with archived launch |
| C1 (additional) | Qwen3-4B | BF16 | [Rank 0](results/2026-11-28/C1-20261128T020616Z/runs/bf16-q6x075dz/bf16_rank0.json) | [Rank 1](results/2026-11-28/C1-20261128T020616Z/runs/bf16-q6x075dz/bf16_rank1.json) | [Manifest](results/2026-11-28/C1-20261128T020616Z/runs/bf16-q6x075dz/measurements_complete.json) | Not independently archived for this additional set | extra set; independent launch/timing not archived |
| C2 | Qwen3-4B | NF4 | [Rank 0](results/2026-11-28/C2-20261128T021640Z/runs/nf4-j0_ir2gd/nf4_rank0.json) | [Rank 1](results/2026-11-28/C2-20261128T021640Z/runs/nf4-j0_ir2gd/nf4_rank1.json) | [Manifest](results/2026-11-28/C2-20261128T021640Z/runs/nf4-j0_ir2gd/measurements_complete.json) | [View stdout](results/2026-11-28/C2-20261128T021640Z/stdout.log) | 4B NF4 comparison |

Each archived launch directory additionally contains `stderr.log`, `setup.log`, `rank-device-probe.log`, `exit-code.txt`, `start-utc.txt`, `end-utc.txt`, `runtime-seconds.txt`, hardware/provenance records, and available validation logs. See [file checksums](results/2026-11-28/SHA256SUMS.txt) for a complete listing.

**Evidence scope:** six measurement sets and twelve rank reports; five independently documented launches. The additional C1 BF16 measurement set `bf16-q6x075dz` has its rank reports and manifest but lacks an independent launcher log and timing record. No additional runs were performed. The measurement stops after DeepSpeed engine initialization (zero training steps).

**Interpretation:** in the tested two-rank configuration, eligible BF16 and NF4 packed projection-weight backing payloads are partitioned after engine initialization; the logical weight count and packed NF4 payload size must not be conflated. Do not infer training success, NF4 quantization-state partitioning, broader-model generality, or statistical repeatability.

## Comparison with accepted PR #122 (`13_qlora`)

| Evidence practice | Accepted PR #122 | PR #125 review copy |
|---|---|---|
| Direct JSON links in README | Five benchmark JSON links | Twelve per-rank JSON links plus six manifests |
| Direct execution log links | Five run log links | Five archived launcher stdout links; corresponding stderr/setup files retained |
| Recalculation | `analyze_results.py` reads five JSON benchmark results | Reports and published memory totals can be independently checked; this preview does **not** claim a new analysis script |
| Runs and claims | Five complete training benchmark runs (3 RTX 3090, 2 RTX 4090), 40 steps per arm | Six initialization measurement sets; five archived launches; zero training steps |
| Outcome | Quantified QLoRA peak memory and training timing under ZeRO-2 | Tests NF4 packed-weight payload partitioning under ZeRO-3 after initialization |
| Known limitation | Small training sample and no model-quality claim | Extra C1 launch not independently archived, single NF4 launch per model setting, initialization only |

The recorded evidence is the basis for feedback on the current work. Additional GPU validation can be scoped after advisor review; no additional tests are implied by these links.
<!-- END PR125 RECORDED EVIDENCE -->
