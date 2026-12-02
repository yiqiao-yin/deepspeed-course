---
sidebar_position: 20
description: Compare BF16 and NF4 ZeRO-3 weight partitioning during engine initialization.
---

# Measuring NF4 partitioning with ZeRO-3

**Example:** [`03_llms/14_zero3_quantized`](https://github.com/yiqiao-yin/deepspeed-course/blob/main/03_llms/14_zero3_quantized)

The earlier [QLoRA memory lab](./qlora-memory.md) compares allocated memory during training with ZeRO-2. This lab uses the parameter reports to answer a different question: when does ZeRO-3 split BF16 and NF4 weight payloads across ranks?

## Research question

[Issue #124](https://github.com/yiqiao-yin/deepspeed-course/issues/124) asked whether NF4 prevents ZeRO-3 from partitioning Qwen3-4B base-model parameters. The original working hypothesis was that the quantized model would bypass partitioning and leave packed weights replicated across ranks.

**Baseline:** Stage-matched BF16 ZeRO-3 on each checkpoint. The 0.6B BF16 control was run on two GPU pairs before interpreting the NF4 comparison. The 4B BF16 control provides the baseline for the primary 4B comparison.

**Budget:** Two NVIDIA A40 GPUs on one node with one rank per GPU. Each launch loads one checkpoint, attaches LoRA, and initializes ZeRO-3 with zero training steps. Each NF4 setting has one documented launch.

The archives contain six complete measurement sets and independently preserved execution records for five launches. The extra 4B BF16 set lacks its own launcher log and timing record.

The diagnostic builds on [ZeRO](https://arxiv.org/abs/1910.02054), [LoRA](https://arxiv.org/abs/2106.09685), and [QLoRA](https://arxiv.org/abs/2305.14314), which introduced NF4. It follows the course’s [QLoRA lab](https://github.com/yiqiao-yin/deepspeed-course/tree/main/03_llms/13_qlora) for adapter and quantization setup, and uses the course’s MIT-licensed RunPod tooling.

## Configuration and measurements

The hardware-validated commit is `2f7bd0ad73f69c436068e8255756d2bccc09a5c3`. The archived runs invoked `train_zero3.py`. The current `measure_zero3.py` entry point and its type annotations were validated offline. The manual RunPod runs used two NVIDIA A40 GPUs per node, 46,068 MiB reported per GPU, and driver 595.112.07. The rank probe recorded distinct GPUs and successful NCCL checks. Launcher logs report image NCCL package 2.25.1-1, while the locked Python environment installed `nvidia-nccl-cu12==2.28.9`. The logs do not identify the NCCL library loaded at runtime. The environment used Python 3.12, uv 0.13.4, Torch 2.11.0+cu128, DeepSpeed 0.20.0, Transformers 5.16.1, bitsandbytes 0.50.2, PEFT 0.20.0, and huggingface-hub 1.33.0.

Both arms used ZeRO-3, BF16 compute, microbatch size 1 per GPU, gradient accumulation 4, and LoRA rank 8, alpha 16, dropout 0, with no bias. The NF4 arm used double quantization, block size 64, and packed `uint8` weights. The models were `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-4B`. Checkpoint revisions, run IDs, archive checksums, and raw integer byte counts are in the [reproducibility manifest](https://github.com/yiqiao-yin/deepspeed-course/blob/main/03_llms/14_zero3_quantized/REPRODUCIBILITY.md).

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

## Try the lab

From `03_llms/14_zero3_quantized`, run the configuration plans locally. They need Python 3.12 and use no GPU or model download.

```bash
./run_deepspeed.sh bf16 --plan
./run_deepspeed.sh nf4 --plan
```

For a two-GPU run, consult the lab README for the locked setup, checkpoint cache, direct Linux commands, and platform-specific instructions. Use the raw integer counts in the manifest to reproduce the memory table.
