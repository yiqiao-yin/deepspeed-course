# /// script
# requires-python = ">=3.9"
# ///
"""
runpod_ctl — find a GPU, start a pod, and run a course example on it.

    export RUNPOD_API_KEY=...                       # https://console.runpod.io/user/settings
    uv run runpod/runpod_ctl.py gpus --min-vram 24
    uv run runpod/runpod_ctl.py recommend 03_llms/06_grpo
    uv run runpod/runpod_ctl.py run 03_llms/06_grpo --yes
    uv run runpod/runpod_ctl.py pods
    uv run runpod/runpod_ctl.py terminate <podId>

Stdlib only — no dependencies beyond Python itself.

WHAT THIS DOES AND DOES NOT DO
------------------------------
Does:  queries the live GPU catalogue with prices, maps a course example to its
       VRAM/disk requirements, picks the cheapest GPU that fits, creates a pod
       whose start command clones this repository and runs the example, and
       reports cost as it goes.

Does not: stream container logs. RunPod's REST API exposes no log endpoint
       (see `Pod` schema — there is no logs field), so log retrieval is via SSH
       or the web console. `run` prints the exact SSH command to use.

COST WARNING
------------
`create` and `run` start billing immediately and keep billing until the pod is
terminated — not merely stopped. Both refuse to proceed without `--yes`, and
both print the hourly rate first. Always confirm with `pods` afterwards.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import pathlib
import re
import shlex
import subprocess
import uuid

# RunPod RETIRED rest.runpod.io -- it no longer resolves in public DNS at all
# (checked against the local resolver, 8.8.8.8 and 1.1.1.1), so every pod
# create/list/terminate in this file speaks GraphQL. Keep it that way: the
# REST host is not slow or deprecated, it is GONE, and a call to it fails as a
# DNS error that reads like the user's network being broken.
#
# The trap GraphQL brings with it: errors come back as HTTP **200** with an
# `errors` array in the body. Always go through _gql(), which checks for them.
GRAPHQL = "https://api.runpod.io/graphql"
REPO_URL = "https://github.com/yiqiao-yin/deepspeed-course.git"

# Result transport. RunPod's API exposes NO log endpoint (verified against both
# the REST OpenAPI spec and GraphQL introspection), so the pod cannot be read
# from — it has to push. ntfy.sh is a no-auth pub/sub with a CLIENT-CHOSEN
# topic, which avoids the chicken-and-egg of "the pod knows the URL but we
# don't". Same shape as writing run artefacts to S3, without needing creds.
NTFY = os.environ.get("DSC_NTFY_SERVER", "https://ntfy.sh")

# Default image: a `devel` tag is REQUIRED. The `runtime` variants ship no nvcc,
# so DeepSpeed cannot JIT-compile its fused CUDA ops and every example fails
# with `CUDA_HOME environment variable is not set`.
DRY_RUN_SECONDS = 300   # cap on the training step during --dry-run
MAX_POLL_ERRORS = 12     # consecutive poll failures before giving up
DEFAULT_MAX_HOURS = 6.0  # in-pod watchdog: hard ceiling on a pod's lifetime
DEFAULT_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

# Per-example requirements. min_vram is per GPU, in GB.
ZERO3_EXAMPLE = "03_llms/14_zero3_quantized"

EXAMPLES = {
    "01_basics/01_neuralnet": dict(min_vram=6, gpus=1, disk=20,
                               script="train_ds_enhanced.py", note="Trivial; any GPU."),
    "01_basics/02_convnet": dict(min_vram=6, gpus=1, disk=20,
                             script="train_ds.py", note="Synthetic MNIST."),
    "01_basics/03_convnet_cifar10": dict(min_vram=8, gpus=1, disk=30,
                                              script="cifar10_deepspeed.py",
                                              note="Downloads CIFAR-10 (~170 MB)."),
    "01_basics/04_rnn": dict(min_vram=8, gpus=2, disk=20,
                         script="train_rnn_deepspeed.py", note="Small LSTM."),
    "02_intermediate/01_bayesian_neuralnet": dict(min_vram=8, gpus=2, disk=20,
                                  script="parallel_tempering_mcmc.py",
                                  note="One temperature per rank; 2+ GPUs is the point."),
    "02_intermediate/02_rnn_stock_data": dict(min_vram=8, gpus=1, disk=20,
                                           script="train_rnn_stock_data_ds.py",
                                           note="Needs network egress for yfinance."),
    "02_intermediate/03_learning_to_rank": dict(min_vram=8, gpus=2, disk=20,
                                           script="train_learning_to_rank.py",
                                           note="Four LTR objectives, one scorer. "
                                                "Tiny model; 2 GPUs is to exercise "
                                                "QUERY-level sharding, not memory."),
    "02_intermediate/05_rl_trading": dict(
                                    min_vram=8, gpus=1, disk=8,
                                    script="train_rl.py",
                                    launcher="python",
                                    args="--method grpo --iters 120",
                                    note="launcher=python, and capacity.py "
                                         "is the argument rather than an "
                                         "assertion: the policies are 4,866 "
                                         "and 9,731 parameters, so ZeRO "
                                         "would shard 0.08 MB across the "
                                         "cards and pay an all-gather every "
                                         "step. The real bottleneck is a "
                                         "SEQUENTIAL rollout over 2,992 "
                                         "trading days -- the position on "
                                         "day t depends on the action on "
                                         "day t-1 -- which does not shard "
                                         "at all. Rent CORES. Needs no "
                                         "network: the price panel is "
                                         "committed, 659 KB, because vendor "
                                         "history is not immutable and this "
                                         "lab publishes numbers."),
    "02_intermediate/04_groupwise_ranking": dict(min_vram=8, gpus=2, disk=20,
                                           script="train_groupwise_ranking.py",
                                           note="GSF / SetRank vs a pointwise "
                                                "control. Memory is O(list_len^2) "
                                                "activation, not parameters."),
    "02_intermediate/06_riemann_scaling": dict(
        min_vram=16, gpus=1, disk=20,
        script="benchmark_zeta.py",
        launcher="python",
        args="--max-heights 8",
        note="launcher=python: this measures FLOAT "
             "PRECISION and kernel throughput on one card. There is no "
             "model, no optimizer and no gradient, so there is nothing "
             "for DeepSpeed to shard. The interesting axis is fp32 vs "
             "fp64, not one GPU vs many. Any 16 GB card runs it; the "
             "lab's point is sharpest on a datacentre card, where fp64 "
             "is 1/2 rate rather than the 1/64 of a GeForce part."),
    "03_llms/01_llm_finetuning": dict(min_vram=24, gpus=2, disk=80,
                           script="train_ds.py",
                           note="HuggingFace LLM fine-tuning with ZeRO."),
    "03_llms/02_trl_sft": dict(min_vram=24, gpus=2, disk=60,
                               script="train_trl_deepspeed.py",
                               note="Qwen3-0.6B SFT."),
    "03_llms/03_ocr": dict(min_vram=24, gpus=1, disk=60,
                               script="train_ds.py",
                               note="Qwen2-VL-2B; cap max_pixels to bound memory."),
    "03_llms/05_dpo": dict(min_vram=24, gpus=1, disk=60,
                               script="train_dpo.py",
                               note="Offline PO: no generation, so far cheaper "
                                    "than GRPO. The reference model is the "
                                    "swing factor; LoRA removes it."),
    "03_llms/04_reward_model": dict(min_vram=24, gpus=1, disk=60,
                                        script="train_reward_model.py",
                                        note="Pairs mean 2x forward passes per "
                                             "batch; halve micro_batch vs SFT."),
    "03_llms/06_grpo": dict(min_vram=24, gpus=1, disk=80,
                                script="grpo_gsm8k_train.py",
                                note="RL; memory driven by G rollouts."),
    "03_llms/07_online_dpo": dict(min_vram=24, gpus=2, disk=80,
                                      script="train_online_dpo.py",
                                      note="Generates during training AND holds "
                                           "a judge: budget like GRPO."),
    "03_llms/08_gpt_oss_lora": dict(min_vram=80, gpus=4, disk=200,
                                                       script="lora/train_ds.py",
                                                       note="gpt-oss-20b MoE; ~40 GB of weights."),
    "03_llms/09_multi_agency": dict(min_vram=24, gpus=1, disk=60,
                                            script="train_grpo_math.py",
                                            launcher="python",
                                            note="Multi-agent GRPO. Uses TRL directly, "
                                                 "NOT the deepspeed launcher."),
    "03_llms/10_deepseek_from_scratch": dict(min_vram=8, gpus=1, disk=20,
                                    script="train_deepseek_from_scratch.py",
                                    note="MLA from the paper. Tiny model; the "
                                         "KV cache is an INFERENCE cost, so "
                                         "ZeRO does not touch it."),
    "06_protein_folding/02_evoformer": dict(min_vram=24, gpus=1, disk=30,
                                    script="train_evoformer_ds.py",
                                    launcher="deepspeed",
                                    note="AlphaFold2's Evoformer trunk. ONE GPU: "
                                         "the bottleneck here is an ACTIVATION "
                                         "(triangle attention is O(N_res^3)), "
                                         "not parameters, so adding ranks does "
                                         "not help -- --ds-evoformer-attn does. "
                                         "--n-res is the knob that will OOM you. "
                                         "The trunk and the data both run on CPU: "
                                         "uv run evoformer.py, "
                                         "uv run synthetic_msa.py."),
    "06_protein_folding/03_pairformer": dict(min_vram=24, gpus=1, disk=30,
                                    script="train_pairformer_ds.py",
                                    launcher="deepspeed",
                                    note="AlphaFold3's Pairformer: the AF2 "
                                         "trunk with the MSA representation "
                                         "deleted. Saves ~24% of per-block "
                                         "activations at 384 residues and "
                                         "NOTHING asymptotically -- the "
                                         "triangle attention logits are "
                                         "byte-identical to AF2's, so "
                                         "--ds-evoformer-attn matters here "
                                         "too despite the name. Run "
                                         "06_protein_folding/02_evoformer "
                                         "first; the result is the "
                                         "difference. uv run pairformer.py "
                                         "prices it on CPU."),
    "06_protein_folding/04_structure_module": dict(min_vram=24, gpus=1, disk=20,
                                    script="train_structure_ds.py",
                                    launcher="deepspeed",
                                    note="Pair representation to 3D. The "
                                         "cheapest lab in the section -- no "
                                         "cubic term, runs in 0.2 GB. The "
                                         "point is --head ipa vs --head "
                                         "diffusion: AF2's SE(3) guarantee "
                                         "measures 1e-15, AF3's learned "
                                         "symmetry 5e-02, and augmentation "
                                         "only gets it to 8e-03. fp32 on "
                                         "purpose -- bf16 cannot represent "
                                         "the difference being taught. "
                                         "uv run structure.py shows it all "
                                         "on CPU."),
    "06_protein_folding/01_esm2_plm": dict(min_vram=24, gpus=1, disk=60,
                                    script="train_esm2_ds.py",
                                    launcher="deepspeed",
                                    note="ESM-2 fine-tuning -- the on-ramp to "
                                         "the section, and the one lab here "
                                         "where the ordinary ZeRO reasoning "
                                         "applies (650M real parameters, so "
                                         "stage 2 earns its keep). Labels are "
                                         "DERIVED from backbone dihedrals, "
                                         "not downloaded. --model 3B needs "
                                         "--use-lora; its checkpoint is "
                                         ".bin-only and loads fine on "
                                         "transformers 5.18. Compare accuracy "
                                         "against the MAJORITY CLASS (~0.50), "
                                         "never 1/3."),
    "03_llms/11_moe": dict(min_vram=24, gpus=2, disk=20,
                                    script="train_moe_ds.py",
                                    launcher="deepspeed",
                                    note="MoE routing and load balancing. TWO "
                                         "GPUs because --expert-parallel "
                                         "PARTITIONS the experts across ranks; "
                                         "the routing lesson itself runs on CPU "
                                         "via `uv run moe.py`."),
    ZERO3_EXAMPLE: dict(min_vram=24, gpus=2, disk=80,
                                       script="measure_zero3.py",
                                       args="--arm bf16",
                                       note="Two GPUs required for ZeRO-3 BF16 versus NF4 partitioning research."),
    "03_llms/13_qlora": dict(min_vram=24, gpus=1, disk=60,
                            script="train_qlora.py",
                            note="LoRA and QLoRA use ZeRO-2; peak VRAM is per GPU."),
    "03_llms/15_agent_harness": dict(min_vram=24, gpus=1, disk=60,
                            script="run_experiment.py",
                            launcher="python",
                            # 240, not 60. Three runs at 60 put arm B at
                            # 45.0%, 46.7% and 50.0% and the verdict flipped
                            # with the spread -- 60 tasks cannot resolve the
                            # 5-10 point effect being measured. The power
                            # arithmetic wants ~384 unpaired; the paired
                            # McNemar needs fewer, and 240 is the point where
                            # the extra GPU time stops buying resolution.
                            args="--max-tasks 240 --n-samples 8 --difficulty 3",
                            note="launcher=python: this is INFERENCE. Four arms "
                                 "generate samples from a frozen model -- no "
                                 "optimizer, no gradients, no model state to "
                                 "shard, so a distributed launcher would be "
                                 "cargo cult. 24 GB holds both sizes "
                                 "(Qwen3-8B is 16 GB in bf16), which matters: "
                                 "the big-model arm must not win because it "
                                 "got hardware the small one could not have."),
    "03_llms/12_prefill_decode": dict(min_vram=16, gpus=1, disk=20,
                                    script="serve_bench.py",
                                    launcher="python",
                                    args="--calibrate --demo --repeats 7",
                                    note="SIXTH launcher=python exception: this "
                                         "is inference scheduling. No optimizer, "
                                         "no gradients, nothing to shard, so a "
                                         "distributed launcher would be cargo "
                                         "cult. The scheduling behaviour itself "
                                         "runs on CPU via `uv run scheduler.py`."),
    "07_physical_ai/10_perception_pays": dict(min_vram=8, gpus=1, disk=14,
                                    script="perception_sweep.py",
                                    launcher="python",
                                    args="--seeds 8",
                                    note="FIFTEENTH launcher=python "
                                         "exception, and the simplest: "
                                         "NOTHING TRAINS. The lab replays "
                                         "lab 9's policies and varies a "
                                         "router's accuracy, so there are no "
                                         "gradients and nothing for ZeRO to "
                                         "shard. Pure CPU; the GPU is "
                                         "requested only so the belief "
                                         "animation has an OpenGL context."),
    "07_physical_ai/09_body_search": dict(min_vram=8, gpus=1, disk=14,
                                    script="rank_bodies.py",
                                    launcher="python",
                                    args="--episodes 24",
                                    note="FOURTEENTH launcher=python "
                                         "exception. Nothing here trains "
                                         "under DeepSpeed -- the policies "
                                         "are 15-45k parameters and the "
                                         "bottleneck is MuJoCo physics on "
                                         "the CPU. The lab's own speed "
                                         "finding makes the point: swapping "
                                         "the integrator from RK4 to "
                                         "implicitfast gave 1.7-2.6x end to "
                                         "end, MORE than the ~1.40x eight "
                                         "rented GPUs would have bought. The "
                                         "GPU request is only so the three "
                                         "animations have an OpenGL context; "
                                         "the search and the ranking are "
                                         "pure CPU."),
    "07_physical_ai/08_long_traverse": dict(min_vram=8, gpus=1, disk=12,
                                    script="compare_bodies.py",
                                    launcher="python",
                                    args="--episodes 24",
                                    note="THIRTEENTH launcher=python "
                                         "exception. Nothing trains here -- "
                                         "the lab REPLAYS policies trained in "
                                         "lab 5 and compares five bodies on "
                                         "one task. The policies are 15-22k "
                                         "parameters and the bottleneck is "
                                         "MuJoCo physics on the CPU, so there "
                                         "is nothing for ZeRO to shard. The "
                                         "GPU is requested only so the "
                                         "five-body animation has an OpenGL "
                                         "context; `compare_bodies.py` itself "
                                         "is pure CPU."),
    "07_physical_ai/07_terrain_vlm": dict(min_vram=24, gpus=1, disk=60,
                                    script="train_vlm.py",
                                    args="--lora --name lora3b",
                                    note="The FIRST example in 07_physical_ai "
                                         "that uses DeepSpeed, and the reason "
                                         "is measured: verify_arch.py shows a "
                                         "7B full fine-tune needs 119.7 GB on "
                                         "one card and 15.0 GB across eight, "
                                         "while LoRA on the same model needs "
                                         "15.3 GB on ONE. So the LoRA arm here "
                                         "runs PLAIN python (nothing to shard, "
                                         "and labs 5-6 both measured that "
                                         "reaching for hardware first was "
                                         "wrong), and ZeRO-3 is reserved for "
                                         "the full arm -- `deepspeed "
                                         "--num_gpus=8 train_vlm.py "
                                         "--deepspeed ds_config.json`, which "
                                         "needs a bigger box than this entry "
                                         "rents. Measured in-use on the LoRA "
                                         "arm: 11.5 GB of a 16 GB card, so 24 "
                                         "is comfortable."),
    "07_physical_ai/06_mars_mjx": dict(min_vram=16, gpus=1, disk=24,
                                    script="bench_backends.py",
                                    launcher="python",
                                    args="--envs 64,256,1024,2048",
                                    note="TWELFTH launcher=python exception, and "
                                         "the lab is ABOUT the exception: it "
                                         "times MuJoCo physics on CPU, MJX and "
                                         "Warp and asks whether a GPU is worth "
                                         "renting at all. Nothing trains -- no "
                                         "parameters, no gradients, nothing for "
                                         "ZeRO to shard. The measured answer is "
                                         "no, which is why this is a measurement "
                                         "lab and not a port. The GPU request is "
                                         "real: the two GPU backends are the "
                                         "subject, and the CPU pool it is "
                                         "compared against needs the cores, so "
                                         "rent something with both."),
    "07_physical_ai/05_mars_terrain": dict(min_vram=8, gpus=1, disk=12,
                                    script="mars.py",
                                    launcher="python",
                                    args="--check 20",
                                    note="ELEVENTH launcher=python exception, "
                                         "and the clearest one yet: this lab "
                                         "trains NOTHING. Part 1 of lab 5 "
                                         "generates a Mars-like surface with "
                                         "numpy and measures it. No "
                                         "parameters, no gradients, nothing "
                                         "for ZeRO to shard. The GPU is "
                                         "requested only so the renderer has "
                                         "an OpenGL context; `mars.py --check` "
                                         "itself is pure CPU."),
    "07_physical_ai/04_terrain_navigation": dict(min_vram=16, gpus=1, disk=20,
                                    script="train_nav.py",
                                    launcher="python",
                                    args="--mode privileged --goal-range 7 "
                                         "--total-steps 1500000",
                                    note="TENTH launcher=python exception. A "
                                         "12k-parameter PPO policy over MuJoCo "
                                         "height fields -- nothing for ZeRO to "
                                         "shard, and the bottleneck is physics "
                                         "on the CPU, as in labs 1-3. Run "
                                         "`--flat` first: it is the locomotion "
                                         "gate, and it failed twice before the "
                                         "position-actuator fix."),
    "07_physical_ai/03_terrain_vision": dict(min_vram=16, gpus=1, disk=20,
                                    script="train_student.py",
                                    launcher="python",
                                    args="--auto --device cuda --epochs 40",
                                    note="NINTH launcher=python exception, and "
                                         "the first for a NEW reason. The other "
                                         "eight skip DeepSpeed because a GPU "
                                         "buys nothing; here a GPU buys 13.6x "
                                         "+/- 0.9 over 5 repeats (2860 vs 38677 "
                                         "samples/s) "
                                         "because the student is a conv net on "
                                         "a fixed dataset with no simulator in "
                                         "the loop. DeepSpeed is still wrong -- "
                                         "193k parameters have nothing for ZeRO "
                                         "to shard. --auto is load-bearing: "
                                         "neither runs/ nor the 23 MB rendered "
                                         "dataset is committed, so on a fresh "
                                         "pod the student would have nothing to "
                                         "train on. It trains a teacher and "
                                         "renders the data first, ~25 min."),
    "07_physical_ai/02_biped_stairs": dict(min_vram=16, gpus=1, disk=15,
                                    script="train_ppo.py",
                                    launcher="python",
                                    args="--sweep --seeds 3 --jobs 6",
                                    note="EIGHTH launcher=python exception: a "
                                         "12k-parameter PPO policy, nothing "
                                         "for ZeRO to shard. The 2x2 is twelve "
                                         "independent processes, so --jobs "
                                         "helps and a GPU does not."),
    # --- 08_aerial_physics ------------------------------------------------
    "08_aerial_physics/07_teacher_student": dict(
                                    min_vram=16, gpus=1, disk=20,
                                    script="distill.py",
                                    launcher="python",
                                    args="--teacher runs/oracle_s0 "
                                         "--method dagger --episodes 200 "
                                         "--iters 6",
                                    note="TWENTY-SECOND launcher=python "
                                         "entry, and the reason is the same "
                                         "measurement labs 1-5 made: the "
                                         "student at --size match is 17k "
                                         "parameters and the cost is MuJoCo "
                                         "rollouts with a torch forward per "
                                         "step, which is CPU-bound. Rent "
                                         "CORES. The card only earns its "
                                         "place at --size deep or xl, where "
                                         "distill.py's guard fires and "
                                         "--deepspeed takes the ZeRO path; "
                                         "that is the arm the ds_config is "
                                         "for. NOTE this lab needs a "
                                         "TEACHER on disk -- run "
                                         "./run_arms.sh oracle first, or "
                                         "the run exits with a message "
                                         "saying so rather than distilling "
                                         "from nothing."),
    "08_aerial_physics/06_learned_dynamics": dict(
                                    min_vram=24, gpus=1, disk=24,
                                    script="train_dyn.py",
                                    launcher="python",
                                    args="--kind mlp --size xl --epochs 4",
                                    note="THE FIRST LAB IN TOPIC 8 THAT "
                                         "WANTS A CARD, and the first with "
                                         "a real require_gpu(). Labs 1-5 "
                                         "train a ~14k-parameter policy "
                                         "against MuJoCo and are faster on "
                                         "CPU. Here the largest rung is "
                                         "705M parameters, measured at "
                                         "15.97 GB of a 16 GB card. "
                                         "launcher=python because the "
                                         "measured answer is that ZeRO at "
                                         "world size 1 costs 1.81x the "
                                         "memory and buys nothing -- which "
                                         "IS the lab's finding."),
    "08_aerial_physics/05_thruster_failure": dict(
                                    min_vram=8, gpus=1, disk=16,
                                    script="train_fail.py",
                                    launcher="python",
                                    args="--total-steps 1500000 --n-envs 8",
                                    note="TWENTIETH launcher=python "
                                         "exception, same reason as labs 1 "
                                         "to 4: a ~14k-parameter MLP has "
                                         "nothing for ZeRO to shard and "
                                         "MuJoCo on the CPU is the "
                                         "bottleneck. Rent CORES. Note the "
                                         "CURRICULUM: --fail-p 0 first, "
                                         "then warm start at 1.0. Trained "
                                         "from scratch with a failure every "
                                         "episode the policy never learns "
                                         "to land -- half the draws leave "
                                         "no hover reachable."),
    "08_aerial_physics/04_fly_on_mars": dict(
                                    min_vram=8, gpus=1, disk=16,
                                    script="train_flight.py",
                                    launcher="python",
                                    args="--total-steps 1500000 --n-envs 8",
                                    note="NINETEENTH launcher=python "
                                         "exception, same reason as labs 1 "
                                         "to 3: a ~15k-parameter MLP has "
                                         "nothing for ZeRO to shard and "
                                         "MuJoCo on the CPU is the "
                                         "bottleneck. Rent CORES. The two "
                                         "arms differ ONLY in --world; the "
                                         "course generator is seeded "
                                         "identically so Earth is a "
                                         "control rather than a second "
                                         "experiment."),
    "08_aerial_physics/03_land_on_target": dict(
                                    min_vram=8, gpus=1, disk=16,
                                    script="train_target.py",
                                    launcher="python",
                                    args="--total-steps 1500000 --n-envs 8",
                                    note="EIGHTEENTH launcher=python "
                                         "exception, same reason as labs 1 "
                                         "and 2: a 13k-parameter MLP has "
                                         "nothing for ZeRO to shard and "
                                         "MuJoCo on the CPU is the "
                                         "bottleneck. Rent CORES. The "
                                         "three arms differ ONLY in "
                                         "--sense (blind / slope / patch); "
                                         "anything else that moves "
                                         "invalidates the comparison."),
    "08_aerial_physics/02_barrel_roll": dict(
                                    min_vram=8, gpus=1, disk=16,
                                    script="train_roll.py",
                                    launcher="python",
                                    args="--total-steps 1500000 --n-envs 8",
                                    note="SEVENTEENTH launcher=python "
                                         "exception. 13,397 parameters, "
                                         "nothing for ZeRO to shard, and "
                                         "MuJoCo on the CPU is the "
                                         "bottleneck. Rent CORES. Note the "
                                         "CURRICULUM ORDER: stage A learns "
                                         "the roll, stage B adds the "
                                         "landing. Reversed, the policy "
                                         "reaches 0% roll completion and "
                                         "stays there."),
    "08_aerial_physics/01_aerial_stabilization": dict(
                                    min_vram=8, gpus=1, disk=16,
                                    script="train_aerial.py",
                                    launcher="python",
                                    args="--total-steps 1500000 --n-envs 8",
                                    note="SIXTEENTH launcher=python exception. "
                                         "A 13,013-parameter PPO policy has "
                                         "nothing for ZeRO to shard, and the "
                                         "bottleneck is MuJoCo on the CPU -- "
                                         "topic 7 measured a policy this size "
                                         "1.7x SLOWER on a GPU. Rent CORES, "
                                         "not a card: the worker pool is 4.70x "
                                         "on 20 of them. The GPU in this entry "
                                         "exists only so the flight GIF has an "
                                         "OpenGL context. Run `verify.py` "
                                         "first: it audits conservation "
                                         "residuals, and it found five "
                                         "defects a learning curve cannot."),
    "07_physical_ai/01_obstacle_hopper": dict(min_vram=16, gpus=1, disk=15,
                                    script="train_ppo.py",
                                    launcher="python",
                                    args="--total-steps 600000",
                                    note="SEVENTH launcher=python exception: a "
                                         "10k-parameter PPO policy has nothing "
                                         "for ZeRO to shard, and CPU is 1.7-2.0x "
                                         "FASTER than GPU here (measured). "
                                         "Rentable for convenience, not speed; "
                                         "it runs fine on a laptop."),
    "04_video_text/01_hf_baseline": dict(min_vram=48, gpus=2, disk=120,
                   script="llava_video_trainer/video_training_script.py",
                   note="Video tokens are quadratic in frame count."),
    # --- 04_video_text advanced track -------------------------------------------
    # Nested paths are deliberate. These are SUBSECTIONS of topic 08, each
    # runnable on its own pod, so you can rent a cheap card for the
    # measurement sweep without paying for the 2x48GB the LLaVA baseline
    # needs. `folder = REPO_ROOT / name` handles the slash, and `bootstrap`
    # cd's into it the same way.
    "04_video_text/02_qwen25vl": dict(min_vram=24, gpus=2, disk=100,
                                        script="train_qwen25vl.py",
                                        note="Qwen2.5-VL-3B + LoRA fits 16 GB; "
                                             "2 GPUs to exercise ZeRO-3."),
    "04_video_text/06_qwen3vl": dict(min_vram=48, gpus=1, disk=120,
                                    script="train_qwen3vl.py",
                                    note="Qwen3-VL-8B LoRA. MEASURED: 18.8 GB "
                                         "floor + 11.97 GB per 1k visual "
                                         "tokens, so ~33 frames on 48 GB. A "
                                         "24 GB card cannot hold the floor."),
    "04_video_text/03_token_compression": dict(min_vram=24, gpus=1, disk=60,
                                        script="train_compressed.py",
                                        note="ONE GPU on purpose — measures peak "
                                             "VRAM vs sequence length."),
    "04_video_text/04_streaming_memory": dict(min_vram=24, gpus=1, disk=60,
                                       script="stream_infer.py",
                                       launcher="python",
                                       note="Streaming inference is sequential; "
                                            "the deepspeed launcher adds nothing."),
    "04_video_text/05_video_eval": dict(min_vram=24, gpus=1, disk=60,
                                 script="video_mme_eval.py",
                                 launcher="python",
                                 note="Evaluation is generate() calls, not "
                                      "training. No launcher needed."),

    # --- 05_video_speech subtopics -------------------------------------------------
    # Video-speech-to-speech: video AND audio in, speech out. The frontier
    # model above is not rentable; these three are, which is the point of
    # splitting them out.
    "05_video_speech/01_longcat_omni": dict(min_vram=180, gpus=2, disk=2000,
                                         script="train_ds_2xB200.py",
                                         note="560B. Same host-RAM wall as 05_video_speech."),
    "05_video_speech/02_thinker_talker": dict(min_vram=24, gpus=2, disk=120,
                                     script="train_omni.py",
                                     note="Qwen2.5-Omni-3B + LoRA fits 24GB; "
                                          "two streams make the sequence long."),
    "05_video_speech/03_duplex_streaming": dict(min_vram=24, gpus=1, disk=80,
                                       script="run_duplex.py",
                                       launcher="python",
                                       note="Duplex inference is sequential; "
                                            "the deepspeed launcher adds nothing."),
    "05_video_speech/04_omni_eval": dict(min_vram=24, gpus=1, disk=80,
                                script="omni_eval.py",
                                launcher="python",
                                note="generate() calls, not training. "
                                     "No launcher needed."),
}


# --------------------------------------------------------------------------- api
def api_key(args) -> str:
    key = getattr(args, "api_key", None) or os.environ.get("RUNPOD_API_KEY")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set.\n"
                 "  export RUNPOD_API_KEY=...   (https://console.runpod.io/user/settings)\n"
                 "  or pass --api-key")
    return key


def _request(url: str, key: str, method: str = "GET", payload=None, timeout: int = 60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        # RunPod's GraphQL endpoint sits behind Cloudflare, which rejects
        # urllib's default "Python-urllib/3.x" agent with a 403 (error 1010).
        "User-Agent": "deepspeed-course-runpod-ctl/1.0",
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:500]
        # Capacity exhaustion is routine, not a misconfiguration — RunPod
        # returns 500 for it. Say so plainly instead of dumping the raw body.
        if "no instances currently available" in detail.lower():
            sys.exit(
                "\n  RunPod has no capacity for that GPU right now.\n"
                "  Nothing was created and nothing is billing.\n\n"
                "  Options:\n"
                "    - pick another GPU:   runpod_ctl.py gpus --min-vram <N>\n"
                "    - try community cloud: --cloud COMMUNITY  (cheaper, "
                "less reliable)\n"
                "    - retry shortly; availability changes minute to minute\n")
        if exc.code in (401, 403):
            sys.exit(f"\n  RunPod rejected the credentials ({exc.code}).\n"
                     "  Check RUNPOD_API_KEY at https://console.runpod.io/user/settings\n")
        safe_url = url.split("?")[0]
        sys.exit(f"RunPod API {exc.code} on {method} {safe_url}\n  {detail.replace(key, '[REDACTED]')}")
    except urllib.error.URLError as exc:
        sys.exit(f"Could not reach RunPod: {exc.reason}")


def _gql(key: str, query: str, field: str):
    """
    Run a GraphQL op and return `data[field]`, exiting loudly on any error.

    This wrapper exists because of a trap that `_request` cannot see. GraphQL
    reports failures as HTTP **200** with an `errors` array in the body, so a
    rejected mutation returns successfully at the transport layer. Handing that
    envelope back to a caller that only checks for exceptions is precisely how
    a FAILED pod creation reads as a created pod -- the failure mode
    POSTMORTEMS.md records under "the RunPod harness lies less than it used
    to". Every GraphQL call in this file goes through here.
    """
    out = _request(GRAPHQL, key, "POST", {"query": query})
    errors = out.get("errors")
    if errors:
        msgs = "; ".join(e.get("message", str(e)) for e in errors)
        low = msgs.lower()
        if "no instances currently available" in low or "no longer any instances" in low:
            sys.exit(
                "\n  RunPod has no capacity for that GPU right now.\n"
                "  Nothing was created and nothing is billing.\n\n"
                "  Options:\n"
                "    - pick another GPU:   gpus --min-vram <N>\n"
                "    - try community cloud: --cloud COMMUNITY\n"
                "    - retry shortly; availability changes minute to minute\n")
        if "unauthor" in low or "invalid api key" in low:
            sys.exit(f"\n  RunPod rejected the credentials.\n  {msgs}\n"
                     "  Check RUNPOD_API_KEY at https://console.runpod.io/user/settings\n")
        sys.exit(f"RunPod GraphQL error: {msgs.replace(key, '[REDACTED]')}")
    data = out.get("data") or {}
    if field not in data:
        sys.exit(f"RunPod GraphQL returned no {field!r}: {str(out)[:300]}")
    return data[field]


def _gql_str(value) -> str:
    """JSON-quote a Python value for inline embedding in a GraphQL document."""
    return json.dumps(value)


def gpu_catalogue(key: str):
    """GPU types with pricing. Lives in GraphQL; the REST API has no equivalent."""
    # securePrice and communityPrice are fetched SEPARATELY from lowestPrice.
    #
    # lowestPrice is the cheapest tier on offer, which is almost always
    # COMMUNITY -- while `create` defaults to --cloud SECURE. Quoting the
    # former while booking the latter understated an RTX 4090 as $0.34/hr
    # when it bills $0.89/hr, in the very prompt that asks the user to
    # confirm before "Billing starts immediately". 2.6x low, on the one
    # number whose whole job is to inform that decision.
    query = ("query{ gpuTypes { id displayName memoryInGb secureCloud communityCloud "
             "securePrice communityPrice "
             "lowestPrice(input:{gpuCount:1}){ uninterruptablePrice minimumBidPrice } } }")
    out = _request(GRAPHQL, key, "POST", {"query": query})
    types = (out.get("data") or {}).get("gpuTypes") or []
    rows = []
    for g in types:
        price = (g.get("lowestPrice") or {}).get("uninterruptablePrice")
        if price:
            rows.append(dict(id=g["id"], name=g["displayName"], vram=g["memoryInGb"],
                             price=price,
                             secure_price=g.get("securePrice"),
                             community_price=g.get("communityPrice"),
                             spot=(g.get("lowestPrice") or {}).get("minimumBidPrice"),
                             secure=g.get("secureCloud"), community=g.get("communityCloud")))
    rows.sort(key=lambda r: r["price"])
    return rows


# ----------------------------------------------------------------------- commands
def cmd_gpus(args):
    rows = gpu_catalogue(api_key(args))
    rows = [r for r in rows if r["vram"] >= args.min_vram]
    if args.max_price:
        rows = [r for r in rows if r["price"] <= args.max_price]
    if not rows:
        print(f"No GPU with >= {args.min_vram} GB"
              + (f" under ${args.max_price}/hr" if args.max_price else ""))
        return 0
    print(f"\n{'$/hr':>7} {'spot':>7} {'VRAM':>6}  {'ID':34} NAME")
    print("-" * 88)
    for r in rows[: args.limit]:
        spot = f"{r['spot']:.2f}" if r["spot"] else "-"
        print(f"{r['price']:7.2f} {spot:>7} {r['vram']:5}G  {r['id'][:34]:34} {r['name']}")
    print(f"\n{len(rows)} match(es); showing {min(len(rows), args.limit)}.")
    return 0


def cmd_recommend(args):
    spec = EXAMPLES.get(args.example)
    if not spec:
        print(f"Unknown example {args.example!r}. Known:")
        for k in EXAMPLES:
            print("  ", k)
        return 1

    print(f"\n{args.example}")
    print(f"  {spec['note']}")
    print(f"  Needs: >= {spec['min_vram']} GB VRAM x {spec['gpus']} GPU, "
          f"{spec['disk']} GB disk")

    rows = [r for r in gpu_catalogue(api_key(args)) if r["vram"] >= spec["min_vram"]]
    if not rows:
        print("\n  No GPU in the catalogue meets that requirement.")
        return 1

    print(f"\n  Cheapest options ({spec['gpus']} GPU(s), on-demand):")
    print(f"    {'$/hr total':>11} {'VRAM':>6}  ID")
    for r in rows[:5]:
        print(f"    {r['price'] * spec['gpus']:11.2f} {r['vram']:5}G  {r['id']}")

    best = rows[0]
    print(f"\n  Suggested: {best['id']}  "
          f"(~${best['price'] * spec['gpus']:.2f}/hr for {spec['gpus']} GPU)")
    print(f"\n  uv run runpod/runpod_ctl.py run {args.example} --yes")
    # Only the LongCat subtopic hits the host-RAM wall. The other 05_video_speech
    # subtopics are ordinary 24 GB jobs and must NOT inherit this warning,
    # or readers will assume the whole topic is unrentable and skip it.
    if args.example in ("05_video_speech", "05_video_speech/01_longcat_omni"):
        print("\n  WARNING: this example needs ~3 TB of HOST RAM, which RunPod pods")
        print("  do not normally provide. GPU VRAM alone is not sufficient.")
        print("  The other 05_video_speech subtopics run fine on a single 24 GB card:")
        print("      uv run runpod/runpod_ctl.py recommend 05_video_speech/02_thinker_talker")
    return 0


def zero3_rank_reports(run_dir: pathlib.Path, manifest_path: pathlib.Path) -> list[pathlib.Path]:
    """Validate the manifest and the identity of every expected rank report."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    arm, world_size = manifest["arm"], manifest["world_size"]
    run_id = manifest["run_id"]
    if (arm not in ("bf16", "nf4") or run_id != run_dir.name
            or not run_id.startswith(f"{arm}-") or type(world_size) is not int
            or world_size < 2):
        raise ValueError("invalid ZeRO-3 manifest identity")
    files = [f"{arm}_rank{rank}.json" for rank in range(world_size)]
    if manifest["rank_files"] != files:
        raise ValueError("ZeRO-3 manifest does not list the expected rank reports")
    paths = [run_dir / name for name in files]
    for rank, path in enumerate(paths):
        report = json.loads(path.read_text(encoding="utf-8"))
        if (type(report["rank"]) is not int or type(report["world_size"]) is not int
                or (report["run_id"], report["arm"], report["world_size"], report["rank"])
                != (run_id, arm, world_size, rank)):
            raise ValueError(f"mismatched ZeRO-3 rank report: {path}")
    return paths


def upload_zero3(output_root: str | pathlib.Path, upload_url: str) -> int:
    """Upload artifacts for the one run created inside this launch's root."""
    try:
        manifests = list(pathlib.Path(output_root).glob("*/measurements_complete.json"))
        if len(manifests) != 1:
            raise ValueError("expected one completed ZeRO-3 run in the launch output directory")
        manifest, = manifests
        files = zero3_rank_reports(manifest.parent, manifest)
        # Publish the manifest only after all rank uploads succeed.
        for path in [*files, manifest]:
            subprocess.run([
                "curl", "-fsS", "-m", "60", "-T", str(path),
                "-H", f"Filename: {ZERO3_EXAMPLE}/{path}", upload_url,
            ], stdout=subprocess.DEVNULL, check=True)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"ZeRO-3 artifact collection failed: {exc}", file=sys.stderr)
        return 1
    return 0


def bootstrap(example: str, spec: dict, branch: str,
              topic: str = "", dry_run: bool = False,
              max_hours: float = DEFAULT_MAX_HOURS,
              repo_url: str = REPO_URL) -> str:
    """Shell run inside the pod: clone, install with uv, run, push results out."""
    # A contribution branch may live on a public fork until its PR is merged.
    # Restrict the override to GitHub repo URLs, with no shell metacharacters.
    match = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+)/?",
        repo_url.removesuffix(".git"))
    if not match or match.group(2) in (".", ".."):
        raise ValueError("--repo must be a public https://github.com/OWNER/REPO URL")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._/-]*", branch) or ".." in branch:
        raise ValueError("--branch must be a Git branch name")
    owner, repo_name = match.groups()
    tarball_url = (f"https://codeload.github.com/{owner}/{repo_name}/"
                   f"tar.gz/refs/heads/{urllib.parse.quote(branch, safe='/')}")
    # `uv run`, so the example's OWN locked dependencies are used. Without it
    # the launcher ran the system interpreter against whatever the container
    # image happened to ship, and any example needing peft / transformers /
    # datasets died with ModuleNotFoundError after the pod was already paid
    # for. CONTRIBUTING.md documents the contract as
    #     cd <example> && uv sync && uv run deepspeed ...
    # so the harness that verifies examples must run exactly that.
    launch = (f"uv run python {spec['script']}" if spec.get("launcher") == "python"
              else f"uv run deepspeed --num_gpus={spec['gpus']} {spec['script']}")

    # THE ARGS ARE PART OF THE COMMAND, and this line was missing.
    #
    # 23 examples set `args=` in EXAMPLES and bootstrap() never read it, so
    # every pod ran the bare script and silently used whatever defaults the
    # script happened to carry. It was invisible because a bare run still
    # succeeds: `02_intermediate/05_rl_trading` dropped
    # "--method grpo --iters 120", `03_llms/12_prefill_decode` dropped
    # "--calibrate --demo --repeats 7", and both exited 0 having measured
    # something nobody asked for.
    #
    # Found when 03_llms/15_agent_harness was registered for 240 tasks and
    # the pod returned a 60-task run -- numbers byte-identical to an earlier
    # 60-task run, which is the only reason it was noticed at all rather
    # than being read as the 240-task result.
    #
    # Same class as the OCR lab that OOMed because its manifest omitted
    # --use-lora: a lab is its COMMAND, not just its code.
    if spec.get("args"):
        launch = f"{launch} {spec['args']}"

    zero3 = example == ZERO3_EXAMPLE
    prepare_output = "true"
    if zero3:
        # A fresh output root separates this launch from stale experiment files.
        prepare_output = (
            'if ! mkdir -p results || ! output_root=$(mktemp -d results/runpod-XXXXXXXX); '
            'then report "[6/6] DONE ZeRO-3 rc=1"; exit 1; fi'
        )
        launch += ' --output-dir "$output_root"'

    # A dry run proves the pod can reach the code and the stack imports, without
    # paying for a full training job. It still executes the real launcher, but
    # under a timeout, so a genuine crash is still caught.
    if dry_run:
        # `|| true` used to be appended here, which forced rc=0 whatever
        # happened -- and --dry-run is the command every README documents as
        # the default, so the documented path could not report a failure at
        # all. Instead, let `timeout` set the exit code and treat ONLY its
        # "I stopped it" code (124) as success; a crash at second 3 must still
        # surface as a failure.
        launch = f"timeout {DRY_RUN_SECONDS} {launch}"

    report = (f'report(){{ curl -s -m 15 -d "$1" {NTFY}/{topic} >/dev/null 2>&1 || true; }}'
              if topic else 'report(){ :; }')
    push_log = (
        f'curl -s -m 60 -T /workspace/run.log -H "Filename: {example}.log" '
        f'{NTFY}/{topic} >/dev/null 2>&1 || true'
    ) if topic else 'true'

    # Preserve structured benchmark results before the GPU instance is terminated.
    # Upload comparison.json alongside the training log for reproducibility.
    # Report missing files or upload failures so incomplete results are detectable.
    push_json = (
        'if [ -f comparison.json ]; then '
        f'curl -fsS -m 60 -T comparison.json '
        f'-H "Filename: {example}/comparison.json" '
        f'{NTFY}/{topic} >/dev/null '
        f'&& report "[6/6] comparison.json uploaded" '
        f'|| report "[6/6] comparison.json upload FAILED"; '
        'else report "[6/6] comparison.json MISSING"; fi'
    ) if topic and example == "03_llms/13_qlora" else 'true'

    if topic and zero3:
        upload_code = shlex.quote(
            'import sys; sys.path.insert(0, "../../runpod"); '
            'from runpod_ctl import upload_zero3; sys.exit(upload_zero3(*sys.argv[1:]))'
        )
        push_json = (
            f'if [ "$rc" -eq 0 ]; then '
            f'python3 -c {upload_code} "$output_root" {shlex.quote(f"{NTFY}/{topic}")} '
            '>> /workspace/run.log 2>&1 || rc=1; fi'
        )

    # In-pod watchdog. The local watcher (`--terminate`) is the primary way a
    # pod gets shut down, but it dies with your laptop lid. This backstop kills
    # the container's main process after max_hours no matter what, so a hung run
    # cannot bill indefinitely. It does NOT need the API key on the pod.
    # NOTE the trailing `true`. These steps are joined with "; ", and a command
    # ending in `&` followed by `;` is a bash SYNTAX ERROR:
    #
    #     ( sleep 21600; ... ) &; report "[1/6] pod up"
    #                            ^ syntax error near unexpected token `;'
    #
    # The whole start command is one `bash -lc` string, so a parse error means
    # the container runs NOTHING -- it is created, it bills, and it never
    # clones, never trains and never reports. Silent, and expensive.
    # `&` already terminates the command; `true` gives the join something
    # valid to attach its `;` to.
    watchdog = (
        f'( sleep {int(max_hours * 3600)}; echo "[watchdog] {max_hours}h cap reached";'
        f' kill -TERM 1 2>/dev/null || true ) & true'
    ) if max_hours else "true"

    steps = [
        "set -o pipefail",
        report,
        watchdog,
        'report "[1/6] pod up: $(hostname)"',
        "cd /workspace",
        # Clone loudly. This used to be `(git clone ... || true) | tail -2`
        # followed by an UNCONDITIONAL "repo cloned" report: when the clone
        # failed, the pod reported success, then ran the launcher from
        # /workspace where the script does not exist, and the failure was
        # attributed to the example. Verify the directory actually arrived.
        # Fetch the repo. `git clone` is tried first, but GitHub rate-limits
        # anonymous smart-HTTP from cloud IP ranges and answers with an auth
        # challenge -- on a pod that surfaces as
        #     fatal: could not read Username for 'https://github.com'
        #     fatal: expected flush after ref listing
        # for a repository that is definitely public. The codeload tarball is
        # served by a different path that does not challenge, so it is the
        # fallback. GIT_TERMINAL_PROMPT=0 stops git blocking on a prompt that
        # nothing can answer. NO CREDENTIAL IS EVER PUT ON THE POD -- see
        # SECURITY.md; a read-only token would still be a token on rented
        # hardware, and the tarball makes one unnecessary.
        f"GIT_TERMINAL_PROMPT=0 git clone --depth 1 -b {shlex.quote(branch)} "
        f"{shlex.quote(repo_url)} /workspace/deepspeed-course "
        f"> /workspace/clone.log 2>&1 || true",
        'if [ ! -d /workspace/deepspeed-course ]; then'
        ' report "[2/6] git clone refused, falling back to tarball";'
        f' curl -sL {shlex.quote(tarball_url)} -o /workspace/repo.tar.gz'
        ' >> /workspace/clone.log 2>&1;'
        ' tar xzf /workspace/repo.tar.gz -C /workspace >> /workspace/clone.log 2>&1;'
        f' mv /workspace/{repo_name}-* /workspace/deepspeed-course'
        ' >> /workspace/clone.log 2>&1 || true;'
        ' fi',
        'if [ ! -d /workspace/deepspeed-course ]; then'
        ' report "[2/6] CLONE FAILED: $(tail -3 /workspace/clone.log | tr \'\\n\' \' \')";'
        ' exit 1; fi',
        "cd /workspace/deepspeed-course",
        'report "[2/6] repo present @ $(git rev-parse --short HEAD 2>/dev/null || echo tarball)"',
        "curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1",
        "export PATH=$HOME/.local/bin:$PATH",
        "export HF_HOME=/workspace/hf_cache",
        'report "[3/6] uv installed: $(uv --version 2>&1)"',
        "uv pip install --system deepspeed 2>&1 | tail -3",
        'report "[4/6] deepspeed installed"',
        # Environment capture — this is the payload we actually want back.
        "{ echo '=== nvidia-smi ==='; nvidia-smi;"
        " echo '=== versions ==='; python -c \"import torch,sys;"
        "print('python',sys.version.split()[0]);print('torch',torch.__version__);"
        "print('cuda',torch.cuda.is_available(),torch.cuda.device_count());"
        "print('gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\";"
        " python -c \"import deepspeed;print('deepspeed',deepspeed.__version__)\";"
        " echo '=== ds_report ==='; ds_report 2>&1 | head -30; } > /workspace/run.log 2>&1",
        'report "[5/6] env captured"',
        # A missing example directory must not silently become "run the
        # launcher from wherever we happen to be standing".
        f'cd {example} || {{ report "[6/6] FAILED: no such example dir {example}"; exit 1; }}',
        # Install the example's own locked dependencies. This is the step the
        # six-file contract is built around, and its absence made the harness
        # unable to verify any example whose deps were not already in the image.
        'uv sync 2>&1 | tail -3',
        'report "[5b/6] uv sync done: $(uv run python -c \'import sys;print(sys.executable)\' 2>&1 | tail -1)"',
        # Capture rc IMMEDIATELY. It used to be read after `push_log`, so
        # `rc=$?` reported the exit code of the log-upload curl -- which is
        # essentially always 0. Every run reported success regardless of
        # whether training worked.
        prepare_output,
        f"({launch}) >> /workspace/run.log 2>&1; rc=$?",
        # Other labs accept the dry-run timeout. ZeRO-3 needs a complete
        # initialization, so its timeout remains a failed experiment.
        "true" if zero3 else "[ $rc -eq 124 ] && rc=0 && echo '[dry-run] capped at the time limit, which is the intended outcome' >> /workspace/run.log",
        "tail -40 /workspace/run.log",
        # Collect the training log and structured results before pod termination.
        push_json if zero3 else push_log,
        push_log if zero3 else push_json,
        'report "[6/6] DONE ZeRO-3 rc=$rc"' if zero3 else 'report "[6/6] DONE rc=$rc — log attached"',
    ]
    return "; ".join(steps)


def cmd_create(args):
    return 0 if _create_pod(args) is not None else 1


def _create_pod(args):
    """Create a pod; return the API's pod dict, or None if refused/failed."""
    key = api_key(args)
    rows = gpu_catalogue(key)
    match = next((r for r in rows if r["id"] == args.gpu), None)
    if not match:
        sys.exit(f"Unknown GPU id {args.gpu!r}. List them with: gpus --min-vram 0")

    # Price the cloud the pod will ACTUALLY be created in, not the cheapest
    # tier on the menu. See gpu_catalogue(): quoting lowestPrice while
    # booking SECURE understated a 4090 by 2.6x in the confirmation prompt.
    tier_price = (match.get("secure_price") if args.cloud == "SECURE"
                  else match.get("community_price")) or match["price"]
    hourly = tier_price * args.count
    print(f"\n  GPU:   {match['name']}  ({match['vram']} GB) x{args.count}")
    print(f"  Image: {args.image}")
    print(f"  Disk:  {args.disk} GB")
    print(f"  Cloud: {args.cloud}")
    print(f"  Cost:  ~${hourly:.2f}/hour  (${hourly * 24:.2f}/day if left running)")
    other = (match.get("community_price") if args.cloud == "SECURE"
             else match.get("secure_price"))
    if other and abs(other - tier_price) > 0.01:
        cheaper = "COMMUNITY" if args.cloud == "SECURE" else "SECURE"
        print(f"         (--cloud {cheaper} would be ~${other:.2f}/hour)")
    if not args.yes:
        print("\n  Refusing to create without --yes. Billing starts immediately.")
        return None

    # GraphQL's shape differs from the retired REST body in four ways that each
    # fail quietly rather than loudly if you carry the old spelling across:
    #   gpuTypeIds: [str]  ->  gpuTypeId: str      (singular)
    #   ports:      [str]  ->  ports: "22/tcp"     (ONE comma-separated string)
    #   env:        {k: v} ->  env: [{key, value}] (a list of pairs)
    #   cloudType          ->  an ENUM, so it must NOT be quoted
    env_pairs = ", ".join(
        f"{{key: {_gql_str(k)}, value: {_gql_str(v)}}}"
        for k, v in {"HF_HOME": "/workspace/hf_cache"}.items())

    fields = [
        f"name: {_gql_str(args.name)}",
        f"imageName: {_gql_str(args.image)}",
        f"gpuTypeId: {_gql_str(args.gpu)}",
        f"gpuCount: {args.count}",
        f"containerDiskInGb: {args.disk}",
        f"volumeInGb: {args.volume}",
        f"volumeMountPath: {_gql_str('/workspace')}",
        f"cloudType: {args.cloud}",          # enum -- unquoted on purpose
        f"ports: {_gql_str('22/tcp')}",
        f"env: [{env_pairs}]",
    ]
    if args.start_cmd:
        # REST took a list; GraphQL takes one string it will exec under a shell.
        fields.append(f"dockerArgs: {_gql_str(f'bash -lc {shlex.quote(args.start_cmd)}')}")

    mutation = (
        "mutation { podFindAndDeployOnDemand(input: {"
        + ", ".join(fields)
        + "}) { id name desiredStatus imageName costPerHr machineId } }"
    )
    pod = _gql(key, mutation, "podFindAndDeployOnDemand")
    if not pod:
        # A null payload with no `errors` array means RunPod accepted the
        # request and allocated nothing. Treating that as success is how the
        # harness used to report a pod that never existed.
        sys.exit("\n  RunPod returned no pod (capacity or an unsatisfiable spec).\n"
                 "  Nothing was created and nothing is billing.\n")
    pid = pod.get("id", "?")
    print(f"\n  Created pod {pid}  (status {pod.get('desiredStatus')})")
    print(f"  TERMINATE:  uv run runpod/runpod_ctl.py terminate {pid}")
    print("  Billing continues until TERMINATED (stopping is not enough).")
    return pod


def cmd_run(args: argparse.Namespace) -> int:
    spec = EXAMPLES.get(args.example)
    if not spec:
        sys.exit(f"Unknown example {args.example!r}")
    key = api_key(args)

    gpu = args.gpu
    if not gpu:
        rows = [r for r in gpu_catalogue(key) if r["vram"] >= spec["min_vram"]]
        if not rows:
            sys.exit(f"No GPU with >= {spec['min_vram']} GB available.")
        gpu = rows[0]["id"]
        print(f"  Auto-selected cheapest fit: {gpu} ({rows[0]['vram']} GB, "
              f"${rows[0]['price']:.2f}/hr)")

    topic = ""
    if args.collect:
        # Unguessable, client-chosen topic: we know where to look before the
        # pod has said anything, which is what makes this work without SSH.
        topic = f"dsc-{uuid.uuid4().hex[:20]}"

    ns = argparse.Namespace(
        api_key=getattr(args, "api_key", None), gpu=gpu, count=spec["gpus"],
        disk=spec["disk"], volume=max(spec["disk"], 20), image=args.image,
        name=f"dsc-{args.example[:24]}", cloud=args.cloud, yes=args.yes,
        start_cmd=bootstrap(args.example, spec, args.branch, topic,
                            args.dry_run, args.max_hours, args.repo),
    )
    created = _create_pod(ns)
    if created is None:
        return 1
    pod_id = created.get("id", "")

    if not topic:
        print("\n  No --collect, so results stay on the pod. Add --collect next time.")
        return 0

    print(f"\n  Results topic: {topic}")

    if not args.wait:
        print(f"  Collect and shut down with:")
        print(f"      uv run runpod/runpod_ctl.py fetch {topic} --wait "
              f"--terminate --pod {pod_id}")
        print(f"\n  Or terminate now:  runpod_ctl.py terminate {pod_id}")
        print("\n  NOTE: the pod bills until terminated. --dry-run caps the training")
        print(f"  step, not the pod's life; the in-pod watchdog stops it after "
              f"{args.max_hours}h.")
        return 0

    # --- blocking path: wait, collect, and ALWAYS clean up ---------------
    print("  Waiting for the pod to report DONE (Ctrl-C is safe — the pod is")
    print("  still terminated on the way out)...\n")
    key = api_key(args)
    done = False
    try:
        done = collect(topic, True, args.wait_seconds, args.interval)
    except Zero3CollectionError as exc:
        print(f"  {exc}")
    except KeyboardInterrupt:
        print("\n  Interrupted.")
    finally:
        if args.terminate:
            # `finally` is the whole point: a crash, a timeout or Ctrl-C must
            # not leave a pod billing. Retry hard — this path costs real money
            # if it fails silently.
            print(f"\n  Terminating {pod_id} ...")
            if terminate_with_retry(pod_id, key):
                print(f"  terminated {pod_id}")
            else:
                print(f"  !! COULD NOT TERMINATE {pod_id} AFTER {TERMINATE_RETRIES} TRIES")
                print(f"  !! IT IS STILL BILLING. Run this yourself:")
                print(f"     uv run runpod/runpod_ctl.py terminate {pod_id}")
                print(f"     or: https://console.runpod.io/pods")
            try:
                remaining = list_pods(key)
                print(f"  pods still running: {len(remaining)}"
                      + (f" -> {[p['id'] for p in remaining]}" if remaining else " (none)"))
            except SystemExit:
                print("  (could not verify remaining pods — check the console)")
        else:
            print(f"\n  --terminate not set; pod {pod_id} is STILL BILLING.")
            print(f"     uv run runpod/runpod_ctl.py terminate {pod_id}")
    return 0 if done else 1


class Zero3CollectionError(Exception):
    """The ZeRO-3 launch finished without a complete set of measurements."""


def collect(topic: str, wait: bool, wait_seconds: int, interval: int) -> bool:
    """Poll a topic, save artefacts locally, and verify ZeRO-3 completion."""
    out_dir = pathlib.Path(__file__).resolve().parent / "results" / topic
    out_dir.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + (wait_seconds if wait else 0)
    seen, attachments, done = set(), {}, False
    consecutive_errors = 0
    zero3_rc = None

    while True:
        url = f"{NTFY}/{urllib.parse.quote(topic)}/json?poll=1"
        req = urllib.request.Request(url, headers={"User-Agent": "dsc-runpod-ctl/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                lines = resp.read().decode().splitlines()
        except Exception as exc:
            # Transient DNS/network blips are common and must NOT be read as
            # "the run is over" — that would abandon a pod mid-job.
            consecutive_errors += 1
            if consecutive_errors == 1 or consecutive_errors % 5 == 0:
                print(f"  (network hiccup #{consecutive_errors}: {exc}; retrying)")
            if consecutive_errors >= MAX_POLL_ERRORS:
                print(f"  giving up after {MAX_POLL_ERRORS} consecutive failures")
                break
            if not wait or time.time() > deadline:
                break
            time.sleep(interval)
            continue
        consecutive_errors = 0

        for line in lines:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") != "message" or msg["id"] in seen:
                continue
            seen.add(msg["id"])
            if msg.get("message"):
                print(f"  {msg['message']}")
                if "DONE" in msg["message"]:
                    done = True
                if status := re.fullmatch(r"\[6/6\] DONE ZeRO-3 rc=(\d+)", msg["message"]):
                    zero3_rc = int(status[1])
            att = msg.get("attachment")
            if att and att.get("url"):
                attachments[att.get("name", "artifact")] = att["url"]

        if done or not wait or time.time() > deadline:
            break
        time.sleep(interval)

    downloaded = set()
    manifests = []
    for name, url in attachments.items():
        target = out_dir / name
        if name.startswith(f"{ZERO3_EXAMPLE}/") and target.name == "measurements_complete.json":
            manifests.append(target)
            target = target.with_suffix(".json.pending")
        # Example names are nested now ("03_llms/01_llm_finetuning"),
        # and the log is named after the example, so the attachment filename
        # contains a "/". Without this the write fails with ENOENT and the log
        # -- the entire point of --collect -- is silently lost while the run
        # itself reports success.
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dsc-runpod-ctl/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                target.write_bytes(resp.read())
            downloaded.add(target)
            print(f"\n  saved {target}  ({target.stat().st_size} bytes)")
        except Exception as exc:
            print(f"  could not download {name}: {exc}")

    if zero3_rc is not None:
        if zero3_rc:
            raise Zero3CollectionError(f"ZeRO-3 launch or upload failed (rc={zero3_rc}).")
        try:
            manifest, = manifests
            pending = manifest.with_suffix(".json.pending")
            if pending not in downloaded:
                raise ValueError("ZeRO-3 completion manifest was not downloaded")
            reports = zero3_rank_reports(manifest.parent, pending)
            if not set(reports).issubset(downloaded):
                raise ValueError("not all ZeRO-3 rank reports were downloaded")
            pending.replace(manifest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Zero3CollectionError(f"ZeRO-3 artifact collection incomplete: {exc}") from exc

    if not seen:
        print("  Nothing published yet — pods take a few minutes to boot and install.")
    elif not done:
        print("\n  (no DONE marker — the run may still be going)")
    return done


def cmd_fetch(args: argparse.Namespace) -> int:
    """Poll the results topic and save everything under runpod/results/<topic>/."""
    failed = False
    try:
        collect(args.topic, args.wait, args.wait_seconds, args.interval)
    except Zero3CollectionError as exc:
        print(f"  {exc}")
        failed = True
    if args.terminate:
        if not args.pod:
            print("\n  --terminate needs --pod <id>. Find it with: pods")
            return 1
        cmd_terminate(argparse.Namespace(
            api_key=getattr(args, "api_key", None), pod_ids=[args.pod], all=False))
    return int(failed)


def cmd_smoke(args):
    """
    Dry-run several examples, each on its own pod, collecting results.

    This is the cheap way to answer "does topic N actually run on real
    hardware?" for the examples that cannot be tested locally. Each pod is
    independent, so one failure does not block the rest.
    """
    targets = args.examples or [
        "01_basics/01_neuralnet", "01_basics/02_convnet",
        "01_basics/03_convnet_cifar10", "01_basics/04_rnn",
    ]
    unknown = [t for t in targets if t not in EXAMPLES]
    if unknown:
        sys.exit(f"Unknown example(s): {unknown}")

    key = api_key(args)
    catalogue = gpu_catalogue(key)

    total = 0.0
    for name in targets:
        spec = EXAMPLES[name]
        fits = [g for g in catalogue if g["vram"] >= spec["min_vram"]]
        total += (fits[0]["price"] * spec["gpus"]) if fits else 0.0

    print(f"\n  Will start {len(targets)} pod(s), one per example:")
    for name in targets:
        spec = EXAMPLES[name]
        fits = [g for g in catalogue if g["vram"] >= spec["min_vram"]]
        price = (fits[0]["price"] * spec["gpus"]) if fits else 0
        print(f"    {name:46} {spec['gpus']}x{spec['min_vram']:>3}G  ~${price:.2f}/hr")
    print(f"\n  Combined burn rate: ~${total:.2f}/hour while they run.")
    print("  Each is capped by --dry-run, but pods are NOT auto-terminated —")
    print("  they stop billing only when you terminate them.")

    if not args.yes:
        print("\n  Refusing without --yes.")
        return 1

    topics = {}
    for name in targets:
        spec = EXAMPLES[name]
        fits = [g for g in catalogue if g["vram"] >= spec["min_vram"]]
        if not fits:
            print(f"  {name}: no GPU with >= {spec['min_vram']} GB — skipped")
            continue
        topic = f"dsc-{uuid.uuid4().hex[:20]}"
        ns = argparse.Namespace(
            api_key=getattr(args, "api_key", None), gpu=fits[0]["id"],
            count=spec["gpus"], disk=spec["disk"], volume=max(spec["disk"], 20),
            image=args.image, name=f"dsc-{name[:24]}", cloud=args.cloud, yes=True,
            start_cmd=bootstrap(name, spec, args.branch, topic, dry_run=True),
        )
        print(f"\n--- {name} ---")
        if cmd_create(ns) == 0:
            topics[name] = topic

    if topics:
        print("\n  Collect results with:")
        for name, topic in topics.items():
            print(f"    uv run runpod/runpod_ctl.py fetch {topic} --wait   # {name}")
        print("\n  THEN TERMINATE EVERYTHING:")
        print("    uv run runpod/runpod_ctl.py pods")
        print("    uv run runpod/runpod_ctl.py terminate <id> [<id> ...]")
    return 0


def cmd_pods(args):
    key = api_key(args)
    pods = list_pods(key)
    if not pods:
        print("\n  No pods. Nothing is billing.")
        return 0
    total = 0.0
    print(f"\n{'ID':22} {'STATUS':12} {'$/hr':>6}  NAME")
    print("-" * 74)
    for p in pods:
        cost = p.get("costPerHr") or p.get("adjustedCostPerHr") or 0
        total += float(cost)
        print(f"{p.get('id','?')[:22]:22} {str(p.get('desiredStatus'))[:12]:12} "
              f"{float(cost):6.2f}  {p.get('name','')}")
    print(f"\n  {len(pods)} pod(s), ~${total:.2f}/hour total.")
    ip_shown = False
    for p in pods:
        pm = p.get("portMappings") or {}
        if p.get("publicIp") and pm:
            print(f"  ssh root@{p['publicIp']} -p {pm.get('22', '?')}   # {p.get('id')}")
            ip_shown = True
    if not ip_shown:
        print("  (no public IP yet — pods take a minute to become reachable)")
    return 0


TERMINATE_RETRIES = 5


def terminate_with_retry(pod_id: str, key: str) -> bool:
    """Delete a pod, retrying through transient network failures.

    Returns True on success. A silent failure here bills indefinitely, so this
    retries and the caller shouts loudly if it still fails.
    """
    for attempt in range(1, TERMINATE_RETRIES + 1):
        try:
            # Raw urllib on purpose, NOT _request/_gql: both call sys.exit on
            # failure, which would kill this retry loop on its first bad
            # attempt. Money is on the line until this succeeds, so every
            # error here has to be survivable and retried.
            # Plain concatenation, not an f-string: GraphQL is mostly braces
            # and every one would need doubling, which is how the first
            # version of this line failed to parse.
            mutation = ("mutation { podTerminate(input: {podId: "
                        + _gql_str(pod_id) + "}) }")
            req = urllib.request.Request(
                GRAPHQL, data=json.dumps({"query": mutation}).encode(),
                method="POST",
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json",
                         "User-Agent": "deepspeed-course-runpod-ctl/1.0"})
            body = urllib.request.urlopen(req, timeout=30).read().decode()
            out = json.loads(body) if body.strip() else {}
            errors = out.get("errors") or []
            if not errors:
                return True
            msgs = "; ".join(e.get("message", str(e)) for e in errors).lower()
            if "not found" in msgs or "does not exist" in msgs:
                return True                 # already gone -- the goal is met
            print(f"    attempt {attempt}/{TERMINATE_RETRIES}: {msgs[:160]}")
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):      # already gone
                return True
            print(f"    attempt {attempt}/{TERMINATE_RETRIES}: HTTP {exc.code}")
        except Exception as exc:
            print(f"    attempt {attempt}/{TERMINATE_RETRIES}: {exc}")
        if attempt < TERMINATE_RETRIES:
            time.sleep(min(2 ** attempt, 20))
    return False


def list_pods(key):
    """Every pod on the account. GraphQL nests these under `myself`."""
    query = ("query { myself { pods { id name desiredStatus costPerHr "
             "machine { gpuDisplayName } runtime { uptimeInSeconds } } } }")
    me = _gql(key, query, "myself") or {}
    return me.get("pods") or []


def cmd_terminate(args):
    key = api_key(args)
    pod_ids = args.pod_ids
    if args.all:
        pod_ids = [p["id"] for p in list_pods(key)]
        if not pod_ids:
            print("  No pods. Nothing to terminate.")
            return 0
        print(f"  Terminating ALL {len(pod_ids)} pod(s): {', '.join(pod_ids)}")
    if not pod_ids:
        sys.exit("Give pod ids, or --all.")
    # Route through terminate_with_retry rather than firing one request: this
    # is the LAST line of defence against a pod billing forever, and it used
    # to print "terminated <id>" unconditionally -- announcing success it had
    # not checked. Report per pod and make a failure the exit code.
    failed = []
    for pid in pod_ids:
        if terminate_with_retry(pid, key):
            print(f"  terminated {pid}")
        else:
            failed.append(pid)
            print(f"  FAILED to terminate {pid}")

    if failed:
        print("\n  *** STILL BILLING: " + ", ".join(failed) + " ***")
        print("  Terminate by hand NOW at https://console.runpod.io/pods")
        return 1
    print("\n  Confirm with: uv run runpod/runpod_ctl.py pods")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Find a GPU, start a RunPod pod, run a deepspeed-course example.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--api-key", help="overrides RUNPOD_API_KEY")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gpus", help="list GPU types with live prices")
    g.add_argument("--min-vram", type=int, default=0)
    g.add_argument("--max-price", type=float)
    g.add_argument("--limit", type=int, default=20)
    g.set_defaults(func=cmd_gpus)

    r = sub.add_parser("recommend", help="suggest a GPU for a course example")
    r.add_argument("example")
    r.set_defaults(func=cmd_recommend)

    c = sub.add_parser("create", help="create a bare pod")
    c.add_argument("--gpu", required=True)
    c.add_argument("--count", type=int, default=1)
    c.add_argument("--disk", type=int, default=40)
    c.add_argument("--volume", type=int, default=40)
    c.add_argument("--image", default=DEFAULT_IMAGE)
    c.add_argument("--name", default="deepspeed-course")
    c.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    c.add_argument("--start-cmd")
    c.add_argument("--yes", action="store_true", help="required; billing starts at once")
    c.set_defaults(func=cmd_create)

    u = sub.add_parser("run", help="create a pod that clones the repo and trains")
    u.add_argument("example")
    u.add_argument("--gpu", help="default: cheapest that fits")
    u.add_argument("--image", default=DEFAULT_IMAGE)
    u.add_argument("--branch", default="main")
    u.add_argument("--repo", default=REPO_URL,
                   help="public GitHub repository URL (for a contribution fork)")
    u.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    u.add_argument("--yes", action="store_true", help="required; billing starts at once")
    u.add_argument("--collect", action="store_true",
                   help="have the pod push progress and its log back (no SSH needed)")
    u.add_argument("--wait", action="store_true",
                   help="block until the pod reports DONE, collecting as it goes")
    u.add_argument("--terminate", action="store_true",
                   help="with --wait: terminate the pod afterwards, even on error")
    u.add_argument("--wait-seconds", type=int, default=1800)
    u.add_argument("--interval", type=int, default=20)
    u.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS,
                   help="in-pod watchdog: hard ceiling on pod lifetime")
    u.add_argument("--dry-run", action="store_true",
                   help=f"cap the training step at {DRY_RUN_SECONDS}s — proves the "
                        f"pipeline works without paying for a full run")
    u.set_defaults(func=cmd_run)

    f = sub.add_parser("fetch", help="download results the pod pushed")
    f.add_argument("topic")
    f.add_argument("--wait", action="store_true", help="block until the pod reports DONE")
    f.add_argument("--wait-seconds", type=int, default=1800)
    f.add_argument("--interval", type=int, default=20)
    f.add_argument("--terminate", action="store_true", help="terminate --pod when done")
    f.add_argument("--pod", help="pod id to terminate")
    f.set_defaults(func=cmd_fetch)

    sm = sub.add_parser("smoke", help="dry-run several examples, one pod each")
    sm.add_argument("examples", nargs="*", help="default: the four CPU-scale examples")
    sm.add_argument("--image", default=DEFAULT_IMAGE)
    sm.add_argument("--branch", default="main")
    sm.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    sm.add_argument("--yes", action="store_true", help="required; billing starts at once")
    sm.set_defaults(func=cmd_smoke)

    l = sub.add_parser("pods", help="list pods and what they are costing")
    l.set_defaults(func=cmd_pods)

    t = sub.add_parser("terminate", help="terminate pods (stops billing)")
    t.add_argument("pod_ids", nargs="*")
    t.add_argument("--all", action="store_true", help="terminate every pod on the account")
    t.set_defaults(func=cmd_terminate)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
