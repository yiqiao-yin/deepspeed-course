#!/bin/bash
# Run every regression test. Requires only `uv` — each test declares its own
# dependencies inline (PEP 723) or requests them via `uv run --with`.
#
#     ./tests/run_all.sh
#
# No GPU required: these tests cover the pure logic of the fixes, not the
# distributed training itself.

set -u

cd "$(dirname "$0")/.." || exit 1

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed. Install it with:"
    echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

FAILED=0
TESTS=(
    tests/test_ds_configs.py
    tests/test_stock_leakage.py
    tests/test_attention_layers.py
    tests/test_ts_forecasting.py
    tests/test_grpo_rewards.py
    tests/test_preference_losses.py
    tests/test_reward_model.py
    tests/test_video_frames.py
    tests/test_runpod_ctl.py
    tests/test_runpod_zero3_artifacts.py
    tests/test_docs_style.py
    tests/test_incident_records.py
    tests/test_token_compression.py
    tests/test_star_memory.py
    tests/test_video_eval.py
    tests/test_tmrope.py
    tests/test_duplex.py
    tests/test_omni_eval.py
    tests/test_modern_cifar.py
    tests/test_ocr_metrics.py
    tests/test_ranking_losses.py
    tests/test_groupwise_ranking.py
    tests/test_glm53_arch.py
    tests/test_qwen38_arch.py
    tests/test_config_kwargs.py
    tests/test_torch_index_pins.py
    tests/test_synthetic_data_is_learnable.py
    tests/test_mla.py
    tests/test_multigpu_download_guard.py
    tests/test_cifar10_source.py
    tests/test_moe_routing.py
    tests/test_prefill_decode.py
    tests/test_tier3_claims.py
    tests/test_obstacle_hopper.py
    tests/test_biped_stairs.py
    tests/test_terrain_vision.py
    tests/test_terrain_navigation.py
    tests/test_mars_terrain.py
    tests/test_mars_mjx.py
    tests/test_terrain_vlm.py
    tests/test_morphology.py
    tests/test_bodyspec.py
    tests/test_perception_pays.py
    tests/test_aerial_stabilization.py
    tests/test_barrel_roll.py
    tests/test_land_on_target.py
    tests/test_fly_on_mars.py
    tests/test_thruster_failure.py
    tests/test_learned_dynamics.py
    tests/test_teacher_student.py
    tests/test_rl_trading.py
    tests/test_riemann_scaling.py
    tests/test_agent_harness.py
    tests/test_evoformer.py
    tests/test_evoformer_data_is_learnable.py
    tests/test_pairformer.py
    tests/test_published_protein_numbers.py
    tests/test_structure_module.py
    tests/test_cath_source.py
    tests/test_ss_derivation.py
    tests/test_kimi_k3_plan.py
    tests/test_qlora.py
)

for test in "${TESTS[@]}"; do
    command=(uv run "$test")
    if [[ "$test" == tests/test_runpod_zero3_artifacts.py ]]; then
        command=(uv run --with pytest python -m pytest "$test")
    fi
    if ! "${command[@]}"; then
        FAILED=$((FAILED + 1))
    fi
done

if ! bash 03_llms/14_zero3_quantized/run_cpu_tests.sh; then
    echo "ZeRO-3 BF16/NF4 lab regression failed." >&2
    FAILED=$((FAILED + 1))
fi

echo
echo "========================================================================"
if [ "$FAILED" -eq 0 ]; then
    echo "ALL SUITES PASSED"
else
    echo "$FAILED SUITE(S) FAILED"
fi
echo "========================================================================"

exit "$FAILED"
