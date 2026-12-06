#!/usr/bin/env python3
"""
Does scaffolding substitute for parameters?

Four arms over one model family, on generated tasks with an oracle verifier:

    A  small model, greedy, one sample                 the floor
    B  small model, N samples, ORACLE picks            the harness
    C  small model, N samples, RANDOM picks            the control
    D  large model, greedy, one sample                 parameters

Arm C is the experiment. It burns the same tokens as B and draws the same
samples; it just cannot see the verifier. Without it, "best-of-N beat
single-shot" is not evidence that verification helps -- drawing N samples
raises the score on its own whenever any sample would have passed.

    uv run run_experiment.py --plan            # no GPU: capacity + design
    uv run run_experiment.py --max-tasks 8     # cheap smoke test
    uv run run_experiment.py                   # the full run

Everything measured is written to results/ AND printed. On a rented pod the
log is the only artefact that survives the machine, which 06_riemann_scaling
learned by losing a measurement to a terminated pod.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import sys
import time
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

# Model family, one axis. Same pretraining recipe and tokenizer, so size is
# the only thing that moves between arm A and arm D -- a comparison across
# families would confound scale with everything else.
SMALL = "Qwen/Qwen3-1.7B"
LARGE = "Qwen/Qwen3-8B"

N_SAMPLES = 8
TEMPERATURE = 0.8
TOP_P = 0.95
MAX_NEW_TOKENS = 320
N_TASKS = 240          # 60 could not resolve the effect; see the README
DIFFICULTY = 3
SEED = 20261129


def require_gpu() -> None:
    """
    Stop with a clear message when no CUDA device is available.

    torch is imported here rather than at module scope so a reader without
    a GPU gets this message instead of a CUDA traceback. Checks
    torch.cuda.is_available() rather than nvidia-smi, because the latter
    reports the DRIVER and sails past CUDA_VISIBLE_DEVICES="".
    """
    try:
        import torch
    except ImportError:
        print("\n[preflight] PyTorch is not installed. From this folder:")
        print("            uv sync\n")
        sys.exit(1)

    if torch.cuda.is_available():
        return

    if os.environ.get("ALLOW_CPU") == "1":
        print("\n[preflight] No GPU. ALLOW_CPU=1 set, continuing on CPU.")
        print("            Expect this to take hours; use --max-tasks 2.\n")
        return

    print("\n[preflight] No CUDA GPU visible. This lab generates thousands of")
    print("            samples from a language model, which needs one.\n")
    print("  What you can still do, with no GPU at all:")
    print("      uv run python run_experiment.py --plan")
    print("        capacity arithmetic and the experimental design")
    print("      uv run tests/test_agent_harness.py        (from the repo root)")
    print("        the whole four-arm design, exercised with stub models\n")
    print("  To rent a GPU (24 GB fits both model sizes):")
    print("      uv run runpod/runpod_ctl.py run 03_llms/15_agent_harness \\")
    print("           --collect --wait --terminate --yes\n")
    sys.exit(1)


def plan() -> dict:
    """
    Capacity and design, computed without torch and without a download.

    The memory column is the reason this lab sits in a DeepSpeed course: a
    harness buys accuracy with TOKENS, a bigger model buys it with
    PARAMETERS, and only one of those has to fit on the card at once.
    """
    rows = []
    for name, params_b in ((SMALL, 1.7), (LARGE, 8.0)):
        weights = params_b * 2                      # bf16: 2 bytes a parameter
        # KV cache and activations for short single-sequence generation are
        # small beside the weights; 20% covers them with room to spare.
        rows.append({
            "model": name,
            "params_b": params_b,
            "weights_gb": weights,
            "est_peak_gb": round(weights * 1.2, 1),
        })
    return {
        "models": rows,
        "n_tasks": N_TASKS,
        "n_samples": N_SAMPLES,
        "difficulty": DIFFICULTY,
        "seed": SEED,
        "samples_per_arm": {"A": N_TASKS, "B": f"<= {N_TASKS * N_SAMPLES}",
                            "C": N_TASKS * N_SAMPLES, "D": N_TASKS},
    }


def print_plan(data: dict) -> None:
    print("\n  CAPACITY -- what has to fit on the card\n")
    print(f"  {'model':<22} {'params':>8} {'bf16 weights':>14} {'est peak':>10}")
    for m in data["models"]:
        print(f"  {m['model']:<22} {m['params_b']:>7.1f}B {m['weights_gb']:>13.1f}G "
              f"{m['est_peak_gb']:>9.1f}G")
    print("\n  Both fit one 24 GB card, so arm D is not a memory excuse:")
    print("  if the big model wins, it wins on parameters, not on hardware")
    print("  the small model could not have had.\n")

    print("  DESIGN -- four arms, one model family\n")
    print("    A  small, greedy, 1 sample            the floor")
    print(f"    B  small, {N_SAMPLES} samples, ORACLE picks     the harness")
    print(f"    C  small, {N_SAMPLES} samples, RANDOM picks     THE CONTROL")
    print("    D  large, greedy, 1 sample            parameters\n")
    print("  B and C cost the same and differ only in whether the chooser")
    print("  can see the verifier. B - C is what verification earns;")
    print("  B - A is not, because sampling N times raises the score on")
    print("  its own. Reporting B - A alone is the trap this lab is about.\n")

    s = data["samples_per_arm"]
    print(f"  Samples to generate: A {s['A']}, B {s['B']}, C {s['C']}, D {s['D']}")
    print(f"  Tasks {data['n_tasks']} at difficulty {data['difficulty']}, "
          f"seed {data['seed']}\n")
    print("  PASS: plan computed. No model was downloaded and nothing was")
    print("        measured. Run without --plan on a CUDA machine.\n")


def build_generator(model_id: str, args):
    """
    Return (generate, info). `generate(prompt, n)` yields n completions.

    n == 1 decodes GREEDILY and n > 1 samples at temperature. That split is
    deliberate and it is why arm C is not redundant: arm A is what a user
    gets by default, while B and C sample from a different distribution.
    Collapsing them would let a temperature effect masquerade as a harness
    effect.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Seed the sampler. The task set was already reproducible via its own
    # seed, but GENERATION was not -- so two runs of "the same" experiment
    # differed by however the RNG happened to fall, and a reader could not
    # reproduce a published arm. Seeding here costs nothing and makes the
    # whole run a function of (--seed, model, tasks).
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def generate(prompt: str, n: int):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False)
        enc = tok(text, return_tensors="pt").to(model.device)
        kw = dict(max_new_tokens=args.max_new_tokens,
                  pad_token_id=tok.eos_token_id)
        if n == 1:
            kw.update(do_sample=False)
        else:
            kw.update(do_sample=True, temperature=args.temperature,
                      top_p=TOP_P, num_return_sequences=n)
        with torch.no_grad():
            out = model.generate(**enc, **kw)
        prompt_len = enc["input_ids"].shape[1]
        return [(tok.decode(seq[prompt_len:], skip_special_tokens=True),
                 int(seq.shape[0] - prompt_len)) for seq in out]

    def peak_gb():
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)

    return generate, peak_gb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true",
                    help="capacity and design only; no GPU, no download")
    ap.add_argument("--max-tasks", type=int, default=N_TASKS)
    ap.add_argument("--n-samples", type=int, default=N_SAMPLES)
    ap.add_argument("--difficulty", type=int, default=DIFFICULTY)
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--small", default=SMALL)
    ap.add_argument("--large", default=LARGE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()

    data = plan()
    if args.plan:
        print_plan(data)
        return

    require_gpu()

    import torch
    from harness import (falsifier, mcnemar, run_best_of_n,
                         run_random_of_n, run_single)
    from tasks import generate_set

    tasks = generate_set(args.max_tasks, seed=args.seed,
                         difficulty=args.difficulty)
    print(f"\n  {len(tasks)} generated tasks, difficulty {args.difficulty}, "
          f"seed {args.seed}")
    print(f"  N = {args.n_samples} samples, temperature {args.temperature}\n")

    results, peaks = {}, {}

    print(f"  loading {args.small} ...")
    gen_small, peak_small = build_generator(args.small, args)
    for arm, fn in (("A", lambda: run_single(tasks, gen_small, "A")),
                    ("B", lambda: run_best_of_n(tasks, gen_small,
                                                args.n_samples, "B")),
                    ("C", lambda: run_random_of_n(tasks, gen_small,
                                                  args.n_samples, args.seed, "C"))):
        t0 = time.perf_counter()
        results[arm] = fn()
        print(f"    arm {arm}: {results[arm].solve_rate:6.1%}  "
              f"{results[arm].output_tokens:>7,} tokens  "
              f"{time.perf_counter() - t0:6.1f}s")
    peaks["small"] = peak_small()

    del gen_small
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print(f"  loading {args.large} ...")
    gen_large, peak_large = build_generator(args.large, args)
    t0 = time.perf_counter()
    results["D"] = run_single(tasks, gen_large, "D")
    print(f"    arm D: {results['D'].solve_rate:6.1%}  "
          f"{results['D'].output_tokens:>7,} tokens  "
          f"{time.perf_counter() - t0:6.1f}s")
    peaks["large"] = peak_large()

    # ---- the table ------------------------------------------------------
    print("\n  RESULTS\n")
    print(f"  {'arm':<4} {'what':<34} {'solved':>8} {'tokens':>9} {'peak GB':>8}")
    labels = {"A": f"{args.small} greedy",
              "B": f"best-of-{args.n_samples}, oracle picks",
              "C": f"best-of-{args.n_samples}, RANDOM picks",
              "D": f"{args.large} greedy"}
    for arm in "ABCD":
        r = results[arm]
        pk = peaks["large"] if arm == "D" else peaks["small"]
        print(f"  {arm:<4} {labels[arm]:<34} {r.solve_rate:>7.1%} "
              f"{r.output_tokens:>9,} {str(pk):>8}")

    v = falsifier(results["A"], results["B"], results["C"])
    print("\n  THE FALSIFIER, written before the run\n")
    print("    HOLDS only if the harness beats the floor by >= 10 points")
    print("    AND at least half that margin survives the control.\n")
    print(f"    lift over floor      {v['lift_over_floor']:+.3f}")
    print(f"      from sampling      {v['attributable_to_sampling']:+.3f}")
    print(f"      from verification  {v['attributable_to_verification']:+.3f}")
    print(f"    clause 1 (>= 10 pts)         {v['clause_1_lift_at_least_10pts']}")
    print(f"    clause 2 (verif >= half)     {v['clause_2_verification_at_least_half']}")
    print(f"\n    VERDICT: {v['verdict']}\n")

    # ---- paired comparison ----------------------------------------------
    # Arms run on the SAME tasks, so an unpaired reading of two solve rates
    # discards the pairing and underpowers the comparison badly: tasks
    # solved by both arms, or by neither, say nothing about which is
    # better. Only the discordant pairs carry information.
    print("  PAIRED COMPARISON (McNemar, exact)\n")
    for lo, hi, what in (("A", "B", "does the harness beat the floor?"),
                         ("C", "B", "does VERIFICATION beat random choice?"),
                         ("B", "D", "does the harness reach the big model?")):
        m = mcnemar(results[lo], results[hi])
        print(f"    {lo} vs {hi}  -- {what}")
        print(f"      only {lo}: {m['only_' + lo]:>3}   only {hi}: "
              f"{m['only_' + hi]:>3}   discordant: {m['discordant']:>3}"
              f"   p = {m['p_value']:.4f}")
    print(f"\n    {mcnemar(results['A'], results['B'])['uninformative_tasks']}"
          " of the tasks were solved by both arms or by neither, and")
    print("    carry no information about which arm is better.\n")

    # ---- are the N samples independent? ---------------------------------
    # PRINTED, not merely stored. The first run of this lab wrote its
    # per-task detail to results/*.json and then the pod was destroyed,
    # taking the only copy with it -- the same way 06_riemann_scaling lost
    # its matmul control. On rented hardware stdout is the artefact.
    hist = results["C"].pass_count_histogram()
    if hist:
        n = args.n_samples
        per_sample = results["C"].solve_rate
        predicted = 1.0 - (1.0 - per_sample) ** n

        print("  ARE THE SAMPLES INDEPENDENT?\n")
        print(f"    per-sample success (arm C)         {per_sample:6.1%}")
        print(f"    best-of-{n} IF independent          {predicted:6.1%}")
        print(f"    best-of-{n} measured (arm B)        "
              f"{results['B'].solve_rate:6.1%}")
        print()
        print(f"    how many of the {n} samples passed, per task:")
        total_t = sum(hist.values())
        for k in range(n + 1):
            cnt = hist.get(k, 0)
            bar = "#" * round(40 * cnt / max(total_t, 1))
            print(f"      {k:>2} passing  {cnt:>3} task(s)  {bar}")
        ends = hist.get(0, 0) + hist.get(n, 0)
        print(f"\n    all-or-nothing tasks: {ends}/{total_t} "
              f"({ends / max(total_t, 1):.0%})")
        print("    Independent draws would spread across the middle; a")
        print("    model repeating one mistake piles up at 0 and N.\n")

    gap = results["D"].solve_rate - results["A"].solve_rate
    closed = ((results["B"].solve_rate - results["A"].solve_rate) / gap) if gap else None
    if closed is not None:
        print(f"  Scaling {args.small} -> {args.large} is worth "
              f"{gap:+.1%}.")
        print(f"  The harness closes {closed:.0%} of that gap, using "
              f"{results['B'].output_tokens / max(results['D'].output_tokens, 1):.1f}x "
              f"the output tokens")
        print(f"  and {peaks['small']} GB instead of {peaks['large']} GB.\n")

    if args.max_tasks < N_TASKS:
        print(f"  NOTE: capped at {args.max_tasks} of {N_TASKS} tasks")
        print("        (--max-tasks). A short run is not a failed run; the")
        print("        published figures come from the full set.\n")

    out = pathlib.Path(args.output_dir)
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "arms": {k: r.row() for k, r in results.items()},
        "per_task": {k: r.per_task for k, r in results.items()},
        "falsifier": v,
        "peaks_gb": peaks,
        "config": vars(args),
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "platform": platform.platform(),
        },
    }
    path = out / f"harness_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"  wrote {path}\n")


if __name__ == "__main__":
    main()
