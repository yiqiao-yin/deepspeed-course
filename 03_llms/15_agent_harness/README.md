# Does Scaffolding Substitute for Parameters?

**Baseline:** the same model, greedy, one sample — **46.7%** — and a
*random* chooser over the same eight samples, which is what separates
verification from sampling.
**Budget:** 240 generated tasks at difficulty 3, N = 8 samples at
temperature 0.8, 320 max new tokens, seed 20261129, one RTX 4090.

Four arms over **one model family**, so size is the only thing that moves:

| arm | what | isolates |
|---|---|---|
| **A** | Qwen3-1.7B, greedy, 1 sample | the floor |
| **B** | Qwen3-1.7B, best-of-8, **oracle** picks | the harness |
| **C** | Qwen3-1.7B, best-of-8, **random** picks | **the control** |
| **D** | Qwen3-8B, greedy, 1 sample | parameters |

---

## The result

| arm | solved | output tokens | peak VRAM |
|---|---:|---:|---:|
| A — 1.7B greedy | 46.7% | 20,059 | **3.9 GB** |
| B — best-of-8, oracle | **55.0%** | 107,336 | **3.9 GB** |
| C — best-of-8, random | 45.0% | 186,688 | 3.9 GB |
| D — 8B greedy | 58.3% | 18,408 | 16.4 GB |

**A model 4.7× smaller, wrapped in a harness, closes most of the gap** —
55.0% against 58.3%, at **a quarter of the memory** and **5.8× the output
tokens**.

> **Read that carefully.** The paired test cannot separate B from D
> (p = 0.40), and that is *absence of evidence, not evidence of
> equality*. With 68 discordant pairs a real 3.3-point advantage for the
> bigger model is entirely compatible with this data — the experiment
> simply cannot resolve it. What IS established at p < 0.0001 is that
> the harness beats its own floor and that verification, not sampling,
> is what earned it.

That is the trade, and it is a systems trade rather than a quality one:

> A harness buys capability with **tokens**. Parameters buy it with
> **memory**. Only one of those has to fit on the card at once.

---

## Arm C is the experiment, and it earned its place

Look at arm C: **45.0%, below the 46.7% floor.** Sampling at temperature is
slightly *worse* per draw than greedy decoding. So best-of-8's entire gain,
and a little more, came from **verification** — not from drawing more
samples.

```
  B − A   = +8.3 pts    everything best-of-8 bought   ← the tempting headline
  C − A   = −1.7 pts    what SAMPLING alone bought    ← negative
  B − C   = +10.0 pts   what VERIFICATION earned      ← the real number
```

Without arm C, `+8.3` would have been reported as "best-of-N helps" with no
way to know whether a verifier was needed at all. Paired and exact:

| comparison | discordant | p |
|---|---|---:|
| does the harness beat the floor? | 20 vs **0** | **< 0.0001** |
| does **verification** beat random choice? | 26 vs 2 | **< 0.0001** |
| does the harness reach the big model? | 30 vs 38 | 0.3961 |

220 of 240 tasks were solved by both arms or by neither and carry no
information at all — which is why the paired test matters and why the first
runs at 60 tasks could not settle anything.

The design was validated on CPU with stub models *before* any GPU was
rented. `tests/test_agent_harness.py` builds a world where verification
earns the gain and one where sampling does:

| world | lift | from verification | verdict |
|---|---:|---:|---|
| verification-driven | +0.33 | +0.25 | **HOLDS** |
| sampling-driven | **+0.92** | +0.08 | **FAILS** |

The sampling-driven world shows a **three times larger** headline and
correctly fails.

---

## The falsifier FAILED, and that is reported as-is

> Written before the first run: **HOLDS** only if the harness beats the
> floor by **≥ 10 points** and at least half survives the control.

```
  lift over floor      +0.083
  clause 1 (>= 10pts)   False      <-- FAILS
  clause 2 (verif >= half)  True
  VERDICT: FAILS
```

**The lift was +8.3 points. The bar was 10. It missed.**

The paired test says the effect is real beyond doubt (p < 0.0001), and
clause 2 — the one expected to fire — passed comfortably. But a
pre-registered criterion is only worth something if it binds when
inconvenient, so the verdict stands as FAILS.

What that teaches is about the *instrument*, not the result: a threshold on
a difference of rates was the wrong tool. It ignores pairing, and 220 of
240 tasks here are uninformative. The paired test was added **after** the
60-task runs showed the verdict flipping, and a future version of this lab
should pre-register *that* instead. The threshold is left in place so the
record shows what was promised and what happened.

### A verdict decided by floating point

One 60-task run printed `FAILS` when it should have read HOLDS. Arm A
solved 24/60 and arm B 30/60 — a lift of **exactly 10 points**, which
clause 1 requires. In binary, `0.5 − 0.4 == 0.09999999999999998`.

Nothing about the experiment was wrong; the comparison was, and it failed
quietly — a tidy table with a flipped conclusion.
`results/run1_RTX4090_unseeded.txt` keeps its wrong verdict line visible.
The fix is a 1e-9 tolerance plus a test pinning **both** directions:
exactly 10 points must read HOLDS, and a genuine 8.3-point lift must still
FAIL — without the second, the epsilon could swallow anything.

---

## Why the harness buys so little: the samples are not independent

This is the lab's real finding, and it was not what it set out to measure.

Arm C measures the per-sample rate directly: **45.0%**. If eight samples
were independent draws at that rate, best-of-8 would succeed
`1 − 0.55⁸ = 99.2%` of the time, and arm B's oracle **cannot miss** a
passing candidate. Measured arm B: **55.0%**.

Both are true only if the samples are correlated, so the lab stopped
inferring and counted how many of the eight passed, per task:

```
   0 passing  110 tasks  ██████████████████
   1 passing   10 tasks  ██
   2 passing    4 tasks  █
   3 passing    6 tasks  █
   4 passing    5 tasks  █
   5 passing    4 tasks  █
   6 passing    4 tasks  █
   7 passing   13 tasks  ██
   8 passing   84 tasks  ██████████████
```

**81% of tasks are all-or-nothing.** Independent draws at 45% predict about
**1%**. The model does not make eight attempts — it makes one attempt eight
times. Temperature changes the wording, not the idea.

Stable across every run: 87%, 83%, 81%.

That caps every possible selector. **No chooser, however good, can pick a
correct answer out of eight wrong ones** — and on 110 of 240 tasks there
was no correct answer to find. The bottleneck is *diversity*, not
selection, which is why a better verifier would not help here and a
different sampling strategy might.

---

## At 60 tasks this experiment could not resolve its own question

| run | n | A | B | C | D | verdict |
|---|---:|---:|---:|---:|---:|---|
| 1 | 60 | 40.0% | 46.7% | 40.0% | 55.0% | FAILS |
| 2 | 60 | 40.0% | **50.0%** | 43.3% | 55.0% | *(HOLDS, once the float bug was fixed)* |
| 3 | 60 | 40.0% | **45.0%** | 43.3% | 55.0% | FAILS |
| 4 | 240 | 46.7% | 55.0% | 45.0% | 58.3% | FAILS |
| **5** | **240** | 46.7% | 55.0% | 45.0% | 58.3% | FAILS |

Runs 4 and 5 are **byte-identical** — same seed, and transformers moved
5.20.2 → 5.16.1 between them without changing a single number. Run 5 is
the published one because it comes from the committed lock.

Arm B moved five points across identical 60-task runs and **the verdict
moved with it**. Arms A and D are greedy and returned the same number every
time, which is how we know the wobble was sampling rather than the task
set. Resolving a 10-point difference near p = 0.4 needs roughly **384
tasks** unpaired; the paired test needs fewer, and 240 is where the extra
GPU time stopped buying resolution.

---

## Why this is a DeepSpeed-course lab

Every other topic here trades one resource for another: ZeRO trades
communication for memory, token compression trades detail for context,
STAR memory trades history for a bound. This one asks the same question of
*inference*: **can you buy capability with tokens instead of parameters?**

Measured: **yes, to about 71% of a 4.7× scale-up, for 5.8× the tokens and a
quarter of the memory** — and the ceiling is set by sample diversity, not
by the selector.

No `deepspeed` launcher, deliberately: four arms sample from a frozen
model, so there is no optimizer, no gradient and no model state, and ZeRO
shards exactly those three. The batch script is `run_slurm.sh`.

---

## Hardware

| | |
|---|---|
| **Minimum** | 1 × 24 GB — Qwen3-8B is 16.4 GB in bf16 |
| **Measured on** | RTX 4090 (24 GB), RunPod, ~$0.34/hr |
| **Runtime** | ~25 min at 60 tasks, ~1.6 h at 240 |
| **Downloads** | ~20 GB of weights (1.7B + 8B) |
| **No GPU?** | `--plan` and the full design test both run on CPU |

Both models fit the same card **on purpose**: if the big model wins, it
must not be because it got hardware the small one could not have had.

---

## Environment & Local Testing

```bash
cd 03_llms/15_agent_harness
uv sync

# No GPU: capacity arithmetic and the design
uv run run_experiment.py --plan

# Calibrate BEFORE running. A task set every arm solves measures nothing.
uv run calibrate.py --model Qwen/Qwen3-1.7B --tasks 48 --difficulties 3,4

# The experiment
uv run run_experiment.py --max-tasks 240 --n-samples 8 --difficulty 3
```

The whole four-arm design runs on CPU with stub models, no torch:

```bash
uv run tests/test_agent_harness.py      # from the repo root
```

CPU-only readers hit `require_gpu()` *before* torch is imported;
`ALLOW_CPU=1` overrides it.

---

## What a qualified result looks like

1. **Calibrate first.** The floor must land roughly 20–70%. Outside that
   band the arms cannot separate and every table still looks clean.
2. **Report the spread.** Arm B moved 45.0 / 46.7 / 50.0 across three
   identical 60-task runs, and the verdict moved too.
3. **Keep arm C.** Here it came in *below* the floor, which is the whole
   reason we can attribute the gain to verification rather than sampling.
4. **Read the pass-count histogram before believing any best-of-N number.**
   If it is U-shaped, more samples will not help and a better verifier will
   not either.
5. **Use a paired test.** 220 of 240 tasks carried no information; an
   unpaired comparison of rates throws away the only 20 that did.

---

## Two things that shipped broken

**The difficulty knob was inert.** First measurement, greedy, 20 tasks a
level:

```
  Qwen3-1.7B    65%  65%  55%  55%      flat
  Qwen3-0.6B    45%  25%  40%  55%      NON-MONOTONIC
```

Level 4 was the *easiest* for the smaller model. A longer chain of filters
is not harder — each stage becomes one more comprehension, so length adds
typing rather than thinking. The test covering it asserted only that the
prompt got longer, which a completely dead knob passes. Fixed by adding
stages needing **position, order or state**; re-measured at 48 tasks a
level, difficulty 3 gives 25.0% (0.6B) and 37.5% (1.7B).

**The RunPod harness dropped every lab's arguments.** `bootstrap()` built
`uv run python <script>` and never read `spec["args"]`, which 21 examples
set. Caught here only because this lab was registered for 240 tasks and a
pod returned 60 — byte-identical to an earlier run, which is the sole
reason it was not published as the 240-task result. Fixed in
`runpod/runpod_ctl.py` with a test naming all 21.

---

## Files

| file | role |
|---|---|
| `tasks.py` | the generator — contamination-free by construction |
| `verifier.py` | runs candidates in a **separate process** with a timeout |
| `harness.py` | the four arms, McNemar, the falsifier — **no model** |
| `run_experiment.py` | entry point; `--plan` needs no GPU |
| `calibrate.py` | pick the difficulty before spending anything |
| `results/` | all four run logs, including the one with the wrong verdict |

---

## References

- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on
  Code.* — the `pass@k` estimator arm B realises exactly.
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word
  Problems.* — verification as a selector over sampled solutions.
- Wang, X. et al. (2022). *Self-Consistency Improves Chain of Thought
  Reasoning.* — selection without an oracle, and why diversity bounds it.
- Brown, B. et al. (2024). *Large Language Monkeys: Scaling Inference
  Compute with Repeated Sampling.* — coverage against sample count; the
  all-or-nothing histogram here is the flat end of that curve.
- Stroebl, B. et al. (2024). *Inference Scaling Flaws.* — why an imperfect
  verifier breaks the arithmetic that makes best-of-N look free.
