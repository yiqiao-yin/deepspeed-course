---
sidebar_position: 21
---

# Scaffolding Versus Parameters

:::info Reading this without a background in machine learning
The plain words boxes carry the whole story; the technical detail around them
is there if you want it.

**The one line version:** instead of buying a bigger AI model, we made a small
one answer eight times and kept whichever answer actually worked. It nearly
caught up with a model almost five times its size, using a quarter of the
memory. Then we looked at *why* it only nearly caught up, and found something
more interesting than the original question.
:::

**Baseline:** the same model, greedy, one answer — **46.7%** — plus a *random*
chooser over the same eight answers, which is what separates verification from
mere sampling.
**Budget:** 240 generated tasks at difficulty 3, 8 samples at temperature 0.8,
320 max new tokens, seed 20261129, one RTX 4090.

**Falsifier (written before the first run):** HOLDS only if the harness beats
the floor by ≥ 10 points and at least half that survives the control.
Measured +8.3. **FAILS** — reported as-is below.

---

## The four arms

```mermaid
flowchart LR
  subgraph S["one task, four ways to answer it"]
    A["A · small model<br/>one answer"]
    C["C · small model<br/>8 answers, pick at RANDOM"]
    B["B · small model<br/>8 answers, keep one that WORKS"]
    D["D · big model<br/>one answer"]
  end
  A --> R["score"]
  C --> R
  B --> R
  D --> R

  classDef deep   fill:#08182a,stroke:#2d5a86,stroke-width:1.5px,color:#ffffff
  classDef dark   fill:#0a1f33,stroke:#2d5a86,stroke-width:1.5px,color:#ffffff
  classDef base   fill:#16324f,stroke:#3f6f9f,stroke-width:1.5px,color:#ffffff
  classDef bright fill:#1e5f8f,stroke:#63a3d0,stroke-width:1.5px,color:#ffffff
  classDef steel  fill:#28527a,stroke:#6aa2cd,stroke-width:1.5px,color:#ffffff

  class S deep
  class A,D base
  class C steel
  class B bright
  class R base
```

**Arm C is the experiment.** It costs exactly what B costs — same model, same
eight samples, same tokens — and differs in one thing: it cannot see whether an
answer worked.

:::tip In plain words
If you let something guess eight times and keep the best guess, it will score
better — even if you had no way of telling which guess was best, because
sometimes one of the eight is right by luck. Arm C measures how much of the
improvement is just that luck. Anything left over is what *checking* bought.
:::

---

## The result

![the four arms](/img/harness/arms.png)

| arm | solved | output tokens | peak VRAM |
|---|---:|---:|---:|
| A — 1.7B greedy | 46.7% | 20,059 | **3.9 GB** |
| B — best-of-8, verified | **55.0%** | 107,336 | **3.9 GB** |
| C — best-of-8, random | 45.0% | 186,688 | 3.9 GB |
| D — 8B greedy | 58.3% | 18,408 | 16.4 GB |

**The control landed *below* the floor.** Sampling at temperature is slightly
worse per draw than greedy decoding, so best-of-8's entire gain — and a little
more — came from checking the answers:

```
  B − A  = +8.3 pts    everything best-of-8 bought   ← the tempting headline
  C − A  = −1.7 pts    what sampling alone bought    ← negative
  B − C  = +10.0 pts   what VERIFICATION earned      ← the real number
```

Paired and exact, because arms run on the same tasks:

| comparison | discordant | p |
|---|---|---:|
| harness beats the floor | 20 vs **0** | **< 0.0001** |
| **verification** beats random choice | 26 vs 2 | **< 0.0001** |
| harness reaches the big model | 30 vs 38 | 0.3961 |

That last row needs care. The test **cannot separate** B from D — which is
*absence of evidence, not evidence of equality*. With 68 discordant pairs, a
real 3.3-point edge for the bigger model fits this data fine; the experiment
cannot resolve it. What IS established beyond doubt is the first two rows.

220 of 240 tasks were solved by both arms or by neither and carry no
information — which is why the paired test matters, and why earlier 60-task
runs could not settle anything.

---

## The finding nobody went looking for

![independence](/img/harness/independence.png)

Arm C measures the per-answer success rate: **45%**. If the eight answers were
*independent* tries at 45%, at least one would work **99.2%** of the time — and
arm B's checker cannot miss a working answer. Measured arm B: **55%**.

Both can only be true if the eight answers are nearly the same answer. So we
counted how many of the eight passed, per task — and **81% of tasks are
all-or-nothing**, where independence predicts about 1%.

:::tip In plain words
We assumed asking eight times gives eight chances. It does not. The model
mostly gets a task right every single time, or wrong every single time. Raising
the "temperature" makes it word the answer differently, not think differently.
:::

This caps every possible checker. **No chooser can pick a correct answer out of
eight wrong ones** — and on 110 of 240 tasks there was no correct answer among
them. The bottleneck is *diversity*, not selection: a better verifier would buy
nothing here, while a different sampling strategy might.

---

## Tokens or memory — pick one

![the trade-off](/img/harness/tradeoff.png)

> A harness buys capability with **tokens**. Parameters buy it with **memory**.
> Only one of those has to fit on the card at once.

The harness recovers **71%** of a 4.7× scale-up for **5.8× the output tokens**
and **a quarter of the VRAM**. Which side of that you want depends on whether
your constraint is a card or a clock.

Both models were run on the *same* 24 GB card on purpose: if the big model
wins, it must not be because it got hardware the small one could not have had.

---

## The falsifier failed, and it stays failed

```
  lift over floor           +0.083
  clause 1 (>= 10 points)    False   <-- FAILS
  clause 2 (verification >= half)  True
  VERDICT: FAILS
```

The lift was 8.3 points against a bar of 10. The paired test says the effect is
real beyond doubt, and clause 2 — the one expected to fire — passed
comfortably. But a pre-registered criterion is only worth something if it binds
when inconvenient, so **the verdict stands as FAILS**.

What that teaches is about the instrument. A threshold on a difference of rates
ignores pairing, and 220 of 240 tasks here were uninformative. The paired test
was added *after* the small runs showed the verdict flipping; a future version
should pre-register that instead. The threshold is left in place so the record
shows what was promised and what happened.

### A verdict decided by floating point

One earlier run printed FAILS when it should have read HOLDS. Arm A solved
24/60 and arm B 30/60 — a lift of **exactly 10 points**, which clause 1
requires. In binary, `0.5 − 0.4 == 0.09999999999999998`.

Nothing about the experiment was wrong; the comparison was, and it failed the
quiet way — a tidy table with a flipped conclusion. The log with the wrong
verdict is kept in the repository, because its measurements were always sound.

---

## Two things that shipped broken

**The difficulty knob was inert.** First measurement, greedy, 20 tasks a level:

```
  Qwen3-1.7B    65%  65%  55%  55%      flat
  Qwen3-0.6B    45%  25%  40%  55%      NON-MONOTONIC
```

Level 4 was the *easiest* for the smaller model. A longer chain of filters is
not harder — each stage becomes one more line of code, so length adds typing
rather than thinking. The test covering it asserted only that the prompt got
longer, which a completely dead knob passes.

**The RunPod harness dropped every lab's arguments.** The pod builder never
read the `args` field that 21 examples set, so every pod ran the bare script
with default settings. Caught only because this lab was registered for 240
tasks and a pod returned 60 — byte-identical to an earlier run, which is the
sole reason it was not published as the 240-task result.

---

## Running it

```bash
cd 03_llms/15_agent_harness
uv sync

uv run run_experiment.py --plan          # no GPU: capacity and design
uv run calibrate.py --model Qwen/Qwen3-1.7B --tasks 48 --difficulties 3,4
uv run run_experiment.py --max-tasks 240 --n-samples 8 --difficulty 3
```

The whole four-arm design is exercised on CPU with stub models and no torch:

```bash
uv run tests/test_agent_harness.py
```

Tasks are **generated, not downloaded** — HumanEval and MBPP sit in every
model's training data, and the contamination is not uniform across model sizes,
which would confound the very axis under study.

---

## References

- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code.*
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems.*
- Wang, X. et al. (2022). *Self-Consistency Improves Chain of Thought
  Reasoning.*
- Brown, B. et al. (2024). *Large Language Monkeys: Scaling Inference Compute
  with Repeated Sampling.*
- Stroebl, B. et al. (2024). *Inference Scaling Flaws.*
