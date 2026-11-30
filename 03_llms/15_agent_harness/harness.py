"""
The four arms. No model in here -- they take a `generate` callable.

That separation is what lets the whole experimental design be tested on a
CPU with a stub model, BEFORE renting anything. The arms are where the
reasoning lives; the model is a parameter.

    A  single        small model, one sample                  the floor
    B  best_of_n     small model, N samples, ORACLE picks     the harness
    C  random_of_n   small model, N samples, RANDOM picks     the control
    D  single        large model, one sample                  parameters

ARM C IS THE EXPERIMENT
-----------------------
B and C are identical in every respect that costs money: same model, same
N, same sampling temperature, same tokens burned. They differ only in
whether the choice among candidates uses the verifier's signal.

Without C, "best-of-N beat single-shot" is not evidence that verification
helps. Drawing N samples and keeping one raises the score all by itself
whenever ANY sample would have passed -- that is a property of sampling,
not of the harness. C measures exactly that confound, so B - C is the part
attributable to verification and B - A is not.

This is the same shape as 07_terrain_vlm's blind arm: identical pipeline,
information removed, and the comparison only becomes readable because the
control exists.

A NOTE ON WHAT "ORACLE" MEANS FOR ARM B
---------------------------------------
B's selector runs the real tests, so it never picks a wrong candidate when
a right one exists. That is an upper bound on any selector, not a model of
a deployed system. It makes a NEGATIVE result strong: if a perfect chooser
cannot reach arm D, a learned or LLM-judge chooser cannot either.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from verifier import extract_code, verify


@dataclass
class ArmResult:
    """What one arm did on one task set. Costs are recorded, not inferred."""

    arm: str
    solved: int = 0
    total: int = 0
    samples_drawn: int = 0
    output_tokens: int = 0
    verifier_calls: int = 0
    per_task: list[dict] = field(default_factory=list)

    @property
    def solve_rate(self) -> float:
        return self.solved / self.total if self.total else 0.0

    def row(self) -> dict:
        return {
            "arm": self.arm,
            "solve_rate": self.solve_rate,
            "solved": self.solved,
            "total": self.total,
            "samples_drawn": self.samples_drawn,
            "output_tokens": self.output_tokens,
            "verifier_calls": self.verifier_calls,
        }


Generate = Callable[[str, int], list[tuple[str, int]]]
"""(prompt, n) -> [(text, output_token_count)] -- n independent samples."""


def run_single(tasks, generate: Generate, arm: str = "A") -> ArmResult:
    """One sample per task. The floor, and arm D with a bigger model."""
    res = ArmResult(arm=arm)
    for task in tasks:
        (text, ntok), = generate(task.prompt, 1)
        ok, why = verify(extract_code(text), task.tests)
        res.total += 1
        res.solved += int(ok)
        res.samples_drawn += 1
        res.output_tokens += ntok
        res.verifier_calls += 1          # scoring, not selection
        res.per_task.append({"task_id": task.task_id, "ok": ok, "why": why})
    return res


def run_best_of_n(tasks, generate: Generate, n: int, arm: str = "B") -> ArmResult:
    """
    N samples, the verifier picks. Stops at the first passing candidate.

    Early exit is honest rather than generous: a real harness would also
    stop once a candidate passes its tests, and stopping makes B's token
    cost LOWER than C's, which biases against the claim this lab is
    testing. Reporting a cheaper B is the conservative direction.
    """
    res = ArmResult(arm=arm)
    for task in tasks:
        samples = generate(task.prompt, n)
        ok, why = False, "all candidates failed"
        for text, ntok in samples:
            res.samples_drawn += 1
            res.output_tokens += ntok
            res.verifier_calls += 1
            ok, why = verify(extract_code(text), task.tests)
            if ok:
                break
        res.total += 1
        res.solved += int(ok)
        res.per_task.append({"task_id": task.task_id, "ok": ok, "why": why})
    return res


def run_random_of_n(tasks, generate: Generate, n: int, seed: int = 0,
                    arm: str = "C") -> ArmResult:
    """
    THE CONTROL. N samples, one chosen at RANDOM, then scored.

    Identical cost structure to B and no verification signal. The candidate
    is picked before it is scored, so the score measures the model's
    unaided hit rate under N draws -- which is precisely the part of B that
    sampling, not verification, is responsible for.
    """
    rng = random.Random(seed)
    res = ArmResult(arm=arm)
    for task in tasks:
        samples = generate(task.prompt, n)
        for _, ntok in samples:
            res.samples_drawn += 1
            res.output_tokens += ntok
        text, _ = samples[rng.randrange(len(samples))]
        ok, why = verify(extract_code(text), task.tests)
        res.total += 1
        res.solved += int(ok)
        res.verifier_calls += 1          # scoring only; selection was blind
        res.per_task.append({"task_id": task.task_id, "ok": ok, "why": why})
    return res


def falsifier(a: ArmResult, b: ArmResult, c: ArmResult) -> dict:
    """
    The claim, written down so it can lose.

    HOLDS only if the harness beats the floor by a real margin AND at least
    half of that margin survives the control. The second clause is the one
    expected to fire: sampling alone lifts a score, and a harness that only
    reproduces that lift has verified nothing.
    """
    lift = b.solve_rate - a.solve_rate
    from_sampling = c.solve_rate - a.solve_rate
    from_verifying = b.solve_rate - c.solve_rate

    beats_floor = lift >= 0.10
    verifier_earns_half = from_verifying >= 0.5 * lift if lift > 0 else False

    return {
        "lift_over_floor": lift,
        "attributable_to_sampling": from_sampling,
        "attributable_to_verification": from_verifying,
        "clause_1_lift_at_least_10pts": beats_floor,
        "clause_2_verification_at_least_half": verifier_earns_half,
        "verdict": "HOLDS" if (beats_floor and verifier_earns_half) else "FAILS",
    }
