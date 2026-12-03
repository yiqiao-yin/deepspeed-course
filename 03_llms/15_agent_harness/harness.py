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
    # Scored but NOT used for selection -- see run_random_of_n. Kept apart
    # so the cost table reports what the arm actually spent to choose.
    diagnostic_verifier_calls: int = 0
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
            "diagnostic_verifier_calls": self.diagnostic_verifier_calls,
            "pass_count_histogram": self.pass_count_histogram(),
        }

    def pass_count_histogram(self) -> dict:
        """
        How many of the N drawn samples passed, per task.

        The shape is the evidence. Independent draws at rate p give a
        Binomial(N, p) spread centred near N*p; a model that repeats its
        mistake gives a U -- mostly 0, sometimes all N, little between.
        """
        hist: dict[int, int] = {}
        for row in self.per_task:
            if "n_passing" in row:
                hist[row["n_passing"]] = hist.get(row["n_passing"], 0) + 1
        return dict(sorted(hist.items()))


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

        # SELECTION IS BLIND and happens first, before anything is scored.
        pick = rng.randrange(len(samples))
        text, _ = samples[pick]
        ok, why = verify(extract_code(text), task.tests)

        # DIAGNOSTIC, not selection: score the other candidates too, purely
        # to count how many of the N would have passed.
        #
        # This exists because the first run produced a number that could
        # not be explained. Arm C measured a 40% per-sample rate, which
        # under INDEPENDENT draws makes best-of-8 worth 1 - 0.6^8 = 98%.
        # Arm B, whose oracle cannot miss a passing candidate, scored 47%.
        # The only way both are true is that the samples are correlated --
        # the model repeats its mistake. `n_passing` measures that directly
        # instead of leaving it as arithmetic: independent draws give a
        # Binomial(N, p) spread, correlated ones pile up at 0 and N.
        #
        # It cannot bias the arm: the pick was already made, and the extra
        # verifier calls are counted separately so the cost table stays
        # honest about what selection actually used.
        n_passing = sum(
            1 for text_i, _ in samples
            if verify(extract_code(text_i), task.tests)[0])
        res.diagnostic_verifier_calls += len(samples)

        res.total += 1
        res.solved += int(ok)
        res.verifier_calls += 1          # scoring only; selection was blind
        res.per_task.append({"task_id": task.task_id, "ok": ok, "why": why,
                             "n_passing": n_passing, "n_drawn": len(samples)})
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

    # EPS, because the first real run printed the wrong verdict.
    #
    # Arm A solved 24/60 and arm B 30/60 -- a lift of exactly 10 points,
    # which clause 1 requires. In binary floating point 0.5 - 0.4 is
    # 0.09999999999999998, so `lift >= 0.10` was False and the run
    # published FAILS when both clauses in fact passed.
    #
    # Nothing about the experiment was wrong; the comparison was. A
    # threshold applied to a difference of ratios sits on a representable
    # boundary at exactly the values a 60-task set produces, and the
    # failure is silent -- it prints a clean table with a flipped
    # conclusion. Solve rates are rationals with small denominators, so a
    # nanoscale tolerance cannot mask a real difference while it does
    # remove the artefact.
    EPS = 1e-9
    beats_floor = lift >= 0.10 - EPS
    verifier_earns_half = (from_verifying >= 0.5 * lift - EPS) if lift > EPS else False

    return {
        "lift_over_floor": lift,
        "attributable_to_sampling": from_sampling,
        "attributable_to_verification": from_verifying,
        "clause_1_lift_at_least_10pts": beats_floor,
        "clause_2_verification_at_least_half": verifier_earns_half,
        "verdict": "HOLDS" if (beats_floor and verifier_earns_half) else "FAILS",
    }


def mcnemar(a: ArmResult, b: ArmResult) -> dict:
    """
    Paired comparison of two arms run on the SAME tasks.

    Comparing two solve rates as if they were independent samples throws
    away the pairing and badly underpowers the test: most tasks are solved
    by both arms or by neither, and those carry no information about which
    is better. What matters is the DISCORDANT pairs -- tasks one arm got
    and the other missed.

    This lab needed it because at 60 tasks the headline moved 45.0%, 46.7%
    and 50.0% across three runs and the pre-registered verdict flipped with
    it. An unpaired reading of those numbers says "inconclusive"; the
    paired one says exactly how many tasks actually changed hands.

    Returns the 2x2 counts and an exact two-sided binomial p-value over the
    discordant cells (no chi-square approximation -- the counts here are
    small enough that it would be the wrong tool).
    """
    from math import comb

    by_id_a = {row["task_id"]: row["ok"] for row in a.per_task}
    by_id_b = {row["task_id"]: row["ok"] for row in b.per_task}
    shared = [t for t in by_id_a if t in by_id_b]

    both = sum(1 for t in shared if by_id_a[t] and by_id_b[t])
    neither = sum(1 for t in shared if not by_id_a[t] and not by_id_b[t])
    only_a = sum(1 for t in shared if by_id_a[t] and not by_id_b[t])
    only_b = sum(1 for t in shared if by_id_b[t] and not by_id_a[t])

    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
        p = min(1.0, 2 * tail)

    return {"both": both, "neither": neither,
            f"only_{a.arm}": only_a, f"only_{b.arm}": only_b,
            "discordant": n, "p_value": p,
            "informative_tasks": n, "uninformative_tasks": both + neither}
