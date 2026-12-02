#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""
03_llms/15_agent_harness -- the experimental design, tested without a model.

CPU only, no GPU, no downloads, no torch. The arms take a `generate`
callable, so the entire design can be exercised with stubs whose behaviour
is known exactly -- and it is tested BEFORE any GPU is rented, because an
experiment whose design is wrong produces confident numbers either way.

WHAT IS ACTUALLY AT RISK HERE
-----------------------------
Not the code. The DESIGN. The failure this lab exists to avoid is
concluding "the harness works" when best-of-N merely drew more samples, and
that failure looks identical to success in every metric except the control.

So the central check is adversarial: build a world where verification
contributes almost nothing and confirm the falsifier says FAILS, then build
one where it contributes everything and confirm it says HOLDS. A falsifier
that cannot return FAILS is decoration -- the exact defect CLAUDE.md
records four times under "watch a checker fail before trusting it".
"""

from __future__ import annotations

import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _srcload import REPO_ROOT, Results  # noqa: E402

LAB = REPO_ROOT / "03_llms" / "15_agent_harness"
sys.path.insert(0, str(LAB))

from harness import (  # noqa: E402
    falsifier, run_best_of_n, run_random_of_n, run_single,
)
from tasks import generate_set  # noqa: E402
from verifier import extract_code, verify  # noqa: E402

GOOD = "```python\n{src}\n```"
BAD = "```python\ndef solve(xs):\n    return 424242\n```"


def stub(tasks, p_greedy: float, p_sampled: float, seed: int = 0):
    """
    A model whose correctness probability we choose.

    Greedy and sampled rates are separate on purpose: in a real run arm A
    decodes greedily while B and C sample at temperature, so the two are
    genuinely different distributions. Collapsing them would hide the very
    confound arm C exists to expose.
    """
    by_prompt = {t.prompt: t for t in tasks}
    rng = random.Random(seed)

    def generate(prompt: str, n: int):
        task = by_prompt[prompt]
        p = p_greedy if n == 1 else p_sampled
        out = []
        for _ in range(n):
            ok = rng.random() < p
            text = GOOD.format(src=task.reference_src) if ok else BAD
            out.append((text, 120))
        return out

    return generate


def main() -> int:
    r = Results("03_llms/15_agent_harness")

    # ---- 1. generated tasks are self-consistent -------------------------
    # The reference is constructed alongside the prompt, so if it fails its
    # own tests the generator contradicts itself and every arm is scored
    # against nonsense.
    tasks = generate_set(12, seed=7, difficulty=2)
    bad = [t.task_id for t in tasks if not verify(t.reference_src, t.tests)[0]]
    r.check(not bad, f"every generated reference passes its own tests ({len(tasks)})",
            f"self-contradictory: {bad}")

    ids = {t.task_id for t in tasks}
    r.check(len(ids) == len(tasks), "task ids are unique")
    r.check(generate_set(5, seed=3)[0].prompt == generate_set(5, seed=3)[0].prompt,
            "the same seed regenerates the same task set (results are reproducible)")
    r.check(generate_set(5, seed=3)[0].prompt != generate_set(5, seed=4)[0].prompt,
            "a different seed gives different tasks")

    # Difficulty must change the KIND of work, not just the amount.
    #
    # The first version of this check asserted only that the prompt string
    # got longer -- and passed while the knob was completely inert. Measured
    # on the shipped models, greedy, 20 tasks a level, the solve rate went
    # 65/65/55/55 for Qwen3-1.7B and 45/25/40/55 for Qwen3-0.6B: flat for
    # one and NON-MONOTONIC for the other, with level 4 the easiest. A
    # longer chain of filters is not harder, because each stage becomes one
    # more comprehension; length is typing, not thinking.
    #
    # So the check now asks whether hard stages -- the ones needing
    # position, order or state -- actually appear, which is the thing that
    # changed the measurement.
    easy = generate_set(14, seed=1, difficulty=2)
    hard = generate_set(14, seed=1, difficulty=4)

    HARD_KEYS = ("enumerate(", "__take_while_under", "__dedupe",
                 "__top_k", "reversed(")

    def solve_body(task) -> str:
        """
        Only the solve() line. The helper block is prepended to EVERY
        reference, so scanning the whole source matches the helper
        DEFINITIONS and reports hard stages in every task -- which is how
        the first version of this check failed on correct input.
        """
        return task.reference_src.split("def solve(xs):", 1)[1]

    def uses_hard_stage(task) -> bool:
        return any(k in solve_body(task) for k in HARD_KEYS)

    r.check(not any(uses_hard_stage(t) for t in easy),
            "difficulty 2 draws only transcription-level stages")
    r.check(all(uses_hard_stage(t) for t in hard),
            "difficulty 4 draws stages needing position, order or state",
            "If this passes while solve rates stay flat, the knob is inert "
            "again and calibration is meaningless.")

    # And the hard pool must be reachable in full, or a level silently
    # tests a subset of what it claims.
    seen = set()
    for t in generate_set(120, seed=11, difficulty=4):
        for key in HARD_KEYS:
            if key in solve_body(t):
                seen.add(key)
    r.check(len(seen) >= 4,
            f"the hard pool is actually sampled ({len(seen)}/5 kinds seen)")

    # ---- 2. the verifier is strict -------------------------------------
    t0 = tasks[0]
    r.check(verify(t0.reference_src, t0.tests)[0], "verifier accepts a correct solution")
    r.check(not verify("def solve(xs):\n    return 424242\n", t0.tests)[0],
            "verifier rejects a wrong constant")
    r.check(not verify("def solve(xs):\n    while True: pass\n", t0.tests)[0],
            "verifier survives an infinite loop (subprocess timeout)")
    r.check(not verify("def solve(xs):\n    return 1/0\n", t0.tests)[0],
            "verifier survives a crashing candidate")
    r.check(not verify("", t0.tests)[0], "verifier rejects empty output")
    r.check(not verify("def other(xs):\n    return 0\n", t0.tests)[0],
            "verifier rejects code with no solve()")
    r.check(extract_code("no code here") == "",
            "extractor returns nothing rather than inventing a candidate")

    # ---- 3. the arms cost what they claim -------------------------------
    gen = stub(tasks, p_greedy=0.3, p_sampled=0.3, seed=1)
    a = run_single(tasks, gen, "A")
    b = run_best_of_n(tasks, gen, n=4, arm="B")
    c = run_random_of_n(tasks, gen, n=4, seed=1, arm="C")

    r.check(a.samples_drawn == len(tasks),
            f"arm A draws one sample per task ({a.samples_drawn})")
    r.check(c.samples_drawn == 4 * len(tasks),
            f"arm C draws N per task ({c.samples_drawn})")
    r.check(b.samples_drawn <= c.samples_drawn,
            f"arm B is never costlier than its control "
            f"({b.samples_drawn} <= {c.samples_drawn}) -- early exit is "
            "conservative, biasing against the claim")
    r.check(b.solve_rate >= c.solve_rate,
            f"an oracle chooser is never worse than a random one "
            f"({b.solve_rate:.2f} >= {c.solve_rate:.2f})")

    # ---- 4. THE ADVERSARIAL CHECK ---------------------------------------
    # World 1: sampling at temperature is no better per-draw than greedy, so
    # everything best-of-N gains comes from the verifier. Must HOLD.
    g1 = stub(tasks, p_greedy=0.25, p_sampled=0.25, seed=2)
    v1 = falsifier(run_single(tasks, g1, "A"),
                   run_best_of_n(tasks, g1, 6, "B"),
                   run_random_of_n(tasks, g1, 6, 2, "C"))
    r.check(v1["verdict"] == "HOLDS",
            f"verification-driven world -> HOLDS "
            f"(lift {v1['lift_over_floor']:+.2f}, of which "
            f"{v1['attributable_to_verification']:+.2f} is verification)")

    # World 2: sampling alone is dramatically better than greedy, so
    # best-of-N looks superb while the verifier adds little. The arms, the
    # code and the token counts are identical to world 1. Must FAIL.
    g2 = stub(tasks, p_greedy=0.05, p_sampled=0.80, seed=3)
    v2 = falsifier(run_single(tasks, g2, "A"),
                   run_best_of_n(tasks, g2, 6, "B"),
                   run_random_of_n(tasks, g2, 6, 3, "C"))
    r.check(v2["verdict"] == "FAILS",
            f"sampling-driven world -> FAILS "
            f"(lift {v2['lift_over_floor']:+.2f}, but only "
            f"{v2['attributable_to_verification']:+.2f} is verification)",
            "If this says HOLDS, the control is decorative and the lab "
            "cannot tell verification from sampling.")

    # And the headline number alone cannot distinguish the two worlds --
    # which is the entire argument for carrying arm C.
    r.check(v1["lift_over_floor"] > 0 and v2["lift_over_floor"] > 0,
            f"both worlds show a positive lift ({v1['lift_over_floor']:+.2f} "
            f"and {v2['lift_over_floor']:+.2f}), so lift alone proves nothing")

    # ---- 4b. the float boundary that flipped a published verdict --------
    # The first real run had A = 24/60 and B = 30/60: a lift of EXACTLY 10
    # points, which clause 1 requires. In binary floating point
    # 0.5 - 0.4 == 0.09999999999999998, so the run printed FAILS while both
    # clauses passed. The experiment was fine; the comparison was not, and
    # it failed silently with a tidy table.
    class _Fake:
        def __init__(self, solved, total):
            self.solved, self.total = solved, total

        @property
        def solve_rate(self):
            return self.solved / self.total

    boundary = falsifier(_Fake(24, 60), _Fake(30, 60), _Fake(26, 60))
    r.check(boundary["clause_1_lift_at_least_10pts"],
            "a lift of exactly 10 points satisfies the >= 10 clause "
            "(0.5 - 0.4 is 0.09999999999999998 in binary)",
            "A threshold on a difference of ratios must tolerate "
            "representation, or the verdict is decided by float layout.")
    r.check(boundary["verdict"] == "HOLDS",
            "the exactly-10-point case reads HOLDS, as the numbers say")

    # The tolerance must not swallow a real shortfall.
    short = falsifier(_Fake(24, 60), _Fake(29, 60), _Fake(26, 60))
    r.check(not short["clause_1_lift_at_least_10pts"],
            f"a genuine 8.3-point lift still FAILS clause 1 "
            f"({short['lift_over_floor']:+.3f})",
            "If this passes, the epsilon is masking real differences.")

    # ---- 5. a degenerate harness must not pass --------------------------
    # N=1 best-of-N is single-shot wearing a harness's name.
    g3 = stub(tasks, p_greedy=0.3, p_sampled=0.3, seed=4)
    v3 = falsifier(run_single(tasks, g3, "A"),
                   run_best_of_n(tasks, g3, 1, "B"),
                   run_random_of_n(tasks, g3, 1, 4, "C"))
    r.check(v3["verdict"] == "FAILS",
            "a best-of-1 'harness' -> FAILS (it is single-shot renamed)")

    return r.finish()


if __name__ == "__main__":
    raise SystemExit(main())
