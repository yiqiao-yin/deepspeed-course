"""
Verifiable programming tasks, generated rather than downloaded.

WHY NOT HumanEval OR MBPP
-------------------------
Both are in essentially every model's training data. A harness evaluated on
them measures recall as much as reasoning, and -- worse for this lab -- the
contamination is not uniform across model sizes, so the very axis under
study (small vs large) is confounded by how much each memorised. There is
no way to subtract that out after the fact.

So the tasks are BUILT. Each one composes a short chain of elementary
operations over a list of integers, with the operations, thresholds and
constants drawn at random. The resulting specification has never existed
before, and its reference implementation is constructed alongside it, so
the ground truth is exact by construction rather than by trust.

The trade is real and worth stating: these are narrower than a human-written
benchmark, and a model that is good at them is not thereby good at
programming. What they ARE is uncontaminated, difficulty-tunable, and
verifiable without a judge -- which is what an experiment about harnesses
needs, because a noisy scorer would be indistinguishable from a noisy
harness.

CALIBRATION IS THE WHOLE GAME
-----------------------------
A task set every arm solves measures nothing; so does one no arm solves. The
generator therefore exposes `difficulty`, and `calibrate.py` reports the
solve rate per model size so the published set sits in the band where arms
can actually separate. See CLAUDE.md on synthetic data carrying a signal.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


# Elementary pieces. Each carries the English it contributes to the spec and
# the Python it contributes to the reference, so prose and ground truth are
# generated from ONE source and cannot drift apart.
FILTERS = [
    ("that are even", "x % 2 == 0"),
    ("that are odd", "x % 2 == 1"),
    ("greater than {k}", "x > {k}"),
    ("less than {k}", "x < {k}"),
    ("divisible by {k}", "x % {k} == 0"),
    ("not divisible by {k}", "x % {k} != 0"),
]

MAPS = [
    ("double each", "x * 2"),
    ("square each", "x ** 2"),
    ("add {k} to each", "x + {k}"),
    ("negate each", "-x"),
    ("take the absolute value of each", "abs(x)"),
]

REDUCERS = [
    ("the sum", "sum({seq})", 0),
    ("the product", "__prod({seq})", 1),
    ("the largest", "(max({seq}) if {seq} else 0)", 0),
    ("the smallest", "(min({seq}) if {seq} else 0)", 0),
    ("how many", "len({seq})", 0),
]

# Operations that need more than transcription.
#
# THE FIRST VERSION OF THIS GENERATOR HAD NO SUCH POOL, and `difficulty`
# did nothing. Measured on the shipped models, greedy, 20 tasks a level:
#
#     Qwen3-1.7B    65%  65%  55%  55%      flat
#     Qwen3-0.6B    45%  25%  40%  55%      NON-MONOTONIC
#
# Level 4 scored highest for the smaller model. The knob was inert, and
# the test that "covered" it only asserted the prompt string got longer --
# a proxy that an entirely dead knob passes. A longer chain of filters and
# maps is not harder, because each stage translates one-for-one into
# another comprehension; length adds typing, not thinking.
#
# These are different in kind: they need POSITION, ORDER, or STATE, none of
# which survive being read as an independent clause. Everything here stays
# exactly verifiable -- the reference is still generated beside the prose.
HARD_STAGES = [
    ("keep only the numbers at even positions (0-based)",
     "[x for i, x in enumerate({seq}) if i % 2 == 0]"),
    ("keep each number that is strictly larger than the one before it "
     "(the first number never qualifies)",
     "[x for i, x in enumerate({seq}) if i > 0 and x > {seq}[i - 1]]"),
    ("keep numbers from the start only while the running total stays "
     "below {k}, stopping at the first number that would reach or pass it",
     "__take_while_under({seq}, {k})"),
    ("remove duplicates, keeping the first occurrence of each value "
     "and preserving order",
     "__dedupe({seq})"),
    ("keep only the {k} largest numbers, in their original order",
     "__top_k({seq}, {k})"),
    ("reverse the order of the numbers",
     "list(reversed({seq}))"),
]

HELPERS = '''
def __prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out

def __take_while_under(xs, k):
    out, total = [], 0
    for x in xs:
        if total + x >= k:
            break
        total += x
        out.append(x)
    return out

def __dedupe(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def __top_k(xs, k):
    if not xs:
        return []
    keep = sorted(range(len(xs)), key=lambda i: xs[i], reverse=True)[:k]
    return [xs[i] for i in sorted(keep)]
'''


@dataclass
class Task:
    """One generated problem: a prompt, a reference, and its tests."""

    task_id: str
    prompt: str
    reference_src: str
    tests: list[tuple[list[int], int]] = field(default_factory=list)

    def expected(self) -> list[int]:
        return [out for _, out in self.tests]


def _prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def generate_task(rng: random.Random, difficulty: int = 2) -> Task:
    """
    One task. `difficulty` is the number of filter/map stages composed.

    difficulty 1 is a single filter and a reduce -- almost every model gets
    these. By 4 the chain is long enough that a small model reliably drops a
    clause, which is exactly the regime where a harness can pay for itself.
    """
    english, pipeline = [], "xs"

    # From level 3 on, every stage after the second is drawn from the hard
    # pool. That is what makes the knob bite: the easy stages add clauses,
    # the hard ones add reasoning.
    for stage in range(difficulty):
        hard = difficulty >= 3 and stage >= 2

        if hard:
            text, code = rng.choice(HARD_STAGES)
            k = rng.choice([2, 3, 20, 30])
            english.append(text.format(k=k))
            pipeline = code.format(seq=pipeline, k=k)
        elif rng.random() < 0.6:
            text, code = rng.choice(FILTERS)
            k = rng.choice([2, 3, 4, 5, 7, 10])
            text, code = text.format(k=k), code.format(k=k)
            english.append(f"keep only the numbers {text}")
            pipeline = f"[x for x in {pipeline} if {code}]"
        else:
            text, code = rng.choice(MAPS)
            k = rng.choice([1, 2, 3, 5, 10])
            text, code = text.format(k=k), code.format(k=k)
            english.append(text)
            pipeline = f"[{code} for x in {pipeline}]"

    red_text, red_code, _ = rng.choice(REDUCERS)
    english.append(f"then return {red_text} of what remains")
    body = red_code.format(seq=pipeline)

    steps = "; ".join(english)
    prompt = (
        "Write a Python function with this exact signature:\n\n"
        "    def solve(xs: list[int]) -> int:\n\n"
        f"Behaviour: given a list of integers `xs`, {steps}.\n"
        "If no numbers remain, the sum is 0, the product is 1, and the "
        "largest and smallest are 0.\n\n"
        "Return ONLY the function definition in a single ```python code "
        "block. No explanation."
    )

    # Helpers are prepended whole rather than per-task: the reference must
    # be runnable in isolation, since the verifier executes it in a fresh
    # process with no shared scope.
    reference_src = HELPERS + f"\ndef solve(xs):\n    return {body}\n"

    # Inputs are drawn to exercise the clauses rather than to look tidy:
    # empty lists, negatives and duplicates are where a dropped clause shows.
    tests = []
    for _ in range(8):
        n = rng.choice([0, 1, 3, 5, 8])
        xs = [rng.randint(-20, 30) for _ in range(n)]
        scope: dict = {}
        exec(reference_src, scope)          # our own generated source, not a model's
        tests.append((xs, scope["solve"](xs)))

    return Task(
        task_id=f"d{difficulty}-{rng.getrandbits(32):08x}",
        prompt=prompt,
        reference_src=reference_src,
        tests=tests,
    )


def generate_set(n: int, seed: int = 0, difficulty: int = 2) -> list[Task]:
    """A reproducible task set. The seed is published with every result."""
    rng = random.Random(seed)
    return [generate_task(rng, difficulty) for _ in range(n)]
