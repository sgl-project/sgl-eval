"""``--seed`` with ``--n-repeats``: each repeat must draw its own sample.

NS's ``num_random_seeds`` runs repeat i with seed ``starting_seed + i``. A
seeded server returns the same text for the same prompt and seed, so one shared
seed would score one sample n_repeats times.
"""

from __future__ import annotations

import pytest

from sgl_eval.evals._prompts import vendored_prompt
from sgl_eval.evals._ruler2 import _make_sample_fn as _ruler2_sample_fn
from sgl_eval.registry import get, list_evals
from sgl_eval.types import Example, GenConfig, Sample

# ruler2 generates its own data, so its sample function is checked directly below.
_RUN_BENCHMARKS = sorted(s.name for s in list_evals() if s.name != "ruler2")


def _seed_echo(messages, gen):
    """A sampler whose sample records the seed its request carried."""
    return Sample(text="\\boxed{A}", completion_tokens=1, finish_reason="stop", raw=gen.seed)


def _two_questions(_num_examples):
    return [
        Example(
            id=f"q{i}", inputs={"problem": f"Q{i}?"}, target="A", meta={"options": "A. x\nB. y"}
        )
        for i in range(2)
    ]


def _seeds_by_repeat(benchmark, gen, n_repeats=4):
    """(example id, repeat index) -> the seed that repeat sent."""
    sent = {}

    def record(ex, rep, sample, _score, _extracted):
        sent[(ex.id, rep)] = sample.raw

    get(benchmark).run(
        sampler=_seed_echo,
        gen=gen,
        n_repeats=n_repeats,
        num_examples=2,
        num_threads=4,
        predictions_writer=record,
        load_examples=_two_questions,
    )
    return sent


@pytest.mark.parametrize("benchmark", _RUN_BENCHMARKS)
def test_repeat_i_sends_seed_plus_i(benchmark):
    gen = GenConfig(temperature=0.7, seed=10)
    sent = _seeds_by_repeat(benchmark, gen)
    assert sent == {(f"q{q}", rep): 10 + rep for q in range(2) for rep in range(4)}
    assert gen.seed == 10


@pytest.mark.parametrize("benchmark", ["gsm8k", "mmlu"])
def test_unseeded_and_single_repeat_runs_send_what_they_did(benchmark):
    unseeded = _seeds_by_repeat(benchmark, GenConfig(temperature=0.7))
    assert set(unseeded.values()) == {None}
    single = _seeds_by_repeat(benchmark, GenConfig(temperature=0.7, seed=0), n_repeats=1)
    assert single == {("q0", 0): 0, ("q1", 0): 0}


def test_ruler2_repeat_i_sends_seed_plus_i():
    sample_fn = _ruler2_sample_fn(_seed_echo, GenConfig(seed=3), vendored_prompt("default"))
    ex = Example(id="r0", inputs={"question": "Q?"}, target=["A"])
    assert [sample_fn(ex, rep).raw for rep in range(4)] == [3, 4, 5, 6]
