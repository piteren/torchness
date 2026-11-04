import math

import numpy as np
import pytest
import torch

from torchness.layers import LayDense
from torchness.scaled import ScaledLR, abc_profile


def test_base():
    lay = LayDense(2, 2)
    optimizer = torch.optim.AdamW(params=lay.parameters(), lr=1e-4)
    scaler = ScaledLR(optimizer=optimizer)
    lr = scaler.get_lr()[0]
    print(lr)
    optimizer.step()
    scaler.step()
    lr = scaler.get_lr()[0]
    print(lr)


def test_anneal_base():
    """Former scaled.py __main__ demo: exponential annealing for several anneal_base values."""
    rng = 100_000
    warmup_end = 1000
    anneal_start = 10_000
    lr0 = 1e-4
    for ab in [0.999, 0.9999, 0.99999]:
        lay = LayDense(2, 2)
        optimizer = torch.optim.AdamW(params=lay.parameters(), lr=lr0)
        scaler = ScaledLR(
            optimizer=optimizer,
            warmup_end=warmup_end,
            anneal_start=anneal_start,
            anneal_base=ab,
        )
        lrs = []
        for _ in range(rng):
            lrs.append(scaler.get_lr()[0])
            scaler.step()
        lrs = np.asarray(lrs)

        # warm-up rising, flat until anneal_start, then decaying
        assert np.all(np.diff(lrs[:warmup_end - 1]) > 0)
        assert np.allclose(lrs[warmup_end:anneal_start - 1], lr0)
        assert np.all(np.diff(lrs[anneal_start + 1:]) < 0)

        # final value follows lr0 * ab ** (steps since anneal_start)
        last_step = scaler._step - 1  # step at which lrs[-1] was computed
        expected = lr0 * ab ** (last_step - anneal_start)
        assert lrs[-1] == pytest.approx(expected, rel=1e-6)
        print(f"anneal_base: {ab} final lr: {lrs[-1]}")


KW = dict(
    a_value_start=0.0, a_value_end=1.0, b_value_end=0.8, c_value_end=0.1,
    a_step_start=10, a_step_end=20, b_step_end=60, c_step_end=100,
)


def val(step, **over):
    return float(abc_profile(step, **{**KW, **over}))


def test_boundaries_and_outside():
    assert val(0) == pytest.approx(0.0)
    assert val(10) == pytest.approx(0.0)
    assert val(20) == pytest.approx(1.0)
    assert val(60) == pytest.approx(0.8)
    assert val(100) == pytest.approx(0.1)
    assert val(1000) == pytest.approx(0.1)


def test_stage_shapes():
    # A cosine: r=0.5 -> midpoint, r=0.25 -> 0.5*(1-cos(pi/4))
    assert val(15) == pytest.approx(0.5)
    assert val(12.5) == pytest.approx(0.5 * (1 - math.cos(math.pi / 4)))
    # B linear: r=0.25 -> 1.0 - 0.25*0.2
    assert val(30) == pytest.approx(0.95)
    # C cosine midpoint
    assert val(80) == pytest.approx(0.45)
    # flags switch shapes
    assert val(12.5, a_cosine=False) == pytest.approx(0.25)
    assert val(30, b_cosine=True) == pytest.approx(1.0 - 0.2 * 0.5 * (1 - math.cos(math.pi / 4)))


def test_vectorised_monotone_continuous():
    steps = torch.arange(0, 120, 0.5)
    v = abc_profile(steps, **KW)
    assert v.shape == steps.shape
    d = v[1:] - v[:-1]
    assert torch.all(d[steps[:-1] < 20] >= -1e-12)  # A rising
    assert torch.all(d[steps[:-1] >= 20] <= 1e-12)  # B, C falling
    # continuity at stage boundaries
    eps = 1e-6
    for s in (10, 20, 60, 100):
        assert val(s - eps) == pytest.approx(val(s + eps), abs=1e-4)


def test_zero_length_stages():
    kw = dict(a_step_start=10, a_step_end=10, b_step_end=10, c_step_end=50)
    assert val(9, **kw) == pytest.approx(0.0)
    assert val(10, **kw) == pytest.approx(0.8)  # A and B collapsed -> starts C at b_value_end
    assert val(50, **kw) == pytest.approx(0.1)

