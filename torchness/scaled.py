import logging
import numpy as np
from pypaq.lipytools.printout import nice_scin
import torch

logger = logging.getLogger(__name__)


class ScaledLR(torch.optim.lr_scheduler.LRScheduler):
    """ Applies warm-up and annealing for LR of 0 group.
    ScaledLR.step() should be called every step / batch update"""

    def __init__(
            self,
            optimizer,
            step: int = 0,
            warmup_end: int | None = 1000,
            anneal_start: int | None = 10_000,
            anneal_base: float = 0.999,
            anneal_mul: float = 1.0,
            last_epoch = -1,
    ):
        self._step = step
        self.w_end = warmup_end
        self.a_start = anneal_start
        self.a_base = anneal_base
        self.a_mul = anneal_mul

        super(ScaledLR, self).__init__(optimizer, last_epoch)

    def update_base_lr0(self, lr: float):
        """ updates LR of group 0 """
        self.base_lrs[0] = lr

    def get_lr(self) -> list[float]:

        lrs = np.asarray(self.base_lrs)
        if self.w_end and self._step < self.w_end:
            w_ratio = self._step / self.w_end
            lrs *= w_ratio
            logger.debug(f'current warm-up ratio:{w_ratio}')

        if self.a_start is not None and self.a_base != 1.0:
            a_steps = max(0, self._step - self.a_start)
            if a_steps > 0:
                factor = self.a_base ** (a_steps * self.a_mul)
                lrs *= factor
                logger.debug(f'current annealing factor:{nice_scin(factor)}')

        logger.debug(f'ScaledLR scheduler step:{self._step}, resulting LR:{nice_scin(lrs[0])}')
        return lrs.tolist()

    def step(self, epoch: int | None = None):
        super(ScaledLR, self).step(epoch)
        self._step += 1


def _interp(
    step: torch.Tensor,
    v0: float,
    v1: float,
    s0: float,
    s1: float,
    cosine: bool,
) -> torch.Tensor:
    """Interpolates from v0 (at s0) to v1 (at s1), clamped outside [s0, s1].
    cosine=True uses half-cosine easing: v0 + (v1 - v0) * 0.5 * (1 - cos(pi * r)).
    Zero-length range (s0 == s1) gives a jump: v0 for step < s1, v1 for step >= s1."""
    length = s1 - s0
    if length > 0:
        r = torch.clamp((step - s0) / length, 0.0, 1.0)
    else:
        r = (step >= s1).to(step.dtype)
    if cosine:
        r = 0.5 * (1.0 - torch.cos(torch.pi * r))
    return v0 + (v1 - v0) * r


def abc_profile(
    step: int | float | torch.Tensor,
    a_value_start: float,
    a_value_end: float,
    b_value_end: float,
    c_value_end: float,
    a_step_start: float,
    a_step_end: float,
    b_step_end: float,
    c_step_end: float,
    a_cosine: bool = True,
    b_cosine: bool = False,
    c_cosine: bool = True,
) -> torch.Tensor:
    """3-stage (A,B,C) schedule to obtain a specific value profile

    step < a_step_start             -> a_value_start
    A: a_step_start .. a_step_end   -> a_value_start .. a_value_end   (cosine by default)
    B: a_step_end   .. b_step_end   -> a_value_end   .. b_value_end   (linear by default)
    C: b_step_end   .. c_step_end   -> b_value_end   .. c_value_end   (cosine by default)
    step > c_step_end               -> c_value_end

    typical LR use:
        A = linear warm-up (0 -> lr)
        B = plateau (lr -> lr)
        C = cosine decay (lr -> lr_min)
    zero-length stages are allowed (value jumps at the boundary)
    step may be a scalar or a tensor of steps (vectorized, shape preserved)
    returns a float64 tensor"""
    step = torch.as_tensor(step, dtype=torch.float64)
    va = _interp(step, a_value_start, a_value_end, a_step_start, a_step_end, a_cosine)
    vb = _interp(step, a_value_end, b_value_end, a_step_end, b_step_end, b_cosine)
    vc = _interp(step, b_value_end, c_value_end, b_step_end, c_step_end, c_cosine)
    return torch.where(step < a_step_end, va, torch.where(step < b_step_end, vb, vc))
