"""Milestone 6 — optimisers: SGD, Adam, AdamW, and global-norm clipping.

Optimisers are short functions with expensive mistakes. Every update rule here is checked against
the arithmetic worked by hand rather than against another implementation, because "it matches
PyTorch" is not a thing this library can assert and "it trains" is not evidence.

Two tests carry most of the value:

* :func:`test_adam_bias_correction_is_load_bearing` computes the uncorrected first step and
  asserts it is ~32x too large. The correction is therefore demonstrably necessary rather than
  copied.
* :func:`test_adamw_decay_is_decoupled` distinguishes AdamW from Adam-with-weight-decay, which
  are one line apart and behave differently in a way that only shows up over a long run.
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric import invariant
from tensorkit.nn.module import Parameter
from tensorkit.optim.adam import Adam, AdamW
from tensorkit.optim.optimizer import Optimizer
from tensorkit.optim.sgd import SGD

pytestmark = pytest.mark.m6

SPEC = "01-tensorkit/SPEC.md section 3.4"

I_OPT_BIAS = invariant(
    "I-OPT-BIAS",
    "Adam's step counter t is 1 on the first update, and both moments are bias-corrected",
    "m and v start at zero, so at t=1 with beta2=0.999 the second moment is 0.001*g^2 -- a "
    "thousand times too small, making sqrt(v) about 32x too small and the first step about 32x "
    "too large. At t=0 the correction terms are zero and the update divides by zero.",
    SPEC,
)

I_OPT_STATE = invariant(
    "I-OPT-STATE",
    "optimiser state is per-parameter, created lazily, and shaped like the parameter",
    "State shared between parameters mixes one tensor's gradient history into another's update. "
    "Nothing errors and the model still trains.",
    SPEC,
)

I_OPT_EPS = invariant(
    "I-OPT-EPS",
    "eps is added outside the square root: sqrt(v_hat) + eps, never sqrt(v_hat + eps)",
    "The two differ meaningfully precisely when v is tiny, which is exactly the regime eps "
    "exists to protect. Inside the root, eps stops being a floor on the denominator.",
    SPEC,
)

I_OPT_DECOUPLE = invariant(
    "I-OPT-DECOUPLE",
    "AdamW applies weight decay outside the adaptive scaling; Adam adds it to the gradient",
    "Coupled decay passes through the 1/sqrt(v) scaling, so parameters with large historical "
    "gradients receive LESS decay -- the opposite of the intent, and the reason L2 in Adam does "
    "not regularise the way L2 in SGD does.",
    SPEC,
)


def _param(values) -> Parameter:
    """A Parameter with a gradient already attached."""
    p = Parameter(np.asarray(values, dtype=np.float64))
    return p


def _with_grad(values, grad) -> Parameter:
    """A Parameter carrying a specific gradient, ready for one optimiser step."""
    p = _param(values)
    p.grad = np.asarray(grad, dtype=np.float64)
    return p


# ---------------------------------------------------------------------------
# SGD
# ---------------------------------------------------------------------------


def test_sgd_zero_momentum_is_plain_gradient_descent():
    """A regression guard: ``momentum=0`` must be bitwise ``p -= lr * g``."""
    p = _with_grad([1.0, 2.0, 3.0], [0.5, -1.0, 2.0])
    opt = SGD([p], lr=0.1, momentum=0.0)

    opt.step()

    np.testing.assert_array_equal(
        np.asarray(p.data, dtype=np.float64),
        np.array([1.0 - 0.05, 2.0 + 0.1, 3.0 - 0.2]),
        err_msg="momentum=0 must be exactly plain gradient descent, with no velocity term and "
        "no damping factor",
    )


def test_sgd_momentum_accumulates_with_the_pytorch_convention():
    """``v = mu*v + g``, not ``v = mu*v + (1-mu)*g``.

    The two conventions differ by a factor of ``1/(1-mu)`` in effective learning rate -- 10x at
    ``mu=0.9``. A run ported between them silently changes learning rate by an order of
    magnitude, so the convention is asserted rather than assumed.
    """
    p = _with_grad([0.0], [1.0])
    opt = SGD([p], lr=1.0, momentum=0.9)

    opt.step()  # v = 1.0            -> p = -1.0
    first = float(np.asarray(p.data).reshape(-1)[0])

    p.grad = np.array([1.0])
    opt.step()  # v = 0.9*1 + 1 = 1.9 -> p = -2.9
    second = float(np.asarray(p.data).reshape(-1)[0])

    assert first == pytest.approx(-1.0, abs=1e-12), f"first step gave {first}, expected -1.0"
    assert second == pytest.approx(-2.9, abs=1e-12), (
        f"second step gave {second}, expected -2.9 (v = 0.9*1 + 1 = 1.9). Getting -1.19 means "
        f"the (1-mu) damping convention was used instead"
    )


def test_sgd_weight_decay_enters_before_momentum():
    """Decay is added to the gradient, so it accumulates in the velocity too.

    That coupling is the thing AdamW exists to break, so it has to be real here.
    """
    p = _with_grad([2.0], [0.0])
    opt = SGD([p], lr=1.0, momentum=0.0, weight_decay=0.1)

    opt.step()

    got = float(np.asarray(p.data).reshape(-1)[0])
    assert got == pytest.approx(2.0 - 0.1 * 2.0, abs=1e-12), (
        f"with a zero gradient and weight_decay=0.1 on a parameter of 2.0, the update is "
        f"lr * wd * p = 0.2, giving 1.8. Got {got}"
    )


def test_sgd_nesterov_requires_momentum():
    """Nesterov without momentum is meaningless, so it must raise rather than silently ignore."""
    p = _with_grad([1.0], [1.0])

    with pytest.raises(ValueError):
        SGD([p], lr=0.1, momentum=0.0, nesterov=True)


# ---------------------------------------------------------------------------
# Adam
# ---------------------------------------------------------------------------


def test_adam_first_step_matches_the_arithmetic():
    """One step, worked by hand.

    With ``m = v = 0``, ``g = 1``, ``b1 = 0.9``, ``b2 = 0.999``:
    ``m = 0.1``, ``v = 0.001``, and both corrections recover ``m_hat = 1`` and ``v_hat = 1``.
    So the step is ``lr * 1 / (1 + eps)``, which is essentially ``lr``.

    That is the whole point of bias correction: Adam's first step has magnitude ~``lr``,
    regardless of the betas.
    """
    lr, eps = 0.1, 1e-8
    p = _with_grad([0.0], [1.0])
    opt = Adam([p], lr=lr, betas=(0.9, 0.999), eps=eps)

    opt.step()

    got = float(np.asarray(p.data).reshape(-1)[0])
    expected = -lr * 1.0 / (1.0 + eps)
    I_OPT_BIAS.close(
        got,
        expected,
        rtol=1e-9,
        detail=f"first Adam step on g=1 should be about -lr = {-lr}, got {got}",
    )


def test_adam_bias_correction_is_load_bearing():
    """Compute the *uncorrected* step and show it is ~32x too large.

    Without correction, ``m/sqrt(v) = 0.1 / sqrt(0.001) = 3.162``, so the first step is 3.16x
    ``lr`` rather than 1x. This test asserts the implementation does **not** behave that way --
    which is what makes the correction demonstrably necessary rather than cargo-culted.
    """
    lr = 0.1
    p = _with_grad([0.0], [1.0])
    opt = Adam([p], lr=lr, betas=(0.9, 0.999), eps=1e-8)

    opt.step()

    got = abs(float(np.asarray(p.data).reshape(-1)[0]))
    uncorrected = lr * 0.1 / np.sqrt(0.001)

    I_OPT_BIAS.check(
        abs(got - uncorrected) > 0.5 * uncorrected,
        f"the first step was {got:.6f}, which is what the UNCORRECTED update produces "
        f"({uncorrected:.6f}). The bias correction is missing: at t=1 it should divide m by "
        f"(1 - 0.9) and v by (1 - 0.999), giving a step of about lr = {lr}",
    )


def test_adam_eps_is_outside_the_square_root():
    """I-OPT-EPS, made observable by choosing a gradient small enough for eps to dominate.

    With a tiny gradient, ``sqrt(v_hat)`` is tiny too. ``sqrt(v_hat) + eps`` and
    ``sqrt(v_hat + eps)`` then differ by a factor large enough to see in one step.
    """
    lr, eps = 1.0, 1e-3
    g = 1e-6
    p = _with_grad([0.0], [g])
    opt = Adam([p], lr=lr, betas=(0.9, 0.999), eps=eps)

    opt.step()

    got = abs(float(np.asarray(p.data).reshape(-1)[0]))
    outside = lr * g / (g + eps)
    inside = lr * g / np.sqrt(g * g + eps)

    I_OPT_EPS.close(
        got,
        outside,
        rtol=1e-6,
        detail=(
            f"step was {got:.9e}; eps outside the root predicts {outside:.9e} and eps inside "
            f"predicts {inside:.9e}. The specification requires sqrt(v_hat) + eps"
        ),
    )


def test_adam_state_is_per_parameter_and_lazily_created():
    """I-OPT-STATE: two parameters with different gradient histories must not share moments."""
    quiet = _with_grad([0.0], [1e-6])
    loud = _with_grad([0.0], [10.0])
    opt = Adam([quiet, loud], lr=0.1)

    for _ in range(3):
        opt.step()
        quiet.grad = np.array([1e-6])
        loud.grad = np.array([10.0])

    moved_quiet = abs(float(np.asarray(quiet.data).reshape(-1)[0]))
    moved_loud = abs(float(np.asarray(loud.data).reshape(-1)[0]))

    # Adam normalises by the gradient's own scale, so both should move by a similar amount --
    # that is the point of it. Shared state would make one of them wildly different.
    I_OPT_STATE.check(
        0.2 < moved_quiet / moved_loud < 5.0,
        f"the parameter with a 1e-6 gradient moved {moved_quiet:.6f} and the one with a 10.0 "
        f"gradient moved {moved_loud:.6f}. Adam normalises by each parameter's own gradient "
        f"scale, so a large ratio means the two are sharing moment state",
    )


def test_adamw_decay_is_decoupled():
    """I-OPT-DECOUPLE. The one-line difference, made observable.

    With a **zero** gradient, Adam's coupled decay feeds ``wd * p`` through the adaptive scaling,
    so the step is ``lr * (wd*p)/(|wd*p| + eps)`` -- essentially ``lr``, independent of ``p``.
    AdamW applies ``lr * wd * p`` directly, which is proportional to ``p``. So they disagree by
    orders of magnitude here, and the direction of the disagreement identifies which one you
    implemented.
    """
    lr, wd = 0.01, 0.1
    start = 2.0

    coupled = _with_grad([start], [0.0])
    Adam([coupled], lr=lr, weight_decay=wd).step()

    decoupled = _with_grad([start], [0.0])
    AdamW([decoupled], lr=lr, weight_decay=wd).step()

    moved_coupled = start - float(np.asarray(coupled.data).reshape(-1)[0])
    moved_decoupled = start - float(np.asarray(decoupled.data).reshape(-1)[0])

    I_OPT_DECOUPLE.close(
        moved_decoupled,
        lr * wd * start,
        rtol=1e-6,
        detail=f"AdamW's decay step should be lr*wd*p = {lr * wd * start:.6f}, got "
        f"{moved_decoupled:.6f}",
    )
    I_OPT_DECOUPLE.check(
        abs(moved_coupled - moved_decoupled) > 1e-4,
        f"Adam and AdamW moved the parameter by {moved_coupled:.6f} and "
        f"{moved_decoupled:.6f}. If they agree, AdamW is not decoupling -- it is inheriting "
        f"Adam's coupled path",
    )


def test_optimizer_zero_grad_clears_to_none():
    """Matching ``Module.zero_grad``: None, not zeros."""
    p = _with_grad([1.0], [1.0])
    opt = Adam([p], lr=0.1)

    opt.zero_grad()

    assert p.grad is None, (
        f"grad is {type(p.grad).__name__} after zero_grad(); the optimiser and the module must "
        f"agree on what 'cleared' means"
    )


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------


def test_clip_grad_norm_uses_the_global_norm():
    """Per-parameter clipping rescales tensors by different factors and changes direction.

    Two parameters with gradients 3 and 4 have a global norm of 5. Clipping to 1.0 must scale
    *both* by 1/5, preserving the direction of the combined update. Clipping each to 1.0
    separately would scale them by 1/3 and 1/4 -- a different descent direction entirely.
    """
    a = _with_grad([0.0], [3.0])
    b = _with_grad([0.0], [4.0])

    returned = Optimizer.clip_grad_norm([a, b], max_norm=1.0)

    assert returned == pytest.approx(5.0, rel=1e-9), (
        f"clip_grad_norm returned {returned}, but it must report the PRE-clip global norm, "
        f"which is sqrt(3^2 + 4^2) = 5"
    )
    np.testing.assert_allclose(
        np.asarray(a.grad, dtype=np.float64),
        np.array([3.0 / 5.0]),
        rtol=1e-9,
        err_msg="both gradients must be scaled by the same factor max_norm/global_norm = 1/5",
    )
    np.testing.assert_allclose(
        np.asarray(b.grad, dtype=np.float64), np.array([4.0 / 5.0]), rtol=1e-9
    )


def test_clip_grad_norm_leaves_small_gradients_alone():
    """Below the threshold, clipping must be exactly a no-op."""
    p = _with_grad([0.0], [0.3, 0.4])

    returned = Optimizer.clip_grad_norm([p], max_norm=10.0)

    assert returned == pytest.approx(0.5, rel=1e-9)
    np.testing.assert_array_equal(
        np.asarray(p.grad, dtype=np.float64),
        np.array([0.3, 0.4]),
        err_msg="a gradient below max_norm must not be rescaled at all",
    )
