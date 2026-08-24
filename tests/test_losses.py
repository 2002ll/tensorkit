"""Milestone 6 — MSE and fused softmax cross-entropy.

Both losses are trivial mathematically and non-trivial numerically, which is the lesson: the
formula on the whiteboard and the formula you implement are not the same formula.

The two tests that matter most:

* :func:`test_cross_entropy_survives_huge_logits` — the log-sum-exp trick, tested rather than
  assumed. The naive form works on every small example and produces NaN on real logits.
* :func:`test_fused_gradient_equals_softmax_minus_onehot` — the fused gradient has a famously
  clean closed form, and checking it against that form catches an error the forward loss value
  cannot reveal.
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric import invariant
from tensorkit.gradcheck import gradcheck_or_raise
from tensorkit.losses import CrossEntropyLoss, MSELoss
from tensorkit.tensor import Tensor

pytestmark = pytest.mark.m6

SPEC = "01-tensorkit/SPEC.md section 4, milestone 6"

I_CE_STABLE = invariant(
    "I-CE-STABLE",
    "cross-entropy is computed via log-sum-exp with the row max subtracted, never by "
    "log(softmax(x))",
    "exp(10000) is inf, and the naive composition then yields inf/inf = NaN in the forward pass "
    "and NaN gradients everywhere behind it. Logits of that magnitude occur in real training, "
    "and every small test input hides the problem.",
    SPEC,
)

I_CE_GRAD = invariant(
    "I-CE-GRAD",
    "the fused gradient equals (softmax(logits) - onehot) / N for mean reduction",
    "The fused form exists because this closed form is exact and cheap. If the gradient does not "
    "match it, the fusion is wrong -- and the forward loss value can be perfectly correct while "
    "the gradient is not, so only the gradient check finds it.",
    SPEC,
)

I_LOSS_REDUCTION = invariant(
    "I-LOSS-REDUCTION",
    "'mean' divides by the number of contributing elements; 'sum' does not",
    "Switching reduction changes the effective learning rate by the batch size. Worse, with an "
    "ignore_index, dividing by the padded length rather than the real count scales the loss by a "
    "factor that varies from batch to batch.",
    SPEC,
)

I_LOSS_TARGET = invariant(
    "I-LOSS-TARGET",
    "the target is data, not a parameter: no gradient flows into it",
    "A target on the tape makes the loss differentiable with respect to the labels, and an "
    "optimiser handed those parameters will happily move the labels to reduce the loss.",
    SPEC,
)


def _t(array) -> Tensor:
    """A float64 Tensor that records gradients."""
    return Tensor(np.asarray(array, dtype=np.float64), requires_grad=True, dtype=np.float64)


def _labels(values) -> np.ndarray:
    """Integer class labels.

    A plain ndarray, not a Tensor: ``Tensor`` rejects integer dtypes on purpose, because an
    integer tensor's gradient truncates to zero and reads as a vanishing gradient. Labels are
    data and never belong on the tape.
    """
    return np.asarray(values, dtype=np.int64)


def _softmax(x: np.ndarray) -> np.ndarray:
    """Reference softmax, stable, for comparing against the library's gradient."""
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# MSE
# ---------------------------------------------------------------------------


def test_mse_reduction_modes(rng):
    """I-LOSS-REDUCTION: ``sum`` must be exactly ``n`` times ``mean``."""
    prediction = rng.standard_normal((4, 3))
    target = rng.standard_normal((4, 3))
    n = prediction.size

    mean = float(np.asarray(MSELoss("mean")(_t(prediction), _t(target)).data))
    total = float(np.asarray(MSELoss("sum")(_t(prediction), _t(target)).data))
    none = np.asarray(MSELoss("none")(_t(prediction), _t(target)).data, dtype=np.float64)

    I_LOSS_REDUCTION.close(
        total,
        mean * n,
        rtol=1e-12,
        detail=f"sum is {total:.9f} and mean*{n} is {mean * n:.9f}; if these disagree the "
        f"reduction divides by the wrong count",
    )
    I_LOSS_REDUCTION.equal(
        tuple(none.shape),
        (4, 3),
        detail="'none' must preserve the element-wise shape",
    )
    I_LOSS_REDUCTION.close(
        float(none.sum()), total, rtol=1e-12, detail="'none'.sum() must equal 'sum'"
    )


def test_mse_gradient_is_two_over_n(rng):
    """``d/dp mean((p-t)^2) = 2(p-t)/n``. The factor of 2 is the one people drop."""
    prediction = _t([[1.0, 2.0]])
    target = _t([[0.0, 0.0]])

    MSELoss("mean")(prediction, target).backward()

    got = np.asarray(prediction.grad, dtype=np.float64)
    expected = 2.0 * np.array([[1.0, 2.0]]) / 2.0

    I_LOSS_REDUCTION.all_close(
        got,
        expected,
        rtol=1e-12,
        detail="a missing factor of 2 halves every gradient, which reads as a learning rate "
        "problem rather than a loss problem",
    )


def test_mse_target_receives_no_gradient(rng):
    """I-LOSS-TARGET."""
    prediction = _t([[1.0, 2.0]])
    target = _t([[0.0, 0.0]])

    MSELoss("mean")(prediction, target).backward()

    I_LOSS_TARGET.check(
        target.grad is None or not np.any(np.asarray(target.grad, dtype=np.float64)),
        f"the target received gradient {target.grad!r}; labels are data, and a target on the "
        f"tape makes the loss differentiable with respect to them",
    )


def test_mse_gradcheck(rng):
    """Central differences, in float64."""
    prediction = _t(rng.standard_normal((3, 4)))
    target = _t(rng.standard_normal((3, 4)))

    worst = gradcheck_or_raise(lambda p: MSELoss("mean")(p, target), [prediction])

    assert worst < 1e-6, f"worst relative error {worst:.3e}"


# ---------------------------------------------------------------------------
# Cross-entropy
# ---------------------------------------------------------------------------


def test_cross_entropy_survives_huge_logits():
    """I-CE-STABLE. Logits of magnitude 1e4 must give a finite loss and finite gradients."""
    logits = _t([[1e4, 1e4 + 1.0, -1e4]])
    target = _labels([1])

    loss = CrossEntropyLoss()(logits, target)
    value = float(np.asarray(loss.data))

    I_CE_STABLE.check(
        np.isfinite(value),
        f"the loss is {value!r} for logits of magnitude 1e4. exp(1e4) overflows, so the row "
        f"maximum has to come out before the exponential",
    )

    loss.backward()
    grad = np.asarray(logits.grad, dtype=np.float64)
    I_CE_STABLE.check(
        np.isfinite(grad).all(),
        f"the gradient is {grad} for logits of magnitude 1e4; a NaN here poisons every "
        f"parameter behind it on the backward pass",
    )

    # The two large logits differ by 1, so the answer is the same as softmax([0, 1, -2e4]):
    # the correct class holds e/(1+e) of the mass and the loss is -log of that.
    expected = -np.log(np.e / (1.0 + np.e))
    I_CE_STABLE.close(
        value,
        float(expected),
        rtol=1e-9,
        detail=f"finite but wrong: expected {expected:.9f}, which is what shifting by the row "
        f"max gives",
    )


def test_fused_gradient_equals_softmax_minus_onehot(rng):
    """I-CE-GRAD, against the closed form rather than against another implementation."""
    raw = rng.standard_normal((5, 4))
    labels = np.array([0, 3, 1, 2, 3])
    logits = _t(raw)

    CrossEntropyLoss("mean")(logits, _labels(labels)).backward()

    onehot = np.zeros_like(raw)
    onehot[np.arange(5), labels] = 1.0
    expected = (_softmax(raw) - onehot) / 5.0

    I_CE_GRAD.all_close(
        np.asarray(logits.grad, dtype=np.float64),
        expected,
        rtol=1e-9,
        detail="the fused gradient must equal (softmax(logits) - onehot) / N; the forward loss "
        "can be exactly right while this is wrong",
    )


def test_cross_entropy_ignore_index_leaves_the_denominator_alone():
    """Ignored positions contribute to neither the loss nor the mean's divisor.

    Two real positions and two ignored ones. Dividing by 4 instead of 2 halves the loss and
    halves every gradient behind it -- and the factor changes with how much padding a batch
    happens to have, so the effective learning rate wobbles from step to step.
    """
    logits = _t([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    padded = _labels([1, 1, -100, -100])
    dense = _t([[0.0, 1.0], [0.0, 1.0]])

    with_padding = float(
        np.asarray(CrossEntropyLoss("mean", ignore_index=-100)(logits, padded).data)
    )
    without = float(np.asarray(CrossEntropyLoss("mean")(dense, _labels([1, 1])).data))

    I_LOSS_REDUCTION.close(
        with_padding,
        without,
        rtol=1e-12,
        detail=(
            f"a batch with two real positions and two ignored ones gave {with_padding:.9f}, but "
            f"the same two positions alone give {without:.9f}. A ratio of 0.5 means the mean "
            f"divided by the padded length"
        ),
    )


def test_cross_entropy_ignored_positions_receive_no_gradient():
    """An ignored position must be exactly inert, not merely down-weighted."""
    logits = _t([[0.0, 1.0], [0.0, 1.0]])
    target = _labels([1, -100])

    CrossEntropyLoss("mean", ignore_index=-100)(logits, target).backward()

    grad = np.asarray(logits.grad, dtype=np.float64)
    I_LOSS_REDUCTION.all_close(
        grad[1],
        np.zeros(2),
        rtol=0.0,
        atol=0.0,
        detail=f"the ignored row received gradient {grad[1]}; padding positions must not push "
        f"the model in any direction at all",
    )


def test_cross_entropy_all_positions_ignored_is_zero_not_nan():
    """The degenerate batch. Dividing by a count of zero is the obvious trap."""
    logits = _t([[0.0, 1.0], [0.0, 1.0]])
    target = _labels([-100, -100])

    value = float(np.asarray(CrossEntropyLoss("mean", ignore_index=-100)(logits, target).data))

    I_CE_STABLE.check(
        np.isfinite(value) and value == pytest.approx(0.0, abs=1e-12),
        f"a fully ignored batch gave {value!r}; with no contributing positions the loss is 0 and "
        f"the divisor must not be 0",
    )


def test_cross_entropy_gradcheck(rng):
    """Central differences through the fused loss."""
    logits = _t(rng.standard_normal((4, 5)))
    target = _labels([0, 2, 4, 1])

    worst = gradcheck_or_raise(lambda z: CrossEntropyLoss("mean")(z, target), [logits])

    assert worst < 1e-6, f"worst relative error {worst:.3e}"


def test_perfect_prediction_gives_near_zero_loss():
    """A sanity anchor: confident and correct should cost almost nothing."""
    logits = _t([[50.0, 0.0, 0.0]])
    target = _labels([0])

    value = float(np.asarray(CrossEntropyLoss()(logits, target).data))

    I_CE_STABLE.check(
        0.0 <= value < 1e-9,
        f"a confidently correct prediction cost {value!r}; cross-entropy is non-negative and "
        f"approaches 0 as the correct logit dominates",
    )
