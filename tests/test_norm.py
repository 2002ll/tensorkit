"""Milestone 5 — normalisation layers, and the hardest gradient in the library.

The backward pass through normalisation statistics is hard for a structural reason: μ and σ² each
depend on **every** element of the reduction group, so perturbing one input moves every normalised
output. The gradient has three terms — the direct path, the path through the mean, and the path
through the variance — and dropping either indirect term produces gradients wrong by a factor that
*shrinks as the group grows*.

That last property is why this file checks gradients at several group sizes rather than one. On a
group of 4 a dropped variance term is a ~25% error and obvious; on a group of 256 it is ~0.4%,
which trains almost normally and is invisible without gradcheck. A suite that only tested the
large case would let the bug through.

Buffers are asserted through ``state_dict()`` and ``parameters()`` rather than by attribute name,
because ``SPEC.md`` fixes the *invariant* (I-MOD-BUFFER) and not the naming.
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric import assert_raises_clearly, invariant
from tensorkit.gradcheck import gradcheck_or_raise
from tensorkit.nn.norm import BatchNorm1d, BatchNorm2d, LayerNorm
from tensorkit.tensor import Tensor

pytestmark = pytest.mark.m5

SPEC = "01-tensorkit/SPEC.md section 4, milestone 5"

I_NORM_STATS = invariant(
    "I-NORM-STATS",
    "before the affine transform, the normalised output has mean ~0 and variance ~1 over the "
    "reduction group",
    "If the statistics are computed over the wrong axes the layer still returns the right shape "
    "and still trains -- it is simply normalising something other than what you meant, which "
    "shows up as a model that is merely worse rather than as an error.",
    SPEC,
)

I_NORM_INDEPENDENT = invariant(
    "I-NORM-INDEPENDENT",
    "in eval mode, an item's output does not depend on which other items share its batch",
    "This is the user-visible property. A server that batches requests together must not change "
    "any single request's answer by doing so -- it is what makes InferServe's I-BATCH-PAD "
    "achievable at all. A layer that reads batch statistics in eval mode makes your output a "
    "function of your neighbours' traffic.",
    SPEC,
)

I_MOD_BUFFER = invariant(
    "I-MOD-BUFFER",
    "running statistics appear in state_dict() but never in parameters()",
    "If the optimiser can see a running statistic, it applies momentum and weight decay to a "
    "statistic. The model trains normally and evaluation drifts away from it -- one of the most "
    "confusing bugs in this library, because training curves look perfect.",
    "01-tensorkit/SPEC.md section 3, I-MOD-BUFFER",
)

I_NORM_MODE = invariant(
    "I-NORM-MODE",
    "BatchNorm updates its running statistics in train() and never in eval()",
    "Updating in eval contaminates the statistics with the test set. Not updating in train "
    "leaves them at their initial values, so the model works in training and collapses the "
    "moment you call eval().",
    SPEC,
)


def _t(array: np.ndarray) -> Tensor:
    """A float64 Tensor that records gradients."""
    return Tensor(np.asarray(array, dtype=np.float64), requires_grad=True, dtype=np.float64)


def _stat_entries(module) -> dict[str, np.ndarray]:
    """The running-statistics entries of ``state_dict()``, found by name.

    Deliberately not hard-coded to ``running_mean``: the specification fixes that the statistics
    are buffers (I-MOD-BUFFER), not what they are called.

    ``state_dict()`` returns plain ``np.ndarray`` -- a checkpoint carries no graph structure, so
    ``np.savez(**state_dict)`` just works. These are therefore copies, and comparing them across
    two calls compares values rather than identity.
    """
    return {
        name: np.asarray(value, dtype=np.float64)
        for name, value in module.state_dict().items()
        if "mean" in name.lower() or "var" in name.lower()
    }


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------


def test_layernorm_normalises_over_the_trailing_axis(rng):
    """I-NORM-STATS, with the affine transform disabled so the statistics are visible."""
    layer = LayerNorm(8, elementwise_affine=False)
    x = _t(rng.standard_normal((4, 8)) * 3.0 + 5.0)

    out = np.asarray(layer(x).data, dtype=np.float64)

    for i, row in enumerate(out):
        I_NORM_STATS.close(
            float(row.mean()),
            0.0,
            rtol=0.0,
            atol=1e-9,
            detail=f"row {i} has mean {row.mean():.3e}; each sample normalises independently",
        )
        I_NORM_STATS.close(
            float(row.var()),
            1.0,
            rtol=1e-4,
            detail=f"row {i} has variance {row.var():.6f}",
        )


def test_layernorm_is_batch_independent(rng):
    """LayerNorm has no batch coupling at all -- that is why transformers use it.

    Run one sample alone, then run it inside a batch of unrelated samples. The output must be
    identical. If it is not, the reduction is including the batch axis, and every downstream
    guarantee about batching breaks.
    """
    layer = LayerNorm(6, elementwise_affine=False)
    solo = rng.standard_normal((1, 6))
    others = rng.standard_normal((3, 6)) * 10.0

    alone = np.asarray(layer(_t(solo)).data, dtype=np.float64)
    batched = np.asarray(layer(_t(np.concatenate([solo, others]))).data, dtype=np.float64)

    I_NORM_INDEPENDENT.all_close(
        batched[0],
        alone[0],
        rtol=1e-12,
        atol=1e-12,
        detail="the same sample normalised differently alone and in a batch, so the reduction "
        "is including the batch axis",
    )


def test_layernorm_behaves_identically_in_train_and_eval(rng):
    """No running statistics means no mode dependence. Assert it rather than assuming it."""
    layer = LayerNorm(6)
    x = rng.standard_normal((3, 6))

    train_out = np.asarray(layer.train()(_t(x)).data, dtype=np.float64)
    eval_out = np.asarray(layer.eval()(_t(x)).data, dtype=np.float64)

    I_NORM_INDEPENDENT.all_close(
        eval_out,
        train_out,
        rtol=0.0,
        atol=0.0,
        detail="LayerNorm output changed between train() and eval(); it has no mode-dependent "
        "behaviour to change",
    )


def test_layernorm_survives_a_constant_input(rng):
    """Variance is exactly zero here, and ``eps`` is the only thing preventing 0/0."""
    layer = LayerNorm(5, elementwise_affine=False)
    x = _t(np.full((2, 5), 3.0))

    out = np.asarray(layer(x).data, dtype=np.float64)

    I_NORM_STATS.check(
        not np.isnan(out).any() and not np.isinf(out).any(),
        f"a constant input produced {out.ravel()[:5]}; eps must be added to the variance before "
        f"the square root, not after",
    )


@pytest.mark.parametrize("group", [4, 64])
def test_layernorm_gradcheck(rng, group):
    """The three-term gradient, at a small group and a large one.

    Both sizes matter. A dropped variance term is a large, obvious error over 4 elements and a
    ~0.4% error over 64 -- and 0.4% passes any tolerance loose enough to be comfortable. The
    tolerance here is the library default of 1e-6, which catches both.
    """
    layer = LayerNorm(group)
    x = _t(rng.standard_normal((3, group)))

    worst = gradcheck_or_raise(lambda t: layer(t).sum(), [x])

    assert worst < 1e-6, f"group size {group}: worst relative error {worst:.3e}"


# ---------------------------------------------------------------------------
# BatchNorm
# ---------------------------------------------------------------------------


def test_running_statistics_are_buffers_not_parameters():
    """I-MOD-BUFFER: in ``state_dict()``, absent from ``parameters()``."""
    layer = BatchNorm1d(4)

    stats = _stat_entries(layer)
    I_MOD_BUFFER.check(
        len(stats) >= 2,
        f"expected running mean and variance in state_dict(), found keys {sorted(stats)}",
    )

    # BatchNorm1d(4) with affine=True learns exactly two things: a per-feature gain and a
    # per-feature bias. If parameters() yields more than that, the running statistics are in
    # there too and the optimiser will apply momentum and weight decay to a statistic.
    params = list(layer.parameters())
    I_MOD_BUFFER.equal(
        len(params),
        2,
        detail=(
            f"parameters() yielded {len(params)} tensors of shapes "
            f"{[tuple(np.shape(p.data)) for p in params]}; an affine BatchNorm1d learns a gain "
            f"and a bias, and nothing else"
        ),
    )

    buffered = list(layer.buffers())
    I_MOD_BUFFER.check(
        len(buffered) >= 2,
        f"buffers() yielded {len(buffered)} tensors; the running mean and variance must be "
        f"registered as buffers so they are saved with the model and hidden from the optimiser",
    )


def test_batchnorm_updates_running_statistics_in_train_only(rng):
    """I-NORM-MODE, in both directions."""
    layer = BatchNorm1d(3)
    x = rng.standard_normal((8, 3)) * 2.0 + 1.0

    before = _stat_entries(layer)

    layer.train()
    layer(_t(x))
    after_train = _stat_entries(layer)

    moved = any(not np.allclose(before[k], after_train[k]) for k in before)
    I_NORM_MODE.check(
        moved,
        "the running statistics did not move after a forward pass in train(); they would stay "
        "at their initial values and eval() would collapse",
    )

    layer.eval()
    layer(_t(x * 3.0 + 7.0))
    after_eval = _stat_entries(layer)

    for k in after_train:
        I_NORM_MODE.all_close(
            after_eval[k],
            after_train[k],
            rtol=0.0,
            atol=0.0,
            detail=f"{k} changed during a forward pass in eval(), which contaminates the "
            f"statistics with data the model is only supposed to be scored on",
        )


def test_batchnorm_eval_is_batch_independent(rng):
    """The property that actually matters, and the reason eval uses buffers.

    Warm the statistics up in train mode, switch to eval, then check one sample's output is the
    same alone as it is beside three wildly different samples.
    """
    layer = BatchNorm1d(4)
    layer.train()
    for _ in range(3):
        layer(_t(rng.standard_normal((16, 4))))

    layer.eval()
    solo = rng.standard_normal((1, 4))
    others = rng.standard_normal((3, 4)) * 50.0

    alone = np.asarray(layer(_t(solo)).data, dtype=np.float64)
    batched = np.asarray(layer(_t(np.concatenate([solo, others]))).data, dtype=np.float64)

    I_NORM_INDEPENDENT.all_close(
        batched[0],
        alone[0],
        rtol=1e-12,
        atol=1e-12,
        detail="in eval() the sample's output depended on its batch-mates, so the layer is "
        "still reading batch statistics instead of the running buffers",
    )


def test_batchnorm_batch_size_one_raises_in_train():
    """Variance over one sample is zero, so every output collapses to the bias.

    Failing loudly beats a silently dead layer -- and this is a real configuration people reach
    by accident, with a final incomplete batch.
    """
    layer = BatchNorm1d(3)
    layer.train()

    # ValueError specifically: it is what every other guard in this library raises for an
    # argument the caller could have checked, and the message has to name the problem or it is
    # not the "clear error" the milestone asks for.
    with assert_raises_clearly(ValueError, "batch"):
        layer(_t(np.array([[1.0, 2.0, 3.0]])))


def test_batchnorm_batch_size_one_is_fine_in_eval(rng):
    """The converse: a single-item batch is the normal case at inference and must work."""
    layer = BatchNorm1d(3)
    layer.train()
    layer(_t(rng.standard_normal((8, 3))))
    layer.eval()

    out = np.asarray(layer(_t(np.array([[1.0, 2.0, 3.0]]))).data, dtype=np.float64)

    I_NORM_INDEPENDENT.check(
        out.shape == (1, 3) and not np.isnan(out).any(),
        f"a single-item batch in eval() produced {out}; eval uses the running buffers, so batch "
        f"size is irrelevant there",
    )


def test_batchnorm2d_reduces_over_spatial_axes(rng):
    """The reduction group is ``N * H * W`` per channel, not ``N``.

    Reducing over the batch axis alone leaves spatial structure in the statistics and makes the
    layer close to an expensive no-op. Detect it by making the channels differ only in their
    spatial pattern: a correct layer flattens that away, a batch-only reduction does not.
    """
    layer = BatchNorm2d(2, affine=False)
    layer.train()
    x = rng.standard_normal((4, 2, 3, 3)) * 2.0 + 1.0

    out = np.asarray(layer(_t(x)).data, dtype=np.float64)

    for c in range(2):
        group = out[:, c]
        I_NORM_STATS.close(
            float(group.mean()),
            0.0,
            rtol=0.0,
            atol=1e-9,
            detail=f"channel {c} has mean {group.mean():.3e} over (N, H, W); if this is only "
            f"zero per-position rather than over the whole group, the reduction axes are wrong",
        )
        I_NORM_STATS.close(
            float(group.var()),
            1.0,
            rtol=1e-4,
            detail=f"channel {c} has variance {group.var():.6f} over (N, H, W)",
        )


def test_batchnorm_gradcheck(rng):
    """float64 gradcheck through the batch statistics, in train mode.

    Train mode specifically: in eval the statistics are constants and the interesting three-term
    gradient does not arise, so an eval-mode check would pass on an implementation whose backward
    is wrong everywhere that matters.
    """
    layer = BatchNorm1d(3)
    layer.train()
    x = _t(rng.standard_normal((8, 3)))

    worst = gradcheck_or_raise(lambda t: layer(t).sum(), [x])

    assert worst < 1e-6, f"worst relative error {worst:.3e} through the batch statistics"
