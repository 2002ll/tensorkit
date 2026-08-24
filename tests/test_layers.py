"""Milestone 4 — the core layers: Linear, activations, Dropout, Embedding, containers.

``test_module.py`` covers the base class's contracts. This file covers the layers built on it,
and every layer that has a gradient gets checked against central differences in float64 —
because a forward pass that returns plausible numbers tells you almost nothing about whether the
backward pass is right.

Three tests here are worth more than the rest:

* :func:`test_dropout_expectation_is_preserved` catches a missing ``1/(1-p)``, which otherwise
  shows up only as a train/eval gap nobody can explain.
* :func:`test_embedding_backward_accumulates_repeats` catches ``grad[idx] = v`` where
  ``np.add.at`` belonged — a slow, quiet degradation of exactly your most common tokens.
* :func:`test_softmax_is_numerically_stable` catches the missing max-subtraction, which is fine
  on test data and produces NaN on real logits.
"""

from __future__ import annotations

import numpy as np
import pytest

from rubric import invariant
from tensorkit.gradcheck import gradcheck_or_raise
from tensorkit.nn.activations import GELU, ReLU, Sigmoid, Softmax, Tanh
from tensorkit.nn.container import ModuleList, Sequential
from tensorkit.nn.conv import Flatten
from tensorkit.nn.dropout import Dropout
from tensorkit.nn.embedding import Embedding
from tensorkit.nn.linear import Linear
from tensorkit.tensor import Tensor

pytestmark = pytest.mark.m4

SPEC = "01-tensorkit/SPEC.md section 4, milestone 4"

I_LAYER_SHAPE = invariant(
    "I-LAYER-SHAPE",
    "a layer accepts arbitrary leading axes and transforms only the feature axis",
    "A Linear that insists on exactly 2-D input cannot be used in a transformer, where the "
    "natural shape is (batch, time, features). Reshaping around the layer at every call site is "
    "how off-by-one axis bugs get in.",
    SPEC,
)

I_DROPOUT_SCALE = invariant(
    "I-DROPOUT-SCALE",
    "inverted dropout scales by 1/(1-p) at training time, so eval() is exactly the identity",
    "Without the scale the expected activation shrinks by (1-p) during training, and the model "
    "then meets inputs at full scale in eval. Nothing errors; the model simply performs worse in "
    "evaluation than in training, which is the single most-misdiagnosed gap in deep learning.",
    SPEC,
)

I_EMB_ACCUM = invariant(
    "I-EMB-ACCUM",
    "the embedding backward scatter-ADDS, so a repeated index accumulates its contributions",
    "Indices repeat constantly -- every common token appears many times in a batch. Assignment "
    "keeps only the last write, so the most frequent tokens receive a gradient from exactly one "
    "occurrence. That is a slow, quiet degradation rather than a crash.",
    SPEC,
)

I_SOFTMAX_STABLE = invariant(
    "I-SOFTMAX-STABLE",
    "softmax subtracts the row max before exponentiating",
    "exp(1000) overflows to inf and inf/inf is NaN. The naive form works on every small test "
    "input and fails on the first real logit vector.",
    SPEC,
)


def _t(array) -> Tensor:
    """A float64 Tensor that records gradients."""
    return Tensor(np.asarray(array, dtype=np.float64), requires_grad=True, dtype=np.float64)


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("leading", [(), (5,), (2, 3), (2, 3, 4)])
def test_linear_accepts_arbitrary_leading_axes(rng, leading):
    """I-LAYER-SHAPE: only the last axis is the feature axis."""
    layer = Linear(6, 4, seed=0)
    x = _t(rng.standard_normal((*leading, 6)))

    out = layer(x)

    I_LAYER_SHAPE.equal(
        tuple(np.shape(out.data)),
        (*leading, 4),
        detail=f"input {(*leading, 6)} should map to {(*leading, 4)}",
    )


def test_linear_without_bias_has_one_parameter():
    """``bias=False`` must actually omit it, not zero it."""
    layer = Linear(4, 3, bias=False, seed=0)

    params = list(layer.parameters())

    assert len(params) == 1, (
        f"bias=False yielded {len(params)} parameters; a zeroed bias still receives gradient and "
        f"still gets updated, so it is not the same thing as no bias"
    )


def test_linear_gradcheck(rng):
    """The gradient with respect to the input, in float64."""
    layer = Linear(5, 3, seed=1)
    x = _t(rng.standard_normal((4, 5)))

    worst = gradcheck_or_raise(lambda t: layer(t).sum(), [x])

    assert worst < 1e-6, f"worst relative error {worst:.3e}"


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


def test_relu_gradcheck_away_from_the_kink(rng):
    """ReLU is non-differentiable at 0, so the check is run away from it.

    ``kink_free=False`` tells gradcheck that a straddled discontinuity is meaningless rather than
    merely inaccurate -- a distinction worth having in the failure message.
    """
    layer = ReLU()
    x = _t(np.array([[-2.0, -0.7, 0.5, 3.0]]))

    worst = gradcheck_or_raise(lambda t: layer(t).sum(), [x], kink_free=False)

    assert worst < 1e-6, f"worst relative error {worst:.3e}"


def test_relu_subgradient_at_exactly_zero():
    """The convention has to be pinned, because 0 really does occur.

    Mutation testing on the scalar engine found this untested once already. Either 0 or 1 is a
    defensible subgradient; what is not defensible is leaving it unspecified so that two
    implementations of this library disagree.
    """
    layer = ReLU()
    x = _t(np.array([0.0]))

    layer(x).sum().backward()

    got = float(np.asarray(x.grad).reshape(-1)[0])
    assert got in (0.0, 1.0), (
        f"d/dx relu(0) came out as {got}; it must be exactly 0.0 or exactly 1.0, and whichever "
        f"you choose has to be written down"
    )


@pytest.mark.parametrize("layer_cls", [Tanh, Sigmoid])
def test_smooth_activation_gradcheck(rng, layer_cls):
    """Tanh and Sigmoid are smooth everywhere, so no kink allowance is needed."""
    layer = layer_cls()
    x = _t(rng.standard_normal((3, 4)))

    worst = gradcheck_or_raise(lambda t: layer(t).sum(), [x])

    assert worst < 1e-6, f"{layer_cls.__name__}: worst relative error {worst:.3e}"


def test_gelu_tanh_approximation_tracks_the_exact_form(rng):
    """Both forms are specified, so they have to agree -- otherwise one of them is a bug.

    The tanh approximation is not exact; agreement to ~1e-3 absolute is the real contract, and
    stating that number is the point of the test. A disagreement much larger than this means the
    constants are wrong.
    """
    approx = GELU(approximate=True)
    exact = GELU(approximate=False)
    x = _t(np.linspace(-4.0, 4.0, 41).reshape(1, -1))

    a = np.asarray(approx(x).data, dtype=np.float64)
    e = np.asarray(exact(x).data, dtype=np.float64)

    worst = float(np.max(np.abs(a - e)))
    assert worst < 2e-3, (
        f"the tanh approximation and the exact erf form differ by {worst:.3e} at most; the "
        f"approximation is good to about 1e-3, so a larger gap means the constants "
        f"(0.7978845608, 0.044715) are wrong"
    )


@pytest.mark.parametrize("approximate", [True, False])
def test_gelu_gradcheck(rng, approximate):
    """Both GELU forms differentiate cleanly."""
    layer = GELU(approximate=approximate)
    x = _t(rng.standard_normal((3, 4)))

    worst = gradcheck_or_raise(lambda t: layer(t).sum(), [x])

    assert worst < 1e-6, f"approximate={approximate}: worst relative error {worst:.3e}"


def test_softmax_is_numerically_stable():
    """I-SOFTMAX-STABLE. ``softmax([1000, 1001])`` must be finite."""
    layer = Softmax()
    x = _t(np.array([[1000.0, 1001.0]]))

    out = np.asarray(layer(x).data, dtype=np.float64)

    I_SOFTMAX_STABLE.check(
        np.isfinite(out).all(),
        f"softmax([1000, 1001]) produced {out}; exp(1000) is inf and inf/inf is NaN, so the row "
        f"maximum has to be subtracted before exponentiating",
    )
    I_SOFTMAX_STABLE.close(
        float(out.sum()),
        1.0,
        rtol=1e-12,
        detail=f"the row sums to {out.sum()!r}",
    )
    # The analytic answer: the gap is 1, so the weights are sigmoid(-1) and sigmoid(1).
    I_SOFTMAX_STABLE.all_close(
        out.reshape(-1),
        np.array([1.0 / (1.0 + np.e), np.e / (1.0 + np.e)]),
        rtol=1e-12,
        detail="the values are finite but wrong, so the shift was applied inconsistently",
    )


def test_softmax_rows_sum_to_one_on_the_chosen_axis(rng):
    """``axis`` is configurable, and getting it wrong normalises the wrong direction."""
    x = _t(rng.standard_normal((3, 5)))

    over_last = np.asarray(Softmax(axis=-1)(x).data, dtype=np.float64)
    over_first = np.asarray(Softmax(axis=0)(x).data, dtype=np.float64)

    I_SOFTMAX_STABLE.all_close(
        over_last.sum(axis=-1),
        np.ones(3),
        rtol=1e-12,
        detail="axis=-1 must normalise each row",
    )
    I_SOFTMAX_STABLE.all_close(
        over_first.sum(axis=0),
        np.ones(5),
        rtol=1e-12,
        detail="axis=0 must normalise each column",
    )


# ---------------------------------------------------------------------------
# Dropout
# ---------------------------------------------------------------------------


def test_dropout_eval_is_bitwise_the_identity(rng):
    """Inverted dropout means eval does nothing at all -- no mask, no scale, no branch."""
    layer = Dropout(p=0.5, seed=0).eval()
    x = _t(rng.standard_normal((4, 8)))

    out = np.asarray(layer(x).data, dtype=np.float64)

    I_DROPOUT_SCALE.all_close(
        out,
        np.asarray(x.data, dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        detail="eval() must return the input unchanged, bitwise",
    )


def test_dropout_p_zero_is_the_identity_in_both_modes(rng):
    """``p = 0`` has nothing to drop and nothing to rescale."""
    x = _t(rng.standard_normal((4, 8)))
    original = np.asarray(x.data, dtype=np.float64)

    for mode in ("train", "eval"):
        layer = Dropout(p=0.0, seed=0)
        getattr(layer, mode)()
        out = np.asarray(layer(x).data, dtype=np.float64)
        I_DROPOUT_SCALE.all_close(
            out, original, rtol=0.0, atol=0.0, detail=f"p=0 in {mode}() changed the input"
        )


def test_dropout_expectation_is_preserved():
    """I-DROPOUT-SCALE, over 10,000 samples.

    The mean of the dropped-and-rescaled output must match the input. Without the ``1/(1-p)``
    factor the ratio comes out at ``1-p`` instead of 1 -- for ``p=0.5`` that is 0.5, which this
    test reports directly rather than leaving you to infer.
    """
    p = 0.5
    layer = Dropout(p=p, seed=1234).train()
    ones = _t(np.ones((10_000, 16)))

    out = np.asarray(layer(ones).data, dtype=np.float64)
    ratio = float(out.mean())

    I_DROPOUT_SCALE.close(
        ratio,
        1.0,
        rtol=0.0,
        atol=0.03,
        detail=(
            f"mean output over 160,000 elements is {ratio:.4f} for an all-ones input. A value "
            f"near {1 - p} means the 1/(1-p) rescale is missing; a value near {1 / (1 - p)} "
            f"means it was applied twice"
        ),
    )


def test_dropout_resamples_the_mask_every_call():
    """A cached mask turns dropout into fixed pruning, which is a different technique."""
    layer = Dropout(p=0.5, seed=7).train()
    x = _t(np.ones((1, 200)))

    first = np.asarray(layer(x).data, dtype=np.float64)
    second = np.asarray(layer(x).data, dtype=np.float64)

    assert not np.array_equal(first, second), (
        "two consecutive forward passes produced identical masks over 200 elements. The "
        "probability of that happening by chance is 2**-200, so the mask is being cached"
    )


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def test_embedding_forward_is_a_gather():
    """Shape is ``(*indices.shape, embedding_dim)``."""
    layer = Embedding(10, 4, seed=0)
    indices = Tensor(np.array([[1, 2, 3], [4, 5, 6]]), dtype=np.int64)

    out = layer(indices)

    I_LAYER_SHAPE.equal(
        tuple(np.shape(out.data)),
        (2, 3, 4),
        detail="two sequences of three tokens, each embedded to width 4",
    )


def test_embedding_backward_accumulates_repeats():
    """I-EMB-ACCUM -- the test that distinguishes ``np.add.at`` from assignment.

    Index 1 appears twice and index 2 once. With a summed loss the gradient of row 1 must be
    exactly twice the gradient of row 2. Assignment gives them the same value.
    """
    layer = Embedding(5, 3, seed=0)
    indices = Tensor(np.array([1, 1, 2]), dtype=np.int64)

    layer(indices).sum().backward()

    weight = next(iter(layer.parameters()))
    grad = np.asarray(weight.grad, dtype=np.float64)

    I_EMB_ACCUM.all_close(
        grad[1],
        2.0 * grad[2],
        rtol=1e-12,
        atol=1e-12,
        detail=(
            f"row 1 was looked up twice and row 2 once, so row 1's gradient must be double. "
            f"Got {grad[1]} and {grad[2]}. Equal rows mean the scatter assigns instead of adding"
        ),
    )
    I_EMB_ACCUM.check(
        not np.any(grad[0]) and not np.any(grad[3]) and not np.any(grad[4]),
        f"rows that were never looked up received gradient: {grad}",
    )


def test_embedding_padding_index_stays_zero():
    """A padding row is a constant, not a parameter that happens to start at zero."""
    layer = Embedding(6, 3, padding_idx=0, seed=0)
    weight = next(iter(layer.parameters()))

    I_EMB_ACCUM.all_close(
        np.asarray(weight.data, dtype=np.float64)[0],
        np.zeros(3),
        rtol=0.0,
        atol=0.0,
        detail="padding_idx's row must be zero after initialisation",
    )

    layer(Tensor(np.array([0, 0, 1]), dtype=np.int64)).sum().backward()
    grad = np.asarray(weight.grad, dtype=np.float64)

    I_EMB_ACCUM.all_close(
        grad[0],
        np.zeros(3),
        rtol=0.0,
        atol=0.0,
        detail="padding_idx received gradient, so it will drift away from zero and pad tokens "
        "will start carrying meaning",
    )


def test_embedding_out_of_range_index_names_the_offender():
    """An opaque IndexError from deep inside NumPy is not a usable error message."""
    layer = Embedding(5, 3, seed=0)

    with pytest.raises((IndexError, ValueError)) as caught:
        layer(Tensor(np.array([0, 7]), dtype=np.int64))

    assert "7" in str(caught.value), (
        f"the error was {str(caught.value)!r}, which does not mention the offending index 7. "
        f"With a vocabulary of thousands, 'index out of range' alone is not actionable"
    )


# ---------------------------------------------------------------------------
# Containers and Flatten
# ---------------------------------------------------------------------------


def test_sequential_composes_in_order(rng):
    """Order matters, and a container that reverses it still runs."""
    model = Sequential(Linear(4, 3, seed=0), ReLU(), Linear(3, 2, seed=1))
    x = _t(rng.standard_normal((5, 4)))

    out = model(x)

    I_LAYER_SHAPE.equal(tuple(np.shape(out.data)), (5, 2), detail="4 -> 3 -> 2")
    assert len(model) == 3, f"len() returned {len(model)}, expected 3"
    assert isinstance(model[1], ReLU), "indexing must return the layer at that position"


def test_sequential_registers_every_child_parameter():
    """A container that holds modules in a plain list loses them from ``parameters()``."""
    model = Sequential(Linear(4, 3, seed=0), ReLU(), Linear(3, 2, seed=1))

    found = list(model.parameters())

    I_LAYER_SHAPE.equal(
        len(found),
        4,
        detail="two Linears, each with a weight and a bias. Fewer means the children were stored "
        "somewhere parameters() does not walk",
    )


def test_modulelist_is_iterable_and_registers_parameters():
    """``ModuleList`` holds modules without defining a forward, and must still register them."""
    layers = ModuleList([Linear(3, 3, seed=i) for i in range(3)])

    assert len(layers) == 3
    assert len(list(layers)) == 3, "ModuleList must be iterable"
    assert len(list(layers.parameters())) == 6, (
        "three Linears contribute a weight and a bias each; a plain Python list attribute would "
        "yield none of them"
    )


def test_modulelist_append_returns_self_for_chaining():
    """Matches the mode setters, so building a stack in a loop reads cleanly."""
    layers = ModuleList()

    result = layers.append(Linear(2, 2, seed=0))

    assert result is layers, "append() must return self"
    assert len(layers) == 1


@pytest.mark.parametrize(
    ("shape", "start_dim", "expected"),
    [
        ((2, 3, 4), 1, (2, 12)),
        ((2, 3, 4, 5), 1, (2, 60)),
        ((2, 3, 4), 2, (2, 3, 4)),
    ],
)
def test_flatten_collapses_from_start_dim(rng, shape, start_dim, expected):
    """The batch axis has to survive, which is the whole reason ``start_dim`` defaults to 1."""
    layer = Flatten(start_dim=start_dim)
    x = _t(rng.standard_normal(shape))

    out = layer(x)

    I_LAYER_SHAPE.equal(
        tuple(np.shape(out.data)),
        expected,
        detail=f"Flatten(start_dim={start_dim}) on {shape}",
    )
