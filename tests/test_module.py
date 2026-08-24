"""Milestone 4 — the Module base class: registration, mode, gradients, serialisation.

``Module`` owns three jobs, each small and each with a failure mode that costs an afternoon:
parameter discovery, mode propagation, and serialisation. This file tests the contracts; the
layers built on top are in ``test_layers.py``.

The tests worth reading first are :func:`test_weight_tying_yields_the_parameter_once` and
:func:`test_zero_grad_sets_none_rather_than_zeros`. Both guard bugs that produce a model which
trains — just wrongly, and by a factor nobody can account for.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from rubric import invariant
from tensorkit.nn.linear import Linear
from tensorkit.nn.module import Module, Parameter
from tensorkit.tensor import Tensor

pytestmark = pytest.mark.m4

SPEC = "01-tensorkit/SPEC.md section 3.3"

I_MOD_UNIQUE = invariant(
    "I-MOD-UNIQUE",
    "parameters() yields each parameter object exactly once, deduplicated by identity",
    "Weight tying -- one Linear referenced from two attributes, or NanoLM's embedding shared "
    "with its LM head -- otherwise yields the same object twice, and the optimiser applies its "
    "update twice per step. That is a learning rate mysteriously 2x too high on exactly one "
    "tensor, and nothing reports it.",
    SPEC,
)

I_MOD_MODE = invariant(
    "I-MOD-MODE",
    "train() and eval() propagate to every submodule, recursively",
    "Only Dropout and BatchNorm read the flag, which is exactly why a missed eval() is so hard "
    "to spot: the model still produces plausible predictions, just noisier and normalised with "
    "the wrong statistics.",
    SPEC,
)

I_MOD_ZERO = invariant(
    "I-MOD-ZERO",
    "zero_grad() sets .grad to None, not to an array of zeros",
    "'No gradient yet' and 'the gradient is exactly zero' are different facts, and a test that "
    "needs to tell them apart becomes impossible to write if both are represented by zeros. It "
    "also keeps a dead array alive per parameter.",
    SPEC,
)

I_MOD_BUFFER = invariant(
    "I-MOD-BUFFER",
    "buffers appear in state_dict() but never in parameters()",
    "A buffer the optimiser can see is a statistic with momentum applied to it. The model trains "
    "normally and evaluation drifts away from it.",
    SPEC,
)


class Tiny(Module):
    """Two nested Linears, so recursion has something to recurse through."""

    def __init__(self) -> None:
        """Build a two-layer stack."""
        super().__init__()
        self.first = Linear(4, 3, seed=0)
        self.second = Linear(3, 2, seed=1)

    def forward(self, x):
        """Apply both layers."""
        return self.second(self.first(x))


class Tied(Module):
    """One Linear reachable under two names -- the weight-tying case."""

    def __init__(self) -> None:
        """Build a stack where two attributes are the same object."""
        super().__init__()
        self.shared = Linear(4, 4, seed=0)
        self.also_shared = self.shared

    def forward(self, x):
        """Apply the shared layer twice."""
        return self.shared(self.also_shared(x))


class WithBuffer(Module):
    """A module carrying one parameter and one buffer."""

    def __init__(self) -> None:
        """Register one of each."""
        super().__init__()
        self.register_parameter("gain", Parameter(np.ones(3)))
        self.register_buffer("running_mean", Tensor(np.zeros(3)))

    def forward(self, x):
        """Return the input unchanged."""
        return x


# ---------------------------------------------------------------------------
# Registration and discovery
# ---------------------------------------------------------------------------


def test_parameters_are_found_recursively():
    """A parameter three levels down is still a parameter."""
    model = Tiny()

    found = list(model.parameters())

    # Two Linears, each a weight and a bias.
    I_MOD_UNIQUE.equal(
        len(found),
        4,
        detail=f"shapes {[tuple(np.shape(p.data)) for p in found]}; expected weight and bias for "
        f"each of two Linear layers",
    )


def test_weight_tying_yields_the_parameter_once():
    """I-MOD-UNIQUE -- deduplicate by ``id()``, not by name or by value."""
    model = Tied()

    found = list(model.parameters())
    ids = [id(p) for p in found]

    I_MOD_UNIQUE.equal(
        len(ids),
        len(set(ids)),
        detail=f"{len(ids)} parameters yielded but only {len(set(ids))} distinct objects, so a "
        f"tied parameter is being handed to the optimiser twice",
    )
    I_MOD_UNIQUE.equal(
        len(found),
        2,
        detail="one shared Linear has one weight and one bias, however many names point at it",
    )


def test_named_parameters_reports_each_object_once_too():
    """Consistency with ``parameters()`` matters more than reporting every alias."""
    model = Tied()

    named = list(model.named_parameters())
    objects = [id(p) for _, p in named]

    I_MOD_UNIQUE.equal(
        len(objects),
        len(set(objects)),
        detail=f"named_parameters() yielded {len(objects)} entries for {len(set(objects))} "
        f"objects; under tying one object has several names and only one should be reported",
    )
    I_MOD_UNIQUE.equal(
        len(named),
        len(list(model.parameters())),
        detail="named_parameters() and parameters() disagree on how many parameters exist",
    )


def test_buffers_are_not_parameters():
    """I-MOD-BUFFER, from both directions."""
    model = WithBuffer()

    params = list(model.parameters())
    buffers = list(model.buffers())

    I_MOD_BUFFER.equal(len(params), 1, detail="only `gain` is learnable")
    I_MOD_BUFFER.check(
        len(buffers) == 1,
        f"buffers() yielded {len(buffers)}; `running_mean` was registered as a buffer",
    )

    state = model.state_dict()
    I_MOD_BUFFER.check(
        any("running_mean" in key for key in state),
        f"state_dict() keys are {sorted(state)}; a buffer must be saved with the model even "
        f"though the optimiser never sees it",
    )


def test_modules_yields_self_and_every_submodule():
    """Depth-first, including the root -- that is what makes mode propagation writable."""
    model = Tiny()

    seen = list(model.modules())

    assert model in seen, "modules() must include self, or train()/eval() cannot set the root"
    assert len(seen) == 3, f"expected the root and two Linears, got {len(seen)}"


# ---------------------------------------------------------------------------
# Mode
# ---------------------------------------------------------------------------


def test_train_and_eval_propagate_recursively():
    """I-MOD-MODE. The bug this catches is a nested layer left in training mode."""
    model = Tiny()

    model.eval()
    for module in model.modules():
        I_MOD_MODE.check(
            not module.training,
            f"{type(module).__name__} is still in training mode after eval() on the root",
        )

    model.train()
    for module in model.modules():
        I_MOD_MODE.check(
            module.training,
            f"{type(module).__name__} is not in training mode after train() on the root",
        )


def test_mode_setters_return_self_so_calls_chain():
    """``model.eval()(x)`` is idiomatic and appears throughout the suite."""
    model = Tiny()

    assert model.eval() is model, "eval() must return self"
    assert model.train() is model, "train() must return self"


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def test_zero_grad_sets_none_rather_than_zeros(rng):
    """I-MOD-ZERO. 'No gradient yet' and 'the gradient is zero' must stay distinguishable."""
    model = Tiny()
    x = rng.standard_normal((5, 4))

    from tensorkit.tensor import Tensor

    model(Tensor(x, requires_grad=True, dtype=np.float64)).sum().backward()
    assert any(p.grad is not None for p in model.parameters()), (
        "no parameter received a gradient, so this test cannot check what zero_grad does"
    )

    model.zero_grad()

    for name, param in model.named_parameters():
        I_MOD_ZERO.check(
            param.grad is None,
            f"{name}.grad is {type(param.grad).__name__} after zero_grad(); it must be None so "
            f"that 'never computed' stays distinguishable from 'computed and zero'",
        )


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def test_state_dict_holds_arrays_not_tensors():
    """A checkpoint should carry no graph structure, so ``np.savez(**state)`` just works."""
    model = Tiny()

    state = model.state_dict()

    for key, value in state.items():
        assert isinstance(value, np.ndarray), (
            f"state_dict()[{key!r}] is {type(value).__name__}; it must be a plain ndarray, or a "
            f"saved checkpoint drags the autograd graph along with it"
        )


def test_state_dict_roundtrip(rng):
    """Round-trip through ``np.savez`` and back, bitwise."""
    model = Tiny()
    original = model.state_dict()

    buffer = io.BytesIO()
    np.savez(buffer, **original)
    buffer.seek(0)
    reloaded = dict(np.load(buffer))

    fresh = Tiny()
    fresh.load_state_dict(reloaded)

    after = fresh.state_dict()
    assert sorted(after) == sorted(original), (
        f"keys changed across the round trip: {sorted(original)} -> {sorted(after)}"
    )
    for key in original:
        np.testing.assert_array_equal(
            after[key],
            original[key],
            err_msg=f"{key} differs after save and load; a checkpoint must be bitwise exact, "
            f"because 'almost' means a reloaded model scores differently from the saved one",
        )


def test_load_state_dict_strict_names_the_missing_keys():
    """Silence here gives you a randomly-initialised layer and a mystery.

    The exception *type* is not asserted, because ``SPEC.md`` does not fix it -- KeyError,
    ValueError and RuntimeError are all defensible. What is asserted is the part the spec does
    fix: the message has to name the key that is missing, or it does not help whoever hits it.
    """
    model = Tiny()
    state = model.state_dict()
    dropped = next(iter(state))
    del state[dropped]

    with pytest.raises(Exception) as caught:
        model.load_state_dict(state, strict=True)

    message = str(caught.value)
    assert dropped in message, (
        f"strict load raised {type(caught.value).__name__}({message!r}) without naming the "
        f"missing key {dropped!r}. An error a user cannot act on is barely better than none."
    )


def test_load_state_dict_non_strict_tolerates_a_missing_key():
    """The escape hatch has to exist, for fine-tuning a partially matching checkpoint."""
    model = Tiny()
    state = model.state_dict()
    del state[next(iter(state))]

    model.load_state_dict(state, strict=False)
