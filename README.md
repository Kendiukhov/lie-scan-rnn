# Lie-Scan RNN for Noncommuting Symmetries

This repository is the research artifact for **Lie-Scan RNN**, a recurrent architecture whose
state transition is an ordered product of Lie-group elements. The initial study focuses on
time-varying planar rotations and translations in the noncommutative group `SE(2)`.

The project asks one narrow question: when every local motion estimate is represented as a valid
group element, does exact ordered composition generalize to unseen motion orders, velocities, and
sequence lengths better than treating rotation and translation as independent additive flows?

The repository is under active experiment development. Final claims, commands, tables, figures,
and the paper will be added only after the pre-specified protocol in
[`docs/research_plan.md`](docs/research_plan.md) has been executed and audited.

## Method in one equation

For a local transition `a_t` and pose state `p_t`, Lie-Scan uses

```text
p_t = a_t p_{t-1} = a_t a_{t-1} ... a_1 p_0.
```

Temporal concatenation of two trajectory segments is associative even though matrix
multiplication is not commutative. All prefixes can therefore be evaluated by a parallel scan.

## Development install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
ruff check src tests
```

## Scientific scope

- The group product and its gauge-covariance identity are algebraically exact; floating-point
  evaluation is exact only to numerical precision.
- A learned image encoder is not automatically equivariant. The experiments report encoder error,
  composition error, and rasterization error separately.
- The included Hillis-Steele implementation exposes logarithmic dependency depth but performs
  `O(T log T)` work. We do not claim that it is faster than a fused serial kernel.
- This is a controlled study of compositional inductive bias, not a state-of-the-art video model.

## License

Code is released under the MIT License. MNIST remains subject to its original terms and is
downloaded at reproduction time rather than redistributed.

