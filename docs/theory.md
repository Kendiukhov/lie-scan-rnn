# Theory and convention audit

This note fixes the group/action convention used by the code and manuscript. It is intentionally
more explicit than the main paper so that every order and frame transformation can be checked.

## `SE(2)` representation

A planar rigid motion is `g = (R, u)`, where `R` is a two-dimensional rotation and `u` is a
translation. It acts on a column-vector point as `g x = R x + u`. Composition and inversion are

```text
(R2, u2)(R1, u1) = (R2 R1, u2 + R2 u1),
(R, u)^-1         = (R^T, -R^T u).
```

The code stores `(cos(theta), sin(theta), ux, uy)` and implements `compose(left, right)` as
`left @ right`, so `right` acts first. For a scalar image field, the induced action is
`[rho(g) f](x) = f(g^-1 x)`.

A twist `xi = (omega, vx, vy)` is represented by

```text
hat(xi) = [[0, -omega, vx],
           [omega, 0, vy],
           [0, 0, 0]].
```

Its matrix exponential has rotation `R(omega)` and translation `V(omega) v`, where

```text
V(omega) = sinc(omega) I + ((1-cos(omega))/omega) [[0,-1],[1,0]].
```

The implementation uses Taylor branches near zero. It never approximates a long product by
repeatedly taking a logarithm.

## Temporal links and ordered scan

Let `a_t` transport the state from frame `t-1` to frame `t` in world coordinates:

```text
p_t = a_t p_(t-1) = a_t a_(t-1) ... a_1 p_0.
```

For two chronological trajectory blocks, define `A diamond B = B A`. This operation is
associative because

```text
(A diamond B) diamond C = C B A = A diamond (B diamond C),
```

but it is generally not commutative. An inclusive prefix scan under `diamond` therefore computes
every ordered prefix. The reference Hillis-Steele implementation has logarithmic dependency depth
and `O(T log T)` work; a work-efficient tree scan would have `O(T)` work and `O(log T)` span.

## Time-varying frame changes

A time-varying change of coordinates is a path `q_0, ..., q_T`. Node states and the link connecting
two nodes transform at both endpoints:

```text
x'_t = rho(q_t) x_t,
a'_t = q_t a_t q_(t-1)^-1.
```

The second formula is called *temporal gauge covariance* here: “gauge” means a freely chosen local
coordinate frame, and the law states how an edge changes when its source and target frames change.
It telescopes without any commutation assumption:

```text
p'_t = (q_t a_t q_(t-1)^-1) ... (q_1 a_1 q_0^-1) p'_0
     = q_t p_t,                         when p'_0 = q_0 p_0.
```

The unit tests check this identity to floating-point tolerance for continuous `SE(2)` and bit for
bit for the exact finite group `C4 semidirect Z_N^2`.

## Conditional path-equivariant recurrence

Suppose `Phi` is jointly equivariant:

```text
Phi(rho_X(g) x, rho_H(g) z) = rho_H(g) Phi(x, z).
```

Then the transported recurrence

```text
h_t = Phi(x_t, rho_H(a_t) h_(t-1))
```

satisfies `h'_t = rho_H(q_t) h_t` under the node and link transformation laws above. The proof is
one induction step:

```text
rho(a'_t) h'_(t-1)
= rho(q_t a_t q_(t-1)^-1) rho(q_(t-1)) h_(t-1)
= rho(q_t) rho(a_t) h_(t-1),
```

after which joint equivariance of `Phi` applies.

This statement is conditional on correct or covariant links. A learned image-pair estimator is not
automatically covariant, and an untextured or symmetric image may not identify a unique link. The
completed evidential sequence experiment therefore reports supplied links only. The planned full-scale,
evidential learned-link tier was not run with a gate-approved encoder because its encoder failed the
prespecified position-robustness calibration gate. A retained gate-bypassing smoke run is disclosed
as non-evidential plumbing output.

## A scan-parallel recurrent layer

A restricted but useful recurrent map is

```text
h_t = alpha_t rho(a_t) h_(t-1) + b_t,
```

where `alpha_t` is an invariant gate and `b_t` is an equivariant input injection. Represent a step
by the affine map `m_t = (alpha_t, a_t, b_t)`. Chronological composition is

```text
m_2 o m_1 = (
  alpha_2 alpha_1,
  a_2 a_1,
  alpha_2 rho(a_2) b_1 + b_2
).
```

This operator is associative because it is ordinary function composition, so all hidden states can
be scanned. An arbitrary pointwise nonlinearity inside each temporal step does not remain in this
finite-dimensional affine family; nonlinearities can instead be applied between stacked scan
layers. The repository tests the generic affine scan and describes pose-only scan results as pose
integration, not as parallelization of an arbitrary nonlinear RNN.

## Why additive channels lose order

For a rotation `R_theta = (R_theta, 0)` and translation `T_v = (I, v)`,

```text
R_theta T_v = (R_theta, R_theta v),
T_v R_theta = (R_theta, v).
```

Their endpoint separation is `||R_theta v - v||`; at 90 degrees it is `sqrt(2) ||v||`. In Lie
algebra coordinates,

```text
[(omega, v), (omega', v')] = (0, omega J v' - omega' J v).
```

Summing twists discards this bracket and is invariant to permutation. The commutator word
`R T R^-1 T^-1` has zero additive twist sum but a nonidentity group endpoint. This is a strict
separation only from additive/factorized methods: a GRU or channel-mixing model can learn order
sensitivity and is evaluated empirically rather than ruled out by theorem.

## What “exact” means

Algebraically exact under stated inputs:

- closure, order sensitivity, and associativity of group composition;
- equality of serial and tree-structured ordered products in exact arithmetic;
- the telescoping time-varying frame-change law; and
- integration of supplied piecewise-constant group increments.

Not exact:

- link estimates inferred from images;
- continuous-time integration when velocity varies within a sampling interval;
- equality of different floating-point reduction trees;
- bilinear image rotation/translation, cropping, or padding; and
- statistical generalization to held-out orders, velocities, or lengths.

`SE(2)` has no natural positive-definite bi-invariant metric, so the experiments do not hide an
arbitrary radians-to-distance scale in one “geodesic error.” Rotation, translation, and landmark
errors are reported separately.

## Relation to FERNN and other Lie scans

FERNN lifts a hidden field over a finite bank of constant one-parameter generators and shifts the
flow index. Its exact construction concerns a fixed flow; its experiments also include a random
mid-sequence velocity switch on Moving KTH and channel mixing on bouncing Translating MNIST. The
paper mentions BCH for a nonabelian generator-index convolution, but does not give the arbitrary
per-step two-endpoint link law used here. Lie-Scan instead represents each temporal edge directly in
the group, preserving its order and avoiding activation growth with flow-bank size. The tradeoff is
explicit: it needs a supplied or estimated transition, whereas FERNN can process an unknown
constant velocity through its bank without motion labels.

Group-valued and semidirect scans also appear in MapFormer, Poisson-algebraic scans, and 2026
Koopman/Euler-Poincare dynamics models. This project does not claim to invent group composition or
parallel prefix evaluation. Its contribution is a controlled exact-link benchmark, a two-endpoint
frame-law audit, a separate raster stress test, and a disclosed visual calibration failure. It does
not claim a successful visual recurrent realization.
