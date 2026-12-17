# How it works

This page explains the two kernels behind [`sig`](@ref) and its gradient: the Horner
update used in the forward pass, and the reversible backward pass.

**Setting.** A path ``x_1, \dots, x_N \in \mathbb{R}^D`` is treated as piecewise linear,
with increments ``z_j = x_{j+1} - x_j``, ``j = 1, \dots, n``, ``n = N - 1``. Signatures live
in the truncated tensor algebra ``T^{(M)}(\mathbb{R}^D) = \bigoplus_{k=0}^M (\mathbb{R}^D)^{\otimes k}``.
``S_k`` denotes the level-``k`` component of ``S``. Level-``k`` coefficients are indexed by
words ``w = w_1 \dots w_k`` over ``\{1, \dots, D\}``, and in memory the last letter varies
fastest.

## The Horner update

The signature of one linear segment with increment ``z`` is the truncated exponential
``\exp(z) = \sum_{l=0}^M z^{\otimes l} / l!``. Chen's identity glues segments together:
``S_j = S_{j-1} \otimes \exp(z_j)``, with ``S_0 = 1``. Level ``k`` of the product is

```math
(S \otimes \exp z)_k = \sum_{i=0}^k S_i \otimes \frac{z^{\otimes (k-i)}}{(k-i)!}
  = S_k + S_{k-1} \otimes z + S_{k-2} \otimes \frac{z \otimes z}{2!} + \dots + \frac{z^{\otimes k}}{k!}.
```

Read this as a polynomial in ``z``, where "multiply by ``z``" always means appending ``z``
on the right. Horner's rule factors out one ``\otimes z`` at a time, as Signatory does
(Kidger and Lyons, 2021, Section 4.1):

```math
(S \otimes \exp z)_k = S_k + \Big( S_{k-1} + \Big( S_{k-2} + \Big( \cdots
  \Big( S_1 + \frac{z}{k} \Big) \otimes \frac{z}{k-1} \cdots \Big) \otimes \frac{z}{2} \Big) \Big) \otimes z .
```

Following ``S_i`` outwards, it collects the factors
``\frac{z}{k-i} \cdot \frac{z}{k-i-1} \cdots \frac{z}{1} = z^{\otimes (k-i)} / (k-i)!``, as required.
As a recursion, for each ``k = M, \dots, 2``:

```math
v_1 = \frac{z}{k}, \qquad u_i = v_i + S_i, \qquad v_{i+1} = c_i \, u_i \otimes z, \qquad
c_i = \frac{1}{k-i}, \qquad i = 1, \dots, k-1, \qquad S_k \mathrel{+}= v_k ,
```

followed by ``S_1 \mathrel{+}= z``.

- **Cost.** ``v_{i+1}`` has ``D^{i+1}`` entries, so chain ``k`` costs about ``D^k``
  multiply-adds, and a whole step about ``D^M (D/(D-1))^2``: ``O(N D^M)`` for the path.
  Forming each term ``S_i \otimes z^{\otimes(k-i)}`` separately costs about ``k D^k`` per
  level, so Horner saves a factor of about ``M`` and never forms ``\exp(z)``.
- **In place.** Level ``k`` only reads ``S_1, \dots, S_{k-1}``, which must still hold their
  old values. Updating levels from ``k = M`` down to ``1`` guarantees this, so no copy of
  ``S`` is needed.

## The reversible backward pass

The forward pass is a chain of maps ``S_j = \Phi_{z_j}(S_{j-1})`` with
``\Phi_z(S) = S \otimes \exp(z)``, and the loss is ``L(S_n)``. With
``G_j = \partial L / \partial S_j``, the chain rule gives

```math
G_{j-1} = \Big(\frac{\partial \Phi}{\partial S}\Big)^{\!T} G_j, \qquad
\bar z_j = \Big(\frac{\partial \Phi}{\partial z}\Big)^{\!T} G_j ,
```

both evaluated at ``(S_{j-1}, z_j)``. Generic reverse-mode AD stores every intermediate
signature, at a cost of ``O(N D^M)`` memory.

### Rebuild instead of storing

Signatures form a group: ``\exp(z) \otimes \exp(-z) = 1``, also after truncation. Hence

```math
S_{j-1} = S_j \otimes \exp(-z_j) = \Phi_{-z_j}(S_j),
```

the same Horner update with ``-z``. Walking backwards from ``S_n``, each earlier signature
is rebuilt just in time. This is Reizenstein's method (thesis, 2019, Section 4.9.3), also
used by Signatory and pySigLib. Only one signature and one cotangent are alive at once, so memory
is ``O(D^M)``, independent of ``N``.

### Transposing the Horner chain

View a level-``(i+1)`` tensor as a ``D^i \times D`` matrix: rows are indexed by the first
``i`` letters of the word, columns by the last letter. A chain step is then an outer
product, ``V_{i+1} = c_i \, u_i \, z^T``, and its transposes are matrix–vector products:

```math
\bar u_i = c_i \, \bar V_{i+1} \, z \quad \text{(to the prefix)}, \qquad
\bar z \mathrel{+}= c_i \, \bar V_{i+1}^T \, u_i \quad \text{(to the increment)}.
```

Since ``u_i = v_i + S_i``, the same ``\bar u_i`` is added to ``G_i`` and passed down as
``\bar v_i``. Chain ``k`` starts from ``\bar V_k = G_k``; its innermost step ``v_1 = z/k``
contributes ``\bar v_1 / k`` to ``\bar z``, and the level-1 update contributes ``G_1``.

For one path step, with ``S = S_{j-1}`` already rebuilt and ``G = G_j``:

1. ``\bar z \leftarrow G_1``.
2. For ``k = 2, \dots, M`` (increasing):
   1. recompute ``u_1, \dots, u_{k-1}`` of chain ``k`` from ``S`` and ``z``;
   2. for ``i = k-1, \dots, 1``: ``\bar u_i = c_i \bar V_{i+1} z``,
      ``\bar z \mathrel{+}= c_i \bar V_{i+1}^T u_i``, ``G_i \mathrel{+}= \bar u_i``,
      ``\bar v_i = \bar u_i``;
   3. ``\bar z \mathrel{+}= \bar v_1 / k``.
3. On exit ``G = G_{j-1}``. Finally ``\bar x_{j+1} \mathrel{+}= \bar z`` and
   ``\bar x_j \mathrel{-}= \bar z``, because ``z_j = x_{j+1} - x_j``.

Chain ``k`` reads ``G_k`` and only writes to levels below ``k``, and level ``k`` receives
contributions only from chains above ``k``. Processing ``k`` in increasing order (the
mirror of the forward pass) therefore lets ``G`` be updated in place.

### Cost and accuracy

Per path step: about one Horner update to rebuild ``S_{j-1}``, one to recompute the
``u_i``, and about two for the transposed chain, so roughly four forward steps in total.
The hot loop does not allocate.

The price of rebuilding is rounding drift: each ``\otimes \exp(-z)`` adds a little error,
growing with ``N`` and the size of the increments. In practice it is small: rewinding a
10 000-step path with unit-scale increments (``D = 4``, ``M = 5``) returns to the unit
tensor within ``1.3 \cdot 10^{-10}``.

## The Legendre moment scan

The Horner update streams every top-level coefficient once per segment, so at large
``D^M`` it is bound by memory traffic. For such shapes [`sig`](@ref) and its gradient
instead compute levels ``a, \dots, M`` as a few matrix products over the segments.
The method is Shmelev and Salvi's (2026, Sections 2.2 to 2.4), the Legendre form of
their prefix-suffix algorithm, as pySigLib runs it for `method="ps"`. The derivation
below is ours.

**Split at one letter.** Fix ``a = \lfloor M/2 \rfloor``. Inside segment ``i``, with
increment ``v = z_i`` and ``s \in [0, 1]``, let ``P_h(s)`` and ``Q_u(s)`` be the
signatures of the path before and after the point ``s``: polynomials in ``s``, with
``P_{hc}' = v^c P_h`` and ``Q_{cu}' = -v^c Q_u``. Conditioning on the time of a word's
``a``-th letter gives, exactly,

```math
S^w = \sum_i v_i^{w_a} \int_0^1 P_{w_1 \cdots w_{a-1}}(s) \, Q_{w_{a+1} \cdots w_k}(s) \, ds .
```

**Legendre expansion.** Expanding the integral of a product in shifted Legendre
polynomials and integrating by parts ``r`` times (Rodrigues' formula) gives
``\int_0^1 f g = \sum_r (2r+1) \big(\tfrac{r!}{(2r+1)!}\big)^2 E_r[f^{(r)}] \, E_r[g^{(r)}]``,
where ``E_r`` is the mean under a ``\mathrm{Beta}(r+1, r+1)`` weight. Each derivative
strips a letter next to ``w_a``, so

```math
S^w = \sum_i \sum_{r=0}^{\min(a-1, \, k-a)} \kappa_r \,
  E_r\big[P_{w_1 \cdots w_{a-1-r}}\big]
  \Big( \prod_{j=a-r}^{a+r} v_i^{w_j} \Big)
  E_r\big[Q_{w_{a+r+1} \cdots w_k}\big], \qquad
\kappa_r = \prod_{s=1}^{r} \frac{-1}{4(2s-1)(2s+1)} .
```

Mode ``r = 0`` is the segment's average prefix times its average suffix; modes
``r \ge 1`` correct for the curvature of both inside the segment, and the sum ends
because the polynomials have finite degree. The centre ``\prod v^{w_j}`` depends only
on the multiset of its ``2r+1`` letters, so mode ``r`` needs
``\binom{D+2r}{2r+1}`` centres, not ``D^{2r+1}``.

**Moments by scans.** All the ``E_r[P_h]``, for every segment, follow from the shorter
words: for ``w = g c' c``,

```math
E_0[P_w]_i = \sum_{j<i} v_j^c \, E_0[P_{g c'}]_j + \frac{v_i^c}{2} E_0[P_{g c'}]_i
  - \frac{v_i^{c'} v_i^c}{12} E_1[P_g]_i , \qquad
E_r[P_w] = E_{r-1}[P_w] - \frac{v^{c'} v^c \, E_{r+1}[P_g]}{4(2r+1)(2r+3)} ,
```

a prefix sum along the path and a recursion between modes, both from integrations by
parts against the Beta weights; one-letter words average to the segment's midpoint.
The suffixes are the mirror image, with sums running backwards.

**The products.** For each mode ``r``, stacking ``E_r[P_h] \cdot \kappa_r \prod v``
over (head word, centre multiset) as rows and ``E_r[Q_u]`` over every tail word of
length ``0, \dots, M-a-r`` as columns, one matrix product over the segments serves all
levels ``a, \dots, M`` at once. Each word then sums its entries over the modes. At
``D = 5``, ``M = 6`` the products are ``125 \times 156``, ``175 \times 31`` and
``126 \times 6``: about 25 700 multiply-adds per segment, as many as Horner, but at
the speed of a matrix product. Levels below ``a`` are totals of the prefix scan.
Segments are taken 128 at a time.

**Gradient.** The cotangent of each word is spread back onto the entries of the
products it was summed from; each product's adjoint is two products of the same size;
then the adjoints of the centres and of the scans (prefix sums in the other direction)
lead to the increments. Everything is recomputed from the path, and memory is a few
hundred numbers per segment.

**Where it is used.** Where it measured faster than the Horner code (Ryzen 7 4800HS,
1 thread, OpenBLAS, ``N = 1000``, 32 paths): for ``M \ge 4`` and ``D^M \ge 512`` when
paths are computed one at a time (one path, or a batch in Float64 with ``D > 10``: at
``D = 16``, ``M = 4``, 1.8× forward, 2.7× reverse); with the SIMD lanes, forward from
``D^M \ge 10^4`` (``D = 5``, ``M = 6``: 51 vs 81 ms) and reverse from ``D^M \ge 15\,000``
in Float64 and ``50\,000`` in Float32. Below these the lanes are faster.

## Log-signatures

[`logsig`](@ref) computes the signature ``S``, its tensor logarithm, and then the
requested coordinates:

```math
\log S = \sum_{k=1}^{M} \frac{(-1)^{k+1}}{k} X^k, \qquad X = S - 1 .
```

Since ``X`` has no level-0 term, ``X^k`` vanishes below level ``k``, so each power is
computed only from level ``k`` up.

**Coordinates.** For a Lyndon word ``w`` with standard factorisation ``w = uv`` (``v``
the longest proper Lyndon suffix), the Lyndon basis element is the bracket
``P_w = [P_u, P_v] = P_u P_v - P_v P_u``, with ``P_a = a`` for letters.
``P_w`` equals ``w`` plus lexicographically larger words of the same length, so the
matrix ``L_{uw}`` (the coefficient of the Lyndon word ``u`` in ``P_w``) is unit lower
triangular (Reutenauer, 1993), the system iisignature solves too (Reizenstein and Graham,
2020, Section 5.1). If ``u`` are the coefficients of ``\log S`` at the Lyndon words
(`coords=:words`) and ``\ell`` its Lyndon-basis coordinates (`coords=:lyndon`), then
``u = L \ell``.

``L`` is block diagonal by level and very sparse (``P_w`` has at most ``2^{|w|-1}``
terms), so [`prepare`](@ref) stores it as a sparse matrix built directly from integer
word indices, and ``\ell = L^{-1} u`` is a sparse forward substitution. At ``d = 16``,
``m = 4`` (17 816 Lyndon words) the matrix has about 21 000 nonzeros.

**Gradient.** The reverse pass runs the same steps backwards:

1. `:lyndon`: ``\bar u = L^{-T} \bar \ell`` (sparse back substitution); `:words`:
   ``\bar u = \bar y``. Scatter ``\bar u`` to the Lyndon-word positions of a tensor
   ``\bar G = \partial L / \partial \log S`` (for `:expanded`, ``\bar G = \bar y``).
2. Reverse the power series, with ``P_k = X^k``: start from
   ``\bar P_M = c_M \bar G`` and for ``k = M, \dots, 2``
   ```math
   \bar P_{k-1} = c_{k-1} \bar G + \bar P_k \triangleleft X, \qquad
   \bar X \mathrel{+}= P_{k-1} \triangleright \bar P_k ,
   ```
   where ``(\bar P \triangleleft X)(u) = \sum_v \bar P(uv) X(v)`` and
   ``(P \triangleright \bar P)(v) = \sum_u P(u) \bar P(uv)``; finally
   ``\bar X \mathrel{+}= \bar P_1``. Only the ``M - 1`` powers are stored.
3. ``\bar S = \bar X`` goes into the reversible signature backward pass above.

The forward pass of the `rrule` keeps the signature so step 3 does not recompute it.

## Signature kernels

[`sig_kernel`](@ref) without a level computes the untruncated kernel
``k(x, y) = \sum_{k \ge 0} \langle S_k(x), S_k(y) \rangle``. As a function of the two end
times, ``K(s, t) = \langle S(x)_{[0,s]}, S(y)_{[0,t]} \rangle`` solves the Goursat problem
(Salvi et al., 2021)

```math
\frac{\partial^2 K}{\partial s \, \partial t} = \langle \dot x(s), \dot y(t) \rangle \, K,
\qquad K(0, \cdot) = K(\cdot, 0) = 1 .
```

For piecewise-linear paths ``\langle \dot x, \dot y \rangle`` is constant on each cell
of the grid of path points, equal to ``c = \langle \Delta x_p, \Delta y_q \rangle``.
Each increment is split into ``2^\lambda`` pieces (`dyadic_order` ``= \lambda``), the
refinement of Salvi et al., so a refined cell carries ``c / 4^\lambda``, and the explicit
second-order scheme of Day (1966) and Wazwaz (1993), as in sigkernel and as written out by
Shmelev and Salvi (2025, eq. 1), is

```math
K_{i+1,j+1} = (K_{i+1,j} + K_{i,j+1}) \Big(1 + \frac{c}{2} + \frac{c^2}{12}\Big)
  - K_{i,j} \Big(1 - \frac{c^2}{12}\Big).
```

The error falls by about 4 per refinement. The cost is ``O(N M d)`` for the inner
products plus ``O(N M 4^\lambda)`` for the grid, independent of any truncation level.

**Static kernels.** With a kernel ``\kappa`` on points in place of the dot product
(`static_kernel`, e.g. [`RBFKernel`](@ref)), the PDE is that of the paths lifted into
the feature space of ``\kappa`` (Király and Oberhauser, 2019), and a cell carries the
second difference of ``\kappa`` over its corners (Salvi et al., 2021, Section 2.2),

```math
c = \kappa(x_{p+1}, y_{q+1}) - \kappa(x_{p+1}, y_q) - \kappa(x_p, y_{q+1}) + \kappa(x_p, y_q),
```

which for ``\kappa(a, b) = \langle a, b \rangle`` is ``\langle \Delta x_p, \Delta y_q \rangle``
again (that case is computed from the increments directly, which avoids cancellation
between large point values). Under refinement a sub-cell carries ``c / 4^\lambda``,
as in sigkernel and pySigLib. The gradient adds the chain rule through ``\kappa``:
for a kernel of ``d^2 = |a - b|^2``, ``\partial \kappa / \partial a = 2 \kappa'(d^2) (a - b)``.

**Gram matrices.** Along a grid row each cell needs the one before it, a serial chain
that leaves the CPU waiting on latency. [`sig_gram`](@ref) therefore solves 16 pairs
side by side, one per SIMD lane. A group shares its ``x`` path, so the inner products of
all its pairs are one matrix product. The one-batch form computes only ``a \le b``.

**Batches of pairs.** [`sig_kernel`](@ref) on two batches solves its pairs the same
way, up to 16 per group, each lane its own pair. A grid column is swept along the
shorter path, so it stays in the L1 cache. The cell coefficients are computed inside
the sweep of the column's first refinement. The gradient keeps each group's grid and
runs the adjoint below lane by lane in the same way.

**Float32.** All these solvers, on the CPU and the GPU, run the scheme in increment
form. With ``A = 1 + \alpha`` and ``B = 1 - \beta``, the sweep carries the difference
``R = K_{i+1,j+1} - K_{i+1,j}`` along the row,
```math
R \leftarrow R + (K_{i,j+1} + K_{i+1,j}) \, \alpha + K_{i,j} \, \beta, \qquad
K_{i+1,j+1} = K_{i+1,j} + R,
```
so each grid value is rounded once per cell and ``A``, ``B`` are never rounded near 1,
which would lose most of the digits of a small ``c``, an error then repeated over the
``4^\lambda`` sub-cells that share it. The adjoint carries the corresponding difference
of cotangents. Accumulating in Float64 would not help: the error comes from the
recurrence's own rounding. Measured against Float64 on the same rounded inputs
(Brownian paths, ``d = 3``, 2026-12-16), the Float32 kernel is off by about
``2 \times 10^{-7}`` at ``N = 64`` and ``10^{-6}`` at ``N = 1000``, ``4 \times 10^{-7}``
with ``\lambda = 2``, the same as pySigLib; gradients alike. The signature's reverse
pass likewise sums each level's contribution to an increment's cotangent on its own
before adding them up: the `sig` gradient at ``N = 200``, ``d = 3``, ``m = 6`` is off by
``8 \times 10^{-7}`` (pySigLib ``7 \times 10^{-7}``).

**Gradient.** The adjoint runs the recurrence backwards over the stored grid, exact for
the discrete scheme rather than an adjoint PDE, as in pySigLib (Shmelev and Salvi, 2025,
Section 3.4): each cell
sends ``\bar K_{i+1,j+1}`` times the coefficients to its three predecessors, and
``\bar K_{i+1,j+1} \, \partial K_{i+1,j+1} / \partial c`` to the cell's inner product
``\bar c``. Then ``\overline{\Delta x} = \bar C \, \Delta Y`` and
``\overline{\Delta y} = \bar C^T \Delta X``. Memory is one grid per thread, not one per pair.

The truncated kernel `sig_kernel(x, y, m)` is ``1 + \langle \text{sig}(x, m), \text{sig}(y, m) \rangle``,
and `sig_gram(X, Y, m)` is one matrix product of batched signatures; their gradients
come from the rules for [`sig`](@ref).

The works cited here are listed in full under [References](@ref).
