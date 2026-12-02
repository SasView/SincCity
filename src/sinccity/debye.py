r"""Debye sums for a set of point scatterers.

Every kernel computes the same quantity:

$$
D(q) = \sum_j \sum_k w_j w_k \operatorname{sinc}(q r_{jk}), \qquad
w_j = b_j - \rho v_j, \qquad \operatorname{sinc} x = \frac{\sin x}{x}
$$

for scattering lengths $b$ (Å), volumes $v$ (Å³) and a solvent SLD
$\rho$ (Å⁻²), at positions in Å. ``debye_pairs`` enumerates pairs and works
for any point set. The spectrum builders first collect the pairs into a
``DistanceSpectrum``, a list of distances with the weights b·b, b·v and
v·v kept apart, so another solvent costs only the sinc sums:

- ``spectrum_lattice``: the autocorrelation of weight grids, exact for points
  on a lattice and fast for large grids.
- ``spectrum_histogram``: pairs counted by distance in bins of a given width,
  for any point set (coords2sans's pass).
- ``spectrum_ausaxs``: the same histogram for one solvent, counted by the
  multithreaded C++ pair loop of the optional pyAUSAXS package.
- ``spectrum_radial``: each point's distance from a centre, the squared
  orientation-averaged amplitude ⟨A⟩², exact only for spherically symmetric
  structures (SasView's ``is_avg``). Its ``amplitude`` is the ⟨F(q)⟩ that
  β(q) = ⟨F⟩² / D(q) needs, exact for any structure.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

#: Pairs per block. Small blocks stay in cache; larger ones were measured slower.
PAIR_BLOCK_ELEMENTS = 50_000

#: Pairs per block of the histogram pass: one matrix product of about this size.
HISTOGRAM_BLOCK_PAIRS = 1_000_000

#: Largest zero-padded grid the lattice path will allocate, in cells. A cell
#: count, not a memory budget: at the cap the transforms, the lag key and the
#: inverse-FFT temporaries peak near 400 MB (measured: 380 MiB for a 100³ grid).
LATTICE_MAX_CELLS = 8_000_000

#: The oldest pyAUSAXS whose histogram of weighted arrays has been checked here.
AUSAXS_MIN_VERSION = (1, 3, 8)

#: pyAUSAXS counts pairs in single precision: the absolute error of its D(q)
#: is near 1e-8 of (Σ|w|)² (measured near a match point), allowed for tenfold.
AUSAXS_PRECISION = 1e-7


class CalculationInterrupted(Exception):
    """Raised when a progress callback asks a running calculation to stop."""


def _sinc_sum(q: np.ndarray, r: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return ``sum(weight * sin(q r) / (q r))`` for every q, with sinc(0) = 1.

    Pairs at r = 0 and q values of 0 contribute their full weight. The two
    buffers are reused across q, so memory does not grow with len(q).
    """
    out = np.empty(q.size)
    at_zero = r == 0
    flat = weight[at_zero].sum()
    r, weight = r[~at_zero], weight[~at_zero]
    total = weight.sum()
    qr = np.empty_like(r)
    s = np.empty_like(r)
    for i, qi in enumerate(q):
        if qi == 0:
            out[i] = flat + total
            continue
        np.multiply(r, qi, out=qr)
        np.sin(qr, out=s)
        s /= qr
        out[i] = flat + np.dot(weight, s)
    return out


@dataclass(frozen=True, eq=False)
class DistanceSpectrum:
    r"""The part of a Debye sum that does not depend on q or the solvent.

    Attributes:
        r: Distances, Å; only those with a non-zero component.
        components: ``(3, n)``: the summed pair weights $bb$, $bv$ and $vv$ at
            each distance, so that
            $D = \sum_r (bb - 2 \rho\, bv + \rho^2 vv) \operatorname{sinc}(q r)$.
            For a squared spectrum ``(2, n)``: $b$ and $v$ at each distance, so
            that $D = \left(\sum_r (b - \rho v) \operatorname{sinc}(q r)\right)^2$.
        squared: Which of the two forms.
    """

    r: np.ndarray
    components: np.ndarray
    squared: bool = False

    def debye(self, q, rho: float) -> np.ndarray:
        """D(q) at a solvent SLD *rho* in Å⁻²."""
        if self.squared:
            return self.amplitude(q, rho) ** 2
        bb, bv, vv = self.components
        return _sinc_sum(np.asarray(q, dtype=float), self.r, bb - 2 * rho * bv + rho**2 * vv)

    def amplitude(self, q, rho: float) -> np.ndarray:
        r"""The orientation-averaged amplitude $\sum_r (b - \rho v) \operatorname{sinc}(q r)$, Å.

        Raises:
            ValueError: For a pair spectrum, which holds no amplitude.
        """
        if not self.squared:
            raise ValueError('Only a squared (radial) spectrum has an amplitude.')
        b, v = self.components
        return _sinc_sum(np.asarray(q, dtype=float), self.r, b - rho * v)


def _occupied(r: np.ndarray, components: np.ndarray, keep=None) -> DistanceSpectrum:
    """A pair spectrum without the distances no pair contributes to."""
    keep = np.any(components != 0, axis=0) if keep is None else keep
    return DistanceSpectrum(r[keep], components[:, keep])


def debye_pairs(
    q,
    xyz,
    w,
    *,
    block: int | None = None,
    progress: Callable[[float], bool | None] | None = None,
) -> np.ndarray:
    """Exact Debye sum by enumerating the upper triangle of pairs.

    Args:
        q: Momentum transfers, 1/Å, any values >= 0.
        xyz: Positions, shape (N, 3), Å.
        w: Weights, shape (N,).
        block: Rows per block. Defaults to a size that keeps each pair buffer
            near ``PAIR_BLOCK_ELEMENTS``.
        progress: Called with the completed fraction after each block. A
            return value of True stops the sum with ``CalculationInterrupted``.
    """
    q = np.asarray(q, dtype=float)
    xyz = np.asarray(xyz, dtype=float)
    w = np.asarray(w, dtype=float)
    n = w.size
    result = np.full(q.size, float(np.dot(w, w)))  # self terms, r = 0
    if n < 2:
        return result
    block = max(1, block or PAIR_BLOCK_ELEMENTS // n)
    total_pairs = n * (n - 1) / 2
    done = 0
    for start in range(0, n - 1, block):
        stop = min(start + block, n - 1)
        rows = np.arange(start, stop)
        cols = np.arange(start + 1, n)
        upper = cols[None, :] > rows[:, None]
        delta = xyz[rows][:, None, :] - xyz[cols][None, :, :]
        r = np.sqrt(np.einsum('ijk,ijk->ij', delta, delta))[upper]
        weight = (w[rows][:, None] * w[cols][None, :])[upper]
        result += 2.0 * _sinc_sum(q, r, weight)
        done += weight.size
        if progress is not None and progress(done / total_pairs):
            raise CalculationInterrupted('Debye sum stopped by the progress callback.')
    return result


def lattice_cells(shape) -> int:
    """Cells in the zero-padded grid ``spectrum_lattice`` allocates for *shape*."""
    return int(np.prod([2 * n - 1 for n in shape]))


def spectrum_lattice(grid_b, grid_v, step) -> DistanceSpectrum:
    r"""The exact spectrum of weights on a rectangular lattice.

    On a lattice every pair displacement is an integer vector $\Delta$, so the
    pair weights are correlations of two grids, such as

    $$
    C_{bv}(\Delta) = \sum_x b(x)\, v(x + \Delta), \qquad
    D(q) = \sum_\Delta \left[C_{bb} - 2 \rho\, C_{bv} + \rho^2 C_{vv}\right](\Delta)
    \operatorname{sinc}(q |\Delta|)
    $$

    Lags are grouped by the exact integer key $(|i|, |j|, |k|)$, so no
    floating-point rounding enters the grouping. A lag that some pair of
    occupied sites has gets $C_{vv}$ of at least the smallest volume squared,
    far above the FFT noise of the empty lags, which are dropped.

    Args:
        grid_b: Scattering lengths on the grid, shape (nx, ny, nz); empty sites hold 0.
        grid_v: Volumes on the same grid; positive at every occupied site.
        step: Lattice steps along x, y and z, Å.

    Raises:
        ValueError: If no site has a positive volume, or a site with a
            scattering length has none.
    """
    grid_b = np.asarray(grid_b, dtype=float)
    grid_v = np.asarray(grid_v, dtype=float)
    if not np.any(grid_v > 0) or np.any((grid_b != 0) & (grid_v <= 0)):
        raise ValueError('Every occupied lattice site needs a positive volume.')
    shape = grid_b.shape
    padded = [2 * n - 1 for n in shape]
    fb, fv = (np.fft.rfftn(g, s=padded, axes=(0, 1, 2)) for g in (grid_b, grid_v))

    # Index i of a padded axis of length m = 2n - 1 holds lag i for i < n and
    # lag i - m above that; only |lag| matters for the distance.
    lags = [np.minimum(np.arange(m), m - np.arange(m)) for m in padded]
    key = (
        lags[0][:, None, None] * (shape[1] * shape[2])
        + lags[1][None, :, None] * shape[2]
        + lags[2][None, None, :]
    ).ravel()
    summed = np.array(
        [
            np.bincount(
                key,
                weights=np.fft.irfftn(a * c.conj(), s=padded, axes=(0, 1, 2)).ravel(),
                minlength=int(np.prod(shape)),
            )
            for a, c in ((fb, fb), (fb, fv), (fv, fv))
        ]
    )
    ix, iy, iz = np.unravel_index(np.arange(summed.shape[1]), shape)
    step = np.asarray(step, dtype=float)
    r = np.sqrt((ix * step[0]) ** 2 + (iy * step[1]) ** 2 + (iz * step[2]) ** 2)
    return _occupied(r, summed, keep=summed[2] > 0.5 * grid_v[grid_v > 0].min() ** 2)


def spectrum_histogram(
    xyz,
    b,
    v,
    bin_width: float,
    *,
    block: int | None = None,
    progress: Callable[[float], bool | None] | None = None,
) -> DistanceSpectrum:
    """The spectrum of all pairs, counted by distance rounded to *bin_width*.

    Squared distances come from a matrix product per block of rows; each
    distance is rounded to the nearest multiple of the bin, which moves a pair
    by at most bin/2, a phase error of at most q·bin/2. Only occupied bins are
    kept.

    Args:
        xyz: Positions, shape (N, 3), Å.
        b: Scattering lengths, shape (N,).
        v: Volumes, shape (N,).
        bin_width: Bin width, Å.
        block: Rows per block. Defaults to about ``HISTOGRAM_BLOCK_PAIRS`` pairs.
        progress: Called with the completed fraction after each block. A
            return value of True stops the pass with ``CalculationInterrupted``.
    """
    xyz = np.asarray(xyz, dtype=float)
    xyz = xyz - xyz.mean(axis=0)  # small coordinates keep |a|^2 + |b|^2 - 2 a.b accurate
    b = np.asarray(b, dtype=float)
    v = np.asarray(v, dtype=float)
    n = b.size
    squares = (xyz**2).sum(axis=1)
    bins = int(np.linalg.norm(np.ptp(xyz, axis=0)) / bin_width) + 2
    out = np.zeros((3, bins))
    block = max(1, block or HISTOGRAM_BLOCK_PAIRS // n)
    starts = range(0, n, block)
    total = sum((min(s + block, n) - s) * (n - s) for s in starts)
    done = 0
    for start in starts:
        stop = min(start + block, n)
        squared = (
            squares[start:stop, None] + squares[start:] - 2 * (xyz[start:stop] @ xyz[start:].T)
        )
        index = np.rint(np.sqrt(np.maximum(squared, 0)) / bin_width).astype(np.intp).ravel()
        # Pairs inside the block come in both orders; pairs with later rows
        # come once, so they count twice.
        twice = np.where(np.arange(start, n) < stop, 1.0, 2.0)
        bt, vt = b[start:] * twice, v[start:] * twice
        rows_b, rows_v = b[start:stop, None], v[start:stop, None]
        out[0] += np.bincount(index, (rows_b * bt).ravel(), bins)
        out[1] += np.bincount(index, (0.5 * (rows_b * vt + rows_v * bt)).ravel(), bins)
        out[2] += np.bincount(index, (rows_v * vt).ravel(), bins)
        done += (stop - start) * (n - start)
        if progress is not None and progress(done / total):
            raise CalculationInterrupted('Histogram pass stopped by the progress callback.')
    return _occupied(np.arange(bins) * bin_width, out)


def spectrum_radial(xyz, b, v, centre) -> DistanceSpectrum:
    r"""The squared spectrum ⟨A⟩²: each point's distance from *centre*, Å.

    The orientation-averaged amplitude about the centre $c$ is
    $A(q) = \sum_j w_j \operatorname{sinc}(q |x_j - c|)$, and $A(q)^2$ equals
    $D(q)$ only for spherically symmetric structures.
    """
    r = np.linalg.norm(np.asarray(xyz, dtype=float) - np.asarray(centre, dtype=float), axis=1)
    return DistanceSpectrum(r, np.array([b, v], dtype=float), squared=True)


def _pyausaxs():
    """The pyausaxs module, if a version this module was checked against is installed.

    Raises:
        ImportError: If pyAUSAXS is missing or older than ``AUSAXS_MIN_VERSION``.
    """
    advice = 'pip install "sinccity[ausaxs]"'
    try:
        import pyausaxs
    except ImportError as exc:
        raise ImportError(f"kernel='ausaxs' needs pyAUSAXS: {advice}") from exc
    found = getattr(pyausaxs, '__version__', '0')
    if tuple(int(part) for part in re.findall(r'\d+', found)[:3]) < AUSAXS_MIN_VERSION:
        wanted = '.'.join(map(str, AUSAXS_MIN_VERSION))
        raise ImportError(f"kernel='ausaxs' needs pyAUSAXS >= {wanted}, found {found}: {advice}")
    return pyausaxs


def ausaxs_available() -> bool:
    """Whether ``spectrum_ausaxs`` can run: pyAUSAXS is installed and recent enough."""
    try:
        _pyausaxs()
    except ImportError:
        return False
    return True


def spectrum_ausaxs(
    xyz,
    w,
    bin_width: float,
    *,
    progress: Callable[[float], bool | None] | None = None,
) -> DistanceSpectrum:
    r"""The spectrum of all pairs by distance for one solvent, counted by pyAUSAXS.

    pyAUSAXS (``pip install "sinccity[ausaxs]"``) counts the pair weights
    $w_j w_k$ in multithreaded C++, a hundred or more times faster than
    ``spectrum_histogram``; the sums over q stay here, with an exact sinc.

    Its histogram holds one weight per point, so the weights are the
    contrasts $w = b - \rho v$ of one solvent and the spectrum holds only
    $bb$ (as $ww$): its ``debye`` gives the same D(q) at any ``rho``, and
    another solvent needs another pass. The three components could come from
    three passes, but pyAUSAXS counts in single precision, and near a match
    point $D$ is a small difference of those components: tested, that is a
    thousand times less accurate than counting $w$ itself.

    Pairs are rounded to the nearest bin, as in ``spectrum_histogram``, and
    each bin sits at the mean distance of its pairs, so the phase error of a
    pair is at most q·bin/2. The single precision limits D(q) to about
    ``AUSAXS_PRECISION`` × (Σ|w|)²: where D(q) is not well above that, at
    low q near zero net contrast, use ``spectrum_histogram``.

    The bin width and the weighted-bin option are pyAUSAXS settings, global
    to the process; they are set for the pass and restored afterwards.

    Args:
        xyz: Positions, shape (N, 3), Å.
        w: Contrast weights $b - \rho v$, shape (N,), Å.
        bin_width: Bin width, Å.
        progress: Called with 1.0 after the pass, which cannot itself be
            stopped. A return value of True raises ``CalculationInterrupted``.

    Raises:
        ImportError: If pyAUSAXS is missing or too old.
    """
    ausaxs = _pyausaxs()
    xyz = np.asarray(xyz, dtype=float)
    xyz = xyz - xyz.mean(axis=0)
    x, y, z = (np.ascontiguousarray(column) for column in xyz.T)
    w = np.ascontiguousarray(w, dtype=float)

    settings = ausaxs.settings
    saved = {name: settings.get(name) for name in ('bin_width', 'weighted_bins')}
    try:
        settings.set('bin_width', repr(float(bin_width)))
        settings.set('weighted_bins', 'false')  # 'auto' may turn them on, and they are slower
        r, counts = ausaxs.create_molecule(x, y, z, w).distance_histogram_raw()
    finally:
        settings.set('bin_width', repr(float(saved['bin_width'])))
        settings.set(
            'weighted_bins', getattr(saved['weighted_bins'], 'value', saved['weighted_bins'])
        )
    if progress is not None and progress(1.0):
        raise CalculationInterrupted('pyAUSAXS pass stopped by the progress callback.')
    counts = np.asarray(counts, dtype=float)
    zero = np.zeros(counts.size)
    return _occupied(np.asarray(r, dtype=float), np.array([counts, zero, zero]))
