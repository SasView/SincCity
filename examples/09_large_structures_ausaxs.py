"""Large off-lattice structures with the pyAUSAXS kernel.

``kernel='ausaxs'`` counts the pair histogram in the multithreaded C++ of
pyAUSAXS (``pip install "sinccity[ausaxs]"``) and keeps everything else:
the same bin, the same exact sums over q. It counts the contrasts of one
solvent, so a contrast series makes one pass per solvent. Part 1 checks it
against the NumPy histogram on a small cloud and compares the times. Part 2
runs a contrast series on a core-shell particle of 40 000 random points,
where one NumPy pass would take about a minute, and checks every curve
against the core-shell form factor. Part 3 goes to the match point, where
pyAUSAXS's single precision runs out at low q, and checks that the error
stays within the kernel's stated floor and that its note marks those q.

    python examples/09_large_structures_ausaxs.py
"""

import sys
import time

import numpy as np

import sinccity
from sinccity import GenericScatteringCalculator, Structure
from sinccity.calculator import BINNED_ACCURACY
from sinccity.debye import AUSAXS_PRECISION, ausaxs_available

sinccity.set_verbosity('quiet')
if not ausaxs_available():
    print('pyAUSAXS >= 1.3.8 is not installed: pip install "sinccity[ausaxs]"')
    sys.exit(0)

rng = np.random.default_rng(7)
R_CORE, R_OUTER = 30.0, 50.0
SLD_CORE, SLD_SHELL = 1e-6, 4e-6  # Ang^-2


def core_shell_cloud(n):
    """*n* random points filling a core-shell sphere, each with an equal share of its volume."""
    xyz = rng.normal(size=(n, 3))
    xyz *= (
        R_OUTER * rng.uniform(size=(n, 1)) ** (1 / 3) / np.linalg.norm(xyz, axis=1, keepdims=True)
    )
    sld = np.where(np.linalg.norm(xyz, axis=1) <= R_CORE, SLD_CORE, SLD_SHELL)
    return Structure.from_arrays(xyz, sld, np.full(n, 4 / 3 * np.pi * R_OUTER**3 / n))


def sphere_amplitude(q, radius):
    x = q * radius
    return 3 * (np.sin(x) - x * np.cos(x)) / x**3


def core_shell(q, sld_solvent):
    """I(q) in 1/cm of the continuum particle, normalised by its volume as the calculator does."""
    v_core, v_outer = (4 / 3 * np.pi * r**3 for r in (R_CORE, R_OUTER))
    amplitude = (SLD_CORE - SLD_SHELL) * v_core * sphere_amplitude(q, R_CORE)
    amplitude += (SLD_SHELL - sld_solvent) * v_outer * sphere_amplitude(q, R_OUTER)
    return 1e8 * amplitude**2 / v_outer


# ----------------------------------------------------------------------------
# 1. The same histogram, counted in C++
# ----------------------------------------------------------------------------

small = GenericScatteringCalculator(core_shell_cloud(6_000))
small.set_q_grid(0.005, 0.2, 40)
small.set_params(sld_solvent=-0.56)
results = {}
for kernel in ('histogram', 'ausaxs'):
    small.set_params(kernel=kernel)
    results[kernel] = small.calculate()
difference = np.max(np.abs(results['ausaxs'].intensity / results['histogram'].intensity - 1))
print('6 000 points, the same bin for both kernels:')
for kernel, profile in results.items():
    print(f'  {profile._kernel_text:<32} {profile.elapsed:7.3f} s')
print(f'  largest relative difference {difference:.1e}')
assert difference < 1e-4, 'the two kernels count the same pairs into the same bins'

# ----------------------------------------------------------------------------
# 2. A contrast series on 40 000 points: one pyAUSAXS pass per solvent
# ----------------------------------------------------------------------------

particle = core_shell_cloud(40_000)
gsc = GenericScatteringCalculator(particle)
gsc.set_q_grid(0.005, 0.25, 60)
gsc.set_params(kernel='ausaxs', normalisation_volume=float(particle.volume.sum()))
solvents = {'H2O': -0.56, 'shell matched': 4.0, 'core matched': 1.0, 'D2O': 6.36}
start = time.perf_counter()
profiles = gsc.calculate_series(
    [{'label': k, 'params': {'sld_solvent': v}} for k, v in solvents.items()]
)
print(f'\n40 000 points in {len(solvents)} solvents: {time.perf_counter() - start:.2f} s in all')
print(
    f'  {"solvent":<14} {"I(0) (1/cm)":>12} {"largest difference from the continuum, of I(0)":>48}'
)
for (label, sld), profile in zip(solvents.items(), profiles):
    model = core_shell(profile.q, sld * 1e-6)
    # Random points add noise near 1/N of I(0), so the curve is judged on that scale.
    error = np.max(np.abs(profile.intensity - model)) / model[0]
    print(f'  {label:<14} {model[0]:12.4g} {error:48.1e}')
    assert error < 1e-2, f'{label}: the cloud should follow the continuum to about 1/sqrt(N)'

# ----------------------------------------------------------------------------
# 3. At zero net contrast the single precision shows, and a note says where
# ----------------------------------------------------------------------------

# In the solvent that matches the mean SLD, D(q) vanishes as q -> 0. pyAUSAXS
# is good to AUSAXS_PRECISION * (sum |w|)^2 in D(q), so where that bound is
# more than BINNED_ACCURACY (1e-4) of D(q) the kernel notes it, and every other
# q is good to 1e-4. The float64 histogram is the reference.
cloud = small.structure
match = float((cloud.sld * cloud.volume).sum() / cloud.volume.sum()) * 1e6
small.set_q(np.geomspace(1e-4, 0.2, 40))
small.set_params(sld_solvent=match)
curves = {}
for kernel in ('histogram', 'ausaxs'):
    small.set_params(kernel=kernel)
    curves[kernel] = small.calculate()
notes = [n for n in curves['ausaxs'].notes if 'single precision' in n]  # also a warning
assert notes, 'the kernel notes the q values where its bound is large'

floor = AUSAXS_PRECISION * np.abs((cloud.sld - match * 1e-6) * cloud.volume).sum() ** 2
to_debye = curves['histogram'].normalisation_volume / 1e8  # I(q) -> D(q) at scale 1
debye = curves['histogram'].intensity * to_debye
error = np.abs(curves['ausaxs'].intensity * to_debye - debye)
flagged = debye * BINNED_ACCURACY < floor
print(f'\nAt the match point ({match:.4g} 1e-6/Ang^2) the kernel notes {flagged.sum()} q values:')
print(f'  {notes[0][:100]}...')
print(f'  largest error in D(q), of the floor:          {error.max() / floor:.2f}')
print(
    f'  largest relative error at the flagged q:      {np.max(error / debye, where=flagged, initial=0):.1e}'
)
print(
    f'  largest relative error at the other q:        {np.max(error / debye, where=~flagged, initial=0):.1e}'
)
assert flagged.any(), 'the match point leaves q values below the floor'
assert error.max() <= floor, 'the error stays within the stated floor at every q'
assert np.all((error <= BINNED_ACCURACY * debye) | flagged), 'q without a note are good to 1e-4'
