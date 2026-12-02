"""The pyAUSAXS kernel: its wiring on a stand-in module, and the real library when installed."""

import sys
import types
import warnings

import numpy as np
import pytest
from support import C60, DATA, brute, quiet_calculator

import sinccity
import sinccity.calculator
import sinccity.debye
from sinccity import CalculationInterrupted, Structure
from sinccity.debye import ausaxs_available, debye_pairs, spectrum_ausaxs, spectrum_histogram

MICELLE = f'{DATA}/micelle.gro'


class FakeAusaxs:
    """pyAUSAXS's interface, with every pair counted at its exact distance in double precision."""

    __version__ = '1.3.8'

    def __init__(self):
        self.values = {'bin_width': 0.25, 'weighted_bins': 'auto'}
        self.during = []  # the settings each pass saw
        self.weights = []  # the weights of each pass
        fake = self

        class Settings:
            @staticmethod
            def get(name):
                return fake.values[name]

            @staticmethod
            def set(name, value):
                fake.values[name] = value

        self.settings = Settings

    @property
    def passes(self):
        return len(self.weights)

    def create_molecule(self, x, y, z, w):
        fake = self
        xyz = np.column_stack([x, y, z])

        def distance_histogram_raw():
            fake.during.append(dict(fake.values))
            fake.weights.append(np.array(w))
            i, j = np.triu_indices(len(w), 1)
            r = np.r_[0.0, np.linalg.norm(xyz[i] - xyz[j], axis=1)]
            return r, np.r_[np.sum(w**2), 2 * w[i] * w[j]]

        return types.SimpleNamespace(distance_histogram_raw=distance_histogram_raw)


@pytest.fixture
def fake(monkeypatch):
    module = FakeAusaxs()
    for owner in (sinccity.debye, sinccity.calculator):
        monkeypatch.setattr(owner, '_pyausaxs', lambda: module)
    return module


def random_points(n=60, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.normal(size=(n, 3)) * 12
    sld = rng.normal(1e-6, 2e-6, n)  # both signs
    volume = rng.uniform(5, 20, n)
    return xyz, sld, volume


def core_shell_cloud(n=6000, seed=7):
    """Random points in a core-shell sphere: the case where three passes were 1000 times worse."""
    rng = np.random.default_rng(seed)
    xyz = rng.normal(size=(n, 3))
    xyz *= 50 * rng.uniform(size=(n, 1)) ** (1 / 3) / np.linalg.norm(xyz, axis=1, keepdims=True)
    sld = np.where(np.linalg.norm(xyz, axis=1) <= 30, 1e-6, 4e-6)
    return Structure.from_arrays(xyz, sld, np.full(n, 4 / 3 * np.pi * 50**3 / n))


class TestThePass:
    q = np.r_[0.0, np.geomspace(1e-3, 1.0, 20)]

    def test_one_pass_of_the_contrasts_gives_the_debye_sum(self, fake):
        xyz, sld, v = random_points()
        w = (sld - 2e-6) * v
        spectrum = spectrum_ausaxs(xyz, w, 0.01)
        assert fake.passes == 1 and np.array_equal(fake.weights[0], w)
        exact = brute(self.q, xyz, w)
        tolerance = 1e-12 * np.abs(w).sum() ** 2
        for rho in (0.0, 6e-6):  # the spectrum is the one solvent's, whatever rho
            assert np.abs(spectrum.debye(self.q, rho) - exact).max() <= tolerance

    def test_settings_are_set_for_the_pass_and_restored(self, fake):
        xyz, sld, v = random_points()
        spectrum_ausaxs(xyz, sld * v, 0.004)
        assert fake.during == [{'bin_width': '0.004', 'weighted_bins': 'false'}]
        assert fake.values == {'bin_width': '0.25', 'weighted_bins': 'auto'}

    def test_progress_can_stop_after_the_pass(self, fake):
        xyz, sld, v = random_points()
        with pytest.raises(CalculationInterrupted):
            spectrum_ausaxs(xyz, sld * v, 0.01, progress=lambda f: True)
        assert fake.values['weighted_bins'] == 'auto'

    def test_a_missing_or_old_pyausaxs_is_an_import_error(self, monkeypatch):
        old = types.ModuleType('pyausaxs')
        old.__version__ = '1.0.4'
        monkeypatch.setitem(sys.modules, 'pyausaxs', old)
        with pytest.raises(ImportError, match=r'pyAUSAXS >= 1\.3\.8, found 1\.0\.4'):
            spectrum_ausaxs(np.zeros((1, 3)), [1.0], 0.01)
        assert not ausaxs_available()
        calc = quiet_calculator(C60)
        with pytest.raises(ImportError, match=r'sinccity\[ausaxs\]'):
            calc.set_params(kernel='ausaxs')
        assert calc.get_params()['kernel'] == 'auto'
        monkeypatch.setitem(sys.modules, 'pyausaxs', None)  # not installed at all
        with pytest.raises(ImportError, match=r'needs pyAUSAXS: pip install'):
            spectrum_ausaxs(np.zeros((1, 3)), [1.0], 0.01)


@pytest.mark.filterwarnings('ignore:Atomic volumes')
class TestTheCalculator:
    def test_the_kernel_matches_pairs_and_records_itself(self, fake):
        calc = quiet_calculator(C60)
        calc.set_params(kernel='ausaxs')
        profile = calc.calculate()
        assert profile.method == 'ausaxs'
        assert profile.histogram_bin == pytest.approx(1e-3 / 0.3)
        assert 'ausaxs (bin 0.00333 Ang)' in profile._process_text()
        calc.set_params(kernel='pairs')
        assert np.allclose(profile.intensity, calc.calculate().intensity, rtol=1e-12)

    def test_a_pass_per_solvent_and_none_for_scale_or_a_coarser_bin(self, fake):
        calc = quiet_calculator(C60)
        calc.set_params(kernel='ausaxs', histogram_bin=0.002)
        calc.calculate()
        calc.set_params(scale=3.0, background=0.1, histogram_bin=0.004)
        calc.calculate()
        assert fake.passes == 1
        calc.set_params(sld_solvent=6.36)
        calc.calculate()
        assert fake.passes == 2

    @pytest.mark.filterwarnings("ignore:kernel='pairs' repeats")
    def test_a_contrast_series_with_sizes(self, fake):
        calc = quiet_calculator(C60)
        calc.set_params(kernel='ausaxs', size_pd=0.1, size_pd_n=5)
        solvents = (-0.56, 2.0, -0.56, 6.36)
        series = [{'params': {'sld_solvent': rho}} for rho in solvents]
        profiles = calc.calculate_series(series)
        assert fake.passes == 3  # one per distinct solvent, the sizes sharing it
        reference = quiet_calculator(C60)
        reference.set_params(kernel='pairs', size_pd=0.1, size_pd_n=5)
        for profile, expected in zip(profiles, reference.calculate_series(series)):
            assert np.allclose(profile.intensity, expected.intensity, rtol=1e-10)

    def test_a_series_groups_by_solvent_before_bin(self, fake):
        calc = quiet_calculator(C60)
        calc.set_params(kernel='ausaxs')
        series = [
            {'params': {'sld_solvent': rho, 'histogram_bin': bin_width}}
            for bin_width in (0.004, 0.002)
            for rho in (-0.56, 6.36)
        ]
        profiles = calc.calculate_series(series)
        assert fake.passes == 2  # the finer bin of each solvent serves its coarser one
        assert [p.histogram_bin for p in profiles] == [0.002] * 4

    def test_the_settings_record_the_pyausaxs_version(self, fake):
        calc = quiet_calculator(C60)
        assert 'pyausaxs' not in calc.get_settings()['versions']
        calc.set_params(kernel='ausaxs')
        assert 'pyausaxs' in calc.get_settings()['versions']

    @pytest.mark.filterwarnings('ignore:beta')
    @pytest.mark.filterwarnings('ignore:q_max')
    def test_near_a_match_point_a_note_flags_the_single_precision(self, fake):
        cloud = core_shell_cloud(n=400)
        match = float((cloud.sld * cloud.volume).sum() / cloud.volume.sum())
        calc = quiet_calculator(cloud)
        calc.set_q(np.geomspace(1e-4, 0.2, 20))
        calc.set_params(kernel='ausaxs', sld_solvent=match * 1e6, beta=True)
        with pytest.warns(UserWarning, match="kernel='ausaxs' counts pairs in single precision"):
            profile = calc.calculate()
        assert np.isnan(profile.beta[0])  # D at low q is below the floor, so beta is blanked
        # the note counts every q where the bound passes the 1e-4 the kernel is documented to
        floor = (
            sinccity.debye.AUSAXS_PRECISION * np.abs((cloud.sld - match) * cloud.volume).sum() ** 2
        )
        debye = profile.intensity * profile.normalisation_volume / 1e8
        note = next(n for n in profile.notes if 'single precision' in n)
        low = int(np.sum(debye * 1e-4 < floor))
        assert low > int(np.sum(np.isnan(profile.beta))) > 0  # wider than where beta is blanked
        assert f'At {low} of 20 q values' in note
        assert f'(at most {floor / np.abs(debye[debye * 1e-4 < floor]).min():.3g};' in note
        calc.set_params(sld_solvent=match * 1e6 + 3.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            calc.calculate()
        assert not [w for w in caught if 'single precision' in str(w.message)]  # away from it


needs_ausaxs = pytest.mark.skipif(not ausaxs_available(), reason='pyAUSAXS >= 1.3.8 not installed')


@needs_ausaxs
@pytest.mark.filterwarnings('ignore:Atomic volumes')
@pytest.mark.filterwarnings('ignore:.*guessed from atom names')
class TestTheLibrary:
    def test_c60_against_the_pair_sum(self):
        calc = quiet_calculator(C60)
        calc.set_params(kernel='pairs')
        exact = calc.calculate().intensity
        calc.set_params(kernel='ausaxs')
        assert np.allclose(calc.calculate().intensity, exact, rtol=1e-4)

    def test_a_micelle_in_three_contrasts_against_the_pair_sum(self):
        structure = sinccity.load(MICELLE, residues=['CTA'])
        q = np.geomspace(3e-3, 0.3, 30)
        xyz, v = structure.xyz, structure.volume
        for rho in (-0.56e-6, 2.0e-6, 6.36e-6):
            w = (structure.sld - rho) * v
            spectrum = spectrum_ausaxs(xyz, w, 1e-3 / q[-1])
            exact = debye_pairs(q, xyz, w)
            assert np.allclose(spectrum.debye(q, 0.0), exact, rtol=3e-4)

    def test_the_library_settings_are_restored(self):
        import pyausaxs

        before = {name: pyausaxs.settings.get(name) for name in ('bin_width', 'weighted_bins')}
        xyz, sld, v = random_points()
        spectrum_ausaxs(xyz, sld * v, 0.003)
        after = {name: pyausaxs.settings.get(name) for name in ('bin_width', 'weighted_bins')}
        assert after == before

    def test_at_a_match_point_the_error_stays_within_the_floor(self):
        """D(q) is off by no more than AUSAXS_PRECISION (Σ|w|)², and the note marks where that matters."""
        cloud = core_shell_cloud()
        xyz, v = cloud.xyz, cloud.volume
        w = (cloud.sld - (cloud.sld * v).sum() / v.sum()) * v
        q = np.geomspace(1e-4, 0.2, 12)
        reference = spectrum_histogram(xyz, w, np.zeros_like(w), 0.005).debye(q, 0.0)
        error = np.abs(spectrum_ausaxs(xyz, w, 0.005).debye(q, 0.0) - reference)
        assert error.max() <= sinccity.debye.AUSAXS_PRECISION * np.abs(w).sum() ** 2
        calc = quiet_calculator(cloud)
        calc.set_q(q)
        calc.set_params(kernel='ausaxs', sld_solvent=(cloud.sld * v).sum() / v.sum() * 1e6)
        with pytest.warns(UserWarning, match='single precision'):
            calc.calculate()
