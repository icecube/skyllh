import unittest

import numpy as np

from skyllh.core.config import (
    Config,
)
from skyllh.core.detsigyield import (
    NullDetSigYieldBuilder,
)
from skyllh.core.flux_model import (
    NullFluxModel,
)
from skyllh.core.parameters import (
    ParameterModelMapper,
)
from skyllh.core.source_hypo_grouping import (
    SourceHypoGroup,
    SourceHypoGroupManager,
)
from skyllh.core.source_model import (
    PointLikeSource,
)
from skyllh.core.storage import (
    DataFieldRecordArray,
)
from skyllh.core.trialdata import (
    DataField,
    TrialDataManager,
)
from skyllh.core.utils.analysis import (
    pointlikesource_to_data_field_array,
)

RECORD_DTYPE = [('ra', np.float64), ('dec', np.float64)]

# Values together with the summary they are expected to produce.
SUMMARY_CASES = {
    'float': (np.array([0.5, 1.5]), ('vmin:  5.000e-01', 'vmax:  1.500e+00')),
    'int': (np.arange(3), ('vmin:  0.000e+00', 'vmax:  2.000e+00')),
    'bool': (np.array([True, False]), ('vmin:  0.000e+00', 'vmax:  1.000e+00')),
    'nan': (np.array([np.nan, 1.0]), ('vmin:  nan', 'vmax:  nan')),
    'structured': (np.zeros(2, dtype=RECORD_DTYPE), ("'dec'", 'size: 2')),
    'structured_empty': (np.zeros(0, dtype=RECORD_DTYPE), ("'dec'", 'size: 0')),
    'empty': (np.array([]), ('float64', 'size: 0')),
    'str': (np.array(['a', 'b']), ('size: 2',)),
    'object': (np.array([None, 1], dtype=object), ('object', 'size: 2')),
    'datetime': (np.array(['2020-01-01'], dtype='datetime64[D]'), ('size: 1',)),
    'timedelta': (np.array([1, 2], dtype='timedelta64[s]'), ('size: 2',)),
}


class DataFieldStrTestCase(unittest.TestCase):
    def test_not_calculated(self):
        field = DataField(name='x', func=lambda tdm, shg_mgr, pmm: np.zeros(1))
        self.assertIn('dtype: None', str(field))

    def test_data_field(self):
        for name, (values, expected) in SUMMARY_CASES.items():
            with self.subTest(name):
                field = DataField(name=name, func=lambda tdm, shg_mgr, pmm, v=values: v, is_src_field=True)
                field._values = values
                for text in expected:
                    self.assertIn(text, str(field))

    def test_record_array(self):
        for name, (values, _) in SUMMARY_CASES.items():
            with self.subTest(name):
                self.assertIn(name, str(DataFieldRecordArray({name: values})))


class TrialDataManagerStrTestCase(unittest.TestCase):
    def test_initialized_trial(self):
        """The summary must work for a structured source field and for a trial
        with and without any events (see issue #215).
        """
        cfg = Config()
        sources = [PointLikeSource(ra=0.1, dec=0.2), PointLikeSource(ra=0.3, dec=-0.4)]
        shg_mgr = SourceHypoGroupManager(
            SourceHypoGroup(
                sources=sources,
                fluxmodel=NullFluxModel(cfg=cfg),
                detsigyield_builders=NullDetSigYieldBuilder(cfg=cfg),
            )
        )
        pmm = ParameterModelMapper(models=sources)

        for n_events in (3, 0):
            with self.subTest(n_events=n_events):
                tdm = TrialDataManager()
                tdm.add_source_data_field(name='src_array', func=pointlikesource_to_data_field_array)
                tdm.add_data_field(
                    name='psi',
                    func=lambda tdm, shg_mgr, pmm: np.zeros(tdm.get_n_values()),
                    is_srcevt_data=True,
                )
                events = DataFieldRecordArray({'ra': np.zeros(n_events), 'dec': np.zeros(n_events)})
                tdm.calculate_source_data_fields(shg_mgr=shg_mgr, pmm=pmm)
                tdm.initialize_trial(shg_mgr=shg_mgr, pmm=pmm, events=events)

                summary = str(tdm)
                self.assertRegex(summary, r"src_array: \{dtype: .*'weight'.*, size: 2\}")
                self.assertIn('psi: {dtype: float64, ' + ('vmin' if n_events else 'size: 0'), summary)


if __name__ == '__main__':
    unittest.main()
