import unittest
from types import SimpleNamespace

import numpy as np

from skyllh.core.source_model import (
    PointLikeSource,
)
from skyllh.core.trialdata import (
    TrialDataManager,
)
from skyllh.core.utils.analysis import (
    pointlikesource_to_data_field_array,
)


class TrialDataManagerTestCase(unittest.TestCase):
    def test_source_field_summary(self):
        sources = [PointLikeSource(ra=0.1, dec=0.2), PointLikeSource(ra=0.3, dec=-0.4)]
        tdm = TrialDataManager()
        tdm.add_source_data_field(name='src_array', func=pointlikesource_to_data_field_array)
        tdm.add_source_data_field(name='weights', func=lambda tdm, shg_mgr, pmm: np.array([0.5, 1.5]))
        tdm.calculate_source_data_fields(shg_mgr=SimpleNamespace(source_list=sources), pmm=None)

        summary = str(tdm)
        self.assertIn('src_array:', summary)
        self.assertIn("'weight'", summary)
        self.assertIn('size: 2', summary)
        self.assertIn('vmin:  5.000e-01, vmax:  1.500e+00', summary)
