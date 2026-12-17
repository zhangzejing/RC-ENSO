import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from RCENSO import (TPRC_Forecast_Train_Test_Ensemble, seasonal_correlation_skill,
                    subplots_seasonal_correlation_skill_in_dict)


class SeasonalSkillTests(unittest.TestCase):
    def test_target_month_across_year_boundary(self):
        obs = np.arange(60.0)[:, None]
        pred = np.zeros((60, 1, 3))
        pred[:-2, 0, 2] = obs[2:, 0]
        pred[::12, 0, 2] *= -1  # November starts verify in January.
        acc = seasonal_correlation_skill(pred, obs, start_month=11, ismv3=False)
        np.testing.assert_array_equal(acc[:, 0], 1)
        self.assertTrue(np.isnan(acc[:, 1]).all())  # Constant forecast.
        np.testing.assert_allclose(acc[:, 2], [-1] + [1] * 11)

    def test_archived_panels(self):
        path = Path(__file__).parent / 'data/sourcedata/fig2c_e_nino34.nc'
        ds = xr.load_dataset(path)
        obs = ds.observation.values[:, None]
        forecasts = {key: ds.forecast.sel(model=key).values[:, None, :]
                     for key in ds.model.values}
        with patch.object(plt, 'show'):
            scores = subplots_seasonal_correlation_skill_in_dict(forecasts, obs)
        self.addCleanup(plt.close, plt.gcf())
        # Number of dashed cells in the three original Fig. 2 panels.
        counts = {'minimal-ESN': 68, 'ESN': 160, 'DESN': 187}
        self.assertEqual(list(scores), list(counts))
        for name, acc in scores.items():
            self.assertEqual(acc.shape, (12, 22))
            self.assertEqual(np.count_nonzero(acc > 0.5), counts[name])

        # June at lead 10 uses April–June targets and June–August starts
        # in the previous year. Smooth the aligned series before grouping.
        june = np.flatnonzero(ds.time.dt.month.values == 6)
        june = june[june >= 12]
        targets = june[:, None] - np.arange(3)
        actual = obs[targets, 0].mean(axis=1)
        forecast = forecasts['DESN'][targets - 10, 0, 10].mean(axis=1)
        self.assertAlmostEqual(scores['DESN'][5, 10], np.corrcoef(actual, forecast)[0, 1])

    def test_minimal_esn_without_calendar_inputs(self):
        ts = np.sin(np.arange(90.0)[:, None] / 4)
        hypers = dict(units=32, lr=1, sr=0.95, rc_connectivity=0.3,
                      input_connectivity=0.5, input_scaling=1, ridge=0.5,
                      noise_rc=0, noise_in=0, output_dim=1, seed=7)
        pred, obs, _ = TPRC_Forecast_Train_Test_Ensemble(
            ts, tl=36, wl=6, steps=4, nmember=1, hypers=hypers, tp_order=0)
        self.assertEqual(pred.shape, (48, 1, 4))
        np.testing.assert_array_equal(obs, ts[42:])
        np.testing.assert_array_equal(pred[:, :, 0], obs)
        self.assertTrue(np.isfinite(seasonal_correlation_skill(pred, obs)).all())


if __name__ == '__main__':
    unittest.main()
