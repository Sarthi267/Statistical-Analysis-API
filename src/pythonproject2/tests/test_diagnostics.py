import pytest
from statsmodels.compat.pandas import assert_frame_equal

import pythonproject2.services.diagnostics_service as diagnostics_service
import scipy.stats as stats
import numpy as np
import pandas as pd
def test_shapiro_wilk():
    x = [148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236]
    shapiro_test = diagnostics_service.shapiro_wilk(x)
    assert shapiro_test.statistic == pytest.approx(0.788814694835387, rel=1e-9)
    assert shapiro_test.pvalue == pytest.approx(0.006703814056502899, rel=1e-9)

def test_levene():
    a = [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99]
    b = [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05]
    c = [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98]
    stat, p = stats.levene(a, b, c)
    assert stat == pytest.approx(7.584952754501659, rel=1e-9)
    assert p == pytest.approx(0.002431505967249677, rel=1e-9)

def test_jarque_bera():
    x =  [148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236]
    stat, pvalue = diagnostics_service.jarque_bera(x)
    assert stat == pytest.approx(6.982848237344646, rel=1e-9)
    assert pvalue == pytest.approx(0.03045746622458189, rel=1e-9)


def test_breuschpagan():
    n = 12
    x = np.arange(1, n + 1, dtype=float)
    exog = np.column_stack([np.ones(n), x])
    resid = np.array([0.1, -0.2, 0.3, -0.4, 0.6, -0.8, 1.1, -1.5, 2.0, -2.7, 3.5, -4.8])
    lm, lm_pvalue, fvalue, f_pvalue = diagnostics_service.breusch_pagan(resid, exog)
    assert lm == pytest.approx(7.5241021545514215, rel=1e-9)
    assert lm_pvalue == pytest.approx(0.006087888913253221, rel=1e-9)
    assert fvalue == pytest.approx(16.810263358004207, rel=1e-9)
    assert f_pvalue == pytest.approx(0.0021444681467329414, rel=1e-9)

def test_white():
    resid = [ 0.12, -0.18, 0.09, -0.14, 0.21, -0.07, 0.15,
        -0.11, -0.19, 0.08, 0.14, -0.16
    ]
    exog = [
        [1.0, 1.0, 0.5],
        [1.0, 2.0, -0.3],
        [1.0, 3.0, 1.1],
        [1.0, 4.0, -0.8],
        [1.0, 5.0, 0.2],
        [1.0, 6.0, -1.2],
        [1.0, 7.0, 0.7],
        [1.0, 8.0, -0.4],
        [1.0, 9.0, 1.3],
        [1.0, 10.0, -0.9],
        [1.0, 11.0, 0.4],
        [1.0, 12.0, -0.1],
    ]
    lm, lm_pvalue, fvalue, f_pvalue = diagnostics_service.whites_test(resid, exog)
    assert lm == pytest.approx(7.237725801607264, rel=1e-9)
    assert lm_pvalue == pytest.approx(0.2035521622753859, rel=1e-9)
    assert fvalue == pytest.approx(1.8237654112524622, rel=1e-9)
    assert f_pvalue == pytest.approx(0.2425076937734452, rel=1e-9)

def test_durbin_watson():
    resids = [0.5, 0.8, 1.1, 1.4, 1.6, 1.5, 1.2, 0.9, 0.4, -0.2, -0.8, -1.2]
    dw = diagnostics_service.durbin_watson(resids)
    assert dw == pytest.approx(0.12164179104477613 , rel=1e-9)

def test_ljung_box():
    expected = pd.DataFrame(
        {
            "lb_stat": [11.851402, 18.897001, 22.452177],
            "lb_pvalue": [0.000576, 0.000079, 0.000053]
        },
        index = [1, 2, 3]
    )
    x = [ 1.0, 1.85, 2.62, 3.31, 3.92, 4.45, 4.91, 5.30,
        5.63, 5.91, 6.14, 6.33, 6.49, 6.62, 6.73, 6.82]
    res = diagnostics_service.ljung_box(x)
    assert_frame_equal(expected, res, check_dtype = False, check_names = False, rtol=1e-4, atol=1e-6)

def test_variance_inflation_factor():
    exog_low_vif = [
        [1.0, 1.0, 4.2],
        [1.0, 2.0, 1.1],
        [1.0, 3.0, 5.4],
        [1.0, 4.0, 2.0],
        [1.0, 5.0, 4.8],
        [1.0, 6.0, 1.6],
        [1.0, 7.0, 5.1],
        [1.0, 8.0, 2.4],
        [1.0, 9.0, 3.9],
        [1.0, 10.0, 1.8],
    ]
    res = diagnostics_service.variance_inflation_factor(exog_low_vif, 1)
    assert res == pytest.approx(1.015558133809641, rel=1e-9)


def test_cooks_distance():
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        y = [3.1, 5.0, 7.2, 8.9, 11.1, 12.8, 15.0, 16.9, 19.2, 20.8, 23.0, 55.0]
        res = diagnostics_service.cooks_distance(x, y)
        expected_cooks = [
                0.07041069441631351,
                0.0205800810257379,
                0.005569836573112651,
                8.840792428289125e-05,
                0.0004473836404126803,
                0.0036068651280200246,
                0.00751706671706776,
                0.017817805929097,
                0.03478566697565049,
                0.08619793244783563,
                0.17165359137988795,
                2.0903120591730144
            ]
        expected_p_values = [
                0.9324688493726911,
                0.9796716221436833,
                0.9944487289999595,
                0.9999115967651003,
                0.9995527364257923,
                0.9964009274379829,
                0.9925167184815571,
                0.9823711059379919,
                0.9659287347620353,
                0.918086786077965,
                0.8447007615344303,
                0.174390680637715
            ]
        expected_threshold = 0.3333333333333333
        expected_influential_indices = [11]
        assert res["influential_indices"] == expected_influential_indices
        assert res["threshold"] == expected_threshold
        assert res["p_values"] == expected_p_values
        assert res["cooks_distance"] == expected_cooks


