import pytest
import pythonproject2.services.anova_service as anova_service
import numpy as np
def test_one_way_anova():
    tillamook = [0.0571, 0.0813, 0.0831, 0.0976, 0.0817, 0.0859, 0.0735, 0.0659, 0.0923, 0.0836]
    newport = [0.0873, 0.0662, 0.0672, 0.0819, 0.0749, 0.0649, 0.0835, 0.0725]
    petersburg = [0.0974, 0.1352, 0.0817, 0.1016, 0.0968, 0.1064, 0.105]
    magadan = [0.1033, 0.0915, 0.0781, 0.0685, 0.0677, 0.0697, 0.0764, 0.0689]
    tvarminne = [0.0703, 0.1026, 0.0956, 0.0973, 0.1039, 0.1045]

    statistic, p_val = anova_service.one_way_anova(tillamook, newport, petersburg, magadan, tvarminne)
    assert statistic == pytest.approx(7.121019471642447, rel=1e-9)
    assert p_val == pytest.approx(0.0002812242314534544, rel=1e-9)

def test_kruskal():
    x = [1, 3, 5, 7, 9]
    y = [2, 4, 6, 8, 10]
    statistic, p_val = anova_service.kruskal_wallis_h_test(x, y)
    assert statistic == pytest.approx(0.2727272727272734, rel=1e-9)
    assert p_val == pytest.approx(0.6015081344405895, rel=1e-9)
def test_friedman_chi_square():
    rng = np.random.default_rng(seed=18)
    x = rng.random((6, 10))
    res = anova_service.friedman_chi_square(x[0], x[1], x[2], x[3], x[4], x[5])
    assert res.statistic == pytest.approx(11.428571428571416, rel=1e-9)
    assert res.pvalue == pytest.approx(0.043514520866727614, rel=1e-9)
def test_tukey_hsd():
    group0 = [24.5, 23.5, 26.4, 27.1, 29.9]
    group1 = [28.4, 34.2, 29.5, 32.2, 30.1]
    group2 = [26.1, 28.3, 24.3, 26.2, 27.8]
    res = anova_service.tukey_hsd(group0, group1, group2)
    expected_stat = [
        [0.0, -4.600, -0.260],
        [4.600, 0.0, 4.340],
        [0.260, -4.340, 0.0]
    ]
    expected_pvalue = [
        [1.0, 0.014, 0.980],
        [0.014, 1.0, 0.020],
        [0.980, 0.020, 1.0]
    ]
    np.testing.assert_allclose(res.statistic, expected_stat, atol=1e-3)
    np.testing.assert_allclose(res.pvalue, expected_pvalue, atol=1e-3)
