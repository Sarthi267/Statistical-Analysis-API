import pytest
import pythonproject2.services.correlation_service as correlation_service

def test_pearson_correlation():
    x, y = [1, 2, 3, 4, 5, 6, 7], [10, 9, 2.5, 6, 4, 3, 2]
    res = correlation_service.pearson_correction_coefficient(x, y)
    assert res.statistic == pytest.approx(-0.828503883588428, rel=1e-9)
    assert res.pvalue == pytest.approx(0.021280260007523286, rel=1e-9)
def test_spearman_correlation():
    res = correlation_service.spearman_rank_coefficient([1, 2, 3, 4, 5],
        [5, 6, 7, 8, 7])
    assert res.statistic == pytest.approx(0.8207826816681233, rel=1e-9)
    assert res.pvalue == pytest.approx(0.08858700531354381, rel=1e-9)
def test_kendall_correlation():
    x1 = [12, 2, 1, 12, 2]
    x2 = [1, 4, 7, 1, 0]
    res = correlation_service.kendall_tau(x1, x2)
    assert res.statistic == pytest.approx(-0.47140452079103173, rel=1e-9)
    assert res.pvalue == pytest.approx(0.2827454599327748, rel=1e-9)
