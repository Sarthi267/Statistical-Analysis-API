import pytest
import pythonproject2.services.categorical_service as categorical_service
import numpy as np
def test_chi_square_contingency():
    obs = np.array([[10, 10, 20], [20, 20, 20]])
    res = categorical_service.chi_square_contingency(obs)
    expected_freq =[
            [12., 12., 16.],
            [18., 18., 24.]
    ]
    assert res.statistic == pytest.approx(2.7777777777777777, rel=1e-9)
    assert res.pvalue == pytest.approx(0.24935220877729619, rel=1e-9)
    assert res.dof == 2
    np.testing.assert_allclose(res.expected_freq, expected_freq, atol=1e-3)

def test_pearson_chi_square():
    res = categorical_service.pearson_chi_squared(
        [16, 18, 16, 14, 12, 12],
          f_exp=[[16, 16, 16, 16, 16, 8], [8, 20, 20, 16, 12, 12]],
          axis=1)
    expected_stat =[3.5 , 9.25]
    expected_pvalue =[0.62338763, 0.09949846]
    np.testing.assert_allclose(res.statistic, expected_stat, atol=1e-3)
    np.testing.assert_allclose(res.pvalue, expected_pvalue, atol=1e-3)

def test_fisher_exact():
    table = np.array([[6, 2], [1, 4]])
    res = categorical_service.fisher_exact_test(table)
    assert res.statistic == 12
    assert res.pvalue == pytest.approx(0.10256410256410256, rel=1e-9)



