import scipy.stats as stats
import statsmodels.stats.diagnostic as statsdiag
import statsmodels.stats.stattools as stattools
import statsmodels.stats.outliers_influence as outliers
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence
import numpy as np
from typing import Sequence, Literal, Any, TypeAlias, TypedDict

Array1D: TypeAlias = np.ndarray[tuple[int], np.dtype[np.floating | np.integer]]
Array2D: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.floating | np.integer]]

def shapiro_wilk(
    x: Sequence[float | int] | Sequence[Sequence[float]],
    *,
    axis: int | None = 0,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate",
    keepdims: bool = False
)-> Any:
    return stats.shapiro(
        x,
        axis=axis,
        nan_policy=nan_policy,
        keepdims=keepdims)

def levene(
    *samples: Sequence[float],
    center: Literal["mean", "median", "trimmed"] = "median",
    proportiontocut: float = 0.05,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate"

)-> Any:
    return stats.levene(
        *samples,
        center,
        proportiontocut,
        nan_policy=nan_policy

    )
def jarque_bera(
    x: Sequence[int | float],
    *,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate"
)-> tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    # noinspection PyTypeChecker
    result = stats.jarque_bera(arr, nan_policy=nan_policy)
    return float(result.statistic), float(result.pvalue)

def breusch_pagan(
    resid:  Sequence[float | int] | Sequence[Sequence[float]],
    exog_het: Sequence[float | int] | Sequence[Sequence[float ]],
    robust: bool = True,
):
    return statsdiag.het_breuschpagan(
        resid,
        exog_het,
        robust
    )
def whites_test(
    resid: Sequence[float | int] | Sequence[Sequence[float ]],
    exog: Sequence[float | int] | Sequence[Sequence[float ]],
    interaction_terms: bool = True,
):
    return statsdiag.het_white(
        resid,
        exog,
        interaction_terms
    )
def durbin_watson(
    resids: Sequence[float | int] | Sequence[Sequence[float]],
    axis: int | None = 0
):
    return stattools.durbin_watson(
        resids,
        axis=axis
    )
def ljung_box(
    x: Sequence[float | int] | Sequence[Sequence[float]],
    lags: int | Sequence[float | int] | Sequence[Sequence[float]] | None = None,
    boxpierce: bool = False,
    model_df: int | None = 0,
    period: int | None = None,
    return_df: bool = True,
    auto_lag: bool = False
):
    return statsdiag.acorr_ljungbox(
        x,
        lags,
        boxpierce,
        model_df,
        period,
        return_df,
        auto_lag
    )
def variance_inflation_factor(
    exog: Sequence[float | int] | Sequence[Sequence[float]],
    exog_idx: int,
    *,
    standardize: bool = True
):
    return outliers.variance_inflation_factor(
        exog,
        exog_idx,
        standardize=standardize
    )
class CooksDistanceResult(TypedDict):
    cooks_distance: list[float]
    p_values: list[float]
    threshold: float
    influential_indices: list[int]
def cooks_distance(
    x_data: Sequence[float] | Sequence[Sequence[float]],
    y_data: Sequence[float],
)-> CooksDistanceResult:
    x = np.array(x_data, dtype=float)
    y = np.array(y_data, dtype=float)

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    x_with_const = sm.add_constant(x, has_constant='add')
    if len(x) != len(y):
        raise ValueError("Predictors X and target y must have the same number of observations.")
    if len(y) <= x_with_const.shape[1]:
        raise ValueError("Needs more observations than model parameters (predictors + intercept).")


    model = sm.OLS(y, x_with_const).fit()

    influence = OLSInfluence(model)

    cooks_d, p_values = influence.cooks_distance
    threshold = 4 / len(y)
    influential_indices = np.where(cooks_d > threshold)[0].tolist()
    return {
        "cooks_distance": cooks_d.tolist(),
        "p_values": p_values.tolist(),
        "threshold": float(threshold),
        "influential_indices": influential_indices
    }
