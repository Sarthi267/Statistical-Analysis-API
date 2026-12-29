import scipy.stats as stats
import statsmodels.stats.diagnostic as statsdiag
import statsmodels.stats.stattools as stattools
import statsmodels.stats.outliers_influence as outliers
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence
import numpy as np

def shapiro_wilk(x, *,axis, nan_policy, keepdims):
    return stats.shapiro(x, axis=axis, nan_policy=nan_policy,keepdims=keepdims)
def levene(*samples, center, proportiontocut, axis, nan_policy, keepdims):
    return stats.levene(*samples, center, proportiontocut, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def jarque_bera(x, axis, nan_policy, keepdims):
    return stats.jarque_bera(x, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def breusch_pagan(resid, exog_het, robust):
    return statsdiag.het_breuschpagan(resid, exog_het, robust)
def whites_test(resid, exog, interaction_terms):
    return statsdiag.het_white(resid, exog, interaction_terms)
def durbin_watson(resids, axis):
    return stattools.durbin_watson(resids, axis=axis)
def ljung_box(x, lags, boxpierce, model_df, period, return_df, auto_lag):
    return statsdiag.acorr_ljungbox(x, lags, boxpierce, model_df, period, return_df, auto_lag)
def variance_inflation_factor(exog, exog_idx, *, standardize):
    return outliers.variance_inflation_factor(exog,exog_idx, standardize=standardize)
def cooks_distance(x_data, y_data):
    x = np.array(x_data, dtype=float)
    y = np.array(y_data, dtype=float)

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    if len(x) != len(y):
        raise ValueError("Predictors X and target y must have the same number of observations.")
    if len(y) < 3:
        raise ValueError("At least 3 observations are required.")

    x_with_const = sm.add_constant(x, has_constant='add')
    model = sm.OLS(y, x_with_const).fit()

    # noinspection PyUnresolvedReferences
    influence: OLSInfluence = model.get_influence()

    cooks_d, p_values = influence.cooks_distance
    threshold = 4 / len(y)
    influential_indices = np.where(cooks_d > threshold)[0].tolist()
    return{
      "cooks_distance": cooks_d.tolist(),
      "p_values": p_values.tolist(),
      "threshold": float(threshold),
      "influential_indices": influential_indices
    }
def harvey_collier(res, order_by, skip):
    return statsdiag.linear_harvey_collier(res, order_by, skip)
