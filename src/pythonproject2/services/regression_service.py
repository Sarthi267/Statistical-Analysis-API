from scipy.stats import stats
from statsmodels.formula.api import ols, logit
from sklearn.linear_model import Ridge, Lasso
def linear_regression(x, y, alternative, axis, nan_policy, keepdims):
    return stats.linregress(x, y, alternative, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def ordinary_least_squares_regression(formula, data, subset, drop_cols, *args, **kwargs):
    return ols(formula, data, subset, drop_cols, *args, **kwargs)
def logit_regression(formula, data, subset, drop_cols, *args, **kwargs):
    return logit(formula, data, subset, drop_cols, *args, **kwargs)
def ridge_regression(alpha, *,fit_intercept, copy_x, max_iter, tol, solver, positive, random_state):
    return Ridge(alpha,fit_intercept=fit_intercept, copy_X=copy_x, solver=solver, max_iter=max_iter, tol=tol, positive=positive, random_state=random_state)
def lasso_regression(alpha, *,fit_intercept, precompute, copy_x, max_iter, tol, warm_start, positive, random_state, selection):
    return Lasso(alpha, fit_intercept=fit_intercept, precompute=precompute, copy_X=copy_x, max_iter=max_iter, tol=tol, warm_start=warm_start, positive=positive, random_state=random_state, selection=selection)