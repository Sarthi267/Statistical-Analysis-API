import scipy.stats as stats
import statsmodels.stats.proportion as proportions
def one_samp_ttest(a, popmean, axis, nan_policy, alternative, *, keepdims):
    return stats.ttest_1samp(a=a, popmean=popmean, axis=axis, nan_policy=nan_policy, alternative=alternative, keepdims=keepdims)
def independent_ttest(a, b, axis, equal_var, nan_policy, alternative, trim, method, keepdims):
    return stats.ttest_ind(a=a, b=b, axis=axis, equal_var=equal_var, nan_policy=nan_policy, alternative=alternative, trim=trim, method=method, keepdims=keepdims)
def two_sided_ttest(a, b, axis, nan_policy, alternative, *, keepdims):
    return stats.ttest_rel(a, b, axis, nan_policy, alternative, keepdims=keepdims)
def proportions_ztest(count, nobs, value, alternative, prop_var):
    return proportions.proportions_ztest(count, nobs, value, alternative, prop_var)
def binomial_test(k, n, p, alternative):
    return stats.binomtest(k, n, p, alternative)