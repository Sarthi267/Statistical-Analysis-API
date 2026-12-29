import scipy.stats as stats
def chi_square_contingency(observed, correction, lambda_, method):
    return stats.chi2_contingency(observed, correction, lambda_, method=method)
def pearson_chi_squared(f_obs, f_exp, ddof, axis, sum_check, nan_policy, keepdims):
    return stats.chisquare(f_obs, f_exp, ddof, axis, sum_check=sum_check, nan_policy=nan_policy, keepdims=keepdims)
def fisher_exact_test(table, alternative, method):
    return stats.fisher_exact(table, alternative, method=method)


