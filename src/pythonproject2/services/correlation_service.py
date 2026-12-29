import scipy.stats as stats
def pearson_correction_coefficient(x, y, alternative, method, axis):
    return stats.pearsonr(x, y, alternative=alternative, method=method, axis=axis)
def spearman_rank_coefficient(a, b, axis, nan_policy, alternative):
    return stats.spearmanr(a, b ,axis=axis, nan_policy=nan_policy,alternative=alternative)
def kendall_tau(x, y, *,nan_policy, method, variant, alternative, axis, keepdims):
    return stats.kendalltau(x, y,nan_policy=nan_policy, alternative=alternative, method=method, variant=variant,axis=axis, keepdims=keepdims)