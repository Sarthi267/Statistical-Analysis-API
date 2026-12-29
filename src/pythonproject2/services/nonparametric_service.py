import scipy.stats as stats
def mann_whitney(x, y, use_continuity, alternative, axis, method, nan_policy, keepdims):
    return stats.mannwhitneyu(x, y, use_continuity, alternative, axis=axis, method=method, nan_policy=nan_policy, keepdims=keepdims)
def wilcoxon_signed_rank(x, y, zero_method, correlation, alternative, method, axis, nan_policy, keepdims):
    return stats.wilcoxon(x, y, zero_method, correlation,alternative, method, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def kruskal_wallis_h_test(*samples, nan_policy, axis, keepdims):
    return stats.kruskal(*samples, nan_policy, axis, keepdims)
def friedman_chi_square(*samples, axis, nan_policy, keepdims):
    return stats.friedmanchisquare(*samples, nan_policy, axis, keepdims)
def kolmogorov_smirnov_1samp(x, cdf, args, alternative, method, axis, nan_policy, keepdims):
    return stats.ks_1samp(x, cdf, args, alternative, method, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def kolmogorov_smirnov_2samp(data1, data2, alternative, method, axis, nan_policy, keepdims):
    return stats.ks_2samp(data1, data2, alternative, method, axis=axis, nan_policy=nan_policy, keepdims=keepdims)