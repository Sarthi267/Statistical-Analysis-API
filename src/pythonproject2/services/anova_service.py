import scipy.stats as stats

def one_way_anova(*samples, axis, equal_var, nan_policy, keepdims):
    return stats.f_oneway(*samples, axis, equal_var, nan_policy, keepdims)
def kruskal_wallis_h_test(*samples, nan_policy, axis, keepdims):
    return stats.kruskal(*samples, nan_policy, axis, keepdims)
def friedman_chi_square(*samples, axis, nan_policy, keepdims):
    return stats.friedmanchisquare(*samples, nan_policy, axis, keepdims)
def tukey_hsd(*samples, equal_var):
    return stats.tukey_hsd(*samples, equal_var)