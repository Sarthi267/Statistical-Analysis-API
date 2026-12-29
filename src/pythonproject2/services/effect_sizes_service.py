import numpy as np
import scipy.stats as stats
import pingouin as pg
from scipy.stats.contingency import association
from statsmodels.stats.multitest import multipletests


def cohens_d(group1, group2):
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std

def hedges_d(group1, group2):
    d = cohens_d(group1, group2)
    n1, n2 = len(group1), len(group2)
    j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return d * j
def eta_squared(*groups: list[float] | np.ndarray):
    arrays  = [np.asarray(g, dtype=float) for g in groups]
    all_values = np.concatenate(arrays)
    grand_mean = np.mean(all_values)

    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in arrays)
    ss_total = np.sum(all_values)

    return float(ss_between / ss_total)

def omega_squared(group1, group2, *groups):
   all_groups = [np.asarray(g, dtype=float) for g in (group1, group2, *groups)]
   f_stat, p_stat = stats.f_oneway(*all_groups)
   k = len(all_groups)
   n_total = sum(len(g) for g in all_groups)
   df_between = k - 1

   denom = df_between * (f_stat - 1) * n_total
   omega_sq = (df_between * (f_stat - 1)) / denom if denom != 0 else np.nan
   return f_stat, p_stat, omega_sq
def rank_biserial_correlation(group1, group2, independent):
    mwu_res = pg.mwu(group1, group2)
    wilcox_res = pg.wilcoxon(group1, group2)
    if independent:
        return mwu_res
    else:
        return wilcox_res
def cramers_v(table):
    v = association(table, method="cramer")
    return v
def bonferroni_correlation(p_values, alpha):
    reject, pvals_corrected, _, alphacbonf = multipletests(
        p_values,
        alpha=alpha,
        method="bonferroni"
    )
    return reject, pvals_corrected, _,alphacbonf
def holm_correlation(p_values, alpha):
    reject, pvals_corrected, _, alphacholm = multipletests(
        p_values,
        alpha=alpha,
        method="holm"
    )
    return reject, pvals_corrected, _, alphacholm
def benjamini_hochberg_correlation(p_values, alpha):
    rejected, adj_pvals , _, _ = multipletests(p_values, alpha=alpha, method="fdr-bh")