import scipy.stats as stats
from typing import Sequence, Any, Literal
# fix overload warnings
def pearson_correction_coefficient(
    x: Sequence[float | int] | Sequence[Sequence[float]],
    y: Sequence[float | int] | Sequence[Sequence[float]],
    *,
    alternative:  Literal["two-sided", "greater", "less"] | None = "two-sided",
    method: Any = None,
    axis: int | None = 0
)-> Any:
    return stats.pearsonr(
        x=x,
        y=y,
        alternative=alternative,
        method=method,
        axis=axis
    )
def spearman_rank_coefficient(
    a: Sequence[float | int] | Sequence[Sequence[float]],
    b: Sequence[float | int] | Sequence[Sequence[float]] | None,
    axis: int | None = 0,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate",
    alternative: Literal["two-sided", "greater", "less"] | None = "two-sided"
)-> Any:
    return stats.spearmanr(
        a=a,
        b=b,
        axis=axis,
        nan_policy=nan_policy,
        alternative=alternative
    )
def kendall_tau(
    x:Sequence[float | int] | Sequence[Sequence[float]],
    y: Sequence[float | int] | Sequence[Sequence[float]],
    *,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate",
    method: Literal["auto", "exact", "asymptotic"] | None = "auto",
    variant: Literal["b", "c"] = "b",
    alternative: Literal["two-sided", "greater", "less"] | None = "two-sided",
    axis: int | None = 0,
    keepdims: bool = False
)-> Any:
    return stats.kendalltau(
        x,
        y,
        nan_policy=nan_policy,
        alternative=alternative,
        method=method,
        variant=variant,
        axis=axis,
        keepdims=keepdims
    )