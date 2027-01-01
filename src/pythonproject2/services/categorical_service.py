import scipy.stats as stats
from typing import Any, Literal, Sequence

ChiSquareLambda = Literal[
    "pearson", "log-likelihood", "freeman-tukey",
    "mod-log-likelihood", "neyman", "cressie-read",
]

def chi_square_contingency(
    observed:Sequence[float | int] | Sequence[Sequence[float]],
    correction: bool = True,
    lambda_: ChiSquareLambda | float | None = None,
    *,
    method: Any = None
) -> Any:
    return stats.chi2_contingency(
        observed=observed,
        correction=correction,
        lambda_=lambda_,
        method=method
    )
def pearson_chi_squared(
    f_obs: Sequence[float | int] | Sequence[Sequence[float]],
    f_exp: Sequence[Sequence[float]] | None = None,
    ddof: int = 0,
    axis: int | None = 0,
    *,
    sum_check: bool = True,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate",
    keepdims: bool = False
) -> Any:
    return stats.chisquare(
        f_obs,
        f_exp,
        ddof,
        axis,
        sum_check=sum_check,
        nan_policy=nan_policy,
        keepdims=keepdims
    )
def fisher_exact_test(
    table: Sequence[Sequence[int]],
    alternative: Literal["two-sided", "greater", "less"] | None = None,
    *,
    method: Any = None
)-> Any:
    return stats.fisher_exact(
        table,
        alternative,
        method=method
    )


