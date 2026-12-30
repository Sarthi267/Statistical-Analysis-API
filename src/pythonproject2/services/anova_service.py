from typing import Any, Literal, Sequence
import scipy.stats as stats
def one_way_anova(
    *samples: Sequence[float],
    equal_var: bool = True,
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate",
    )-> Any:
    return stats.f_oneway(
        *samples,
        equal_var=equal_var,
        nan_policy=nan_policy,
    )

def kruskal_wallis_h_test(
    *samples: Sequence[float],
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate"
) -> Any:
    return stats.kruskal(
        *samples,
        nan_policy=nan_policy
    )
def friedman_chi_square(
    *samples: Sequence[float],
    nan_policy: Literal["propagate", "raise", "omit"] = "propagate"
) -> Any:
    return stats.friedmanchisquare(
        *samples,
        nan_policy=nan_policy
    )
def tukey_hsd(
    *samples: Sequence[float],
     equal_var: bool = True,
)-> Any:
    return stats.tukey_hsd(
        *samples,
        equal_var=equal_var
    )