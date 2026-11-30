"""Manual binary completion labels and success-rate errors in percentage points."""

from collections import defaultdict
from numbers import Integral
from statistics import NormalDist, mean


def binomial_ci(successes, trials, confidence=0.95, method="wilson"):
    """Two-sided interval for one binomial success probability, in [0, 1]."""
    if (
        not all(isinstance(n, Integral) for n in (successes, trials))
        or not 0 <= successes <= trials
        or trials < 1
    ):
        raise ValueError("Expected integer successes out of a positive trial count")
    if not 0 < confidence < 1:
        raise ValueError("Expected confidence in (0, 1)")
    tail = (1 - confidence) / 2
    if method == "clopper-pearson":
        from scipy.stats import beta

        return (
            0.0 if successes == 0 else float(beta.ppf(tail, successes, trials - successes + 1)),
            1.0
            if successes == trials
            else float(beta.isf(tail, successes + 1, trials - successes)),
        )
    if method != "wilson":
        raise ValueError("Choose wilson or clopper-pearson")
    z = NormalDist().inv_cdf(1 - tail)
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * (p * (1 - p) / trials + z * z / (4 * trials**2)) ** 0.5 / denominator
    return (0.0 if successes == 0 else center - half, 1.0 if successes == trials else center + half)


def success_rate_gap(simulated, real):
    if not (0 <= real <= 1 and 0 <= simulated <= 1):
        raise ValueError("Expected success probabilities in [0, 1]")
    bias = 100 * (simulated - real)
    return dict(signed_bias=bias, abs_gap=abs(bias))


def summarize_labels(rows, method="wilson", confidence=0.95):
    """Rows identify task, criterion, environment, trial_id and boolean/integer completed."""
    groups = defaultdict(dict)
    criteria = {}
    environments = ("real", "task_centered", "play")
    for row in rows:
        task, criterion, env = row["task"], row["criterion"], row["environment"]
        if not criterion or criteria.setdefault(task, criterion) != criterion:
            raise ValueError("Use one explicit completion criterion per task")
        label = row["completed"]
        if not isinstance(label, Integral) or label not in (0, 1) or env not in environments:
            raise ValueError("Expected a binary completion label and a known environment")
        trials = groups[task].setdefault(env, {})
        if row["trial_id"] in trials:
            raise ValueError("Duplicate completion label")
        trials[row["trial_id"]] = int(label)
    result = {}
    for task, groups_by_env in groups.items():
        if set(groups_by_env) != set(environments):
            raise ValueError("Missing real or simulated trials")
        records = {}
        for env, trials in groups_by_env.items():
            k, n = sum(trials.values()), len(trials)
            records[env] = dict(
                successes=k, trials=n, rate=k / n, ci=binomial_ci(k, n, confidence, method)
            )
        for env in environments[1:]:
            records[env].update(success_rate_gap(records[env]["rate"], records["real"]["rate"]))
        result[task] = records
    if not result:
        raise ValueError("No labeled trials")
    average = {
        env: {
            key: mean(r[env][key] for r in result.values())
            for key in (("rate",) if env == "real" else ("rate", "signed_bias", "abs_gap"))
        }
        for env in environments
    }
    return dict(
        tasks=result, equal_task_mean=average, confidence=confidence, interval_method=method
    )
