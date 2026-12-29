"""Matched county states and the retrospective representation frontier."""

CONDITIONS = ("Reported peak", "Peak bound", "Peak and 6 h", "Peak, 6 h and 12 h")


def paired_bounds(incoming_list, baseline, priority, candidates):
    """Worst changes for each criterion, with common counties cancelling."""
    delta = [[0, 0, 0] for _ in range(3)]
    for code in incoming_list ^ baseline:
        r = candidates[code]
        if code in incoming_list:
            sign = 1
            status = [int(int(r["run_min"]) >= threshold) for threshold in (1, 25, 49)]
        else:
            sign = -1
            status = [1, int(int(r["run_max"]) >= 25), int(int(r["run_max"]) >= 49)]
        for j, value in enumerate(status):
            for idx, weight in enumerate((1, int(code in priority), int(r["dme"]))):
                delta[j][idx] += sign * value * weight
    return delta


def decompose(options, level=0):
    """Compute target cost, reselection potential and the one-exchange bound.

    Each option gives a set, exchange count, observed changes (H,O,D) and
    three worst-case change vectors. The baseline must be among the options.
    """
    if level not in range(len(CONDITIONS)):
        raise ValueError("Unknown reporting condition.")
    eligible = []
    for counties, count, observed, intervals in options:
        h, o, d = observed if not level else [min(u) for u in zip(*intervals[:level])]
        if h >= 0:
            eligible.append((d, o, count, "|".join(sorted(counties))))
    if not any(v[:3] == (0, 0, 0) for v in eligible):
        raise ValueError("Include the original list in the feasible set.")
    overall = max(v[0] for v in eligible)
    both = [v for v in eligible if v[1] >= 0]
    optimum = max(v[0] for v in both)
    single = max(v[0] for v in both if v[2] <= 1)
    assert overall >= optimum >= single >= 0

    def best(limit):
        return min((v for v in both if v[2] <= limit), key=lambda v: (-v[0], v[2], v[3]))[3]

    return dict(
        overall_gap=overall,
        cost=overall - optimum,
        room=optimum,
        single=single,
        example=best(len(options)),
        one_example=best(1),
    )
