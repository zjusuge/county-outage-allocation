"""Synthetic walkthrough. No study records or precomputed lists are used."""

from itertools import combinations

from core.priority12 import BATCH, MODELS, init_storm, cross, second, show
from core.representation import decompose, paired_bounds


def demo():
    codes = [f"C{j:02d}" for j in range(1, 12)]
    baseline = [0.92, 0.88, 0.84, 0.61, 0.54, 0.45, 0.40, 0.39, 0.29, 0.20, 0.08]
    updated = [0.87, 0.88, 0.36, 0.76, 0.63, 0.47, 0.43, 0.35, 0.29, 0.20, 0.08]
    priority = {"C01", "C04", "C08"}
    # These illustrative numbers make the eligible cross-group exchange unambiguous.
    records = [50, 40, 60, 35, 75, 50, 25, 12, 20, 9, 8]
    candidates, region, forest, reviews, outcomes = [], [], {}, {}, {}
    for j, c in enumerate(codes):
        priority_share = 0.40 if c in priority else 0.18
        candidates.append(
            dict(
                code=c,
                storm="Illustration",
                age=priority_share,
                wind_T=baseline[j] * 15,
                cutoff="2000-01-01 12:00:00",
                lag="",
                lat=j,
                lon=j,
                logistic=baseline[j],
                hours=40,
                tolerance=10,
                pair=baseline[j],
            )
        )
        region.append(
            dict(peak=1200, rain_hi=1, aux=baseline[j], **{m: baseline[j] for m in MODELS})
        )
        for tag in BATCH:
            forest["demo", c, tag] = {f"fit{n}": baseline[j] for n in range(1, 5)} | {
                m: baseline[j] for m in MODELS
            }
            reviews["demo", c, tag] = {m: updated[j] for m in MODELS}
        reached = 28 if j in (0, 1, 3, 4, 5) else 0
        outcomes[c] = dict(dme=records[j], run_min=reached, run_max=reached)
    storm = init_storm("demo", candidates, region, forest, reviews)
    model = MODELS[0]
    original = storm["fixed"][model]
    choices, _ = cross(storm, model, 0.20, True, [], {})
    first = choices[0] if choices else original
    selected = second(storm, model, first, [], [], {})[0]
    chosen = {codes[i] for i in selected}

    def score(roster):
        hits = {c for c in roster if outcomes[c]["run_min"] > 0}
        return len(hits), len(hits & priority), sum(outcomes[c]["dme"] for c in hits)

    base = score(chosen)
    options = []
    for candidate in combinations(codes, 3):
        roster = set(candidate)
        change = tuple(x - y for x, y in zip(score(roster), base))
        options.append(
            (
                roster,
                len(roster - chosen),
                change,
                paired_bounds(roster, chosen, priority, outcomes),
            )
        )
    return {
        "sample": "Synthetic illustration with supplied scores",
        "ballots": len(storm["ballots"]),
        "reference": show(storm, original),
        "reviewed": show(storm, selected),
        "alternatives": len(options),
        "retrospective_frontier": decompose(options),
    }
