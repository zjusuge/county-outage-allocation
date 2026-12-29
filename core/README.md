# PEFARR core algorithms

The three modules trace an assessment decision from a county forecast to a choice of counties and, once outage reports become available, to the population represented by that choice. Selection and retrospective evaluation use separate inputs.

| Question | Entry point | Output |
| :--- | :--- | :--- |
| Where are severe outages likely? | [more_scr.py](more_scr.py) · `forecast_batches` | County probabilities for each batch of fits |
| Which counties enter the assessment list? | [priority12.py](priority12.py) · `init_storm`, `cross`, `second` | A reference list and the result of each review |
| How much scope remains to change the list? | [representation.py](representation.py) · `paired_bounds`, `decompose` | Target cost, reselection potential and the gain attainable with one exchange |

## A worked example

From the directory containing `core/`, run the following command with Python 3.10 or later.

```sh
python -m core
```

[The example](demo.py) supplies synthetic scores for eleven counties. The procedure produces twelve whole-list ballots for each of nine models. The reference list for MORE-SCR contains C01, C02 and C03. Adaptive review replaces C03 with C04.

The example then evaluates all 165 three-county lists. Preserving overall coverage leaves a gap of 50 illustrative records between the reviewed list and the maximum. Preserving priority coverage as well accounts for 15 records. Replacing C02 with C05 captures the remaining 35. These values illustrate the calculation with synthetic inputs.

## 1. Forecasting with MORE-SCR

`forecast_batches(train, test, earlier, batches, reference=False)` takes a labeled training panel, the full forecast footprint for the target year, historical predictor rows and a mapping from batch identifiers to seeds. Its generator yields the batch identifier, a probability vector in test-row order and the forest estimates used in the reference procedure. The numerical model uses the dependencies in `requirements.txt`. The worked example uses the Python standard library.

The model fits a shared-slope estimator and a forest across thresholds of 100, 300, 1,000, 3,000 and 10,000 accounts without power. The study defines a severe outage at the central threshold of 1,000 accounts. At each of two reconciliation steps, a common shift to the county log odds preserves their order within the storm while aligning their sum on the probability scale with the expected regional count.

$$
\sum_{i \in F_e} \operatorname{logit}^{-1}(z_{ei}^{(s)} + b_e^{(s)}) = \widehat N_e^{(s)}, \qquad s \in \{1,2\}.
$$

Here $F_e$ includes every county in the forecast footprint, $z$ is the score before reconciliation, and $b$ is the shift found by `project`. The first step combines the shared-slope and forest estimates in `mix`. The second incorporates the constrained boosting estimate in `forecast_batches`. Subsequent averaging and local adjustment can change the final sum.

### Check both reconciliation steps

The following example uses two synthetic forecast regions and five counties. The model first reconciles the shared-slope and forest estimates. It then combines the updated county probabilities with a boosting estimate and reconciles a second time. Each assertion compares the sum of the updated probabilities with the target count in each region.

Install the numerical dependencies from the repository root in a Python 3.13 environment.

```sh
python -m pip install -r requirements.txt
```

Run the following code from the same directory.

```python
import numpy as np
from core.more_scr import link, mix, project

region = np.array([0, 0, 0, 1, 1])
shared = np.array([0.10, 0.25, 0.55, 0.60, 0.70])
forest = np.array([0.20, 0.20, 0.50, 0.90, 0.80])
contrast = np.array([0.1, -0.2, 0.3, -0.1, 0.2])
boost = np.array([0.15, 0.30, 0.60, 0.80, 0.65])

first, _ = mix(shared, forest, contrast, region)
target1 = (shared + forest) / 2
target2 = (first + boost) / 2
second = project((link(first) + link(boost)) / 2, region, target2)

for updated, target in [(first, target1), (second, target2)]:
    count = np.bincount(region, weights=updated)
    expected = np.bincount(region, weights=target)
    np.testing.assert_allclose(count, expected, rtol=0, atol=1e-8)
    print(count.round(3))
```

The expected regional counts are `[0.9, 1.5]` after the first update and `[0.975, 1.475]` after the second. These values describe the two intermediate reconciliation steps.

## 2. Selecting counties with Priority12

`init_storm` evaluates complete lists of three counties. Of the 165 possible lists, 109 contain at least one of the three outreach priority counties. Each batch uses four fits to compare feasible lists by squared regret. When no county reaches the alert threshold and the regional screening criteria hold, a fallback considers geographic separation and forecast outage burden. The most frequent whole list across the twelve ballots becomes the reference for that model.

`cross` considers exchanges across the priority boundary. The historical procedure uses earlier years to determine when this review is active and how much variation to allow in secondary criteria. `second` evaluates evidence from equipment counts and model agreement before considering further priority expansion. It also returns the Paired12 sensitivity decision. The [example](demo.py) shows how to pass a single storm through both reviews.

## 3. Measuring representation under matched targets

For each storm, let $D$ denote the number of equipment records in selected counties with documented severe outages. Let $U$ be the largest attainable count at the selected list’s overall coverage and $V$ the largest count that also preserves its priority coverage. Both constraints are minimum counts.

$$
U-D = \underbrace{U-V}_{\text{target cost}} + \underbrace{V-D}_{\text{reselection potential}}.
$$

`decompose` evaluates a set of alternatives that includes the selected list. Each entry specifies its counties, the number of exchanges, changes in overall hits, priority hits and records, and the corresponding bounds from `paired_bounds`. The function reports `cost`, `room` and `single`. The last quantity limits the change to one county while retaining both targets.

For incomplete reporting, `paired_bounds` assigns each county the same outage state in both lists. A county present in both lists therefore contributes zero to their difference. The comparison quantifies opportunities for retrospective review. Local service requests and available backup power would inform a subsequent assessment of unmet need.
