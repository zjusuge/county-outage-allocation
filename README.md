# PEFARR

**Forecasting power outages and prioritizing counties for backup power assessments before storms**

Before landfall, emergency managers may have time to assess only a few counties for backup power. Which communities gain a place on the list when forecasts improve?

The Paired Evaluation of Forecasts, Adaptive Reservations and Representation (PEFARR) framework traces how a forecast changes the assessment list and which populations that list represents. This repository provides the three core algorithms and a self-contained example.

| Research question | Implementation | Main operation |
| :--- | :--- | :--- |
| Where are severe outages likely? | [MORE-SCR](core/more_scr.py) | Learn across five outage thresholds and reconcile county probabilities with regional counts after each of two risk updates. |
| Which counties should receive priority? | [Priority12](core/priority12.py) | Review exchanges between priority and other counties while holding total assessment capacity fixed. |
| Which trade-offs could a different list avoid? | [Representation analysis](core/representation.py) | Separate the cost of preserving priority coverage from the gain attainable by reselecting counties under both coverage targets. |

## Run the example

From the repository root, run the following command with Python 3.10 or later. The example uses the standard library and synthetic forecast scores.

```sh
python -m core
```

The example selects three of eleven counties. Priority12 replaces C03 with C04. Comparing all 165 possible lists then reveals a gap of 50 illustrative records at the overall coverage target. Preserving priority coverage accounts for 15 records. A single exchange could recover the other 35 while meeting both targets.

The [algorithm guide](core/README.md) explains the two forecast updates, the selection procedure and the decomposition. It includes a numerical check of the reconciliation step using the [forecasting dependencies](requirements.txt).

## Findings from the historical study

In year-by-year simulations of 20 US tropical cyclones, MORE-SCR ranked first among nine models for regional accuracy, recall, F1 score, area under the ROC curve and Brier score. It detected **461 of 547** documented severe outages, 29 more than logistic regression.

Each storm allowed three assessments among eleven counties. The three counties with the highest shares of residents aged 60 or older formed the outreach priority group. With one place reserved for this group, both models covered 39 severe outages. Under Priority12, MORE-SCR covered **43** and logistic regression covered **40**. With MORE-SCR forecasts held fixed, adaptive reservations increased coverage in priority counties from **16 to 22** severe outages.

A retrospective comparison of 3,300 lists held each storm’s overall coverage target fixed. Preserving priority coverage accounted for **71.5%** of the aggregate gap between the selected lists and the maximum attainable representation. Reselecting counties could have represented **13,634 additional Medicare beneficiary records** for electricity-dependent medical equipment while meeting both targets. The counts cover selected counties with documented severe outages. A beneficiary may appear in more than one storm.

These results come from the historical analysis reported in the study. The example above illustrates the calculations with synthetic inputs. The historical analysis uses separate county data and evaluation scripts.
