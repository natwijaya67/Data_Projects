# Boston Qualifying Chances for Marathon Finishers: A GAMLSS Analysis

## Overview

If you finish the New York, Chicago or California International (CIM) marathon, how likely are you to run a Boston Marathon qualifying time, and how do age, gender, the race and where you are from change that chance?

Qualifying is a statement about the *fast end* of the finish-time distribution, not the average, so a model of the mean can't answer it. This project fits a **GAMLSS** (Generalised Additive Model for Location, Scale and Shape) that models the median, spread, skewness and tail weight of finish times, then reads the probability of beating a Boston standard straight off the fitted distribution.

## Data

[2026 Boston Marathon Cutoff Prediction dataset](https://www.kaggle.com/datasets/runningwithrock/2026-boston-marathon-cutoff-prediction-dataset) on Kaggle (`runningwithrock`).

- NYC, Chicago and CIM marathons, 2023 to 2025
- 346,319 raw results, **344,359** after cleaning, from 303,340 distinct athletes
- Files used: `Results.csv`, `Races.csv`, `BQStandards.csv` (plus `Downhill Adjustments.csv` for the download check)

The notebook downloads the data automatically into `./data` using `kagglehub` if the files aren't already there.

## Method

1. **Load and check** the raw data, then **clean** it (drop unknown/non-binary gender codes, cap finish time at 8:20, keep ages 18+, use age-group midpoints for Chicago).
2. **EDA** showing why a GAMLSS is needed: skewed times, light tails after logs, and a spread that changes with age and race.
3. **Choose the distribution** from seven candidate families (BCPE wins on AIC/BIC).
4. **Stepwise term selection** for each of the four parameters (μ, σ, ν, τ) using BIC and held-out log-likelihood.
5. **Refit** the selected model on all 2025 finishers (120,795 runners).
6. **Convert to qualifying probabilities**, accounting for the fact that Boston uses your age on Boston race day.
7. **Validate** out of sample (2023 and 2024), with leave-one-season-out checks and a sensitivity analysis.

## Key findings

- **The race sets the level.** For a 25-year-old US man, the chance of beating the 2026 standard is about 4.5% at NYC, 12.8% at Chicago and 30.0% at CIM.
- **Gender:** chances are similar at NYC and Chicago (women's standards are 30 minutes slower, offsetting slower times), while women do better at CIM (36.7% vs 30.0%).
- **Age:** chances rise with age at NYC and Chicago because standards relax faster than runners slow, and fall after about 70.
- **International runners** are about 12.5 minutes faster than US runners in the same race, age and gender (a selected, fast field).
- **The model generalises.** It keeps about 73% of its advantage over a log-linear baseline on unseen seasons, its 80% and 94% ranges cover 82% and 95% of unseen runners, and predicted qualifying rates are within 1.8 percentage points of actual rates on average.

## Limitations

- "Qualify" means meeting the standard, not being accepted into Boston.
- Results describe groups of finishers, not individuals.
- No race-edition effect (e.g. weather), so a new season can shift rates by a few points.
- A single age curve for men and women likely overstates older men's chances.
- Repeat runners (10.5% of athletes, 21% of results) make standard errors slightly too small.
- Estimates for the oldest ages rest on few runners.

## Repository contents

| File | Description |
|---|---|
| `finalReport.ipynb` | Full analysis: data checks, cleaning, EDA, modelling, results and conclusions |
| `data/` | Kaggle CSVs (created automatically on first run) |
| `fig/` | Figures saved by the notebook |

## Running the notebook

The notebook is Python-hosted but runs the analysis in **R** through `rpy2`.

**Requirements**

- Python 3 with `jupyter`, `rpy2` and `kagglehub`
- R with the packages `tidyverse`, `gamlss`, `gamlss.dist` (and base `splines`)
- Kaggle API credentials configured for `kagglehub` (only needed for the first download)

**Steps**

```bash
pip install jupyter rpy2 kagglehub
```

```r
install.packages(c("tidyverse", "gamlss", "gamlss.dist"))
```

Then open `finalReport.ipynb` in Jupyter and run all cells. The fitting steps can take a while, since model selection fits many GAMLSS models.

## Acknowledgements

Data from the `runningwithrock` Kaggle dataset. Modelling uses the R package [`gamlss`](https://www.gamlss.com/).
