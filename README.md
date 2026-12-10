# Data_Projects

A collection of data analysis and machine learning projects in Python and R.

| Project | Language | Type | Summary |
|---|---|---|---|
| [Marathon](Marathon/) | R (via Python notebook) | Statistical modelling | How likely is a NYC, Chicago or CIM finisher to run a Boston qualifying time? A GAMLSS analysis of 344,000 results |
| [The Office](Office/) | Python | Analysis | Did Michael Scott's exit change the show's viewership, ratings and character dynamics? |
| [Elections](Elections/) | R | ML / Kaggle | Predicting county-level Democratic vote share. **1st of 20 teams** |
| [Heart](Heart/) | R | ML / Kaggle | Predicting heart disease from patient data. **2nd of 20 teams** |
| [Google Play Store](GoogleAppStore/) | Python | EDA | What drives app installs and ratings, across 10,000+ apps |

---

## Marathon: Boston Qualifying Chances
A GAMLSS (Generalised Additive Model for Location, Scale and Shape) analysis of every finisher of the NYC, Chicago and California International marathons from 2023 to 2025 (about 344,000 results). Qualifying is decided at the fast end of the finish-time distribution, so the model fits the median, spread, skewness and tail weight, then reads the chance of beating a Boston standard off the fitted distribution. Data: [Kaggle](https://www.kaggle.com/datasets/runningwithrock/2026-boston-marathon-cutoff-prediction-dataset)

- **The race sets the level:** for a 25-year-old US man, the chance of beating the 2026 standard is about 4.5% at NYC, 12.8% at Chicago and 30.0% at CIM.
- **Age and gender:** chances rise with age at NYC and Chicago because standards relax faster than runners slow. Men and women have similar chances at NYC and Chicago, while women do better at CIM.
- **Validation:** fitted on 2025 and tested on the unseen 2023 and 2024 seasons, with predicted qualifying rates within 1.8 percentage points of actual rates on average.

Files: `finalReport.ipynb` (data checks, cleaning, EDA, model selection, results, out-of-sample tests)
Tools: R (`gamlss`, tidyverse) run through Python with `rpy2`, `kagglehub`

## The Office: Michael Scott's Impact
Combines a Kaggle dataset of every line of dialogue with episode data scraped from Wikipedia and IMDb ratings.

- **Viewership:** an interrupted time-series regression shows a drop of about 1.1M viewers at Michael's exit, followed by a faster decline.
- **Character network:** scene co-appearance networks show the cast's interactions became less concentrated around a few characters after he left. Bootstrap intervals support this.

Files: `01_data_prep.ipynb` (scraping, cleaning, merging) → `02_analysis.ipynb` (regression, network analysis)
Tools: pandas, BeautifulSoup, statsmodels, NetworkX, Plotly

## Elections: Predicting Vote Share
Kaggle competition for Stats 101C (Summer 2022). We predicted each county's Democratic vote share from census demographic features, using a stacked ensemble of XGBoost, SVM (radial), glmnet and random forest models built with `caret` / `caretEnsemble`.
**Result: 1st out of 20 teams.**

## Heart: Predicting Heart Disease
Kaggle competition for Stats 101C (Summer 2022). We predicted heart disease from clinical measurements (age, cholesterol, chest pain type, etc.). The approach used KNN imputation for missing values and a `tidymodels` stacked ensemble of random forest, neural net, XGBoost and KNN models, tuned with repeated 10-fold cross-validation.
**Result: 2nd out of 20 teams.**

## Google Play Store: Exploratory Data Analysis
Cleaning and exploring 10,000+ apps to see which factors relate to installs and ratings: category, price, content rating and genre. Data: [Kaggle](https://www.kaggle.com/lava18/google-play-store-apps)
Tools: pandas, matplotlib, seaborn

---

## Running the projects
- **Python:** `pip install pandas numpy matplotlib seaborn statsmodels scipy networkx plotly kaleido requests beautifulsoup4`, then run the notebooks in order.
- **R:** install `tidyverse`, `tidymodels`, `caret`, `caretEnsemble`, `stacks`, `xgboost`, `ranger` and `kknn`, then run the script in each folder.
- **Marathon:** the notebook runs R from Python, so it needs `pip install jupyter rpy2 kagglehub` and the R packages `tidyverse`, `gamlss` and `gamlss.dist`. See [Marathon/README.md](Marathon/README.md) for details.