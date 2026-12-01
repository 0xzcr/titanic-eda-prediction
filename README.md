# Titanic: EDA and survival prediction

An exploratory analysis of the [Kaggle Titanic](https://www.kaggle.com/competitions/titanic) data, followed by an XGBoost pipeline that predicts who survived. Everything is in `submission.ipynb`, and the predictions are in `my_submission.csv`.

## What the data says

| Question | Finding |
|---|---|
| How many survived? | 38%, so the classes are imbalanced, but not severely |
| Gender | women survived at about 4× the rate of men ("women and children first") |
| Class | 63% of 1st class survived, 47% of 2nd, 24% of 3rd |
| Class or gender? | gender dominates, but men with 1st-class tickets did markedly better |
| Age | children (0–12) survived far more often, boys included |
| Fare | survival rises with fare quartile, from about 20% to 55%; 15 fares of 0 are treated as missing |
| Embarkation | Cherbourg had mostly 1st class and Southampton mostly 3rd, which explains most of the difference |
| Family | small families (2–4) did best; travelling solo or in very large families did worst |

Engineered features:
- `Title`, from the name, with rare titles folded into Mr/Miss;
- family size and family type;
- ticket prefix and ticket length;
- the cabin's deck letter and number of cabins.

## Model

A scikit-learn pipeline: median and most-frequent imputation and one-hot encoding, feeding XGBoost (500 trees, depth 4). Two feature sets are compared with the same stratified 10-fold CV:

| Features | CV accuracy |
|---|---|
| Fare, Pclass, Title, Embarked, family type, ticket features | 0.824 ± 0.029 |
| the same plus Sex, Age and deck | **0.836 ± 0.033** |

The notebook keeps the second set, since the EDA pointed to both Sex and Age. The gap is within one standard deviation, though, so Title (which already encodes sex for most passengers) carries most of the signal.

## Run it

XGBoost's macOS wheel needs Homebrew's `libomp`; Docker avoids that:

```bash
docker run --rm -v "$PWD":/work -w /work -e MPLBACKEND=Agg python:3.12-slim sh -c \
  "pip install -q -r requirements.txt && jupyter nbconvert --to notebook --execute --inplace submission.ipynb"
```

Or, on a machine where XGBoost installs cleanly: `pip install -r requirements.txt && jupyter notebook submission.ipynb`.
