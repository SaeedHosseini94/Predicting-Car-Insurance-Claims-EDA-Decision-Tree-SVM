# Car Insurance Claim Prediction

Predicting whether a customer will file a car insurance claim, using a **Decision Tree** and a **Linear SVM**, with hyperparameter tuning via **GridSearchCV**.

- **Notebook:** [`Car_Insurance_Claim_Analysis.ipynb`](Car_Insurance_Claim_Analysis.ipynb)
- **Kaggle:** <!-- paste Kaggle notebook link here -->
- **LinkedIn post:** <!-- optional: paste post link here -->

## Dataset

`Car_Insurance_Claim_1.csv` contains 10,000 customers and 19 columns:

- **Target:** `OUTCOME` (1 = filed a claim, 0 = no claim)
- **Features (18):** age, gender, race, driving experience, education, income, credit score, vehicle ownership, vehicle year, marital status, children, postal code, annual mileage, vehicle type, speeding violations, DUIs and past accidents
- `ID` is only an identifier and is dropped.

<!-- Add the dataset source and license here before publishing. -->

## Workflow

1. Load the data and drop `ID`
2. Descriptive statistics, missing values, non-numeric variables and class balance
3. Outlier removal with the box-plot (IQR) rule
4. Comparison of `OUTCOME = 0` vs `OUTCOME = 1` (box plots and claim rates per category)
5. Class balancing with random under-sampling
6. One-hot encoding of categorical variables
7. Stratified 80/20 train/test split
8. Decision Tree vs Linear SVM (accuracy and confusion matrices)
9. Feature importance in the Decision Tree
10. SVM hyperparameter tuning with GridSearchCV (5-fold CV)

### Key modelling decisions

- **Missing values** in `CREDIT_SCORE` (9.8%) and `ANNUAL_MILEAGE` (9.6%) are filled with the median.
- **`DUIS` is excluded from outlier removal:** its IQR is 0, so the box-plot rule would flag every customer with a DUI.
- **Under-sampling** (instead of over-sampling) is used so that no duplicated rows can end up in both the train and test sets.
- **`POSTAL_CODE`** is treated as a nominal variable and one-hot encoded.
- **Features are standardized** before the SVM; the scaler is fitted on the training data only (inside a pipeline).
- The Decision Tree depth is limited to 5. An unpruned tree overfits (train accuracy ≈ 1.00, test accuracy 0.768).

## Results

Test set: 1,172 samples (586 per class).

| Model | Train accuracy | Test accuracy | Recall (claim) |
|---|---|---|---|
| Decision Tree (max depth 5) | 0.836 | 0.819 | 0.816 |
| Linear SVM (C=1) | 0.842 | 0.840 | 0.872 |
| Best SVM from GridSearch (RBF, C=1, gamma=0.01) | 0.850 | 0.832 | 0.858 |

**Main findings**

- Claims are concentrated among young, inexperienced drivers, drivers with older vehicles and lower-income customers.
- `DRIVING_EXPERIENCE` is by far the most important variable in the tree (about 56% of total importance), followed by `VEHICLE_OWNERSHIP`, `POSTAL_CODE` and `VEHICLE_YEAR`.
- GridSearch did not improve test accuracy over the default linear SVM; the differences are within cross-validation noise. This suggests the classes are close to linearly separable.
- Counter-intuitively, customers who filed a claim have *fewer* speeding violations, DUIs and past accidents on average. A plausible but unverified explanation is that they are mostly young drivers with short driving records.

## Repository structure

```
.
├── Car_Insurance_Claim_Analysis.ipynb   # full analysis with comments and interpretation
├── Car_Insurance_Claim_1.csv            # dataset (see note above)
├── requirements.txt
└── output_files/
    ├── figures/                         # all plots (PNG)
    └── tables/                          # all tables and reports (CSV / TXT)
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Car_Insurance_Claim_Analysis.ipynb
```

Run all cells. Figures and tables are regenerated in `output_files/`. On Kaggle, add the dataset to the notebook; the file is found automatically under `/kaggle/input/`.

The GridSearch grid is intentionally small to keep the run time short; extend `param_grid` in Step 10 for a finer search.

## License

The code and notebook in this repository are released under the [MIT License](LICENSE). The dataset (`Car_Insurance_Claim_1.csv`) is **not** covered by this license and remains subject to its original terms.
