# CSPC Computer Science for Physics and Chemistry

My coursework repository. Each practical is under `PW<n>/Lab <X>/`.

## Setup

Create the environment for a given lab with `conda env create -f "PW<n>/Lab <X>/environment.yml"`, then run `conda activate cspc`.

---

## PW1 - Lab A: Reproducible Foundations

**What I built:**
- The CSPC repository with a conda environment (`environment.yml`), the decay simulation files, three pytest tests and a speed comparison script, all pushed to GitHub.

**Speed comparison (loop vs NumPy):**
- loop : 3.5814 s
- numpy : 0.0003 s
- speed-up: 13502.6 x faster

**Tests:** all passing? yes (3 passed)

**Conclusion:**
- The repository, the environment and the tests all worked. The NumPy version is thousands of times faster than the pure Python loop because it decides all atoms at once with one binomial draw instead of looping over every atom. The exact speed-up changes a little from run to run, because the NumPy time is very small.

## PW1 - Lab B

![Decay Analysis](PW1/Lab%20B/figure.png)

### Data Analysis & Results
The observed data (`decay_observed.csv`) represents a decay process over time. Upon plotting the side-by-side comparison, the scatter points of the observed dataset match the analytical decay law ($N(t) = N_0 e^{-\lambda t}$) with $\lambda = 0.3$.

### Automation
The Snakemake pipeline automates the generation of `figure.png` from `decay_observed.csv` via `plot.py`, re-executing only when the input dataset or script changes.

---

## PW2 - Lab A: Motion from Tracking Data

**What I did:**
- Read the noisy height measurements of a falling object (`freefall.csv`), computed velocity and acceleration with `np.gradient`, integrated the acceleration back with `cumulative_trapezoid`, and plotted position, velocity and acceleration in `motion.png`.

**Results:**
- Mean acceleration: -8.58 m/s^2 (the expected value is -9.81 m/s^2; ignoring the first and last two points gives -9.25 m/s^2)
- Standard deviation of the acceleration: 28.7 m/s^2
- Largest difference between the recovered and the original position: 0.78 m

**Why the acceleration is noisy:**
- Each derivative divides the difference between neighbouring noisy values by a small time step (0.1 s), which magnifies the measurement error, and the acceleration needs two derivatives, so it is much noisier than the position.

**What integrating back showed:**
- Even though the acceleration was very noisy, integrating it twice recovered the position to within 0.78 m, because integration is a sum and the random errors partly cancel out. Differentiation amplifies noise, integration suppresses it.

**Bonus: 2D tracked trajectory:**
- The tracked path in `trajectory.csv` has the shape of a figure eight. I computed the velocity components with `np.gradient` on x and y separately and combined them into the speed sqrt(vx^2 + vy^2); the figure is saved as `trajectory.png`.
- Max speed: 38.69, mean speed: 23.65 (position units per second). The speed rises and falls several times during the run, and the curve is a bit rough because the tracking data is noisy and the derivative amplifies that noise (only one derivative here, so much less than for the acceleration).

---

## PW2 - Lab B: Optimization in Chemistry

**What I did:**
- Compared gradient descent, Newton's method and SLSQP on two functions (`warmup.py`), then used optimization for three chemistry problems: fitting a reaction rate (`kinetics.py`), finding a chemical equilibrium (`equilibrium.py`) and locating a titration equivalence point (`titration.py`, bonus). The plots are `kinetics.png`, `equilibrium.png` and `titration.png`.

**Part 2 - Comparing the three methods:**
- Easy function f(x) = (x-3)^2 + 1: all three methods reach x = 3 (gradient descent 2.99999997, Newton 3.0, SLSQP 3.0).
- Harder function g(x) = x^4 - 3x^2 + x + 5, start x0 = 0: gradient descent (-1.3008) and SLSQP (-1.3009) reach the deep minimum (g = 1.486), but Newton stops at x = 0.170 where g'' = -5.65 < 0, so it is a maximum, not a minimum.
- Start x0 = 2: gradient descent and SLSQP again reach x = -1.30, while Newton reaches x = 1.131 with g'' = 9.35 > 0. That is a minimum, but only the shallow local one (g = 3.93).
- The starting point changed Newton's answer (0.170 vs 1.131) but not the answer of gradient descent and SLSQP. Newton solves g'(x) = 0, so it can land on a maximum or on a local minimum, and the sign of g'' must be checked. On the easy convex function the methods agree, on the harder landscape the starting point and the algorithm matter.

**Part 3 - Reaction rate:**
- Fitted rate constant: k = 0.262 (expected about 0.25). The fitted curve passes through the measured points.

**Part 4 - Chemical equilibrium (H2 + I2 <=> 2 HI, K = 15.6):**
- Newton (root-finding) and SLSQP (minimizing the squared imbalance) agree: x = 0.6638 (difference about 2e-7).
- Equilibrium amounts: H2 = 0.3362 mol, I2 = 0.3362 mol, HI = 1.3277 mol.

**Part 5 (bonus) - Titration:**
- The slope of the pH curve is largest at V = 50.0 mL, so the equivalence point is at 50.0 mL (pH = 7.0 there, largest slope 4.0 pH units per mL).

---

## PW3 --- Data, Distributions, Testing, and Causation

### Session 1 - Characterise the data

#### Task 1 - Loading the data

I loaded `heart.csv` with pandas (`pd.read_csv`): 303 patients and 14 columns, and isolated the four continuous columns `age`, `chol`, `trestbps` and `thalach`.

Source: Heart Disease dataset (Cleveland), UCI Machine Learning Repository (also on Kaggle: "Heart Disease UCI").

#### Task 2 - Shape of the variables

![Histograms](PW3/histograms.png)

Looking at the four histograms, here is how I would describe each variable:

- **age** looks the most "normal" of the four. The values pile up in the middle (around 55-60) and get less frequent on both sides, so it looks like a rough bell. It is a bit bumpy, but there is no strong lean to either side.
- **chol** (cholesterol) is clearly lopsided. Most people sit between about 200 and 280, but the right side stretches out much further than the left. One patient has a value of around 560, far away from everyone else.
- **trestbps** (resting blood pressure) is also a bit lopsided to the right. Most patients are between 120 and 140, and only a few have really high pressure (up to 200).
- **thalach** (max heart rate) is lopsided in the opposite direction. Most values are high (around 150-170), and a smaller group of patients has much lower heart rates, which creates a tail on the left side.

#### Task 3 - Normality check

![Q-Q plots](PW3/qqplots.png)

I used two methods: Q-Q plots (graphical) and the Shapiro-Wilk test (H0: the data is normal; p < 0.05 means not normal).

| variable | Shapiro-Wilk p | verdict |
|---|---|---|
| age | 0.0058 | approximately normal |
| chol | 5.4e-09 | not normal |
| trestbps | 1.5e-06 | not normal |
| thalach | 6.6e-05 | not normal |

- **age**: the points follow the straight line closely and W is very close to 1 (0.986). Shapiro rejects normality formally, but with about 300 patients it detects even tiny deviations, so I treat age as approximately normal.
- **chol**: the points curve away from the line at the upper end (long right tail and one extreme outlier), so it is not normal.
- **trestbps**: the points bend upwards on the right side (right skew), so it is not normal.
- **thalach**: the points fall below the line at the low end (left skew), so it is not normal.

Because thalach is not normal, I used a non-parametric test (Mann-Whitney) in Session 2 instead of the t-test.

### Session 2 - Draw conclusions

#### Task 4 - Is the effect real? (thalach, disease vs healthy)

**Method.** I split thalach into two groups using `target` (1 = disease, n = 165; 0 = healthy, n = 138). In Session 1 thalach was not normal (Shapiro p = 7e-05), and the disease group alone is also not normal (p = 0.0004). Because the t-test assumes normality, I used the non-parametric Mann-Whitney U test instead, two-tailed (H0: the two groups have the same distribution; H1: they differ), alpha = 0.05.

**Result.** U = 17038, p = 9.8e-14 < 0.05, so I reject H0.

**Conclusion.** The two groups clearly differ in maximum heart rate; this is not just chance. The group with target = 1 has the higher values (mean 158.47 vs 139.10). Note: this is the opposite of what is usually expected medically; this dataset version is known to have a flipped target coding in some copies, but I followed the task definition (1 = disease).

**Uncertainty of the means** (mean +- standard error, SE = std / sqrt(n)):

| group | n | mean thalach | SE | approx. 95% CI |
|---|---|---|---|---|
| disease | 165 | 158.47 | 1.49 | [155.48, 161.45] |
| healthy | 138 | 139.10 | 1.92 | [135.25, 142.95] |

![Means with error bars](PW3/thalach_means.png)

The picture agrees with the test: the means are far apart (about 19 bpm), the error bars are small and the confidence intervals do not overlap, so the difference is real.

#### Task 5 - Do age and thalach move together?

**Method.** I computed the Pearson correlation coefficient r between age and thalach. Since thalach is not normal, I also computed the Spearman rank correlation (no normality assumption) as a check.

**Result.** Pearson r = -0.399 (p = 5.6e-13); Spearman rho = -0.398 (p = 6.0e-13).

![age vs thalach](PW3/age_thalach.png)

**Interpretation.** age and thalach move in opposite directions: older patients tend to reach a lower maximum heart rate (on average about 1 bpm less per year, from the trend line). The relationship is moderate (r about -0.4, not close to -1), so there is a lot of scatter around the trend, but it is clearly not due to chance (p < 0.05), and both methods agree. This is a correlation, not proof that age alone causes the drop.

### Dataset 2 - Chemical exposure mystery

#### Task 6 - The naive analysis

I loaded `chemicals_cancer.csv` (1000 patients; columns: benzene, cadmium, pollution_index, age, malignancy) and computed the Pearson correlation between each chemical and malignancy.

| chemical | Pearson r with malignancy | p-value |
|---|---|---|
| benzene | 0.385 | 1.3e-36 |
| cadmium | 0.880 | ~0 |

![Naive scatter plots](PW3/naive_scatter.png)

**Naive conclusion.** Both correlations are statistically significant, but cadmium is far more strongly associated with malignancy (r = 0.88) than benzene (r = 0.38). Taken at face value, cadmium appears to be the cause of malignancy. However, a correlation alone cannot show causation, so this needs to be checked for a confounder (Task 7).

#### Task 7 - Look again (confounder)

**Suspected confounder.** The correlation matrix shows that `pollution_index` is almost the same variable as cadmium (r = 0.98) and is also strongly linked to malignancy (r = 0.90). It is not related to benzene (r = 0.05). Age is not a candidate (r = -0.03 with malignancy). So pollution could be producing the cadmium-malignancy link.

**Method.** I kept only patients with similar pollution (45 < pollution_index < 55, n = 94) and recomputed the Pearson correlations inside this group ("compare like with like"). I repeated it in five pollution bands as a robustness check.

| group | benzene r | cadmium r |
|---|---|---|
| all patients (naive) | 0.385 | 0.880 |
| pollution_index 45-55 | 0.658 (p = 5.8e-13) | -0.04 (p = 0.70) |
In the five bands (width 20), benzene stays at r = 0.68-0.77, while cadmium drops to 0.19-0.31 (the band is wide, so some pollution variation remains).

![Naive vs controlled](PW3/confounder_check.png)

**Conclusion.** Benzene is the real cause of malignancy: its association survives when pollution is held fixed. Cadmium only looked guilty: its association disappears once pollution is controlled, because cadmium follows pollution (r = 0.98) and pollution drives malignancy. A confounder (pollution) created a fake link between cadmium and malignancy.

### Bonus - How unpredictable is a category?

I measured the Shannon entropy H = -sum(p_i * log2(p_i)) of the categorical column `target` (and `sex` for comparison), using `value_counts(normalize=True)` for the proportions. For two categories the maximum is 1 bit (50/50, hardest to guess) and the minimum is 0 (always the same category).

| column | proportions | entropy H |
|---|---|---|
| target | 1: 54.5%, 0: 45.5% | 0.9943 bits |
| sex | 1: 68.3%, 0: 31.7% | 0.9009 bits |

**Interpretation.** `target` is almost perfectly balanced, so its entropy is very close to the maximum of 1 bit: it is very hard to guess whether a random patient has the disease (guessing the most common class is right only 54.5% of the time). `sex` is more lopsided (68% in one category), so it has lower entropy and is a bit easier to guess.

# PW4 – Machine Learning: Supervised and Unsupervised

## Session A – Concrete strength (supervised learning)

### A1. Data

Dataset: UCI Concrete Compressive Strength (UCI id 165), I-C. Yeh (1998), "Modeling of strength of high-performance concrete using artificial neural networks", Cement and Concrete Research, 28(12). It contains 1030 laboratory tests, 8 inputs and 1 output, with no missing values. The download is done in `fetch_concrete.py`, which saves `data/concrete.csv`; `sessionA.py` reads this file, so it does not need the internet.

| name used in code | original name | unit |
|---|---|---|
| cement | Cement | kg/m^3 |
| slag | Blast Furnace Slag | kg/m^3 |
| ash | Fly Ash | kg/m^3 |
| water | Water | kg/m^3 |
| superplastic | Superplasticizer | kg/m^3 |
| coarse_agg | Coarse Aggregate | kg/m^3 |
| fine_agg | Fine Aggregate | kg/m^3 |
| age | Age | days (1-365) |
| strength (target) | Concrete compressive strength | MPa |

The new column names were checked against the order shown in `concrete.variables`.

### A2. Cleaning and first look

- 25 duplicate rows were found and removed (1030 -> 1005 rows); there were no missing values.
- A row that appears twice can land in both the training and the test set, so the model would be tested on an example it has already seen and the test score would look better than it really is (data leakage).
- Scales (`df.describe()`): cement, coarse_agg and fine_agg are in the hundreds to thousands of kg/m^3, while superplastic is only 0-32 and age is 1-365 days. The inputs are on very different numerical scales, so scaling is needed later (polynomial features, KNN distances).
- Strength vs cement (`figures/A2_strength_vs_inputs.png`, left): a positive but very noisy relationship; at the same cement content the strength varies from about 10 to 80 MPa, so cement alone does not determine strength.
- Strength vs age (same figure, right): age takes only a few discrete values (1, 3, 7, 14, 28, 56, 90, ... days). Strength rises quickly at early ages and then flattens (a curve, not a straight line), and the spread is large at every age.

### A3. Split

`train_test_split(X, y, test_size=0.2, random_state=42)` gives 804 training rows and 201 test rows. All models and scalers are fitted on the training part only; the test part is used only for scoring.

### A4. Linear regression

Fitted model (strength in MPa, ingredients in kg/m^3, age in days):

strength = -23.39 + 0.1167*cement + 0.0981*slag + 0.0846*ash - 0.1314*water + 0.3315*superplastic + 0.0155*coarse_agg + 0.0207*fine_agg + 0.1106*age

Units of the coefficients: each ingredient coefficient is in MPa per kg/m^3, the age coefficient is in MPa per day and the intercept (-23.39) is in MPa.

| metric | value |
|---|---|
| train RMSE | 10.00 MPa |
| test RMSE | 11.19 MPa |
| test MAE | 8.90 MPa |
| train R2 | 0.610 |
| train adjusted R2 | 0.606 |
| test R2 | 0.580 |

Train and test errors are close, so the model does not overfit; it underfits (R2 about 0.6).

Residual plot (`figures/A4_residuals_vs_age.png`): the residuals of the test set show a systematic pattern against age. They are mostly negative at 3-7 days, mostly positive at 28-90 days and negative again at 180-360 days (an inverted-U shape). A straight line in age cannot follow the real growth of strength, which is fast at early ages and then flattens. A systematic pattern in the residuals means the model form is wrong (high bias), not that the data is noisy: a more flexible model or a transformed feature is needed.

### A5. Polynomial regression

Pipeline: `PolynomialFeatures(degree=d, include_bias=False)` -> `StandardScaler()` -> `LinearRegression()`.

| degree | p | train RMSE | test RMSE | train R2 | train adj R2 | test R2 |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.00 | 11.19 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.99 | 8.31 | 0.809 | 0.798 | 0.769 |
| 3 | 164 | 4.40 | 5.95 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.33 | 39.41 | 0.979 | 0.945 | -4.206 |

Chosen degree: 3, because it has the lowest test RMSE (5.95 MPa) and the highest test R2 (0.881). The train RMSE keeps falling with the degree, but the test RMSE falls and then rises again (11.19, 8.31, 5.95, 39.41): the bias-variance U-shape.

At degree 4 the model has p = 494 features for only 804 training rows (about 1.6 rows per feature). It almost memorises the training data (train RMSE 2.33) and learns the noise, so it fails on new data: test RMSE 39.41 MPa and test R2 = -4.2, i.e. worse than always predicting the mean (overfitting).

Adjusted R2 alone does not protect against this: it is computed on the training data, only penalises the number of features mildly, and is still the highest at degree 4 (0.945). Only the test error reveals the overfitting.

### A6. Classification: does the mix reach 40 MPa?

Target: y_class = 1 if strength >= 40 MPa, else 0 (35.8% of the mixes are class 1, 64.2% class 0; so always answering "0" would already give 0.642 accuracy). strength is not among the inputs. Split: test_size=0.2, random_state=42, stratify=y_class.

KNN sweep (StandardScaler + KNeighborsClassifier):

| K | train acc | test acc |
|---|---|---|
| 1 | 0.998 | 0.831 |
| 3 | 0.934 | 0.801 |
| 5 | 0.907 | 0.816 |
| 7 | 0.893 | 0.836 |
| 15 | 0.848 | 0.826 |
| 25 | 0.841 | 0.806 |
| 51 | 0.805 | 0.781 |
| 101 | 0.757 | 0.736 |

(figure: figures/A6_knn_K.png)

Chosen K = 7: it has the highest test accuracy (0.836). K = 1 memorises the training data (train 0.998, test 0.831: overfitting), while a very large K lets the majority class dominate the vote and both accuracies fall (underfitting). Note that the test accuracies for K = 5, 7 and 15 differ by only 1-2 points, which is small compared with the noise of a 201-row test set (see the five splits below).

With K = 7, the test accuracy is 0.836 with the scaler and 0.821 without it (a difference of 0.015, about 3 of the 201 test rows).

Five different splits (random_state = 0, 1, 2, 3, 4) give test accuracies 0.801, 0.851, 0.821, 0.836, 0.806: mean 0.823, std 0.019, range 0.801-0.851.

Interpretation: the spread between splits (std 0.019, range 0.05) is as large as the differences we found. The scaler gain (0.015) and the differences between K = 5, 7 and 15 (0.816, 0.836, 0.826) are therefore not meaningful: on this data they cannot be told apart from the randomness of the split. The split with random_state = 42 (0.836) is also slightly above the mean, so the honest estimate of the KNN accuracy is about 0.82 +/- 0.02. We still keep the scaler, because KNN compares distances and raw units (kg/m^3 against days) would make them depend on the units; here its effect happens to be small.

Decision tree (criterion="entropy", random_state=0), sweep over max_depth:

| max_depth | leaves | train acc | test acc |
|---|---|---|---|
| 1 | 2 | 0.755 | 0.701 |
| 2 | 4 | 0.755 | 0.701 |
| 3 | 8 | 0.840 | 0.796 |
| 4 | 16 | 0.869 | 0.826 |
| 5 | 26 | 0.889 | 0.846 |
| 6 | 38 | 0.930 | 0.841 |
| 8 | 61 | 0.973 | 0.856 |
| None | 80 | 0.998 | 0.881 |

(figure: figures/A6_tree_depth.png)

Train-test gap: up to depth 5 it stays small (0.043-0.054) because train and test accuracy rise together. From depth 6 on it grows (0.089, then 0.117 at depth 8 and None): the extra questions mostly memorise noise (overfitting). Depths 1 and 2 give identical accuracy because the second-level splits do not change any prediction.

Chosen depth: 5 (26 leaves, test acc 0.846, gap 0.043). The unlimited tree has the highest test accuracy (0.881), so we lose about 0.035 accuracy by limiting the depth, but we gain a tree that is three times smaller (26 instead of 80 leaves), has the smallest train-test gap and can actually be read and checked by an engineer; the unlimited tree is a black box in practice. Note that the depth was chosen by looking at the test set, which makes the reported test accuracy slightly optimistic (a separate validation set or cross-validation would be cleaner).

Top of the tree (export_text, max_depth=2):

age <= 42
  cement <= 257.70
    water <= 156.20 / water > 156.20
  cement > 257.70
    superplastic <= 0.95 / superplastic > 0.95
age > 42
  superplastic <= 6.45
    fine_agg <= 749.55 / fine_agg > 749.55
  superplastic > 6.45
    cement <= 203.35 / cement > 203.35

Root question: "is age <= 42 days?" (the ages in the data are discrete, so this means 28 days or younger versus 56 days or older). It makes physical sense: cement hydration continues over time, so older concrete is much more likely to reach 40 MPa. On the young branch the next questions are cement (more binder) and water (less water), and on the old branch superplasticiser; all of them agree with the physics of concrete (the age effect is also visible in A2 and in the residual pattern of A4). The tree only shows which questions separate the classes, not that these ingredients cause the strength.

### A7. Metrics

Positive class = "the mix reaches 40 MPa". Test set: 201 rows, 72 of them positive.

| model | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN K=7 | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| tree depth=5 | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |

Dangerous mistake: the false positive (FP): the model says the concrete reaches 40 MPa but it does not, so a weak mix would be used as a strong one. A false negative (FN) only means that a good mix is rejected (a cost, not a danger). The metric that controls FP is precision = TP / (TP + FP) ("when the model says yes, how often is it right?"). With the default threshold 0.5, 15 of the 69 "yes" answers of the KNN are wrong (22%).

Thresholds (KNN K=7; the probability is the share of the 7 neighbours that are class 1, so it only takes the values k/7):

| threshold | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 61 | 23 | 11 | 106 | 0.831 | 0.726 | 0.847 | 0.782 |
| 0.5 | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| 0.7 | 39 | 11 | 33 | 118 | 0.781 | 0.780 | 0.542 | 0.639 |
| 0.9 | 18 | 1 | 54 | 128 | 0.726 | 0.947 | 0.250 | 0.396 |

Chosen threshold: 0.9 (all 7 neighbours must agree). It leaves only 1 false positive (precision 0.947). The price is recall: only 18 of the 72 mixes that really reach 40 MPa are recognised, the other 54 are rejected and would need an extra test (a safer threshold means more rejected good concrete). The threshold 0.7 is worse than 0.5 for our goal: its precision is the same (0.780) but recall drops from 0.750 to 0.542. Note that the precision at 0.9 rests on only 19 "yes" answers (18 TP + 1 FP), so it is a rough estimate. The metrics table is saved in results/A_metrics.csv.

### A8. Which ingredients matter?

| variable | raw coef | std coef | tree importance | permutation KNN | permutation tree |
|---|---|---|---|---|---|
| cement | 0.117 | 12.119 | 0.253 | 0.165 | 0.170 |
| slag | 0.098 | 8.437 | 0.036 | 0.055 | 0.009 |
| ash | 0.085 | 5.440 | 0.037 | 0.016 | 0.000 |
| water | -0.131 | -2.828 | 0.095 | 0.068 | 0.012 |
| superplastic | 0.331 | 1.971 | 0.164 | 0.066 | 0.188 |
| coarse_agg | 0.016 | 1.199 | 0.011 | 0.038 | 0.002 |
| fine_agg | 0.021 | 1.670 | 0.091 | 0.081 | 0.072 |
| age | 0.111 | 6.895 | 0.313 | 0.176 | 0.165 |

(figure: figures/A8_importance.png; table: results/A8_importance.csv.) The raw and standardised coefficients come from the regression on strength; the tree importance and the two permutation importances (score: F1, 20 repeats, test set) come from the classification models (>= 40 MPa).

Raw vs standardised: the ranking by |raw coef| is superplastic, water, cement, age, slag, ash, fine_agg, coarse_agg; by |std coef| it is cement, slag, age, ash, water, superplastic, fine_agg, coarse_agg. Raw coefficients have different units (MPa per kg/m^3 or per day), so they cannot be compared: superplastic has the largest raw coefficient (0.331) only because its values are small (std 5.9 kg/m^3). The standardised coefficient is the raw one times the standard deviation of the column (0.331*5.9 = 1.97 MPa for superplastic, 0.117*104 = 12.2 MPa for cement), i.e. the change in strength for a change of one standard deviation, which is comparable between inputs.

Agreement between methods: partial. age and cement are at or near the top in almost every method (age is first in tree importance and KNN permutation; cement is first in standardised coefficients). superplastic is high for the tree (importance 0.164, permutation 0.188) but low for KNN and for the linear model, and slag is second in the regression but almost unused in the classification; so the importance of an input depends on the model and on the question. In the KNN permutation plot the error bars of water, superplastic, slag and fine_agg overlap, so their order is not reliable; only age and cement clearly stand out.

Physics: age is consistent with the engineers' rule (hydration continues over time), and so is cement. Water has the right sign (-0.131 MPa per kg/m^3) but is only in the middle of the ranking on its own: the rule concerns the water-to-cement ratio, which is not an input (the tree uses cement and water in separate questions), and in this data superplasticiser is used together with less water, so their effects overlap (checked in the Bonus).

A high importance does not tell us that changing the ingredient would change the strength. Importance shows what the model uses for prediction, not what happens under an intervention. The data are observational (the mixes were designed by engineers), so, as in PW3, confounding is possible: e.g. superplasticiser is used in mixes that also have less water and high strength, and the model may use it as a marker of strong concrete. Correlated inputs also share importance.

### Bonus: let physics choose the features

| model | features | test RMSE (MPa) | test R2 |
|---|---|---|---|
| linear (original) | 8 | 11.19 | 0.580 |
| linear, log(age) | 8 | 7.65 | 0.804 |
| linear, log(age) + w/b | 8 | 7.60 | 0.806 |

For comparison, from A5: polynomial degree 2 has 44 features and test R2 0.769, degree 3 has 164 features and test R2 0.881.

Replacing age by log(age) raises the test R2 from 0.580 to 0.804 with the same 8 features: strength grows roughly with the logarithm of age (fast at first, then flatter), which is exactly what the residual pattern in A4 showed. This single physical transformation beats the degree-2 polynomial (0.769) with 5 times fewer features. Replacing water by w/b = water/(cement + slag + ash) (Abrams' law) adds almost nothing (R2 0.804 -> 0.806, RMSE 7.65 -> 7.60): the difference is smaller than the split-to-split noise seen in A6, so it is not meaningful. A likely reason is that the linear model already uses cement and water as separate inputs, and that we put the ratio into a linear model.

Domain knowledge versus flexibility: the physical transformation gives most of the gain (R2 0.58 -> 0.80) cheaply, keeps the model readable (8 coefficients with a meaning) and has no overfitting risk. The flexible polynomial of degree 3 is still better (0.881) but with 164 features it cannot be interpreted, and degree 4 shows how quickly it collapses (test R2 = -4.2). Good features can therefore replace a lot of flexibility; the two could also be combined (not tested here).

## Session B – Wine chemistry (unsupervised learning)

### B1. Data

The data are the UCI Wine data (Forina et al., Institute of Pharmaceutical and Food Analysis and Technologies, Genoa), loaded with `sklearn.datasets.load_wine`. It contains 178 wines from the same region of Italy, grown from three cultivars (grape varieties; 59, 71 and 48 wines). Each wine was chemically analysed and has 13 measurements: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280/od315_of_diluted_wines and proline. The cultivar labels (`wine.target`) are kept aside in `cultivar` and are not used until B6.Citation: Forina, M. et al., PARVUS (Institute of Pharmaceutical and Food Analysis and Technologies, Genoa); copy from the UCI Machine Learning Repository (Lichman, 2013). No missing values; class distribution 59 / 71 / 48.

`X.describe()` (sorted by standard deviation):

| measurement | mean | std | min | max | range |
|---|---|---|---|---|---|
| proline | 746.89 | 314.91 | 278.00 | 1680.00 | 1402.00 |
| magnesium | 99.74 | 14.28 | 70.00 | 162.00 | 92.00 |
| alcalinity_of_ash | 19.49 | 3.34 | 10.60 | 30.00 | 19.40 |
| color_intensity | 5.06 | 2.32 | 1.28 | 13.00 | 11.72 |
| malic_acid | 2.34 | 1.12 | 0.74 | 5.80 | 5.06 |
| flavanoids | 2.03 | 1.00 | 0.34 | 5.08 | 4.74 |
| alcohol | 13.00 | 0.81 | 11.03 | 14.83 | 3.80 |
| od280/od315_of_diluted_wines | 2.61 | 0.71 | 1.27 | 4.00 | 2.73 |
| total_phenols | 2.30 | 0.63 | 0.98 | 3.88 | 2.90 |
| proanthocyanins | 1.59 | 0.57 | 0.41 | 3.58 | 3.17 |
| ash | 2.37 | 0.27 | 1.36 | 3.23 | 1.87 |
| hue | 0.96 | 0.23 | 0.48 | 1.71 | 1.23 |
| nonflavanoid_phenols | 0.36 | 0.12 | 0.13 | 0.66 | 0.53 |

Largest ranges and standard deviations: proline (std 314.91, range 1402) and magnesium (std 14.28, range 92). Smallest: nonflavanoid_phenols (std 0.12, range 0.53), then hue (0.23) and ash (0.27). The largest and smallest standard deviations differ by a factor of about 2600, so the measurements are on completely different numerical scales (proline takes values in the hundreds to thousands, hue is a ratio around 1). This matters for PCA, which maximises variance: a column with a huge variance will dominate it.

### B2. PCA on the raw data

`PCA()` fitted on X (13 columns). Explained variance ratio: PC1 0.9981, PC2 0.0017, PC3 0.0001, PC4 0.0001, PC5-PC13 about 0.0000.

PC1 loadings (sorted by absolute value): proline 0.9998, magnesium 0.0179, alcalinity_of_ash -0.0047, color_intensity 0.0023, alcohol 0.0017, flavanoids 0.0016, total_phenols 0.0010, od280/od315_of_diluted_wines 0.0007, malic_acid -0.0007, proanthocyanins 0.0006, ash 0.0002, hue 0.0002, nonflavanoid_phenols -0.0001.

PC1 is proline alone. PCA looks for the direction of largest variance and does not rescale the columns. From B1, proline has a standard deviation of 315 (variance about 99 000) while the variances of the other 12 measurements add up to only about 225, so the direction of largest variance is essentially the proline axis.

I would not accept this PC1 as "the main chemical difference between the wines". The 99.8% does not describe the chemistry, it describes the units: proline is measured in large numbers (hundreds to thousands), hue is a ratio near 1. If proline were expressed in other units, PC1 would change completely. The result depends on the choice of units, not on the wines, so the data must be scaled first (B3).

### B3. Scale, then PCA again

`StandardScaler` was fitted on X (Z = scaler.fit_transform(X)); check: all column means of Z are 0.0 and all standard deviations are 1.0. Then a new PCA was fitted on Z.

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.3620 | 0.3620 |
| PC2 | 0.1921 | 0.5541 |
| PC3 | 0.1112 | 0.6653 |
| PC4 | 0.0707 | 0.7360 |
| PC5 | 0.0656 | 0.8016 |
| PC6 | 0.0494 | 0.8510 |
| PC7 | 0.0424 | 0.8934 |
| PC8 | 0.0268 | 0.9202 |
| PC9 | 0.0222 | 0.9424 |
| PC10 | 0.0193 | 0.9617 |
| PC11 | 0.0174 | 0.9791 |
| PC12 | 0.0130 | 0.9920 |
| PC13 | 0.0080 | 1.0000 |

(figure: figures/B3_scree.png)

8 components are needed to keep 90% of the variance (7 give only 0.8934). The PC1-PC2 plane keeps 0.5541 (55.4%). Compared with the raw PCA (PC1 = 99.8%), PC1 now carries only 36.2%: the 99.8% was an effect of the units, not of the chemistry.

Loadings of PC1 and PC2 (results/B3_loadings.csv), sorted by PC1:

| measurement | PC1 | PC2 |
|---|---|---|
| flavanoids | 0.423 | -0.003 |
| total_phenols | 0.395 | 0.065 |
| od280/od315_of_diluted_wines | 0.376 | -0.164 |
| proanthocyanins | 0.313 | 0.039 |
| hue | 0.297 | -0.279 |
| proline | 0.287 | 0.365 |
| alcohol | 0.144 | 0.484 |
| magnesium | 0.142 | 0.300 |
| ash | -0.002 | 0.316 |
| color_intensity | -0.089 | 0.530 |
| alcalinity_of_ash | -0.239 | -0.011 |
| malic_acid | -0.245 | 0.225 |
| nonflavanoid_phenols | -0.299 | 0.029 |

PC1 (positive side): wines rich in flavanoids, total phenols and proanthocyanins (the phenolic compounds), with a high OD280/OD315 value, a high hue and a lot of proline. PC1 (negative side): wines with more nonflavanoid phenols, malic acid and alkalinity of ash. So PC1 is mainly a "phenol content" axis: phenol-rich wines on the right, wines with more acid and nonflavanoid phenols on the left.

PC2 (positive side): wines with a high colour intensity, a high alcohol content, a lot of proline, ash, magnesium and some malic acid, i.e. deeply coloured, strong wines. PC2 (negative side): wines with a higher hue and OD280/OD315 ; the loadings of flavanoids (-0.003) and alcalinity_of_ash (-0.011) on PC2 are about zero, so PC2 is independent of the phenol axis. So PC2 is mainly an "intensity of colour and strength" axis.

The sign of a component is arbitrary (PCA may return it multiplied by -1); only the groups of measurements on the same or on opposite sides matter.

Scatter of the wines on the PC1-PC2 plane in one colour (figures/B3_pc1_pc2.png): [to be completed: number of groups guessed by eye]

Scatter of the wines on the PC1-PC2 plane in one colour (figures/B3_pc1_pc2.png): by eye I see 3 groups: one on the left (PC1 < -2, spread along PC2), one at the bottom centre (PC1 from about -2 to 1, PC2 negative) and one on the right (PC1 > 0.5, PC2 mostly positive). The left group is clearly separated, while the bottom and right groups partly overlap near PC1 = 1 and PC2 = -1.5, so the borders are not perfectly clean.

Scree plot (figures/B3_scree.png): the bars drop sharply from PC1 (0.36) and PC2 (0.19) to PC3 (0.11) and then flatten, so there is an elbow at about PC3; the cumulative curve crosses the 0.9 line between PC7 and PC8 (0.8934 and 0.9202).

### Raw versus scaled PCA (summary of B2 and B3)

| | raw data (B2) | scaled data (B3) |
|---|---|---|
| PC1 share of the variance | 0.9981 | 0.3620 |
| PC1 + PC2 | 0.9998 | 0.5541 |
| components needed for 90% | 1 | 8 |
| what PC1 is | proline alone (loading 0.9998) | phenol axis (flavanoids 0.423, total_phenols 0.395, od280/od315 0.376, nonflavanoid_phenols -0.299) |
| K-Means (k = 3) agreement with the cultivars, B6 | 0.702 | 0.966 |

Without scaling, PCA reports the units, not the chemistry: proline has a standard deviation of 315 and nonflavanoid_phenols of 0.12 (B1), so PC1 is proline and carries 99.8% of the variance. After scaling every measurement has the same weight, the information is spread over several components (8 are needed for 90%), PC1 becomes a phenol axis and PC2 a colour intensity and alcohol axis, and K-Means finds the cultivars much better (0.966 against 0.702).

### B4. K-Means

K-Means was fitted on the scaled data Z (`init="k-means++"`, `max_iter=300`).

(a) k = 3, n_init = 1, random_state = 0...7:

| random_state | inertia |
|---|---|
| 0 | 1277.928 |
| 1 | 1278.761 |
| 2 | 1277.928 |
| 3 | 1277.928 |
| 4 | 1279.966 |
| 5 | 1278.761 |
| 6 | 1282.464 |
| 7 | 1278.761 |

The values differ (minimum 1277.928, maximum 1282.464) because K-Means places the starting centres at random and then only slides down to the nearest local minimum of the inertia; different starts end in different local minima. With n_init=10 the algorithm makes 10 complete runs from different starting centres and keeps the one with the lowest inertia; with random_state=0 it gives 1277.928, the best value seen in the eight single runs, so the result no longer depends on a lucky or unlucky start.

(b) n_init=10, random_state=0, k = 1...10 (figure: figures/B4_elbow.png):

| k | inertia | change from k-1 |
|---|---|---|
| 1 | 2314.0 | |
| 2 | 1659.0 | -655.0 |
| 3 | 1277.9 | -381.1 |
| 4 | 1180.7 | -97.2 |
| 5 | 1110.4 | -70.4 |
| 6 | 1044.5 | -65.9 |
| 7 | 996.0 | -48.5 |
| 8 | 944.6 | -51.4 |
| 9 | 913.2 | -31.4 |
| 10 | 864.6 | -48.6 |

Chosen k = 3. The inertia drops a lot from k=1 to 2 (-655) and from 2 to 3 (-381), and then the gain per extra cluster falls to -97 and keeps shrinking slowly: the curve has its elbow at k = 3. This agrees with the three groups seen by eye in the PC1-PC2 scatter (B3) and with the elbow at PC3 in the scree plot.

We cannot choose k by minimising the inertia because it always decreases when k increases (an extra centre can only bring points closer to a centre). With k = 178 every wine is its own cluster and the inertia is 0, but such clusters tell us nothing. The smallest inertia is always at the largest k, so we look for the point after which the improvement becomes small (the elbow).

### B6. The reveal

Cultivar labels were used only now. Crosstab (rows = true cultivar, columns = K-Means cluster; k = 3, n_init=10, random_state=0):

(i) scaled data (13 features):

| cultivar | cluster 0 | cluster 1 | cluster 2 |
|---|---|---|---|
| 0 | 0 | 0 | 59 |
| 1 | 65 | 3 | 3 |
| 2 | 0 | 48 | 0 |

(ii) raw, unscaled data (13 features):

| cultivar | cluster 0 | cluster 1 | cluster 2 |
|---|---|---|---|
| 0 | 0 | 46 | 13 |
| 1 | 50 | 1 | 20 |
| 2 | 19 | 0 | 29 |

(iii) first two principal components of the scaled data:

| cultivar | cluster 0 | cluster 1 | cluster 2 |
|---|---|---|---|
| 0 | 0 | 59 | 0 |
| 1 | 65 | 5 | 1 |
| 2 | 0 | 0 | 48 |

Agreement (for each cluster, the number of wines of its most common cultivar, summed and divided by 178; results/B_agreement.csv):

| version | agreement |
|---|---|
| scaled data (13 features) | 0.966 |
| raw data (13 features) | 0.702 |
| first 2 PCs of scaled data | 0.966 |

Explanation. Raw data (0.702): K-Means uses Euclidean distances, and in the raw data proline has a standard deviation of 315 while the other measurements are far smaller (B1), so PC1 is essentially proline alone (99.8%, B2). The raw K-Means therefore splits the wines almost only by proline. But the centres of clusters 0 and 1 in B5 have almost the same proline (510 and 619); what separates them are phenols, colour and acidity, which the raw distance ignores, so cultivars 1 and 2 get mixed. Scaled data (0.966): after scaling every measurement has standard deviation 1 and contributes equally (B3), so the clusters reflect the whole chemistry (phenols, colour, proline, alcohol). First 2 PCs (0.966): the same agreement and the same number of errors (6, but different wines: 3+3 against 5+1). The two components keep 55.4% of the variance, and the remaining 44.6% is mostly variation within a cultivar, which does not separate the groups, so dropping it does not hurt the clustering (a large variance does not always mean useful group information; here it did).

Interpretation. K-Means never saw the cultivars, yet 172 of the 178 wines (96.6%) end up in the cluster of their own cultivar. The matching is one-to-one: cluster 2 = cultivar 0 (strong, high proline, flavanoids and alcohol), cluster 0 = cultivar 1 (pale, low alcohol and proline), cluster 1 = cultivar 2 (dark, rich in malic acid, few phenols). So the three grape varieties have different chemical fingerprints, and the differences between varieties (mainly phenols/flavanoids, colour intensity, proline and alcohol) are larger than the differences between wines of the same variety. All 6 mistakes come from cultivar 1, which lies chemically between the other two. We chose k = 3 from the elbow before looking at the labels, so the agreement is not tuned to them.

### B7. Automating the lab with Snakemake

The Snakefile in PW4 has four rules: `all` (input: results/A_metrics.csv and results/B_agreement.csv), `fetch` (output: data/concrete.csv; command: python fetch_concrete.py), `session_a` (inputs: data/concrete.csv and sessionA.py; output: results/A_metrics.csv) and `session_b` (input: sessionB.py; output: results/B_agreement.csv).

One command that reproduces all of PW4 (data download, Session A and Session B):

    snakemake --cores 1

(1) `snakemake -n` when all files already existed printed "Nothing to be done (all requested files are present and up to date)": every output existed and was newer than its inputs. After deleting data/ and results/, `snakemake -n` planned 4 jobs: fetch, session_a, session_b and all. The reasons were "Missing output files" for fetch, session_a and session_b, and "Input files updated by another job" for session_a (data/concrete.csv) and for all. The order of the list is not the order of execution: the real order follows the dependencies (fetch before session_a; session_b is independent; all last).

(2) After deleting data/ and results/, `snakemake --cores 1` ran all 4 jobs ("4 of 4 steps (100%) done", about 19 seconds) and recreated data/concrete.csv, results/A_metrics.csv and results/B_agreement.csv. The metrics in the output were identical to those I had before, so the results are reproducible.

(3) Running the same command again printed "Nothing to be done (all requested files are present and up to date)". Snakemake runs a rule only if its output is missing or if one of its inputs is newer than its output; now all outputs exist and none of the inputs changed, so there is nothing to do.

(4) I changed the hyperparameter TREE_DEPTH in sessionA.py from 5 to 4. Snakemake re-ran only `session_a` (reason: "Updated input files: sessionA.py") and `all` ("Input files updated by another job"); "2 of 2 steps" done. `fetch` was not re-run because it has no inputs and its output data/concrete.csv exists, so there is no reason to download the data again. `session_b` was not re-run because its only input, sessionB.py, did not change. (Note: Snakemake compares modification times. My first attempt did not trigger a re-run because I had also run sessionA.py by hand afterwards, which rewrote results/A_metrics.csv and made it newer than the script.) Afterwards I set TREE_DEPTH back to 5 and ran snakemake again, so the results in results/ match the numbers in this README.

### B8. Push and report

All the work of PW4 was committed and pushed to the CSPC repository from the VSCode terminal with git commands (`git add`, `git commit`, `git push`). The PW4/ folder contains the three scripts (`fetch_concrete.py`, `sessionA.py`, `sessionB.py`), the `Snakefile`, `data/` and `results/` (and `figures/` with the plots). The one command that reproduces all of PW4 is `snakemake --cores 1` (see B7).

Where to find what this README reports:

| required content | section |
|---|---|
| Session A: variables and units | A1 |
| Session A: cleaning decisions | A2 |
| Session A: linear equation | A4 |
| Session A: regression and polynomial tables | A4, A5 |
| Session A: K sweep and depth sweep | A6 |
| Session A: metrics table, threshold table and chosen threshold | A7 |
| Session A: importance table and physical interpretation | A8 |
| Session B: raw versus scaled PCA comparison | B2, B3 and the summary table after B3 |
| Session B: scree plot and loadings with chemical interpretation | B3 |
| Session B: choice of k | B4 |
| Session B: cluster descriptions | B5 |
| Session B: agreement table | B6 |
| Session B: Snakemake answers | B7 |

### Bonus (Session B): what do labels buy you?

Split: `test_size=0.25, random_state=42, stratify=cultivar` (133 training wines, 45 test wines). The scaler and the PCA are fitted inside the pipeline, on the training rows only.

| model | test accuracy |
|---|---|
| make_pipeline(StandardScaler(), KNeighborsClassifier(5)) | 0.933 |
| make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)) | 0.933 |

Both supervised models classify 42 of the 45 test wines correctly. The unsupervised K-Means agreement of B6 was 0.966 (172 of 178 wines).

Why this comparison is not completely fair:
1. The K-Means agreement is computed on all 178 wines, the same wines the clustering was fitted on, with no held-out data; the supervised accuracy is measured on 45 wines that the model never saw during training.
2. The agreement uses the labels afterwards to name every cluster (the most common cultivar of each cluster), a favourable matching chosen after seeing the answers; the supervised models get no such help.
3. The test set is very small: one wine is 1/45 = 2.2 points, so 0.933 against 0.966 is a difference of about one to two wines and depends on the split; it is not a meaningful gap.

So here the labels do not give a clearly higher accuracy: the chemistry alone had already revealed almost the same structure (B6). What the labels give is a model that can name the cultivar of a new wine, and an honest accuracy measured on unseen wines. The PCA with only 2 components loses nothing (0.933 in both cases, as in B6 where K-Means gave 0.966 with both).