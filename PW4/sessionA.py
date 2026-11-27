import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ---------- A2: load, clean, look ----------
df = pd.read_csv("data/concrete.csv")
print("loaded:", df.shape)

print("duplicate rows:", df.duplicated().sum())
print("missing values per column:")
print(df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("after removing duplicates:", df.shape)

# rebuild X and y from the cleaned table
X = df.drop(columns="strength")
y = df["strength"]

print(df.describe())

# strength vs cement and vs age
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(df["cement"], df["strength"], s=10)
axes[0].set_xlabel("cement (kg/m^3)")
axes[0].set_ylabel("strength (MPa)")
axes[1].scatter(df["age"], df["strength"], s=10)
axes[1].set_xlabel("age (days)")
axes[1].set_ylabel("strength (MPa)")
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.savefig("figures/A2_strength_vs_inputs.png", dpi=150)
plt.close()

# ---------- A3: train/test split ----------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("train:", X_train.shape, " test:", X_test.shape)

# ---------- A4: linear regression ----------
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

lin = LinearRegression()
lin.fit(X_train, y_train)               # learn the betas on TRAIN only
pred_train = lin.predict(X_train)
pred_test = lin.predict(X_test)

# fitted equation (for the README)
print("intercept (MPa):", round(lin.intercept_, 4))
for name, b in zip(X.columns, lin.coef_):
    print(f"  {name:13s} {b:+.5f}")

def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

n_tr, p = X_train.shape
r2_tr = r2_score(y_train, pred_train)
lin_row = {
    "train RMSE": np.sqrt(mean_squared_error(y_train, pred_train)),
    "test RMSE": np.sqrt(mean_squared_error(y_test, pred_test)),
    "test MAE": mean_absolute_error(y_test, pred_test),
    "train R2": r2_tr,
    "train adj R2": adj_r2(r2_tr, n_tr, p),
    "test R2": r2_score(y_test, pred_test),
}
print(pd.Series(lin_row).round(3))

# residuals of the test set vs age (log x-axis)
resid = y_test - pred_test
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(X_test["age"], resid, s=12)
ax.axhline(0, color="red")
ax.set_xscale("log")
ax.set_xlabel("age (days, log scale)")
ax.set_ylabel("residual = true - predicted (MPa)")
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/A4_residuals_vs_age.png", dpi=150)
plt.close()

# ---------- A5: polynomial regression ----------
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                         StandardScaler(),
                         LinearRegression())
    poly.fit(X_train, y_train)
    p_feat = poly[0].n_output_features_      # number of features after expansion
    pt = poly.predict(X_train)
    pe = poly.predict(X_test)
    r2_tr = r2_score(y_train, pt)
    rows.append({
        "degree": d,
        "p": p_feat,
        "train RMSE": np.sqrt(mean_squared_error(y_train, pt)),
        "test RMSE": np.sqrt(mean_squared_error(y_test, pe)),
        "train R2": r2_tr,
        "train adj R2": adj_r2(r2_tr, len(X_train), p_feat),
        "test R2": r2_score(y_test, pe),
    })

poly_table = pd.DataFrame(rows)
print(poly_table.round(3).to_string(index=False))

# ---------- A6: classification (does the mix reach 40 MPa?) ----------
from sklearn.neighbors import KNeighborsClassifier

y_class = (df["strength"] >= 40).astype(int)    # 1 = reaches 40 MPa
print(y_class.value_counts(normalize=True).round(3))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class)

Ks = [1, 3, 5, 7, 15, 25, 51, 101]
knn_rows = []
for K in Ks:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    knn.fit(Xc_train, c_train)
    knn_rows.append({"K": K,
                     "train acc": knn.score(Xc_train, c_train),
                     "test acc": knn.score(Xc_test, c_test)})
knn_table = pd.DataFrame(knn_rows)
print(knn_table.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(knn_table["K"], knn_table["train acc"], "o-", label="train")
ax.plot(knn_table["K"], knn_table["test acc"], "s-", label="test")
ax.set_xscale("log")
ax.set_xlabel("K (number of neighbours, log scale)")
ax.set_ylabel("accuracy")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/A6_knn_K.png", dpi=150)
plt.close()

# ---------- A6: chosen K, scaler check, 5 splits ----------
K_best = 7

knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_best))
knn_raw = KNeighborsClassifier(n_neighbors=K_best)      # no scaler
knn_scaled.fit(Xc_train, c_train)
knn_raw.fit(Xc_train, c_train)
print("K =", K_best)
print("test acc with scaler   :", round(knn_scaled.score(Xc_test, c_test), 3))
print("test acc without scaler:", round(knn_raw.score(Xc_test, c_test), 3))

accs = []
for rs in [0, 1, 2, 3, 4]:
    Xa, Xb, ca, cb = train_test_split(
        X, y_class, test_size=0.2, random_state=rs, stratify=y_class)
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_best))
    m.fit(Xa, ca)
    accs.append(m.score(Xb, cb))
print("test acc on 5 splits:", np.round(accs, 3))
print("mean", round(np.mean(accs), 3), " std", round(np.std(accs), 3),
      " range", round(min(accs), 3), "-", round(max(accs), 3))

# ---------- A6: decision tree ----------
from sklearn.tree import DecisionTreeClassifier, export_text

depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_rows = []
for d in depths:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=0)
    t.fit(Xc_train, c_train)
    tree_rows.append({"max_depth": "None" if d is None else d,
                      "leaves": t.get_n_leaves(),
                      "train acc": t.score(Xc_train, c_train),
                      "test acc": t.score(Xc_test, c_test)})
tree_table = pd.DataFrame(tree_rows)
print(tree_table.round(3).to_string(index=False))

# plot (None drawn at x = 12 only for the picture)
xs = [12 if d is None else d for d in depths]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, tree_table["train acc"], "o-", label="train")
ax.plot(xs, tree_table["test acc"], "s-", label="test")
ax.set_xticks(xs)
ax.set_xticklabels([str(d) for d in depths])
ax.set_xlabel("max_depth")
ax.set_ylabel("accuracy")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/A6_tree_depth.png", dpi=150)
plt.close()

# top two levels (the root split is the same for any depth >= 1)
t_full = DecisionTreeClassifier(criterion="entropy", random_state=0)
t_full.fit(Xc_train, c_train)
print(export_text(t_full, feature_names=list(X.columns), max_depth=2))

# ---------- A7: the metrics that matter ----------
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

TREE_DEPTH = 5     # your chosen depth

knn_final = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
knn_final.fit(Xc_train, c_train)
tree_final = DecisionTreeClassifier(criterion="entropy", max_depth=TREE_DEPTH,
                                    random_state=0)
tree_final.fit(Xc_train, c_train)

def metrics_row(name, y_true, y_hat):
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat).ravel()
    return {"model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": accuracy_score(y_true, y_hat),
            "precision": precision_score(y_true, y_hat, zero_division=0),
            "recall": recall_score(y_true, y_hat),
            "F1": f1_score(y_true, y_hat)}

A_metrics = pd.DataFrame([
    metrics_row("KNN K=7", c_test, knn_final.predict(Xc_test)),
    metrics_row(f"tree depth={TREE_DEPTH}", c_test, tree_final.predict(Xc_test)),
])
print(A_metrics.round(3).to_string(index=False))

# thresholds for the KNN probabilities
proba = knn_final.predict_proba(Xc_test)[:, 1]
th_table = pd.DataFrame([
    metrics_row(f"KNN t={t}", c_test, (proba >= t).astype(int))
    for t in [0.3, 0.5, 0.7, 0.9]
])
print(th_table.round(3).to_string(index=False))

os.makedirs("results", exist_ok=True)
A_metrics.to_csv("results/A_metrics.csv", index=False)

# ---------- A8: which ingredients matter? ----------
from sklearn.inspection import permutation_importance

cols = list(X.columns)

# 1) raw and standardised coefficients (regression on strength)
raw_coef = pd.Series(lin.coef_, index=cols)
pipe_std = make_pipeline(StandardScaler(), LinearRegression())
pipe_std.fit(X_train, y_train)
std_coef = pd.Series(pipe_std[-1].coef_, index=cols)

# 2) tree importances (classification tree)
tree_imp = pd.Series(tree_final.feature_importances_, index=cols)

# 3) permutation importance (classification, scored by F1, on the test set)
pi_knn = permutation_importance(knn_final, Xc_test, c_test,
                                scoring="f1", n_repeats=20, random_state=0)
pi_tree = permutation_importance(tree_final, Xc_test, c_test,
                                 scoring="f1", n_repeats=20, random_state=0)

imp = pd.DataFrame({
    "raw coef": raw_coef,
    "std coef": std_coef,
    "tree imp": tree_imp,
    "perm KNN": pi_knn.importances_mean,
    "perm tree": pi_tree.importances_mean,
})
print(imp.round(3))
print("rank |raw coef|:", list(raw_coef.abs().sort_values(ascending=False).index))
print("rank |std coef|:", list(std_coef.abs().sort_values(ascending=False).index))
imp.to_csv("results/A8_importance.csv")

# bar chart for three of the methods
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, s, title in [
    (axes[0], std_coef, "standardised coefficient\n(MPa per 1 std, regression)"),
    (axes[1], tree_imp, "tree importance\n(entropy decrease, classification)"),
]:
    s = s.sort_values()
    ax.barh(s.index, s.values)
    ax.set_title(title)
    ax.grid(True, axis="x")
s = pd.Series(pi_knn.importances_mean, index=cols)
e = pd.Series(pi_knn.importances_std, index=cols)
order = s.sort_values().index
axes[2].barh(order, s[order], xerr=e[order])
axes[2].set_title("permutation importance KNN\n(drop in F1, classification)")
axes[2].grid(True, axis="x")
plt.tight_layout()
plt.savefig("figures/A8_importance.png", dpi=150)
plt.close()

# ---------- Bonus: let physics choose the features ----------
def fit_report(name, Xtr, Xte):
    m = LinearRegression().fit(Xtr, y_train)
    pe = m.predict(Xte)
    return {"model": name, "features": Xtr.shape[1],
            "test RMSE": np.sqrt(mean_squared_error(y_test, pe)),
            "test R2": r2_score(y_test, pe)}

# (1) age -> log(age)
Xb1_tr = X_train.copy()
Xb1_te = X_test.copy()
Xb1_tr["age"] = np.log(Xb1_tr["age"])
Xb1_te["age"] = np.log(Xb1_te["age"])

# (2) also water -> water/binder (Abrams' law)
def with_wb(D):
    D = D.copy()
    D["wb"] = D["water"] / (D["cement"] + D["slag"] + D["ash"])
    return D.drop(columns="water")
Xb2_tr = with_wb(Xb1_tr)
Xb2_te = with_wb(Xb1_te)

bonus = pd.DataFrame([
    fit_report("linear (original)", X_train, X_test),
    fit_report("linear, log(age)", Xb1_tr, Xb1_te),
    fit_report("linear, log(age) + w/b", Xb2_tr, Xb2_te),
])
print(bonus.round(3).to_string(index=False))