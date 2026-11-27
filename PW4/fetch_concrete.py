import os
from ucimlrepo import fetch_ucirepo

# 165 = UCI id of the Concrete Compressive Strength dataset
concrete = fetch_ucirepo(id=165)

X = concrete.data.features.copy()   # 8 inputs (own copy, safe to rename)
y = concrete.data.targets           # DataFrame with one column

print(concrete.metadata)
print(concrete.variables)

# rename by position, in the order shown in concrete.variables
X.columns = ["cement", "slag", "ash", "water", "superplastic",
             "coarse_agg", "fine_agg", "age"]
y = y.iloc[:, 0].rename("strength")  # one-column DataFrame -> 1-D Series

print(X.shape, y.shape)
print(X.head())

os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)