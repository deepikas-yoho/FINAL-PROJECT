"""Creates sample data, 5 charts, a churn model and a ticket model."""
from pathlib import Path
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

Path("artifacts").mkdir(exist_ok=True)
rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({"tenure": rng.integers(1, 60, n),
                   "monthly_spend": rng.uniform(200, 5000, n),
                   "tickets": rng.poisson(2, n),
                   "plan": rng.choice(["basic", "pro", "enterprise"], n)})
p = 1 / (1 + np.exp(-(0.6 * df.tickets - 0.08 * df.tenure)))
df["churn"] = (rng.random(n) < p).astype(int)
df.to_csv("data/customers.csv", index=False)

for name, draw in {
    "hist_spend": lambda: plt.hist(df.monthly_spend, bins=30),
    "hist_tenure": lambda: plt.hist(df.tenure, bins=20),
    "bar_plan": lambda: df.plan.value_counts().plot.bar(),
    "line_churn": lambda: df.groupby("tenure").churn.mean().plot(),
    "scatter": lambda: plt.scatter(df.tenure, df.monthly_spend, s=5),
}.items():
    plt.figure(); draw(); plt.title(name); plt.xlabel(name.split("_")[-1])
    plt.ylabel("value"); plt.savefig(f"artifacts/{name}.png"); plt.close()

num = ["tenure", "monthly_spend", "tickets"]
pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan"])])
Xtr, Xte, ytr, yte = train_test_split(df[num + ["plan"]], df.churn,
                                      stratify=df.churn, random_state=42)
model = Pipeline([("pre", pre), ("clf", RandomForestClassifier(max_depth=6, random_state=42))])
model.fit(Xtr, ytr)  # fitted on the training split only
print("F1", f1_score(yte, model.predict(Xte)),
      "AUC", roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
joblib.dump(model, "artifacts/churn.joblib")

texts = ["refund my payment", "charged twice on invoice", "wrong bill amount",
         "app crashes on login", "error when uploading file", "page not loading",
         "cannot reset password", "account is locked", "change my email"]
labels = ["billing"] * 3 + ["technical"] * 3 + ["account"] * 3
ticket = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10)).fit(texts, labels)
joblib.dump(ticket, "artifacts/ticket.joblib")
