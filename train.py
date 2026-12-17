"""Train the RUL model on NASA C-MAPSS (FD001 + FD003, single operating condition).
Split is 80/20 by ENGINE (not by row) so no engine leaks between train and demo sets."""
import json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

SENSORS = {"s4": "LPT outlet temp", "s7": "HPC outlet pressure", "s11": "HPC static pressure",
           "s12": "Fuel flow ratio", "s15": "Bypass ratio"}
FEATS, CAP = list(SENSORS), 125          # RUL is capped at 125 (standard practice)
cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

def load(name, ds):
    df = pd.read_csv(f"data/{name}_{ds}.txt", sep=r"\s+", header=None, names=cols)
    df["engine"] = ds + "-" + df.unit.astype(str).str.zfill(3)
    return df

train = pd.concat([load("train", d) for d in ("FD001", "FD003")], ignore_index=True)
train["rul"] = train.groupby("engine").cycle.transform("max") - train.cycle
train["rul_cap"] = train.rul.clip(upper=CAP)

engines = np.array(sorted(train.engine.unique()))
rng = np.random.default_rng(42); rng.shuffle(engines)
cut = int(len(engines) * 0.8)
tr_e, te_e = set(engines[:cut]), set(engines[cut:])
tr, te = train[train.engine.isin(tr_e)], train[train.engine.isin(te_e)]

model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=6, random_state=0)
model.fit(tr[FEATS], tr.rul_cap)
p = model.predict(te[FEATS])
rmse = float(np.sqrt(mean_squared_error(te.rul_cap, p))); mae = float(mean_absolute_error(te.rul_cap, p))
print(f"engines train/demo: {len(tr_e)}/{len(te_e)}  hold-out RMSE={rmse:.1f} MAE={mae:.1f} cycles")

# Bonus: official NASA test sets (last cycle of each engine vs RUL_FDxxx.txt)
official = {}
for d in ("FD001", "FD003"):
    t = load("test", d); last = t.groupby("unit").tail(1)
    true = pd.read_csv(f"data/RUL_{d}.txt", header=None)[0].clip(upper=CAP).values
    official[d] = float(np.sqrt(mean_squared_error(true, model.predict(last[FEATS]))))
print("official test RMSE (last-cycle, single snapshot):", official)

# Final model: refit on all engines is optional; we keep the 80% model so demo metrics stay honest.
healthy = train[train.rul > 150][FEATS]; failing = train[train.rul < 10][FEATS]
meta = {"features": FEATS, "names": SENSORS, "cap": CAP, "rmse": rmse, "mae": mae, "official_rmse": official,
        "n_train": len(tr_e), "n_demo": len(te_e),
        "min": train[FEATS].min().to_dict(), "max": train[FEATS].max().to_dict(),
        "healthy": healthy.mean().to_dict(), "failing": failing.mean().to_dict()}
joblib.dump(model, "model.joblib"); json.dump(meta, open("meta.json", "w"), indent=1)
te[["engine", "cycle", "rul"] + FEATS].to_csv("demo_engines.csv", index=False)
