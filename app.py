import json, joblib, pandas as pd
from flask import Flask, jsonify, request, render_template

app = Flask(__name__)
model = joblib.load("model.joblib")
meta = json.load(open("meta.json"))
F = meta["features"]
demo = pd.read_csv("demo_engines.csv")          # the 20% of engines the model never saw

def status(rul):
    if rul >= 75: return "ok", "Healthy"
    if rul >= 35: return "warn", "Degrading: schedule inspection"
    return "bad", "Critical: ground the engine"

@app.get("/")
def index(): return render_template("index.html")

@app.get("/api/meta")
def api_meta():
    ids = sorted(demo.engine.unique())
    return jsonify({**meta, "engines": ids})

@app.get("/api/simulate/<eng>")
def simulate(eng):
    d = demo[demo.engine == eng].sort_values("cycle")
    if d.empty: return jsonify(error="unknown engine"), 404
    raw = model.predict(d[F])
    pred = pd.Series(raw).rolling(8, min_periods=1).mean()   # causal smoothing: past cycles only
    return jsonify(engine=eng, cycles=d.cycle.tolist(),
                   true=d.rul.clip(upper=meta["cap"]).tolist(),
                   pred=[round(float(x), 1) for x in pred.clip(0, meta["cap"])],
                   sensors={k: d[k].round(3).tolist() for k in F})

@app.post("/api/predict")
def predict():
    body = request.get_json(force=True)
    try: row = pd.DataFrame([{k: float(body[k]) for k in F}])
    except (KeyError, TypeError, ValueError):
        return jsonify(error=f"send numeric values for {F}"), 400
    rul = float(max(0, min(meta["cap"], model.predict(row)[0])))
    s, label = status(rul)
    return jsonify(rul=round(rul, 1), status=s, label=label, margin=round(meta["rmse"], 1))

if __name__ == "__main__":
    app.run(debug=False, port=5000)
