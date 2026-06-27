"""
app.py — AQI Cross-City Dashboard (Full AI Edition)
Features: SHAP, Forecasting, Anomaly Detection, Concept Drift,
          City Recommender, Meta-Model, AI Report Generator
Run: python app.py  →  http://localhost:5001
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, jsonify, request

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CITIES     = ["Mumbai","Pune","Chennai","Delhi","Kanpur","Lucknow","Bengaluru","Mysuru","Hyderabad"]
BASE_FEAT  = ["PM2.5","PM10","NO2","SO2","CO","O3"]
ENG_FEAT   = BASE_FEAT + ["PM_sum","PM_ratio","AQI_proxy","log_PM25","log_PM10","log_NO2","log_CO"]
ALL_CATS   = ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"]
GROUPS_META= [
    {"key":"Group1_Pune_Chennai_Mumbai",        "train":["Pune","Chennai"],     "test":"Mumbai"},
    {"key":"Group2_Delhi_Kanpur_Lucknow",       "train":["Delhi","Kanpur"],     "test":"Lucknow"},
    {"key":"Group3_Bengaluru_Mysuru_Hyderabad", "train":["Bengaluru","Mysuru"], "test":"Hyderabad"},
]

app    = Flask(__name__)
_CACHE = {}

def eng(df):
    df=df.copy()
    df["PM_sum"]=df["PM2.5"]+df["PM10"]
    df["PM_ratio"]=df["PM2.5"]/(df["PM10"]+1e-6)
    df["AQI_proxy"]=df["PM2.5"]*0.5+df["PM10"]*0.3+df["NO2"]*0.1+df["CO"]*0.1
    df["log_PM25"]=np.log1p(df["PM2.5"])
    df["log_PM10"]=np.log1p(df["PM10"])
    df["log_NO2"]=np.log1p(df["NO2"])
    df["log_CO"]=np.log1p(df["CO"])
    return df

def _aqi_cat(v):
    if v<=50: return "Good"
    if v<=100: return "Satisfactory"
    if v<=200: return "Moderate"
    if v<=300: return "Poor"
    if v<=400: return "Very Poor"
    return "Severe"

def get_models():
    if "xgb_clf" in _CACHE: return _CACHE
    from tensorflow.keras.models import load_model
    print("Loading models…")
    _CACHE["xgb_clf"]  = joblib.load(f"{MODELS_DIR}/xgb_classifier.pkl")
    _CACHE["xgb_reg"]  = joblib.load(f"{MODELS_DIR}/xgb_regressor.pkl")
    _CACHE["lgb_clf"]  = joblib.load(f"{MODELS_DIR}/lgb_classifier.pkl")
    _CACHE["lgb_reg"]  = joblib.load(f"{MODELS_DIR}/lgb_regressor.pkl")
    _CACHE["lstm_clf"] = load_model(f"{MODELS_DIR}/lstm_classifier.keras")
    _CACHE["lstm_reg"] = load_model(f"{MODELS_DIR}/lstm_regressor.keras")
    _CACHE["scaler"]   = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    _CACHE["le"]       = joblib.load(f"{MODELS_DIR}/label_encoder.pkl")
    _CACHE["meta"]     = joblib.load(f"{MODELS_DIR}/meta_model.pkl")
    _CACHE["vec_max"]  = np.load(f"{MODELS_DIR}/city_vecs_max.npy")
    with open(f"{MODELS_DIR}/config.json")        as f: _CACHE["config"]     = json.load(f)
    with open(f"{MODELS_DIR}/evaluation_payload.json") as f: _CACHE["payload"]= json.load(f)
    with open(f"{MODELS_DIR}/all_groups_evaluation.json") as f: _CACHE["all_groups"]=json.load(f)
    with open(f"{MODELS_DIR}/ai_features.json")   as f: _CACHE["ai"]         = json.load(f)
    with open(f"{MODELS_DIR}/combo_results.json") as f: _CACHE["combos"]     = json.load(f)
    print("All models loaded.")
    return _CACHE

def city_vector(city_or_vals):
    """Return raw 6-feature vector for a city name or dict of means."""
    cache = get_models()
    ai = cache["ai"]
    if isinstance(city_or_vals, str):
        s = ai["city_stats"][city_or_vals]
        return np.array([s[f]["mean"] for f in BASE_FEAT], dtype=np.float32)
    return np.array([float(city_or_vals.get(f,0)) for f in BASE_FEAT], dtype=np.float32)

def shap_for_group(group_key):
    ck = f"shap_{group_key}"
    if ck in _CACHE: return _CACHE[ck]
    import shap as shap_lib
    cache = get_models()
    meta  = next((g for g in GROUPS_META if g["key"]==group_key), None)
    if not meta: return None
    tc = meta["test"]
    df = eng(pd.read_csv(f"{DATA_DIR}/{tc}.csv").dropna()).reset_index(drop=True)
    X_s = cache["scaler"].transform(df[ENG_FEAT].values.astype(np.float32))
    ex  = shap_lib.TreeExplainer(cache["xgb_reg"])
    sv  = ex(X_s)
    mean_abs = {f:round(float(v),4) for f,v in zip(ENG_FEAT, np.abs(sv.values).mean(axis=0))}
    sample_shap = [{"date":str(df["Date"].iloc[i]),"aqi":round(float(df["AQI"].iloc[i]),1),
                    "shap":{f:round(float(sv.values[i,j]),3) for j,f in enumerate(ENG_FEAT)}}
                   for i in range(min(200,len(X_s)))]
    ex2 = shap_lib.TreeExplainer(cache["xgb_clf"])
    sv2 = ex2.shap_values(X_s[:100])
    if isinstance(sv2, list):
        clf_shap = {cls:{f:round(float(np.abs(sv2[ci]).mean(axis=0)[fi]),4)
                         for fi,f in enumerate(ENG_FEAT)}
                    for ci,cls in enumerate(cache["le"].classes_)}
    else:
        clf_shap = {cls:{f:round(float(np.abs(sv2[:,fi,ci]).mean()),4)
                         for fi,f in enumerate(ENG_FEAT)}
                    for ci,cls in enumerate(cache["le"].classes_)}
    result = {"group_key":group_key,"test_city":tc,"train_cities":meta["train"],
              "features":ENG_FEAT,"base_features":BASE_FEAT,
              "base_value_reg":float(sv.base_values.mean()),
              "mean_abs_shap":mean_abs,"sample_shap":sample_shap,
              "clf_shap_by_class":clf_shap}
    _CACHE[ck] = result
    return result

def get_dataset_payload():
    if "ds" in _CACHE: return _CACHE["ds"]
    frames={}
    for c in CITIES:
        df=pd.read_csv(f"{DATA_DIR}/{c}.csv")
        df["Date"]=pd.to_datetime(df["Date"])
        frames[c]=df.sort_values("Date").reset_index(drop=True)
    fmeans={c:{f:round(float(frames[c][f].mean()),2) for f in BASE_FEAT} for c in CITIES}
    fmax={f:max(fmeans[c][f] for c in CITIES) or 1.0 for f in BASE_FEAT}
    monthly={}
    for c in CITIES:
        monthly[c]=(frames[c].assign(M=frames[c]["Date"].dt.to_period("M").astype(str))
                    .groupby("M",sort=True)["AQI"].mean().round(2).to_dict())
    all_months=sorted(set(m for v in monthly.values() for m in v))
    monthly_rows=[{"month":m,**{c:monthly[c].get(m) for c in CITIES}} for m in all_months]
    cities_info={}
    catmix={}; catshare={}; fnorm={}; fshare={}
    for c in CITIES:
        df=frames[c]
        counts=df["AQI_Category"].value_counts()
        aligned={b:int(counts.get(b,0)) for b in ALL_CATS}
        pk=df.loc[df["AQI"].idxmax()]
        cities_info[c]={"samples":len(df),"avg_aqi":round(float(df["AQI"].mean()),1),
            "aqi_std":round(float(df["AQI"].std()),1),
            "peak_aqi":round(float(pk["AQI"]),1),"peak_date":pk["Date"].strftime("%Y-%m-%d"),
            "clean_days_pct":round((df["AQI"]<=100).mean()*100,1),
            "unhealthy_days_pct":round((df["AQI"]>200).mean()*100,1),
            "dominant_category":max(aligned,key=aligned.get)}
        catmix[c]=aligned; catshare[c]={b:round(aligned[b]/len(df)*100,1) for b in ALL_CATS}
        fnorm[c]={f:round(fmeans[c][f]/fmax[f],3) for f in BASE_FEAT}
        nt=sum(fnorm[c].values()) or 1.0
        fshare[c]={f:round(fnorm[c][f]/nt*100,1) for f in BASE_FEAT}
    stride=max(1,len(frames[CITIES[0]])//150)
    pm25_dates=frames[CITIES[0]]["Date"].dt.strftime("%Y-%m-%d").tolist()[::stride]
    pm25_trend={c:frames[c]["PM2.5"].rolling(14,min_periods=1).mean().round(2).tolist()[::stride] for c in CITIES}
    _CACHE["ds"]={"city_order":CITIES,"feature_order":BASE_FEAT,"category_order":ALL_CATS,
        "cities":cities_info,"monthly_aqi":monthly_rows,"category_mix":catmix,
        "category_share":catshare,"feature_normalized":fnorm,"feature_contribution_share":fshare,
        "pm25_dates":pm25_dates,"pm25_trend":pm25_trend,"feature_means":fmeans}
    return _CACHE["ds"]

# ── Routes ──────────────────────────────────────────────────────
@app.route("/")
def index():
    cache=get_models()
    return render_template("index.html",
        payload_json    =json.dumps(cache["payload"]),
        dataset_json    =json.dumps(get_dataset_payload()),
        all_groups_json =json.dumps(cache.get("all_groups",{})),
        ai_json         =json.dumps(cache.get("ai",{})))

@app.route("/api/shap/<gk>")
def shap_api(gk):
    try: return jsonify(shap_for_group(gk))
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/recommend", methods=["POST"])
def recommend():
    cache=get_models()
    body=request.get_json(force=True)
    target=body.get("city")
    manual=body.get("manual")   # dict of feature means

    if target and target in CITIES:
        combos=cache["combos"]
        relevant={k:v for k,v in combos.items() if v["test"]==target and v.get("acc",0)>0}
        sorted_c=sorted(relevant.items(),key=lambda x:-x[1]["acc"])
        recs=[{"pair":v["train"],"acc":v["acc"],"mae":v["mae"],"r2":v["r2"]} for _,v in sorted_c[:5]]
        return jsonify({"target":target,"mode":"known","recommendations":recs})

    # Unknown city — use meta-model
    if manual:
        max_v=cache["vec_max"]
        vt=np.array([float(manual.get(f,0)) for f in BASE_FEAT],dtype=np.float32)/max_v
        meta=cache["meta"]
        ai=cache["ai"]
        scores=[]
        for c1,c2 in __import__("itertools").combinations(CITIES,2):
            v1=city_vector(c1)/max_v; v2=city_vector(c2)/max_v
            feat=np.concatenate([v1,v2,vt,np.abs(v1-vt),np.abs(v2-vt),np.abs(v1-v2),
                                 [(v1*vt).sum(),(v2*vt).sum()]]).reshape(1,-1)
            pred_acc=float(meta.predict(feat)[0])
            scores.append({"pair":[c1,c2],"predicted_acc":round(pred_acc,2)})
        scores.sort(key=lambda x:-x["predicted_acc"])
        return jsonify({"target":"Custom City","mode":"meta","recommendations":scores[:5]})

    return jsonify({"error":"Provide city or manual features"}),400

@app.route("/api/predict", methods=["POST"])
def predict():
    cache=get_models()
    b=request.get_json(force=True)
    raw=np.array([float(b.get(k,0)) for k in ["pm25","pm10","no2","so2","co","o3"]],dtype=np.float32)
    pm25,pm10,no2,so2,co,o3=raw
    e=np.array([pm25,pm10,no2,so2,co,o3,pm25+pm10,pm25/(pm10+1e-6),
                pm25*.5+pm10*.3+no2*.1+co*.1,
                np.log1p(pm25),np.log1p(pm10),np.log1p(no2),np.log1p(co)],dtype=np.float32).reshape(1,-1)
    X=cache["scaler"].transform(e).astype(np.float32)
    le=cache["le"]; seq=cache["config"]["seq_len"]
    xc=le.inverse_transform([cache["xgb_clf"].predict(X)[0]])[0]
    xa=round(float(cache["xgb_reg"].predict(X)[0]),2)
    xp=cache["xgb_clf"].predict_proba(X)[0]
    lc=le.inverse_transform([cache["lgb_clf"].predict(X)[0]])[0]
    la=round(float(cache["lgb_reg"].predict(X)[0]),2)
    lp=cache["lgb_clf"].predict_proba(X)[0]
    Xs=np.tile(X,(seq,1))[np.newaxis]
    lstmp=cache["lstm_clf"].predict(Xs,verbose=0)[0]
    lstmc=le.inverse_transform([int(np.argmax(lstmp))])[0]
    lstma=round(float(cache["lstm_reg"].predict(Xs,verbose=0)[0][0]),2)
    vp=(xp+lp+lstmp)/3.0
    vc=le.inverse_transform([int(np.argmax(vp))])[0]
    va=round((xa+la+lstma)/3.0,2)
    proba={cls:round(float(p),4) for cls,p in zip(le.classes_.tolist(),vp)}
    try:
        import shap as sl
        sv=sl.TreeExplainer(cache["xgb_reg"])(X)
        feat_names=cache["config"].get("features",ENG_FEAT)
        shap_d={f:round(float(sv.values[0,i]),3) for i,f in enumerate(feat_names)}
    except: shap_d={}
    return jsonify({"xgb_cat":xc,"xgb_aqi":xa,"lgb_cat":lc,"lgb_aqi":la,
                    "lstm_cat":lstmc,"lstm_aqi":lstma,"vote_cat":vc,"vote_aqi":va,
                    "class_probas":proba,"shap_values":shap_d})

@app.route("/api/all_groups")
def all_groups(): return jsonify(get_models().get("all_groups",{}))

@app.route("/api/ai_features")
def ai_features(): return jsonify(get_models().get("ai",{}))

@app.route("/api/status")
def status(): return jsonify({"models_ready":True})

if __name__=="__main__":
    print("\n"+"="*55)
    print("  AQI Cross-City AI Dashboard — Full Edition")
    print("  http://localhost:5001")
    print("="*55+"\n")
    app.run(debug=True,port=5001)
