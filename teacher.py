"""Teacher: writes the target output for a (profile, request) prompt.

Every decision the teacher makes (what to exclude, which metric, class weights,
duplicate handling) is derivable from the profile text the model sees. That is
what makes the mapping learnable. Every output is executed and checked by the
verifier before it can enter the training set.
"""
import numpy as np

from profiler import analyze

# ------------------------------------------------------------------ requests
EN_EXPLICIT = [
    "Build a model that predicts `{t}`.",
    "Train a model to predict {t} from the other columns.",
    "I want to predict {t}. Write the full pipeline.",
    "Predict the '{t}' column using everything useful in this data.",
    "Create a {kind} model for {t}.",
]
EN_HUMAN = [
    "Help me predict {h}.",
    "I need a model for {h}.",
    "Can you build something that works out {h}?",
    "Build a model to figure out {h}.",
]
EN_METRIC = {
    "accuracy": ["Overall accuracy is what I care about.", "Maximise accuracy."],
    "macro_f1": ["All classes matter equally, so optimise macro F1.",
                 "Rare classes matter as much as common ones."],
    "r2": ["Optimise R².", "I want it to explain as much variance as possible."],
    "rmse": ["Minimise RMSE.", "Keep the typical error as small as possible, in the original units."],
}
EN_CLEAN = ["Clean the data first.", "Handle missing values and anything suspicious in the columns.",
            "Be careful about leakage."]

# Telugu phrasings (written by Claude - REVIEW before release)
TE_EXPLICIT = [
    "{t} ను అంచనా వేసే మోడల్‌ను నిర్మించండి.",
    "ఈ డేటా నుండి {t} ను ప్రెడిక్ట్ చేసే మోడల్ కావాలి.",
    "మిగిలిన కాలమ్స్ ఆధారంగా {t} ను అంచనా వేయండి.",
]
TE_METRIC = {
    "accuracy": ["మొత్తం ఖచ్చితత్వం (accuracy) ఎక్కువగా ఉండాలి.",
                 "accuracy ను గరిష్ఠం చేయండి."],
    "macro_f1": ["అన్ని క్లాసులు సమానంగా ముఖ్యం, కాబట్టి macro F1 ఉపయోగించండి.",
                 "తక్కువ ఉన్న క్లాసులపై కూడా బాగా పనిచేయాలి (macro F1)."],
    "r2": ["R² విలువ ఎక్కువగా ఉండేలా చూడండి.",
           "మోడల్ వేరియన్స్‌ను ఎక్కువగా వివరించాలి (R²)."],
    "rmse": ["RMSE తగ్గించండి.",
             "సగటు తప్పు (RMSE) వీలైనంత తక్కువగా ఉండాలి."],
}
TE_CLEAN = ["డేటాను ముందుగా శుభ్రం చేయండి.",
            "లీకేజ్ విషయంలో జాగ్రత్త వహించండి."]
TE_CLOSING = ("ఈ స్క్రిప్ట్‌ను నడిపిస్తే మోడల్ model.joblib "
              "ఫైల్‌గా సేవ్ అవుతుంది, చివరి లైన్‌లో "
              "ఫలితం JSON రూపంలో వస్తుంది.")
EN_CLOSING = ("Run it as `python solution.py`. The fitted pipeline is saved to model.joblib and the "
              "final line printed is the result as JSON.")

METRICS = {"classification": ["accuracy", "macro_f1"], "regression": ["r2", "rmse"]}


def majority_share(df, target) -> float:
    return float(df[target].value_counts(normalize=True).iloc[0])


def default_metric(df, target, task) -> str:
    """Rule shown to the model: no metric stated -> r2 for regression; macro_f1
    when the majority class holds >= 70% of rows, else accuracy."""
    if task == "regression":
        return "r2"
    return "macro_f1" if majority_share(df, target) >= 0.70 else "accuracy"


def make_request(rng, df, target, task, lang):
    """Returns (request_text, metric)."""
    humanized = rng.random() < 0.35
    h = target.replace("_", " ").lower()
    stated = rng.random() < 0.6
    metric = str(rng.choice(METRICS[task])) if stated else default_metric(df, target, task)
    if lang == "te":
        parts = [str(rng.choice(TE_EXPLICIT)).format(t=target)]
        if stated:
            parts.append(str(rng.choice(TE_METRIC[metric])))
        if rng.random() < 0.4:
            parts.append(str(rng.choice(TE_CLEAN)))
    else:
        first = (str(rng.choice(EN_HUMAN)).format(h=h) if humanized
                 else str(rng.choice(EN_EXPLICIT)).format(t=target, kind=task))
        parts = [first]
        if stated:
            parts.append(str(rng.choice(EN_METRIC[metric])))
        if rng.random() < 0.4:
            parts.append(str(rng.choice(EN_CLEAN)))
    return " ".join(parts), metric


# ------------------------------------------------------------------ decisions
def decide_exclusions(df, target):
    info, pairs = analyze(df)
    excluded = {}
    for c, v in info.items():
        if c == target:
            continue
        f = v["flags"]
        if "constant" in f:
            excluded[c] = "constant"
        elif "id-like" in f:
            excluded[c] = "id-like"
        elif "datetime-like" in f:
            excluded[c] = "datetime-like text"
    for a, b in pairs:
        if target in (a, b):
            other = b if a == target else a
            excluded.setdefault(other, f"duplicates target {target}")
        elif a not in excluded and b not in excluded:
            excluded[b] = f"duplicates {a}"
    return excluded


def pick_model(task, n_rows, rng):
    opts = ["rf", "hgb", "lin"] + (["gb"] if n_rows <= 8000 else [])
    w = {"rf": 0.35, "hgb": 0.30, "gb": 0.20, "lin": 0.15}
    p = np.array([w[o] for o in opts])
    return str(rng.choice(opts, p=p / p.sum()))


MODEL_SPEC = {
    # key: (import line, constructor template, needs_scaling)
    ("classification", "rf"): ("from sklearn.ensemble import RandomForestClassifier",
                               "RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1{cw})", False),
    ("classification", "hgb"): ("from sklearn.ensemble import HistGradientBoostingClassifier",
                                "HistGradientBoostingClassifier(random_state=42)", False),
    ("classification", "gb"): ("from sklearn.ensemble import GradientBoostingClassifier",
                               "GradientBoostingClassifier(random_state=42)", False),
    ("classification", "lin"): ("from sklearn.linear_model import LogisticRegression",
                                "LogisticRegression(max_iter=2000{cw})", True),
    ("regression", "rf"): ("from sklearn.ensemble import RandomForestRegressor",
                           "RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)", False),
    ("regression", "hgb"): ("from sklearn.ensemble import HistGradientBoostingRegressor",
                            "HistGradientBoostingRegressor(random_state=42)", False),
    ("regression", "gb"): ("from sklearn.ensemble import GradientBoostingRegressor",
                           "GradientBoostingRegressor(random_state=42)", False),
    ("regression", "lin"): ("from sklearn.linear_model import Ridge", "Ridge(alpha=1.0)", True),
}
METRIC_CODE = {
    "accuracy": ("accuracy_score", "accuracy_score(y_test, pred)"),
    "macro_f1": ("f1_score", 'f1_score(y_test, pred, average="macro")'),
    "r2": ("r2_score", "r2_score(y_test, pred)"),
    "rmse": ("mean_squared_error", "np.sqrt(mean_squared_error(y_test, pred))"),
}


def render_code(target, task, metric, drop_cols, drop_dups, model_key, class_weight):
    imp, ctor, scale = MODEL_SPEC[(task, model_key)]
    ctor = ctor.format(cw=', class_weight="balanced"' if class_weight and model_key in ("rf", "lin") else "")
    metric_import, metric_expr = METRIC_CODE[metric]
    sk_imports = sorted([
        "from sklearn.compose import ColumnTransformer", imp,
        "from sklearn.impute import SimpleImputer",
        f"from sklearn.metrics import {metric_import}",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.pipeline import Pipeline",
        "from sklearn.preprocessing import OneHotEncoder" + (", StandardScaler" if scale else ""),
    ], key=lambda s: s.split()[1])
    num_steps = '("imputer", SimpleImputer(strategy="median"))' + (', ("scaler", StandardScaler())' if scale else "")
    strat = "y if y.value_counts().min() >= 2 else None" if task == "classification" else "None"
    lines = ["import json", "", "import joblib", "import numpy as np", "import pandas as pd", *sk_imports, "",
             'df = pd.read_csv("data.csv")', f'target = "{target}"']
    if drop_dups:
        lines.append("df = df.drop_duplicates()")
    lines += [
        "df = df.dropna(subset=[target])",
        f"drop_cols = {drop_cols!r}",
        "X = df.drop(columns=[target] + drop_cols)",
        "y = df[target]",
        "",
        'numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()',
        "categorical_cols = [c for c in X.columns if c not in numeric_cols]",
        "",
        "preprocess = ColumnTransformer(",
        "    [",
        f'        ("num", Pipeline([{num_steps}]), numeric_cols),',
        '        ("cat", Pipeline([',
        '            ("imputer", SimpleImputer(strategy="most_frequent")),',
        '            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),',
        "        ]), categorical_cols),",
        "    ],",
        '    remainder="drop",',
        ")",
        f'model = Pipeline([("preprocess", preprocess), ("model", {ctor})])',
        "",
        "X_train, X_test, y_train, y_test = train_test_split(",
        f"    X, y, test_size=0.2, random_state=42, stratify={strat}",
        ")",
        "model.fit(X_train, y_train)",
        "pred = model.predict(X_test)",
        f"score = float({metric_expr})",
        "",
        'joblib.dump(model, "model.joblib")',
        "print(json.dumps({",
        f'    "target": target, "task": "{task}", "metric_name": "{metric}",',
        '    "metric_value": round(score, 4), "features_used": X.columns.tolist(),',
        "}))",
    ]
    return "\n".join(lines) + "\n"


def solve(df, target, task, metric, rng, lang="en"):
    """Returns (completion_text, decisions)."""
    excluded = decide_exclusions(df, target)
    drop_dups = int(df.duplicated().sum()) > 0
    imbalanced = task == "classification" and majority_share(df, target) >= 0.75
    model_key = pick_model(task, len(df), rng)
    code = render_code(target, task, metric, list(excluded), drop_dups, model_key, imbalanced)
    excl_txt = ", ".join(f"{c} ({why})" for c, why in excluded.items()) or "none"
    notes = []
    if drop_dups:
        notes.append("duplicate rows removed before the split")
    if imbalanced and model_key in ("rf", "lin"):
        notes.append("class_weight balanced because one class dominates")
    head = (f"ASSUMPTIONS\n- target: {target}\n- task: {task}\n- metric: {metric}\n"
            f"- excluded: {excl_txt}\n")
    if notes:
        head += f"- notes: {'; '.join(notes)}\n"
    closing = TE_CLOSING if lang == "te" else EN_CLOSING
    completion = f"{head}\n```python\n{code}```\n\n{closing}\n"
    return completion, dict(excluded=excluded, model=model_key, drop_dups=drop_dups, imbalanced=imbalanced)
