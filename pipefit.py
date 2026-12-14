#!/usr/bin/env python3
"""Pipefit — tiny agent-native ML modeling tool over scikit-learn semantics.

Pipe-style DSL compiling to a leakage-safe Pipeline:
  data:csv=path,target=y,features=a+b | split:test=0.25,seed=7,stratify
  | impute:median | scale:standard | model:logreg(C=1.0) | eval:acc,f1,ece

Backend: scikit-learn Pipeline when sklearn is installed; otherwise a
stdlib-only fallback core (logreg / knn / tree / gnb / ridge) with the
same DSL and semantics. The backend used is always reported.
Stdlib only. No installs. Local only.
"""
import csv, json, math, pickle, random, re, sys
from collections import Counter, defaultdict

VERSION = "0.1.0"

# ---------------------------------------------------------------- DSL parse
def parse(script):
    steps = []
    for raw in script.split("|"):
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            name, rest = raw.split(":", 1)
        else:
            name, rest = raw, ""
        name, rest = name.strip().lower(), rest.strip()
        args, kwargs = [], {}
        # model:logreg(C=1.0) form
        m = re.match(r"^([a-z_]+)\((.*)\)$", rest)
        if m:
            args.append(m.group(1))
            rest = m.group(2)
        for part in _split_top(rest):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                kwargs[k.strip()] = _val(v.strip())
            else:
                args.append(part)
        steps.append({"step": name, "args": args, "kwargs": kwargs})
    if not steps or steps[0]["step"] != "data":
        raise ValueError("script must start with data:...")
    return steps

def _split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out

def _val(v):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v

# ---------------------------------------------------------------- data load
def load_data(step):
    kw = step["kwargs"]
    target = kw.get("target")
    if not target:
        raise ValueError("data step needs target=<column>")
    feats = kw.get("features")
    feat_list = str(feats).split("+") if feats else None
    rows = []
    if "csv" in kw:
        with open(kw["csv"], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        source = f"csv:{kw['csv']}"
    elif "jsonl" in kw:
        with open(kw["jsonl"], encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        source = f"jsonl:{kw['jsonl']}"
    elif step["args"] and step["args"][0] in ("iris", "wine", "digits", "breast_cancer"):
        rows, feat_list, target = _sklearn_dataset(step["args"][0])
        source = f"sklearn-dataset:{step['args'][0]} (real bundled dataset)"
    else:
        raise ValueError("data needs csv=<path>, jsonl=<path>, or a sklearn dataset name")
    rows = [r for r in rows if r.get(target) not in (None, "")]
    if feat_list is None:
        feat_list = [c for c in rows[0] if c != target]
    X, y = [], []
    for r in rows:
        X.append([_coerce(r.get(c)) for c in feat_list]); y.append(r[target])
    return X, y, feat_list, source

def _coerce(v):
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v

def _sklearn_dataset(name):
    try:
        from sklearn import datasets
    except ImportError:
        raise ValueError(f"dataset '{name}' needs scikit-learn, which is not installed; use csv=/jsonl=")
    bunch = getattr(datasets, "load_" + name)()
    rows = []
    for xi, yi in zip(bunch.data, bunch.target):
        row = {fn: float(v) for fn, v in zip(bunch.feature_names, xi)}
        row["target"] = str(bunch.target_names[yi]) if hasattr(bunch, "target_names") else float(yi)
        rows.append(row)
    return rows, list(bunch.feature_names), "target"

# ---------------------------------------------------------------- transforms
class Imputer:
    """Numeric columns: median/mean fill. Categorical columns (any string
    values): preserved as-is, missing filled with train mode — so
    impute-before-encode does not destroy categories."""
    def __init__(self, strategy="median", preserve_cat=True):
        self.strategy, self.preserve_cat = strategy, preserve_cat
    def fit(self, X):
        self.fill_ = []; self.cat_ = []
        for j in range(len(X[0])):
            col = [row[j] for row in X]
            is_cat = self.preserve_cat and any(isinstance(v, str) for v in col)
            self.cat_.append(is_cat)
            if is_cat:
                vals = [v for v in col if v is not None]
                self.fill_.append(Counter(vals).most_common(1)[0][0] if vals else "")
                continue
            vals = sorted(v for v in col if isinstance(v, (int, float)))
            if not vals:
                self.fill_.append(0.0)
            elif self.strategy == "mean":
                self.fill_.append(sum(vals) / len(vals))
            else:
                n = len(vals)
                self.fill_.append(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2)
        return self
    def transform(self, X):
        out = []
        for row in X:
            r = []
            for j, v in enumerate(row):
                if self.cat_[j]:
                    r.append(self.fill_[j] if v is None else v)
                else:
                    r.append(float(v) if isinstance(v, (int, float)) else self.fill_[j])
            out.append(r)
        return out

class Scaler:
    """Numeric columns scaled; categorical columns pass through untouched
    (scale-before-encode is legal). Missing numeric values pass through as
    None — put impute before scale if the data has gaps."""
    def __init__(self, kind="standard", preserve_cat=True):
        self.kind, self.preserve_cat = kind, preserve_cat
    def fit(self, X):
        self.lo_, self.hi_, self.mu_, self.sd_, self.cat_ = [], [], [], [], []
        for j in range(len(X[0])):
            col = [row[j] for row in X]
            is_cat = self.preserve_cat and any(isinstance(v, str) for v in col)
            self.cat_.append(is_cat)
            nums = [float(v) for v in col if isinstance(v, (int, float))]
            if is_cat or not nums:
                self.lo_.append(0.0); self.hi_.append(1.0)
                self.mu_.append(0.0); self.sd_.append(1.0)
                continue
            mu = sum(nums) / len(nums)
            sd = math.sqrt(sum((v - mu) ** 2 for v in nums) / len(nums)) or 1.0
            self.lo_.append(min(nums)); self.hi_.append(max(nums))
            self.mu_.append(mu); self.sd_.append(sd)
        return self
    def transform(self, X):
        if self.kind == "none":
            return [list(row) for row in X]
        out = []
        for row in X:
            r = []
            for j, v in enumerate(row):
                if self.cat_[j]:
                    r.append(v)
                elif not isinstance(v, (int, float)):
                    r.append(None if self.preserve_cat else 0.0)
                elif self.kind == "minmax":
                    r.append((v - self.lo_[j]) / ((self.hi_[j] - self.lo_[j]) or 1.0))
                else:
                    r.append((v - self.mu_[j]) / self.sd_[j])
            out.append(r)
        return out

class OneHot:
    """Fit categories on train only; unseen category -> all zeros."""
    def fit(self, X):
        self.cats_ = []
        for j in range(len(X[0])):
            vals = [row[j] for row in X]
            if all(isinstance(v, (int, float)) or v is None for v in vals):
                self.cats_.append(None)
            else:
                self.cats_.append(sorted({str(v) for v in vals if v is not None}))
        return self
    def transform(self, X):
        out = []
        for row in X:
            r = []
            for j, v in enumerate(row):
                if self.cats_[j] is None:
                    r.append(v)
                else:
                    r.extend(1.0 if str(v) == c else 0.0 for c in self.cats_[j])
            out.append(r)
        return out
    def width(self):
        return sum(1 if c is None else len(c) for c in self.cats_)

# ---------------------------------------------------------------- models (stdlib)
class LogReg:
    def __init__(self, C=1.0, epochs=300, lr=0.1):
        self.C, self.epochs, self.lr = float(C), int(epochs), float(lr)
    def fit(self, X, y):
        self.classes_ = sorted({str(v) for v in y})
        d = len(X[0]); lam = 1.0 / max(self.C, 1e-9) / max(len(X), 1)
        self.W_ = [[0.0] * d for _ in self.classes_]; self.b_ = [0.0] * len(self.classes_)
        for _ in range(self.epochs):
            gW = [[0.0] * d for _ in self.classes_]; gb = [0.0] * len(self.classes_)
            for xi, yi in zip(X, y):
                p = self._proba_row(xi)
                for c, cls in enumerate(self.classes_):
                    err = p[c] - (1.0 if str(yi) == cls else 0.0)
                    gb[c] += err
                    for j in range(d):
                        gW[c][j] += err * xi[j]
            n = len(X)
            for c in range(len(self.classes_)):
                self.b_[c] -= self.lr * gb[c] / n
                for j in range(d):
                    self.W_[c][j] -= self.lr * (gW[c][j] / n + lam * self.W_[c][j])
        return self
    def _proba_row(self, x):
        z = [self.b_[c] + sum(w * v for w, v in zip(self.W_[c], x)) for c in range(len(self.classes_))]
        m = max(z); e = [math.exp(v - m) for v in z]; s = sum(e)
        return [v / s for v in e]
    def predict_proba(self, X): return [self._proba_row(x) for x in X]
    def predict(self, X):
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in self.predict_proba(X)]

class KNN:
    def __init__(self, k=5): self.k = int(k)
    def fit(self, X, y):
        self.X_, self.y_ = X, [str(v) for v in y]
        self.classes_ = sorted(set(self.y_)); return self
    def predict_proba(self, X):
        out = []
        for x in X:
            dists = sorted((sum((a - b) ** 2 for a, b in zip(x, xi)), yi)
                           for xi, yi in zip(self.X_, self.y_))[: self.k]
            cnt = Counter(yi for _, yi in dists)
            out.append([cnt.get(c, 0) / len(dists) for c in self.classes_])
        return out
    def predict(self, X):
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in self.predict_proba(X)]

class GNB:
    def fit(self, X, y):
        self.classes_ = sorted({str(v) for v in y}); self.stats_ = {}
        for cls in self.classes_:
            rows = [x for x, yi in zip(X, y) if str(yi) == cls]
            mu, var = [], []
            for j in range(len(X[0])):
                col = [r[j] for r in rows]; m = sum(col) / len(col)
                mu.append(m); var.append(sum((v - m) ** 2 for v in col) / len(col) + 1e-9)
            self.stats_[cls] = (mu, var, len(rows) / len(X))
        return self
    def predict_proba(self, X):
        out = []
        for x in X:
            logp = []
            for cls in self.classes_:
                mu, var, prior = self.stats_[cls]
                lp = math.log(prior) + sum(
                    -0.5 * (math.log(2 * math.pi * var[j]) + (x[j] - mu[j]) ** 2 / var[j])
                    for j in range(len(x)))
                logp.append(lp)
            m = max(logp); e = [math.exp(v - m) for v in logp]; s = sum(e)
            out.append([v / s for v in e])
        return out
    def predict(self, X):
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in self.predict_proba(X)]

class Tree:
    """CART classifier, Gini, depth-capped. Leaf class fractions = proba."""
    def __init__(self, depth=4, min_leaf=5):
        self.depth, self.min_leaf = int(depth), int(min_leaf)
    def fit(self, X, y):
        self.classes_ = sorted({str(v) for v in y})
        self.root_ = self._build(X, [str(v) for v in y], 0); return self
    def _build(self, X, y, depth):
        cnt = Counter(y)
        node = {"counts": dict(cnt)}
        if depth >= self.depth or len(cnt) == 1 or len(y) < 2 * self.min_leaf:
            return node
        best = None
        for j in range(len(X[0])):
            vals = sorted({row[j] for row in X})
            for a, b in zip(vals, vals[1:]):
                t = (a + b) / 2
                left = [yi for xi, yi in zip(X, y) if xi[j] <= t]
                right = [yi for xi, yi in zip(X, y) if xi[j] > t]
                if len(left) < self.min_leaf or len(right) < self.min_leaf:
                    continue
                score = (len(left) * _gini(left) + len(right) * _gini(right)) / len(y)
                if best is None or score < best[0]:
                    best = (score, j, t)
        if best is None:
            return node
        _, j, t = best
        li = [i for i, xi in enumerate(X) if xi[j] <= t]
        ri = [i for i, xi in enumerate(X) if xi[j] > t]
        node.update({"j": j, "t": t,
                     "left": self._build([X[i] for i in li], [y[i] for i in li], depth + 1),
                     "right": self._build([X[i] for i in ri], [y[i] for i in ri], depth + 1)})
        return node
    def _leaf(self, x):
        node = self.root_
        while "j" in node:
            node = node["left"] if x[node["j"]] <= node["t"] else node["right"]
        return node["counts"]
    def predict_proba(self, X):
        out = []
        for x in X:
            cnt = self._leaf(x); n = sum(cnt.values())
            out.append([cnt.get(c, 0) / n for c in self.classes_])
        return out
    def predict(self, X):
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in self.predict_proba(X)]

def _gini(y):
    n = len(y); cnt = Counter(y)
    return 1.0 - sum((c / n) ** 2 for c in cnt.values())

class Ridge:
    """Closed-form ridge via normal equations + Gaussian elimination."""
    def __init__(self, alpha=1.0): self.alpha = float(alpha)
    def fit(self, X, y):
        yv = [float(v) for v in y]; d = len(X[0]) + 1
        A = [[0.0] * d for _ in range(d)]; b = [0.0] * d
        for xi, yi in zip(X, yv):
            row = [1.0] + list(xi)
            for i in range(d):
                b[i] += row[i] * yi
                for j in range(d):
                    A[i][j] += row[i] * row[j]
        for i in range(1, d):
            A[i][i] += self.alpha
        self.w_ = _solve(A, b); return self
    def predict(self, X):
        return [self.w_[0] + sum(w * v for w, v in zip(self.w_[1:], x)) for x in X]

def _solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        div = M[c][c] or 1e-12
        M[c] = [v / div for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]

MODELS = {"logreg": LogReg, "knn": KNN, "tree": Tree, "gnb": GNB, "ridge": Ridge}
REGRESSORS = {"ridge"}

# ---------------------------------------------------------------- eval
def evaluate(y_true, y_pred, proba=None, classes=None, regression=False):
    if regression:
        yt = [float(v) for v in y_true]; n = len(yt); mu = sum(yt) / n
        ss_res = sum((a - b) ** 2 for a, b in zip(yt, y_pred))
        ss_tot = sum((a - mu) ** 2 for a in yt) or 1e-12
        return {"n": n, "rmse": math.sqrt(ss_res / n),
                "mae": sum(abs(a - b) for a, b in zip(yt, y_pred)) / n,
                "r2": 1 - ss_res / ss_tot}
    yt = [str(v) for v in y_true]; yp = [str(v) for v in y_pred]; n = len(yt)
    labels = classes or sorted(set(yt) | set(yp))
    acc = sum(a == b for a, b in zip(yt, yp)) / n
    majority = max(Counter(yt).values()) / n
    f1s = []
    for lab in labels:
        tp = sum(a == lab and b == lab for a, b in zip(yt, yp))
        fp = sum(a != lab and b == lab for a, b in zip(yt, yp))
        fn = sum(a == lab and b != lab for a, b in zip(yt, yp))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out = {"n": n, "accuracy": acc, "majority_baseline": majority,
           "f1_macro": sum(f1s) / len(f1s), "labels": labels,
           "confusion": {a: {b: sum(x == a and yv == b for x, yv in zip(yt, yp))
                              for b in labels} for a in labels}}
    if proba is not None and classes:
        eps = 1e-15
        out["logloss"] = -sum(math.log(max(p[classes.index(a)], eps))
                              for a, p in zip(yt, proba)) / n
        out["ece"], out["calibration_bins"] = _ece(yt, proba, classes)
    return out

def _ece(y_true, proba, classes, bins=10):
    """Expected calibration error on top-label confidence (our gate metric)."""
    buckets = defaultdict(list)
    for a, p in zip(y_true, proba):
        c = max(range(len(p)), key=lambda i: p[i])
        buckets[min(int(p[c] * bins), bins - 1)].append((p[c], 1.0 if classes[c] == a else 0.0))
    ece, detail = 0.0, []
    for b in range(bins):
        items = buckets.get(b, [])
        if not items:
            detail.append({"bin": b, "n": 0, "conf": None, "acc": None}); continue
        conf = sum(i[0] for i in items) / len(items)
        acc = sum(i[1] for i in items) / len(items)
        ece += len(items) / len(y_true) * abs(conf - acc)
        detail.append({"bin": b, "n": len(items), "conf": conf, "acc": acc})
    return ece, detail

# ---------------------------------------------------------------- pipeline
class Pipeline:
    """Leakage-safe: every transformer fits on train only."""
    def __init__(self, steps):
        self.steps = steps; self.backend = "stdlib"
    def fit(self, X, y):
        cur = X; self.fitted_ = []
        for pos, st in enumerate(self.steps):
            preserve = any(s["step"] == "encode" for s in self.steps[pos + 1:])
            name = st["step"]
            if name in ("data", "split", "eval"):
                continue
            if name == "encode":
                t = OneHot().fit(cur); cur = t.transform(cur)
            elif name == "impute":
                t = Imputer(st["args"][0] if st["args"] else "median",
                            preserve_cat=preserve).fit(cur)
                cur = t.transform(cur)
            elif name == "scale":
                t = Scaler(st["args"][0] if st["args"] else "standard",
                           preserve_cat=preserve).fit(cur)
                cur = t.transform(cur)
            elif name == "model":
                mname = st["args"][0] if st["args"] else "logreg"
                if mname not in MODELS:
                    raise ValueError(f"unknown model {mname}; have {sorted(MODELS)}")
                self.model_name_ = mname
                self.regression_ = mname in REGRESSORS
                t = MODELS[mname](**st["kwargs"]).fit(cur, y)
                self.model_ = t
            else:
                raise ValueError(f"unknown step {name}")
            self.fitted_.append((name, t))
        if not hasattr(self, "model_"):
            raise ValueError("script needs a model:... step")
        return self
    def _transform(self, X):
        cur = X
        for name, t in self.fitted_:
            if name != "model":
                cur = t.transform(cur)
        return cur
    def predict(self, X):
        return self.model_.predict(self._transform(X))
    def predict_proba(self, X):
        if not hasattr(self.model_, "predict_proba"):
            return None
        return self.model_.predict_proba(self._transform(X))

def split_data(X, y, step):
    kw = step["kwargs"] if step else {}
    test_frac = float(kw.get("test", 0.25)); seed = int(kw.get("seed", 7))
    stratify = "stratify" in (step["args"] if step else []) or kw.get("stratify") is True
    rng = random.Random(seed); idx = list(range(len(X)))
    if stratify:
        by = defaultdict(list)
        for i in idx:
            by[str(y[i])].append(i)
        test = []
        for v in by.values():
            rng.shuffle(v)
            test.extend(v[: max(1, round(len(v) * test_frac))])
        test_set = set(test)
        train = [i for i in idx if i not in test_set]
    else:
        rng.shuffle(idx)
        k = max(1, round(len(idx) * test_frac))
        test, train = idx[:k], idx[k:]
    pick = lambda ids, src: [src[i] for i in ids]
    return pick(train, X), pick(test, X), pick(train, y), pick(test, y)

def sklearn_available():
    try:
        import sklearn  # noqa
        return sklearn.__version__
    except ImportError:
        return None

def run(script, backend="auto"):
    steps = parse(script)
    X, y, features, source = load_data(steps[0])
    split_step = next((s for s in steps if s["step"] == "split"), None)
    Xtr, Xte, ytr, yte = split_data(X, y, split_step)
    if backend not in ("auto", "sklearn", "stdlib"):
        raise ValueError(f"unknown backend {backend}; use auto|sklearn|stdlib")
    version = sklearn_available()
    use_sk = backend == "sklearn" or (backend == "auto" and version)
    if backend == "sklearn" and not version:
        raise ValueError("backend=sklearn requested but scikit-learn is not installed")
    if use_sk:
        result = _run_sklearn(steps, Xtr, Xte, ytr, yte)
    else:
        pipe = Pipeline(steps).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = None if pipe.regression_ else pipe.predict_proba(Xte)
        classes = getattr(pipe.model_, "classes_", None)
        metrics = evaluate(yte, pred, proba, classes, pipe.regression_)
        result = {"backend": "stdlib-fallback", "pipeline_obj": pipe,
                  "metrics": metrics, "predictions": [str(p) for p in pred]}
    result.update({"script": script, "source": source, "features": features,
                   "n_rows": len(X), "n_train": len(Xtr), "n_test": len(Xte),
                   "sklearn_version": version,
                   "leakage_safe": "transformers fit on train only"})
    return result

def _run_sklearn(steps, Xtr, Xte, ytr, yte):
    """Compile DSL to a real sklearn Pipeline. Tested 2026-12-14 against
    scikit-learn 1.10.0 in .venv (see README comparison table)."""
    import sklearn
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression, Ridge as SkRidge
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB
    import numpy as np

    def logreg(kw):
        kw = dict(kw)
        C = kw.pop("C", 1.0)
        max_iter = int(kw.pop("epochs", 1000))  # fallback epochs -> max_iter
        kw.pop("lr", None)  # fallback-only; sklearn solver has no lr here
        ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
        if ver >= (1, 10):  # C deprecated in 1.10; alpha = 1/C is equivalent
            return LogisticRegression(alpha=1.0 / C, max_iter=max_iter, **kw)
        return LogisticRegression(C=C, max_iter=max_iter, **kw)

    sk_models = {"logreg": logreg,
                 "knn": lambda kw: KNeighborsClassifier(
                     n_neighbors=int(kw.get("k", kw.get("n_neighbors", 5)))),
                 "tree": lambda kw: DecisionTreeClassifier(
                     max_depth=kw.get("depth", kw.get("max_depth", 4)),
                     min_samples_leaf=kw.get("min_leaf", kw.get("min_samples_leaf", 5)),
                     random_state=kw.get("seed", kw.get("random_state", 7))),
                 "gnb": lambda kw: GaussianNB(
                     var_smoothing=kw.get("var_smoothing", 1e-9)),
                 "ridge": lambda kw: SkRidge(**kw)}
    cat_cols = [j for j in range(len(Xtr[0]))
                if any(isinstance(r[j], str) for r in Xtr)]
    stages, regression, encoded = [], False, False
    for pos, st in enumerate(steps):
        name = st["step"]
        encode_later = any(s["step"] == "encode" for s in steps[pos + 1:])
        if name in ("data", "split", "eval"):
            continue
        if name == "encode":
            stages.append(("encode", ColumnTransformer(
                [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                  cat_cols)],
                remainder="passthrough")))
            encoded = True
        elif name == "impute":
            strategy = st["args"][0] if st["args"] else "median"
            if cat_cols and not encoded and encode_later:
                # Per-column, order-preserving: numeric median/mean,
                # categorical mode — impute-before-encode keeps categories.
                stages.append(("impute", ColumnTransformer(
                    [(f"c{j}", SimpleImputer(
                        strategy="most_frequent" if j in cat_cols else strategy), [j])
                     for j in range(len(Xtr[0]))])))
            else:
                stages.append(("impute", SimpleImputer(strategy=strategy)))
        elif name == "scale":
            kind = st["args"][0] if st["args"] else "standard"
            if kind == "none":
                continue
            scaler = MinMaxScaler() if kind == "minmax" else StandardScaler()
            if cat_cols and not encoded and encode_later:
                stages.append(("scale", ColumnTransformer(
                    [(f"c{j}", "passthrough" if j in cat_cols else
                      (MinMaxScaler() if kind == "minmax" else StandardScaler()), [j])
                     for j in range(len(Xtr[0]))])))
            else:
                stages.append(("scale", scaler))
        elif name == "model":
            mname = st["args"][0] if st["args"] else "logreg"
            if mname not in sk_models:
                raise ValueError(f"unknown model {mname}; have {sorted(sk_models)}")
            regression = mname in REGRESSORS
            stages.append(("model", sk_models[mname](st["kwargs"])))
        else:
            raise ValueError(f"unknown step {name}")
    if not any(n == "model" for n, _ in stages):
        raise ValueError("script needs a model:... step")
    def num(A):
        return np.array([[float(v) if isinstance(v, (int, float)) else np.nan
                          for v in row] for row in A], dtype=float)
    has_encode = any(n == "encode" for n, _ in stages)
    # With encode, raw rows flow in (object array); without it, strings
    # coerce to NaN then impute — same semantics as the fallback core.
    Xtr_in = np.array(Xtr, dtype=object) if has_encode else num(Xtr)
    Xte_in = np.array(Xte, dtype=object) if has_encode else num(Xte)
    pipe = SkPipeline(stages).fit(Xtr_in, ytr)
    pred = pipe.predict(Xte_in)
    proba = pipe.predict_proba(Xte_in).tolist() if hasattr(pipe, "predict_proba") and not regression else None
    classes = [str(c) for c in pipe.classes_] if hasattr(pipe, "classes_") else None
    metrics = evaluate(yte, list(pred), proba, classes, regression)
    return {"backend": "sklearn", "pipeline_obj": pipe, "metrics": metrics,
            "predictions": [str(p) for p in pred]}

# ---------------------------------------------------------------- export
def export_artifact(result, path):
    """JSON artifact for stdlib models (portable, inspectable); pickle for
    sklearn pipelines. ONNX needs skl2onnx — reported honestly, not faked."""
    pipe = result["pipeline_obj"]
    if result["backend"] == "sklearn":
        with open(path, "wb") as f:
            pickle.dump(pipe, f)
        return {"path": path, "format": "pickle (sklearn Pipeline)",
                "onnx": "unavailable: skl2onnx not installed (only sklearn deps authorized)"}
    art = {"format": "pipefit-json-v1", "script": result["script"],
           "backend": result["backend"], "metrics": _jsonable(result["metrics"]),
           "model": _model_json(pipe)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(art, f, indent=2)
    return {"path": path, "format": "pipefit-json-v1",
            "onnx": "unavailable: no sklearn/skl2onnx on this machine; JSON weights are the portable artifact"}

def _model_json(pipe):
    m = pipe.model_; name = pipe.model_name_
    base = {"name": name, "transforms": [n for n, _ in pipe.fitted_ if n != "model"]}
    if name == "logreg":
        base.update({"classes": m.classes_, "weights": m.W_, "bias": m.b_})
    elif name == "ridge":
        base.update({"weights": m.w_})
    elif name == "gnb":
        base.update({"classes": m.classes_,
                     "stats": {k: {"mu": v[0], "var": v[1], "prior": v[2]}
                               for k, v in m.stats_.items()}})
    elif name == "tree":
        base.update({"classes": m.classes_, "tree": m.root_})
    elif name == "knn":
        base.update({"classes": m.classes_, "note": "instance-based; training rows not embedded"})
    for tname, t in pipe.fitted_:
        if tname == "impute":
            base["impute_fill"] = t.fill_
        if tname == "scale":
            base["scale"] = {"kind": t.kind, "mu": t.mu_, "sd": t.sd_, "lo": t.lo_, "hi": t.hi_}
        if tname == "encode":
            base["onehot_categories"] = t.cats_
    return base

def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))

# ---------------------------------------------------------------- preview
def preview_html(result):
    m = result["metrics"]
    rows = "".join(f"<tr><td>{k}</td><td>{v:.4f}</td></tr>" if isinstance(v, float)
                   else f"<tr><td>{k}</td><td>{v}</td></tr>"
                   for k, v in m.items() if k not in ("confusion", "calibration_bins", "labels"))
    conf = ""
    if "confusion" in m:
        labels = m["labels"]
        head = "".join(f"<th>{l}</th>" for l in labels)
        body = "".join("<tr><th>" + a + "</th>" +
                       "".join(f"<td>{m['confusion'][a][b]}</td>" for b in labels) + "</tr>"
                       for a in labels)
        conf = f"<h2>Confusion (rows=true)</h2><table><tr><th></th>{head}</tr>{body}</table>"
    cal = ""
    if m.get("calibration_bins"):
        bars = ""
        for b in m["calibration_bins"]:
            if b["n"]:
                bars += (f"<div class='bin'><span>{b['bin']/10:.1f}</span>"
                         f"<div class='bar conf' style='width:{b['conf']*100:.0f}%'></div>"
                         f"<div class='bar acc' style='width:{b['acc']*100:.0f}%'></div>"
                         f"<span>n={b['n']}</span></div>")
        cal = f"<h2>Calibration (conf vs acc per bin) ECE={m.get('ece', 0):.4f}</h2>{bars}"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Pipefit diagnostic</title><style>
body{{font-family:ui-monospace,monospace;margin:2rem;max-width:760px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:.3rem .6rem}}
.bar{{height:10px}}.conf{{background:#888}}.acc{{background:#2a7}}
.bin{{display:flex;gap:.5rem;align-items:center;margin:.2rem 0}}
.bin .bar{{flex:none;width:200px;position:relative}}
code{{background:#eee;padding:.2rem .4rem}}</style></head><body>
<h1>Pipefit diagnostic preview</h1>
<p><code>{result['script']}</code></p>
<p>backend={result['backend']} source={result['source']} rows={result['n_rows']}
train={result['n_train']} test={result['n_test']} leakage: {result['leakage_safe']}</p>
<h2>Metrics</h2><table>{rows}</table>{conf}{cal}
<p>Agent-inspectable: no GPU, no JS, numbers above are the whole story.</p>
</body></html>"""

# ---------------------------------------------------------------- tokens
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*|[^\sA-Za-z0-9_]")
def count_tokens(text):
    """Regex token estimate (words/numbers/punct). Not BPE — stated, applied
    identically to both sides, so the ratio is the claim, not absolutes."""
    return len(_TOKEN_RE.findall(text))

def equivalent_sklearn_python(script):
    """The sklearn Python an agent would otherwise write for the same script."""
    steps = parse(script)
    data, model = steps[0], next(s for s in steps if s["step"] == "model")
    kw, mkw = data["kwargs"], model["kwargs"]
    mname = model["args"][0] if model["args"] else "logreg"
    imports = {"logreg": "from sklearn.linear_model import LogisticRegression",
               "knn": "from sklearn.neighbors import KNeighborsClassifier",
               "tree": "from sklearn.tree import DecisionTreeClassifier",
               "gnb": "from sklearn.naive_bayes import GaussianNB",
               "ridge": "from sklearn.linear_model import Ridge"}[mname]
    ctor = {"logreg": f"LogisticRegression(C={mkw.get('C', 1.0)}, max_iter=1000)",
            "knn": f"KNeighborsClassifier(n_neighbors={mkw.get('k', 5)})",
            "tree": f"DecisionTreeClassifier(max_depth={mkw.get('depth', 4)})",
            "gnb": "GaussianNB()",
            "ridge": f"Ridge(alpha={mkw.get('alpha', 1.0)})"}[mname]
    feats = str(kw.get("features", "")).split("+") if kw.get("features") else []
    path = kw.get("csv") or kw.get("jsonl") or "data.csv"
    loader = (f"df = pd.read_json({path!r}, lines=True)" if kw.get("jsonl")
              else f"df = pd.read_csv({path!r})")
    return f"""import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, log_loss
{imports}

{loader}
features = {feats!r}
X = df[features]
y = df[{kw.get('target')!r}]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=7, stratify=y)
pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", {ctor}),
])
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
proba = pipe.predict_proba(X_test)
print("accuracy", accuracy_score(y_test, pred))
print("f1_macro", f1_score(y_test, pred, average="macro"))
print("logloss", log_loss(y_test, proba))
"""

def token_compare(script):
    py = equivalent_sklearn_python(script)
    dsl_t, py_t = count_tokens(script), count_tokens(py)
    return {"dsl_tokens_est": dsl_t, "sklearn_python_tokens_est": py_t,
            "ratio": round(py_t / max(dsl_t, 1), 2),
            "method": "regex word/number/punct count, same counter both sides; not BPE",
            "equivalent_python": py}

# ---------------------------------------------------------------- MCP-style
TOOLS = [
    {"name": "run_pipeline",
     "description": "Run a Pipefit pipe script; returns metrics incl. ECE, backend, leakage note.",
     "inputSchema": {"type": "object", "properties": {
         "script": {"type": "string"}}, "required": ["script"]}},
    {"name": "token_compare",
     "description": "Token estimate: pipe script vs equivalent sklearn Python.",
     "inputSchema": {"type": "object", "properties": {
         "script": {"type": "string"}}, "required": ["script"]}},
    {"name": "describe",
     "description": "DSL grammar, models, backend availability.",
     "inputSchema": {"type": "object", "properties": {}}},
]

def describe():
    return {"name": "pipefit", "version": VERSION,
            "grammar": "data:... | split:... | encode | impute:median | scale:standard | model:name(k=v) | eval:...",
            "models": sorted(MODELS), "sklearn_version": sklearn_available(),
            "backend": "sklearn" if sklearn_available() else "stdlib-fallback",
            "defaults": "stratified split seed=7, median impute, standard scale, "
                        "transformers fit on train only, ECE always reported for classifiers"}

def call_tool(name, args):
    if name == "run_pipeline":
        r = run(args["script"])
        return {k: _jsonable(v) for k, v in r.items() if k != "pipeline_obj"}
    if name == "token_compare":
        return token_compare(args["script"])
    if name == "describe":
        return describe()
    raise ValueError(f"unknown tool {name}")

def serve_mcp(stdin=None, stdout=None):
    """Minimal MCP-style stdio JSON-RPC 2.0: initialize, tools/list, tools/call.
    Newline-delimited JSON (documented simplification of MCP framing)."""
    stdin = stdin or sys.stdin; stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            method, rid = req.get("method"), req.get("id")
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05",
                          "serverInfo": {"name": "pipefit", "version": VERSION},
                          "capabilities": {"tools": {}}}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                params = req.get("params", {})
                out = call_tool(params["name"], params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": json.dumps(out)}]}
            else:
                raise ValueError(f"unknown method {method}")
            resp = {"jsonrpc": "2.0", "id": rid, "result": result}
        except Exception as exc:  # honest error, server stays up
            resp = {"jsonrpc": "2.0", "id": req.get("id") if 'req' in dir() else None,
                    "error": {"code": -32000, "message": str(exc)}}
        stdout.write(json.dumps(resp) + "\n"); stdout.flush()

# ---------------------------------------------------------------- CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print("usage: pipefit.py run '<script>' [--backend auto|sklearn|stdlib] [--preview out.html] [--export model.json]")
        print("       pipefit.py tokens '<script>'")
        print("       pipefit.py describe | mcp")
        return 0
    cmd = argv[0]
    if cmd == "describe":
        print(json.dumps(describe(), indent=2)); return 0
    if cmd == "mcp":
        serve_mcp(); return 0
    if cmd == "tokens":
        print(json.dumps({k: v for k, v in token_compare(argv[1]).items()
                          if k != "equivalent_python"}, indent=2)); return 0
    if cmd == "run":
        script = argv[1]; rest = argv[2:]
        backend = rest[rest.index("--backend") + 1] if "--backend" in rest else "auto"
        result = run(script, backend=backend)
        if "--preview" in rest:
            path = rest[rest.index("--preview") + 1]
            with open(path, "w", encoding="utf-8") as f:
                f.write(preview_html(result))
            result["preview"] = path
        if "--export" in rest:
            result["export"] = export_artifact(
                result, rest[rest.index("--export") + 1])
        print(json.dumps({k: _jsonable(v) for k, v in result.items()
                          if k != "pipeline_obj"}, indent=2))
        return 0
    print(f"unknown command {cmd}", file=sys.stderr); return 2

if __name__ == "__main__":
    sys.exit(main())
