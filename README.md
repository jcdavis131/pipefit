# Pipefit

A tiny agent-native ML modeling tool over scikit-learn semantics. One pipe
script instead of a page of sklearn Python:

```
data:csv=examples/iris.csv,target=species,features=sepal_length+sepal_width+petal_length+petal_width
| split:test=0.25,seed=7,stratify | impute:median | scale:standard
| model:logreg(C=1.0) | eval:acc,f1,ece
```

Built for AI agents: short scripts to write and edit, leakage-safe defaults,
calibration reported whether you ask or not, a diagnostic preview an agent
can inspect, and a portable export.

## Two backends, same script

- **sklearn backend** — compiles the script to a real
  `sklearn.pipeline.Pipeline` (ColumnTransformer one-hot with dense output,
  SimpleImputer, Standard/MinMaxScaler, five mapped models: `logreg`, `knn`,
  `tree`, `gnb`, `ridge`). Picked automatically when scikit-learn is
  importable; force with `--backend sklearn`.
- **stdlib fallback core** — the same five models and transforms in pure
  Python, zero dependencies. Runs anywhere; force with `--backend stdlib`.

The backend used is reported in every result. Same script, same split:
tree/knn/gnb metrics match between backends; logreg differs slightly because
the optimizers differ (fallback full-batch gradient descent vs sklearn lbfgs).

Install the sklearn backend with `pip install "pipefit[sklearn]"` once
published, or from a clone: `pip install ".[sklearn]"`. Without it,
everything still runs on the fallback core.

## Guarantees

- **Leakage-safe defaults:** every transformer (encode/impute/scale) fits on
  train only; unseen categories encode to all-zeros. Tested.
- **Calibration first:** classifiers always report ECE (10-bin top-label),
  logloss, F1-macro, confusion, and the **majority-class baseline** beside
  accuracy. Accuracy without a baseline and calibration is not a result.
- **Agent-inspectable preview:** `--preview out.html` writes a no-JS
  diagnostic (metrics, confusion table, calibration bars).
- **Portable export:** `--export model.json` writes weights/tree/transform
  state as JSON (stdlib) or pickle (sklearn backend). ONNX export is not
  available yet — reported, not faked.
- **MCP-style interface:** `python3 pipefit.py mcp` serves stdio JSON-RPC 2.0
  (`initialize`, `tools/list`, `tools/call`: `run_pipeline`, `token_compare`,
  `describe`). Newline-delimited framing is a documented simplification of
  MCP transport.

## Token comparison (measured, method stated)

Regex word/number/punct counter, same counter both sides (not BPE; the ratio
is the claim). Equivalent sklearn Python is generated per script
(`equivalent_sklearn_python`): imports, load, split, Pipeline, fit, metrics.

| task | DSL tokens | sklearn Python | ratio |
|---|---|---|---|
| Iris logreg (script above) | 60 | 235 | **3.9×** |

Honest read: ~3–4× on single-shot scripts. The win compounds across
iterations — edit one pipe stage instead of rewriting a script — but the
single-shot ratio is what it is.

## Demo: Iris (public dataset)

`examples/iris.csv` is the classic Iris dataset (Fisher, 1936; 150 rows via
scikit-learn's bundled copy, UCI Machine Learning Repository). Stratified
114/36 split, seed 7:

| model | backend | accuracy | majority | F1-macro | ECE | logloss |
|---|---|---|---|---|---|---|
| logreg(C=1.0) | sklearn | 1.000 | 0.333 | 1.000 | 0.122 | 0.139 |
| logreg(C=1.0) | stdlib | 1.000 | 0.333 | 1.000 | 0.198 | 0.241 |
| tree(depth=4) | both | 0.917 | 0.333 | 0.915 | 0.042 | 0.058 |
| knn(k=5) | both | 1.000 | 0.333 | 1.000 | 0.061 | 0.072 |
| gnb | both | 1.000 | 0.333 | 1.000 | 0.031 | 0.036 |

Note logreg: perfect accuracy, mediocre ECE — exactly the gap the
calibration column exists to show. Artifacts: `examples/iris.pipe`,
`examples/iris-preview.html`, `examples/iris-model.json`. ECE on n=36 is
directional, not certified.

## Usage

```
python3 pipefit.py run '<script>' [--backend auto|sklearn|stdlib] [--preview out.html] [--export model.json]
python3 pipefit.py tokens '<script>'
python3 pipefit.py describe
python3 pipefit.py mcp
python3 -m unittest discover tests   # 15/15 with sklearn; 9 pass + 6 skipped without
```

Data steps: `data:csv=<path>,target=<col>,features=a+b+c`,
`data:jsonl=<path>,...`, or a bundled sklearn dataset name when sklearn is
present. Stages: `split:test=0.25,seed=7,stratify`, `encode`,
`impute:median|mean`, `scale:standard|minmax`, `model:<name>(k=v)`,
`eval:acc,f1,ece`.

## Limits

- Fallback core is small-data scale (pure Python; tree split search is
  O(features × thresholds × n)). Fine for thousands of rows, not millions.
- No hyperparameter search, no CV, no text features, no gradient boosting
  in the fallback core. The sklearn backend maps the same five model names.
- Token counts are estimates under a stated counter; BPE numbers will differ.
- Single holdout split.

## License

MIT. See [LICENSE](LICENSE).
