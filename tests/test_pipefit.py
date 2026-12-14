import io, json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pipefit

# Labeled test fixture (deterministic, NOT real data, never reported as such):
# two well-separated clusters so a correct pipeline must score high.
FIXTURE = "x1,x2,y\n" + "\n".join(
    [f"{i%5},{i%3},a" for i in range(40)] +
    [f"{10+i%5},{10+i%3},b" for i in range(40)]) + "\n"

class TestPipefit(unittest.TestCase):
    def setUp(self):
        fd, self.csv = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as f:
            f.write(FIXTURE)
    def tearDown(self):
        os.unlink(self.csv)
    def script(self, model="logreg(C=1.0)"):
        return (f"data:csv={self.csv},target=y,features=x1+x2 "
                f"| split:test=0.25,seed=7,stratify | impute:median "
                f"| scale:standard | model:{model} | eval:acc,f1,ece")

    def test_parse(self):
        steps = pipefit.parse(self.script())
        self.assertEqual([s["step"] for s in steps],
                         ["data", "split", "impute", "scale", "model", "eval"])
        self.assertEqual(steps[4]["kwargs"], {"C": 1.0})

    def test_run_accuracy_and_ece(self):
        r = pipefit.run(self.script())
        self.assertGreaterEqual(r["metrics"]["accuracy"], 0.95)
        self.assertIn("ece", r["metrics"])
        self.assertEqual(r["n_train"] + r["n_test"], 80)

    def test_all_models(self):
        for m in ["knn(k=3)", "tree(depth=3)", "gnb"]:
            r = pipefit.run(self.script(m))
            self.assertGreaterEqual(r["metrics"]["accuracy"], 0.9, m)

    def test_ridge_regression(self):
        s = (f"data:csv={self.csv},target=x1,features=x2 "
              f"| split:test=0.25,seed=7 | scale:standard | model:ridge(alpha=1.0)")
        r = pipefit.run(s)
        self.assertIn("r2", r["metrics"])

    def test_leakage_safe_scaler_fit_on_train_only(self):
        # Scaler mu must equal train mean, not full-data mean.
        X = [[float(i)] for i in range(100)]
        y = ["a" if i < 50 else "b" for i in range(100)]
        Xtr, Xte, ytr, yte = pipefit.split_data(
            X, y, {"step": "split", "args": ["stratify"],
                   "kwargs": {"test": 0.25, "seed": 7}})
        pipe = pipefit.Pipeline(pipefit.parse(
            "data:csv=x,target=y | scale:standard | model:gnb")).fit(Xtr, ytr)
        scaler = dict(pipe.fitted_)["scale"]
        self.assertAlmostEqual(scaler.mu_[0],
                               sum(r[0] for r in Xtr) / len(Xtr))
        self.assertNotAlmostEqual(scaler.mu_[0], 49.5)

    def test_token_compare_ratio(self):
        tc = pipefit.token_compare(self.script())
        self.assertGreater(tc["ratio"], 3)
        self.assertLess(tc["dsl_tokens_est"], tc["sklearn_python_tokens_est"])

    def test_preview_and_export(self):
        # JSON artifact is the stdlib-backend export; sklearn exports pickle
        # (covered in test_sklearn_backend.py).
        r = pipefit.run(self.script(), backend="stdlib")
        html = pipefit.preview_html(r)
        self.assertIn("Calibration", html); self.assertIn("Confusion", html)
        with tempfile.TemporaryDirectory() as d:
            out = pipefit.export_artifact(r, os.path.join(d, "model.json"))
            art = json.load(open(out["path"]))
            self.assertEqual(art["format"], "pipefit-json-v1")
            self.assertIn("weights", art["model"])

    def test_mcp_roundtrip(self):
        inp = io.StringIO("\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                        "params": {"name": "run_pipeline",
                                   "arguments": {"script": self.script()}}}),
        ]) + "\n")
        out = io.StringIO()
        pipefit.serve_mcp(inp, out)
        resps = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual(len(resps), 3)
        tools = resps[1]["result"]["tools"]
        self.assertEqual({t["name"] for t in tools},
                         {"run_pipeline", "token_compare", "describe"})
        payload = json.loads(resps[2]["result"]["content"][0]["text"])
        self.assertGreaterEqual(payload["metrics"]["accuracy"], 0.95)

    def test_honest_errors(self):
        with self.assertRaises(ValueError):
            pipefit.run("model:logreg")  # no data step
        with self.assertRaises(ValueError):
            pipefit.run(self.script("nope"))
        if pipefit.sklearn_available() is None:
            with self.assertRaises(ValueError):
                pipefit.run("data:iris,target=target | model:logreg")

if __name__ == "__main__":
    unittest.main()
