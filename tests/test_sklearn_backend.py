import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pipefit

# Labeled fixture (deterministic, NOT real data): numeric + categorical.
FIXTURE = "x1,cat,y\n" + "\n".join(
    [f"{i%5},red,a" for i in range(40)] +
    [f"{10+i%5},blue,b" for i in range(40)]) + "\n"


@unittest.skipUnless(pipefit.sklearn_available(), "scikit-learn not installed")
class TestSklearnBackend(unittest.TestCase):
    def setUp(self):
        fd, self.csv = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as f:
            f.write(FIXTURE)

    def tearDown(self):
        os.unlink(self.csv)

    def script(self, model="tree(depth=3)", order="encode | impute:median | scale:standard"):
        return (f"data:csv={self.csv},target=y,features=x1+cat "
                f"| split:test=0.25,seed=7,stratify | {order} "
                f"| model:{model} | eval:acc,f1,ece")

    def test_backend_reported_and_accurate(self):
        r = pipefit.run(self.script(), backend="sklearn")
        self.assertEqual(r["backend"], "sklearn")
        self.assertEqual(r["sklearn_version"], pipefit.sklearn_available())
        self.assertGreaterEqual(r["metrics"]["accuracy"], 0.95)
        self.assertIn("ece", r["metrics"])

    def test_all_models_kwarg_mapping(self):
        # knn k->n_neighbors, logreg C/epochs/lr, gnb, tree depth/min_leaf
        for m in ["knn(k=3)", "logreg(C=1.0,epochs=200,lr=0.1)",
                  "tree(depth=3,min_leaf=2)", "gnb"]:
            r = pipefit.run(self.script(m), backend="sklearn")
            self.assertGreaterEqual(r["metrics"]["accuracy"], 0.9, m)

    def test_stage_order_parity(self):
        # impute/scale before encode must not crash or destroy categories
        for order in ["impute:median | encode | scale:standard",
                      "impute:median | scale:standard | encode"]:
            for backend in ("stdlib", "sklearn"):
                r = pipefit.run(self.script(order=order), backend=backend)
                self.assertGreaterEqual(r["metrics"]["accuracy"], 0.95,
                                        (order, backend))

    def test_unknown_model_and_step_are_value_errors(self):
        with self.assertRaises(ValueError):
            pipefit.run(self.script("nope"), backend="sklearn")
        with self.assertRaises(ValueError):
            pipefit.run(self.script() + " | frobnicate", backend="sklearn")

    def test_ridge_and_export_format(self):
        s = (f"data:csv={self.csv},target=x1,features=x1 "
             f"| split:test=0.25,seed=7 | scale:standard | model:ridge(alpha=1.0)")
        r = pipefit.run(s, backend="sklearn")
        self.assertIn("r2", r["metrics"])
        with tempfile.TemporaryDirectory() as d:
            out = pipefit.export_artifact(
                pipefit.run(self.script(), backend="sklearn"),
                os.path.join(d, "model.pkl"))
            self.assertIn("pickle", out["format"])
            self.assertGreater(os.path.getsize(out["path"]), 0)

    def test_sklearn_dataset(self):
        r = pipefit.run("data:iris,target=target | split:test=0.25,seed=7,stratify "
                        "| scale:standard | model:logreg(C=1.0)",
                        backend="sklearn")
        self.assertGreaterEqual(r["metrics"]["accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
