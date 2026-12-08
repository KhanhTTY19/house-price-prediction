"""run_ablation / ablation_report: steps A-D, the coordinate control B_own, the method comparison, one run per output
directory, manifests and the checks of a stored run.   python -m unittest discover -s tests"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import fixtures as fx
from src.model import ablation_report as report, run_ablation as runner
from src.model.models import METHODS


class Runner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    # ---- steps A -> B -> C (S4) -> D (S2) are nested feature sets ---------------------------------------------
    def test_steps_are_nested(self):
        out = self.root / "steps"
        fx.run(out, "A,B,S4,S2")
        m = fx.manifest(out)
        cols = {k: m["configs"][k]["columns"] for k in ("A", "B", "S4", "S2")}
        self.assertFalse([c for c in cols["A"] if c in fx.COORD_COLS or c.startswith("ext_")])
        self.assertEqual(sum(c.startswith("txt_svd") for c in cols["A"]), 20)
        self.assertEqual(set(cols["B"]) - set(cols["A"]), set(fx.COORD_COLS))
        self.assertEqual(set(cols["S4"]) - set(cols["B"]), {"ext_d_med"})  # the fixture's one prior column
        self.assertEqual(set(cols["S2"]) - set(cols["S4"]), {"ext_model_z", "ext_model_price_log"})
        for k in ("A", "B", "S4", "S2"):
            self.assertEqual((m["configs"][k]["model"], m["configs"][k]["params"]),
                             ("cat_te", runner.read_config()["stage4_params"]))  # stage-4 parameters for the steps
            self.assertEqual(m["configs"][k]["n_features"], len(cols[k]))
        self.assertEqual(m["status"], "complete")
        self.assertEqual(m["inputs"]["config_md5"], runner.md5(runner.CONFIG))

    def test_no_transfer_configuration_never_asks_for_the_transfer_table(self):
        calls = []
        fx.run(self.root / "a", "A,B,S4", ext_calls=calls)
        self.assertEqual(calls, [False])
        calls.clear()
        fx.run(self.root / "b", "S4,S2", ext_calls=calls)
        self.assertEqual(calls, [True])
        calls.clear()
        fx.run(self.root / "c", "A,B", ext_calls=calls)
        self.assertEqual(calls, [])

    # ---- B_own: B's schema, the listing's own coordinates -------------------------------------------------------
    def test_b_own_has_b_schema_and_own_source(self):
        d = fx.fixture()
        built = fx.geo_table(len(d))
        own = fx.geo_table(len(d), 0.01)
        own.loc[own.index[:7], ["lat", "lon", "dist_centre_km", "rot45_a", "rot45_b"]] = np.nan
        own.loc[own.index[:7], "geo_level"] = 5

        def fit(model, params, Xtr, ytr, Xva, ci, seed, threads, offset):
            own = "lat" in Xva and np.isnan(Xva["lat"].values).any()  # only B_own has listings without a point
            return np.full(len(Xva), np.mean(ytr)) + (0.01 if own else 0)

        asked = []
        fx.run(self.root / "coords", "A,B,B_own", geo_calls=asked, geo={"old": built, "new": own}, fit=fit)
        m = fx.manifest(self.root / "coords")
        self.assertEqual(asked, [["old", "new"]])
        cfg = m["configs"]
        self.assertEqual(cfg["B_own"]["columns"], cfg["B"]["columns"])
        self.assertEqual((cfg["B_own"]["cfg"]["geo"], cfg["B"]["cfg"]["geo"]), ("new", "old"))
        strip = lambda c: {k: v for k, v in c.items() if k != "geo"}  # noqa: E731
        self.assertEqual(strip(cfg["B_own"]["cfg"]), strip(cfg["B"]["cfg"]))
        self.assertEqual(cfg["B_own"]["params"], cfg["B"]["params"])
        r = pd.read_csv(self.root / "coords" / "results.csv")
        self.assertFalse(np.allclose(r[r.setting == "B_own"].medAPE.values, r[r.setting == "B"].medAPE.values))
        asked.clear()
        fx.run(self.root / "ab", "A,B", geo_calls=asked)
        self.assertEqual(asked, [["old"]])  # without B_own only the built coordinates are loaded

    # ---- the method comparison ----------------------------------------------------------------------------------
    def test_method_comparison_uses_step_a_features_and_baseline_parameters(self):
        out = self.root / "cmp"
        fx.run(out, "A," + ",".join(f"M_{m}" for m in METHODS))
        m = fx.manifest(out)
        base = runner.read_config()["baselines"]
        self.assertEqual(len(METHODS), 7)
        for mdl in METHODS:
            c = m["configs"][f"M_{mdl}"]
            self.assertEqual((c["model"], c["params"]), (mdl, {} if mdl == "base" else base[mdl]))
            self.assertEqual(c["columns"], m["configs"]["A"]["columns"])
        r = pd.read_csv(out / "results.csv")
        self.assertEqual(dict(zip(r.setting, r.model))["M_xgb"], "xgb")

    def test_method_comparison_must_be_complete(self):
        with self.assertRaises(ValueError):  # a subset of the methods
            fx.run(self.root / "a", "M_base,M_ols")
        conf = runner.read_config()
        no_rf = fx.write_config(self.root, baselines={k: v for k, v in conf["baselines"].items() if k != "rf"})
        with self.assertRaises(ValueError):  # baseline parameters of one method missing
            fx.run(self.root / "b", ",".join(f"M_{m}" for m in METHODS), config_path=no_rf)

    def test_unknown_or_repeated_configurations_are_refused(self):
        for names in ("X", "A,A", 'X={"geo":"new_fb"}', "M_cat", "M_lgbm"):
            with self.subTest(names=names), self.assertRaises(ValueError):
                fx.run(self.root / f"bad{abs(hash(names))}", names)

    # ---- one run per directory, manifest ------------------------------------------------------------------------
    def test_second_run_into_same_directory_is_refused(self):
        out = self.root / "runA"
        fx.run(out, "A")
        before = {f: fx.md5(out / f) for f in ("results.csv", "folds.csv", "manifest.json")}
        with self.assertRaises(FileExistsError):
            fx.run(out, "A")
        self.assertEqual(before, {f: fx.md5(out / f) for f in before})

    def test_runs_in_separate_directories_do_not_mix(self):
        fx.run(self.root / "runA", "A")
        a = {f: fx.md5(self.root / "runA" / f) for f in ("results.csv", "folds.csv")}
        fx.run(self.root / "runB", "A,B")
        self.assertEqual(a, {f: fx.md5(self.root / "runA" / f) for f in a})
        for d in ("runA", "runB"):
            r = pd.read_csv(self.root / d / "results.csv")
            self.assertEqual(r.run_id.nunique(), 1)
            self.assertFalse(r.duplicated(["setting", "seed"]).any())

    def test_manifest_is_written_before_the_fits_and_complete_after(self):
        seen = []
        orig = runner.check_schema

        def spy(cfg, mats, flags=()):
            seen.append(fx.manifest(self.root / "runA")["status"])
            return orig(cfg, mats, flags)

        with patch.object(runner, "check_schema", spy):
            fx.run(self.root / "runA", "A")
        self.assertEqual(seen[0], "running")
        self.assertEqual(fx.manifest(self.root / "runA")["status"], "complete")

    def test_nonfinite_price_metrics_are_flagged_not_clipped(self):
        out = self.root / "run"
        fx.run(out, "A", seeds=(0,), fit=lambda *a: np.full(len(a[4]), 800.0))  # exp(800) overflows
        r = pd.read_csv(out / "results.csv")
        self.assertIn("MAE_trieu", r.nonfinite_metrics.iloc[0])
        self.assertTrue(np.isinf(r.MAE_trieu.iloc[0]))
        self.assertIn("WARNING", (out / "ablation.log").read_text())

    # ---- ablation_report.check_run ------------------------------------------------------------------------------
    def test_report_accepts_a_complete_run_and_a_subset(self):
        out = self.root / "runA"
        fx.run(out, "A,B")
        report.check_run(str(out))
        report.check_run(str(out), ["B"])
        (out / "oof" / "A.csv.gz").unlink()  # a stored run may keep the OOF of some configurations only
        report.check_run(str(out), ["B"])
        with self.assertRaises(FileNotFoundError):
            report.check_run(str(out))
        with self.assertRaises(ValueError):
            report.check_run(str(out), ["S2"])

    def test_report_rejects_mixed_runs(self):
        out = self.root / "runA"
        fx.run(out, "A,B")
        r = pd.read_csv(out / "results.csv")
        r.loc[0, "run_id"] = "other"
        r.to_csv(out / "results.csv", index=False)
        with self.assertRaises(ValueError):
            report.check_run(str(out))
        m = fx.manifest(out)
        m["outputs_md5"]["results.csv"] = fx.md5(out / "results.csv")  # re-signed: the run id still differs
        (out / "manifest.json").write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            report.check_run(str(out))

    def test_report_rejects_missing_fold_or_changed_oof(self):
        out = self.root / "runA"
        fx.run(out, "A")
        m = fx.manifest(out)
        pd.read_csv(out / "folds.csv").iloc[:-1].to_csv(out / "folds.csv", index=False)
        m["outputs_md5"]["folds.csv"] = fx.md5(out / "folds.csv")
        (out / "manifest.json").write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            report.check_run(str(out))
        out = self.root / "runB"
        fx.run(out, "A")
        o = pd.read_csv(out / "oof" / "A.csv.gz")
        o.loc[0, "fold"] = (o.loc[0, "fold"] + 1) % 5
        o.to_csv(out / "oof" / "A.csv.gz", index=False)
        with self.assertRaises(ValueError):
            report.check_run(str(out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
