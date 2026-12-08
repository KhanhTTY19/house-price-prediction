"""Final training (run_holdout) and the predictor on the synthetic fixture: stub models, no CatBoost fit, no real test
row.   python -m unittest discover -s tests"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import fixtures as fx
from src.model import predictor as pr, run_holdout as rh
from src.model.extra import build_mats
from src.model.features import FeatureBuilder, base_table
from src.model.text_model import TextFeature, prepare


class Const:
    """A picklable stand-in for a fitted CatBoost model."""

    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)


def stub_fit_predict(model, params, Xtr, ytr, Xap, ci, seed=0, threads=4, return_model=False):
    p = np.full(len(Xap), 20.0 + seed * 0.1)
    return (p, Const(20.0 + seed * 0.1)) if return_model else p


class Lin:
    """A picklable stand-in whose prediction depends on every feature (for prediction parity)."""

    def __init__(self, seed, n):
        self.b, self.w = 20.0 + seed * 0.01, np.linspace(0.001, 0.01, n)

    def predict(self, X):
        return self.b + np.nan_to_num(np.asarray(X, dtype=float)) @ self.w


class Holdout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.d = fx.fixture().reset_index(drop=True)
        self.n_cols = build_mats(fx.make_pack(self.d), fx.config(), fx.DEV, fx.HELD, 0)[0].shape[1]

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, out, n_features=None, seeds=(0, 1, 2), features=None, fit=stub_fit_predict, **patches):
        conf = fx.runner.read_config()
        conf["final"] = dict(seeds=list(seeds), n_features=n_features or self.n_cols)
        if features is not None:
            conf["features"] = features
        argv = ["run_holdout.py", "--out", str(out), "--model-file", str(self.root / "model.joblib"), "--n-jobs", "1"]
        with patch.multiple(rh, load=lambda: self.d, holdout=lambda df: (fx.DEV, fx.HELD), read_config=lambda: conf,
                            load_ext=lambda d, folder, transfer=True: fx.ext_table(len(d), transfer),
                            load_geo_sources=lambda d, s: {k: fx.geo_table(len(d)) for k in s},
                            fit_predict=fit, **patches), \
                patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            rh.main()

    def test_final_fit_on_all_dev_rows_and_seed_average(self):
        out = self.root / "final_test"
        self.run_main(out)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual((m["status"], m["n_features"], m["seeds"]), ("complete", self.n_cols, [0, 1, 2]))
        self.assertEqual(m["params"], fx.runner.read_config()["catboost_te"])
        p = pd.read_csv(out / "test_predictions.csv")
        self.assertEqual(list(p.listing_uid), list(self.d.listing_uid.iloc[fx.HELD]))
        np.testing.assert_allclose(p.pred_log, 20.1)  # mean of the three seeds
        np.testing.assert_allclose(p.pred_log, p[["pred_log_s0", "pred_log_s1", "pred_log_s2"]].mean(1))
        b = joblib.load(self.root / "model.joblib")
        self.assertEqual(sorted(b["estimators"]), [0, 1, 2])
        self.assertEqual(len(b["columns"]), self.n_cols)
        ref = build_mats(fx.make_pack(self.d), fx.config(), fx.DEV, fx.HELD, 0)[0]
        self.assertEqual(b["columns"], list(ref.columns))  # the CV's column order
        for f in ("test_metrics.csv", "test_breakdown.csv", "test_segments.csv"):
            self.assertTrue((out / f).exists())

    def test_test_set_is_scored_once_and_column_count_is_checked(self):
        out = self.root / "final_test"
        self.run_main(out)
        with self.assertRaises(FileExistsError):
            self.run_main(out)
        with self.assertRaises(ValueError):
            self.run_main(self.root / "other", n_features=self.n_cols + 1)

    def test_final_matrices_are_the_cv_matrices_on_all_dev_rows(self):
        with patch.multiple(rh, load_ext=lambda d, folder, transfer=True: fx.ext_table(len(d), transfer),
                            load_geo_sources=lambda d, s: {k: fx.geo_table(len(d)) for k in s}):
            Xfit, Xapp, ci, yfit, _, _ = rh.final_matrices(self.d, fx.DEV, fx.HELD, fx.config())
        ref = build_mats(fx.make_pack(self.d), fx.config(), fx.DEV, fx.HELD, 0)
        pd.testing.assert_frame_equal(Xfit, ref[0])
        pd.testing.assert_frame_equal(Xapp, ref[1])
        self.assertEqual(ci, ref[2])

    def test_price_segments(self):
        y = np.log([1e9, 5e9, 20e9, 2e9])
        p = np.log([2e9, 4e9, 12e9, 4e9])
        s = rh.segments(y, p).iloc[0]
        self.assertAlmostEqual(s.accuracy, 0.75)
        self.assertEqual(json.loads(s.confusion_rows_true), [[1, 1, 0], [0, 1, 0], [0, 0, 1]])


class Serving(unittest.TestCase):
    """The predictor's feature blocks = the training functions applied with the transformations fitted on the dev rows."""

    def setUp(self):
        self.d = fx.fixture().reset_index(drop=True)
        self.pack = fx.make_pack(self.d)
        self.ref = build_mats(self.pack, fx.config(), fx.DEV, fx.HELD, 0)[1]
        cfg = fx.config()
        fb = FeatureBuilder(self.pack.X, self.pack.keys, self.pack.y, self.pack.groups, cfg["te_levels"], cfg["te_smooth"])
        vec, svd = TextFeature(self.pack.texts, n_svd=20, seed=0).fit(fx.DEV)
        self.serving = dict(cfg=cfg, cols=list(self.ref.columns), dtypes=[str(t) for t in self.ref.dtypes], cat_idx=[],
                            te_inference_tables=fb.te_fit(fx.DEV), text=dict(vec=vec, svd=svd), ext_tabs=None,
                            ext_model=None, lookups={},
                            categories={c: list(pd.Categorical(self.d[c].astype("string")).categories) for c in fx.CATS})
        self.P = pr.Predictor(dict(serving=self.serving, estimators=None), verify=False)
        self.rows = self.d.iloc[fx.HELD]

    def test_structured_target_encoding_and_text_blocks(self):
        X = self.P._base(self.rows)
        base_cols = list(base_table(self.d)[0].columns)
        pd.testing.assert_frame_equal(X[base_cols].reset_index(drop=True), self.ref[base_cols], check_dtype=True)
        te = self.P._te(self.rows, X)
        pd.testing.assert_frame_equal(te.reset_index(drop=True), self.ref[list(te.columns)])
        t = self.P._text(self.rows)
        self.assertEqual(list(t.columns), [f"txt_svd{i}" for i in range(20)])
        self.assertEqual(t.index.tolist(), self.rows.index.tolist())
        np.testing.assert_allclose(t.values, self.ref[list(t.columns)].values, rtol=0, atol=1e-6)

    def test_no_booster_without_transfer_and_column_mismatch_is_refused(self):
        self.assertIsNone(self.P.ext_booster)
        self.assertEqual(list(self.P._ext(self.rows, pd.DataFrame({"log_area": np.ones(len(self.rows))}, index=self.rows.index))), [])
        with self.assertRaises(ValueError):
            pr.Predictor(dict(serving=self.serving, columns=self.serving["cols"][::-1], estimators={}), verify=False)

    def test_prediction_is_the_mean_of_the_seed_models(self):
        P = pr.Predictor(dict(serving=self.serving, columns=self.serving["cols"],
                              estimators={0: Const(np.log(2e9)), 1: Const(np.log(8e9))}), verify=False)
        F = self.ref.iloc[:2].copy()
        r = self.rows.iloc[:2].assign(land_area_m2=100.0)
        with patch.object(P, "features", lambda rows: (F, r)):
            out = P.predict(r, n_similar=0)
        np.testing.assert_allclose(out.pred_price_vnd, 4e9)  # geometric mean of 2 and 8 billion
        self.assertEqual(list(out.segment), ["3-10 ty", "3-10 ty"])
        np.testing.assert_allclose(out.pred_ppm2_vnd, 4e7)

    def test_external_counts_are_float_for_a_single_fully_matched_listing(self):
        tabs = {"district": pd.DataFrame({"key_d": ["k"], "ext_d_med": [18.0], "ext_d_n": [3]}),
                "street": pd.DataFrame({"key_s": ["k|s"], "ext_s_med": [18.5], "ext_s_n": [2]}),
                "district_front": pd.DataFrame({"key_d": ["k"], "front": ["hem"], "ext_df_med": [18.1], "ext_df_n": [1]}),
                "street_front": pd.DataFrame({"key_s": ["k|s"], "front": ["hem"], "ext_sf_med": [18.2], "ext_sf_n": [1]})}
        P = pr.Predictor(dict(serving=dict(self.serving, ext_tabs=tabs), estimators=None), verify=False)
        r = pd.DataFrame({"province": ["p"], "district_old": ["d"], "street": ["s"], "property_type": ["Nhà ngõ, hẻm"]})
        with patch.object(pr, "spatial_key", lambda a, b: "k"), patch.object(pr, "street_key", lambda s: "s"):
            o = P._ext(r, pd.DataFrame({"log_area": [4.0]}))
        self.assertTrue(all(str(t) == "float64" for t in o.dtypes))  # counts were int64 before the fix
        self.assertEqual(o.ext_d_n.iloc[0], 3.0)

    def test_parity_checks_names_order_and_missing_values(self):
        a = pd.DataFrame({"x": [1.0, np.nan], "y": [2.0, 3.0]})
        self.assertEqual(pr.parity(a, a.copy()), 0.0)
        self.assertAlmostEqual(pr.parity(a, a.assign(y=[2.5, 3.0])), 0.5)
        with self.assertRaises(ValueError):
            pr.parity(a, a[["y", "x"]])
        with self.assertRaises(ValueError):
            pr.parity(a, a.fillna(0))
        with self.assertRaises(AssertionError):  # the checks fail, not only print, above the threshold
            pr.assert_feature_parity(a, a.assign(y=[2.0, 3.0 + 1e-6]))
        with self.assertRaises(AssertionError):
            pr.assert_feature_parity(a, a.astype({"y": "float32"}))
        self.assertEqual(pr.assert_feature_parity(a, a.copy()), 0.0)


class FinalBundle(unittest.TestCase):
    """BLOCKER 1 smoke test on the fixture: run_holdout saves the models and the serving state of the SAME fit in one
    file; the predictor loads it, fits nothing, and reproduces the final matrix of the apply rows and the predictions.
    Configuration without the external / coordinate blocks (those read real lookup files; checked by
    `predictor.py --check-dev` on dev rows)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.d = fx.fixture().reset_index(drop=True)
        self.cfg = fx.config(ext=None, geo=None)
        self.seen = []

        def fit(model, params, Xtr, ytr, Xap, ci, seed=0, threads=4, return_model=False):
            self.seen.append((Xtr.copy(), Xap.copy()))
            m = Lin(seed, Xap.shape[1])
            return (m.predict(Xap), m) if return_model else m.predict(Xap)

        self.fit = fit
        self.h = Holdout()
        self.h.tmp, self.h.root, self.h.d = self.tmp, self.root, self.d
        self.h.n_cols = build_mats(fx.make_pack(self.d), self.cfg, fx.DEV, fx.HELD, 0)[0].shape[1]

    def tearDown(self):
        self.tmp.cleanup()

    def run_final(self):
        self.h.run_main(self.root / "final_test", features=self.cfg, fit=self.fit)
        return joblib.load(self.root / "model.joblib")

    def test_saved_state_reproduces_final_matrix_and_predictions(self):
        b = self.run_final()
        self.assertEqual(sorted(b), sorted(["estimators", "columns", "cat_idx", "cfg", "model", "params", "seeds",
                                            "config_md5", "code_sha256", "run_started", "serving"]))
        P = pr.Predictor(b)  # verify=True: no lookup file in this configuration
        rows = self.d.iloc[fx.HELD]
        with patch.object(P, "complete", lambda r: r.copy()):  # raw-field derivation: real data, --check-dev
            F, _ = P.features(rows)
            out = P.predict(rows, n_similar=0)
        Xte = self.seen[0][1]
        self.assertEqual(pr.assert_feature_parity(Xte, F, tol=0.0), 0.0)  # bit-identical: the stored objects
        self.assertEqual([F.columns.get_loc(c) for c in fx.CATS], b["serving"]["cat_idx"])
        ref = pd.read_csv(self.root / "final_test" / "test_predictions.csv")
        np.testing.assert_allclose(np.log(out.pred_price_vnd.values), ref.pred_log.values, rtol=0, atol=1e-12)

    def test_inference_te_is_fitted_on_all_dev_rows_and_differs_from_the_oof_training_values(self):
        b = self.run_final()
        pack = fx.make_pack(self.d)
        fb = FeatureBuilder(pack.X, pack.keys, pack.y, pack.groups, self.cfg["te_levels"], self.cfg["te_smooth"])
        want = fb.te_fit(fx.DEV)
        self.assertEqual(b["serving"]["te_inference_tables"], want)
        Xdev = self.seen[0][0]
        te_cols = [c for c in Xdev if c.startswith("te_")]
        full = fb.te_apply(want, fx.DEV)
        self.assertFalse(np.allclose(Xdev[te_cols].values, full[te_cols].values))  # training rows: out-of-fold

    def test_text_state_is_stored_not_refitted(self):
        b = self.run_final()
        vec, svd = b["serving"]["text"]["vec"], b["serving"]["text"]["svd"]
        with patch.object(TextFeature, "fit", side_effect=AssertionError("refit")), \
                patch.object(TextFeature, "build", side_effect=AssertionError("refit")):
            P = pr.Predictor(b)
            with patch.object(P, "complete", lambda r: r.copy()):
                F, _ = P.features(self.d.iloc[fx.HELD])
        S = svd.transform(vec.transform(prepare(self.d.iloc[fx.HELD])))
        np.testing.assert_array_equal(F[[f"txt_svd{j}" for j in range(20)]].values, S)

    def test_lookup_guard_and_model_binding(self):
        b = self.run_final()
        b["serving"]["lookups"] = {"data/external/geocode_wards.csv": "0" * 64}
        with self.assertRaises(ValueError):
            pr.Predictor(b)
        b = joblib.load(self.root / "model.joblib")
        b["columns"] = b["columns"][::-1]  # models of another fit
        with self.assertRaises(ValueError):
            pr.Predictor(b)

    def test_missing_lookup_stops_before_any_fit(self):
        with self.assertRaises(FileNotFoundError):
            self.h.run_main(self.root / "x", features=self.cfg, fit=self.fit,
                            serving_lookups=lambda cfg: {"data/processed/ext_model.txt": None})
        self.assertEqual(self.seen, [])

    def test_artifact_checksums(self):
        meta = Path(pr.PROC, "ext_model_meta.json")
        f = self.root / "sums"
        f.write_text(f"{pr.sha256(str(meta))}  ext_model_meta.json\n")
        pr.check_artifacts(str(f))
        f.write_text(f"{'0' * 64}  ext_model_meta.json\n")
        with self.assertRaises(ValueError):
            pr.check_artifacts(str(f))


if __name__ == "__main__":
    unittest.main(verbosity=2)
