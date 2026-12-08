"""run_tune (local tuning of CatBoost-TE: fit / select / choose) and run_diag_s2 (dev diagnostics). Tuning runs are
produced by run_tune's own mode_fit on the fixture with a stub fit (no CatBoost), then tampered with and re-signed so
that only the content checks can catch the problem.   python -m unittest discover -s tests"""
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import fixtures as fx
from src.model import run_diag_s2 as diag, run_tune as tune
from src.model.extra import build_mats


def stub_fit(prm, checkpoints, m, seed, threads):
    """Constant prediction shifted per setting, so the ranking is deterministic."""
    shift = prm["depth"] * 1e-3 + prm["learning_rate"] + prm["l2_leaf_reg"] * 1e-4 + prm["iterations"] * 1e-6
    k = checkpoints[0]
    return {k: np.full(len(m[1]), np.mean(m[3]) + shift)}, {k: np.full(len(m[0]), np.mean(m[3]) + shift)}, 0.0, k


class Helpers(unittest.TestCase):
    def test_old_parameters_are_the_final_parameters(self):
        conf = fx.runner.read_config()
        self.assertEqual(tune.params_of(tune.OLD[0]), conf["catboost_te"])
        self.assertEqual(tune.OLD[1], conf["catboost_te"]["iterations"])
        self.assertTrue(all("iterations" in v for v in tune.SETTINGS.values()))  # every setting is its own fit

    def test_fit_uses_each_setting_own_tree_count(self):
        m = build_mats(fx.make_pack(fx.fixture()), fx.config(), fx.DEV, fx.HELD, 0)
        va, _, _, ntree = tune.fit_staged(dict(depth=4, learning_rate=0.1, l2_leaf_reg=1.0, random_strength=1.0,
                                               iterations=25), [25], m, 0, 1)  # the real CatBoost, 25 trees
        self.assertEqual((ntree, list(va)), (25, [25]))

    def choose_from(self, root, med):
        rows = [dict(tune.params_of(st), setting=st, medAPE_mean=v) for st, v in med.items()]
        t = pd.DataFrame(rows).sort_values(["medAPE_mean", "setting"])
        out, cand = Path(root, "chosen.json"), Path(root, "cand.json")
        cand.write_text("{}")
        with patch.object(tune, "choice_table", lambda *a: (t, {"run_id": "s"}, {"run_id": "v"})), \
                redirect_stdout(io.StringIO()):
            tune.mode_choose(type("A", (), dict(runs=["s", "v"], candidates=str(cand), out=str(out)))())
        return json.loads(out.read_text())

    def test_choice_rule(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.choose_from(root, {"T0": .1405, "T1": .1400, "T2": .1450, "T3": .1460})
            self.assertEqual((c["setting"], c["iterations"], c["keep_old"]), ("T0", 3000, True))  # within 0.1 point
            c = self.choose_from(root, {"T0": .1470, "T1": .1400, "T2": .1450, "T3": .1460})
            self.assertEqual((c["setting"], c["iterations"], c["keep_old"]), ("T1", 4000, False))
            self.assertEqual(c["params"], dict(tune.SETTINGS["T1"], **tune.FIXED))


class Integrity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        d = fx.fixture().reset_index(drop=True)
        pack = fx.make_pack(d)
        y = np.log(d.price_vnd.values.astype(float))
        self.dev = (d, y, d.split_group.values, pack, fx.config(), str(self.root), pack.txt, "cat_te")
        for mod in (tune, diag):  # select / choose / diagnostics validate against the fixture's dev rows
            p = patch.object(mod, "dev_pack", lambda c: self.dev)
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def fit(self, name, seeds, settings=None, folds=None, iterations=None):
        out = self.root / name
        a = type("A", (), dict(out=str(out), settings=",".join(settings or tune.SETTINGS), seeds=seeds, folds=folds,
                               iterations=iterations, config="S2", n_jobs=1, threads_per_fit=1))()
        with patch.object(tune, "fit_staged", stub_fit), redirect_stdout(io.StringIO()):
            tune.mode_fit(a)
        return str(out)

    def select(self, screen, name="cand.json"):
        out = self.root / name
        with redirect_stdout(io.StringIO()):
            tune.mode_select(type("A", (), dict(runs=[screen], out=str(out)))())
        return str(out)

    def choose(self, screen, verify, cand, name="chosen.json"):
        out = self.root / name
        with redirect_stdout(io.StringIO()):
            tune.mode_choose(type("A", (), dict(runs=[screen, verify], candidates=cand, out=str(out)))())
        return json.loads(out.read_text())

    def verify_settings(self, cand):
        return sorted({c[0] for c in json.loads(Path(cand).read_text())["candidates"]})

    def resign(self, run):
        """Recompute every hash in the manifest, as a careless re-run or hand edit would."""
        m = json.loads(Path(run, "manifest.json").read_text())
        m["outputs_md5"] = {f: fx.md5(Path(run, f)) for f in m["outputs_md5"]}
        m["oof_md5"] = {f: fx.md5(Path(run, "oof", f)) for f in m["oof_md5"]}
        Path(run, "manifest.json").write_text(json.dumps(m))

    def copy(self, run, name):
        dst = self.root / name
        shutil.copytree(run, dst)
        return str(dst)

    def good_runs(self):
        screen = self.fit("screen", [0])
        cand = self.select(screen)
        verify = self.fit("verify", [1, 2], settings=self.verify_settings(cand))
        return screen, cand, verify

    # ---- the positive path ----------------------------------------------------------------------------------
    def test_complete_runs_are_accepted_and_ranked_on_recomputed_metrics(self):
        screen, cand, verify = self.good_runs()
        c = self.choose(screen, verify, cand)
        self.assertEqual(c["params"], tune.params_of(c["setting"]))
        self.assertEqual(len(c["table"]), len(json.loads(Path(cand).read_text())["candidates"]))
        d, y = self.dev[0], self.dev[1]
        yv = pd.Series(y, index=d.listing_uid.values)
        for row in c["table"]:
            o = pd.concat([pd.read_csv(Path(run, "oof", f"{row['setting']}_it{row['iterations']}.csv.gz"))
                           for run in (screen, verify)])
            med = [tune.metrics(yv.reindex(g.listing_uid).values, g.pred_log.values)["medAPE"] for _, g in o.groupby("seed")]
            self.assertAlmostEqual(row["medAPE_mean"], float(np.mean(med)), places=12)

    # ---- probes, fold subsets, missing folds -------------------------------------------------------------------
    def test_one_fold_verify_is_refused_even_when_disguised(self):
        screen = self.fit("screen", [0])
        cand = self.select(screen)
        verify = self.fit("verify1", [1, 2], settings=self.verify_settings(cand), folds=[0])
        m = json.loads(Path(verify, "manifest.json").read_text())
        self.assertEqual(m["status"], "probe_only")
        with self.assertRaises(ValueError):
            self.choose(screen, verify, cand)
        m.update(status="complete", probe=False, folds=[0, 1, 2, 3, 4])
        Path(verify, "manifest.json").write_text(json.dumps(m))
        self.resign(verify)
        with self.assertRaises(ValueError):
            self.choose(screen, verify, cand)

    def test_missing_fold_with_resigned_hashes_is_refused(self):
        screen, cand, verify = self.good_runs()
        f = pd.read_csv(Path(verify, "folds.csv"))
        f[~((f.seed == 2) & (f.fold == 3))].to_csv(Path(verify, "folds.csv"), index=False)
        for p in Path(verify, "oof").glob("*.csv.gz"):
            o = pd.read_csv(p)
            o[~((o.seed == 2) & (o.fold == 3))].to_csv(p, index=False)
        self.resign(verify)
        with self.assertRaises(ValueError):
            self.choose(screen, verify, cand)

    def test_probe_runs_are_refused_by_select(self):
        for kw in (dict(folds=[0]), dict(iterations=300)):
            with self.subTest(kw=kw):
                probe = self.fit(f"probe_{list(kw)[0]}", [0], **kw)
                with self.assertRaises(ValueError):
                    self.select(probe, name="c.json")

    def test_screen_missing_a_registered_setting_is_refused(self):
        screen = self.fit("screen", [0], settings=[s for s in tune.SETTINGS if s != "T9"])
        with self.assertRaises(ValueError):
            self.select(screen)

    # ---- parameters, seeds, candidates, inputs -----------------------------------------------------------------
    def test_wrong_parameters_are_refused(self):
        screen, cand, verify = self.good_runs()
        bad = self.copy(screen, "screen_param")
        m = json.loads(Path(bad, "manifest.json").read_text())
        m["settings"]["T0"]["learning_rate"] = 0.05
        Path(bad, "manifest.json").write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            self.choose(bad, verify, cand)
        bad = self.copy(screen, "screen_csv_param")
        r = pd.read_csv(Path(bad, "results.csv"))
        r.loc[r.setting == "T0", "learning_rate"] = 0.99  # results.csv disagrees with the registry
        r.to_csv(Path(bad, "results.csv"), index=False)
        self.resign(bad)
        with self.assertRaises(ValueError):
            self.select(bad, name="c5.json")

    def test_verify_with_wrong_seeds_is_refused(self):
        screen = self.fit("screen", [0])
        cand = self.select(screen)
        verify = self.fit("verify", [1], settings=self.verify_settings(cand))
        with self.assertRaises(ValueError):
            self.choose(screen, verify, cand)

    def test_candidate_file_must_belong_to_the_screen(self):
        screen, cand, verify = self.good_runs()
        c = json.loads(Path(cand).read_text())
        for bad in (dict(c, screening_run="other"), dict(c, candidates=c["candidates"][::-1]),
                    dict(c, screening_results_md5="0" * 32)):
            with self.subTest(bad=list(bad.items())[0]):
                Path(self.root, "bad.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    self.choose(screen, verify, str(Path(self.root, "bad.json")))

    def test_different_code_or_data_is_refused(self):
        screen, cand, verify = self.good_runs()
        bad = self.copy(verify, "verify_code")
        m = json.loads(Path(bad, "manifest.json").read_text())
        m["inputs"]["code_sha256"] = "x"  # screen and verify from different code
        Path(bad, "manifest.json").write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            self.choose(screen, bad, cand)
        for run in (screen, verify):  # both agree with each other but not with the current data
            m = json.loads(Path(run, "manifest.json").read_text())
            m["inputs"]["housing_merged_md5"] = "0" * 32
            Path(run, "manifest.json").write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            self.choose(screen, verify, cand)

    # ---- out-of-fold content, stored metrics, fold map, hashes ---------------------------------------------------
    def test_bad_oof_content_is_refused(self):
        screen, cand, verify = self.good_runs()
        for case in ("duplicate", "nonfinite", "fold", "missing"):
            with self.subTest(case=case):
                bad = self.copy(verify, f"verify_{case}")
                p = next(Path(bad, "oof").glob("*.csv.gz"))
                o = pd.read_csv(p)
                if case == "duplicate":
                    o.loc[1, "listing_uid"] = o.loc[0, "listing_uid"]
                elif case == "nonfinite":
                    o.loc[0, "pred_log"] = np.inf
                elif case == "fold":
                    o.loc[0, "fold"] = (o.loc[0, "fold"] + 1) % 5
                else:
                    o = o.iloc[1:]
                o.to_csv(p, index=False)
                self.resign(bad)
                with self.assertRaises(ValueError):
                    self.choose(screen, bad, cand)

    def test_edited_metrics_are_refused(self):
        screen, cand, verify = self.good_runs()
        won = self.choose(screen, verify, cand)["setting"]
        other = [s for s in self.verify_settings(cand) if s != won][0]
        cases = [("results.csv", lambda r: r.assign(medAPE=np.where(r.setting == other, 0.0001, r.medAPE))),
                 ("results.csv", lambda r: r.assign(MAE_trieu=np.where(r.index == 0, np.inf, r.MAE_trieu))),
                 ("folds.csv", lambda f: f.assign(medAPE=np.where(f.index == 0, f.medAPE * 0.5, f.medAPE)))]
        for i, (file, edit) in enumerate(cases):
            with self.subTest(case=i):
                bad = self.copy(verify, f"verify_metric{i}")
                edit(pd.read_csv(Path(bad, file))).to_csv(Path(bad, file), index=False)
                self.resign(bad)
                with self.assertRaises(ValueError):
                    self.choose(screen, bad, cand, name=f"c{i}.json")
        bad = self.copy(screen, "screen_metric")  # the same edit in the screening run: select refuses it
        r = pd.read_csv(Path(bad, "results.csv"))
        r.loc[r.setting == "T9", "medAPE"] = 0.0001
        r.to_csv(Path(bad, "results.csv"), index=False)
        self.resign(bad)
        with self.assertRaises(ValueError):
            self.select(bad, name="c3.json")

    def test_consistent_fold_map_off_the_grouped_split_is_refused(self):
        screen, cand, verify = self.good_runs()
        swap = lambda v: v.map({0: 1, 1: 0}).fillna(v).astype(int)  # noqa: E731
        fm = pd.read_csv(Path(verify, "fold_map.csv"))
        fm["fold_s1"] = swap(fm.fold_s1)
        fm.to_csv(Path(verify, "fold_map.csv"), index=False)
        for p in Path(verify, "oof").glob("*.csv.gz"):
            o = pd.read_csv(p)
            o.loc[o.seed == 1, "fold"] = swap(o.loc[o.seed == 1, "fold"])
            o.to_csv(p, index=False)
        f = pd.read_csv(Path(verify, "folds.csv"))
        f.loc[f.seed == 1, "fold"] = swap(f.loc[f.seed == 1, "fold"])
        f.to_csv(Path(verify, "folds.csv"), index=False)
        self.resign(verify)
        with self.assertRaises(ValueError) as e:
            self.choose(screen, verify, cand)
        self.assertIn("grouped split", str(e.exception))

    def test_fold_size_must_match_the_map(self):
        screen, cand, verify = self.good_runs()
        f = pd.read_csv(Path(verify, "folds.csv"))
        f.loc[0, "n"] += 1
        f.loc[1, "n"] -= 1
        f.to_csv(Path(verify, "folds.csv"), index=False)
        self.resign(verify)
        with self.assertRaises(ValueError):
            self.choose(screen, verify, cand)

    def test_required_output_hashes(self):
        screen, cand, verify = self.good_runs()
        for key, f in (("outputs_md5", "folds.csv"), ("outputs_md5", "fold_map.csv"), ("oof_md5", None)):
            with self.subTest(key=key, f=f):
                bad = self.copy(verify, f"verify_nohash_{f}")
                m = json.loads(Path(bad, "manifest.json").read_text())
                m[key].pop(f or sorted(m[key])[0])
                Path(bad, "manifest.json").write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    self.choose(screen, bad, cand, name="c6.json")

    # ---- diagnostics ------------------------------------------------------------------------------------------
    def test_diagnostics_refuse_a_chosen_file_that_does_not_match(self):
        screen, cand, verify = self.good_runs()
        c = self.choose(screen, verify, cand)
        a = type("A", (), dict(chosen=str(self.root / "chosen.json"), tune_runs=[screen, verify], candidates=cand))()
        self.assertEqual(diag.validated_chosen(a)[1], (c["setting"], c["iterations"]))
        other = [s for s in tune.SETTINGS if s != c["setting"]][0]
        Path(self.root, "chosen.json").write_text(json.dumps(dict(c, setting=other, params=tune.params_of(other))))
        with self.assertRaises(ValueError):
            diag.validated_chosen(a)

    def test_diagnostics_fit_is_refits_and_importance_only(self):
        screen, cand, verify = self.good_runs()
        self.choose(screen, verify, cand)
        out = self.root / "diag"
        a = type("A", (), dict(chosen=str(self.root / "chosen.json"), tune_runs=[screen, verify], candidates=cand,
                               out=str(out), n_jobs=1, threads_per_fit=1))()

        class Stub:
            def predict(self, X):
                return np.full(len(X), 20.0)

        fits = []

        def counting(*args, **kw):
            fits.append(1)
            return Stub(), args[4]

        with patch.object(diag, "boost_fit", counting), redirect_stdout(io.StringIO()):
            diag.mode_fit(a)
        m = json.loads(Path(out, "manifest.json").read_text())
        self.assertEqual(m["status"], "complete")
        self.assertEqual(len(fits), 5)  # one refit per fold, nothing else
        self.assertEqual(sorted(m["outputs_md5"]), sorted(["refit_folds.csv", "perm_importance_folds.csv",
                                                           "perm_importance.csv", "oof_full_refit_seed0.csv.gz"]))
        self.assertNotIn("fraction", pd.read_csv(out / "refit_folds.csv").columns)

    def test_overlap_map_must_cover_dev(self):
        uid = pd.Index([1, 2, 3])
        p = self.root / "ov.csv"
        pd.DataFrame({"listing_uid": [1, 2, 3], "ext_match": [True, False, True]}).to_csv(p, index=False)
        self.assertEqual(list(diag.overlap_flags(uid, p)), [True, False, True])
        for bad in (pd.DataFrame({"listing_uid": [1, 2], "ext_match": [True, False]}),
                    pd.DataFrame({"listing_uid": [1, 2, 3], "ext_match": [True, None, False]}),
                    pd.DataFrame({"listing_uid": [1, 1, 2, 3], "ext_match": [True, True, False, False]})):
            bad.to_csv(p, index=False)
            with self.assertRaises(ValueError):
                diag.overlap_flags(uid, p)


class Permutation(unittest.TestCase):
    def test_group_mixing_floats_and_integer_categoricals(self):
        """The real CatBoost: a permuted group with float and integer-coded categorical columns keeps the dtypes."""
        rng = np.random.RandomState(0)
        n = 400
        X = pd.DataFrame({"log_area": rng.normal(4, 0.5, n), "num_floors": rng.randint(1, 6, n).astype(float),
                          "property_type": rng.randint(0, 4, n), "province": rng.randint(0, 3, n)})
        y = 20 + X.log_area + 0.1 * X.property_type + rng.normal(0, 0.1, n)
        ci = [X.columns.get_loc("property_type"), X.columns.get_loc("province")]
        tr, va = np.arange(300), np.arange(300, n)
        m = (X.iloc[tr].reset_index(drop=True), X.iloc[va].reset_index(drop=True), ci, y.values[tr])
        prm = dict(depth=3, learning_rate=0.1, l2_leaf_reg=1.0, iterations=20, random_strength=1.0)
        groups = diag.feature_groups(list(X.columns))
        self.assertEqual(len({groups[c] for c in X.columns}), 1)
        pva, ptr, sec, imp = diag.fit_one(prm, m, 0, 1, perm=True, y_va=y.values[va])
        self.assertEqual(len(pva), len(va))
        self.assertEqual(len(imp), diag.REPEATS)
        self.assertTrue(all(np.isfinite(r["d_medAPE"]) for r in imp))


if __name__ == "__main__":
    unittest.main(verbosity=2)
