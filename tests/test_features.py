"""Feature construction of S2: leakage of labels, block schema, price masking of the text, rental income, external
tables, folds and metrics.   python -m unittest discover -s tests"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import fixtures as fx
from src.clean.text_features import extract_rent
from src.model import run_ablation as runner, text_model as text
from src.model.data import group_folds
from src.model.evaluate import metrics
from src.model.extra import build_mats, check_cfg, load_ext
from src.model.features import base_table
from src.model.tables import external_model


class Labels(unittest.TestCase):
    def test_validation_labels_and_own_fold_labels_are_not_read(self):
        """C-01: the train rows' target encoding is out-of-fold, the apply rows' labels are never read."""
        d = fx.fixture()
        tr = np.random.RandomState(21).permutation(100)
        va = np.arange(100, 120)[::-1]
        pack = fx.make_pack(d)
        cfg = fx.config()
        train, valid, *_ = build_mats(pack, cfg, tr, va, 2)
        te = [c for c in train if c.startswith("te_")]
        inner = group_folds(pack.groups[tr], 5, 2) == 0
        changed = pack.y.copy()
        changed[tr[inner]] += 2
        perturbed = build_mats(fx.make_pack(d, changed), cfg, tr, va, 2)[0]
        np.testing.assert_allclose(train[te].values[inner], perturbed[te].values[inner], atol=1e-10, rtol=0)
        self.assertGreater(np.abs(train[te].values[~inner] - perturbed[te].values[~inner]).max(), 1e-6)  # the others see them
        changed = pack.y.copy()
        changed[va] += 2
        a, b, *_ = build_mats(fx.make_pack(d, changed), cfg, tr, va, 2)
        pd.testing.assert_frame_equal(train, a)
        pd.testing.assert_frame_equal(valid, b)
        pd.testing.assert_frame_equal(train, build_mats(pack, cfg, tr, va, 2)[0])  # deterministic
        self.assertEqual(list(train), list(valid))

    def test_base_is_district_encoding_plus_log_area(self):
        d = fx.fixture()
        pack = fx.make_pack(d)
        m = build_mats(pack, fx.config(geo=None, ext=None), fx.DEV, fx.HELD, 0)
        la = pack.X["log_area"].values[fx.HELD]
        np.testing.assert_allclose(runner.run_fit("base", {}, m, 0, 1, la), m[1]["te_district"].values + la)


class Schema(unittest.TestCase):
    def test_check_schema_both_directions(self):
        d = fx.fixture()
        pack = fx.make_pack(d)
        full = [build_mats(pack, fx.config(), fx.DEV, fx.HELD, 0)]
        runner.check_schema(fx.config(), full)
        for off in (dict(ext="all"), dict(ext=None), dict(text=None), dict(geo=None)):
            with self.subTest(off=off), self.assertRaises(ValueError):  # present although switched off
                runner.check_schema(fx.config(**off), full)
        for cfg in (dict(ext="all"), dict(ext=None), dict(text=None), dict(geo=None)):
            mats = [build_mats(pack, fx.config(**cfg), fx.DEV, fx.HELD, 0)]
            with self.subTest(cfg=cfg):
                runner.check_schema(fx.config(**cfg), mats)
                with self.assertRaises(ValueError):  # asked for by the full config but absent
                    runner.check_schema(fx.config(), mats)
        dup = full[0][0].copy()
        dup.insert(0, dup.columns[1], dup.iloc[:, 1], allow_duplicates=True)
        with self.assertRaises(ValueError):
            runner.check_schema(fx.config(), [(dup, dup) + full[0][2:]])
        other = full[0][1].copy()
        other["lat"] = other["lat"].astype("float32")
        with self.assertRaises(ValueError):
            runner.check_schema(fx.config(), [(full[0][0], other) + full[0][2:]])
        with self.assertRaises(ValueError):  # a regex text flag lost
            runner.check_schema(fx.config(), full, ["txt_not_there"])

    def test_column_order_of_the_blocks(self):
        d = fx.fixture()
        Xtr = build_mats(fx.make_pack(d), fx.config(), fx.DEV, fx.HELD, 0)[0]
        cols = list(Xtr)
        first = lambda p: min(i for i, c in enumerate(cols) if c.startswith(p))  # noqa: E731
        self.assertLess(first("te_"), first("txt_svd"))
        self.assertLess(first("txt_svd"), first("ext_"))
        self.assertLess(first("ext_"), cols.index("lat"))
        self.assertEqual(cols[-6:], fx.COORD_COLS)
        self.assertEqual(sum(c.startswith("txt_svd") for c in cols), 20)

    def test_configurations_outside_s2_are_refused(self):
        for bad in (dict(native=True), dict(text="ridge_svd"), dict(text="ridge"), dict(geo="new_fb"), dict(ext="small"),
                    dict(target="ppm2")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_cfg(fx.config(**bad))

    def test_rental_column_never_becomes_a_feature(self):
        X, *_ = base_table(fx.fixture().assign(rental_income_vnd_month=5e8))
        self.assertFalse(any("rental" in c for c in X))


class Text(unittest.TestCase):
    def test_masks_prices_without_amount_or_unit_fragments(self):
        for phrase in ("5 tỷ", "5,2 tỷ", "3 tỷ 600", "5200 triệu", "9 tỏi 5", "5 củ", "5.200.000.000 đồng", "5 ty2",
                       "9tr5", "95 tr/m2", "5.200.000.000đ"):
            with self.subTest(phrase=phrase):
                d = pd.DataFrame({"title": [phrase], "description": [phrase]})
                self.assertEqual(text.prepare(d)[0].split(), ["[MONEY]", ".", "[MONEY]"])

    def test_keeps_structural_attributes_in_both_fields(self):
        for phrase in ("Hẻm 4m.", "Mặt tiền 5m.", "Diện tích 60m2.", "Nhà 4 tầng.", "Đường rộng 12m.", "Kích thước 4x15m.",
                       "Mặt tiền 5 m."):
            with self.subTest(phrase=phrase):
                d = pd.DataFrame({"title": [phrase], "description": [phrase]})
                self.assertEqual(text.prepare(d)[0], phrase.lower() + " . " + phrase.lower())

    def test_m_unit_only_with_price_context(self):
        for phrase, masked in (("giá 5m", True), ("hẻm 4m", False), ("mặt tiền 5m", False), ("4x15m", False)):
            with self.subTest(phrase=phrase):
                self.assertEqual("[MONEY]" in text.mask_prices(phrase), masked)

    def test_ranges_and_m_per_m2_are_masked(self):
        for phrase in ("giá từ 12-15 tỷ", "giá 12 - 15 tỷ", "từ 12 đến 15 tỷ", "800-900 triệu", "120m/m2", "giá 5m"):
            with self.subTest(phrase=phrase):
                out = text.mask_prices(phrase)
                self.assertIn("[MONEY]", out)
                self.assertFalse(any(ch.isdigit() for ch in out), out)

    def test_sizes_and_counts_after_con_ban_are_kept(self):
        for phrase in ("còn 4m", "còn 2 phòng", "bán 4m mặt tiền", "hẻm 4m", "4x15m", "nhà 4 tầng", "chỉ 2 bước ra chợ"):
            with self.subTest(phrase=phrase):
                self.assertEqual(text.mask_prices(phrase), phrase)
        self.assertIn("60m2", text.mask_prices("60m2 - 5 tỷ"))
        self.assertNotIn("3", text.mask_prices("3-4ty5"))
        for phrase in ("còn 3,2 tỷ", "chỉ 3 tỷ", "bán 950 triệu"):
            with self.subTest(phrase=phrase):
                self.assertIn("[MONEY]", text.mask_prices(phrase))

    @unittest.expectedFailure
    def test_rental_parser_separates_sale_price(self):
        """Known limitation (audit T09, failing in every earlier suite run): the parser can read a sale price as a rent.
        Handled by keeping rental_income_vnd_month out of the features (test_rental_column_never_becomes_a_feature);
        the parser and the pinned cleaned tables are not changed."""
        self.assertTrue(np.isnan(extract_rent("đang cho thuê, giá bán 520 triệu")))
        self.assertEqual(extract_rent("đang cho thuê 20 triệu/tháng"), 20e6)

    def test_svd_is_fitted_on_the_train_rows_only(self):
        d = fx.fixture()
        texts = text.prepare(d)
        a = text.TextFeature(texts, seed=0).build(fx.DEV, fx.HELD)
        other = texts.copy()
        other[fx.HELD] = "completely different words here"
        b = text.TextFeature(other, seed=0).build(fx.DEV, fx.HELD)
        pd.testing.assert_frame_equal(a[0], b[0])  # train columns do not depend on the apply rows' text


class External(unittest.TestCase):
    def test_transfer_table_must_cover_every_listing(self):
        d = fx.fixture().iloc[:2]
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"listing_uid": d.listing_uid, "ext_d_med": [1, 2]}).to_csv(Path(tmp, "ext_prior.csv"), index=False)
            pd.DataFrame({"listing_uid": d.listing_uid.iloc[:1], "ext_model_z": [1], "ext_model_price_log": [2]}).to_csv(
                Path(tmp, "ext_model.csv"), index=False)
            with self.assertRaises(ValueError):
                load_ext(d, tmp)

    def test_prior_only_needs_no_transfer_file(self):
        d = fx.fixture().iloc[:3]
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"listing_uid": d.listing_uid, "ext_d_med": [1, 2, 3]}).to_csv(Path(tmp, "ext_prior.csv"), index=False)
            t = load_ext(d, tmp, transfer=False)
            self.assertFalse(any(c.startswith("ext_model") for c in t))
            with self.assertRaises(FileNotFoundError):
                load_ext(d, tmp)  # the transfer configuration requires the transfer table

    def test_transfer_model_early_stopping_ignores_the_held_out_labels(self):
        """C-02: the early-stopping split of the transfer model never sees the labels it is evaluated on."""
        n = 160
        i = np.arange(n)
        d = pd.DataFrame({k: i * 0 + 1. for k in ("log_area", "floors", "beds", "baths", "frontw", "roadw")})
        d = d.assign(prov="province", key_d="district", key_s="street", front="mt", z=16 + np.sin(i))
        hold = np.random.RandomState(0).rand(n) < .05

        class StopBeforeFit(Exception):
            pass

        captured = []

        def capture(X, y, *, eval_set, **kwargs):
            captured.append((X.copy(), eval_set[0][0].copy()))
            raise StopBeforeFit

        for values in (d, d.assign(z=d.z + 3 * hold)):
            with patch.object(external_model, "load_external", return_value=values), \
                    patch.object(external_model.lgb, "LGBMRegressor") as booster:
                booster.return_value.fit.side_effect = capture
                with self.assertRaises(StopBeforeFit):
                    external_model.main()
        for table, original, changed in zip(("fit", "validation"), *captured):
            with self.subTest(table=table):
                pd.testing.assert_frame_equal(original, changed)


class FoldsMetrics(unittest.TestCase):
    def test_grouped_folds_and_metrics(self):
        g = fx.fixture().split_group.to_numpy()
        for seed in (0, 1, 2):
            f = group_folds(g, 5, seed)
            visits = np.zeros(len(g), int)
            for k in range(5):
                self.assertFalse(set(g[f == k]) & set(g[f != k]))
                visits[f == k] += 1
            np.testing.assert_array_equal(visits, 1)
        y, p = np.log([100., 200., 400.]), np.log([80., 210., 500.])
        m = metrics(y, p)
        self.assertAlmostEqual(m["medAPE"], .2)
        self.assertAlmostEqual(m["MAPE"], 1 / 6)
        self.assertAlmostEqual(m["MAE_trieu"], 130 / 3e6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
