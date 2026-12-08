HOUSE PRICE PREDICTION FROM ONLINE REAL ESTATE LISTINGS
IT4142E Introduction to Data Science - Group 3 - semester 20261

Final pipeline S2, data version 2 (26282 listings, December 2026): CatBoost with target encoding x 5 seeds on 111
features (structured fields, description flags, location target encoding, TF-IDF/SVD text, coordinates built from the
address, external price prior and transfer model). Development set (22327 listings, grouped 5-fold x 3 seeds): median
absolute percentage error 13.91%. Held-out test set (3955 listings, scored once on 08/12/2026): 13.49% (within 20%:
67.2%, R2 0.895 on log price); with the demo form's fields only: 13.86%.

Full documentation (English): README.md; decisions of the final pipeline: docs/final_pipeline.md;
results: docs/model_results.md; stored dev runs: data/processed/qc/s2/README.md

1. SETUP
   Python 3.10. From the project root:
       python -m venv .venv
       source .venv/bin/activate          (Windows: .venv\Scripts\activate)
       pip install -r requirements.txt

2. DATA
   data/processed/housing_merged.csv      cleaned and merged table, 26282 listings x 77 columns, with split_group
   data/processed/data_dictionary.csv     meaning, type and missing rate of every column
   data/processed/qc/model_split.csv      the dev / test split (15% of the house groups, seed 2025)
   data/processed/ext_prior*.csv, ext_model*.csv, ext_model_meta.json, data/external/*.csv
                                          look-up tables (external price prior, transfer model, coordinates)
   data/processed/qc/s2/                  stored dev runs of S2 (manifests, results, out-of-fold predictions)
   data/raw/                              NOT included: the raw crawl contains sellers' phone numbers.
   data/processed/ext_model.txt.gz        the accepted LightGBM transfer model (gzip; the predictor reads it directly);
                                          checksums: data/processed/ext_model_artifacts.sha256
                                          check: python src/model/predictor.py --verify-artifacts
   Not on Git because of size:
       data/processed/model_final_s2.joblib     the 5 fitted models + their serving state (run_holdout.py) <- demo
                                                in the repository as two parts; restore with
                                                cat data/processed/model_final_s2.joblib.part0* > data/processed/model_final_s2.joblib
                                                (cd data/processed && sha256sum -c model_final_s2.sha256)
       data/external/hf/, data/external/osm/    external data sets and the OpenStreetMap extract
   Notebooks 01, 02, 04 (cell 1) and 05 (cell 40) read data/raw/ (not included); their saved outputs and the tables
   in data/processed/qc/ are the record.
   Licences: tinixai/vietnam-real-estates is CC BY-NC 4.0 (non-commercial, attribution); the QuangHoDev sets declare
   no licence; OpenStreetMap data is ODbL. Study use only; keep the repository private (README.md, section 8).

3. RUN (from the project root; on a 40-core machine add --n-jobs 8 --threads-per-fit 5)
   a) Cleaning, integration, quality checks, EDA  -> notebooks/01 ... 05 (01-02 need the raw crawl)
       python src/clean/add_extra_fields.py                     after notebook 03: coordinates and poster-type columns
       python src/clean/house_groups.py                         last cleaning step: split_group (one id per house)
   b) Look-up tables (already in the repository; rebuild only if needed)
       python src/external/download_hf.py
       python src/model/tables/external_prices.py
       (python src/model/tables/external_model.py: do not run; the accepted booster is ext_model.txt.gz)
       python src/model/tables/geocode.py                      Nominatim, 1 request/s
       python src/model/tables/osm_streets.py                  needs data/external/osm/vietnam-latest.osm.pbf
       python src/model/tables/external_coords.py
   c) Development runs (dev set only; each run writes a new directory)
       python src/model/run_ablation.py --out data/processed/qc/s2/NEW --configs A,B,B_own,S4,S2
       python src/model/run_tune.py --mode fit|select|choose ...
       python src/model/run_diag_s2.py --mode fit|analyze ...
   d) Final training and the one test evaluation
       python src/model/run_holdout.py                         -> data/processed/qc/s2/final_test/
       python src/model_check/ext_overlap.py
       python src/model_check/leak_twins.py
       python src/model_check/noise_floor.py
   e) Results walk-through (no retraining): notebooks/06_modeling.ipynb (dev), notebooks/07_evaluation.ipynb (test)
   f) Demo
       python src/model/predictor.py --check 200               after d): must reproduce run_holdout's test predictions
       python src/model/predictor.py --demo-eval               test set with the demo form's fields only
       streamlit run app.py                                    web form
   g) Tests
       python -m unittest discover -s tests

4. MAIN COMPONENTS OF THE CODE
   config/s2.json      configuration of the final pipeline (features, parameters, seeds, with their sources)
   src/collect/        crawlers (Nha Tot API, Alonhadat HTML)
   src/clean/          cleaning functions, extraction from descriptions, house groups (split_group)
   src/external/       old/new address key, external data download, Alonhadat geocoding
   src/model/          split and folds, features, text model, external tables and coordinates (extra.py), models,
                       metrics, run_ablation / run_tune / run_diag_s2 (dev), run_holdout (final + test), predictor.py
   src/model_check/    field EDA, coordinate audit, spatial residuals, near-copies, external overlap, noise
   notebooks/          01-05 cleaning to EDA, 06 dev results, 07 test evaluation
   tests/              tests on synthetic data
   docs/               report, final-pipeline decisions, results, cleaning report, external data note, figures
