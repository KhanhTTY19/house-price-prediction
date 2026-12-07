HOUSE PRICE PREDICTION FROM ONLINE REAL ESTATE LISTINGS
IT4142E Introduction to Data Science - Group 3 - semester 20261

Branch model-round3: data version 2 (26282 listings, December 2026) and round 3 of the modelling, which redid every
modelling step on that data. Final model: CatBoost with target encoding x 5 seeds. Held-out test set (3955 listings,
scored once): median absolute percentage error 12.69%, 68.8% within +-20%, R2 0.898 on log price; 13.03% with only
the fields of the demo form. Results on data version 1 (rounds 1-2, another test set) are in data/processed/qc/v1/.

Report: docs/HousePricePrediction_Group3.docx
Full documentation (English): README.md, docs/decision_log.md (decision log, D95-D108 = round 3), docs/model_results.md

1. SETUP
   Python 3.10. From the project root:
       python -m venv .venv
       source .venv/bin/activate          (Windows: .venv\Scripts\activate)
       pip install -r requirements.txt
   Optional, for the demo only:  pip install streamlit

2. DATA
   data/processed/housing_merged.csv      cleaned and merged table, 26282 listings x 76 columns, with split_group (ready to use)
   data/processed/data_dictionary.csv     meaning, type and missing rate of every column
   data/processed/ext_prior*.csv, ext_model*.csv, data/external/*.csv
                                          look-up tables (external street prices, transfer-model encodings, coordinates)
   data/processed/qc/                     evidence and result tables; qc/v1/ = results on data version 1
   data/raw/                              NOT included: the raw crawl contains sellers' phone numbers.
   Not on Git because of size (rebuilt by the scripts below, or copied from the compute server):
       data/processed/model_final_r3.joblib     fitted estimators of the final model (~230 MB)   <- needed by the demo
       data/processed/predictor_bundle.joblib   fitted transformations for the predictor          <- needed by the demo
       data/processed/ext_model.txt             LightGBM transfer model (~70 MB)                   <- needed by the demo
       data/external/hf/, data/external/osm/    external data sets (~2 GB) and the OpenStreetMap extract
   Licences: tinixai/vietnam-real-estates is CC BY-NC 4.0 (non-commercial, attribution); the QuangHoDev and s1 sets
   declare no licence; OpenStreetMap data is ODbL. Study use only; keep the repository private (README.md, section 8).

3. RUN (from the project root)
   a) Cleaning, integration, quality checks, EDA  -> notebooks/01 ... 05 (01-02 need the raw crawl; 03-05 run as is)
       python src/external/geocode_alonhadat.py                 only new streets, Nominatim 1 request/s
       python src/clean/add_extra_fields.py                     after notebook 03: coordinates and poster-type columns
       python src/clean/house_groups.py                         last cleaning step: split_group (one id per house)
       python src/model_check/extra_fields_check.py             EDA of the new fields
   b) Look-up tables (already in the repository; rebuild only if needed)
       python src/model/tables/external_prices.py              needs data/external/hf (python src/external/download_hf.py)
       python src/model/tables/external_model.py
       python src/model/tables/geocode.py                      Nominatim, 1 request/s, can be stopped early
       python src/model/tables/osm_streets.py                  needs data/external/osm/vietnam-latest.osm.pbf (Geofabrik)
       python src/model/tables/external_coords.py
   c) Modelling on the development set
       python src/model/run_compare.py                         11 models, nested random search, sanity checks
       python src/model/run_post.py                            tail weights, quantile intervals, segments, regions, importance
       python src/model/run_improve.py                         street encodings, text features, ensemble, re-tuning
       python src/model/run_round2.py --steps ref,ext,extm,geo,poster,emb,combo,tune,final --space cat_te_wide --tune-iter 12
                                                               new information sources, combination, tuning, final models
       python src/model/run_diagnostics.py                     train vs validation, learning curve, hyper-parameters, paired tests
       python src/model/run_recheck.py                         tail weights, regions, importance on the final features
   d) Test set (once) and checks
       python src/model/run_holdout.py --final data/processed/qc/model_round2_final.json --tag _r3 --seeds 0 1 2 3 4
       python src/model_check/leak_twins.py                    near-copies of test listings in dev
       python src/model_check/ext_overlap.py                   overlap with the external listings, test subgroups
       python src/model_check/noise_floor.py                   spread of the asking prices of one house (reference)
       python src/model/report.py                              docs/model_results.md and docs/figures/model_*.png
   e) Results walk-through (no retraining): notebooks/06_modeling.ipynb, notebooks/07_evaluation.ipynb
   f) Demo
       python src/model/predictor.py --build                   once: fits the transformations, writes predictor_bundle.joblib
       python src/model/predictor.py --check 3955              must reproduce the stored test predictions (difference 0)
       python src/model/predictor.py --demo-eval               test set under the demo's conditions (form fields only)
       python src/model/predictor.py --demo                    scores three example listings on the command line
       streamlit run app.py                                    web form

   All scripts take --n-jobs and --threads-per-fit; on a 40-core machine use --n-jobs 8 --threads-per-fit 5, on a
   laptop use --n-jobs 1 and expect the full chain to take more than a day. Every script writes its results to
   data/processed/qc/ and its log to data/processed/qc/model_run_*.log.

4. MAIN COMPONENTS OF THE CODE
   src/collect/        crawlers (Nha Tot API, Alonhadat HTML)
   src/clean/          shared cleaning functions, extraction from descriptions, house groups (split_group)
   src/external/       external data sets, old/new address harmonisation, hedonic time index
   src/model/          data split, features, text model, models (dispatcher + models_linear_tree.py + models_boosting.py),
                       metrics, external prices and coordinates (extra.py), run_*.py pipeline scripts, predictor.py,
                       tables/ (look-up table builders)
   src/model_check/    readiness check, coordinate audit, near-copies, external overlap, noise reference
   notebooks/          01-05 cleaning to EDA, 06-07 modelling and evaluation results
   docs/               report, decision log, results report, figures
