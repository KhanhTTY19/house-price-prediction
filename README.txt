HOUSE PRICE PREDICTION FROM ONLINE REAL ESTATE LISTINGS
IT4142E Introduction to Data Science - Group 3 - semester 20261

NOTE: this folder holds the work from data collection to EDA (branch retain-coordinates). The modelling code (src/model, app.py,
notebooks 06-07) and its lookup tables are on the branch model-round2; steps b) to e) below only work after restoring them.

Report: docs/HousePricePrediction_Group3.docx
Full documentation (Vietnamese): README.md, docs/decision_log.md (decision log), docs/model_results.md

1. SETUP
   Python 3.10 (3.8 also works for the notebooks). From the project root:
       python -m venv .venv
       source .venv/bin/activate          (Windows: .venv\Scripts\activate)
       pip install -r requirements.txt
   Optional, for the demo only:  pip install streamlit

2. DATA
   DATA VERSION 2 (December 2026): Nha Tot was re-crawled with coordinates and sliced by district, Alonhadat got 100 more
   house listings. The modelling results (model_results.md, the report, data/processed/model_final_r3.joblib ...) were
   computed on version 1 (23139 x 68). Before re-running src/model/, delete data/processed/qc/model_split.csv
   (it is keyed to the old listing_uid values) so that the held-out test set is drawn again.
   data/processed/housing_merged.csv      cleaned and merged table, 26282 listings x 76 columns (ready to use)
   data/processed/data_dictionary.csv     meaning, type and missing rate of every column
   data/processed/ext_prior*.csv, ext_model*.csv, data/external/*.csv
                                          look-up tables of round 2 (external street prices, coordinates), ready to use
   data/raw/                              NOT included: the raw crawl contains sellers' phone numbers.
                                          Re-crawl with src/collect/ if needed (see README.md, section 7).
   Not on Git because of size (rebuilt by the scripts below, or copied from the compute server):
       data/processed/model_final_r3.joblib     fitted estimators of the final model (~180 MB)   <- needed by the demo
       data/processed/predictor_bundle.joblib   fitted transformations for the predictor          <- needed by the demo
       data/processed/ext_model.txt             LightGBM transfer model (~70 MB)                   <- needed by the demo
       data/external/hf/, data/external/osm/    external data sets (~2 GB) and the OpenStreetMap extract
   The small side files of the transfer model (ext_model_meta.json, ext_model_te_*.csv) and the external price
   tables (ext_prior_*.csv) are on Git.

3. RUN (from the project root)
   a) Cleaning, integration, quality checks, EDA  -> notebooks/01 ... 05 (01-02 need the raw crawl; 03-05 run as is)
      Coordinates and who posted the listing (added in data version 2)
       python src/external/geocode_alonhadat.py                 only new streets, Nominatim 1 request/s
       python src/clean/add_extra_fields.py                     after notebook 03: adds 8 columns to the 3 cleaned tables
       python src/model_check/extra_fields_check.py             EDA of the new fields
   b) Modelling, round 1
       python src/model/run_compare.py                         11 models, nested random search, sanity checks
       python src/model/run_post.py                            tail weights, quantile intervals, segments, regions, importance
       python src/model/run_improve.py                         text features, ensemble, re-tuning
       python src/model/run_improve.py --steps tune,final --space xgb_wide --round r2
       python src/model/run_holdout.py --seeds 0 1 2 3 4       FIRST scoring of the held-out test set
   c) Modelling, round 2 (external prices + coordinates)
       python src/model/tables/external_prices.py              needs data/external/hf (python src/external/download_hf.py)
       python src/model/tables/external_model.py
       python src/model/tables/geocode.py                      Nominatim, 1 request/s, can be stopped early
       python src/model/tables/osm_streets.py                  needs data/external/osm/vietnam-latest.osm.pbf (Geofabrik)
       python src/model/tables/external_coords.py
       python src/model/run_round2.py
       python src/model/run_holdout.py --final data/processed/qc/model_round2_final.json --tag _r3 --seeds 0 1 2 3 4
       python src/model/run_diagnostics.py                     train vs validation, learning curve, hyper-parameters, paired tests
       python src/model/report.py                              docs/model_results.md and docs/figures/model_*.png
      The look-up tables produced by the tables/ scripts are already in the repository, so run_round2.py can be run directly.
   d) Results walk-through (no retraining): notebooks/06_modeling.ipynb, notebooks/07_evaluation.ipynb
   e) Demo
       python src/model/predictor.py --build                   once: fits the transformations, writes predictor_bundle.joblib
       python src/model/predictor.py --demo                    scores three example listings on the command line
       python src/model/predictor.py --check 300               reproduces 300 stored test predictions (mean |log diff| 0.015)
       streamlit run app.py                                    web form

   All scripts take --n-jobs and --threads-per-fit. The defaults (5 x 4) suit a 40-core machine; on a laptop use
   --n-jobs 1 and expect the full chain to take about a day. Every script writes its results to data/processed/qc/
   and its log to data/processed/qc/model_run_*.log.

4. MAIN COMPONENTS OF THE CODE
   src/collect/        crawlers (Nha Tot API, Alonhadat HTML)
   src/clean/          shared cleaning functions and extraction from descriptions
   src/external/       external data sets, old/new address harmonisation, hedonic time index
   src/model/          data split, features, text model, models (dispatcher + models_linear_tree.py + models_boosting.py),
                       metrics, round-2 features, drift adjustment, run_*.py pipeline scripts, predictor.py,
                       tables/ (look-up table builders)
   notebooks/          01-05 cleaning to EDA, 06-07 modelling and evaluation results
   docs/               report, decision log, results report, figures
