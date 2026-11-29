"""Lookup tables built once from outside sources (external listings, OpenStreetMap). The pipeline scripts in
src/model only read their CSV outputs.

    external_prices.py   price priors per street / district from the tinixai listings  -> data/processed/ext_prior.csv
    external_model.py    LightGBM trained on the tinixai listings, applied to ours      -> data/processed/ext_model.csv
    geocode.py           Nominatim street / ward centroids (1 request per second)      -> data/external/geocode_*.csv
    osm_streets.py       street centroids from the OpenStreetMap Vietnam extract        -> data/external/osm_streets.csv
    external_coords.py   HCM street centroids and listing coordinates (QuangHoDev)      -> data/external/*_coords*.csv
"""
