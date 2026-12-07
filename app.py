"""Demo: estimate the asking price of a house listing with the final model.

    streamlit run app.py

Needs data/processed/predictor_bundle.joblib and data/processed/model_final_r3.joblib (see README, section 7).
"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.model.predictor import Predictor  # noqa: E402

st.set_page_config(page_title="House asking-price estimator", layout="wide")


@st.cache_resource(show_spinner="Loading the model (once)…")
def load_predictor():
    return Predictor.load()


@st.cache_data
def address_tables():
    df = pd.read_csv(os.path.join("data", "processed", "housing_merged.csv"), usecols=["province", "district_old", "ward", "street"], low_memory=False)
    return df.dropna(subset=["province", "district_old"])


P = load_predictor()
addr = address_tables()

# ?demo=1 pre-fills the form with an example listing and runs it (used for the screenshot in the report)
DEMO = st.query_params.get("demo") == "1"
EX = dict(province="Hồ Chí Minh", district="Quận Gò Vấp", ward="Phường An Hội Đông", street="Thống Nhất", area=60.0, floors=3, width=4.0, beds=3, baths=3,
          legal="Sổ hồng/ Sổ đỏ", title="Bán nhà hẻm xe hơi Thống Nhất, 4x15, 3 tầng, sổ hồng riêng",
          desc="Nhà 1 trệt 2 lầu, hẻm 6m xe hơi vào tận nhà, gần chợ và trường học, nội thất đầy đủ.")

st.title("House asking-price estimator from listing information")
st.caption("Final model: CatBoost with target encoding, averaged over 5 seeds; inputs are the location encodings, text features, "
           "external street prices and coordinates built from the address. Median error on the held-out test set 12.7% "
           "(13.0% when only the fields of this form are known). The output is an **asking price** at the level of the "
           "listings collected in 10-12/2026, not a transaction price.")

left, right = st.columns([1, 1.25])
with left:
    st.subheader("Listing")
    provinces = sorted(addr.province.unique())
    province = st.selectbox("Province / city", provinces, index=provinces.index(EX["province"]) if EX["province"] in provinces else 0)
    districts = sorted(addr[addr.province == province].district_old.unique())
    district = st.selectbox("District (old name, before 07/2025)", districts, index=districts.index(EX["district"]) if DEMO and EX["district"] in districts else 0)
    wards = sorted(addr[(addr.province == province) & (addr.district_old == district)].ward.dropna().unique())
    ward = st.selectbox("Ward (new name)", wards, index=wards.index(EX["ward"]) if DEMO and EX["ward"] in wards else 0) if wards else st.text_input("Ward (new name)")
    streets = sorted(addr[(addr.province == province) & (addr.district_old == district) & (addr.ward == ward)].street.dropna().unique())
    street_choice = st.selectbox("Street", ["(type below)"] + streets)
    street = st.text_input("Street name (no house number)", value=(EX["street"] if DEMO else "") if street_choice == "(type below)" else street_choice)
    ptype = st.selectbox("Property type", ["Nhà ngõ, hẻm", "Nhà mặt phố, mặt tiền", "Biệt thự, nhà liền kề"],
                         format_func=lambda v: {"Nhà ngõ, hẻm": "Alley house (Nhà ngõ, hẻm)", "Nhà mặt phố, mặt tiền": "Street-front house (Nhà mặt phố, mặt tiền)",
                                                "Biệt thự, nhà liền kề": "Villa / townhouse (Biệt thự, nhà liền kề)"}[v])
    c1, c2, c3 = st.columns(3)
    area = c1.number_input("Land area (m²)", 10.0, 5000.0, EX["area"], step=1.0)
    floors = c2.number_input("Floors", 1, 20, EX["floors"])
    width = c3.number_input("Frontage (m), 0 = unknown", 0.0, 60.0, EX["width"] if DEMO else 0.0, step=0.1)
    c4, c5, c6 = st.columns(3)
    beds = c4.number_input("Bedrooms, 0 = unknown", 0, 20, EX["beds"] if DEMO else 0)
    baths = c5.number_input("Toilets, 0 = unknown", 0, 12, EX["baths"] if DEMO else 0)
    road = c6.number_input("Road width in front (m), 0 = unknown", 0.0, 60.0, 0.0, step=0.5)
    legal = st.selectbox("Legal status", ["(unknown)", "Sổ hồng/ Sổ đỏ", "Đang chờ sổ", "Giấy tờ hợp lệ", "Sổ chung / công chứng vi bằng", "Giấy tờ viết tay", "Không có sổ"], index=1 if DEMO else 0)
    title = st.text_input("Listing title (Vietnamese, as on the site)", EX["title"] if DEMO else "")
    desc = st.text_area("Description (the model reads it for car-accessible alley, corner plot, elevator, near a market, …)", EX["desc"] if DEMO else "", height=120)
    go =st.button("Estimate", type="primary") or DEMO

with right:
    st.subheader("Result")
    if go:
        row = dict(province=province, district_old=district, ward=ward or None, street=street or None, property_type=ptype,
                   land_area_m2=area, num_floors=floors, width_m=width or None, num_bedrooms=beds or None, num_toilets=baths or None,
                   road_width_m=road or None, legal_status=None if legal == "(unknown)" else legal, title=title, description=desc)
        with st.spinner("Scoring…"):
            out = P.predict(pd.DataFrame([row]))
        o = out.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Predicted asking price", f"{o.pred_price_vnd/1e9:.2f} bn VND")
        b.metric("80% interval", f"{o.lo80_vnd/1e9:.2f} – {o.hi80_vnd/1e9:.2f} bn")
        c.metric("Segment", o.segment)
        level = "street" if o.geo_level <= 1 else ("ward" if o.geo_level == 2 else "coarse")
        st.write(f"≈ **{o.pred_ppm2_vnd/1e6:.0f} M VND/m²** · coordinate at {level} level · "
                 f"{0 if pd.isna(o.ext_street_n) else int(o.ext_street_n)} external listings on the same street")
        st.caption("The 80% interval is conformally calibrated on the development set; it is wide (about 90% of the predicted price "
                   "on a typical listing) and covers less than 80% for very cheap and very expensive houses, where the model also "
                   "shrinks towards the middle (cheapest tenth about +15%, most expensive tenth about −11% on the test set).")
        st.markdown("**Similar listings in the data (same district and property type, nearest by distance, then by area)**")
        sim = o.similar
        if len(sim):
            sim = sim.assign(price_bn=(sim.price_vnd / 1e9).round(2), km=sim.km.round(2)).drop(columns=["price_vnd"])
            st.dataframe(sim[["source", "ward", "street", "land_area_m2", "num_floors", "price_bn", "km", "title"]], use_container_width=True, hide_index=True)
        else:
            st.info("No similar listing in this district.")
    else:
        st.info("Fill in the form and press **Estimate**. Province, district, ward, street, property type, land area, floors and the description are enough.")
