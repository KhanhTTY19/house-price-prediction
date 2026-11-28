"""Download HF parquet shards one at a time, keep only needed columns, delete the raw shard."""
import json, urllib.request, urllib.parse, os, sys, time
import pyarrow.parquet as pq, pyarrow as pa
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data", "external", "hf")
TMP = os.path.join(OUT, "_tmp"); os.makedirs(TMP, exist_ok=True)
COLS = {
    "tinixai/vietnam-real-estates": ["name", "description", "property_type_name", "province_name", "district_name",
        "ward_name", "street_name", "project_name", "price", "area", "floor_count", "frontage_width", "house_depth",
        "road_width", "bedroom_count", "bathroom_count", "house_direction", "balcony_direction", "published_at"],
    "MikeGreen2710/s1": None,  # keep all (800k rows, mostly text)
    "QuangHoDev/removed_outliers_data": None,  # HCM, with lat/lng (geocoding experiment)
    "QuangHoDev/go-vap-data": None,
}
for ds, cols in COLS.items():
    q = urllib.parse.quote(ds, safe="")
    for attempt in range(8):
        try:
            files = json.loads(urllib.request.urlopen(f"https://datasets-server.huggingface.co/parquet?dataset={q}", timeout=60).read())["parquet_files"]; break
        except Exception as e:
            print("retry list", attempt, repr(e)[:80], flush=True); time.sleep(15)
    tag = ds.split("/")[1]
    for i, f in enumerate(files):
        dst = os.path.join(OUT, f"{tag}_{i:02d}.parquet")
        if os.path.exists(dst): print("skip", dst); continue
        raw = os.path.join(TMP, f["filename"])
        t0 = time.time()
        for attempt in range(8):
            try:
                urllib.request.urlretrieve(f["url"], raw); break
            except Exception as e:
                print("retry", attempt, repr(e)[:80], flush=True); time.sleep(15)
        else:
            raise SystemExit("giving up on " + raw)
        t = pq.read_table(raw, columns=cols)
        if tag == "vietnam-real-estates":
            # drop long free text we do not need for time analysis to save disk; keep name (title)
            t = t.drop(["description"])
            import pyarrow.compute as pc
            keep = pc.is_in(t["property_type_name"], value_set=pa.array(["Nhà", "Biệt thự/Nhà liền kề", "Shophouse"]))
            t = t.filter(keep)
        pq.write_table(t, dst, compression="zstd")
        os.remove(raw)
        print(ds, i, t.num_rows, f"{time.time()-t0:.0f}s", flush=True)
print("DONE")
