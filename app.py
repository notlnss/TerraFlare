import io
import json
import math
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
import xgboost as xgb
from scipy.sparse import csr_matrix
from scipy.spatial import ConvexHull, cKDTree
from streamlit_folium import st_folium

try:
    import ee
    EE_AVAILABLE = True
except ImportError:
    EE_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA TAMPILAN
# ==============================================================================
st.set_page_config(
    page_title="TerraFlare — Karhutla Heatmap & Early Warning",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_COLORS = {
    "Aman": "#86efac",
    "Waspada": "#eab308",
    "Tinggi": "#f97316",
    "Kritis": "#d90429",
}

STATUS_AMAN = "Aman"
STATUS_WASPADA = "Waspada"
STATUS_TINGGI = "Tinggi"
STATUS_KRITIS = "Kritis"

MAP_MODE_KEC = "Zona Kecamatan (Poligon Wilayah)"
MAP_MODE_KAB = "Zona Kabupaten/Kota (Poligon Wilayah)"
MAP_MODE_CLUSTER = "Zona Klaster Siaga (Poligon Area Risiko)"
MAP_MODE_GRID = "Titik Sel Grid (Detail 5,5 km)"
PREVIEW_MAP_CENTER = [-0.4, 112.5]
PREVIEW_MAP_ZOOM = 5

PROVINSI_GAUL = {
    "Riau": "Riau",
    "Jambi": "Jambi",
    "Sumatera Selatan": "Sumatera Selatan",
    "Kalimantan Barat": "Kalimantan Barat",
    "Kalimantan Tengah": "Kalimantan Tengah",
}

FITUR_V11_BARU = {
    "vpd_lag0", "vpd_4w", "tmax_lag0", "wind_lag0",
    "soil_moist_lag0", "soil_moist_delta4w",
    "ndmi_lag0", "ndmi_delta4w",
    "peat_x_vpd", "peat_x_dry_soil", "shrub_x_vpd", "rain_ratio_1w_13w",
}

FITUR_V12A_BARU = {
    "consec_active_weeks", "cnt_trend_1w", "cnt_ratio_1w_4w",
    "fuel_remaining_proxy", "nb_minus_self_lag0", "nb_growth_1w", "vpd_delta4w",
}

FITUR_V12B_BARU = {
    "upwind_fire_lag0", "upwind_fire_x_wind", "downwind_clear_flag",
}


def risk_status(prob_pct=None, is_alarm=None):
    if prob_pct is not None:
        prob_pct = float(prob_pct)
        if prob_pct >= 50.0:
            return STATUS_KRITIS
        if prob_pct >= 40.0:
            return STATUS_TINGGI
        if prob_pct >= 30.0:
            return STATUS_WASPADA
    if is_alarm:
        return STATUS_WASPADA
    return STATUS_AMAN


def _column_config(df):
    labels = {
        "kecamatan": "Kecamatan",
        "Kabupaten/Kota": "Kabupaten/Kota",
        "kabupaten": "Kabupaten/Kota",
        "peringkat": "Peringkat",
        "Status": "Status",
        "status": "Status",
        "Prob Maks (%)": "Probabilitas (%)",
        "prob_pct": "Probabilitas (%)",
        "prob_risiko": "Probabilitas",
        "tier_risiko": "Tier",
        "Kec Siaga": "Kecamatan siaga",
        "Kab/Kota Siaga": "Kabupaten/Kota siaga",
        "Sel Alarm": "Sel peringatan",
        "GT Deteksi": "Deteksi aktual",
        "gt_cnt": "Deteksi aktual",
        "zona_siaga": "Zona siaga",
    }
    config = {}
    for col in df.columns:
        label = labels.get(str(col), str(col).replace("_", " ").title())
        if any(x in str(col).lower() for x in ("prob", "precision", "recall", "f1", "pct", "maks")):
            config[col] = st.column_config.NumberColumn(label, format="%.1f")
        else:
            config[col] = st.column_config.TextColumn(label)
    return config


def _style_status_dataframe(df):
    col = "Status" if "Status" in df.columns else ("status" if "status" in df.columns else None)
    if col is None:
        return df
    styler = df.style

    def mapper(v):
        if v not in RISK_COLORS:
            return "color: var(--text-color);"
        hex_color = RISK_COLORS[v].lstrip("#")
        red, green, blue = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        return (
            f"background-color: rgba({red}, {green}, {blue}, 0.22); "
            "color: var(--text-color); font-weight: 600;"
        )

    if hasattr(styler, "map"):
        styler = styler.map(mapper, subset=[col])
    else:
        styler = styler.applymap(mapper, subset=[col])
    return styler


def risk_legend_html():
    items = [
        (STATUS_AMAN, RISK_COLORS[STATUS_AMAN]),
        (STATUS_WASPADA, RISK_COLORS[STATUS_WASPADA]),
        (STATUS_TINGGI, RISK_COLORS[STATUS_TINGGI]),
        (STATUS_KRITIS, RISK_COLORS[STATUS_KRITIS]),
    ]
    swatches = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:18px">'
        f'<span style="display:inline-block;width:12px;height:12px;background:{color};'
        f'border:1px solid color-mix(in srgb, var(--text-color) 55%, transparent);margin-right:6px"></span>{label}</span>'
        for label, color in items
    )
    return swatches


# ==============================================================================
# 1. LOADER MODEL & ARSIP LOKAL (data/)
# ==============================================================================
def _detect_default_artifact_dir() -> str:
    for cand in [
        "artifacts_v13_1",
        "artifacts_v13_1_kecamatan",
        "artifacts_v13",
        "artifacts_v13_kecamatan",
        "artifacts_v12d",
        "artifacts_v12d_3x3_14d",
        "artifacts_v12c",
        "artifacts_v12c_3x3",
        "artifacts_v12b",
        "artifacts_v12a",
        "artifacts_v11_1",
        "artifacts_v11",
        "artifacts_v10_6",
    ]:
        p = Path(cand)
        if p.exists() and any(p.glob("metadata*.json")):
            return cand
    return "artifacts_v13_1"


def _display_brand_name(name: str) -> str:
    if not name:
        return "TerraFlare"
    return str(name).replace("FIRLENS", "TerraFlare").replace("firlens", "terraflare")


@st.cache_resource
def load_model_from_dir(artifact_dir: str):
    base = Path(artifact_dir)
    if not base.exists():
        return None, None, {}

    def _load_extras(base_dir: Path) -> dict:
        ex = {}
        extra_candidates = {
            "feat_imp": [
                "feature_importance_v13_1.csv",
                "feature_importance_v13_kec.csv",
                "feature_importance_v12d_3x3_14d.csv",
                "feature_importance_v12c_3x3.csv",
                "feature_importance_v12b.csv",
                "feature_importance_v12a.csv",
                "feature_importance_v11_1.csv",
                "feature_importance_v11.csv",
                "feature_importance_v10_6.csv",
            ],
            "val_temp": [
                "benchmark_ablation_v13_1.csv",
                "benchmark_v13_kecamatan.csv",
                "benchmark_v12c_vs_v12d_3x3_14d.csv",
                "benchmark_v12b_vs_v12c_3x3.csv",
                "benchmark_v11_1d_v12a_v12b.csv",
                "benchmark_v11_1d_vs_v12a.csv",
                "validasi_temporal_v11_1.csv",
                "validasi_temporal_v11.csv",
                "validasi_temporal_v10_6.csv",
            ],
            "val_lopo": ["validasi_lopo_v11_1.csv", "validasi_lopo_v11.csv"],
            "val_spat": ["validasi_spasial_v10_6.csv"],
            "ablation": ["ablation_v11_1.csv"],
            "sig_fire": ["benchmark_significant_fire_v13_1.csv"],
            "sim_fa": [
                "simulasi_fa_v13_1_champion.csv",
                "simulasi_fa_v13_kec_14d.csv",
                "simulasi_fa_v12d_3x3_14d.csv",
                "simulasi_fa_v12c_3x3.csv",
                "simulasi_fa_v12a_vs_v12b.csv",
                "simulasi_fa_v11_1d_vs_v12a.csv",
                "simulasi_false_alarm_2025_v11_1.csv",
            ],
        }
        for key, fnames in extra_candidates.items():
            for fname in fnames:
                p = base_dir / fname
                if p.exists():
                    ex[key] = pd.read_csv(p)
                    break
        for clim_name in ("climatology_kec_v13_1.parquet", "climatology_kec.parquet"):
            cp = base_dir / clim_name
            if cp.exists():
                try:
                    ex["climatology"] = pd.read_parquet(cp)
                except Exception:
                    pass
                break
        return ex

    meta_v13_1_path = base / "metadata_v13_1_kec.json"
    if meta_v13_1_path.exists():
        with open(meta_v13_1_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        n_folds = int(meta.get("n_folds", 5))
        ens = {
            "kind": "v13_1_ensemble",
            "xgb_cls": [],
            "xgb_reg": [],
            "lgb_cls": [],
            "lgb_reg": [],
            "cat_cls": [],
            "missing_libs": [],
        }
        for fi in range(n_folds):
            p_xc = base / f"xgb_cls_fold{fi}.json"
            if p_xc.exists():
                m = xgb.XGBClassifier()
                m.load_model(str(p_xc))
                ens["xgb_cls"].append(m)
            p_xr = base / f"xgb_reg_fold{fi}.json"
            if p_xr.exists():
                m = xgb.XGBRegressor()
                m.load_model(str(p_xr))
                ens["xgb_reg"].append(m)
            p_lc = base / f"lgb_cls_fold{fi}.txt"
            if p_lc.exists():
                if LGB_AVAILABLE:
                    ens["lgb_cls"].append(lgb.Booster(model_file=str(p_lc)))
                elif "lightgbm" not in ens["missing_libs"]:
                    ens["missing_libs"].append("lightgbm")
            p_lr = base / f"lgb_reg_fold{fi}.txt"
            if p_lr.exists():
                if LGB_AVAILABLE:
                    ens["lgb_reg"].append(lgb.Booster(model_file=str(p_lr)))
                elif "lightgbm" not in ens["missing_libs"]:
                    ens["missing_libs"].append("lightgbm")
            p_cc = base / f"cat_cls_fold{fi}.cbm"
            if p_cc.exists():
                if CATBOOST_AVAILABLE:
                    mc = CatBoostClassifier()
                    mc.load_model(str(p_cc))
                    ens["cat_cls"].append(mc)
                elif "catboost" not in ens["missing_libs"]:
                    ens["missing_libs"].append("catboost")

        if any(len(ens[k]) > 0 for k in ("xgb_cls", "lgb_cls", "cat_cls")):
            return ens, meta, _load_extras(base)

    candidate_pairs = [
        ("xgb_kec_v13_14d_multiprov.json", "metadata_v13_kec_14d.json"),
        ("xgb_kec_v13_7d_multiprov.json", "metadata_v13_kec_14d.json"),
        ("xgb_hotspot_v12d_3x3_14d_multiprov.json", "metadata_v12d_3x3_14d.json"),
        ("xgb_hotspot_v12c_3x3_multiprov.json", "metadata_v12c_3x3.json"),
        ("xgb_hotspot_v12b_multiprov.json", "metadata_v12b.json"),
        ("xgb_hotspot_v12a_multiprov.json", "metadata_v12a.json"),
        ("xgb_hotspot_v11_1_multiprov.json", "metadata_v11_1.json"),
        ("xgb_hotspot_v11_multiprov.json", "metadata_v11.json"),
        ("xgb_hotspot_v10_6_agnostic.json", "metadata_v10_6.json"),
    ]
    model_path, meta_path = None, None
    for m_name, meta_name in candidate_pairs:
        mp, mtp = base / m_name, base / meta_name
        if mp.exists() and mtp.exists():
            model_path, meta_path = mp, mtp
            break

    if model_path is None:
        m_files = sorted(base.glob("xgb_*.json"))
        mt_files = sorted(base.glob("metadata*.json"))
        if m_files and mt_files:
            model_path, meta_path = m_files[0], mt_files[0]

    if model_path is None or meta_path is None:
        return None, None, {}

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mdl = xgb.XGBClassifier()
    mdl.load_model(str(model_path))

    return mdl, meta, _load_extras(base)


def apply_calibrator(raw_prob: np.ndarray, cal_dict: dict) -> np.ndarray:
    eps = 1e-6
    p = np.clip(np.asarray(raw_prob, dtype=np.float64), eps, 1.0 - eps)
    if not cal_dict:
        return p.astype(np.float32)
    method = str(cal_dict.get("method", "raw")).lower()
    if method == "beta":
        z = float(cal_dict["a"]) * np.log(p) - float(cal_dict["b"]) * np.log(1.0 - p) + float(cal_dict["c"])
        return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)
    if method == "platt":
        logit = np.log(p / (1.0 - p))
        z = float(cal_dict["coef"]) * logit + float(cal_dict["intercept"])
        return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)
    if method == "isotonic" and "x_knots" in cal_dict and "y_knots" in cal_dict:
        return np.interp(p, cal_dict["x_knots"], cal_dict["y_knots"]).astype(np.float32)
    return p.astype(np.float32)


def model_is_kecamatan_native(meta: dict) -> bool:
    if not meta:
        return False
    td = str(meta.get("target_definition", "")).lower()
    ver = str(meta.get("version", "")).lower()
    name = str(meta.get("model_name", "")).lower()
    return ("kecamatan" in td) or ("kec" in ver) or ("kecamatan" in name)


def model_requires_v11_weather(meta: dict) -> bool:
    if not meta:
        return False
    if model_is_kecamatan_native(meta):
        return True
    feats = set(meta.get("features", []))
    return len(feats & FITUR_V11_BARU) > 0


def model_requires_v12b_wind(meta: dict) -> bool:
    if not meta:
        return False
    if model_is_kecamatan_native(meta):
        return True
    feats = set(meta.get("features", []))
    return len(feats & FITUR_V12B_BARU) > 0


def model_is_target_3x3(meta: dict) -> bool:
    if not meta:
        return False
    td = str(meta.get("target_definition", "")).lower()
    ver = str(meta.get("version", "")).lower()
    name = str(meta.get("model_name", "")).lower()
    return ("3x3" in td) or ("3x3" in ver) or ("3x3" in name)


def model_target_horizon_days(meta: dict) -> int:
    if not meta:
        return 7
    td = str(meta.get("target_definition", "")).lower()
    ver = str(meta.get("version", "")).lower()
    name = str(meta.get("model_name", "")).lower()
    return 14 if ("14d" in td or "14days" in td or "14d" in ver or "14d" in name) else 7


@st.cache_data(show_spinner=False)
def load_local_static_archive(data_dir: str = "data"):
    p = Path(data_dir) / "static_grid_5prov.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return None


@st.cache_data(show_spinner=False)
def load_local_kab_geojson_all(data_dir: str = "data"):
    base = Path(data_dir)
    zip_p = base / "kabupaten_geojson_5prov.json.zip"
    if zip_p.exists():
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".json")]
            if names:
                return json.loads(zf.read(names[0]).decode("utf-8"))
    json_p = base / "kabupaten_geojson_5prov.json"
    if json_p.exists():
        return json.loads(json_p.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def load_local_firms_archive(data_dir: str = "data"):
    base = Path(data_dir)
    fp = base / "firms_daily_archive.parquet"
    mp = base / "archive_meta.json"
    if not fp.exists():
        return None, None
    df = pd.read_parquet(fp)
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    return df, meta


def get_province_static_from_archive(nama_provinsi: str, data_dir: str = "data"):
    df_all = load_local_static_archive(data_dir)
    if df_all is None or "provinsi" not in df_all.columns:
        return None, None, None
    sub = df_all[df_all["provinsi"] == nama_provinsi].sort_values("sel_id").reset_index(drop=True)
    if len(sub) == 0:
        return None, None, None

    grid_cols = [c for c in ["sel_id", "i_lat", "i_lon", "lat", "lon", "kabupaten"] if c in sub.columns]
    kec_cols = [c for c in ["sel_id", "kecamatan", "kab_gadm", "kec_key"] if c in sub.columns]
    drop_for_stat = {"provinsi", "i_lat", "i_lon", "lat", "lon", "kabupaten", "kecamatan", "kab_gadm", "kec_key"}
    stat_cols = [c for c in sub.columns if c not in drop_for_stat]

    grid_df = sub[grid_cols].copy()
    stat_df = sub[stat_cols].copy()
    kec_map_df = sub[kec_cols].copy() if len(kec_cols) == 4 else None
    return grid_df, stat_df, kec_map_df


@st.cache_data
def load_local_riau_static(data_dir: str = "data"):
    base = Path(data_dir)
    grid_p = base / "grid_riau.csv"
    stat_p = base / "fitur_lokasi.parquet"
    if grid_p.exists() and stat_p.exists():
        grid_df = pd.read_csv(grid_p).sort_values("sel_id").reset_index(drop=True)
        stat_df = pd.read_parquet(stat_p)
        return grid_df, stat_df
    return None, None


# ==============================================================================
# 2. INISIALISASI GOOGLE EARTH ENGINE (GEE) & HELPER POLIGON SEL
# ==============================================================================
def init_gee():
    if not EE_AVAILABLE:
        return False, "Library `earthengine-api` belum terinstal."
    try:
        if "gee_service_account" in st.secrets:
            sa_info = dict(st.secrets["gee_service_account"])
            creds = ee.ServiceAccountCredentials(
                sa_info["client_email"], key_data=json.dumps(sa_info)
            )
            project_id = sa_info.get("project_id")
            if project_id:
                ee.Initialize(creds, project=project_id)
            else:
                ee.Initialize(creds)
            return True, "Terhubung via Streamlit Secrets (Service Account)."
        ee.Initialize()
        return True, "Terhubung via kredensial GEE lokal."
    except Exception as e:
        return False, f"GEE belum terautentikasi: {e}"


def _build_cell_polygons(grid_df: pd.DataFrame, step_deg: float = 0.05):
    half = step_deg / 2.0
    return [
        ee.Feature(
            ee.Geometry.Rectangle([
                float(r.lon) - half,
                float(r.lat) - half,
                float(r.lon) + half,
                float(r.lat) + half,
            ]),
            {"sel_id": int(r.sel_id)},
        )
        for r in grid_df.itertuples()
    ]


def _strip_geometry_fc(fc):
    return fc.map(lambda f: ee.Feature(None, f.toDictionary()))


def _fetch_latest_gee_dates_raw(need_chirps: bool, need_era5: bool, need_ndmi: bool) -> dict:
    """Menggabungkan pengecekan tanggal rilis terbaru CHIRPS, ERA5-Land, dan MODIS menjadi 1 panggilan GEE."""
    req = {}
    if need_chirps:
        req["chirps"] = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
        )
    if need_era5:
        req["era5"] = (
            ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
            .limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
        )
    if need_ndmi:
        req["ndmi"] = (
            ee.ImageCollection("MODIS/061/MOD09A1")
            .limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
        )
    if not req:
        return {}
    out = {}
    try:
        info = ee.Dictionary(req).getInfo()
        for k, ms in info.items():
            if ms is not None:
                d_val = datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).date()
                if k == "ndmi":
                    d_val = d_val + timedelta(days=7)
                out[k] = d_val
    except Exception:
        pass
    return out


# ==============================================================================
# 3. GRID, FITUR STATIS, BATAS GADM 4.1 & PENARIKAN PARALEL GEE + ARSIP DELTA
# ==============================================================================
@st.cache_data(ttl=86400)
def fetch_grid_and_static_gee(nama_provinsi: str, step_deg: float = 0.05):
    gaul_name = PROVINSI_GAUL[nama_provinsi]
    region_fc = (
        ee.FeatureCollection("FAO/GAUL/2015/level1")
        .filter(ee.Filter.eq("ADM0_NAME", "Indonesia"))
        .filter(ee.Filter.eq("ADM1_NAME", gaul_name))
    )
    region = region_fc.geometry()

    bounds_ring = region.bounds().coordinates().getInfo()[0]
    lons_b = [pt[0] for pt in bounds_ring]
    lats_b = [pt[1] for pt in bounds_ring]
    lat_start = math.floor(min(lats_b) / step_deg) * step_deg + (step_deg / 2.0)
    lat_stop = math.ceil(max(lats_b) / step_deg) * step_deg
    lon_start = math.floor(min(lons_b) / step_deg) * step_deg + (step_deg / 2.0)
    lon_stop = math.ceil(max(lons_b) / step_deg) * step_deg

    cand_lats = np.round(np.arange(lat_start, lat_stop + 1e-6, step_deg), 4)
    cand_lons = np.round(np.arange(lon_start, lon_stop + 1e-6, step_deg), 4)
    cand_coords = [(float(lat), float(lon)) for lat in cand_lats for lon in cand_lons]

    land_mask_img = ee.Image(0).byte().paint(region_fc, 1).selfMask().rename("in_land")

    code_to_kab = {}
    try:
        adm2_fc = (
            ee.FeatureCollection("FAO/GAUL/2015/level2")
            .filter(ee.Filter.eq("ADM0_NAME", "Indonesia"))
            .filter(ee.Filter.eq("ADM1_NAME", gaul_name))
        )
        adm2_codes = adm2_fc.aggregate_array("ADM2_CODE").getInfo()
        adm2_names = adm2_fc.aggregate_array("ADM2_NAME").getInfo()
        code_to_kab = {
            int(c): str(n)
            for c, n in zip(adm2_codes, adm2_names)
            if c is not None and n is not None
        }
        kab_img = ee.Image(0).toInt32().paint(adm2_fc, "ADM2_CODE").rename("adm2_code")
        mask_stack_img = land_mask_img.addBands(kab_img)
    except Exception:
        mask_stack_img = land_mask_img

    valid_cids = set()
    cid_to_kab_code = {}
    mask_batch = 2000
    for start in range(0, len(cand_coords), mask_batch):
        batch_feats = [
            ee.Feature(ee.Geometry.Point([lon, lat]), {"cid": start + offset})
            for offset, (lat, lon) in enumerate(cand_coords[start:start + mask_batch])
        ]
        res = mask_stack_img.sampleRegions(
            collection=ee.FeatureCollection(batch_feats),
            scale=1000,
            tileScale=4,
            geometries=False,
        ).getInfo()
        for f in res.get("features", []):
            props = f.get("properties", {})
            cid = props.get("cid")
            if cid is not None:
                cid_i = int(cid)
                valid_cids.add(cid_i)
                kcode = props.get("adm2_code")
                if kcode is not None and int(kcode) > 0:
                    cid_to_kab_code[cid_i] = int(kcode)

    half = step_deg / 2.0
    base_pts = []
    ee_polys = []
    for idx, cid in enumerate(sorted(valid_cids)):
        lat, lon = cand_coords[cid]
        kab_nm = code_to_kab.get(cid_to_kab_code.get(cid, 0), "")
        base_pts.append((idx, lat, lon, kab_nm))
        ee_polys.append(
            ee.Feature(
                ee.Geometry.Rectangle([lon - half, lat - half, lon + half, lat + half]),
                {"sel_id": idx},
            )
        )

    if not base_pts:
        raise RuntimeError(f"Tidak ada sel grid daratan yang ter-sample untuk {nama_provinsi}.")

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    hansen = ee.Image("UMD/hansen/global_forest_change_2024_v1_12")
    frac_stack = ee.Image.cat([
        wc.eq(10).rename("wc_tree"),
        wc.eq(20).rename("wc_shrub"),
        wc.eq(30).rename("wc_grass"),
        wc.eq(40).rename("wc_crop"),
        wc.eq(50).rename("wc_built"),
        wc.eq(60).rename("wc_bare"),
        wc.eq(80).rename("wc_water"),
        wc.eq(90).rename("wc_wetland"),
        wc.eq(95).rename("wc_mangrove"),
        hansen.select("treecover2000").divide(100.0).unmask(0).rename("tree2000"),
        hansen.select("lossyear").gt(0).And(hansen.select("lossyear").lte(15)).unmask(0).rename("loss_pre2016"),
    ]).unmask(0).toFloat()

    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation").unmask(0).toFloat()
    elev_reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)

    frac_by_id = {}
    elev_by_id = {}
    batch_size = 500
    for start in range(0, len(ee_polys), batch_size):
        chunk_fc = ee.FeatureCollection(ee_polys[start:start + batch_size])
        frac_res = _strip_geometry_fc(
            frac_stack.reduceRegions(collection=chunk_fc, reducer=ee.Reducer.mean(), scale=100, tileScale=8)
        ).getInfo()
        for f in frac_res.get("features", []):
            fp = f.get("properties", {})
            if "sel_id" in fp:
                frac_by_id[int(fp["sel_id"])] = fp

        elev_res = _strip_geometry_fc(
            srtm.reduceRegions(collection=chunk_fc, reducer=elev_reducer, scale=100, tileScale=8)
        ).getInfo()
        for f in elev_res.get("features", []):
            fp = f.get("properties", {})
            if "sel_id" in fp:
                elev_by_id[int(fp["sel_id"])] = fp

    rows = []
    for idx, lat, lon, kab_nm in base_pts:
        p = frac_by_id.get(idx, {})
        ep = elev_by_id.get(idx, {})

        wc_w = float(p.get("wc_wetland") or 0.0)
        wc_t = float(p.get("wc_tree") or 0.0)
        wc_s = float(p.get("wc_shrub") or 0.0)
        t2000 = float(p.get("tree2000") if p.get("tree2000") is not None else wc_t)
        loss16 = float(p.get("loss_pre2016") if p.get("loss_pre2016") is not None else 0.05)

        elev_mean_raw = ep.get("mean") if ep.get("mean") is not None else ep.get("elevation_mean")
        elev_std_raw = ep.get("stdDev") if ep.get("stdDev") is not None else ep.get("elevation_stdDev")
        elev = float(elev_mean_raw if elev_mean_raw is not None else 10.0)
        elev_std = float(elev_std_raw if elev_std_raw is not None else 3.0)

        flat_factor = 1.0 if (elev < 35.0 and elev_std < 12.0) else (0.35 if elev < 35.0 else 0.1)
        peat_proxy = float(np.clip((wc_w * 2.5 + wc_s * 0.45) * flat_factor, 0.0, 1.0))

        rows.append({
            "sel_id": idx,
            "lat": lat,
            "lon": lon,
            "kabupaten": kab_nm,
            "wc_tree": wc_t,
            "wc_shrub": wc_s,
            "wc_grass": float(p.get("wc_grass") or 0.0),
            "wc_crop": float(p.get("wc_crop") or 0.0),
            "wc_built": float(p.get("wc_built") or 0.0),
            "wc_bare": float(p.get("wc_bare") or 0.0),
            "wc_water": float(p.get("wc_water") or 0.0),
            "wc_wetland": wc_w,
            "wc_mangrove": float(p.get("wc_mangrove") or 0.0),
            "loss_pre2016": loss16,
            "tree2000": t2000,
            "peat_ml": peat_proxy,
            "peat_gpm_dom": 1.0 if peat_proxy > 0.4 else 0.0,
            "peat_gpm_mosaic": 1.0 if peat_proxy > 0.2 else 0.0,
            "elev_mean": elev,
            "elev_std": elev_std,
        })

    df = pd.DataFrame(rows)
    lat_min, lon_min = df["lat"].min(), df["lon"].min()
    df["i_lat"] = np.rint((df["lat"] - lat_min) / step_deg).astype(int)
    df["i_lon"] = np.rint((df["lon"] - lon_min) / step_deg).astype(int)

    if "kabupaten" in df.columns:
        valid_k = df["kabupaten"].astype(str).str.len() > 0
        if valid_k.any() and (~valid_k).any():
            tree_k = cKDTree(df.loc[valid_k, ["lat", "lon"]].to_numpy())
            _, nn_idx = tree_k.query(df.loc[~valid_k, ["lat", "lon"]].to_numpy(), k=1)
            df.loc[~valid_k, "kabupaten"] = df.loc[valid_k, "kabupaten"].to_numpy()[nn_idx]
        df["kabupaten"] = df["kabupaten"].replace("", "Lainnya").fillna("Lainnya")
    else:
        df["kabupaten"] = "Lainnya"

    grid_cols = ["sel_id", "i_lat", "i_lon", "lat", "lon", "kabupaten"]
    stat_cols = [c for c in df.columns if c not in ["i_lat", "i_lon", "lat", "lon", "kabupaten"]]
    return df[grid_cols].copy(), df[stat_cols].copy()


def _ring_bbox(ring):
    xs = [pt[0] for pt in ring]
    ys = [pt[1] for pt in ring]
    return min(xs), min(ys), max(xs), max(ys)


def _geom_bbox(geom: dict):
    gtype = geom.get("type", "")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon" and coords:
        return _ring_bbox(coords[0])
    if gtype == "MultiPolygon" and coords:
        bxs = [_ring_bbox(poly[0]) for poly in coords if poly and poly[0]]
        if bxs:
            return min(b[0] for b in bxs), min(b[1] for b in bxs), max(b[2] for b in bxs), max(b[3] for b in bxs)
    return None


def _points_in_ring_np(px: np.ndarray, py: np.ndarray, ring) -> np.ndarray:
    arr = np.asarray(ring, dtype=np.float64)
    if len(arr) < 3:
        return np.zeros(len(px), dtype=bool)
    x1 = arr[:, 0]
    y1 = arr[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    inside = np.zeros(len(px), dtype=bool)
    for i in range(len(x1)):
        yi, yj = y1[i], y2[i]
        xi, xj = x1[i], x2[i]
        cond = (yi > py) != (yj > py)
        if not np.any(cond):
            continue
        x_int = (xj - xi) * (py[cond] - yi) / ((yj - yi) + 1e-15) + xi
        inside[cond] ^= (px[cond] < x_int)
    return inside


def _points_in_geom_np(px: np.ndarray, py: np.ndarray, geom: dict) -> np.ndarray:
    gtype = geom.get("type", "")
    coords = geom.get("coordinates", [])
    mask = np.zeros(len(px), dtype=bool)
    if gtype == "Polygon" and coords:
        mask |= _points_in_ring_np(px, py, coords[0])
    elif gtype == "MultiPolygon" and coords:
        for poly in coords:
            if poly and poly[0]:
                mask |= _points_in_ring_np(px, py, poly[0])
    return mask


@st.cache_data(ttl=86400, show_spinner=False)
def _download_idn_adm3_geoboundaries():
    local_candidates = [
        Path("data/gadm41_IDN_3.json.zip"),
        Path("data/gadm41_IDN_3.json"),
        Path("data/gadm41_IDN_3.geojson"),
        Path("artifacts_v13_1/gadm41_IDN_3.json.zip"),
        Path("gadm41_IDN_3.json.zip"),
    ]
    for lp in local_candidates:
        if lp.exists():
            if lp.suffix.lower() == ".zip":
                with zipfile.ZipFile(lp, "r") as zf:
                    json_names = [
                        n for n in zf.namelist()
                        if n.lower().endswith((".json", ".geojson"))
                    ]
                    if json_names:
                        return json.loads(zf.read(json_names[0]).decode("utf-8"))
            else:
                return json.loads(lp.read_text(encoding="utf-8"))

    headers = {"User-Agent": "Mozilla/5.0 (TerraFlare/13.1; Streamlit)"}
    url = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IDN_3.json.zip"
    last_err = None
    for _ in range(2):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content), "r") as zf:
                json_names = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".json", ".geojson"))
                ]
                if json_names:
                    return json.loads(zf.read(json_names[0]).decode("utf-8"))
        except Exception as e:
            last_err = e

    raise RuntimeError(
        f"Gagal memuat GADM 4.1 ADM3 ({last_err}). "
        "Simpan file `gadm41_IDN_3.json.zip` di folder `data/` pada repo GitHub."
    )


@st.cache_data(ttl=86400, show_spinner=False)
def filter_kec_geojson_by_keys(nama_provinsi: str, kec_keys_tuple: tuple):
    """Memfilter poligon GADM 4.1 ADM3 secara instan berdasarkan kec_key dari arsip lokal (tanpa ray-casting)."""
    full_gj = _download_idn_adm3_geoboundaries()
    key_set = set(kec_keys_tuple)
    prov_features = []
    for feat in full_gj.get("features", []):
        props = feat.get("properties", {})
        k_name = str(props.get("NAME_3") or props.get("shapeName") or props.get("ADM3_NAME") or "").strip()
        k2_name = str(props.get("NAME_2") or "UnknownKab").strip()
        if not k_name:
            continue
        k_key = f"{k2_name}::{k_name}"
        if k_key in key_set:
            prov_features.append({
                "type": "Feature",
                "geometry": feat.get("geometry"),
                "properties": {"KECAMATAN": k_name, "KAB_GADM": k2_name, "KEC_KEY": k_key},
            })
    return {"type": "FeatureCollection", "features": prov_features}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_kecamatan_for_grid(nama_provinsi: str, _grid_df: pd.DataFrame, cache_key: str):
    full_gj = _download_idn_adm3_geoboundaries()
    lons = _grid_df["lon"].to_numpy(dtype=np.float64)
    lats = _grid_df["lat"].to_numpy(dtype=np.float64)
    lon_min, lon_max = float(lons.min()) - 0.08, float(lons.max()) + 0.08
    lat_min, lat_max = float(lats.min()) - 0.08, float(lats.max()) + 0.08

    n_cells = len(_grid_df)
    kec_labels = np.full(n_cells, "", dtype=object)
    kab_gadm_labels = np.full(n_cells, "", dtype=object)
    kec_keys = np.full(n_cells, "", dtype=object)
    prov_features = []

    for feat in full_gj.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        bb = _geom_bbox(geom)
        if bb is None:
            continue
        fx0, fy0, fx1, fy1 = bb
        if fx1 < lon_min or fx0 > lon_max or fy1 < lat_min or fy0 > lat_max:
            continue

        cand = np.flatnonzero((lons >= fx0) & (lons <= fx1) & (lats >= fy0) & (lats <= fy1))
        if len(cand) == 0:
            continue
        in_poly = _points_in_geom_np(lons[cand], lats[cand], geom)
        if not np.any(in_poly):
            continue

        props = feat.get("properties", {})
        k_name = str(props.get("NAME_3") or props.get("shapeName") or props.get("ADM3_NAME") or "").strip()
        k2_name = str(props.get("NAME_2") or "UnknownKab").strip()
        if not k_name:
            continue
        k_key = f"{k2_name}::{k_name}"
        hit_idx = cand[in_poly]
        kec_labels[hit_idx] = k_name
        kab_gadm_labels[hit_idx] = k2_name
        kec_keys[hit_idx] = k_key
        prov_features.append({
            "type": "Feature",
            "geometry": geom,
            "properties": {"KECAMATAN": k_name, "KAB_GADM": k2_name, "KEC_KEY": k_key},
        })

    valid_mask = np.array([len(str(x)) > 0 for x in kec_keys], dtype=bool)
    if valid_mask.any() and (~valid_mask).any():
        tree_kc = cKDTree(np.column_stack([lats[valid_mask], lons[valid_mask]]))
        _, nn_idx = tree_kc.query(np.column_stack([lats[~valid_mask], lons[~valid_mask]]), k=1)
        kec_labels[~valid_mask] = kec_labels[valid_mask][nn_idx]
        kab_gadm_labels[~valid_mask] = kab_gadm_labels[valid_mask][nn_idx]
        kec_keys[~valid_mask] = kec_keys[valid_mask][nn_idx]

    kec_series = pd.Series(kec_labels).replace("", "Lainnya").to_numpy()
    kab_series = pd.Series(kab_gadm_labels).replace("", "UnknownKab").to_numpy()
    key_series = pd.Series(kec_keys).replace("", "UnknownKab::Lainnya").to_numpy()
    kec_df = pd.DataFrame({
        "sel_id": _grid_df["sel_id"].to_numpy(),
        "kecamatan": kec_series,
        "kab_gadm": kab_series,
        "kec_key": key_series,
    })
    return kec_df, {"type": "FeatureCollection", "features": prov_features}


@st.cache_data(ttl=86400)
def fetch_kabupaten_geojson_gee(nama_provinsi: str):
    local_all = load_local_kab_geojson_all("data")
    if local_all is not None and nama_provinsi in local_all:
        return local_all[nama_provinsi]
    gaul_name = PROVINSI_GAUL[nama_provinsi]
    adm2_fc = (
        ee.FeatureCollection("FAO/GAUL/2015/level2")
        .filter(ee.Filter.eq("ADM0_NAME", "Indonesia"))
        .filter(ee.Filter.eq("ADM1_NAME", gaul_name))
        .map(lambda f: ee.Feature(f.geometry().simplify(1500), {"ADM2_NAME": f.get("ADM2_NAME")}))
    )
    return adm2_fc.getInfo()


def build_zona_cluster_polygon(sub_df: pd.DataFrame, pad_deg: float = 0.055):
    pts = []
    for r in sub_df.itertuples():
        lat, lon = float(r.lat), float(r.lon)
        pts.extend([
            (lon - pad_deg, lat - pad_deg),
            (lon - pad_deg, lat + pad_deg),
            (lon + pad_deg, lat - pad_deg),
            (lon + pad_deg, lat + pad_deg),
        ])
    arr = np.asarray(pts, dtype=np.float64)
    hull = ConvexHull(arr)
    poly_latlon = [[float(arr[v, 1]), float(arr[v, 0])] for v in hull.vertices]
    if poly_latlon:
        poly_latlon.append(poly_latlon[0])
    return poly_latlon


def _fetch_chirps_raw(grid_df: pd.DataFrame, target_week: date, latest_date: date = None):
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    obs_end_incl = target_week - timedelta(days=1)
    eff_end_incl = min(obs_end_incl, latest_date) if latest_date is not None else obs_end_incl

    eff_end_excl = eff_end_incl + timedelta(days=1)
    start_1w = eff_end_incl - timedelta(days=6)
    start_4w = eff_end_incl - timedelta(days=27)
    start_9w = eff_end_incl - timedelta(days=62)
    start_13w = eff_end_incl - timedelta(days=90)

    zero_rain = ee.Image.constant(0).toFloat().rename("precipitation")
    zero_dry = ee.Image.constant(0).toFloat().rename("dry")

    def _safe_rain_sum(d_start: date, d_end_excl: date, band_name: str):
        sub = chirps.filterDate(str(d_start), str(d_end_excl))
        return sub.merge(ee.ImageCollection([zero_rain])).sum().rename(band_name)

    rain_lag0 = _safe_rain_sum(start_1w, eff_end_excl, "rain_lag0")
    rain_4w = _safe_rain_sum(start_4w, eff_end_excl, "rain_4w")
    rain_9w = _safe_rain_sum(start_9w, eff_end_excl, "rain_9w")
    rain_13w = _safe_rain_sum(start_13w, eff_end_excl, "rain_13w")

    dry_sub = chirps.filterDate(str(start_4w), str(eff_end_excl)).map(
        lambda img: img.lt(1.0).toFloat().rename("dry")
    )
    dry_4w = dry_sub.merge(ee.ImageCollection([zero_dry])).sum().rename("dry_4w")

    stack = ee.Image.cat([rain_lag0, rain_4w, rain_9w, rain_13w, dry_4w]).unmask(0).toFloat()
    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)

    recs = []
    batch_size = 1500
    for start in range(0, len(all_polys), batch_size):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
        sampled = _strip_geometry_fc(
            stack.reduceRegions(
                collection=chunk_fc,
                reducer=ee.Reducer.mean(),
                scale=5550,
                tileScale=8,
            )
        ).getInfo()
        for f in sampled.get("features", []):
            p = f.get("properties", {})
            if "sel_id" in p:
                recs.append({
                    "sel_id": int(p["sel_id"]),
                    "rain_lag0": float(p.get("rain_lag0") or 0.0),
                    "rain_4w": float(p.get("rain_4w") or 0.0),
                    "rain_9w": float(p.get("rain_9w") or 0.0),
                    "rain_13w": float(p.get("rain_13w") or 0.0),
                    "dry_4w": float(p.get("dry_4w") or 0.0),
                })

    return pd.DataFrame(recs), eff_end_incl


def _causal_fill_5w(mat: np.ndarray, default_val: float) -> np.ndarray:
    out = mat.astype(np.float32, copy=True)
    n_cells, n_w = out.shape
    has_prev = np.zeros(n_cells, dtype=bool)
    prev = np.full(n_cells, default_val, dtype=np.float32)
    for w in range(n_w - 1, -1, -1):
        col = out[:, w]
        nan_mask = np.isnan(col)
        if nan_mask.all():
            out[:, w] = prev
        else:
            if nan_mask.any():
                med_w = float(np.nanmedian(col))
                fill_vals = np.where(has_prev, prev, med_w)
                col[nan_mask] = fill_vals[nan_mask]
            out[:, w] = col
            valid_now = ~nan_mask
            prev = np.where(valid_now, col, prev)
            has_prev |= valid_now
    return out


def _fetch_era5_raw(grid_df: pd.DataFrame, target_week: date, latest_date: date = None):
    era5_all = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select([
        "temperature_2m",
        "temperature_2m_max",
        "dewpoint_temperature_2m",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
        "volumetric_soil_water_layer_1",
    ])
    obs_end_incl = target_week - timedelta(days=1)
    eff_end_incl = min(obs_end_incl, latest_date) if latest_date is not None else obs_end_incl

    start_5w = eff_end_incl - timedelta(days=34)
    era5 = era5_all.filterDate(str(start_5w), str(eff_end_incl + timedelta(days=1)))

    def _compute_daily_fire_weather(img):
        t_c = img.select("temperature_2m").subtract(273.15)
        td_c = img.select("dewpoint_temperature_2m").subtract(273.15)
        es = t_c.multiply(17.27).divide(t_c.add(237.3)).exp().multiply(0.6108)
        ea = td_c.multiply(17.27).divide(td_c.add(237.3)).exp().multiply(0.6108)
        vpd = es.subtract(ea).max(0).rename("vpd")
        tmax = img.select("temperature_2m_max").subtract(273.15).rename("tmax")
        u10 = img.select("u_component_of_wind_10m").rename("u10")
        v10 = img.select("v_component_of_wind_10m").rename("v10")
        wind = u10.pow(2).add(v10.pow(2)).sqrt().rename("wind")
        sm = img.select("volumetric_soil_water_layer_1").rename("sm")
        return ee.Image.cat([vpd, tmax, wind, sm, u10, v10]).toFloat().copyProperties(img, ["system:time_start"])

    masked_fw = (
        ee.Image.constant([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .toFloat()
        .updateMask(ee.Image.constant(0))
        .rename(["vpd", "tmax", "wind", "sm", "u10", "v10"])
    )

    week_imgs = []
    for w in range(5):
        w_end_incl = eff_end_incl - timedelta(days=w * 7)
        w_start = w_end_incl - timedelta(days=6)
        w_end_excl = w_end_incl + timedelta(days=1)
        sub = era5.filterDate(str(w_start), str(w_end_excl)).map(_compute_daily_fire_weather)
        mean_img = ee.Image(
            ee.Algorithms.If(sub.size().gt(0), sub.mean(), masked_fw)
        ).rename([f"vpd_{w}", f"tmax_{w}", f"wind_{w}", f"sm_{w}", f"u10_{w}", f"v10_{w}"])
        week_imgs.append(mean_img)

    stack = ee.Image.cat(week_imgs)
    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)
    n_cells = len(grid_df)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}

    vpd_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    tmax_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    wind_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    sm_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    u10_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    v10_m = np.full((n_cells, 5), np.nan, dtype=np.float32)

    for start in range(0, len(all_polys), 1500):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + 1500])
        sampled = _strip_geometry_fc(
            stack.reduceRegions(
                collection=chunk_fc,
                reducer=ee.Reducer.mean(),
                scale=11132,
                tileScale=8,
            )
        ).getInfo()
        for f in sampled.get("features", []):
            p = f.get("properties", {})
            sid = p.get("sel_id")
            if sid is None or int(sid) not in id_to_pos:
                continue
            pos = id_to_pos[int(sid)]
            for w in range(5):
                v = p.get(f"vpd_{w}")
                tm = p.get(f"tmax_{w}")
                wd = p.get(f"wind_{w}")
                sm = p.get(f"sm_{w}")
                u10 = p.get(f"u10_{w}")
                v10 = p.get(f"v10_{w}")
                if v is not None:
                    vpd_m[pos, w] = float(v)
                if tm is not None:
                    tmax_m[pos, w] = float(tm)
                if wd is not None:
                    wind_m[pos, w] = float(wd)
                if sm is not None:
                    sm_m[pos, w] = float(sm)
                if u10 is not None:
                    u10_m[pos, w] = float(u10)
                if v10 is not None:
                    v10_m[pos, w] = float(v10)

    vpd_m = _causal_fill_5w(vpd_m, default_val=0.5)
    tmax_m = _causal_fill_5w(tmax_m, default_val=29.5)
    wind_m = _causal_fill_5w(wind_m, default_val=1.5)
    sm_m = _causal_fill_5w(sm_m, default_val=0.40)
    u10_m = _causal_fill_5w(u10_m, default_val=0.0)
    v10_m = _causal_fill_5w(v10_m, default_val=0.0)

    df_out = pd.DataFrame({
        "sel_id": grid_df["sel_id"].to_numpy(),
        "vpd_lag0": vpd_m[:, 0],
        "vpd_4w": vpd_m[:, 0:4].mean(axis=1),
        "vpd_delta4w": vpd_m[:, 0] - vpd_m[:, 1:5].mean(axis=1),
        "tmax_lag0": tmax_m[:, 0],
        "wind_lag0": wind_m[:, 0],
        "u10_lag0": u10_m[:, 0],
        "v10_lag0": v10_m[:, 0],
        "soil_moist_lag0": sm_m[:, 0],
        "soil_moist_delta4w": sm_m[:, 0] - sm_m[:, 1:5].mean(axis=1),
    })
    return df_out, eff_end_incl


def _fetch_modis_ndmi_raw(grid_df: pd.DataFrame, target_week: date, latest_date: date = None):
    bbox = ee.Geometry.Rectangle([
        float(grid_df["lon"].min()) - 0.1,
        float(grid_df["lat"].min()) - 0.1,
        float(grid_df["lon"].max()) + 0.1,
        float(grid_df["lat"].max()) + 0.1,
    ])
    mod_all = (
        ee.ImageCollection("MODIS/061/MOD09A1")
        .filterBounds(bbox)
        .select(["sur_refl_b02", "sur_refl_b06", "StateQA"])
    )
    obs_end_incl = target_week - timedelta(days=1)
    eff_end_incl = min(obs_end_incl, latest_date) if latest_date is not None else obs_end_incl

    start_fetch = eff_end_incl - timedelta(days=45)
    mod09 = mod_all.filterDate(str(start_fetch), str(eff_end_incl + timedelta(days=1)))

    def _mask_and_ndmi(img):
        qa = img.select("StateQA")
        clear_cloud = qa.bitwiseAnd(3).eq(0).Or(qa.bitwiseAnd(3).eq(3))
        clear_shadow = qa.bitwiseAnd(4).eq(0)
        ndmi = img.normalizedDifference(["sur_refl_b02", "sur_refl_b06"]).rename("ndmi")
        return ndmi.updateMask(clear_cloud.And(clear_shadow)).toFloat().copyProperties(img, ["system:time_start"])

    masked_empty = ee.Image.constant(0).toFloat().updateMask(ee.Image.constant(0)).rename("ndmi")

    week_imgs = []
    for w in range(5):
        w_end_incl = eff_end_incl - timedelta(days=w * 7)
        w_start = w_end_incl - timedelta(days=6)
        sub = mod09.filterDate(str(w_start - timedelta(days=8)), str(w_end_incl + timedelta(days=1))).map(_mask_and_ndmi)
        med = ee.Image(ee.Algorithms.If(sub.size().gt(0), sub.median(), masked_empty)).rename(f"ndmi_{w}")
        week_imgs.append(med)

    stack = ee.Image.cat(week_imgs)
    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)
    n_cells = len(grid_df)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
    ndmi_m = np.full((n_cells, 5), np.nan, dtype=np.float32)

    for start in range(0, len(all_polys), 1500):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + 1500])
        sampled = _strip_geometry_fc(
            stack.reduceRegions(
                collection=chunk_fc,
                reducer=ee.Reducer.mean(),
                scale=1000,
                tileScale=8,
            )
        ).getInfo()
        for f in sampled.get("features", []):
            p = f.get("properties", {})
            sid = p.get("sel_id")
            if sid is None or int(sid) not in id_to_pos:
                continue
            pos = id_to_pos[int(sid)]
            for w in range(5):
                val = p.get(f"ndmi_{w}")
                if val is not None:
                    ndmi_m[pos, w] = float(val)

    ndmi_m = _causal_fill_5w(ndmi_m, default_val=0.30)
    df_out = pd.DataFrame({
        "sel_id": grid_df["sel_id"].to_numpy(),
        "ndmi_lag0": ndmi_m[:, 0],
        "ndmi_delta4w": ndmi_m[:, 0] - ndmi_m[:, 1:5].mean(axis=1),
    })
    return df_out, eff_end_incl


def _pack_history_from_week_vals(grid_df: pd.DataFrame, week_vals: dict, return_weekly_matrix: bool = False):
    n_cells = len(grid_df)
    c_w0, c_w1, c_w2, c_w3 = week_vals[0], week_vals[1], week_vals[2], week_vals[3]
    c_s4 = sum(week_vals[w] for w in range(0, 4))
    c_s8 = sum(week_vals[w] for w in range(0, 8))
    c_s13 = sum(week_vals[w] for w in range(0, 13))
    c_s26 = sum(week_vals[w] for w in range(0, 26))

    weeks_since = np.full(n_cells, 104.0, dtype=np.float32)
    act_weeks_104 = np.zeros(n_cells, dtype=np.float32)
    act_mat = np.zeros((n_cells, 104), dtype=np.float32)

    for w in range(104):
        is_act = (week_vals[w] > 0).astype(np.float32)
        act_mat[:, w] = is_act
        act_weeks_104 += is_act
        weeks_since = np.where((weeks_since == 104.0) & (week_vals[w] > 0), float(w + 1), weeks_since)

    consec_from_lag1 = np.zeros(n_cells, dtype=np.float32)
    still_active = np.ones(n_cells, dtype=bool)
    for w in range(1, 104):
        act_w = week_vals[w] > 0
        still_active &= act_w
        consec_from_lag1 += still_active.astype(np.float32)
        if not still_active.any():
            break

    rate_104w = act_weeks_104 / 104.0
    alpha = 0.15
    ewma_state = np.zeros(n_cells, dtype=np.float32)
    for w in range(103, -1, -1):
        ewma_state = alpha * act_mat[:, w] + (1.0 - alpha) * ewma_state

    out_df = pd.DataFrame({
        "sel_id": grid_df["sel_id"].to_numpy(),
        "hist_cnt_lag0": c_w0,
        "cnt_lag1": c_w1,
        "cnt_lag2": c_w2,
        "cnt_lag3": c_w3,
        "hist_cnt_sum4": c_s4,
        "cnt_sum8": c_s8,
        "cnt_sum13": c_s13,
        "cnt_sum26": c_s26,
        "weeks_since": weeks_since,
        "consec_from_lag1": consec_from_lag1,
        "hist_rate_2016": rate_104w,
        "hist_rate_104w": rate_104w,
        "hist_rate_ewma": ewma_state,
    })
    if return_weekly_matrix:
        week_mat = np.vstack([week_vals[w] for w in range(104)]).astype(np.float32)
        return out_df, week_mat
    return out_df, None


def _fetch_firms_weeks_subset_gee(grid_df: pd.DataFrame, obs_end: date, week_indices: list) -> dict:
    """Menarik hanya indeks minggu tertentu (delta) dari GEE FIRMS."""
    if not week_indices:
        return {}
    n_cells = len(grid_df)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
    out_vals = {w: np.zeros(n_cells, dtype=np.float32) for w in week_indices}

    max_w = max(week_indices)
    min_w = min(week_indices)
    fetch_start = obs_end - timedelta(days=max_w * 7 + 6)
    fetch_end_excl = obs_end - timedelta(days=min_w * 7) + timedelta(days=1)

    bbox = ee.Geometry.Rectangle([
        float(grid_df["lon"].min()) - 0.1,
        float(grid_df["lat"].min()) - 0.1,
        float(grid_df["lon"].max()) + 0.1,
        float(grid_df["lat"].max()) + 0.1,
    ])
    firms_ic = (
        ee.ImageCollection("FIRMS")
        .filterBounds(bbox)
        .filterDate(str(fetch_start), str(fetch_end_excl))
        .select("T21")
    )
    zero_band = ee.Image.constant(0).toInt16().rename("det")
    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)

    for b_start in range(0, len(week_indices), 26):
        sub_ws = week_indices[b_start:b_start + 26]
        wk_imgs = []
        for w in sub_ws:
            w_end = obs_end - timedelta(days=w * 7)
            w_start = w_end - timedelta(days=6)
            sub_ic = (
                firms_ic.filterDate(str(w_start), str(w_end + timedelta(days=1)))
                .map(lambda img: img.gt(0).toInt16().rename("det"))
            )
            wk_imgs.append(sub_ic.merge(ee.ImageCollection([zero_band])).sum().toInt16().rename(f"w_{w}"))

        block_img = ee.Image.cat(wk_imgs)
        for p_start in range(0, len(all_polys), 1500):
            chunk_fc = ee.FeatureCollection(all_polys[p_start:p_start + 1500])
            sampled = _strip_geometry_fc(
                block_img.reduceRegions(
                    collection=chunk_fc,
                    reducer=ee.Reducer.sum().unweighted(),
                    scale=1000,
                    tileScale=8,
                )
            ).getInfo()
            for feat in sampled.get("features", []):
                props = feat.get("properties", {})
                sid = props.get("sel_id")
                if sid is None or int(sid) not in id_to_pos:
                    continue
                pos = id_to_pos[int(sid)]
                for w in sub_ws:
                    out_vals[w][pos] = float(props.get(f"w_{w}") or 0.0)
    return out_vals


def _fetch_history_fast_raw(
    nama_provinsi: str,
    grid_df: pd.DataFrame,
    target_week: date,
    return_weekly_matrix: bool,
    firms_archive_df: pd.DataFrame,
    archive_meta: dict,
    ok_gee: bool,
):
    """
    Membangun histori 104 minggu super-cepat dari arsip harian lokal + hanya menarik
    minggu delta (yang di luar rentang arsip) dari GEE.
    """
    n_cells = len(grid_df)
    obs_end = target_week - timedelta(days=1)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
    week_vals = {w: np.zeros(n_cells, dtype=np.float32) for w in range(104)}

    used_archive = False
    delta_weeks = list(range(104))

    if firms_archive_df is not None and archive_meta and archive_meta.get("firms_start_date") and archive_meta.get("firms_end_date"):
        arch_start = date.fromisoformat(archive_meta["firms_start_date"])
        arch_end = date.fromisoformat(archive_meta["firms_end_date"])

        covered_weeks = []
        missing_weeks = []
        for w in range(104):
            w_end = obs_end - timedelta(days=w * 7)
            w_start = w_end - timedelta(days=6)
            if w_start >= arch_start and w_end <= arch_end:
                covered_weeks.append(w)
            else:
                missing_weeks.append(w)

        if covered_weeks:
            used_archive = True
            min_cov_start = obs_end - timedelta(days=max(covered_weeks) * 7 + 6)
            max_cov_end = obs_end - timedelta(days=min(covered_weeks) * 7)
            sub_arch = firms_archive_df[
                (firms_archive_df["provinsi"] == nama_provinsi)
                & (firms_archive_df["date"] >= min_cov_start.isoformat())
                & (firms_archive_df["date"] <= max_cov_end.isoformat())
            ]
            if len(sub_arch) > 0:
                d_vals = pd.to_datetime(sub_arch["date"]).dt.date.to_numpy()
                s_vals = sub_arch["sel_id"].to_numpy()
                c_vals = sub_arch["cnt"].to_numpy(dtype=np.float32)
                cov_set = set(covered_weeks)
                for d_i, s_i, c_i in zip(d_vals, s_vals, c_vals):
                    w_idx = (obs_end - d_i).days // 7
                    if w_idx in cov_set and int(s_i) in id_to_pos:
                        week_vals[w_idx][id_to_pos[int(s_i)]] += c_i
            delta_weeks = missing_weeks

    if delta_weeks and ok_gee:
        delta_vals = _fetch_firms_weeks_subset_gee(grid_df, obs_end, delta_weeks)
        for w, arr in delta_vals.items():
            week_vals[w] = arr

    out_df, week_mat = _pack_history_from_week_vals(grid_df, week_vals, return_weekly_matrix=return_weekly_matrix)
    src_note = (
        f"Arsip lokal ({104 - len(delta_weeks)}w) + GEE delta ({len(delta_weeks)}w)"
        if used_archive else "GEE penuh (104w)"
    )
    return out_df, week_mat, src_note


def _fetch_ground_truth_fast_raw(
    nama_provinsi: str,
    grid_df: pd.DataFrame,
    target_week: date,
    horizon_days: int,
    firms_archive_df: pd.DataFrame,
    archive_meta: dict,
    ok_gee: bool,
):
    t_start = target_week
    t_end_incl = target_week + timedelta(days=int(horizon_days) - 1)

    if firms_archive_df is not None and archive_meta and archive_meta.get("firms_start_date") and archive_meta.get("firms_end_date"):
        arch_start = date.fromisoformat(archive_meta["firms_start_date"])
        arch_end = date.fromisoformat(archive_meta["firms_end_date"])
        if t_start >= arch_start and t_end_incl <= arch_end:
            n_cells = len(grid_df)
            id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
            gt_arr = np.zeros(n_cells, dtype=np.float32)
            sub_gt = firms_archive_df[
                (firms_archive_df["provinsi"] == nama_provinsi)
                & (firms_archive_df["date"] >= t_start.isoformat())
                & (firms_archive_df["date"] <= t_end_incl.isoformat())
            ]
            for s_i, c_i in zip(sub_gt["sel_id"].to_numpy(), sub_gt["cnt"].to_numpy(dtype=np.float32)):
                if int(s_i) in id_to_pos:
                    gt_arr[id_to_pos[int(s_i)]] += c_i
            return pd.DataFrame({"sel_id": grid_df["sel_id"].to_numpy(), "gt_cnt": gt_arr}), "Arsip Lokal FIRMS (Poligon 1 km)"

    if not ok_gee:
        return None, ""

    t_end_excl = target_week + timedelta(days=int(horizon_days))
    bbox = ee.Geometry.Rectangle([
        float(grid_df["lon"].min()) - 0.1,
        float(grid_df["lat"].min()) - 0.1,
        float(grid_df["lon"].max()) + 0.1,
        float(grid_df["lat"].max()) + 0.1,
    ])
    zero_band = ee.Image.constant(0).toInt16().rename("gt_det")
    sub_ic = (
        ee.ImageCollection("FIRMS")
        .filterBounds(bbox)
        .filterDate(str(t_start), str(t_end_excl))
        .select("T21")
        .map(lambda img: img.gt(0).toInt16().rename("gt_det"))
    )
    gt_img = sub_ic.merge(ee.ImageCollection([zero_band])).sum().toInt16().rename("gt_cnt")

    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)
    recs = []
    for start in range(0, len(all_polys), 1500):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + 1500])
        sampled = _strip_geometry_fc(
            gt_img.reduceRegions(
                collection=chunk_fc,
                reducer=ee.Reducer.sum().unweighted(),
                scale=1000,
                tileScale=8,
            )
        ).getInfo()
        for f in sampled.get("features", []):
            p = f.get("properties", {})
            if "sel_id" in p:
                val = p.get("gt_cnt") if p.get("gt_cnt") is not None else p.get("sum")
                recs.append({"sel_id": int(p["sel_id"]), "gt_cnt": float(val or 0.0)})
    return pd.DataFrame(recs), "GEE FIRMS (Poligon 1 km)"


def parse_uploaded_gt_csv(uploaded_file, grid_df: pd.DataFrame, target_week: date, horizon_days: int = 7) -> pd.DataFrame:
    raw_df = pd.read_csv(uploaded_file)
    cols_lower = {c.lower().strip(): c for c in raw_df.columns}

    lat_col = next((cols_lower[k] for k in ["latitude", "lat", "lintang", "y"] if k in cols_lower), None)
    lon_col = next((cols_lower[k] for k in ["longitude", "lon", "long", "bujur", "x"] if k in cols_lower), None)
    if lat_col is None or lon_col is None:
        raise ValueError("Kolom koordinat (`latitude`/`longitude` atau `lat`/`lon`) tidak ditemukan pada CSV.")

    date_col = next((cols_lower[k] for k in ["acq_date", "date", "tanggal", "tgl"] if k in cols_lower), None)
    if date_col is not None:
        parsed_dates = pd.to_datetime(raw_df[date_col], errors="coerce").dt.date
        t_end = target_week + timedelta(days=int(horizon_days) - 1)
        in_window = (parsed_dates >= target_week) & (parsed_dates <= t_end)
        if in_window.sum() > 0:
            raw_df = raw_df.loc[in_window].copy()

    coords = raw_df[[lat_col, lon_col]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy()
    gt_cnt = np.zeros(len(grid_df), dtype=np.float32)

    if len(coords) > 0:
        tree = cKDTree(grid_df[["lat", "lon"]].to_numpy())
        dists, idxs = tree.query(coords, k=1)
        valid = dists <= 0.045
        for idx in idxs[valid]:
            gt_cnt[idx] += 1.0

    return pd.DataFrame({"sel_id": grid_df["sel_id"].to_numpy(), "gt_cnt": gt_cnt})


def _fetch_firms_raw(bbox: tuple, map_key: str, days: int = 5):
    days_valid = int(np.clip(days, 1, 5))
    lon_min, lat_min, lon_max, lat_max = bbox
    area = f"{lon_min:.3f},{lat_min:.3f},{lon_max:.3f},{lat_max:.3f}"
    sources = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]

    def _one_src(src):
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{src}/{area}/{days_valid}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        if "Invalid" not in resp.text and len(resp.text.strip()) >= 20:
            return pd.read_csv(io.StringIO(resp.text))
        return None

    dfs = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_one_src, sources):
            if res is not None:
                dfs.append(res)

    if not dfs:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date"])
    return pd.concat(dfs, ignore_index=True)


# ==============================================================================
# 4. PERAKITAN FITUR GRID LEGACY & NATIVE KECAMATAN v13.1
# ==============================================================================
def buat_matriks_tetangga(grid_df: pd.DataFrame, radius: int = 1, exclude_inner: int = 0):
    n_cells = len(grid_df)
    c2i = {(r.i_lat, r.i_lon): idx for idx, r in enumerate(grid_df.itertuples())}
    rows, cols = [], []
    for idx, r in enumerate(grid_df.itertuples()):
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                cheb = max(abs(di), abs(dj))
                if cheb <= exclude_inner or cheb > radius:
                    continue
                nb = c2i.get((r.i_lat + di, r.i_lon + dj))
                if nb is not None:
                    rows.append(idx)
                    cols.append(nb)
    W_sum = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_cells, n_cells))
    deg = np.asarray(W_sum.sum(axis=1)).ravel()
    inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    W_mean = csr_matrix(W_sum.multiply(inv_deg[:, None]))
    return W_sum, W_mean


def buat_matriks_arah_angin(grid_df: pd.DataFrame):
    n_cells = len(grid_df)
    c2i = {(r.i_lat, r.i_lon): idx for idx, r in enumerate(grid_df.itertuples())}
    lats = grid_df["lat"].to_numpy(dtype=np.float64)
    lons = grid_df["lon"].to_numpy(dtype=np.float64)

    dir_mats = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            rows, cols = [], []
            dx_sum, dy_sum = 0.0, 0.0
            for idx, r in enumerate(grid_df.itertuples()):
                nb = c2i.get((r.i_lat + di, r.i_lon + dj))
                if nb is not None:
                    rows.append(idx)
                    cols.append(nb)
                    dx_sum += (lons[idx] - lons[nb])
                    dy_sum += (lats[idx] - lats[nb])
            if not rows:
                continue
            norm = math.hypot(dx_sum, dy_sum)
            ux = float(dx_sum / norm) if norm > 0 else 0.0
            uy = float(dy_sum / norm) if norm > 0 else 0.0
            W_d = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_cells, n_cells))
            dir_mats.append((ux, uy, W_d))
    return dir_mats


def bangun_fitur_bersih(
    grid_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    target_week: date,
    fitur_model: list,
    cuaca_df: pd.DataFrame = None,
    firms_df: pd.DataFrame = None,
    hist_df: pd.DataFrame = None,
    era5_df: pd.DataFrame = None,
    ndmi_df: pd.DataFrame = None,
):
    df = grid_df.merge(stat_df, on="sel_id", how="left")
    if "kabupaten" not in df.columns:
        df["kabupaten"] = "Lainnya"
    else:
        df["kabupaten"] = df["kabupaten"].fillna("Lainnya").astype(str)
    num_cols_init = [c for c in df.columns if c != "kabupaten"]
    df[num_cols_init] = df[num_cols_init].fillna(0.0)
    n_cells = len(df)
    W1_sum, W1_mean = buat_matriks_tetangga(grid_df, radius=1, exclude_inner=0)
    W2_sum, W2_mean = buat_matriks_tetangga(grid_df, radius=2, exclude_inner=1)
    dir_mats = buat_matriks_arah_angin(grid_df)

    if cuaca_df is not None and len(cuaca_df) > 0:
        df = df.merge(cuaca_df, on="sel_id", how="left").fillna(0.0)
    else:
        df["rain_lag0"], df["rain_4w"], df["rain_9w"], df["rain_13w"], df["dry_4w"] = 35.0, 140.0, 315.0, 455.0, 12.0

    if hist_df is not None and len(hist_df) > 0:
        df = df.merge(hist_df, on="sel_id", how="left").fillna(0.0)
    else:
        for c, v in [
            ("hist_cnt_lag0", 0.0), ("cnt_lag1", 0.0), ("cnt_lag2", 0.0), ("cnt_lag3", 0.0),
            ("hist_cnt_sum4", 0.0), ("cnt_sum8", 0.0), ("cnt_sum13", 0.0), ("cnt_sum26", 0.0),
            ("weeks_since", 52.0), ("consec_from_lag1", 0.0), ("hist_rate_2016", 0.0),
            ("hist_rate_104w", 0.0), ("hist_rate_ewma", 0.0),
        ]:
            df[c] = v

    live_cnt = np.zeros(n_cells, dtype=np.float32)
    if firms_df is not None and len(firms_df) > 0:
        tree = cKDTree(df[["lat", "lon"]].to_numpy())
        dists, idxs = tree.query(firms_df[["latitude", "longitude"]].to_numpy(), k=1)
        valid = dists <= 0.04
        for idx in idxs[valid]:
            live_cnt[idx] += 1.0

    cnt_lag0 = np.maximum(live_cnt, df["hist_cnt_lag0"].to_numpy(dtype=np.float32))
    df["cnt_lag0"] = cnt_lag0
    hist_sum4_prev = np.maximum(0.0, df["hist_cnt_sum4"].to_numpy(dtype=np.float32) - df["hist_cnt_lag0"].to_numpy(dtype=np.float32))
    cnt_sum4 = hist_sum4_prev + cnt_lag0
    df["cnt_sum4"] = cnt_sum4
    df["cnt_sum8"] = np.maximum(df["cnt_sum8"].to_numpy(dtype=np.float32), cnt_sum4)
    df["cnt_sum13"] = np.maximum(df["cnt_sum13"].to_numpy(dtype=np.float32), df["cnt_sum8"].to_numpy(dtype=np.float32))
    df["cnt_sum26"] = np.maximum(df["cnt_sum26"].to_numpy(dtype=np.float32), df["cnt_sum13"].to_numpy(dtype=np.float32))
    df["weeks_since"] = np.where(cnt_lag0 > 0, 1.0, df["weeks_since"].to_numpy(dtype=np.float32))

    df["hist_rate_2016"] = np.where(df["hist_rate_2016"] > 0, df["hist_rate_2016"], np.where(cnt_lag0 > 0, 0.05, 0.0))
    df["hist_rate_104w"] = np.where(df["hist_rate_104w"] > 0, df["hist_rate_104w"], df["hist_rate_2016"])
    df["hist_rate_ewma"] = np.where(df["hist_rate_ewma"] > 0, df["hist_rate_ewma"], df["hist_rate_2016"])

    cnt_lag1 = df["cnt_lag1"].to_numpy(dtype=np.float32)
    nb_lag0 = W1_sum @ cnt_lag0
    nb_lag1 = W1_sum @ cnt_lag1
    df["nb_lag0"], df["nb_lag1"] = nb_lag0, nb_lag1
    df["nb_sum4"] = W1_sum @ cnt_sum4
    df["nb5_lag0"] = (W1_sum + W2_sum) @ cnt_lag0
    df["nb5_sum4"] = (W1_sum + W2_sum) @ cnt_sum4

    df["nb1_hist_mean"] = W1_mean @ df["hist_rate_2016"].to_numpy(dtype=np.float32)
    df["nb2_hist_mean"] = W2_mean @ df["hist_rate_2016"].to_numpy(dtype=np.float32)
    df["nb1_ewma_mean"] = W1_mean @ df["hist_rate_ewma"].to_numpy(dtype=np.float32)
    df["nb1_sum26_mean"] = W1_mean @ df["cnt_sum26"].to_numpy(dtype=np.float32)

    W1_indptr, W1_indices = W1_sum.indptr, W1_sum.indices
    s26 = df["cnt_sum26"].to_numpy(dtype=np.float32)
    nb1_max = np.zeros(n_cells, dtype=np.float32)
    for i in range(n_cells):
        nbs = W1_indices[W1_indptr[i]:W1_indptr[i + 1]]
        if len(nbs) > 0:
            nb1_max[i] = s26[nbs].max()
    df["nb1_sum26_max"] = nb1_max

    coords_km = np.column_stack([
        df["lat"].to_numpy() * 110.574,
        df["lon"].to_numpy() * 111.320 * np.cos(np.radians(df["lat"].mean())),
    ])
    aktif = np.flatnonzero(cnt_lag0 > 0)
    df["dist_aktif_lag0_km"] = np.minimum(cKDTree(coords_km[aktif]).query(coords_km, k=1)[0], 250.0) if len(aktif) > 0 else 250.0

    df["nb1_wc_tree"] = W1_mean @ df["wc_tree"].to_numpy(dtype=np.float32)
    df["nb1_wc_crop"] = W1_mean @ df["wc_crop"].to_numpy(dtype=np.float32)
    df["nb1_peat_ml"] = W1_mean @ df["peat_ml"].to_numpy(dtype=np.float32)
    df["edge_tree_shrub"] = df["wc_tree"] * df["wc_shrub"]
    df["edge_tree_crop"] = df["wc_tree"] * df["wc_crop"]
    df["peat_x_shrub"] = df["peat_ml"] * df["wc_shrub"]

    woy = float(target_week.isocalendar()[1])
    df["sin_woy"] = math.sin(2 * math.pi * woy / 52.1775)
    df["cos_woy"] = math.cos(2 * math.pi * woy / 52.1775)
    df["reg_cnt_per_cell_lag0"] = float(cnt_lag0.sum()) / float(n_cells)
    df["reg_act_rate_lag0"] = float((cnt_lag0 > 0).sum()) / float(n_cells)
    df["reg_cnt_per_cell_sum4"] = float(cnt_sum4.sum()) / float(n_cells)

    if era5_df is not None and len(era5_df) > 0:
        df = df.merge(era5_df, on="sel_id", how="left")
    for c, v in [
        ("vpd_lag0", 0.5), ("vpd_4w", 0.5), ("vpd_delta4w", 0.0), ("tmax_lag0", 29.5),
        ("wind_lag0", 1.5), ("u10_lag0", 0.0), ("v10_lag0", 0.0),
        ("soil_moist_lag0", 0.40), ("soil_moist_delta4w", 0.0),
    ]:
        if c not in df.columns:
            df[c] = v
        df[c] = df[c].fillna(v)

    if ndmi_df is not None and len(ndmi_df) > 0:
        df = df.merge(ndmi_df, on="sel_id", how="left")
    for c, v in [("ndmi_lag0", 0.30), ("ndmi_delta4w", 0.0)]:
        if c not in df.columns:
            df[c] = v
        df[c] = df[c].fillna(v)

    df["peat_x_vpd"] = df["peat_ml"] * df["vpd_lag0"]
    df["peat_x_dry_soil"] = df["peat_ml"] * (1.0 - np.clip(df["soil_moist_lag0"], 0.0, 1.0))
    df["shrub_x_vpd"] = df["wc_shrub"] * df["vpd_lag0"]
    df["rain_ratio_1w_13w"] = df["rain_lag0"] / (df["rain_13w"] / 13.0 + 1.0)

    consec_lag1 = df["consec_from_lag1"].to_numpy(dtype=np.float32) if "consec_from_lag1" in df.columns else np.zeros(n_cells, dtype=np.float32)
    df["consec_active_weeks"] = np.where(cnt_lag0 > 0, consec_lag1 + 1.0, 0.0).astype(np.float32)
    df["cnt_trend_1w"] = (cnt_lag0 - cnt_lag1).astype(np.float32)
    df["cnt_ratio_1w_4w"] = (cnt_lag0 / (cnt_sum4 / 4.0 + 1.0)).astype(np.float32)
    veg_fuel = (df["wc_tree"].to_numpy(dtype=np.float32) + df["wc_shrub"].to_numpy(dtype=np.float32))
    df["fuel_remaining_proxy"] = (veg_fuel * np.exp(-0.15 * df["cnt_sum13"].to_numpy(dtype=np.float32))).astype(np.float32)
    df["nb_minus_self_lag0"] = ((nb_lag0 / 8.0) - cnt_lag0).astype(np.float32)
    df["nb_growth_1w"] = (nb_lag0 - nb_lag1).astype(np.float32)

    u_lag0 = df["u10_lag0"].to_numpy(dtype=np.float32)
    v_lag0 = df["v10_lag0"].to_numpy(dtype=np.float32)
    wind_lag0 = df["wind_lag0"].to_numpy(dtype=np.float32)
    w_mag = np.hypot(u_lag0, v_lag0)
    wu = np.divide(u_lag0, w_mag, out=np.zeros_like(u_lag0), where=w_mag > 1e-4)
    wv = np.divide(v_lag0, w_mag, out=np.zeros_like(v_lag0), where=w_mag > 1e-4)

    upwind_fire = np.zeros(n_cells, dtype=np.float32)
    for ux, uy, W_d in dir_mats:
        upwind_fire += np.maximum(0.0, wu * ux + wv * uy) * (W_d @ cnt_lag0)

    df["upwind_fire_lag0"] = upwind_fire.astype(np.float32)
    df["upwind_fire_x_wind"] = (upwind_fire * wind_lag0).astype(np.float32)
    df["downwind_clear_flag"] = (upwind_fire * (cnt_lag0 == 0).astype(np.float32)).astype(np.float32)

    for c in fitur_model:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0).astype(np.float32)

    return df


PROV_ORDER_V13 = ["Riau", "Jambi", "Sumatera Selatan", "Kalimantan Barat", "Kalimantan Tengah"]


def bangun_fitur_kecamatan_v13(
    grid_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    kec_map_df: pd.DataFrame,
    prov_name: str,
    target_week: date,
    fitur_model: list,
    meta: dict,
    cuaca_df: pd.DataFrame = None,
    firms_df: pd.DataFrame = None,
    hist_week_mat: np.ndarray = None,
    era5_df: pd.DataFrame = None,
    ndmi_df: pd.DataFrame = None,
    climatology_df: pd.DataFrame = None,
    gt_df: pd.DataFrame = None,
):
    base = grid_df.merge(stat_df, on="sel_id", how="left")
    base = base.merge(kec_map_df[["sel_id", "kecamatan", "kab_gadm", "kec_key"]], on="sel_id", how="left")
    base["kecamatan"] = base["kecamatan"].fillna("Lainnya").astype(str)
    base["kab_gadm"] = base["kab_gadm"].fillna("UnknownKab").astype(str)
    base["kec_key"] = base["kec_key"].fillna("UnknownKab::Lainnya").astype(str)
    base["kabupaten"] = base["kabupaten"].fillna(base["kab_gadm"]).astype(str) if "kabupaten" in base.columns else base["kab_gadm"]

    if cuaca_df is not None and len(cuaca_df) > 0:
        base = base.merge(cuaca_df, on="sel_id", how="left")
    for c_nm, d_val in [("rain_lag0", 35.0), ("rain_4w", 140.0), ("rain_9w", 315.0), ("rain_13w", 455.0), ("dry_4w", 12.0)]:
        if c_nm not in base.columns:
            base[c_nm] = d_val
        base[c_nm] = base[c_nm].fillna(d_val).astype(np.float32)

    if era5_df is not None and len(era5_df) > 0:
        base = base.merge(era5_df, on="sel_id", how="left")
    for c_nm, d_val in [
        ("vpd_lag0", 0.5), ("vpd_4w", 0.5), ("vpd_delta4w", 0.0),
        ("tmax_lag0", 29.5), ("wind_lag0", 1.5), ("u10_lag0", 0.0), ("v10_lag0", 0.0),
        ("soil_moist_lag0", 0.40), ("soil_moist_delta4w", 0.0),
    ]:
        if c_nm not in base.columns:
            base[c_nm] = d_val
        base[c_nm] = base[c_nm].fillna(d_val).astype(np.float32)

    if ndmi_df is not None and len(ndmi_df) > 0:
        base = base.merge(ndmi_df, on="sel_id", how="left")
    for c_nm, d_val in [("ndmi_lag0", 0.30), ("ndmi_delta4w", 0.0)]:
        if c_nm not in base.columns:
            base[c_nm] = d_val
        base[c_nm] = base[c_nm].fillna(d_val).astype(np.float32)

    if gt_df is not None and len(gt_df) > 0:
        base = base.merge(gt_df, on="sel_id", how="left")
        base["gt_cnt"] = base["gt_cnt"].fillna(0.0).astype(np.float32)
    else:
        base["gt_cnt"] = np.nan

    for st_c in [
        "wc_tree", "wc_shrub", "wc_grass", "wc_crop", "wc_built",
        "wc_water", "wc_wetland", "loss_pre2016", "tree2000", "peat_ml", "elev_mean",
    ]:
        if st_c not in base.columns:
            base[st_c] = 0.0
        base[st_c] = base[st_c].fillna(0.0).astype(np.float32)

    n_cells = len(base)
    wk_c = hist_week_mat.astype(np.float32, copy=True) if (hist_week_mat is not None and hist_week_mat.shape == (104, n_cells)) else np.zeros((104, n_cells), dtype=np.float32)

    if firms_df is not None and len(firms_df) > 0:
        live_cnt = np.zeros(n_cells, dtype=np.float32)
        tree_l = cKDTree(base[["lat", "lon"]].to_numpy())
        dists, idxs = tree_l.query(firms_df[["latitude", "longitude"]].to_numpy(), k=1)
        valid = dists <= 0.04
        for idx in idxs[valid]:
            live_cnt[idx] += 1.0
        wk_c[0] = np.maximum(wk_c[0], live_cnt)

    uniq_keys = sorted(base["kec_key"].unique().tolist())
    key_to_idx = {k: i for i, k in enumerate(uniq_keys)}
    cell_k_idx = np.array([key_to_idx[k] for k in base["kec_key"]], dtype=np.int32)
    K = len(uniq_keys)
    kec_groups = [np.flatnonzero(cell_k_idx == k) for k in range(K)]
    n_cells_kec = np.array([len(g) for g in kec_groups], dtype=np.float32)

    kec_display = [str(base["kecamatan"].iloc[g[0]]) for g in kec_groups]
    kab_gadm_list = [str(base["kab_gadm"].iloc[g[0]]) for g in kec_groups]
    kab_gaul_list = [
        str(base["kabupaten"].iloc[g].mode().iloc[0]) if len(g) > 0 else kab_gadm_list[i]
        for i, g in enumerate(kec_groups)
    ]

    lats_c = base["lat"].to_numpy(dtype=np.float64)
    lons_c = base["lon"].to_numpy(dtype=np.float64)
    kec_lat = np.array([lats_c[g].mean() for g in kec_groups], dtype=np.float64)
    kec_lon = np.array([lons_c[g].mean() for g in kec_groups], dtype=np.float64)
    kec_coords_km = np.column_stack([
        kec_lat * 110.574,
        kec_lon * 111.320 * np.cos(np.radians(kec_lat.mean())),
    ])

    c2i = {(r.i_lat, r.i_lon): idx for idx, r in enumerate(base.itertuples())}
    adj_pairs = set()
    for idx, r in enumerate(base.itertuples()):
        k_src = int(cell_k_idx[idx])
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                nb = c2i.get((r.i_lat + di, r.i_lon + dj))
                if nb is not None:
                    k_dst = int(cell_k_idx[nb])
                    if k_dst != k_src:
                        adj_pairs.add((k_src, k_dst))

    rows_k = [p[0] for p in adj_pairs]
    cols_k = [p[1] for p in adj_pairs]
    W1_sum = csr_matrix((np.ones(len(rows_k), dtype=np.float32), (rows_k, cols_k)), shape=(K, K))
    deg1 = np.asarray(W1_sum.sum(axis=1)).ravel()
    W1_mean = csr_matrix(W1_sum.multiply(np.divide(1.0, deg1, out=np.zeros_like(deg1), where=deg1 > 0)[:, None]))

    A1 = (W1_sum.toarray() > 0)
    A2 = ((A1.astype(np.int32) @ A1.astype(np.int32)) > 0) & (~A1) & (~np.eye(K, dtype=bool))
    W2_sum = csr_matrix(A2.astype(np.float32))
    deg2 = np.asarray(W2_sum.sum(axis=1)).ravel()
    W2_mean = csr_matrix(W2_sum.multiply(np.divide(1.0, deg2, out=np.zeros_like(deg2), where=deg2 > 0)[:, None]))

    nb_src, nb_dst, nb_ux, nb_uy = [], [], [], []
    for k_tgt, k_nb in adj_pairs:
        dx, dy = kec_lon[k_tgt] - kec_lon[k_nb], kec_lat[k_tgt] - kec_lat[k_nb]
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            nb_src.append(k_tgt)
            nb_dst.append(k_nb)
            nb_ux.append(dx / norm)
            nb_uy.append(dy / norm)
    nb_src = np.asarray(nb_src, dtype=np.int32)
    nb_dst = np.asarray(nb_dst, dtype=np.int32)
    nb_ux = np.asarray(nb_ux, dtype=np.float32)
    nb_uy = np.asarray(nb_uy, dtype=np.float32)

    firms_wk_k = np.empty((104, K), dtype=np.float32)
    for k_i, g in enumerate(kec_groups):
        firms_wk_k[:, k_i] = wk_c[:, g].sum(axis=1)
    act_wk_k = (firms_wk_k > 0).astype(np.float32)

    cnt_lag0, cnt_lag1, cnt_lag2, cnt_lag3 = firms_wk_k[0], firms_wk_k[1], firms_wk_k[2], firms_wk_k[3]
    cnt_sum4 = firms_wk_k[0:4].sum(axis=0)
    cnt_sum8 = firms_wk_k[0:8].sum(axis=0)
    cnt_sum13 = firms_wk_k[0:13].sum(axis=0)
    cnt_sum26 = firms_wk_k[0:26].sum(axis=0)

    act_cells_lag0 = np.array([(wk_c[0, g] > 0).sum() for g in kec_groups], dtype=np.float32)
    act_frac_lag0 = act_cells_lag0 / np.maximum(n_cells_kec, 1.0)

    weeks_since = np.full(K, 104.0, dtype=np.float32)
    for w in range(104):
        weeks_since = np.where((weeks_since == 104.0) & (firms_wk_k[w] > 0), float(w + 1), weeks_since)

    consec_active = np.zeros(K, dtype=np.float32)
    still_act = np.ones(K, dtype=bool)
    for w in range(104):
        still_act &= (firms_wk_k[w] > 0)
        consec_active += still_act.astype(np.float32)
        if not still_act.any():
            break

    hist_rate_104w = act_wk_k.mean(axis=0)
    alpha = 0.15
    ewma_state = np.zeros(K, dtype=np.float32)
    ewma_log_state = np.zeros(K, dtype=np.float32)
    for w in range(103, -1, -1):
        ewma_state = alpha * act_wk_k[w] + (1.0 - alpha) * ewma_state
        ewma_log_state = alpha * np.log1p(firms_wk_k[w]) + (1.0 - alpha) * ewma_log_state

    def _agg1d(col_name: str, agg: str = "mean") -> np.ndarray:
        arr = base[col_name].to_numpy(dtype=np.float32)
        if agg == "max":
            return np.array([arr[g].max() for g in kec_groups], dtype=np.float32)
        if agg == "min":
            return np.array([arr[g].min() for g in kec_groups], dtype=np.float32)
        if agg == "sum":
            return np.array([arr[g].sum() for g in kec_groups], dtype=np.float32)
        return np.array([arr[g].mean() for g in kec_groups], dtype=np.float32)

    peat_ml_mean, peat_ml_max = _agg1d("peat_ml", "mean"), _agg1d("peat_ml", "max")
    wc_shrub_mean = _agg1d("wc_shrub", "mean")
    rain_lag0_mean, rain_lag0_min = _agg1d("rain_lag0", "mean"), _agg1d("rain_lag0", "min")
    rain_4w_mean, rain_4w_min = _agg1d("rain_4w", "mean"), _agg1d("rain_4w", "min")
    rain_9w_mean, rain_13w_mean = _agg1d("rain_9w", "mean"), _agg1d("rain_13w", "mean")
    dry_4w_mean, dry_4w_max = _agg1d("dry_4w", "mean"), _agg1d("dry_4w", "max")

    vpd_lag0_mean, vpd_lag0_max = _agg1d("vpd_lag0", "mean"), _agg1d("vpd_lag0", "max")
    vpd_4w_mean, vpd_delta4w_mean = _agg1d("vpd_4w", "mean"), _agg1d("vpd_delta4w", "mean")
    tmax_lag0_max = _agg1d("tmax_lag0", "max")
    wind_lag0_mean, wind_lag0_max = _agg1d("wind_lag0", "mean"), _agg1d("wind_lag0", "max")
    sm_lag0_min, sm_lag0_mean, sm_delta4w_mean = _agg1d("soil_moist_lag0", "min"), _agg1d("soil_moist_lag0", "mean"), _agg1d("soil_moist_delta4w", "mean")
    ndmi_lag0_min, ndmi_lag0_mean, ndmi_delta4w_mean = _agg1d("ndmi_lag0", "min"), _agg1d("ndmi_lag0", "mean"), _agg1d("ndmi_delta4w", "mean")
    u10_mean, v10_mean = _agg1d("u10_lag0", "mean"), _agg1d("v10_lag0", "mean")

    woy_int = int(target_week.isocalendar()[1])
    used_climatology = False
    vpd_base_m = np.full(K, float(np.median(vpd_lag0_mean)), dtype=np.float32)
    vpd_base_s = np.full(K, max(float(np.std(vpd_lag0_mean)), 0.15), dtype=np.float32)
    rain4_base_m = np.full(K, max(float(np.median(rain_4w_mean)), 120.0), dtype=np.float32)
    sm_base_m = np.full(K, float(np.median(sm_lag0_mean)), dtype=np.float32)
    ndmi_base_m = np.full(K, float(np.median(ndmi_lag0_mean)), dtype=np.float32)
    tmax_base_m = np.full(K, float(np.median(tmax_lag0_max)), dtype=np.float32)
    hist_rate_2016 = hist_rate_104w.copy()
    hist_rate_ss = hist_rate_104w.copy()
    hist_cnt_ss = ewma_log_state.copy()

    if climatology_df is not None and len(climatology_df) > 0:
        sub_cl = climatology_df[(climatology_df["provinsi"] == prov_name) & (climatology_df["woy"] == woy_int)]
        if len(sub_cl) == 0:
            sub_cl = climatology_df[(climatology_df["provinsi"] == prov_name) & (climatology_df["woy"] == min(woy_int, 52))]
        if len(sub_cl) > 0:
            cl_map = sub_cl.set_index("kec_key").to_dict(orient="index")
            matched = 0
            for i_k, k_key in enumerate(uniq_keys):
                row_cl = cl_map.get(k_key)
                if row_cl is not None:
                    matched += 1
                    vpd_base_m[i_k] = float(row_cl["vpd_base_mean"])
                    vpd_base_s[i_k] = float(row_cl["vpd_base_std"])
                    rain4_base_m[i_k] = float(row_cl["rain4_base_mean"])
                    sm_base_m[i_k] = float(row_cl["sm_base_mean"])
                    ndmi_base_m[i_k] = float(row_cl["ndmi_base_mean"])
                    tmax_base_m[i_k] = float(row_cl["tmax_base_mean"])
                    hist_rate_2016[i_k] = float(row_cl["hist_rate_2016_base"])
                    hist_rate_ss[i_k] = float(row_cl["hist_rate_same_season"])
                    hist_cnt_ss[i_k] = float(row_cl["hist_cnt_same_season"])
            used_climatology = matched > 0

    vpd_anom_z = (vpd_lag0_mean - vpd_base_m) / (vpd_base_s + 0.05)
    vpd_4w_anom = vpd_4w_mean - vpd_base_m
    rain_4w_anom_ratio = rain_4w_mean / (rain4_base_m + 5.0)
    sm_anom = sm_lag0_mean - sm_base_m
    ndmi_anom = ndmi_lag0_mean - ndmi_base_m
    tmax_anom = tmax_lag0_max - tmax_base_m

    nb_kec_cnt_lag0 = W1_sum @ cnt_lag0
    nb_kec_cnt_lag1 = W1_sum @ cnt_lag1
    nb_kec_cnt_sum4 = W1_sum @ cnt_sum4
    nb_kec_act_frac_lag0 = W1_mean @ (cnt_lag0 > 0).astype(np.float32)
    nb_kec_ewma_mean = W1_mean @ ewma_state

    nb2_cnt_lag0 = W2_sum @ cnt_lag0
    nb2_cnt_sum4 = W2_sum @ cnt_sum4
    nb2_act_frac = W2_mean @ (cnt_lag0 > 0).astype(np.float32)
    nb2_ewma_mean = W2_mean @ ewma_state

    uniq_kabs = sorted(set(kab_gadm_list))
    kab_groups = [np.array([i for i, kb in enumerate(kab_gadm_list) if kb == u], dtype=np.int32) for u in uniq_kabs]
    kab_act_rate = np.empty(K, dtype=np.float32)
    kab_cnt_s4 = np.empty(K, dtype=np.float32)
    kab_vpd_m = np.empty(K, dtype=np.float32)
    kab_ewma_m = np.empty(K, dtype=np.float32)
    kab_hist_m = np.empty(K, dtype=np.float32)
    act0_f = (cnt_lag0 > 0).astype(np.float32)
    for g in kab_groups:
        kab_act_rate[g] = act0_f[g].mean()
        kab_cnt_s4[g] = cnt_sum4[g].sum()
        kab_vpd_m[g] = vpd_lag0_mean[g].mean()
        kab_ewma_m[g] = ewma_state[g].mean()
        kab_hist_m[g] = hist_rate_2016[g].mean()

    wmag = np.hypot(u10_mean, v10_mean)
    wu = np.divide(u10_mean, wmag, out=np.zeros_like(u10_mean), where=wmag > 1e-4)
    wv = np.divide(v10_mean, wmag, out=np.zeros_like(v10_mean), where=wmag > 1e-4)
    upwind_k = np.zeros(K, dtype=np.float32)
    if len(nb_src) > 0:
        align = np.maximum(0.0, wu[nb_src] * nb_ux + wv[nb_src] * nb_uy)
        np.add.at(upwind_k, nb_src, align * cnt_lag0[nb_dst])

    aktif_k = np.flatnonzero(cnt_lag0 > 0)
    dist_aktif = np.minimum(cKDTree(kec_coords_km[aktif_k]).query(kec_coords_km, k=1)[0].astype(np.float32), 250.0) if len(aktif_k) > 0 else np.full(K, 250.0, dtype=np.float32)

    woy_f = float(woy_int)
    sin_w = math.sin(2 * math.pi * woy_f / 52.1775)
    cos_w = math.cos(2 * math.pi * woy_f / 52.1775)

    prov_id_val = PROV_ORDER_V13.index(prov_name) if prov_name in PROV_ORDER_V13 else 0
    kab_cats = meta.get("kab_categories", [])
    kab_cat_map = {str(nm): idx for idx, nm in enumerate(kab_cats)}
    kab_id_arr = np.array([kab_cat_map.get(f"{prov_name}::{kb}", -1) for kb in kab_gadm_list], dtype=np.int32)

    has_gt_local = gt_df is not None and len(gt_df) > 0
    gt_cnt_kec = _agg1d("gt_cnt", "sum") if has_gt_local else np.full(K, np.nan, dtype=np.float32)
    gt_cells_kec = (
        np.array([(base["gt_cnt"].to_numpy()[g] > 0).sum() for g in kec_groups], dtype=np.int32)
        if has_gt_local else np.zeros(K, dtype=np.int32)
    )

    kec_df = pd.DataFrame({
        "kec_key": uniq_keys,
        "kecamatan": kec_display,
        "kab_gadm": kab_gadm_list,
        "kabupaten": kab_gaul_list,
        "lat": kec_lat.astype(np.float32),
        "lon": kec_lon.astype(np.float32),
        "gt_cnt": gt_cnt_kec,
        "gt_cells": gt_cells_kec,
        "n_cells": n_cells_kec,
        "wc_tree_mean": _agg1d("wc_tree", "mean"),
        "wc_shrub_mean": wc_shrub_mean,
        "wc_grass_mean": _agg1d("wc_grass", "mean"),
        "wc_crop_mean": _agg1d("wc_crop", "mean"),
        "wc_built_mean": _agg1d("wc_built", "mean"),
        "wc_water_mean": _agg1d("wc_water", "mean"),
        "wc_wetland_mean": _agg1d("wc_wetland", "mean"),
        "loss_pre2016_mean": _agg1d("loss_pre2016", "mean"),
        "tree2000_mean": _agg1d("tree2000", "mean"),
        "peat_ml_mean": peat_ml_mean,
        "peat_ml_max": peat_ml_max,
        "elev_mean": _agg1d("elev_mean", "mean"),
        "peat_x_shrub_mean": peat_ml_mean * wc_shrub_mean,
        "rain_lag0_mean": rain_lag0_mean,
        "rain_lag0_min": rain_lag0_min,
        "rain_4w_mean": rain_4w_mean,
        "rain_4w_min": rain_4w_min,
        "rain_9w_mean": rain_9w_mean,
        "rain_13w_mean": rain_13w_mean,
        "dry_4w_mean": dry_4w_mean,
        "dry_4w_max": dry_4w_max,
        "rain_ratio_1w_13w": rain_lag0_mean / (rain_13w_mean / 13.0 + 1.0),
        "vpd_lag0_mean": vpd_lag0_mean,
        "vpd_lag0_max": vpd_lag0_max,
        "vpd_4w_mean": vpd_4w_mean,
        "vpd_delta4w_mean": vpd_delta4w_mean,
        "tmax_lag0_max": tmax_lag0_max,
        "wind_lag0_mean": wind_lag0_mean,
        "wind_lag0_max": wind_lag0_max,
        "soil_moist_
