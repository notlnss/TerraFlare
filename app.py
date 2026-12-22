import io
import json
import math
import time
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
# 1. LOADER MODEL (AUTO-DETECT v13.1 / v13 / v12d..v10.6) & KALIBRATOR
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

    # 1) Cek bundel multi-model ensemble TerraFlare v13.1 terlebih dahulu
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

    # 2) Bundel single-model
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
    """Menerapkan kalibrator probabilitas pure-JSON (Beta / Platt / Isotonic / Raw)."""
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


@st.cache_data(ttl=86400, show_spinner=False)
def load_local_archive_meta(data_dir: str = "data") -> dict:
    p = Path(data_dir) / "archive_meta.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@st.cache_data(ttl=86400, show_spinner=False)
def load_local_static_5prov(nama_provinsi: str, data_dir: str = "data"):
    """Memuat grid daratan, fitur statis lahan, dan pemetaan Kecamatan 5 provinsi dari arsip lokal."""
    p = Path(data_dir) / "static_grid_5prov.parquet"
    if not p.exists():
        return None, None, None
    try:
        df_all = pd.read_parquet(p)
        df = df_all[df_all["provinsi"] == nama_provinsi].sort_values("sel_id").reset_index(drop=True)
        if len(df) == 0:
            return None, None, None
        grid_cols = ["sel_id", "i_lat", "i_lon", "lat", "lon", "kabupaten"]
        kec_cols = ["sel_id", "kecamatan", "kab_gadm", "kec_key"]
        exclude_stat = {"provinsi", "i_lat", "i_lon", "lat", "lon", "kabupaten", "kecamatan", "kab_gadm", "kec_key"}
        stat_cols = [c for c in df.columns if c not in exclude_stat]
        grid_df = df[grid_cols].copy()
        stat_df = df[stat_cols].copy()
        kec_map_df = df[kec_cols].copy() if all(c in df.columns for c in kec_cols) else None
        return grid_df, stat_df, kec_map_df
    except Exception:
        return None, None, None


@st.cache_data(ttl=86400, show_spinner=False)
def load_local_kabupaten_geojson(nama_provinsi: str, data_dir: str = "data"):
    """Memuat poligon Kabupaten/Kota (GAUL L2) dari arsip lokal tanpa memanggil GEE."""
    base = Path(data_dir)
    zip_p = base / "kabupaten_geojson_5prov.json.zip"
    json_p = base / "kabupaten_geojson_5prov.json"
    try:
        if zip_p.exists():
            with zipfile.ZipFile(zip_p, "r") as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".json")]
                if names:
                    all_gj = json.loads(zf.read(names[0]).decode("utf-8"))
                    return all_gj.get(nama_provinsi)
        elif json_p.exists():
            all_gj = json.loads(json_p.read_text(encoding="utf-8"))
            return all_gj.get(nama_provinsi)
    except Exception:
        return None
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def load_local_firms_daily(nama_provinsi: str, data_dir: str = "data"):
    """Memuat arsip sparse FIRMS harian (cnt > 0) untuk 1 provinsi dari file parquet lokal."""
    p = Path(data_dir) / "firms_daily_archive.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
        sub = df[df["provinsi"] == nama_provinsi][["sel_id", "date", "cnt"]].copy()
        if len(sub) > 0:
            sub["date"] = pd.to_datetime(sub["date"]).dt.date
            sub["sel_id"] = sub["sel_id"].astype(np.int32)
            sub["cnt"] = sub["cnt"].astype(np.float32)
        return sub.reset_index(drop=True)
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def build_kecamatan_geojson_from_keys(nama_provinsi: str, kec_keys_tuple: tuple):
    """
    Menyaring poligon Kecamatan (GADM 4.1 ADM3) secara instan berdasarkan daftar `kec_key`
    yang sudah tersimpan di `static_grid_5prov.parquet` (0 ray-casting, <0.1 detik).
    """
    full_gj = _download_idn_adm3_geoboundaries()
    valid_keys = set(kec_keys_tuple)
    prov_features = []
    for feat in full_gj.get("features", []):
        props = feat.get("properties", {})
        k_name = str(props.get("NAME_3") or props.get("shapeName") or props.get("ADM3_NAME") or "").strip()
        k2_name = str(props.get("NAME_2") or "UnknownKab").strip()
        if not k_name:
            continue
        k_key = f"{k2_name}::{k_name}"
        if k_key in valid_keys:
            prov_features.append({
                "type": "Feature",
                "geometry": feat.get("geometry"),
                "properties": {"KECAMATAN": k_name, "KAB_GADM": k2_name, "KEC_KEY": k_key},
            })
    return {"type": "FeatureCollection", "features": prov_features}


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


def _gee_get_info_retry(ee_obj, max_retries: int = 4, base_sleep: float = 1.5):
    last_err = None
    for attempt in range(max_retries):
        try:
            return ee_obj.getInfo()
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(base_sleep * (2 ** attempt))
    raise last_err


def _fetch_latest_dates_gee(grid_df: pd.DataFrame, need_chirps: bool, need_era5: bool, need_ndmi: bool) -> dict:
    """Menggabungkan cek tanggal terbaru CHIRPS, ERA5-Land, dan MODIS NDMI menjadi 1 request .getInfo()."""
    out = {"chirps": None, "era5": None, "modis": None}
    req = {}
    if need_chirps:
        req["chirps"] = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .select("precipitation")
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
        bbox = ee.Geometry.Rectangle([
            float(grid_df["lon"].min()) - 0.1,
            float(grid_df["lat"].min()) - 0.1,
            float(grid_df["lon"].max()) + 0.1,
            float(grid_df["lat"].max()) + 0.1,
        ])
        req["modis"] = (
            ee.ImageCollection("MODIS/061/MOD09A1")
            .filterBounds(bbox)
            .limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
        )
    if not req:
        return out
    try:
        info = _gee_get_info_retry(ee.Dictionary(req))
        for k, ms in info.items():
            if ms is not None:
                d_utc = datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).date()
                out[k] = (d_utc + timedelta(days=7)) if k == "modis" else d_utc
    except Exception:
        pass
    return out


def _fetch_chirps_raw(grid_df: pd.DataFrame, target_week: date, latest_date: date = None, batch_size: int = 1500):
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
    for start in range(0, len(all_polys), batch_size):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
        sampled = _gee_get_info_retry(
            _strip_geometry_fc(
                stack.reduceRegions(
                    collection=chunk_fc,
                    reducer=ee.Reducer.mean(),
                    scale=5550,
                    tileScale=8,
                )
            )
        )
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


def _fetch_era5_raw(grid_df: pd.DataFrame, target_week: date, latest_date: date = None, batch_size: int = 1500):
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

    for start in range(0, len(all_polys), batch_size):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
        sampled = _gee_get_info_retry(
            _strip_geometry_fc(
                stack.reduceRegions(
                    collection=chunk_fc,
                    reducer=ee.Reducer.mean(),
                    scale=11132,
                    tileScale=8,
                )
            )
        )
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


def _fetch_modis_ndmi_raw(grid_df: pd.DataFrame, target_week: date, latest_date: date = None, batch_size: int = 1500):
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

    for start in range(0, len(all_polys), batch_size):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
        sampled = _gee_get_info_retry(
            _strip_geometry_fc(
                stack.reduceRegions(
                    collection=chunk_fc,
                    reducer=ee.Reducer.mean(),
                    scale=1000,
                    tileScale=8,
                )
            )
        )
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


def _fetch_firms_daily_delta_gee(grid_df: pd.DataFrame, start_d: date, end_d: date, batch_size: int = 1500) -> pd.DataFrame:
    """Menarik HANYA delta harian FIRMS [start_d, end_d] yang belum ada di arsip lokal."""
    if start_d > end_d:
        return pd.DataFrame(columns=["sel_id", "date", "cnt"])

    bbox = ee.Geometry.Rectangle([
        float(grid_df["lon"].min()) - 0.1,
        float(grid_df["lat"].min()) - 0.1,
        float(grid_df["lon"].max()) + 0.1,
        float(grid_df["lat"].max()) + 0.1,
    ])
    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)
    zero_band = ee.Image.constant(0).toInt16().rename("det")

    rows = []
    cur = start_d
    while cur <= end_d:
        nxt = min(cur + timedelta(days=29), end_d)
        firms_ic = (
            ee.ImageCollection("FIRMS")
            .filterBounds(bbox)
            .filterDate(str(cur), str(nxt + timedelta(days=1)))
            .select("T21")
        )
        n_days = (nxt - cur).days + 1
        band_imgs, band_dates = [], []
        for off in range(n_days):
            d_i = cur + timedelta(days=off)
            bn = f"d_{off}"
            sub_ic = (
                firms_ic.filterDate(str(d_i), str(d_i + timedelta(days=1)))
                .map(lambda img: img.gt(0).toInt16().rename("det"))
            )
            band_imgs.append(sub_ic.merge(ee.ImageCollection([zero_band])).sum().toInt16().rename(bn))
            band_dates.append((bn, d_i))

        stack = ee.Image.cat(band_imgs)
        for start in range(0, len(all_polys), batch_size):
            chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
            sampled = _gee_get_info_retry(
                _strip_geometry_fc(
                    stack.reduceRegions(
                        collection=chunk_fc,
                        reducer=ee.Reducer.sum().unweighted(),
                        scale=1000,
                        tileScale=8,
                    )
                )
            )
            for feat in sampled.get("features", []):
                props = feat.get("properties", {})
                sid = props.get("sel_id")
                if sid is None:
                    continue
                sid_i = int(sid)
                for bn, d_obj in band_dates:
                    val = props.get(bn)
                    if val is not None and float(val) > 0:
                        rows.append((sid_i, d_obj, float(val)))
        cur = nxt + timedelta(days=1)

    if not rows:
        return pd.DataFrame(columns=["sel_id", "date", "cnt"])
    return pd.DataFrame(rows, columns=["sel_id", "date", "cnt"])


def _assemble_history_from_week_vals(grid_df: pd.DataFrame, week_vals: dict, return_weekly_matrix: bool = False):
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


def _build_history_hybrid_raw(
    grid_df: pd.DataFrame,
    target_week: date,
    firms_daily_df: pd.DataFrame,
    arch_start: date,
    arch_end: date,
    ok_gee: bool,
    return_weekly_matrix: bool = False,
):
    """
    Membangun histori 104 minggu dari arsip harian lokal (`firms_daily_archive.parquet`)
    + hanya menarik delta hari yang belum tercakup dari GEE (100% identik secara matematis).
    """
    obs_end = target_week - timedelta(days=1)
    obs_start = obs_end - timedelta(days=727)

    # Jika arsip lokal tidak ada, fallback penuh ke GEE 104 minggu
    if firms_daily_df is None or arch_start is None or arch_end is None:
        if not ok_gee:
            return None, None, "no_source"
        return _fetch_history_hotspots_gee_raw(grid_df, target_week, return_weekly_matrix)

    # Cek celah tanggal di luar arsip lokal
    missing_before = (obs_start, min(obs_end, arch_start - timedelta(days=1))) if obs_start < arch_start else None
    missing_after = (max(obs_start, arch_end + timedelta(days=1)), obs_end) if obs_end > arch_end else None

    total_missing_days = 0
    if missing_before and missing_before[0] <= missing_before[1]:
        total_missing_days += (missing_before[1] - missing_before[0]).days + 1
    if missing_after and missing_after[0] <= missing_after[1]:
        total_missing_days += (missing_after[1] - missing_after[0]).days + 1

    # Jika celah terlalu panjang (> 300 hari), lebih hemat fallback ke agregasi mingguan GEE langsung
    if total_missing_days > 300 and ok_gee:
        return _fetch_history_hotspots_gee_raw(grid_df, target_week, return_weekly_matrix)

    parts = []
    if len(firms_daily_df) > 0:
        mask = (firms_daily_df["date"] >= obs_start) & (firms_daily_df["date"] <= obs_end)
        if mask.any():
            parts.append(firms_daily_df.loc[mask, ["sel_id", "date", "cnt"]])

    delta_days_fetched = 0
    if ok_gee:
        if missing_before and missing_before[0] <= missing_before[1]:
            d_pre = _fetch_firms_daily_delta_gee(grid_df, missing_before[0], missing_before[1])
            delta_days_fetched += (missing_before[1] - missing_before[0]).days + 1
            if len(d_pre) > 0:
                parts.append(d_pre)
        if missing_after and missing_after[0] <= missing_after[1]:
            d_post = _fetch_firms_daily_delta_gee(grid_df, missing_after[0], missing_after[1])
            delta_days_fetched += (missing_after[1] - missing_after[0]).days + 1
            if len(d_post) > 0:
                parts.append(d_post)

    n_cells = len(grid_df)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
    week_vals = {w: np.zeros(n_cells, dtype=np.float32) for w in range(104)}

    if parts:
        combined = pd.concat(parts, ignore_index=True)
        for r in combined.itertuples(index=False):
            pos = id_to_pos.get(int(r.sel_id))
            if pos is None:
                continue
            day_diff = (obs_end - r.date).days
            if 0 <= day_diff < 728:
                week_vals[day_diff // 7][pos] += float(r.cnt)

    out_df, week_mat = _assemble_history_from_week_vals(grid_df, week_vals, return_weekly_matrix)
    src_note = (
        f"arsip lokal + delta GEE ({delta_days_fetched} hari)"
        if delta_days_fetched > 0
        else "100% arsip lokal (0 request GEE)"
    )
    return out_df, week_mat, src_note


def _fetch_history_hotspots_gee_raw(grid_df: pd.DataFrame, target_week: date, return_weekly_matrix: bool = False):
    obs_end = target_week - timedelta(days=1)
    obs_start_104w = obs_end - timedelta(days=728)
    bbox = ee.Geometry.Rectangle([
        float(grid_df["lon"].min()) - 0.1,
        float(grid_df["lat"].min()) - 0.1,
        float(grid_df["lon"].max()) + 0.1,
        float(grid_df["lat"].max()) + 0.1,
    ])
    firms_ic = (
        ee.ImageCollection("FIRMS")
        .filterBounds(bbox)
        .filterDate(str(obs_start_104w), str(obs_end + timedelta(days=1)))
        .select("T21")
    )
    zero_band = ee.Image.constant(0).toInt16().rename("det")
    week_images = []
    for w in range(104):
        w_end = obs_end - timedelta(days=w * 7)
        w_start = w_end - timedelta(days=6)
        sub_ic = (
            firms_ic.filterDate(str(w_start), str(w_end + timedelta(days=1)))
            .map(lambda img: img.gt(0).toInt16().rename("det"))
        )
        week_images.append(sub_ic.merge(ee.ImageCollection([zero_band])).sum().toInt16().rename(f"w_{w}"))

    n_cells = len(grid_df)
    week_vals = {w: np.zeros(n_cells, dtype=np.float32) for w in range(104)}
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
    all_polys = _build_cell_polygons(grid_df, step_deg=0.05)

    for block_start in range(0, 104, 26):
        block_img = ee.Image.cat(week_images[block_start:block_start + 26])
        for start in range(0, len(all_polys), 1500):
            chunk_fc = ee.FeatureCollection(all_polys[start:start + 1500])
            sampled = _gee_get_info_retry(
                _strip_geometry_fc(
                    block_img.reduceRegions(
                        collection=chunk_fc,
                        reducer=ee.Reducer.sum().unweighted(),
                        scale=1000,
                        tileScale=8,
                    )
                )
            )
            for feat in sampled.get("features", []):
                props = feat.get("properties", {})
                sid = props.get("sel_id")
                if sid is None or int(sid) not in id_to_pos:
                    continue
                pos = id_to_pos[int(sid)]
                for w in range(block_start, block_start + 26):
                    week_vals[w][pos] = float(props.get(f"w_{w}") or 0.0)

    out_df, week_mat = _assemble_history_from_week_vals(grid_df, week_vals, return_weekly_matrix)
    return out_df, week_mat, "GEE penuh (104 minggu)"


def _build_gt_hybrid_raw(
    grid_df: pd.DataFrame,
    target_week: date,
    horizon_days: int,
    firms_daily_df: pd.DataFrame,
    arch_start: date,
    arch_end: date,
    ok_gee: bool,
):
    """Membangun Ground Truth dari arsip lokal bila seluruh jendela target tercakup, jika tidak tarik dari GEE."""
    t_start = target_week
    t_end = target_week + timedelta(days=int(horizon_days) - 1)

    if (
        firms_daily_df is not None
        and arch_start is not None
        and arch_end is not None
        and t_start >= arch_start
        and t_end <= arch_end
    ):
        gt_arr = np.zeros(len(grid_df), dtype=np.float32)
        if len(firms_daily_df) > 0:
            sub = firms_daily_df[(firms_daily_df["date"] >= t_start) & (firms_daily_df["date"] <= t_end)]
            if len(sub) > 0:
                id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(grid_df.itertuples())}
                for r in sub.itertuples(index=False):
                    pos = id_to_pos.get(int(r.sel_id))
                    if pos is not None:
                        gt_arr[pos] += float(r.cnt)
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
        sampled = _gee_get_info_retry(
            _strip_geometry_fc(
                gt_img.reduceRegions(
                    collection=chunk_fc,
                    reducer=ee.Reducer.sum().unweighted(),
                    scale=1000,
                    tileScale=8,
                )
            )
        )
        for f in sampled.get("features", []):
            p = f.get("properties", {})
            if "sel_id" in p:
                val = p.get("gt_cnt") if p.get("gt_cnt") is not None else p.get("sum")
                recs.append({"sel_id": int(p["sel_id"]), "gt_cnt": float(val or 0.0)})
    return pd.DataFrame(recs), "GEE FIRMS (Poligon 1 km)"


def _fetch_firms_hotspots_raw(bbox: tuple, map_key: str, days: int = 5):
    days_valid = int(np.clip(days, 1, 5))
    lon_min, lat_min, lon_max, lat_max = bbox
    area = f"{lon_min:.3f},{lat_min:.3f},{lon_max:.3f},{lat_max:.3f}"
    sources = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]

    def _get_one(src):
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{src}/{area}/{days_valid}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        if "Invalid" not in resp.text and len(resp.text.strip()) >= 20:
            return pd.read_csv(io.StringIO(resp.text))
        return None

    dfs = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_get_one, sources):
            if res is not None:
                dfs.append(res)
    if not dfs:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date"])
    return pd.concat(dfs, ignore_index=True)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_dynamic_bundle_parallel(
    wilayah: str,
    target_week: date,
    _grid_df: pd.DataFrame,
    use_gee: bool,
    use_v11_weather_gee: bool,
    use_hist_gee: bool,
    use_firms: bool,
    firms_key: str,
    need_gt_auto: bool,
    horizon_days: int,
    is_kec_native: bool,
    ok_gee: bool,
    cache_ver: str,
):
    """
    Orkestrator paralel (ThreadPoolExecutor, 4 worker) untuk menarik seluruh data dinamis
    secara bersamaan + memanfaatkan arsip harian lokal FIRMS.
    Tidak memanggil st.* di dalam worker thread agar 100% aman di Streamlit Cloud.
    """
    out = {
        "cuaca_df": None, "chirps_eff_date": None,
        "era5_df": None, "era5_eff_date": None,
        "ndmi_df": None, "ndmi_eff_date": None,
        "hist_df": None, "hist_week_mat": None, "hist_note": "",
        "firms_df": None,
        "gt_df": None, "gt_label_src": "",
        "warnings": [],
    }

    # Muat arsip FIRMS lokal di main thread (cache_data aman di sini)
    arch_meta = load_local_archive_meta("data")
    firms_daily_df = load_local_firms_daily(wilayah, "data")
    arch_start = date.fromisoformat(arch_meta["firms_start_date"]) if arch_meta.get("firms_start_date") else None
    arch_end = date.fromisoformat(arch_meta["firms_end_date"]) if arch_meta.get("firms_end_date") else None

    # 1 kali panggilan GEE untuk mengecek tanggal terbaru CHIRPS, ERA5, MODIS bersamaan
    latest_dates = {"chirps": None, "era5": None, "modis": None}
    if ok_gee and (use_gee or use_v11_weather_gee):
        latest_dates = _fetch_latest_dates_gee(
            _grid_df,
            need_chirps=use_gee,
            need_era5=use_v11_weather_gee,
            need_ndmi=use_v11_weather_gee,
        )

    bbox = (
        float(_grid_df["lon"].min()),
        float(_grid_df["lat"].min()),
        float(_grid_df["lon"].max()),
        float(_grid_df["lat"].max()),
    )

    futs = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        if use_gee and ok_gee:
            futs["chirps"] = ex.submit(_fetch_chirps_raw, _grid_df, target_week, latest_dates["chirps"])
        if use_v11_weather_gee and ok_gee:
            futs["era5"] = ex.submit(_fetch_era5_raw, _grid_df, target_week, latest_dates["era5"])
            futs["ndmi"] = ex.submit(_fetch_modis_ndmi_raw, _grid_df, target_week, latest_dates["modis"])
        if use_hist_gee and (ok_gee or firms_daily_df is not None):
            futs["hist"] = ex.submit(
                _build_history_hybrid_raw,
                _grid_df, target_week, firms_daily_df, arch_start, arch_end, ok_gee, is_kec_native
            )
        if use_firms and firms_key:
            futs["firms"] = ex.submit(_fetch_firms_hotspots_raw, bbox, firms_key, 5)
        if need_gt_auto:
            futs["gt"] = ex.submit(
                _build_gt_hybrid_raw,
                _grid_df, target_week, horizon_days, firms_daily_df, arch_start, arch_end, ok_gee
            )

        for key, fut in futs.items():
            try:
                res = fut.result()
                if key == "chirps":
                    out["cuaca_df"], out["chirps_eff_date"] = res
                elif key == "era5":
                    out["era5_df"], out["era5_eff_date"] = res
                elif key == "ndmi":
                    out["ndmi_df"], out["ndmi_eff_date"] = res
                elif key == "hist":
                    out["hist_df"], out["hist_week_mat"], out["hist_note"] = res
                elif key == "firms":
                    out["firms_df"] = res
                elif key == "gt":
                    out["gt_df"], out["gt_label_src"] = res
            except Exception as e:
                out["warnings"].append((key, str(e)))

    return out


# ==============================================================================
# 3. GRID & FITUR STATIS ASLI DARI GEE + BATAS KECAMATAN GADM 4.1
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
    wc_tree = wc.eq(10).rename("wc_tree")
    wc_shrub = wc.eq(20).rename("wc_shrub")
    wc_grass = wc.eq(30).rename("wc_grass")
    wc_crop = wc.eq(40).rename("wc_crop")
    wc_built = wc.eq(50).rename("wc_built")
    wc_bare = wc.eq(60).rename("wc_bare")
    wc_water = wc.eq(80).rename("wc_water")
    wc_wetland = wc.eq(90).rename("wc_wetland")
    wc_mangrove = wc.eq(95).rename("wc_mangrove")

    hansen = ee.Image("UMD/hansen/global_forest_change_2024_v1_12")
    tree2000 = hansen.select("treecover2000").divide(100.0).unmask(0).rename("tree2000")
    loss_pre2016 = (
        hansen.select("lossyear")
        .gt(0)
        .And(hansen.select("lossyear").lte(15))
        .unmask(0)
        .rename("loss_pre2016")
    )

    frac_stack = ee.Image.cat([
        wc_tree, wc_shrub, wc_grass, wc_crop, wc_built,
        wc_bare, wc_water, wc_wetland, wc_mangrove,
        tree2000, loss_pre2016,
    ]).unmask(0).toFloat()

    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation").unmask(0).toFloat()
    elev_reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)

    frac_by_id = {}
    elev_by_id = {}
    batch_size = 500
    for start in range(0, len(ee_polys), batch_size):
        chunk_fc = ee.FeatureCollection(ee_polys[start:start + batch_size])

        frac_res = _strip_geometry_fc(
            frac_stack.reduceRegions(
                collection=chunk_fc,
                reducer=ee.Reducer.mean(),
                scale=100,
                tileScale=8,
            )
        ).getInfo()
        for f in frac_res.get("features", []):
            fp = f.get("properties", {})
            if "sel_id" in fp:
                frac_by_id[int(fp["sel_id"])] = fp

        elev_res = _strip_geometry_fc(
            srtm.reduceRegions(
                collection=chunk_fc,
                reducer=elev_reducer,
                scale=100,
                tileScale=8,
            )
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
    """
    Memuat GeoJSON batas Kecamatan Indonesia (GADM 4.1 Level 3):
    1) Prioritas: file lokal di repo (data/ atau artifacts_v13_1/) agar 100% bebas timeout/404
    2) Fallback: unduh langsung dari GADM 4.1 dengan User-Agent & retry
    """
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
        "Simpan file `gadm41_IDN_3.json.zip` di folder `data/` pada repo GitHub agar berjalan lokal tanpa tergantung server UC Davis."
    )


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


@st.cache_data(ttl=3600)
def fetch_chirps_gee(_grid_df: pd.DataFrame, target_week: date, cache_key: str):
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    obs_end_incl = target_week - timedelta(days=1)

    eff_end_incl = obs_end_incl
    try:
        latest_ms = (
            chirps.limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
            .getInfo()
        )
        if latest_ms is not None:
            latest_chirps_date = datetime.fromtimestamp(
                float(latest_ms) / 1000.0, tz=timezone.utc
            ).date()
            eff_end_incl = min(obs_end_incl, latest_chirps_date)
    except Exception:
        eff_end_incl = obs_end_incl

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
    all_polys = _build_cell_polygons(_grid_df, step_deg=0.05)

    recs = []
    batch_size = 1000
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


@st.cache_data(ttl=3600)
def fetch_era5_fire_weather_gee(_grid_df: pd.DataFrame, target_week: date, cache_key: str):
    era5_all = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select([
        "temperature_2m",
        "temperature_2m_max",
        "dewpoint_temperature_2m",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
        "volumetric_soil_water_layer_1",
    ])
    obs_end_incl = target_week - timedelta(days=1)

    eff_end_incl = obs_end_incl
    try:
        latest_ms = (
            era5_all.limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
            .getInfo()
        )
        if latest_ms is not None:
            latest_era5_date = datetime.fromtimestamp(
                float(latest_ms) / 1000.0, tz=timezone.utc
            ).date()
            eff_end_incl = min(obs_end_incl, latest_era5_date)
    except Exception:
        eff_end_incl = obs_end_incl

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
    all_polys = _build_cell_polygons(_grid_df, step_deg=0.05)
    n_cells = len(_grid_df)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(_grid_df.itertuples())}

    vpd_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    tmax_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    wind_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    sm_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    u10_m = np.full((n_cells, 5), np.nan, dtype=np.float32)
    v10_m = np.full((n_cells, 5), np.nan, dtype=np.float32)

    for start in range(0, len(all_polys), 1000):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + 1000])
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
        "sel_id": _grid_df["sel_id"].to_numpy(),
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


@st.cache_data(ttl=3600)
def fetch_modis_ndmi_gee(_grid_df: pd.DataFrame, target_week: date, cache_key: str):
    bbox = ee.Geometry.Rectangle([
        float(_grid_df["lon"].min()) - 0.1,
        float(_grid_df["lat"].min()) - 0.1,
        float(_grid_df["lon"].max()) + 0.1,
        float(_grid_df["lat"].max()) + 0.1,
    ])
    mod_all = (
        ee.ImageCollection("MODIS/061/MOD09A1")
        .filterBounds(bbox)
        .select(["sur_refl_b02", "sur_refl_b06", "StateQA"])
    )
    obs_end_incl = target_week - timedelta(days=1)

    eff_end_incl = obs_end_incl
    try:
        latest_ms = (
            mod_all.limit(1, "system:time_start", False)
            .first()
            .get("system:time_start")
            .getInfo()
        )
        if latest_ms is not None:
            latest_start = datetime.fromtimestamp(
                float(latest_ms) / 1000.0, tz=timezone.utc
            ).date()
            eff_end_incl = min(obs_end_incl, latest_start + timedelta(days=7))
    except Exception:
        eff_end_incl = obs_end_incl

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
    all_polys = _build_cell_polygons(_grid_df, step_deg=0.05)
    n_cells = len(_grid_df)
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(_grid_df.itertuples())}
    ndmi_m = np.full((n_cells, 5), np.nan, dtype=np.float32)

    for start in range(0, len(all_polys), 1000):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + 1000])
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
        "sel_id": _grid_df["sel_id"].to_numpy(),
        "ndmi_lag0": ndmi_m[:, 0],
        "ndmi_delta4w": ndmi_m[:, 0] - ndmi_m[:, 1:5].mean(axis=1),
    })
    return df_out, eff_end_incl


@st.cache_data(ttl=3600)
def fetch_history_hotspots_gee(_grid_df: pd.DataFrame, target_week: date, cache_key: str, return_weekly_matrix: bool = False):
    obs_end = target_week - timedelta(days=1)
    obs_start_104w = obs_end - timedelta(days=728)

    bbox = ee.Geometry.Rectangle([
        float(_grid_df["lon"].min()) - 0.1,
        float(_grid_df["lat"].min()) - 0.1,
        float(_grid_df["lon"].max()) + 0.1,
        float(_grid_df["lat"].max()) + 0.1,
    ])

    firms_ic = (
        ee.ImageCollection("FIRMS")
        .filterBounds(bbox)
        .filterDate(str(obs_start_104w), str(obs_end + timedelta(days=1)))
        .select("T21")
    )

    zero_band = ee.Image.constant(0).toInt16().rename("det")

    week_images = []
    for w in range(104):
        w_end = obs_end - timedelta(days=w * 7)
        w_start = w_end - timedelta(days=6)
        sub_ic = (
            firms_ic.filterDate(str(w_start), str(w_end + timedelta(days=1)))
            .map(lambda img: img.gt(0).toInt16().rename("det"))
        )
        safe_ic = sub_ic.merge(ee.ImageCollection([zero_band]))
        cnt_img = safe_ic.sum().toInt16().rename(f"w_{w}")
        week_images.append(cnt_img)

    n_cells = len(_grid_df)
    week_vals = {w: np.zeros(n_cells, dtype=np.float32) for w in range(104)}
    id_to_pos = {int(r.sel_id): idx for idx, r in enumerate(_grid_df.itertuples())}

    all_polys = _build_cell_polygons(_grid_df, step_deg=0.05)
    batch_size = 1000

    for block_start in range(0, 104, 26):
        block_img = ee.Image.cat(week_images[block_start:block_start + 26])
        for start in range(0, len(all_polys), batch_size):
            chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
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
                for w in range(block_start, block_start + 26):
                    week_vals[w][pos] = float(props.get(f"w_{w}") or 0.0)

    c_w0 = week_vals[0]
    c_w1 = week_vals[1]
    c_w2 = week_vals[2]
    c_w3 = week_vals[3]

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
    rate_2016 = rate_104w

    alpha = 0.15
    ewma_state = np.zeros(n_cells, dtype=np.float32)
    for w in range(103, -1, -1):
        ewma_state = alpha * act_mat[:, w] + (1.0 - alpha) * ewma_state

    out_df = pd.DataFrame({
        "sel_id": _grid_df["sel_id"].to_numpy(),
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
        "hist_rate_2016": rate_2016,
        "hist_rate_104w": rate_104w,
        "hist_rate_ewma": ewma_state,
    })
    if return_weekly_matrix:
        week_mat = np.vstack([week_vals[w] for w in range(104)]).astype(np.float32)
        return out_df, week_mat
    return out_df


@st.cache_data(ttl=3600)
def fetch_ground_truth_week_gee(_grid_df: pd.DataFrame, target_week: date, cache_key: str, horizon_days: int = 7):
    t_start = target_week
    t_end_excl = target_week + timedelta(days=int(horizon_days))

    bbox = ee.Geometry.Rectangle([
        float(_grid_df["lon"].min()) - 0.1,
        float(_grid_df["lat"].min()) - 0.1,
        float(_grid_df["lon"].max()) + 0.1,
        float(_grid_df["lat"].max()) + 0.1,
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

    all_polys = _build_cell_polygons(_grid_df, step_deg=0.05)
    recs = []
    batch_size = 1000
    for start in range(0, len(all_polys), batch_size):
        chunk_fc = ee.FeatureCollection(all_polys[start:start + batch_size])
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
                recs.append({
                    "sel_id": int(p["sel_id"]),
                    "gt_cnt": float(val or 0.0),
                })
    return pd.DataFrame(recs)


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

    return pd.DataFrame({
        "sel_id": grid_df["sel_id"].to_numpy(),
        "gt_cnt": gt_cnt,
    })


@st.cache_data(ttl=3600)
def fetch_firms_hotspots(bbox: tuple, map_key: str, days: int = 5):
    days_valid = int(np.clip(days, 1, 5))
    lon_min, lat_min, lon_max, lat_max = bbox
    area = f"{lon_min:.3f},{lat_min:.3f},{lon_max:.3f},{lat_max:.3f}"
    sources = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]

    dfs = []
    for src in sources:
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{src}/{area}/{days_valid}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        if "Invalid" not in resp.text and len(resp.text.strip()) >= 20:
            dfs.append(pd.read_csv(io.StringIO(resp.text)))

    if not dfs:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date"])
    return pd.concat(dfs, ignore_index=True)


# ==============================================================================
# 4. MATRIKS TETANGGA, ARAH ANGIN & PERAKITAN FITUR GRID (LEGACY v10.6 - v12d)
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
        df["rain_lag0"] = 35.0
        df["rain_4w"] = 140.0
        df["rain_9w"] = 315.0
        df["rain_13w"] = 455.0
        df["dry_4w"] = 12.0

    if hist_df is not None and len(hist_df) > 0:
        df = df.merge(hist_df, on="sel_id", how="left").fillna(0.0)
    else:
        df["hist_cnt_lag0"] = 0.0
        df["cnt_lag1"] = 0.0
        df["cnt_lag2"] = 0.0
        df["cnt_lag3"] = 0.0
        df["hist_cnt_sum4"] = 0.0
        df["cnt_sum8"] = 0.0
        df["cnt_sum13"] = 0.0
        df["cnt_sum26"] = 0.0
        df["weeks_since"] = 52.0
        df["consec_from_lag1"] = 0.0
        df["hist_rate_2016"] = 0.0
        df["hist_rate_104w"] = 0.0
        df["hist_rate_ewma"] = 0.0

    live_cnt = np.zeros(n_cells, dtype=np.float32)
    if firms_df is not None and len(firms_df) > 0:
        tree = cKDTree(df[["lat", "lon"]].to_numpy())
        dists, idxs = tree.query(firms_df[["latitude", "longitude"]].to_numpy(), k=1)
        valid = dists <= 0.04
        for idx in idxs[valid]:
            live_cnt[idx] += 1.0

    cnt_lag0 = np.maximum(live_cnt, df["hist_cnt_lag0"].to_numpy(dtype=np.float32))
    df["cnt_lag0"] = cnt_lag0

    hist_sum4_prev = np.maximum(
        0.0,
        df["hist_cnt_sum4"].to_numpy(dtype=np.float32) - df["hist_cnt_lag0"].to_numpy(dtype=np.float32),
    )
    cnt_sum4 = hist_sum4_prev + cnt_lag0
    df["cnt_sum4"] = cnt_sum4
    df["cnt_sum8"] = np.maximum(df["cnt_sum8"].to_numpy(dtype=np.float32), cnt_sum4)
    df["cnt_sum13"] = np.maximum(df["cnt_sum13"].to_numpy(dtype=np.float32), df["cnt_sum8"].to_numpy(dtype=np.float32))
    df["cnt_sum26"] = np.maximum(df["cnt_sum26"].to_numpy(dtype=np.float32), df["cnt_sum13"].to_numpy(dtype=np.float32))
    df["weeks_since"] = np.where(cnt_lag0 > 0, 1.0, df["weeks_since"].to_numpy(dtype=np.float32))

    df["hist_rate_2016"] = np.where(
        df["hist_rate_2016"] > 0, df["hist_rate_2016"], np.where(cnt_lag0 > 0, 0.05, 0.0)
    )
    df["hist_rate_104w"] = np.where(
        df["hist_rate_104w"] > 0, df["hist_rate_104w"], df["hist_rate_2016"]
    )
    df["hist_rate_ewma"] = np.where(
        df["hist_rate_ewma"] > 0, df["hist_rate_ewma"], df["hist_rate_2016"]
    )

    cnt_lag1 = df["cnt_lag1"].to_numpy(dtype=np.float32)
    nb_lag0 = W1_sum @ cnt_lag0
    nb_lag1 = W1_sum @ cnt_lag1
    df["nb_lag0"] = nb_lag0
    df["nb_lag1"] = nb_lag1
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
    if len(aktif) > 0:
        d_km, _ = cKDTree(coords_km[aktif]).query(coords_km, k=1)
        df["dist_aktif_lag0_km"] = np.minimum(d_km, 250.0)
    else:
        df["dist_aktif_lag0_km"] = 250.0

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
    else:
        df["vpd_lag0"] = 0.5
        df["vpd_4w"] = 0.5
        df["vpd_delta4w"] = 0.0
        df["tmax_lag0"] = 29.5
        df["wind_lag0"] = 1.5
        df["u10_lag0"] = 0.0
        df["v10_lag0"] = 0.0
        df["soil_moist_lag0"] = 0.40
        df["soil_moist_delta4w"] = 0.0

    df["vpd_lag0"] = df["vpd_lag0"].fillna(0.5)
    df["vpd_4w"] = df["vpd_4w"].fillna(0.5)
    df["vpd_delta4w"] = df["vpd_delta4w"].fillna(0.0) if "vpd_delta4w" in df.columns else 0.0
    df["tmax_lag0"] = df["tmax_lag0"].fillna(29.5)
    df["wind_lag0"] = df["wind_lag0"].fillna(1.5)
    df["u10_lag0"] = df["u10_lag0"].fillna(0.0) if "u10_lag0" in df.columns else 0.0
    df["v10_lag0"] = df["v10_lag0"].fillna(0.0) if "v10_lag0" in df.columns else 0.0
    df["soil_moist_lag0"] = df["soil_moist_lag0"].fillna(0.40)
    df["soil_moist_delta4w"] = df["soil_moist_delta4w"].fillna(0.0)

    if ndmi_df is not None and len(ndmi_df) > 0:
        df = df.merge(ndmi_df, on="sel_id", how="left")
    else:
        df["ndmi_lag0"] = 0.30
        df["ndmi_delta4w"] = 0.0

    df["ndmi_lag0"] = df["ndmi_lag0"].fillna(0.30)
    df["ndmi_delta4w"] = df["ndmi_delta4w"].fillna(0.0)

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
        cos_align = np.maximum(0.0, wu * ux + wv * uy)
        upwind_fire += cos_align * (W_d @ cnt_lag0)

    df["upwind_fire_lag0"] = upwind_fire.astype(np.float32)
    df["upwind_fire_x_wind"] = (upwind_fire * wind_lag0).astype(np.float32)
    df["downwind_clear_flag"] = (upwind_fire * (cnt_lag0 == 0).astype(np.float32)).astype(np.float32)

    for c in fitur_model:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0).astype(np.float32)

    return df


# ==============================================================================
# 4B. PIPELINE NATIVE KECAMATAN TerraFlare v13 / v13.1 (94 FITUR + ENSEMBLE)
# ==============================================================================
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
    if "kabupaten" not in base.columns:
        base["kabupaten"] = base["kab_gadm"]
    else:
        base["kabupaten"] = base["kabupaten"].fillna(base["kab_gadm"]).astype(str)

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
    if hist_week_mat is not None and hist_week_mat.shape == (104, n_cells):
        wk_c = hist_week_mat.astype(np.float32, copy=True)
    else:
        wk_c = np.zeros((104, n_cells), dtype=np.float32)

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

    cnt_lag0 = firms_wk_k[0]
    cnt_lag1 = firms_wk_k[1]
    cnt_lag2 = firms_wk_k[2]
    cnt_lag3 = firms_wk_k[3]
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

    peat_ml_mean = _agg1d("peat_ml", "mean")
    peat_ml_max = _agg1d("peat_ml", "max")
    wc_shrub_mean = _agg1d("wc_shrub", "mean")

    rain_lag0_mean = _agg1d("rain_lag0", "mean")
    rain_lag0_min = _agg1d("rain_lag0", "min")
    rain_4w_mean = _agg1d("rain_4w", "mean")
    rain_4w_min = _agg1d("rain_4w", "min")
    rain_9w_mean = _agg1d("rain_9w", "mean")
    rain_13w_mean = _agg1d("rain_13w", "mean")
    dry_4w_mean = _agg1d("dry_4w", "mean")
    dry_4w_max = _agg1d("dry_4w", "max")

    vpd_lag0_mean = _agg1d("vpd_lag0", "mean")
    vpd_lag0_max = _agg1d("vpd_lag0", "max")
    vpd_4w_mean = _agg1d("vpd_4w", "mean")
    vpd_delta4w_mean = _agg1d("vpd_delta4w", "mean")
    tmax_lag0_max = _agg1d("tmax_lag0", "max")
    wind_lag0_mean = _agg1d("wind_lag0", "mean")
    wind_lag0_max = _agg1d("wind_lag0", "max")
    sm_lag0_min = _agg1d("soil_moist_lag0", "min")
    sm_lag0_mean = _agg1d("soil_moist_lag0", "mean")
    sm_delta4w_mean = _agg1d("soil_moist_delta4w", "mean")
    ndmi_lag0_min = _agg1d("ndmi_lag0", "min")
    ndmi_lag0_mean = _agg1d("ndmi_lag0", "mean")
    ndmi_delta4w_mean = _agg1d("ndmi_delta4w", "mean")
    u10_mean = _agg1d("u10_lag0", "mean")
    v10_mean = _agg1d("v10_lag0", "mean")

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
        sub_cl = climatology_df[
            (climatology_df["provinsi"] == prov_name) & (climatology_df["woy"] == woy_int)
        ]
        if len(sub_cl) == 0:
            sub_cl = climatology_df[
                (climatology_df["provinsi"] == prov_name) & (climatology_df["woy"] == min(woy_int, 52))
            ]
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
    if len(aktif_k) > 0:
        d_km, _ = cKDTree(kec_coords_km[aktif_k]).query(kec_coords_km, k=1)
        dist_aktif = np.minimum(d_km.astype(np.float32), 250.0)
    else:
        dist_aktif = np.full(K, 250.0, dtype=np.float32)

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
        "soil_moist_lag0_min": sm_lag0_min,
        "soil_moist_lag0_mean": sm_lag0_mean,
        "soil_moist_delta4w_mean": sm_delta4w_mean,
        "ndmi_lag0_min": ndmi_lag0_min,
        "ndmi_lag0_mean": ndmi_lag0_mean,
        "ndmi_delta4w_mean": ndmi_delta4w_mean,
        "peat_x_vpd_max": peat_ml_max * vpd_lag0_max,
        "peat_x_dry_soil_max": peat_ml_max * (1.0 - np.clip(sm_lag0_min, 0.0, 1.0)),
        "shrub_x_vpd_max": wc_shrub_mean * vpd_lag0_max,
        "cnt_lag0": cnt_lag0,
        "cnt_lag1": cnt_lag1,
        "cnt_lag2": cnt_lag2,
        "cnt_lag3": cnt_lag3,
        "cnt_sum4": cnt_sum4,
        "cnt_sum8": cnt_sum8,
        "cnt_sum13": cnt_sum13,
        "cnt_sum26": cnt_sum26,
        "act_cells_lag0": act_cells_lag0,
        "act_frac_lag0": act_frac_lag0,
        "weeks_since": weeks_since,
        "consec_active_weeks": consec_active,
        "cnt_trend_1w": cnt_lag0 - cnt_lag1,
        "cnt_ratio_1w_4w": cnt_lag0 / (cnt_sum4 / 4.0 + 1.0),
        "hist_rate_2016": hist_rate_2016,
        "hist_rate_104w": hist_rate_104w,
        "hist_rate_ewma": ewma_state,
        "nb_kec_cnt_lag0": nb_kec_cnt_lag0,
        "nb_kec_cnt_lag1": nb_kec_cnt_lag1,
        "nb_kec_cnt_sum4": nb_kec_cnt_sum4,
        "nb_kec_act_frac_lag0": nb_kec_act_frac_lag0,
        "nb_kec_ewma_mean": nb_kec_ewma_mean,
        "nb_kec_growth_1w": nb_kec_cnt_lag0 - nb_kec_cnt_lag1,
        "dist_aktif_kec_km": dist_aktif,
        "upwind_fire_kec_lag0": upwind_k,
        "upwind_fire_x_wind_kec": upwind_k * wind_lag0_mean,
        "sin_woy": np.full(K, sin_w, dtype=np.float32),
        "cos_woy": np.full(K, cos_w, dtype=np.float32),
        "prov_act_kec_rate_lag0": np.full(K, float((cnt_lag0 > 0).sum()) / float(max(K, 1)), dtype=np.float32),
        "prov_cnt_per_kec_lag0": np.full(K, float(cnt_lag0.sum()) / float(max(K, 1)), dtype=np.float32),
        "prov_cnt_per_kec_sum4": np.full(K, float(cnt_sum4.sum()) / float(max(K, 1)), dtype=np.float32),
        "vpd_anom_z": vpd_anom_z,
        "vpd_4w_anom": vpd_4w_anom,
        "rain_4w_anom_ratio": rain_4w_anom_ratio,
        "sm_anom": sm_anom,
        "ndmi_anom": ndmi_anom,
        "tmax_anom": tmax_anom,
        "hist_rate_same_season": hist_rate_ss,
        "hist_cnt_same_season": hist_cnt_ss,
        "nb2_kec_cnt_lag0": nb2_cnt_lag0,
        "nb2_kec_cnt_sum4": nb2_cnt_sum4,
        "nb2_kec_act_frac_lag0": nb2_act_frac,
        "nb2_kec_ewma_mean": nb2_ewma_mean,
        "kab_act_rate_lag0": kab_act_rate,
        "kab_cnt_sum4": kab_cnt_s4,
        "kab_vpd_mean_lag0": kab_vpd_m,
        "kab_ewma_mean": kab_ewma_m,
        "kab_hist_rate": kab_hist_m,
        "log_cnt_lag0": np.log1p(cnt_lag0),
        "log_cnt_sum4": np.log1p(cnt_sum4),
        "cnt_ewma_log": ewma_log_state,
        "dry_x_vpd_max": dry_4w_max * vpd_lag0_max,
        "dry_x_ewma": dry_4w_max * ewma_state,
        "rain_deficit_x_peat": np.maximum(0.0, 1.0 - rain_4w_anom_ratio) * peat_ml_mean,
        "season_x_vpd": hist_rate_ss * vpd_lag0_max,
        "prov_id": np.full(K, prov_id_val, dtype=np.int32),
        "kab_id": kab_id_arr,
    })

    for c in fitur_model:
        if c not in kec_df.columns:
            kec_df[c] = 0.0
        kec_df[c] = kec_df[c].fillna(0.0).astype(np.float32)

    gt_dots_df = (
        base.loc[base["gt_cnt"] > 0, ["sel_id", "lat", "lon", "kec_key", "kecamatan", "kabupaten", "gt_cnt", "rain_lag0"]].copy()
        if has_gt_local else pd.DataFrame()
    )
    return kec_df, gt_dots_df, used_climatology


def predict_kecamatan_v13(model_obj, meta: dict, kec_df: pd.DataFrame, use_calibration: bool = True):
    feats = meta["features"]
    X_num = kec_df[feats].to_numpy(dtype=np.float32)
    cal_dict = meta.get("calibrator")

    def _logit(p):
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))

    if isinstance(model_obj, dict) and model_obj.get("kind") == "v13_1_ensemble":
        cat_cols = meta.get("cat_features", ["prov_id", "kab_id"])
        X_df_cat = kec_df[feats + cat_cols].copy()
        for cc in cat_cols:
            X_df_cat[cc] = X_df_cat[cc].astype(np.int32)

        preds = {}
        if model_obj.get("xgb_cls"):
            preds["xgb_cls"] = np.mean([m.predict_proba(X_num)[:, 1] for m in model_obj["xgb_cls"]], axis=0)
        if model_obj.get("xgb_reg"):
            preds["xgb_reg"] = np.mean([np.clip(m.predict(X_num), 0.0, None) for m in model_obj["xgb_reg"]], axis=0)
        if model_obj.get("lgb_cls"):
            preds["lgb_cls"] = np.mean([m.predict(X_df_cat) for m in model_obj["lgb_cls"]], axis=0)
        if model_obj.get("lgb_reg"):
            preds["lgb_reg"] = np.mean([np.clip(m.predict(X_df_cat), 0.0, None) for m in model_obj["lgb_reg"]], axis=0)
        if model_obj.get("cat_cls"):
            preds["cat_cls"] = np.mean([m.predict_proba(X_df_cat)[:, 1] for m in model_obj["cat_cls"]], axis=0)

        mb = meta.get("meta_blender", {})
        comps = mb.get("components", [])
        weights = mb.get("weights", [])
        intercept = float(mb.get("intercept", 0.0))

        cls_w_total = sum(float(w) for c, w in zip(comps, weights) if c.endswith("_cls"))
        cls_w_active = sum(float(w) for c, w in zip(comps, weights) if c.endswith("_cls") and c in preds)
        cls_scale = (cls_w_total / cls_w_active) if (cls_w_active > 0 and cls_w_total > 0) else 1.0

        u = np.full(len(kec_df), intercept, dtype=np.float64)
        active_used = []
        for comp, w in zip(comps, weights):
            if comp not in preds:
                continue
            w_eff = float(w) * (cls_scale if comp.endswith("_cls") else 1.0)
            if comp.endswith("_cls"):
                u += w_eff * _logit(preds[comp])
            else:
                u += w_eff * np.asarray(preds[comp], dtype=np.float64)
            active_used.append(f"{comp}({w_eff:.2f})")

        prob_raw = (1.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0)))).astype(np.float32)
        info_txt = ", ".join(active_used)
    else:
        prob_raw = model_obj.predict_proba(X_num)[:, 1].astype(np.float32)
        info_txt = "xgb_single"

    prob_cal = apply_calibrator(prob_raw, cal_dict) if (cal_dict and use_calibration) else prob_raw
    return prob_raw, prob_cal, info_txt


def terapkan_filter_kecamatan_v13(
    kec_df: pd.DataFrame,
    min_prob_pct: float,
    use_guardrail: bool,
    max_rain_1w: float,
    max_nonveg_pct: float,
):
    df = kec_df.copy()
    max_nonveg = float(max_nonveg_pct) / 100.0
    th_prob = float(min_prob_pct) / 100.0

    if use_guardrail:
        fail_rain = (df["rain_lag0_mean"] > max_rain_1w) & (df["cnt_lag0"] <= 0)
        fail_nonveg = ((df["wc_water_mean"] + df["wc_built_mean"]) > max_nonveg) & (df["cnt_lag0"] <= 0)
        cand_df = df.loc[~(fail_rain | fail_nonveg)].copy()
        sup_rain = int(((df["prob_risiko"] >= th_prob) & fail_rain).sum())
        sup_nonveg = int(((df["prob_risiko"] >= th_prob) & (~fail_rain) & fail_nonveg).sum())
    else:
        cand_df = df.copy()
        sup_rain, sup_nonveg = 0, 0

    alert_df = cand_df.loc[cand_df["prob_risiko"] >= th_prob].copy()
    alert_df["tier_risiko"] = np.where(
        alert_df["prob_risiko"] >= 0.50, "Kritis (≥50%)",
        np.where(
            alert_df["prob_risiko"] >= 0.40, "Tinggi (40%–50%)",
            np.where(alert_df["prob_risiko"] >= 0.30, "Waspada (30%–40%)", "Siaga (<30%)"),
        ),
    )

    stats = {
        "suppressed_rain": sup_rain,
        "suppressed_nonveg": sup_nonveg,
        "suppressed_total": sup_rain + sup_nonveg,
        "eff_th_pct": float(min_prob_pct),
        "p_max_pct": float(df["prob_risiko"].max() * 100.0) if len(df) > 0 else 0.0,
        "exp_sump": float(df["prob_risiko"].sum()) if len(df) > 0 else 0.0,
    }
    return alert_df.reset_index(drop=True), cand_df.reset_index(drop=True), stats


def simulasi_ambang_kecamatan_v13(kec_df: pd.DataFrame, cand_df: pd.DataFrame, active_th_pct: float):
    gt_mask = kec_df["gt_cnt"] > 0
    total_gt_kec = int(gt_mask.sum())
    if total_gt_kec == 0 or len(cand_df) == 0:
        return pd.DataFrame()

    gt_kabs = set(kec_df.loc[gt_mask, "kabupaten"].astype(str).unique())
    grid_th = sorted(set([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, round(float(active_th_pct), 1)]))
    rows = []
    for th_p in grid_th:
        sub = cand_df.loc[cand_df["prob_risiko"] >= (th_p / 100.0)]
        n_al = len(sub)
        tp = int((sub["gt_cnt"] > 0).sum()) if n_al > 0 else 0
        fp = n_al - tp
        prec = (tp / float(n_al) * 100.0) if n_al > 0 else 0.0
        rec = (tp / float(total_gt_kec) * 100.0) if total_gt_kec > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if n_al > 0:
            al_kabs = set(sub["kabupaten"].astype(str).unique())
            prec_kab = len(al_kabs & gt_kabs) / float(len(al_kabs)) * 100.0
        else:
            prec_kab = 0.0
        rows.append({
            "Ambang (%)": th_p,
            "Kec Siaga": n_al,
            "Hit (TP)": tp,
            "False Alarm (FP)": fp,
            "Precision (%)": round(prec, 1),
            "FAR (%)": round(100.0 - prec, 1) if n_al > 0 else 0.0,
            "Recall (%)": round(rec, 1),
            "F1 (%)": round(f1, 1),
            "Prec Kab (%)": round(prec_kab, 1),
        })

    sim_df = pd.DataFrame(rows)
    act_rows = sim_df[sim_df["Kec Siaga"] > 0]
    best_idx = int(act_rows["F1 (%)"].idxmax()) if len(act_rows) > 0 else -1
    tags = []
    for idx, r in sim_df.iterrows():
        tl = []
        if abs(float(r["Ambang (%)"]) - float(active_th_pct)) < 1e-6:
            tl.append("Aktif")
        if idx == best_idx:
            tl.append("Opt F1")
        tags.append(" · ".join(tl))
    sim_df.insert(1, "Penanda", tags)
    return sim_df


def simulasi_ambang_kabupaten_v13(kec_df: pd.DataFrame, cand_df: pd.DataFrame, active_th_pct: float):
    gt_mask = kec_df["gt_cnt"] > 0
    if int(gt_mask.sum()) == 0 or len(cand_df) == 0:
        return pd.DataFrame()

    gt_kabs = set(kec_df.loc[gt_mask, "kabupaten"].astype(str).unique())
    total_gt_kab = len(gt_kabs)
    total_gt_det = float(kec_df["gt_cnt"].sum())
    if total_gt_kab == 0:
        return pd.DataFrame()

    kab_gt_det_map = kec_df.groupby("kabupaten")["gt_cnt"].sum().to_dict()
    grid_th = sorted(set([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, round(float(active_th_pct), 1)]))
    rows = []
    for th_p in grid_th:
        sub = cand_df.loc[cand_df["prob_risiko"] >= (th_p / 100.0)]
        al_kabs = set(sub["kabupaten"].astype(str).unique()) if len(sub) > 0 else set()
        n_al = len(al_kabs)
        tp = len(al_kabs & gt_kabs)
        fp = n_al - tp
        prec = (tp / float(n_al) * 100.0) if n_al > 0 else 0.0
        rec = (tp / float(total_gt_kab) * 100.0) if total_gt_kab > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        cap_det = (
            sum(float(kab_gt_det_map.get(kb, 0.0)) for kb in al_kabs) / total_gt_det * 100.0
            if total_gt_det > 0 else 0.0
        )
        rows.append({
            "Ambang (%)": th_p,
            "Kab/Kota Siaga": n_al,
            "Hit (TP)": tp,
            "False Alarm (FP)": fp,
            "Precision (%)": round(prec, 1),
            "FAR (%)": round(100.0 - prec, 1) if n_al > 0 else 0.0,
            "Recall (%)": round(rec, 1),
            "F1 (%)": round(f1, 1),
            "Capture Deteksi (%)": round(cap_det, 1),
        })

    sim_df = pd.DataFrame(rows)
    act_rows = sim_df[sim_df["Kab/Kota Siaga"] > 0]
    best_idx = int(act_rows["F1 (%)"].idxmax()) if len(act_rows) > 0 else -1
    tags = []
    for idx, r in sim_df.iterrows():
        tl = []
        if abs(float(r["Ambang (%)"]) - float(active_th_pct)) < 1e-6:
            tl.append("Aktif")
        if idx == best_idx:
            tl.append("Opt F1")
        tags.append(" · ".join(tl))
    sim_df.insert(1, "Penanda", tags)
    return sim_df


def buat_kml_kecamatan_v13(df_alert: pd.DataFrame, nama_wilayah: str, target_week: date) -> str:
    placemarks = []
    for r in df_alert.itertuples():
        placemarks.append(f"""    <Placemark>
      <name>Kec. {r.kecamatan} | Rank #{r.peringkat} ({r.prob_risiko*100:.1f}%)</name>
      <description><![CDATA[
        <b>Provinsi:</b> {nama_wilayah}<br/>
        <b>Kabupaten/Kota:</b> {r.kabupaten}<br/>
        <b>Kecamatan:</b> {r.kecamatan}<br/>
        <b>Minggu Target:</b> {target_week}<br/>
        <b>Tier Risiko:</b> {r.tier_risiko}<br/>
        <b>Probabilitas 14 Hari:</b> {r.prob_risiko*100:.2f}%<br/>
        <b>Hotspot Lag0 / Sum4w:</b> {int(r.cnt_lag0)} / {int(r.cnt_sum4)}<br/>
        <b>Tetangga Lag0:</b> {int(r.nb_kec_cnt_lag0)} titik<br/>
        <b>Hujan 1w (rata-rata):</b> {r.rain_lag0_mean:.1f} mm<br/>
        <b>VPD Maks / Anomali Z:</b> {r.vpd_lag0_max:.2f} kPa / {getattr(r, 'vpd_anom_z', 0.0):.2f}
      ]]></description>
      <Point>
        <coordinates>{r.lon},{r.lat},0</coordinates>
      </Point>
    </Placemark>""")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>TerraFlare — Peringatan Dini Karhutla Level Kecamatan — {nama_wilayah} ({target_week})</name>
{chr(10).join(placemarks)}
  </Document>
</kml>"""


# ==============================================================================
# 5. FILTER ANTI-FALSE-ALARM & SIMULASI (MODE GRID LEGACY)
# ==============================================================================
def terapkan_filter_peringatan(
    hasil_df: pd.DataFrame,
    alert_mode: str,
    min_prob_pct: float,
    max_k: int,
    use_guardrail: bool,
    max_rain_1w: float,
    max_nonveg_pct: float,
    adapt_mult_sump: float = 2.0,
    adapt_ratio_pmax: float = 0.42,
    adapt_floor_pct: float = 1.5,
    calibrated_v11: bool = False,
    calibrated_3x3: bool = False,
):
    df = hasil_df.copy()
    if "wc_water" not in df.columns:
        df["wc_water"] = 0.0
    if "wc_built" not in df.columns:
        df["wc_built"] = 0.0

    max_nonveg = float(max_nonveg_pct) / 100.0
    floor_prob = float(adapt_floor_pct) / 100.0
    exp_sump = float(df["prob_risiko"].sum()) if len(df) > 0 else 0.0
    p_max_all = float(df["prob_risiko"].max()) if len(df) > 0 else 0.0

    if use_guardrail:
        fail_rain = (df["rain_lag0"] > max_rain_1w) & (df["cnt_lag0"] <= 0)
        fail_nonveg = ((df["wc_water"] + df["wc_built"]) > max_nonveg) & (df["cnt_lag0"] <= 0)
        cand_df = df.loc[~(fail_rain | fail_nonveg)].copy()
    else:
        fail_rain = pd.Series(False, index=df.index)
        fail_nonveg = pd.Series(False, index=df.index)
        cand_df = df.copy()

    p_max_cand = float(cand_df["prob_risiko"].max()) if len(cand_df) > 0 else 0.0
    eff_th_prob = 0.0
    target_n_adapt = max_k

    if alert_mode == "Adaptif — Ekspektasi Kejadian (k × ∑p)":
        target_n_adapt = int(np.clip(round(adapt_mult_sump * exp_sump), 0, max_k))
        pool = cand_df.loc[cand_df["prob_risiko"] >= floor_prob]
        alert_df = pool.head(target_n_adapt).copy()
        eff_th_prob = float(alert_df["prob_risiko"].min()) if len(alert_df) > 0 else floor_prob
    elif alert_mode == "Adaptif — Rasio Puncak (α × p_max)":
        eff_th_prob = max(floor_prob, float(adapt_ratio_pmax) * p_max_cand)
        alert_df = cand_df.loc[cand_df["prob_risiko"] >= eff_th_prob].head(max_k).copy()
    elif alert_mode == "Hybrid (Ambang Probabilitas + Batas Maks K)":
        eff_th_prob = float(min_prob_pct) / 100.0
        alert_df = cand_df.loc[cand_df["prob_risiko"] >= eff_th_prob].head(max_k).copy()
    elif alert_mode == "Ambang Probabilitas Murni":
        eff_th_prob = float(min_prob_pct) / 100.0
        alert_df = cand_df.loc[cand_df["prob_risiko"] >= eff_th_prob].copy()
    else:
        alert_df = cand_df.head(max_k).copy()
        eff_th_prob = float(alert_df["prob_risiko"].min()) if len(alert_df) > 0 else 0.0

    if use_guardrail:
        if alert_mode == "Top-K Tetap (Mode Lama)":
            base_prob_mask = df["peringkat"] <= max_k
        elif alert_mode == "Adaptif — Ekspektasi Kejadian (k × ∑p)":
            base_prob_mask = (df["prob_risiko"] >= floor_prob) & (df["peringkat"] <= max(target_n_adapt, 1))
        else:
            base_prob_mask = df["prob_risiko"] >= eff_th_prob
        suppressed_rain = int((base_prob_mask & fail_rain).sum())
        suppressed_nonveg = int((base_prob_mask & (~fail_rain) & fail_nonveg).sum())
    else:
        suppressed_rain = 0
        suppressed_nonveg = 0

    alert_df["tier_risiko"] = np.where(
        alert_df["prob_risiko"] >= 0.50, "Kritis (≥50%)",
        np.where(
            alert_df["prob_risiko"] >= 0.40, "Tinggi (40%–50%)",
            np.where(alert_df["prob_risiko"] >= 0.30, "Waspada (30%–40%)", "Siaga (<30%)"),
        ),
    )
    alert_df["_tier_lvl"] = np.where(
        alert_df["prob_risiko"] >= 0.50, 3,
        np.where(alert_df["prob_risiko"] >= 0.40, 2, 1),
    )

    stats = {
        "suppressed_rain": suppressed_rain,
        "suppressed_nonveg": suppressed_nonveg,
        "suppressed_total": suppressed_rain + suppressed_nonveg,
        "eff_th_pct": eff_th_prob * 100.0,
        "p_max_pct": p_max_all * 100.0,
        "exp_sump": exp_sump,
    }
    return alert_df.reset_index(drop=True), cand_df.reset_index(drop=True), stats


def kelompokkan_zona_siaga(alert_df: pd.DataFrame):
    if len(alert_df) == 0:
        out = alert_df.copy()
        out["zona_siaga"] = pd.Series(dtype=str)
        return out, pd.DataFrame()

    coords = list(zip(alert_df["i_lat"].to_numpy(), alert_df["i_lon"].to_numpy()))
    coord_to_idx = {c: i for i, c in enumerate(coords)}
    visited = np.zeros(len(coords), dtype=bool)
    raw_clusters = []

    for i in range(len(coords)):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            clat, clon = coords[cur]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    nb_i = coord_to_idx.get((clat + di, clon + dj))
                    if nb_i is not None and not visited[nb_i]:
                        visited[nb_i] = True
                        q.append(nb_i)
        raw_clusters.append(comp)

    probs = alert_df["prob_risiko"].to_numpy()
    raw_clusters.sort(key=lambda idxs: float(probs[idxs].max()), reverse=True)

    zona_labels = [""] * len(coords)
    zona_rows = []
    for z_num, idxs in enumerate(raw_clusters, start=1):
        z_name = f"Zona #{z_num}"
        for i in idxs:
            zona_labels[i] = z_name
        sub = alert_df.iloc[idxs]
        kab_dom = (
            str(sub["kabupaten"].mode().iloc[0])
            if ("kabupaten" in sub.columns and len(sub["kabupaten"].dropna()) > 0)
            else "Lainnya"
        )
        zona_rows.append({
            "zona_siaga": z_name,
            "kabupaten": kab_dom,
            "jumlah_sel": len(idxs),
            "prob_maks": float(sub["prob_risiko"].max()),
            "lat_pusat": float(sub["lat"].mean()),
            "lon_pusat": float(sub["lon"].mean()),
            "hotspot_lag0": int(sub["cnt_lag0"].sum()),
            "gt_deteksi": int(sub["gt_cnt"].sum()) if ("gt_cnt" in sub.columns and sub["gt_cnt"].notna().any()) else np.nan,
        })

    out = alert_df.copy()
    out["zona_siaga"] = zona_labels
    return out, pd.DataFrame(zona_rows)


def saring_zona_puncak(alert_df: pd.DataFrame, zona_df: pd.DataFrame, min_peak_pct: float):
    if len(alert_df) == 0 or len(zona_df) == 0 or min_peak_pct <= 0.0:
        return alert_df, zona_df, 0
    th = float(min_peak_pct) / 100.0
    keep_zonas = set(zona_df.loc[zona_df["prob_maks"] >= th, "zona_siaga"].tolist())
    dropped_z = len(zona_df) - len(keep_zonas)
    if dropped_z == 0:
        return alert_df, zona_df, 0
    new_alert = alert_df.loc[alert_df["zona_siaga"].isin(keep_zonas)].reset_index(drop=True)
    new_zona = zona_df.loc[zona_df["zona_siaga"].isin(keep_zonas)].reset_index(drop=True)
    return new_alert, new_zona, dropped_z


def evaluasi_level_kabupaten(hasil_df: pd.DataFrame, alert_df: pd.DataFrame, has_gt: bool):
    if "kabupaten" not in hasil_df.columns:
        return pd.DataFrame(), {}
    valid_kabs = hasil_df["kabupaten"].astype(str)
    if valid_kabs.nunique() <= 1 and valid_kabs.iloc[0] in ("Lainnya", "Tidak diketahui", ""):
        return pd.DataFrame(), {}

    al_counts = alert_df.groupby("kabupaten").size().to_dict() if len(alert_df) > 0 else {}
    al_zonas = alert_df.groupby("kabupaten")["zona_siaga"].nunique().to_dict() if (len(alert_df) > 0 and "zona_siaga" in alert_df.columns) else {}

    rows = []
    for kab, grp in hasil_df.groupby("kabupaten", sort=True):
        n_sel = len(grp)
        n_al = int(al_counts.get(kab, 0))
        n_z = int(al_zonas.get(kab, 0))
        p_max = float(grp["prob_risiko"].max()) * 100.0
        exp_p = float(grp["prob_risiko"].sum())
        hs_lag0 = int(grp["cnt_lag0"].sum())
        is_alarm = n_al > 0

        row = {
            "Kabupaten/Kota": str(kab),
            "Status": STATUS_WASPADA if is_alarm else STATUS_AMAN,
            "Prob Maks (%)": round(p_max, 1),
            "Sel Alarm": n_al,
            "Zona Siaga": n_z,
            "Hotspot Lag0": hs_lag0,
            "Ekspektasi ∑p": round(exp_p, 1),
            "Total Sel": n_sel,
        }
        if has_gt:
            gt_cells = int((grp["gt_cnt"] > 0).sum())
            gt_det = int(grp["gt_cnt"].sum())
            is_gt = gt_cells > 0
            row["Status"] = (
                "HIT" if (is_alarm and is_gt)
                else ("False alarm" if is_alarm else ("MISS" if is_gt else STATUS_AMAN))
            )
            row["GT Sel Aktif"] = gt_cells
            row["GT Deteksi"] = gt_det
        rows.append(row)

    kab_df = pd.DataFrame(rows).sort_values(["Sel Alarm", "Prob Maks (%)"], ascending=[False, False]).reset_index(drop=True)
    summary = {
        "n_kab_total": len(kab_df),
        "n_kab_alarm": int((kab_df["Sel Alarm"] > 0).sum()),
    }
    return kab_df, summary


def evaluasi_level_kecamatan(hasil_df: pd.DataFrame, alert_df: pd.DataFrame, has_gt: bool):
    if "kecamatan" not in hasil_df.columns:
        return pd.DataFrame(), {}
    valid_k = hasil_df["kecamatan"].astype(str)
    if valid_k.nunique() <= 1 and valid_k.iloc[0] in ("Lainnya", "Tidak diketahui", ""):
        return pd.DataFrame(), {}

    al_counts = alert_df.groupby("kecamatan").size().to_dict() if len(alert_df) > 0 else {}
    kab_mode_map = (
        hasil_df.groupby("kecamatan")["kabupaten"].agg(lambda s: str(s.mode().iloc[0]) if len(s) > 0 else "-").to_dict()
        if "kabupaten" in hasil_df.columns else {}
    )

    rows = []
    for kec, grp in hasil_df.groupby("kecamatan", sort=True):
        n_sel = len(grp)
        n_al = int(al_counts.get(kec, 0))
        p_max = float(grp["prob_risiko"].max()) * 100.0
        exp_p = float(grp["prob_risiko"].sum())
        hs_lag0 = int(grp["cnt_lag0"].sum())
        is_alarm = n_al > 0

        row = {
            "Kecamatan": str(kec),
            "Kabupaten/Kota": kab_mode_map.get(kec, "-"),
            "Status": STATUS_WASPADA if is_alarm else STATUS_AMAN,
            "Prob Maks (%)": round(p_max, 1),
            "Sel Alarm": n_al,
            "Hotspot Lag0": hs_lag0,
            "Ekspektasi ∑p": round(exp_p, 1),
            "Total Sel": n_sel,
        }
        if has_gt:
            gt_cells = int((grp["gt_cnt"] > 0).sum())
            gt_det = int(grp["gt_cnt"].sum())
            is_gt = gt_cells > 0
            row["Status"] = (
                "HIT" if (is_alarm and is_gt)
                else ("False alarm" if is_alarm else ("MISS" if is_gt else STATUS_AMAN))
            )
            row["GT Sel Aktif"] = gt_cells
            row["GT Deteksi"] = gt_det
        rows.append(row)

    kec_df = pd.DataFrame(rows).sort_values(["Sel Alarm", "Prob Maks (%)"], ascending=[False, False]).reset_index(drop=True)
    summary = {
        "n_kec_total": len(kec_df),
        "n_kec_alarm": int((kec_df["Sel Alarm"] > 0).sum()),
    }
    return kec_df, summary


def simulasi_ambang_probabilitas(
    hasil_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    alert_mode: str,
    max_k: int,
    eff_th_pct: float,
):
    gt_aktif_mask = hasil_df["gt_cnt"] > 0
    total_sel_terbakar = int(gt_aktif_mask.sum())
    total_cells = len(hasil_df)
    if total_sel_terbakar == 0 or total_cells == 0 or len(cand_df) == 0:
        return pd.DataFrame(), None

    gt_cells_df = hasil_df.loc[gt_aktif_mask, ["i_lat", "i_lon", "gt_cnt"]]
    gt_coord_set = set(zip(gt_cells_df["i_lat"], gt_cells_df["i_lon"]))
    baseline_random = (total_sel_terbakar / float(total_cells)) * 100.0
    max_prob_pct = float(cand_df["prob_risiko"].max() * 100.0)

    cap_k = alert_mode != "Ambang Probabilitas Murni"
    cap_boundary_pct = None
    if cap_k and len(cand_df) >= max_k and max_k > 0:
        cap_boundary_pct = round(float(cand_df.iloc[max_k - 1]["prob_risiko"]) * 100.0, 2)

    base_grid = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0]
    eff_rounded = round(float(eff_th_pct), 2)
    if eff_rounded > 0:
        base_grid.append(eff_rounded)
    thresholds_pct = sorted(set(t for t in base_grid if t <= max(20.0, max_prob_pct + 0.5) or abs(t - eff_rounded) < 1e-6))

    rows = []
    for th_pct in thresholds_pct:
        sub = cand_df.loc[cand_df["prob_risiko"] >= (th_pct / 100.0)]
        if cap_k:
            sub = sub.head(max_k)
        n_alarm = len(sub)
        hit_exact = int((sub["gt_cnt"] > 0).sum()) if n_alarm > 0 else 0
        false_alarm = n_alarm - hit_exact
        prec_pct = (hit_exact / float(n_alarm) * 100.0) if n_alarm > 0 else 0.0
        rec_exact = (hit_exact / float(total_sel_terbakar) * 100.0)
        if n_alarm > 0:
            top_nb_set = {
                (ilat + di, ilon + dj)
                for (ilat, ilon) in zip(sub["i_lat"], sub["i_lon"])
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
            }
            hit_nb = sum(1 for (il, io) in gt_coord_set if (il, io) in top_nb_set)
            alarm_near_gt = sum(
                1 for (ilat, ilon) in zip(sub["i_lat"], sub["i_lon"])
                if any((ilat + di, ilon + dj) in gt_coord_set for di in (-1, 0, 1) for dj in (-1, 0, 1))
            )
            prec_3x3 = (alarm_near_gt / float(n_alarm) * 100.0)
        else:
            hit_nb = 0
            prec_3x3 = 0.0
        rec_nb = (hit_nb / float(total_sel_terbakar) * 100.0)
        f1_exact = (2.0 * prec_pct * rec_exact / (prec_pct + rec_exact)) if (prec_pct + rec_exact) > 0 else 0.0
        f1_3x3 = (2.0 * prec_3x3 * rec_nb / (prec_3x3 + rec_nb)) if (prec_3x3 + rec_nb) > 0 else 0.0
        lift_exact = (prec_pct / baseline_random) if (baseline_random > 0 and n_alarm > 0) else 0.0
        rows.append({
            "Ambang (%)": th_pct,
            "Sel Alarm": n_alarm,
            "Hit Exact": hit_exact,
            "False Alarm": false_alarm,
            "Precision (%)": round(prec_pct, 1),
            "Prec 3x3 (%)": round(prec_3x3, 1),
            "Recall Exact (%)": round(rec_exact, 1),
            "Recall 3x3 (%)": round(rec_nb, 1),
            "F1 3x3 (%)": round(f1_3x3, 1),
            "F1 Exact (%)": round(f1_exact, 1),
            "Lift (x)": round(lift_exact, 1),
        })
    return pd.DataFrame(rows), cap_boundary_pct


def buat_kml_google_earth(df_alert: pd.DataFrame, nama_wilayah: str, target_week: date) -> str:
    placemarks = []
    for r in df_alert.itertuples():
        zona_txt = getattr(r, "zona_siaga", "-")
        placemarks.append(f"""    <Placemark>
      <name>{zona_txt} | Rank #{r.peringkat} ({r.prob_risiko*100:.1f}%)</name>
      <description><![CDATA[
        <b>Wilayah:</b> {nama_wilayah}<br/>
        <b>Minggu Target:</b> {target_week}<br/>
        <b>Zona Siaga:</b> {zona_txt}<br/>
        <b>Tier Risiko:</b> {r.tier_risiko}<br/>
        <b>Probabilitas:</b> {r.prob_risiko*100:.2f}%<br/>
        <b>Hotspot Aktif / Lag0:</b> {int(r.cnt_lag0)} titik
      ]]></description>
      <Point>
        <coordinates>{r.lon},{r.lat},0</coordinates>
      </Point>
    </Placemark>""")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>TerraFlare — Peringatan Dini Karhutla — {nama_wilayah} ({target_week})</name>
{chr(10).join(placemarks)}
  </Document>
</kml>"""


# ==============================================================================
# 6. ANTARMUKA STREAMLIT (UI)
# ==============================================================================
artifact_dir = _detect_default_artifact_dir()
model, meta, extras = load_model_from_dir(artifact_dir)
is_kec_native = model_is_kecamatan_native(meta)
is_v11_model = model_requires_v11_weather(meta)
is_v12b_model = model_requires_v12b_wind(meta)
is_3x3_model = model_is_target_3x3(meta)
horizon_days = model_target_horizon_days(meta)
cal_dict = meta.get("calibrator") if meta is not None else None
has_calibrator = bool(cal_dict and str(cal_dict.get("method", "raw")).lower() != "raw")

with st.sidebar:
    st.subheader("Wilayah dan waktu")
    wilayah = st.selectbox("Provinsi", list(PROVINSI_GAUL.keys()))
    target_week = st.date_input("Minggu target", value=date.today() + timedelta(days=7))

    st.subheader("Ambang peringatan")
    use_calibration = True
    if has_calibrator:
        use_calibration = st.checkbox(
            f"Terapkan kalibrasi probabilitas ({cal_dict['method'].title()})",
            value=True,
            help="Menyesuaikan skala probabilitas dengan hasil aktual.",
        )

    is_calibrated_v11 = bool(is_v11_model and has_calibrator and use_calibration)
    is_calibrated_3x3 = bool(is_3x3_model and has_calibrator and use_calibration)

    if is_kec_native or is_calibrated_3x3:
        preset_options = ["Seimbang", "Presisi tinggi", "Fokus inti", "Sapuan luas", "Kustom"]
        default_preset_idx = 0
    else:
        preset_options = ["Seimbang", "Presisi tinggi", "Sangat ketat", "Sapuan luas", "Kustom"]
        default_preset_idx = 0 if is_calibrated_v11 else 4

    preset_pilihan = st.radio("Ambang probabilitas", preset_options, index=default_preset_idx)

    min_prob_pct = 30.0 if (is_kec_native or is_calibrated_3x3) else (12.0 if is_calibrated_v11 else 5.0)
    adapt_mult_sump = 2.0
    adapt_ratio_pmax = 0.42
    adapt_floor_pct = 1.5
    default_top_k = 100

    if is_kec_native:
        alert_mode = "Ambang Probabilitas Murni"
        if preset_pilihan == "Seimbang":
            min_prob_pct = 30.0
        elif preset_pilihan == "Presisi tinggi":
            min_prob_pct = 40.0
        elif preset_pilihan == "Fokus inti":
            min_prob_pct = 50.0
        elif preset_pilihan == "Sapuan luas":
            min_prob_pct = 20.0
        else:
            min_prob_pct = float(st.slider("Ambang probabilitas", 5.0, 80.0, 30.0, 1.0, format="%.0f%%"))
    elif preset_pilihan == "Seimbang":
        alert_mode = "Hybrid (Ambang Probabilitas + Batas Maks K)"
        min_prob_pct = 30.0 if is_calibrated_3x3 else 12.0
        default_top_k = 100
    elif preset_pilihan == "Presisi tinggi":
        alert_mode = "Hybrid (Ambang Probabilitas + Batas Maks K)"
        min_prob_pct = 40.0 if is_calibrated_3x3 else 15.0
        default_top_k = 80
    elif preset_pilihan in ("Fokus inti", "Sangat ketat"):
        alert_mode = "Hybrid (Ambang Probabilitas + Batas Maks K)"
        min_prob_pct = 50.0 if is_calibrated_3x3 else 20.0
        default_top_k = 60
    elif preset_pilihan == "Sapuan luas":
        alert_mode = "Hybrid (Ambang Probabilitas + Batas Maks K)"
        min_prob_pct = 20.0 if is_calibrated_3x3 else 8.0
        default_top_k = 120
    else:
        alert_mode = "Ambang Probabilitas Murni"

    with st.expander("Pengaturan lanjutan", expanded=False):
        if preset_pilihan == "Kustom" and not is_kec_native:
            alert_mode = st.selectbox(
                "Sel peringatan",
                [
                    "Adaptif — Rasio Puncak (α × p_max)",
                    "Adaptif — Ekspektasi Kejadian (k × ∑p)",
                    "Hybrid (Ambang Probabilitas + Batas Maks K)",
                    "Ambang Probabilitas Murni",
                    "Top-K Tetap (Mode Lama)",
                ],
                index=0,
            )
            if alert_mode == "Adaptif — Rasio Puncak (α × p_max)":
                adapt_ratio_pmax = float(st.slider("Rasio terhadap probabilitas puncak", 15, 75, 42, 1)) / 100.0
                adapt_floor_pct = float(st.slider("Lantai probabilitas", 0.5, 15.0, 1.5, 0.5, format="%.1f%%"))
            elif alert_mode == "Adaptif — Ekspektasi Kejadian (k × ∑p)":
                adapt_mult_sump = float(st.slider("Pengali ekspektasi kejadian", 1.0, 6.0, 2.0, 0.5))
                adapt_floor_pct = float(st.slider("Lantai probabilitas", 0.5, 15.0, 1.5, 0.5, format="%.1f%%"))
            elif alert_mode in ("Hybrid (Ambang Probabilitas + Batas Maks K)", "Ambang Probabilitas Murni"):
                min_prob_pct = float(st.slider("Ambang probabilitas", 0.5, 70.0, 30.0 if is_calibrated_3x3 else 12.0, 0.5, format="%.1f%%"))

        top_k = default_top_k
        if alert_mode != "Ambang Probabilitas Murni":
            top_k = st.slider("Sel peringatan maksimum", 10, 200, default_top_k, 10)

        use_guardrail = st.checkbox(
            "Gunakan guardrail fisik",
            value=True,
            help="Mengurangi false alarm pada kondisi hujan lebat atau area tanpa vegetasi.",
        )
        max_rain_1w = 80.0
        max_nonveg_pct = 60.0
        if use_guardrail:
            max_rain_1w = float(st.slider("Hujan 1 minggu maksimum", 20, 200, 80, 10, format="%.0f mm"))
            max_nonveg_pct = float(st.slider("Air dan permukiman maksimum", 20, 95, 60, 5, format="%.0f%%"))

        use_zona_peak_filter = False if is_kec_native else st.checkbox("Fokus zona siaga puncak", value=False)
        min_zona_peak_pct = 0.0
        if use_zona_peak_filter:
            min_zona_peak_pct = float(st.slider("Probabilitas puncak minimum", 15, 65, 50 if is_calibrated_3x3 else 25, 1, format="%.0f%%"))

    st.subheader("Sumber data")
    with st.expander("Sumber data", expanded=False):
        use_gee = st.checkbox("Gunakan Google Earth Engine", value=True)
        use_v11_weather_gee = st.checkbox("Ambil cuaca ERA5-Land dan NDMI", value=True if (model is None or is_v11_model) else False)
        use_hist_gee = st.checkbox("Ambil histori hotspot", value=True)
        is_recent_target = target_week >= (date.today() - timedelta(days=5))
        use_firms = st.checkbox("Ambil hotspot aktif NASA FIRMS", value=is_recent_target)

    optional_lines = []
    if isinstance(model, dict) and model.get("missing_libs"):
        optional_lines.append("Library opsional belum terinstal: " + ", ".join(model["missing_libs"]))
    if is_kec_native and "climatology" not in extras:
        optional_lines.append("Climatology kecamatan belum tersedia")
    if optional_lines:
        st.sidebar.caption("; ".join(optional_lines))

    st.subheader("Evaluasi backtest")
    with st.expander("Opsi backtest", expanded=False):
        gt_source = st.radio(
            "Sumber ground truth",
            ["Otomatis dari GEE FIRMS (tanggal lampau)", "Unggah CSV hotspot", "Nonaktif"],
            index=0,
        )
        uploaded_gt_csv = None
        if gt_source == "Unggah CSV hotspot":
            uploaded_gt_csv = st.file_uploader("CSV hotspot", type=["csv"], help="Kolom latitude dan longitude diperlukan.")
        neighbor_tol = st.checkbox("Gunakan toleransi satu sel tetangga", value=True)

    run_btn = st.button("Jalankan prediksi", type="primary", width="stretch")

st.markdown(
    """
    <style>
    h1 { color: var(--text-color); font-size: 1.65rem; font-weight: 600; line-height: 1.25; margin: 0.35rem 0 0.6rem; overflow-wrap: anywhere; }
    hr { border: 0; border-top: 1px solid color-mix(in srgb, var(--text-color) 20%, transparent); margin: 0.35rem 0 0.8rem; }
    [data-testid="stMetric"] { background: var(--secondary-background-color); border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent); border-radius: var(--border-radius); padding: 0.75rem; }
    [data-testid="stExpander"] { border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent); }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("TerraFlare - Karhutla Heatmap & Early Warning")
st.divider()

tab_peta, tab_info = st.tabs(["Peta", "Evaluasi"])

with tab_peta:
    if model is None:
        st.info("Artefak model tidak ditemukan di direktori aplikasi.")
    elif run_btn or "hasil_pred" in st.session_state:
        if run_btn:
            t_run_start = time.time()
            with st.spinner("Mengambil data cuaca dan menghitung risiko (mode paralel + arsip lokal)..."):
                grid_df, stat_df, kec_map_df = None, None, None
                cuaca_df, era5_df, ndmi_df, hist_df, hist_week_mat, firms_df, gt_df = None, None, None, None, None, None, None
                has_gt = False
                gt_label_src = ""

                # 1) Prioritas: muat data statis + pemetaan Kecamatan 5 provinsi dari arsip lokal (<0.2 dtk)
                loc_grid, loc_stat, loc_kec_map = load_local_static_5prov(wilayah, "data")
                used_local_static = loc_grid is not None
                if used_local_static:
                    grid_df, stat_df, kec_map_df = loc_grid, loc_stat, loc_kec_map

                need_gt_auto = (
                    gt_source == "Otomatis dari GEE FIRMS (tanggal lampau)"
                    and (target_week + timedelta(days=horizon_days - 1) < date.today())
                )
                need_gee = (
                    (not used_local_static)
                    or use_gee
                    or use_v11_weather_gee
                    or use_hist_gee
                    or need_gt_auto
                )
                ok_gee, msg_gee = init_gee() if need_gee else (False, "GEE dimatikan.")

                # Fallback Riau lama / GEE jika `static_grid_5prov.parquet` belum tersedia
                if grid_df is None and wilayah == "Riau" and (not is_v11_model or not ok_gee):
                    local_grid, local_stat = load_local_riau_static("data")
                    if local_grid is not None:
                        grid_df, stat_df = local_grid, local_stat
                        st.toast("Memakai grid & fitur lahan lokal Riau.")

                if grid_df is None:
                    if ok_gee:
                        try:
                            grid_df, stat_df = fetch_grid_and_static_gee(wilayah)
                            st.toast(f"Grid daratan & fitur lahan {wilayah} ditarik dari GEE ({len(grid_df):,} sel).")
                        except Exception as e:
                            st.error(f"Gagal menarik grid poligon {wilayah} dari GEE: {e}")
                            st.stop()
                    else:
                        st.error(
                            f"Untuk memetakan **{wilayah}** secara akurat, aktifkan Google Earth Engine "
                            f"(`gee_service_account` di Streamlit Secrets) atau sediakan `data/static_grid_5prov.parquet`.\n\n"
                            f"Status GEE: {msg_gee}"
                        )
                        st.stop()

                # 2) Siapkan poligon Kecamatan (instan dari kec_key arsip lokal, fallback ke ray-casting)
                try:
                    if kec_map_df is not None and "kec_key" in kec_map_df.columns:
                        kec_gj = build_kecamatan_geojson_from_keys(
                            wilayah, tuple(sorted(kec_map_df["kec_key"].astype(str).unique()))
                        )
                    else:
                        kec_map_df, kec_gj = fetch_kecamatan_for_grid(
                            wilayah, grid_df, f"adm3_v2_{wilayah}_{len(grid_df)}"
                        )
                    st.session_state["kec_geojson_aktif"] = kec_gj
                except Exception as e_adm3:
                    st.session_state["kec_geojson_aktif"] = None
                    if is_kec_native:
                        st.error(f"Mode Native Kecamatan v13/v13.1 membutuhkan batas Kecamatan GADM 4.1: {e_adm3}")
                        st.stop()

                # 3) Tarik seluruh data dinamis (CHIRPS, ERA5, MODIS, Histori Hybrid, FIRMS Live, GT) secara PARALEL
                firms_key = st.secrets.get("NASA_FIRMS_KEY", "") if use_firms else ""
                if use_firms and not firms_key:
                    st.warning("`NASA_FIRMS_KEY` belum diatur di Streamlit Secrets.")

                arch_meta_cur = load_local_archive_meta("data")
                cache_ver = f"v6_{len(grid_df)}_{arch_meta_cur.get('firms_end_date', 'none')}"
                dyn = fetch_dynamic_bundle_parallel(
                    wilayah=wilayah,
                    target_week=target_week,
                    _grid_df=grid_df,
                    use_gee=use_gee,
                    use_v11_weather_gee=use_v11_weather_gee,
                    use_hist_gee=use_hist_gee,
                    use_firms=bool(use_firms and firms_key),
                    firms_key=firms_key,
                    need_gt_auto=need_gt_auto,
                    horizon_days=horizon_days,
                    is_kec_native=is_kec_native,
                    ok_gee=ok_gee,
                    cache_ver=cache_ver,
                )

                cuaca_df = dyn["cuaca_df"]
                era5_df = dyn["era5_df"]
                ndmi_df = dyn["ndmi_df"]
                hist_df = dyn["hist_df"]
                hist_week_mat = dyn["hist_week_mat"]
                firms_df = dyn["firms_df"]

                # Notifikasi latensi & peringatan di main thread
                obs_ideal = target_week - timedelta(days=1)
                if dyn["chirps_eff_date"] is not None and dyn["chirps_eff_date"] < obs_ideal:
                    st.info(
                        f"Latensi CHIRPS terdeteksi: data terbaru tersedia s.d. **{dyn['chirps_eff_date']}** "
                        f"(jendela 1w–13w digeser kausal dari {obs_ideal})."
                    )
                if dyn["era5_eff_date"] is not None and dyn["era5_eff_date"] < obs_ideal:
                    st.info(
                        f"Latensi ERA5-Land terdeteksi: data terbaru tersedia s.d. **{dyn['era5_eff_date']}** "
                        f"(jendela VPD/Tmax/Angin/SoilMoist digeser kausal dari {obs_ideal})."
                    )
                for w_key, w_err in dyn["warnings"]:
                    st.warning(f"Sumber `{w_key}` gagal ditarik, memakai fallback netral: {w_err}")

                # Ground Truth: CSV upload atau hasil paralel (arsip lokal / GEE)
                if gt_source == "Unggah CSV hotspot":
                    if uploaded_gt_csv is not None:
                        try:
                            gt_df = parse_uploaded_gt_csv(uploaded_gt_csv, grid_df, target_week, horizon_days=horizon_days)
                            has_gt = True
                            gt_label_src = "CSV Upload"
                        except Exception as e:
                            st.error(f"Gagal membaca CSV ground truth: {e}")
                    else:
                        st.warning("Silakan unggah file CSV hotspot pada menu Opsi backtest di sidebar.")
                elif need_gt_auto and dyn["gt_df"] is not None:
                    gt_df = dyn["gt_df"]
                    has_gt = True
                    gt_label_src = dyn["gt_label_src"]

                elapsed_s = time.time() - t_run_start
                stat_tag = "arsip lokal" if used_local_static else "GEE"
                hist_tag = dyn["hist_note"] or "fallback"
                st.toast(f"Data siap dalam {elapsed_s:.1f} dtk (Statis: {stat_tag} · Histori: {hist_tag}).")

                if is_kec_native:
                    kec_feat_df, gt_dots_df, used_clim = bangun_fitur_kecamatan_v13(
                        grid_df=grid_df,
                        stat_df=stat_df,
                        kec_map_df=kec_map_df,
                        prov_name=wilayah,
                        target_week=target_week,
                        fitur_model=meta["features"],
                        meta=meta,
                        cuaca_df=cuaca_df,
                        firms_df=firms_df,
                        hist_week_mat=hist_week_mat,
                        era5_df=era5_df,
                        ndmi_df=ndmi_df,
                        climatology_df=extras.get("climatology"),
                        gt_df=gt_df if has_gt else None,
                    )
                    prob_raw, prob_cal, ens_info = predict_kecamatan_v13(
                        model, meta, kec_feat_df, use_calibration=bool(has_calibrator and use_calibration)
                    )
                    kec_feat_df["prob_raw"] = prob_raw
                    kec_feat_df["prob_risiko"] = prob_cal
                    kec_feat_df = kec_feat_df.sort_values("prob_risiko", ascending=False).reset_index(drop=True)
                    kec_feat_df["peringkat"] = np.arange(1, len(kec_feat_df) + 1)

                    st.session_state["hasil_pred"] = kec_feat_df
                    st.session_state["gt_dots_kec_native"] = gt_dots_df
                    st.session_state["is_kec_native_run"] = True
                    st.session_state["used_clim_v13"] = used_clim
                    st.session_state["ens_info_v13"] = ens_info
                else:
                    df_feat = bangun_fitur_bersih(
                        grid_df, stat_df, target_week, meta["features"],
                        cuaca_df=cuaca_df, firms_df=firms_df, hist_df=hist_df,
                        era5_df=era5_df, ndmi_df=ndmi_df,
                    )
                    X = df_feat[meta["features"]].to_numpy(dtype=np.float32)
                    prob_raw = model.predict_proba(X)[:, 1]
                    prob = apply_calibrator(prob_raw, cal_dict) if (has_calibrator and use_calibration) else prob_raw.astype(np.float32)

                    hasil = df_feat[[
                        "sel_id", "i_lat", "i_lon", "lat", "lon", "kabupaten", "cnt_lag0", "cnt_sum26",
                        "weeks_since", "consec_active_weeks", "hist_rate_ewma",
                        "rain_lag0", "rain_4w", "dry_4w",
                        "vpd_lag0", "tmax_lag0", "wind_lag0", "upwind_fire_x_wind",
                        "soil_moist_lag0", "ndmi_lag0",
                        "peat_ml", "wc_water", "wc_built"
                    ]].copy()
                    hasil["prob_raw"] = prob_raw.astype(np.float32)
                    hasil["prob_risiko"] = prob

                    if kec_map_df is not None:
                        hasil = hasil.merge(kec_map_df[["sel_id", "kecamatan"]], on="sel_id", how="left")
                        hasil["kecamatan"] = hasil["kecamatan"].fillna("Lainnya").astype(str)
                    else:
                        hasil["kecamatan"] = "Lainnya"

                    if has_gt and gt_df is not None:
                        hasil = hasil.merge(gt_df, on="sel_id", how="left").fillna({"gt_cnt": 0.0})
                    else:
                        hasil["gt_cnt"] = np.nan

                    hasil = hasil.sort_values("prob_risiko", ascending=False).reset_index(drop=True)
                    hasil["peringkat"] = np.arange(1, len(hasil) + 1)

                    st.session_state["hasil_pred"] = hasil
                    st.session_state["is_kec_native_run"] = False

                st.session_state["wilayah_aktif"] = wilayah
                st.session_state["target_aktif"] = target_week
                st.session_state["has_gt"] = has_gt
                st.session_state["gt_label_src"] = gt_label_src
                st.session_state["model_aktif_name"] = meta.get("model_name", "TerraFlare")
                st.session_state["horizon_aktif"] = horizon_days

        hasil = st.session_state["hasil_pred"].copy()
        w_aktif = st.session_state["wilayah_aktif"]
        t_aktif = st.session_state["target_aktif"]
        has_gt = st.session_state.get("has_gt", False)
        gt_label_src = st.session_state.get("gt_label_src", "")
        m_aktif_name = st.session_state.get("model_aktif_name", "")
        h_aktif = int(st.session_state.get("horizon_aktif", horizon_days))

        cur_m_name = meta.get("model_name", "TerraFlare") if meta is not None else ""
        if (w_aktif != wilayah) or (t_aktif != target_week) or (m_aktif_name and m_aktif_name != cur_m_name):
            st.warning(
                f"Tampilan di bawah masih merupakan hasil untuk **{w_aktif} ({t_aktif})** "
                f"dengan model `{_display_brand_name(m_aktif_name)}`. Klik **Jalankan prediksi** di sidebar untuk memperbarui."
            )

        if "prob_raw" in hasil.columns:
            p_raw_arr = hasil["prob_raw"].to_numpy(dtype=np.float32)
            hasil["prob_risiko"] = apply_calibrator(p_raw_arr, cal_dict) if (has_calibrator and use_calibration) else p_raw_arr
            hasil = hasil.sort_values("prob_risiko", ascending=False).reset_index(drop=True)
            hasil["peringkat"] = np.arange(1, len(hasil) + 1)

        is_kec_native_run = bool(st.session_state.get("is_kec_native_run", False))

        if is_kec_native_run:
            alert_kec_df, cand_kec_df, gr_stats = terapkan_filter_kecamatan_v13(
                kec_df=hasil,
                min_prob_pct=min_prob_pct,
                use_guardrail=use_guardrail,
                max_rain_1w=max_rain_1w,
                max_nonveg_pct=max_nonveg_pct,
            )
            n_kec_tot = len(hasil)
            n_kec_al = len(alert_kec_df)
            kec_al_key_set = set(alert_kec_df["kec_key"].astype(str)) if n_kec_al > 0 else set()

            kab_rows_v13 = []
            for kb, kgrp in hasil.groupby("kabupaten", sort=True):
                n_k_al = int(kgrp["kec_key"].isin(kec_al_key_set).sum())
                p_mk = float(kgrp["prob_risiko"].max()) * 100.0
                row_kb = {
                    "Kabupaten/Kota": str(kb),
                    "Status": risk_status(p_mk, n_k_al > 0),
                    "Prob Maks (%)": round(p_mk, 1),
                    "Kec Siaga": n_k_al,
                    "Total Kec": len(kgrp),
                    "Hotspot Lag0": int(kgrp["cnt_lag0"].sum()),
                }
                if has_gt:
                    gt_k_cnt = int((kgrp["gt_cnt"] > 0).sum())
                    gt_det_k = int(kgrp["gt_cnt"].sum())
                    is_al_k = n_k_al > 0
                    is_gt_k = gt_k_cnt > 0
                    row_kb["Status"] = (
                        "HIT" if (is_al_k and is_gt_k)
                        else ("False alarm" if is_al_k else ("MISS" if is_gt_k else STATUS_AMAN))
                    )
                    row_kb["GT Kec Aktif"] = gt_k_cnt
                    row_kb["GT Deteksi"] = gt_det_k
                kab_rows_v13.append(row_kb)
            kab_v13_df = pd.DataFrame(kab_rows_v13).sort_values(["Kec Siaga", "Prob Maks (%)"], ascending=[False, False]).reset_index(drop=True)
            n_kb_tot = len(kab_v13_df)
            n_kb_al = int((kab_v13_df["Kec Siaga"] > 0).sum()) if n_kb_tot > 0 else 0
            kab_al_set_v13 = set(kab_v13_df.loc[kab_v13_df["Kec Siaga"] > 0, "Kabupaten/Kota"].astype(str)) if n_kb_tot > 0 else set()

            map_style_v13 = st.radio(
                "Level zona peta",
                [MAP_MODE_KEC, MAP_MODE_KAB],
                index=0,
                horizontal=True,
                help="Kartu evaluasi, kurva trade-off, dan peta otomatis menyesuaikan level wilayah yang dipilih.",
            )
            is_view_kab_v13 = (map_style_v13 == MAP_MODE_KAB)

            k1, k2, k3 = st.columns(3)
            if is_view_kab_v13:
                k1.metric("Kabupaten/Kota siaga", f"{n_kb_al} / {n_kb_tot}")
                k2.metric("Kecamatan siaga", f"{n_kec_al} / {n_kec_tot}")
                k3.metric("Ambang efektif", f"{min_prob_pct:.1f}%")
            else:
                k1.metric("Kecamatan siaga", f"{n_kec_al} / {n_kec_tot}")
                k2.metric("Kabupaten/Kota siaga", f"{n_kb_al} / {n_kb_tot}")
                k3.metric("Ambang efektif", f"{min_prob_pct:.1f}%")

            if use_guardrail and gr_stats["suppressed_total"] > 0:
                st.info(
                    f"**Guardrail Fisik Kecamatan:** menyaring **{gr_stats['suppressed_total']} kecamatan** "
                    f"({gr_stats['suppressed_rain']} hujan lebat >{max_rain_1w:.0f} mm, "
                    f"{gr_stats['suppressed_nonveg']} dominan air/permukiman >{max_nonveg_pct:.0f}%)."
                )

            if has_gt:
                tot_gt_det = int(hasil["gt_cnt"].sum())
                if is_view_kab_v13:
                    n_kb_gt = int((kab_v13_df["GT Kec Aktif"] > 0).sum()) if n_kb_tot > 0 else 0
                    n_kb_hit = int(((kab_v13_df["Kec Siaga"] > 0) & (kab_v13_df["GT Kec Aktif"] > 0)).sum()) if n_kb_tot > 0 else 0
                    fp_kb = n_kb_al - n_kb_hit
                    prec_kb = (n_kb_hit / float(n_kb_al) * 100.0) if n_kb_al > 0 else 0.0
                    far_kb = (100.0 - prec_kb) if n_kb_al > 0 else 0.0
                    rec_kb = (n_kb_hit / float(n_kb_gt) * 100.0) if n_kb_gt > 0 else 0.0
                    f1_kb = (2.0 * prec_kb * rec_kb / (prec_kb + rec_kb)) if (prec_kb + rec_kb) > 0 else 0.0
                    hit_det_kb = int(kab_v13_df.loc[kab_v13_df["Kec Siaga"] > 0, "GT Deteksi"].sum()) if n_kb_al > 0 else 0
                    cap_det_kb = (hit_det_kb / float(tot_gt_det) * 100.0) if tot_gt_det > 0 else 0.0
                    top_kb_row = kab_v13_df.iloc[0] if n_kb_tot > 0 else None

                    st.subheader(
                        f"Evaluasi Level Kabupaten/Kota ({t_aktif} s.d. {t_aktif + timedelta(days=h_aktif - 1)} [{h_aktif} hari] — {gt_label_src})"
                    )
                    e1, e2, e3, e4 = st.columns(4)
                    e1.metric("Precision Kabupaten/Kota", f"{prec_kb:.1f}% ({n_kb_hit}/{n_kb_al})", delta=f"FAR: {far_kb:.1f}% | FP: {fp_kb} kab/kota", delta_color="off")
                    e2.metric("Recall & F1 Kabupaten/Kota", f"{rec_kb:.1f}% ({n_kb_hit}/{n_kb_gt})", delta=f"F1 Kab/Kota: {f1_kb:.1f}%")
                    e3.metric("Capture Titik Api (Masuk Kab/Kota)", f"{cap_det_kb:.1f}%", delta=f"{hit_det_kb:,} / {tot_gt_det:,} deteksi FIRMS")
                    e4.metric(
                        "Kabupaten/Kota Risiko Tertinggi",
                        str(top_kb_row["Kabupaten/Kota"]) if top_kb_row is not None else "-",
                        delta=f"Prob Maks: {top_kb_row['Prob Maks (%)']:.1f}% ({int(top_kb_row['Kec Siaga'])} kec siaga)" if top_kb_row is not None else None,
                    )
                else:
                    gt_kec_mask = hasil["gt_cnt"] > 0
                    tot_gt_kec = int(gt_kec_mask.sum())
                    tp_kec = int((alert_kec_df["gt_cnt"] > 0).sum()) if n_kec_al > 0 else 0
                    fp_kec = n_kec_al - tp_kec
                    prec_kec = (tp_kec / float(n_kec_al) * 100.0) if n_kec_al > 0 else 0.0
                    far_kec = (100.0 - prec_kec) if n_kec_al > 0 else 0.0
                    rec_kec = (tp_kec / float(tot_gt_kec) * 100.0) if tot_gt_kec > 0 else 0.0
                    f1_kec = (2.0 * prec_kec * rec_kec / (prec_kec + rec_kec)) if (prec_kec + rec_kec) > 0 else 0.0
                    hit_det = int(alert_kec_df["gt_cnt"].sum()) if n_kec_al > 0 else 0
                    cap_det = (hit_det / float(tot_gt_det) * 100.0) if tot_gt_det > 0 else 0.0
                    top_kec_row = hasil.iloc[0] if n_kec_tot > 0 else None

                    st.subheader(
                        f"Evaluasi Level Kecamatan ({t_aktif} s.d. {t_aktif + timedelta(days=h_aktif - 1)} [{h_aktif} hari] — {gt_label_src})"
                    )
                    e1, e2, e3, e4 = st.columns(4)
                    e1.metric("Precision Kecamatan", f"{prec_kec:.1f}% ({tp_kec}/{n_kec_al})", delta=f"FAR: {far_kec:.1f}% | FP: {fp_kec} kec", delta_color="off")
                    e2.metric("Recall & F1 Kecamatan", f"{rec_kec:.1f}% ({tp_kec}/{tot_gt_kec})", delta=f"F1 Kecamatan: {f1_kec:.1f}%")
                    e3.metric("Capture Titik Api (Masuk Kecamatan)", f"{cap_det:.1f}%", delta=f"{hit_det:,} / {tot_gt_det:,} deteksi FIRMS")
                    e4.metric(
                        "Kecamatan Risiko Tertinggi",
                        str(top_kec_row["kecamatan"]) if top_kec_row is not None else "-",
                        delta=f"Prob: {float(top_kec_row['prob_risiko'])*100:.1f}% ({top_kec_row['kabupaten']})" if top_kec_row is not None else None,
                    )
            elif gt_source == "Otomatis dari GEE FIRMS (tanggal lampau)" and (t_aktif + timedelta(days=h_aktif - 1) >= date.today()):
                st.info(f"Jendela target **{t_aktif} s.d. {t_aktif + timedelta(days=h_aktif - 1)} ({h_aktif} hari)** belum selesai sepenuhnya.")

            m = folium.Map(location=[float(hasil["lat"].mean()), float(hasil["lon"].mean())], zoom_start=8, tiles=None)
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
            folium.TileLayer(
                tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
                attr="Google Satellite Hybrid",
                name="Google Satellite Hybrid",
                overlay=False,
                control=True,
            ).add_to(m)

            if not is_view_kab_v13:
                kec_geojson = st.session_state.get("kec_geojson_aktif")
                if kec_geojson is not None and len(kec_geojson.get("features", [])) > 0:
                    k_lookup = {str(r["kec_key"]): r for _, r in hasil.iterrows()}
                    fg_kec = folium.FeatureGroup(name=f"Zona Kecamatan ({n_kec_al}/{n_kec_tot} Siaga)").add_to(m)
                    for feat in kec_geojson.get("features", []):
                        props = feat.get("properties", {})
                        k_key = str(props.get("KEC_KEY", ""))
                        kc_name = str(props.get("KECAMATAN", ""))
                        row_k = k_lookup.get(k_key)
                        p_val = float(row_k["prob_risiko"]) * 100.0 if row_k is not None else 0.0
                        is_al = k_key in kec_al_key_set
                        kb_nm = str(row_k["kabupaten"]) if row_k is not None else str(props.get("KAB_GADM", "-"))
                        gt_d = int(row_k["gt_cnt"]) if (row_k is not None and has_gt and pd.notna(row_k["gt_cnt"])) else 0

                        if not is_al:
                            f_col, f_op = RISK_COLORS[STATUS_AMAN], 0.18
                        elif p_val >= 50.0:
                            f_col, f_op = RISK_COLORS[STATUS_KRITIS], 0.60
                        elif p_val >= 40.0:
                            f_col, f_op = RISK_COLORS[STATUS_TINGGI], 0.54
                        else:
                            f_col, f_op = RISK_COLORS[STATUS_WASPADA], 0.48

                        if has_gt:
                            st_txt = "HIT" if (is_al and gt_d > 0) else ("False alarm" if is_al else ("MISS" if gt_d > 0 else STATUS_AMAN))
                        else:
                            st_txt = STATUS_WASPADA if is_al else STATUS_AMAN

                        gt_html = f"<br><b>Aktual {h_aktif} Hari:</b> {gt_d} deteksi" if has_gt else ""
                        lag0_html = f"<br><b>Hotspot Lag0 / Sum4w:</b> {int(row_k['cnt_lag0'])} / {int(row_k['cnt_sum4'])}" if row_k is not None else ""
                        wx_html = (
                            f"<br><b>Hujan 1w:</b> {row_k['rain_lag0_mean']:.1f} mm | <b>VPD Maks:</b> {row_k['vpd_lag0_max']:.2f} kPa"
                            if row_k is not None else ""
                        )
                        folium.GeoJson(
                            feat,
                            style_function=lambda _x, fc=f_col, fo=f_op: {
                                "fillColor": fc, "color": "#0f172a", "weight": 1.3, "fillOpacity": fo,
                            },
                            tooltip=f"Kec. {kc_name} ({kb_nm}): {st_txt} — Risiko {p_val:.1f}%",
                            popup=folium.Popup(
                                f"<b>Kec. {kc_name}</b> ({st_txt})<br>"
                                f"Kabupaten/Kota: {kb_nm}<br>"
                                f"Probabilitas {h_aktif} Hari: <b>{p_val:.1f}%</b>"
                                f"{lag0_html}{wx_html}{gt_html}",
                                max_width=280,
                            ),
                        ).add_to(fg_kec)
            else:
                kab_geojson = load_local_kabupaten_geojson(w_aktif, "data")
                if kab_geojson is None:
                    ok_gee_p, _ = init_gee()
                    if ok_gee_p:
                        try:
                            kab_geojson = fetch_kabupaten_geojson_gee(w_aktif)
                        except Exception:
                            kab_geojson = None
                if kab_geojson is not None:
                    kb_lookup = {str(r["Kabupaten/Kota"]): r for _, r in kab_v13_df.iterrows()}
                    fg_kb = folium.FeatureGroup(name=f"Zona Kabupaten/Kota ({n_kb_al}/{n_kb_tot} Siaga)").add_to(m)
                    for feat in kab_geojson.get("features", []):
                        k_name = str(feat.get("properties", {}).get("ADM2_NAME", ""))
                        kr = kb_lookup.get(k_name)
                        n_al_k = int(kr["Kec Siaga"]) if kr is not None else 0
                        p_mk = float(kr["Prob Maks (%)"]) if kr is not None else 0.0
                        st_k = str(kr["Status"]) if kr is not None else STATUS_AMAN
                        gt_dk = int(kr["GT Deteksi"]) if (kr is not None and has_gt and "GT Deteksi" in kr) else 0
                        if n_al_k == 0:
                            f_col, f_op = RISK_COLORS[STATUS_AMAN], 0.20
                        elif p_mk >= 50.0:
                            f_col, f_op = RISK_COLORS[STATUS_KRITIS], 0.56
                        elif p_mk >= 40.0:
                            f_col, f_op = RISK_COLORS[STATUS_TINGGI], 0.50
                        else:
                            f_col, f_op = RISK_COLORS[STATUS_WASPADA], 0.45
                        gt_kb_html = f"<br><b>Aktual {h_aktif} Hari:</b> {gt_dk} deteksi" if has_gt else ""
                        folium.GeoJson(
                            feat,
                            style_function=lambda _x, fc=f_col, fo=f_op: {
                                "fillColor": fc, "color": "#0f172a", "weight": 2.0, "fillOpacity": fo,
                            },
                            tooltip=f"{k_name}: {st_k} (Maks {p_mk:.1f}%, {n_al_k} kec siaga)",
                            popup=folium.Popup(
                                f"<b>{k_name}</b> ({st_k})<br>"
                                f"Probabilitas Maks: <b>{p_mk:.1f}%</b><br>"
                                f"Kecamatan Siaga: {n_al_k} kec{gt_kb_html}",
                                max_width=270,
                            ),
                        ).add_to(fg_kb)

            if has_gt:
                gt_dots = st.session_state.get("gt_dots_kec_native", pd.DataFrame())
                if len(gt_dots) > 0:
                    fg_gt = folium.FeatureGroup(name="Ground Truth Hotspot Aktual (Cyan=HIT, Biru=MISS)").add_to(m)
                    for r in gt_dots.itertuples():
                        if not is_view_kab_v13:
                            is_hit = str(r.kec_key) in kec_al_key_set
                            st_dot = f"HIT (Masuk Kec. {r.kecamatan})" if is_hit else f"MISS (Di Luar Kec. Siaga — {r.kecamatan})"
                        else:
                            is_hit = str(r.kabupaten) in kab_al_set_v13
                            st_dot = f"HIT (Masuk {r.kabupaten})" if is_hit else f"MISS (Di Luar Kab/Kota Siaga — {r.kabupaten})"
                        folium.CircleMarker(
                            location=[r.lat, r.lon],
                            radius=4.8,
                            color="#0f172a" if is_hit else "#ffffff",
                            weight=1.6,
                            fill=True,
                            fill_color="#00e5ff" if is_hit else "#2563eb",
                            fill_opacity=0.95,
                            popup=folium.Popup(
                                f"<b>{st_dot}</b><br>Deteksi Aktual: {int(r.gt_cnt)}<br>Hujan 1w: {r.rain_lag0:.1f} mm",
                                max_width=240,
                            ),
                        ).add_to(fg_gt)

            folium.LayerControl().add_to(m)
            st_folium(m, width=None, height=560, returned_objects=[])
            st.markdown(risk_legend_html(), unsafe_allow_html=True)

            # Simulasi Trade-off Ambang Probabilitas (Native Kecamatan / Kabupaten)
            if has_gt:
                if is_view_kab_v13:
                    sim_v13_df = simulasi_ambang_kabupaten_v13(hasil, cand_kec_df, min_prob_pct)
                    sim_unit_lbl = "Kabupaten/Kota"
                    sim_count_col = "Kab/Kota Siaga"
                else:
                    sim_v13_df = simulasi_ambang_kecamatan_v13(hasil, cand_kec_df, min_prob_pct)
                    sim_unit_lbl = "Kecamatan"
                    sim_count_col = "Kec Siaga"

                if len(sim_v13_df) > 0:
                    st.divider()
                    st.subheader(f"Simulasi Trade-off Ambang Probabilitas (Level {sim_unit_lbl})")
                    c_chart, c_tbl = st.columns([1.0, 1.45])
                    with c_chart:
                        st.caption(f"Kurva Precision, Recall & F1 {sim_unit_lbl} (%)")
                        chart_cols = [c for c in ["F1 (%)", "Precision (%)", "Recall (%)"] if c in sim_v13_df.columns]
                        st.line_chart(sim_v13_df.set_index("Ambang (%)")[chart_cols])
                    with c_tbl:
                        st.caption(f"Tabel Simulasi {sim_count_col} & False Alarm")
                        st.dataframe(sim_v13_df, width="stretch", hide_index=True)

            # Unduh CSV & KML (Native Kecamatan)
            st.divider()
            export_kec_df = alert_kec_df.copy()
            c_dl1, c_dl2 = st.columns(2)
            c_dl1.download_button(
                f"Unduh {n_kec_al} kecamatan siaga (CSV)",
                data=export_kec_df.to_csv(index=False).encode("utf-8"),
                file_name=f"terraflare_kec_{w_aktif.lower().replace(' ', '_')}_{t_aktif}.csv",
                mime="text/csv",
                width="stretch",
                disabled=(n_kec_al == 0),
            )
            c_dl2.download_button(
                f"Unduh {n_kec_al} kecamatan siaga (KML)",
                data=buat_kml_kecamatan_v13(export_kec_df, w_aktif, t_aktif).encode("utf-8"),
                file_name=f"terraflare_kec_{w_aktif.lower().replace(' ', '_')}_{t_aktif}.kml",
                mime="application/vnd.google-earth.kml+xml",
                width="stretch",
                disabled=(n_kec_al == 0),
            )

            # Ringkasan Level Kabupaten/Kota
            if len(kab_v13_df) > 0:
                with st.expander(
                    f"Ringkasan Level Kabupaten/Kota ({n_kb_al}/{n_kb_tot} Kabupaten/Kota Siaga)",
                    expanded=is_view_kab_v13,
                ):
                    st.dataframe(
                        _style_status_dataframe(kab_v13_df),
                        width="stretch",
                        hide_index=True,
                        column_config=_column_config(kab_v13_df),
                    )

            # Daftar Kecamatan Siaga Aktif
            st.subheader(f"Daftar {n_kec_al} Kecamatan Siaga Aktif ({w_aktif} — {t_aktif})")
            if n_kec_al == 0:
                st.info(
                    f"Tidak ada kecamatan yang melewati ambang **≥ {min_prob_pct:.1f}%** dan guardrail fisik pada minggu ini "
                    "(0 *false alarm*). Turunkan ambang di sidebar jika ingin melihat area prioritas berisiko lebih rendah."
                )
            else:
                tbl_kec = export_kec_df.copy()
                tbl_kec["prob_pct"] = (tbl_kec["prob_risiko"] * 100.0).round(1)
                cols_show = [
                    "peringkat", "kecamatan", "kabupaten", "prob_pct", "tier_risiko",
                    "cnt_lag0", "cnt_sum4", "nb_kec_cnt_lag0", "rain_lag0_mean",
                    "dry_4w_max", "vpd_lag0_max", "vpd_anom_z",
                    "soil_moist_lag0_mean", "ndmi_lag0_mean", "peat_ml_mean",
                ]
                if has_gt:
                    cols_show.insert(5, "gt_cnt")
                cols_show = [c for c in cols_show if c in tbl_kec.columns]
                st.dataframe(
                    tbl_kec[cols_show],
                    width="stretch",
                    hide_index=True,
                    column_config=_column_config(tbl_kec[cols_show]),
                )
        else:
            # Mode Legacy Grid 5,5 km (v10.6 - v12d)
            alert_df, cand_df, gr_stats = terapkan_filter_peringatan(
                hasil_df=hasil,
                alert_mode=alert_mode,
                min_prob_pct=min_prob_pct,
                max_k=top_k,
                use_guardrail=use_guardrail,
                max_rain_1w=max_rain_1w,
                max_nonveg_pct=max_nonveg_pct,
                adapt_mult_sump=adapt_mult_sump,
                adapt_ratio_pmax=adapt_ratio_pmax,
                adapt_floor_pct=adapt_floor_pct,
                calibrated_v11=is_calibrated_v11,
                calibrated_3x3=is_calibrated_3x3,
            )
            alert_df, zona_df = kelompokkan_zona_siaga(alert_df)
            if use_zona_peak_filter and min_zona_peak_pct > 0:
                alert_df, zona_df, _ = saring_zona_puncak(alert_df, zona_df, min_zona_peak_pct)

            n_alarm = len(alert_df)
            n_zona = len(zona_df)
            eff_th_pct = gr_stats["eff_th_pct"]
            kab_df, kab_summary = evaluasi_level_kabupaten(hasil, alert_df, has_gt)
            kec_df, kec_summary = evaluasi_level_kecamatan(hasil, alert_df, has_gt)

            k1, k2, k3 = st.columns(3)
            k1.metric("Sel peringatan", f"{n_alarm} / {len(hasil):,}")
            k2.metric("Zona siaga", f"{n_zona}")
            k3.metric("Ambang efektif", f"{eff_th_pct:.1f}%")

            m = folium.Map(location=[float(hasil["lat"].mean()), float(hasil["lon"].mean())], zoom_start=8, tiles=None)
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
            folium.TileLayer(
                tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
                attr="Google Satellite Hybrid",
                name="Google Satellite Hybrid",
                overlay=False,
                control=True,
            ).add_to(m)
            fg_al = folium.FeatureGroup(name=f"Sel Peringatan ({n_alarm})").add_to(m)
            for r in alert_df.itertuples():
                p_pct = float(r.prob_risiko) * 100.0
                col_pt = RISK_COLORS[risk_status(p_pct, True)]
                folium.CircleMarker(
                    location=[r.lat, r.lon],
                    radius=5.5,
                    color="#0f172a",
                    weight=1.0,
                    fill=True,
                    fill_color=col_pt,
                    fill_opacity=0.85,
                    tooltip=f"{r.zona_siaga} | Kec. {r.kecamatan} ({p_pct:.1f}%)",
                ).add_to(fg_al)
            folium.LayerControl().add_to(m)
            st_folium(m, width=None, height=560, returned_objects=[])
            st.markdown(risk_legend_html(), unsafe_allow_html=True)

            if has_gt:
                sim_df, _ = simulasi_ambang_probabilitas(hasil, cand_df, alert_mode, top_k, eff_th_pct)
                if len(sim_df) > 0:
                    st.divider()
                    st.subheader("Simulasi Trade-off Ambang Probabilitas")
                    st.dataframe(sim_df, width="stretch", hide_index=True)

            st.divider()
            export_df = alert_df.drop(columns=["_tier_lvl"], errors="ignore")
            c_dl1, c_dl2 = st.columns(2)
            c_dl1.download_button(
                f"Unduh {n_alarm} sel peringatan (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"terraflare_alert_{w_aktif.lower().replace(' ', '_')}_{t_aktif}.csv",
                mime="text/csv",
                width="stretch",
                disabled=(n_alarm == 0),
            )
            c_dl2.download_button(
                f"Unduh {n_alarm} sel peringatan (KML)",
                data=buat_kml_google_earth(export_df, w_aktif, t_aktif).encode("utf-8"),
                file_name=f"terraflare_alert_{w_aktif.lower().replace(' ', '_')}_{t_aktif}.kml",
                mime="application/vnd.google-earth.kml+xml",
                width="stretch",
                disabled=(n_alarm == 0),
            )

            if len(kec_df) > 0:
                with st.expander(f"Ringkasan Level Kecamatan ({kec_summary.get('n_kec_alarm', 0)}/{kec_summary.get('n_kec_total', 0)} Siaga)", expanded=False):
                    st.dataframe(kec_df, width="stretch", hide_index=True)
            if len(kab_df) > 0:
                with st.expander(f"Ringkasan Level Kabupaten/Kota ({kab_summary.get('n_kab_alarm', 0)}/{kab_summary.get('n_kab_total', 0)} Siaga)", expanded=False):
                    st.dataframe(kab_df, width="stretch", hide_index=True)
            if n_zona > 0:
                with st.expander(f"Ringkasan {n_zona} Zona Siaga", expanded=False):
                    st.dataframe(zona_df, width="stretch", hide_index=True)

            st.subheader(f"Daftar {n_alarm} Sel Peringatan Aktif ({w_aktif} — {t_aktif})")
            if n_alarm == 0:
                st.info(f"Tidak ada sel yang melewati ambang efektif ≥ {eff_th_pct:.2f}%.")
            else:
                cols_show = [
                    "zona_siaga", "kecamatan", "kabupaten", "peringkat", "sel_id", "lat", "lon", "prob_risiko", "tier_risiko",
                    "cnt_lag0", "upwind_fire_x_wind", "consec_active_weeks", "cnt_sum26", "weeks_since",
                    "hist_rate_ewma", "rain_lag0", "dry_4w", "vpd_lag0", "tmax_lag0",
                    "soil_moist_lag0", "ndmi_lag0", "peat_ml",
                ]
                if has_gt:
                    cols_show.insert(7, "gt_cnt")
                cols_show = [c for c in cols_show if c in export_df.columns]
                st.dataframe(export_df[cols_show], width="stretch", hide_index=True)
    else:
        preview_map = folium.Map(
            location=PREVIEW_MAP_CENTER,
            zoom_start=PREVIEW_MAP_ZOOM,
            tiles=None,
        )
        try:
            theme_type = st.context.theme.type
        except Exception:
            theme_type = "light"
        if theme_type == "dark":
            folium.TileLayer(
                tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
                attr="CartoDB",
                name="CartoDB dark matter",
                subdomains="abcd",
                max_zoom=20,
            ).add_to(preview_map)
        else:
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(preview_map)
            folium.TileLayer(
                tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
                attr="Google Satellite Hybrid",
                name="Google Satellite Hybrid",
                overlay=False,
                control=True,
            ).add_to(preview_map)
        folium.LayerControl().add_to(preview_map)
        st_folium(preview_map, width=None, height=360, returned_objects=[])
        st.caption("Belum ada prediksi. Pilih provinsi dan minggu target di sidebar, lalu tekan Jalankan prediksi.")

        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Cara membaca hasil")
            st.markdown(
                "1. Pilih provinsi dan minggu target.\n"
                "2. Sesuaikan ambang peringatan bila perlu.\n"
                "3. Jalankan prediksi, lalu baca peta dan tabel wilayah siaga."
            )
        with right_col:
            st.subheader("Tingkat risiko")
            legend_items = [
                (STATUS_KRITIS, RISK_COLORS[STATUS_KRITIS]),
                (STATUS_TINGGI, RISK_COLORS[STATUS_TINGGI]),
                (STATUS_WASPADA, RISK_COLORS[STATUS_WASPADA]),
                (STATUS_AMAN, RISK_COLORS[STATUS_AMAN]),
            ]
            legend_html = "".join(
                f'<div style="display:flex;align-items:center;margin:6px 0">'
                f'<span style="display:inline-block;width:12px;height:12px;background:{color};'
                f'border:1px solid color-mix(in srgb, var(--text-color) 55%, transparent);'
                f'margin-right:8px"></span>{label}</div>'
                for label, color in legend_items
            )
            st.markdown(legend_html, unsafe_allow_html=True)

with tab_info:
    if meta is not None:
        ver_str = meta.get("version", "13.1")
        st.subheader(f"Ringkasan model aktif `{_display_brand_name(meta.get('model_name', 'TerraFlare'))}` (v{ver_str})")

        if is_v11_model:
            val_main = (
                meta.get("temporal_validation_v13_1_champion")
                or meta.get("temporal_validation_v13_kec_14d")
                or meta.get("temporal_validation_v12d_3x3_14d_calibrated")
                or meta.get("temporal_validation_v12c_3x3_calibrated")
                or meta.get("temporal_validation_v12b_calibrated")
                or meta.get("temporal_validation_v12a_calibrated")
                or meta.get("temporal_validation_v11_1_calibrated")
                or meta.get("temporal_validation_v11_calibrated")
                or {}
            )
            n_f = meta.get("n_features", len(meta.get("features", [])))
            n_v13_1_f = len(meta.get("new_v13_1_features", []))
            n_v12b_f = len(meta.get("new_v12b_features", []))
            n_v12a_f = len(meta.get("new_v12a_features", []))
            if n_v13_1_f > 0:
                feat_delta = f"70 v13 + {n_v13_1_f} anomali/klimatologi/kab"
            elif is_kec_native:
                feat_delta = f"{meta.get('n_kecamatan_total', 797)} Kecamatan (ADM3)"
            elif n_v12b_f > 0:
                feat_delta = f"67 v11.1 + {n_v12a_f} burn-out + {n_v12b_f} upwind"
            elif n_v12a_f > 0:
                feat_delta = f"67 v11.1 + {n_v12a_f} burn-out"
            else:
                feat_delta = f"55 dasar + {len(meta.get('new_v11_features', []))} baru v11"

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jumlah Fitur", f"{n_f} fitur", delta=feat_delta)
            c2.metric(
                "Test 2025 ROC-AUC",
                f"{val_main.get('ROC_AUC', 0.0):.5f}" if val_main else "-",
                delta=f"PR-AUC: {val_main.get('PR_AUC', 0.0):.5f}" if val_main else None,
            )
            c3.metric(
                "Kalibrasi Probabilitas",
                f"{cal_dict.get('method', 'raw').title()}" if cal_dict else "Raw",
                delta=f"ECE: {val_main.get('ECE', 0.0):.6f}" if val_main else None,
            )
            if "Best_F1 (%)" in val_main:
                c4.metric(
                    "Best F1 Kecamatan (2025)",
                    f"{val_main.get('Best_F1 (%)', 0.0):.2f}%",
                    delta=f"Th {val_main.get('Best_Th (%)', 30.0):.0f}% | Prec {val_main.get('Prec@BestF1 (%)', 0.0):.1f}% / Rec {val_main.get('Rec@BestF1 (%)', 0.0):.1f}%",
                )
            else:
                rec_lbl = (
                    f"Prec@50: {val_main.get('Prec@50', 0.0):.1f}%"
                    if "Prec@50" in val_main and "Recall_3x3@50" not in val_main
                    else (f"Recall 3x3: {val_main.get('Recall_3x3@50', 0.0):.1f}%" if val_main else None)
                )
                c4.metric(
                    "Operasional Top-50 (2025)",
                    f"Lift {val_main.get('Lift@50', 0.0):.2f}x" if val_main else "-",
                    delta=rec_lbl,
                )

            provs_tr = meta.get("trained_provinces", [])
            mono_c = meta.get("monotone_constraints", {})
            st.caption(
                f"**Provinsi Latih ({len(provs_tr)}):** {', '.join(provs_tr)} | "
                f"**Monotone Constraints ({len(mono_c)} fitur):** `{mono_c}`"
            )

            if "feat_imp" in extras:
                st.markdown("#### Top-20 Feature Importance (Gain)")
                st.bar_chart(extras["feat_imp"].head(20).set_index("fitur")["gain"])
                if "kelompok" in extras["feat_imp"].columns:
                    df_fi = extras["feat_imp"]
                    if (df_fi["kelompok"] == "v13.1_baru").any():
                        with st.expander("Detail kontribusi fitur v13.1", expanded=False):
                            st.dataframe(df_fi[df_fi["kelompok"] == "v13.1_baru"], width="stretch", hide_index=True)
                    if (df_fi["kelompok"] == "v12b_wind").any():
                        with st.expander("Detail kontribusi fitur angin hulu v12b", expanded=False):
                            st.dataframe(df_fi[df_fi["kelompok"] == "v12b_wind"], width="stretch", hide_index=True)
                    if (df_fi["kelompok"].isin(["v12a_burnout", "v12a_baru"])).any():
                        with st.expander("Detail Kontribusi 7 Fitur Dinamika Burn-Out & Propagasi (v12a)", expanded=False):
                            st.dataframe(df_fi[df_fi["kelompok"].isin(["v12a_burnout", "v12a_baru"])], width="stretch", hide_index=True)
                    if (df_fi["kelompok"].isin(["v11_cuaca", "v11_baru"])).any():
                        with st.expander("Detail Kontribusi 12 Fitur Cuaca Pengering v11 (ERA5-Land & MODIS NDMI)", expanded=False):
                            st.dataframe(df_fi[df_fi["kelompok"].isin(["v11_cuaca", "v11_baru"])], width="stretch", hide_index=True)

            if "val_temp" in extras:
                st.markdown("#### Evaluasi / Benchmark Temporal Test 2025 (Lintas 5 Provinsi)")
                st.dataframe(extras["val_temp"], width="stretch", hide_index=True)

            if "sim_fa" in extras:
                st.markdown("#### Simulasi Operasional False Alarm di Test 2025 (Probabilitas Terkalibrasi)")
                st.dataframe(extras["sim_fa"], width="stretch", hide_index=True)

            if "val_lopo" in extras and len(extras["val_lopo"]) > 0:
                st.markdown("#### Validasi Spasial Lintas Pulau (5-Fold Leave-One-Province-Out CV)")
                st.dataframe(extras["val_lopo"], width="stretch", hide_index=True)

            if "sig_fire" in extras:
                with st.expander("Perbandingan Target Api Signifikan (>=1 vs >=2 vs >=3 Hotspot)", expanded=False):
                    st.dataframe(extras["sig_fire"], width="stretch", hide_index=True)

            if "ablation" in extras:
                with st.expander("Tabel Ablasi v10.6 vs v11.1", expanded=False):
                    st.dataframe(extras["ablation"], width="stretch", hide_index=True)
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Jumlah Fitur", meta["n_features"])
            if "temporal_validation_2020_2025" in meta:
                c2.metric("ROC-AUC (Temporal 2020–2025)", f"{meta['temporal_validation_2020_2025']['ROC_AUC']:.4f}")
            if "spatial_cv_unseen_quadrants" in meta:
                c3.metric("ROC-AUC (Spasial Wilayah Baru)", f"{meta['spatial_cv_unseen_quadrants']['ROC_AUC']:.4f}")

            if "feat_imp" in extras:
                st.markdown("#### Top-15 Feature Importance (Gain)")
                st.bar_chart(extras["feat_imp"].head(15).set_index("fitur")["gain"])

            if "val_spat" in extras:
                st.markdown("#### Hasil Validasi Spasial (4-Fold Spatial Block CV)")
                st.dataframe(extras["val_spat"], width="stretch", hide_index=True)
    else:
        st.info("Muat artefak model untuk melihat informasi validasi.")
