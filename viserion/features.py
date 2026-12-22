import numpy as np

ATM_COLS = [
    'era5_t2m','era5_pbl','era5_tcwv','era5_sp',
    'era5_t_1000hPa','era5_t_850hPa','era5_t_700hPa','era5_t_500hPa','era5_t_300hPa',
    'era5_q_1000hPa','era5_q_850hPa','era5_q_700hPa','era5_q_500hPa','era5_q_300hPa',
    'beer_lambert_proxy','atm_instability',
]
SRF_COLS = [
    'lc_forest','lc_shrub','lc_grassland','lc_cropland',
    'lc_urban','lc_bare','lc_water','lc_other',
    'dnb_radiance','dnb_is_persistent',
    'dist_urban_km','dist_powerplant_km','dist_industrial_km',
    'is_urban','is_industrial',
    'sol_zen','is_day',
    'is_prior_burn_scar','burn_scar_age_years',
    'firms_type',
]
DER_COLS = ['aod_3700nm','lifted_index','doy_sin','doy_cos','bt_i4_anom_norm','btd_anom_norm']


COLUMNS = ATM_COLS + SRF_COLS + DER_COLS


def aligned_rows(ids, frame):
    """Match a single acquisition per identifier, preserving patch order."""
    if "observation_id" not in frame:
        raise ValueError("Missing observation_id")
    source = frame.set_index("observation_id", verify_integrity=True)
    ids = list(ids)
    if not ids or any(not isinstance(v, str) or not v.strip() for v in ids):
        raise ValueError("Expected nonempty string identifiers")
    if len(set(ids)) != len(ids) or set(ids) != set(source.index):
        raise ValueError("Observation IDs must match one-to-one")
    return source.loc[ids].reset_index()


def raw_values(frame):
    missing = sorted(set(COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError("Missing features " + ", ".join(missing))
    values = frame[COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite features")
    if not frame["beer_lambert_proxy"].between(0, 1).all():
        raise ValueError("Expected physical transmittance in [0, 1]")
    return values


def fit_scalers(train):
    lo, mid, hi = np.percentile(raw_values(train), [25, 50, 75], axis=0)
    return {c: {"median": m, "iqr": (h-l) or 1.0}
            for c, l, m, h in zip(COLUMNS, lo, mid, hi)}


def transform(frame, scalers):
    values = raw_values(frame)
    center = np.array([scalers[c]["median"] for c in COLUMNS])
    scale = np.array([scalers[c]["iqr"] for c in COLUMNS])
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid scaler")
    x = ((values-center)/scale).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid scaled features")
    return np.split(x, [16, 36], axis=1)


def normalize(patches):
    p = np.asarray(patches, dtype=np.float32)
    if p.shape[1:] != (4, 32, 32) or not np.isfinite(p).all():
        raise ValueError("Expected finite raw patches with shape N x 4 x 32 x 32")
    return (p - np.array([300,290,0,0], np.float32)[None,:,None,None]) / np.array(
        [50,20,40,9], np.float32)[None,:,None,None]


def decisions(probs, wildfire, static):
    labels = probs.argmax(1)
    low = ((labels == 1) & (probs[:,1] < wildfire)) | ((labels == 2) & (probs[:,2] < static))
    return np.where(low, 3, labels)
