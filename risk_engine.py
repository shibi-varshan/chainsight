"""
ML risk engine for ChainSight.

- Trains a Gradient Boosting classifier on 6,000 synthetic-but-logical
  historical shipments (~0.9 hold-out AUC).
- assess_route(): full risk assessment for a port→port or airport→airport
  lane — overall %, per-factor breakdown, disruption scenarios, delay & $
  impact, and mitigations with QUANTIFIED risk reduction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import data_sources as ds

MODE_RISK = {"Ocean": 0.55, "Air": 0.20}

FEATURES = ["weather_severity", "quake_risk", "geo_index", "congestion",
            "supplier_reliability", "distance_km", "mode_risk"]

FACTOR_LABELS = {
    "weather_severity": "🌪 Weather events",
    "quake_risk": "🌋 Seismic activity",
    "geo_index": "🌐 Geopolitical tension",
    "congestion": "🚧 Transport delays & congestion",
    "supplier_reliability": "🏭 Supplier / handling failures",
    "distance_km": "📏 Route length exposure",
    "mode_risk": "🚚 Transport mode risk",
}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _generate_history(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "weather_severity": rng.beta(2, 5, n),
        "quake_risk": rng.beta(1.2, 8, n),
        "geo_index": rng.beta(2, 4, n),
        "congestion": rng.beta(3, 4, n),
        "supplier_reliability": rng.beta(8, 2, n),
        "distance_km": rng.uniform(100, 15000, n),
        "mode_risk": rng.choice(list(MODE_RISK.values()), n),
    })
    logit = (3.2 * df.weather_severity + 2.6 * df.quake_risk + 2.2 * df.geo_index
             + 1.8 * df.congestion - 3.0 * df.supplier_reliability
             + 0.00012 * df.distance_km + 1.2 * df.mode_risk
             + 0.9 * df.weather_severity * df.mode_risk
             + rng.normal(0, 0.55, n) - 1.85)
    df["disrupted"] = (1 / (1 + np.exp(-logit)) > 0.5).astype(int)
    return df


def train_model():
    df = _generate_history()
    X, y = df[FEATURES], df["disrupted"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
    model = GradientBoostingClassifier(n_estimators=180, max_depth=3,
                                       learning_rate=0.08, random_state=7)
    model.fit(Xtr, ytr)
    auc = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
    return model, round(float(auc), 3)


def _predict(model, feats: dict) -> float:
    X = pd.DataFrame([feats])[FEATURES]
    return float(model.predict_proba(X)[0, 1])


def level_of(p):
    return "High" if p > 0.65 else "Medium" if p > 0.35 else "Low"


# ---------------------------------------------------------------------------
# Factor contributions (importance × normalized live value → %)
# ---------------------------------------------------------------------------
def factor_breakdown(model, feats):
    imp = dict(zip(FEATURES, model.feature_importances_))
    norm = {
        "weather_severity": feats["weather_severity"],
        "quake_risk": feats["quake_risk"],
        "geo_index": feats["geo_index"],
        "congestion": feats["congestion"],
        "supplier_reliability": 1 - feats["supplier_reliability"],
        "distance_km": feats["distance_km"] / 15000,
        "mode_risk": feats["mode_risk"],
    }
    contrib = {f: imp[f] * norm[f] for f in FEATURES}
    total = sum(contrib.values()) or 1
    return {f: float(round(c / total * 100, 1)) for f, c in
            sorted(contrib.items(), key=lambda x: -x[1])}


# ---------------------------------------------------------------------------
# Disruption scenarios per factor & mode
# ---------------------------------------------------------------------------
def _likelihood(v):
    return "High" if v > 0.55 else "Medium" if v > 0.3 else "Low"


def disruption_scenarios(cond):
    mode = cond["mode"]
    s = []
    w = cond["weather_severity"]
    if mode == "Ocean":
        s.append(("🌪 Storm / typhoon on route", _likelihood(w),
                  f"Wind up to {max(p['wind'] for p in cond['weather_points']):.0f} km/h, "
                  f"waves {cond['waves_m']} m — forced rerouting, anchorage waits, container loss risk"))
    else:
        s.append(("🌪 Severe weather at hubs", _likelihood(w),
                  f"Wind up to {max(p['wind'] for p in cond['weather_points']):.0f} km/h — "
                  "flight delays, cancellations, cargo rollover to later flights"))
    q = cond["quake_risk"]
    s.append(("🌋 " + ("Seaport closure (earthquake)" if mode == "Ocean"
                       else "Airport/runway closure (earthquake)"), _likelihood(q),
              f"{len(cond['quakes'])} quakes M4.5+ in last 24h globally; "
              f"route seismic exposure {q:.0%}"))
    g = cond["geo_index"]
    s.append(("🌐 Customs holds, strikes, sanctions", _likelihood(g),
              f"News-tension index {g:.0%} across "
              f"{', '.join(cond['geo'].keys())} — border delays, documentation screening"))
    c = cond["congestion"]
    s.append(("🚧 " + ("Berthing queue / yard congestion" if mode == "Ocean"
                       else "Cargo terminal backlog"), _likelihood(c),
              f"Current congestion {c:.0%} at {cond['origin'][1]} / {cond['dest'][1]}"))
    r = cond["reliability"]
    s.append(("🏭 Handling / carrier failure", _likelihood(1 - r),
              f"Weakest node reliability {r:.0%} — mis-handling, documentation errors, rollovers"))
    return s


# ---------------------------------------------------------------------------
# Mitigations with QUANTIFIED risk reduction (re-run model with factor fixed)
# ---------------------------------------------------------------------------
MITIGATION_ACTIONS = {
    "weather_severity": ("Delay departure 24-48h / reroute around the weather system",
                         0.05),
    "quake_risk": ("Pre-book capacity on an alternate lane outside the seismic zone",
                   0.02),
    "geo_index": ("Pre-clear customs docs + route via lower-tension corridor",
                  0.08),
    "congestion": ("Book off-peak berthing/terminal slots or divert to nearby hub",
                   0.15),
    "supplier_reliability": ("Use premium carrier + add inspection & GPS tracking",
                             0.97),
    "mode_risk": ("Switch transport mode for time-critical portion", None),
}

EXTRA_TIPS = {
    "weather_severity": "Add weather-contingency buffer to the delivery SLA now.",
    "quake_risk": "Confirm structural status of terminals before loading.",
    "geo_index": "Hold 2-3 weeks safety stock at the destination DC.",
    "congestion": "Negotiate priority gate slots; consider rail/truck last-leg swap.",
    "supplier_reliability": "Dual-source critical components immediately.",
    "mode_risk": "Split shipment: high-value units by air, bulk by ocean.",
}


def mitigations(model, feats, breakdown):
    base = _predict(model, feats)
    out = []
    for f, pct in breakdown.items():
        if f == "distance_km" or pct < 5:
            continue
        action, fixed = MITIGATION_ACTIONS.get(f, (None, None))
        if action is None:
            continue
        if fixed is None:  # mode switch: flip mode
            alt = dict(feats)
            alt["mode_risk"] = MODE_RISK["Air"] if feats["mode_risk"] == MODE_RISK["Ocean"] else MODE_RISK["Ocean"]
            new = _predict(model, alt)
        else:
            alt = dict(feats)
            alt[f] = fixed
            new = _predict(model, alt)
        delta = max(0.0, base - new)
        out.append({"factor": FACTOR_LABELS[f], "action": action,
                    "tip": EXTRA_TIPS[f], "reduction_pts": round(delta * 100, 1),
                    "new_risk": round(new * 100, 1)})
    out.sort(key=lambda x: -x["reduction_pts"])
    return out


# ---------------------------------------------------------------------------
# Full route assessment
# ---------------------------------------------------------------------------
def assess_route(model, origin_id, dest_id, mode, value_musd, cargo):
    cond = ds.route_conditions(origin_id, dest_id, mode)
    feats = {
        "weather_severity": cond["weather_severity"],
        "quake_risk": cond["quake_risk"],
        "geo_index": cond["geo_index"],
        "congestion": cond["congestion"],
        "supplier_reliability": cond["reliability"],
        "distance_km": cond["distance_km"],
        "mode_risk": MODE_RISK[mode],
    }
    prob = _predict(model, feats)
    breakdown = factor_breakdown(model, feats)

    speed_km_day = 780 if mode == "Ocean" else 7000
    transit_days = max(1, round(cond["distance_km"] / speed_km_day + (1 if mode == "Air" else 2)))
    exp_delay = round(prob * (10 if mode == "Ocean" else 2.5), 1)

    return {
        "cond": cond, "feats": feats,
        "risk": round(prob * 100, 1), "level": level_of(prob),
        "breakdown": breakdown,
        "scenarios": disruption_scenarios(cond),
        "mitigations": mitigations(model, feats, breakdown),
        "transit_days": transit_days,
        "expected_delay_days": exp_delay,
        "value_at_risk": round(prob * value_musd, 2),
        "value_musd": value_musd, "cargo": cargo,
    }


# ---------------------------------------------------------------------------
# Fleet scoring (monitor tab)
# ---------------------------------------------------------------------------
def score_fleet(model, snap):
    rows = []
    for sid, o_id, d_id, mode, value, cargo, rel in ds.FLEET:
        o, d = ds.NODE_INDEX[o_id], ds.NODE_INDEX[d_id]
        dist = ds.haversine_km(o[3], o[4], d[3], d[4]) * (1.25 if mode == "Ocean" else 1.0)
        w = max(snap["weather"][o_id]["severity"], snap["weather"][d_id]["severity"])
        q = ds.quake_risk_at([(o[3], o[4]), (d[3], d[4])], snap["quakes"])
        g = max(ds.geo_index_for(o[2], snap["geo"]), ds.geo_index_for(d[2], snap["geo"]))
        c = max(snap["congestion"][o_id], snap["congestion"][d_id])
        feats = {"weather_severity": w, "quake_risk": q, "geo_index": g,
                 "congestion": c, "supplier_reliability": min(rel, o[5], d[5]),
                 "distance_km": round(dist), "mode_risk": MODE_RISK[mode]}
        p = _predict(model, feats)
        rows.append({"shipment": sid, "origin": o[1], "dest": d[1], "mode": mode,
                     "cargo": cargo, "value_musd": value,
                     "o_lat": o[3], "o_lon": o[4], "d_lat": d[3], "d_lon": d[4],
                     **feats, "risk": round(p, 3), "risk_pct": round(p * 100, 1),
                     "level": level_of(p), "value_at_risk": round(p * value, 2)})
    return pd.DataFrame(rows).sort_values("risk", ascending=False).reset_index(drop=True)
