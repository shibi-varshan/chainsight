"""
Live data ingestion for ChainSight — AI Supply Chain Risk Prediction (PS03).

Free, keyless APIs:
  - Open-Meteo forecast : real-time weather at any point on Earth
  - Open-Meteo marine   : live wave height for ocean routes
  - USGS                : earthquakes (last 24h, M4.5+)
  - GDELT 2.0           : geopolitical tension from global news volume

Every fetcher degrades gracefully to realistic simulated values if the
network/API fails, so the demo never breaks.
"""

import math
import random
import datetime as dt

import requests

TIMEOUT = 6

# ---------------------------------------------------------------------------
# Global network — SEAPORTS  (id, name, country, lat, lon, reliability)
# ---------------------------------------------------------------------------
PORTS = [
    ("P-SHA", "Port of Shanghai", "China", 31.23, 121.47, 0.90),
    ("P-SIN", "Port of Singapore", "Singapore", 1.26, 103.84, 0.97),
    ("P-RTM", "Port of Rotterdam", "Netherlands", 51.95, 4.14, 0.96),
    ("P-LAX", "Port of Los Angeles", "USA", 33.73, -118.26, 0.89),
    ("P-HAM", "Port of Hamburg", "Germany", 53.54, 9.98, 0.94),
    ("P-JEA", "Jebel Ali Port (Dubai)", "UAE", 25.01, 55.06, 0.93),
    ("P-NSA", "Nhava Sheva (Mumbai)", "India", 18.95, 72.95, 0.86),
    ("P-MAA", "Chennai Port", "India", 13.10, 80.30, 0.85),
    ("P-COL", "Port of Colombo", "Sri Lanka", 6.95, 79.85, 0.84),
    ("P-PUS", "Port of Busan", "South Korea", 35.10, 129.04, 0.94),
    ("P-HKG", "Port of Hong Kong", "Hong Kong", 22.30, 114.17, 0.92),
    ("P-ANT", "Port of Antwerp", "Belgium", 51.28, 4.34, 0.95),
    ("P-FXT", "Port of Felixstowe", "UK", 51.95, 1.31, 0.91),
    ("P-SAN", "Port of Santos", "Brazil", -23.98, -46.30, 0.85),
    ("P-DUR", "Port of Durban", "South Africa", -29.87, 31.03, 0.82),
    ("P-NYC", "Port of New York/NJ", "USA", 40.67, -74.05, 0.91),
]

# ---------------------------------------------------------------------------
# Global network — CARGO AIRPORTS
# ---------------------------------------------------------------------------
AIRPORTS = [
    ("A-HKG", "Hong Kong Intl (HKG)", "Hong Kong", 22.31, 113.91, 0.94),
    ("A-PVG", "Shanghai Pudong (PVG)", "China", 31.14, 121.81, 0.92),
    ("A-ICN", "Seoul Incheon (ICN)", "South Korea", 37.46, 126.44, 0.95),
    ("A-DXB", "Dubai Intl (DXB)", "UAE", 25.25, 55.36, 0.95),
    ("A-FRA", "Frankfurt (FRA)", "Germany", 50.03, 8.56, 0.95),
    ("A-AMS", "Amsterdam Schiphol (AMS)", "Netherlands", 52.31, 4.76, 0.94),
    ("A-LHR", "London Heathrow (LHR)", "UK", 51.47, -0.45, 0.93),
    ("A-MEM", "Memphis Intl (MEM)", "USA", 35.04, -89.98, 0.96),
    ("A-ORD", "Chicago O'Hare (ORD)", "USA", 41.98, -87.90, 0.92),
    ("A-LAX", "Los Angeles Intl (LAX)", "USA", 33.94, -118.41, 0.93),
    ("A-ANC", "Anchorage (ANC)", "USA", 61.17, -149.99, 0.91),
    ("A-NRT", "Tokyo Narita (NRT)", "Japan", 35.77, 140.39, 0.95),
    ("A-SIN", "Singapore Changi (SIN)", "Singapore", 1.36, 103.99, 0.97),
    ("A-MAA", "Chennai Intl (MAA)", "India", 12.99, 80.17, 0.88),
    ("A-DEL", "Delhi Indira Gandhi (DEL)", "India", 28.56, 77.10, 0.89),
    ("A-BOM", "Mumbai (BOM)", "India", 19.09, 72.87, 0.88),
]

ALL_NODES = PORTS + AIRPORTS
NODE_INDEX = {n[0]: n for n in ALL_NODES}

# Baseline structural geopolitical risk per country (used to blend / fallback)
BASE_GEO = {
    "China": 0.45, "Taiwan": 0.55, "Singapore": 0.10, "Netherlands": 0.10,
    "USA": 0.18, "Germany": 0.12, "UAE": 0.25, "India": 0.30,
    "Sri Lanka": 0.32, "South Korea": 0.30, "Hong Kong": 0.35,
    "Belgium": 0.10, "UK": 0.15, "Brazil": 0.28, "South Africa": 0.30,
    "Japan": 0.14, "Vietnam": 0.25, "Malaysia": 0.20,
}

# Active fleet shown on the monitoring tab:
# (id, origin_id, dest_id, mode, value_musd, cargo, supplier_reliability)
FLEET = [
    ("SHP-1001", "P-SHA", "P-LAX", "Ocean", 8.7, "Consumer electronics", 0.92),
    ("SHP-1002", "A-PVG", "A-FRA", "Air", 12.5, "Semiconductors", 0.95),
    ("SHP-1003", "P-SIN", "P-RTM", "Ocean", 6.1, "Mixed containers", 0.90),
    ("SHP-1004", "P-MAA", "P-SIN", "Ocean", 3.2, "Auto parts", 0.85),
    ("SHP-1005", "A-MAA", "A-DXB", "Air", 4.4, "Pharmaceuticals", 0.88),
    ("SHP-1006", "P-NSA", "P-JEA", "Ocean", 2.8, "Textiles", 0.83),
    ("SHP-1007", "A-HKG", "A-MEM", "Air", 9.9, "High-value electronics", 0.94),
    ("SHP-1008", "P-PUS", "P-HAM", "Ocean", 5.4, "Machinery", 0.93),
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def great_circle_points(lat1, lon1, lat2, lon2, n=7):
    """n points along the great circle (for route weather sampling + map)."""
    def to_vec(lat, lon):
        la, lo = math.radians(lat), math.radians(lon)
        return (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))

    def to_latlon(v):
        x, y, z = v
        return math.degrees(math.atan2(z, math.sqrt(x * x + y * y))), math.degrees(math.atan2(y, x))

    v1, v2 = to_vec(lat1, lon1), to_vec(lat2, lon2)
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(v1, v2))))
    omega = math.acos(dot)
    if omega < 1e-6:
        return [(lat1, lon1)] * n
    pts = []
    for i in range(n):
        t = i / (n - 1)
        s1 = math.sin((1 - t) * omega) / math.sin(omega)
        s2 = math.sin(t * omega) / math.sin(omega)
        v = tuple(s1 * a + s2 * b for a, b in zip(v1, v2))
        norm = math.sqrt(sum(c * c for c in v))
        pts.append(to_latlon(tuple(c / norm for c in v)))
    return pts


# ---------------------------------------------------------------------------
# 1. Weather at arbitrary points — Open-Meteo (single batch call)
# ---------------------------------------------------------------------------
def _severity(wind, precip, code):
    return round(min(1.0, wind / 90 + precip / 25 +
                     (0.45 if code >= 95 else 0.25 if code >= 80 else 0)), 3)


def fetch_weather_points(points):
    """points = [(lat, lon), ...] → list of {temp, wind, precip, code, severity, live}"""
    lats = ",".join(f"{p[0]:.3f}" for p in points)
    lons = ",".join(f"{p[1]:.3f}" for p in points)
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lats}&longitude={lons}"
           "&current=temperature_2m,wind_speed_10m,precipitation,weather_code")
    try:
        resp = requests.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            data = [data]
        out = []
        for d in data:
            cur = d["current"]
            wind = cur.get("wind_speed_10m") or 0
            precip = cur.get("precipitation") or 0
            code = cur.get("weather_code") or 0
            out.append({"temp": cur.get("temperature_2m"), "wind": wind,
                        "precip": precip, "code": code,
                        "severity": _severity(wind, precip, code), "live": True})
        return out
    except Exception:
        out = []
        for _ in points:
            sev = round(random.uniform(0.05, 0.38), 3)
            out.append({"temp": round(random.uniform(8, 34), 1),
                        "wind": round(sev * 70, 1), "precip": round(sev * 10, 1),
                        "code": 61 if sev > 0.4 else 2, "severity": sev, "live": False})
        return out


# ---------------------------------------------------------------------------
# 2. Wave height for ocean routes — Open-Meteo Marine API
# ---------------------------------------------------------------------------
def fetch_waves(points):
    """Max wave height (m) across route sample points. Returns (waves_m, live)."""
    lats = ",".join(f"{p[0]:.3f}" for p in points)
    lons = ",".join(f"{p[1]:.3f}" for p in points)
    url = ("https://marine-api.open-meteo.com/v1/marine"
           f"?latitude={lats}&longitude={lons}&current=wave_height")
    try:
        resp = requests.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            data = [data]
        waves = [d.get("current", {}).get("wave_height") or 0 for d in data]
        return round(max(waves), 2), True
    except Exception:
        return round(random.uniform(0.5, 3.5), 2), False


# ---------------------------------------------------------------------------
# 3. Earthquakes — USGS feed (last 24h, M4.5+)
# ---------------------------------------------------------------------------
def fetch_earthquakes():
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson"
    quakes, live = [], True
    try:
        resp = requests.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        for f in resp.json().get("features", []):
            lon, lat = f["geometry"]["coordinates"][:2]
            quakes.append({"place": f["properties"]["place"],
                           "mag": f["properties"]["mag"] or 0, "lat": lat, "lon": lon})
    except Exception:
        live = False
        quakes = [{"place": "Ryukyu Islands region (simulated)", "mag": 5.1,
                   "lat": 26.2, "lon": 127.7}]
    return quakes, live


def quake_risk_at(points, quakes):
    """0-1 seismic risk for a set of points given quake list."""
    risk = 0.0
    for q in quakes:
        for (lat, lon) in points:
            d = haversine_km(q["lat"], q["lon"], lat, lon)
            if d < 800:
                risk += max(0.0, (q["mag"] - 4.0) / 4.0) * max(0.0, 1 - d / 800)
    return round(min(1.0, risk), 3)


# ---------------------------------------------------------------------------
# 4. Geopolitical tension — GDELT 2.0 news volume per country
# ---------------------------------------------------------------------------
def fetch_geopolitical(countries):
    """Returns {country: {index, articles, live}}"""
    out = {}
    for c in countries:
        try:
            url = ("https://api.gdeltproject.org/api/v2/doc/doc"
                   f"?query=%22{c}%22%20(sanctions%20OR%20strike%20OR%20conflict%20OR%20blockade%20OR%20tariff)"
                   "&mode=artlist&maxrecords=75&timespan=3d&format=json")
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            arts = resp.json().get("articles", [])
            idx = min(1.0, len(arts) / 75 * 0.7 + BASE_GEO.get(c, 0.2) * 0.5)
            out[c] = {"index": round(idx, 3), "articles": len(arts), "live": True}
        except Exception:
            base = BASE_GEO.get(c, 0.2)
            out[c] = {"index": round(min(1.0, base + random.uniform(0, 0.08)), 3),
                      "articles": 0, "live": False}
    return out


# ---------------------------------------------------------------------------
# 5. Congestion / transport delays — hour-stable model per node
# ---------------------------------------------------------------------------
def congestion_at(node_id):
    now = dt.datetime.utcnow()
    rng = random.Random(node_id + now.strftime("%Y%m%d%H"))
    base = 0.5 if node_id.startswith("P-") else 0.35
    weekly = 0.15 * math.sin((now.weekday() * 24 + now.hour) / 168 * 2 * math.pi)
    return round(min(1.0, max(0.05, base + weekly + rng.uniform(-0.15, 0.25))), 3)


# ---------------------------------------------------------------------------
# Route conditions bundle (used by the Route Risk Planner)
# ---------------------------------------------------------------------------
def route_conditions(origin_id, dest_id, mode):
    o, d = NODE_INDEX[origin_id], NODE_INDEX[dest_id]
    waypoints = great_circle_points(o[3], o[4], d[3], d[4], n=7)
    sample = [waypoints[0], waypoints[len(waypoints) // 2], waypoints[-1]]

    wx = fetch_weather_points(sample)
    weather_sev = max(w["severity"] for w in wx)
    waves_m, waves_live = (0.0, True)
    if mode == "Ocean":
        waves_m, waves_live = fetch_waves([waypoints[len(waypoints) // 2]])
        weather_sev = round(min(1.0, weather_sev + max(0.0, waves_m - 1.5) / 6), 3)

    quakes, quakes_live = fetch_earthquakes()
    q_risk = quake_risk_at([(o[3], o[4]), (d[3], d[4])], quakes)

    geo = fetch_geopolitical(sorted({o[2], d[2]}))
    geo_idx = max(v["index"] for v in geo.values())

    cong = max(congestion_at(origin_id), congestion_at(dest_id))
    dist = haversine_km(o[3], o[4], d[3], d[4]) * (1.25 if mode == "Ocean" else 1.0)

    return {
        "origin": o, "dest": d, "mode": mode, "waypoints": waypoints,
        "weather_points": wx, "weather_severity": weather_sev,
        "waves_m": waves_m, "waves_live": waves_live,
        "quakes": quakes, "quakes_live": quakes_live, "quake_risk": q_risk,
        "geo": geo, "geo_index": geo_idx,
        "congestion": cong, "distance_km": round(dist),
        "reliability": min(o[5], d[5]),
        "live": {"weather": any(w["live"] for w in wx),
                 "quakes": quakes_live,
                 "geo": any(v["live"] for v in geo.values())},
        "fetched_at": dt.datetime.utcnow().isoformat()[:19] + "Z",
    }


# ---------------------------------------------------------------------------
# Network snapshot (used by the Live Monitor + Fleet tabs)
# ---------------------------------------------------------------------------
WATCHLIST = ["China", "USA", "India", "Germany", "Singapore", "UAE", "UK", "Hong Kong"]


def network_snapshot():
    pts = [(n[3], n[4]) for n in ALL_NODES]
    wx = fetch_weather_points(pts)
    weather = {n[0]: w for n, w in zip(ALL_NODES, wx)}
    quakes, quakes_live = fetch_earthquakes()
    geo = fetch_geopolitical(WATCHLIST)
    congestion = {n[0]: congestion_at(n[0]) for n in ALL_NODES}
    return {
        "weather": weather, "quakes": quakes, "quakes_live": quakes_live,
        "geo": geo, "congestion": congestion,
        "fetched_at": dt.datetime.utcnow().isoformat()[:19] + "Z",
    }


def geo_index_for(country, geo):
    if country in geo:
        return geo[country]["index"]
    return BASE_GEO.get(country, 0.2)
