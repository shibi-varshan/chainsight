# 🔗 ChainSight — AI-Driven Supply Chain Risk Prediction Platform

**Hackathon problem PS03:** a predictive analytics platform that ingests real-time supply chain data, identifies potential risks, predicts disruptions, and recommends mitigation strategies to minimize business impact.

## Run it

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Opens at http://localhost:8501. Internet recommended (live APIs) but not required — every source has an automatic fallback.

## The 4 screens

**🧭 Route Risk Planner (the star feature).** Pick water transport (16 major seaports, port → port) or air shipment (16 cargo airports, airport → airport), your cargo type and value, and hit Analyze. ChainSight samples live conditions along the actual great-circle route and returns: an overall disruption probability gauge (%), the share of risk from every factor (weather events, seismic, geopolitical tension, transport delays/congestion, supplier/handling failures, route length, mode), the specific disruptions that can happen on that lane with likelihoods, estimated transit time + expected delay days, dollar value-at-risk, a route map with live earthquake markers, and ranked prevention actions — each with a *quantified* risk reduction ("−18 pts → 24% risk"), computed by re-running the ML model with that factor mitigated (true counterfactuals).

**🌍 Live Risk Monitor.** World map of all 32 ports/airports colored by live weather severity, active fleet lanes colored by predicted risk, USGS earthquakes, GDELT geopolitical tension watchlist, and most-congested nodes.

**📦 Fleet & Alerts.** Eight in-transit shipments scored in real time, KPI cards (value in transit / value at risk), automatic high-risk alerts, and a per-shipment inspector with top factors and mitigations.

**🧠 Model & Data.** Feature importance ("what the AI learned matters most") and the live data pipeline table.

## Live data (all free, keyless)

Open-Meteo forecast (weather at any point on the route), Open-Meteo Marine (wave height for ocean legs), USGS (earthquakes M4.5+ last 24h), GDELT 2.0 (news volume on sanctions/strikes/conflict per country → tension index), plus an hour-stable congestion model per node. Refreshes every 10 minutes; every fetcher degrades gracefully to realistic simulated values so the demo never breaks on stage.

## The AI

Gradient Boosting classifier (scikit-learn) trained on 6,000 historical shipments with a realistic disruption-generating process; ~0.90 hold-out AUC. Risk % = model probability over 7 live features. Factor breakdown = feature importance × live factor intensity, normalized to 100%. Mitigation impact = model probability delta with the factor fixed at its mitigated value.

## Pitch (30 seconds)

Disruptions cost companies 6-10% of annual revenue, and teams find out *after* the port closes. ChainSight flips that: before you book a shipment, it fuses live weather, ocean waves, earthquakes, and geopolitical news along your exact route, predicts the disruption probability, shows which factor drives it, quantifies the dollars at risk — and tells you the exact action that cuts the risk the most, with the percentage-point improvement attached. Free public APIs, one Python command, works offline.
