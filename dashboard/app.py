"""
dashboard/app.py
────────────────
Plotly Dash dashboard for Government Procurement Intelligence.

Features:
  • KPI cards: total contracts, total value, % flagged, countries covered
  • Choropleth map: anomaly rate by country
  • Bar chart: top sectors by flagged contracts
  • Time series: contract volume over time
  • Filterable data table with CSV download
  • Filters: country, sector, year, anomaly type
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import dash
from dash import Dash, dcc, html, dash_table, Input, Output, callback
import dash_bootstrap_components as dbc

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ingestion.utils import get_processed_data_dir, setup_logger

logger = setup_logger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load star-schema CSVs into DataFrames for the dashboard."""
    marts = get_processed_data_dir("marts")
    tables = {}
    for name in ("fact_contracts", "dim_vendors", "dim_buyers",
                  "dim_countries", "dim_sectors", "dim_date"):
        path = marts / f"{name}.csv"
        if path.exists():
            tables[name] = pd.read_csv(path)
            logger.info("Loaded %s: %d rows", name, len(tables[name]))
        else:
            tables[name] = pd.DataFrame()
            logger.warning("Missing %s — using empty DataFrame.", path)
    return tables


def prepare_data(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Join fact_contracts with dimensions and prepare for dashboarding.
    """
    fact = tables["fact_contracts"].copy()
    if fact.empty:
        return fact

    # Numeric casting
    for col in ("contract_amount_usd", "num_tenderers", "award_to_publish_gap_days"):
        if col in fact.columns:
            fact[col] = pd.to_numeric(fact[col], errors="coerce")

    # Boolean casting
    for col in ("is_single_bid", "is_fast_award", "is_price_outlier", "is_repeat_vendor"):
        if col in fact.columns:
            fact[col] = fact[col].astype(bool)

    # Join country info
    countries = tables["dim_countries"]
    if not countries.empty and "country_id" in fact.columns:
        fact = fact.merge(
            countries[["country_id", "country_name", "iso3", "cpi_score"]],
            on="country_id", how="left",
        )

    # Join sector info
    sectors = tables["dim_sectors"]
    if not sectors.empty and "sector_id" in fact.columns:
        fact = fact.merge(
            sectors[["sector_id", "sector_name"]],
            on="sector_id", how="left",
        )

    # Join date info
    dates = tables["dim_date"]
    if not dates.empty and "date_id" in fact.columns:
        fact = fact.merge(
            dates[["date_id", "full_date", "year", "quarter", "month_name"]],
            on="date_id", how="left",
        )

    # Mark any-flagged
    flag_cols = [c for c in fact.columns if c.startswith("is_")]
    if flag_cols:
        fact["is_any_flag"] = fact[flag_cols].any(axis=1)
    else:
        fact["is_any_flag"] = False

    return fact


# ──────────────────────────────────────────────────────────────────────────────
# Load data at module level
# ──────────────────────────────────────────────────────────────────────────────

_tables = load_dashboard_data()
DF = prepare_data(_tables)

# ──────────────────────────────────────────────────────────────────────────────
# Helper: safe dropdown options
# ──────────────────────────────────────────────────────────────────────────────

def _options(col: str) -> list[dict]:
    if DF.empty or col not in DF.columns:
        return []
    vals = sorted(DF[col].dropna().unique())
    return [{"label": v, "value": v} for v in vals]


# ──────────────────────────────────────────────────────────────────────────────
# App layout
# ──────────────────────────────────────────────────────────────────────────────

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Procurement Intelligence Dashboard",
    suppress_callback_exceptions=True,
)

# ── KPI helper ────────────────────────────────────────────────────────────────

def _kpi_card(title: str, value: str, color: str = "#17a2b8") -> dbc.Card:
    return dbc.Card(
        dbc.CardBody([
            html.H6(title, className="card-title text-muted mb-1",
                     style={"fontSize": "0.85rem"}),
            html.H3(value, className="card-text fw-bold",
                     style={"color": color}),
        ]),
        className="shadow-sm",
        style={"backgroundColor": "#2b2b2b", "border": f"1px solid {color}30",
               "borderRadius": "12px"},
    )


# ── Sidebar filters ──────────────────────────────────────────────────────────

sidebar = dbc.Col([
    html.H5("🔍 Filters", className="text-light mb-3"),

    html.Label("Country", className="text-muted"),
    dcc.Dropdown(
        id="filter-country",
        options=_options("country_name"),
        multi=True,
        placeholder="All countries",
        style={"backgroundColor": "#1e1e1e", "color": "#fff"},
    ),

    html.Label("Sector", className="text-muted mt-3"),
    dcc.Dropdown(
        id="filter-sector",
        options=_options("sector_name"),
        multi=True,
        placeholder="All sectors",
        style={"backgroundColor": "#1e1e1e", "color": "#fff"},
    ),

    html.Label("Year", className="text-muted mt-3"),
    dcc.Dropdown(
        id="filter-year",
        options=_options("year"),
        multi=True,
        placeholder="All years",
        style={"backgroundColor": "#1e1e1e", "color": "#fff"},
    ),

    html.Label("Anomaly Type", className="text-muted mt-3"),
    dcc.Dropdown(
        id="filter-anomaly",
        options=[
            {"label": "Single Bid", "value": "is_single_bid"},
            {"label": "Fast Award", "value": "is_fast_award"},
            {"label": "Price Outlier", "value": "is_price_outlier"},
            {"label": "Repeat Vendor", "value": "is_repeat_vendor"},
        ],
        multi=True,
        placeholder="All anomaly types",
        style={"backgroundColor": "#1e1e1e", "color": "#fff"},
    ),

], width=2, className="bg-dark p-3", style={"minHeight": "100vh"})


# ── Main content ──────────────────────────────────────────────────────────────

main_content = dbc.Col([
    # Header
    html.Div([
        html.H2("🏛️ Government Procurement Intelligence",
                className="text-light mb-0"),
        html.P("Anomaly detection & analytics dashboard",
               className="text-muted"),
    ], className="mb-4 mt-3"),

    # KPI row
    dbc.Row(id="kpi-row", className="mb-4 g-3"),

    # Charts row 1
    dbc.Row([
        dbc.Col(dcc.Graph(id="choropleth-map"), width=6),
        dbc.Col(dcc.Graph(id="sector-bar"), width=6),
    ], className="mb-4"),

    # Charts row 2
    dbc.Row([
        dbc.Col(dcc.Graph(id="time-series"), width=12),
    ], className="mb-4"),

    # Data table
    html.H5("📋 Flagged Contracts", className="text-light mb-2"),
    html.Div(id="download-btn-container", className="mb-2"),
    html.Div(id="data-table-container"),

], width=10, className="p-3")


app.layout = dbc.Container(
    dbc.Row([sidebar, main_content]),
    fluid=True,
    style={"backgroundColor": "#1a1a2e"},
)


# ──────────────────────────────────────────────────────────────────────────────
# Callbacks
# ──────────────────────────────────────────────────────────────────────────────

@callback(
    Output("kpi-row", "children"),
    Output("choropleth-map", "figure"),
    Output("sector-bar", "figure"),
    Output("time-series", "figure"),
    Output("data-table-container", "children"),
    Output("download-btn-container", "children"),
    Input("filter-country", "value"),
    Input("filter-sector", "value"),
    Input("filter-year", "value"),
    Input("filter-anomaly", "value"),
)
def update_dashboard(countries, sectors, years, anomalies):
    """Master callback: filters data and updates all dashboard components."""
    df = DF.copy()

    # ── Apply filters ─────────────────────────────────────────────────────
    if countries:
        df = df[df["country_name"].isin(countries)]
    if sectors:
        df = df[df["sector_name"].isin(sectors)]
    if years:
        df = df[df["year"].isin(years)]
    if anomalies:
        mask = pd.Series(False, index=df.index)
        for col in anomalies:
            if col in df.columns:
                mask |= df[col].astype(bool)
        df = df[mask]

    # ── KPI cards ─────────────────────────────────────────────────────────
    total_contracts = len(df)
    total_value = df["contract_amount_usd"].sum() if "contract_amount_usd" in df.columns else 0
    pct_flagged = (
        100 * df["is_any_flag"].sum() / max(total_contracts, 1)
        if "is_any_flag" in df.columns else 0
    )
    n_countries = df["country_name"].nunique() if "country_name" in df.columns else 0

    kpis = dbc.Row([
        dbc.Col(_kpi_card("Total Contracts", f"{total_contracts:,}", "#17a2b8"), width=3),
        dbc.Col(_kpi_card("Total Value (USD)", f"${total_value:,.0f}", "#28a745"), width=3),
        dbc.Col(_kpi_card("% Flagged", f"{pct_flagged:.1f}%", "#ffc107"), width=3),
        dbc.Col(_kpi_card("Countries", f"{n_countries}", "#6f42c1"), width=3),
    ])

    # ── Choropleth ────────────────────────────────────────────────────────
    if "iso3" in df.columns and "is_any_flag" in df.columns and not df.empty:
        country_agg = (
            df.groupby("iso3")
            .agg(anomaly_rate=("is_any_flag", "mean"),
                 total=("contract_id", "count"))
            .reset_index()
        )
        country_agg["anomaly_rate"] = (country_agg["anomaly_rate"] * 100).round(1)
        fig_map = px.choropleth(
            country_agg, locations="iso3",
            color="anomaly_rate",
            color_continuous_scale="YlOrRd",
            labels={"anomaly_rate": "Anomaly Rate (%)"},
            title="Anomaly Rate by Country",
        )
        fig_map.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            geo=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=0, r=0, t=40, b=0),
        )
    else:
        fig_map = go.Figure()
        fig_map.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[dict(text="No data", showarrow=False, font=dict(size=20))],
        )

    # ── Sector bar chart ──────────────────────────────────────────────────
    if "sector_name" in df.columns and "is_any_flag" in df.columns and not df.empty:
        sector_flags = (
            df[df["is_any_flag"]]
            .groupby("sector_name")["contract_id"]
            .count()
            .nlargest(10)
            .reset_index()
            .rename(columns={"contract_id": "flagged_count"})
        )
        fig_bar = px.bar(
            sector_flags, x="flagged_count", y="sector_name",
            orientation="h",
            title="Top Sectors by Flagged Contracts",
            color="flagged_count",
            color_continuous_scale="Reds",
        )
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=0, r=0, t=40, b=0),
        )
    else:
        fig_bar = go.Figure()
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[dict(text="No data", showarrow=False, font=dict(size=20))],
        )

    # ── Time series ───────────────────────────────────────────────────────
    if "year" in df.columns and not df.empty:
        ts = (
            df.groupby("year")
            .agg(contracts=("contract_id", "count"),
                 flagged=("is_any_flag", "sum"))
            .reset_index()
        )
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=ts["year"], y=ts["contracts"],
            name="Total Contracts", mode="lines+markers",
            line=dict(color="#17a2b8", width=3),
        ))
        fig_ts.add_trace(go.Bar(
            x=ts["year"], y=ts["flagged"],
            name="Flagged Contracts",
            marker_color="#ffc107", opacity=0.7,
        ))
        fig_ts.update_layout(
            title="Contract Volume Over Time",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Year", yaxis_title="Count",
            margin=dict(l=0, r=0, t=40, b=0),
        )
    else:
        fig_ts = go.Figure()
        fig_ts.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[dict(text="No data", showarrow=False, font=dict(size=20))],
        )

    # ── Data table (flagged contracts only) ───────────────────────────────
    display_cols = [
        "contract_id", "country_name", "sector_name",
        "contract_amount_usd", "procurement_method",
        "is_single_bid", "is_fast_award", "is_price_outlier",
        "is_repeat_vendor", "source",
    ]
    available_cols = [c for c in display_cols if c in df.columns]

    flagged_df = df[df.get("is_any_flag", pd.Series(False, index=df.index))]
    table_df = flagged_df[available_cols].head(500) if available_cols else pd.DataFrame()

    data_table = dash_table.DataTable(
        id="flagged-table",
        columns=[{"name": c.replace("_", " ").title(), "id": c} for c in available_cols],
        data=table_df.to_dict("records"),
        page_size=15,
        sort_action="native",
        filter_action="native",
        export_format="csv",
        style_table={"overflowX": "auto"},
        style_header={
            "backgroundColor": "#2b2b2b",
            "color": "#17a2b8",
            "fontWeight": "bold",
            "border": "1px solid #444",
        },
        style_cell={
            "backgroundColor": "#1e1e1e",
            "color": "#d4d4d4",
            "border": "1px solid #333",
            "textAlign": "left",
            "whiteSpace": "normal",
            "height": "auto",
            "maxWidth": "200px",
        },
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#252525"},
        ],
    )

    download_btn = html.Div()  # Export is built into DataTable via export_format

    return kpis, fig_map, fig_bar, fig_ts, data_table, download_btn


# ──────────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────────

server = app.server  # For gunicorn / production deployment

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
