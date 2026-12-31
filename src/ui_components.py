import json
from typing import Dict

import pandas as pd
import streamlit as st

from src.config import (
    CLEANING_REPORT_PATH,
    EDA_SUMMARY_PATH,
    MODEL_PATH,
)
from src.data_preprocessing import load_processed_dataset
from src.prediction import load_model_metrics, load_trained_model

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #F6F8FB;
    color: #111827;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F2342 0%, #1B365D 100%);
    border-right: 1px solid #1E3A5F;
}

section[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.45rem;
    transition: all 0.18s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.14);
    border-color: rgba(255, 255, 255, 0.28);
}

.hero-card {
    background: linear-gradient(135deg, #0F2342 0%, #1B365D 55%, #2B6CB0 100%);
    border-radius: 16px;
    padding: 2.1rem 2.3rem;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 28px rgba(15, 35, 66, 0.14);
}

.hero-kicker {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    color: #E2E8F0;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.85rem;
}

.hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    line-height: 1.18;
    margin: 0 0 0.6rem 0;
    color: #FFFFFF;
}

.hero-subtitle {
    font-size: 1rem;
    line-height: 1.58;
    color: #E2E8F0;
    max-width: 780px;
    margin: 0;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    height: 100%;
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0F2342;
    margin-bottom: 0.2rem;
}

.kpi-note {
    font-size: 0.8rem;
    color: #64748B;
}

.info-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}

.info-panel h3 {
    margin-top: 0;
    margin-bottom: 0.65rem;
    color: #0F2342;
    font-size: 1.1rem;
    font-weight: 700;
}

.info-panel p, .info-panel li {
    color: #334155;
    font-size: 0.94rem;
    line-height: 1.6;
}

.prediction-banner {
    background: linear-gradient(135deg, #0F2342 0%, #1B365D 100%);
    border-radius: 16px;
    padding: 1.85rem 2rem;
    color: #FFFFFF;
    margin-top: 1.25rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 12px 24px rgba(15, 35, 66, 0.16);
}

.prediction-label {
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #CBD5E1;
    margin-bottom: 0.35rem;
}

.prediction-amount {
    font-size: 2.5rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 0.35rem;
}

.prediction-meta {
    font-size: 0.95rem;
    color: #E2E8F0;
}

.section-heading {
    font-size: 1.3rem;
    font-weight: 800;
    color: #0F2342;
    margin: 0.5rem 0 0.8rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 2px solid #E2E8F0;
}

.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.65rem;
}

.styled-table-wrap {
    width: 100%;
    overflow-x: auto;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.03);
    margin: 0.5rem 0 1rem 0;
}

.styled-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}

.styled-table thead tr {
    background-color: #0F2342;
    color: #FFFFFF;
    text-align: left;
}

.styled-table th, .styled-table td {
    padding: 0.65rem 0.9rem;
    border-bottom: 1px solid #E2E8F0;
    white-space: nowrap;
}

.styled-table tbody tr:nth-child(even) {
    background-color: #F8FAFC;
}

.styled-table tbody tr:hover {
    background-color: #EFF6FF;
}

.tech-badge {
    background: #EFF6FF;
    color: #1B365D;
    border: 1px solid #BFDBFE;
    border-radius: 999px;
    padding: 0.32rem 0.8rem;
    font-size: 0.8rem;
    font-weight: 600;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1B365D 0%, #2B6CB0 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.4rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0F2342 0%, #1E4E8C 100%);
}
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(text: str) -> None:
    st.markdown(
        f'<div class="section-heading">{text}</div>',
        unsafe_allow_html=True,
    )


def render_styled_table(dataframe: pd.DataFrame, include_index: bool = False) -> None:
    table_html = dataframe.to_html(
        index=include_index,
        classes="styled-table",
        border=0,
        escape=True,
    )
    st.markdown(
        f'<div class="styled-table-wrap">{table_html}</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_cached_model():
    return load_trained_model(MODEL_PATH)


@st.cache_data
def get_cached_dataset() -> pd.DataFrame:
    return load_processed_dataset()


@st.cache_data
def get_cached_metrics() -> Dict:
    return load_model_metrics()


@st.cache_data
def get_cached_cleaning_report() -> Dict:
    with CLEANING_REPORT_PATH.open("r", encoding="utf-8") as report_file:
        return json.load(report_file)


@st.cache_data
def get_cached_eda_summary() -> Dict:
    with EDA_SUMMARY_PATH.open("r", encoding="utf-8") as summary_file:
        return json.load(summary_file)


@st.cache_data
def get_zipcode_reference_table() -> pd.DataFrame:
    dataframe = get_cached_dataset()
    return (
        dataframe.groupby("zipcode", as_index=False)[
            ["lat", "long", "sqft_living15", "sqft_lot15"]
        ]
        .median()
        .sort_values("zipcode")
        .reset_index(drop=True)
    )
