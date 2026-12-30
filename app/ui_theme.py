"""Reusable UI theme, SVG graphics, and presentation components for AspectIQ.

Pure presentation layer: does not alter any ML/inference, preprocessing, or data logic.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------------------------

PALETTE = {
    "navy_deep": "#071638",
    "navy_dark": "#0B2252",
    "navy_mid": "#0E2D6B",
    "blue_primary": "#1479F8",
    "blue_hover": "#0F67D8",
    "cyan_accent": "#20C8F5",
    "white": "#FFFFFF",
    "panel_light": "#F2F6FF",
    "border_soft": "#DCE7FA",
    "text_dark": "#0F172A",
    "text_muted": "#475569",
    "text_subtle": "#64748B",
    "positive": "#16A34A",
    "positive_bright": "#22C55E",
    "positive_bg": "#DCFCE7",
    "positive_text": "#15803D",
    "negative": "#DC2626",
    "negative_bright": "#EF4444",
    "negative_bg": "#FEE2E2",
    "negative_text": "#B91C1C",
    "neutral": "#64748B",
    "neutral_dark": "#475569",
    "neutral_bg": "#E2E8F0",
    "neutral_text": "#334155",
}

SENTIMENT_COLOR_MAP = {
    "Positive": PALETTE["positive"],
    "Negative": PALETTE["negative"],
    "Neutral": PALETTE["neutral"],
}

NAV_ITEMS = [
    "Dashboard",
    "Bulk Review Analysis",
    "About Model",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "integrated_evaluation.json"

_panel_counter = 0


# ---------------------------------------------------------------------------
# SAFE RAW HTML RENDERING HELPERS (NO MARKDOWN CODE-BLOCK MISINTERPRETATION)
# ---------------------------------------------------------------------------

def render_html(markup: str) -> None:
    """Render trusted HTML markup without Markdown indented-code-block parsing."""
    if hasattr(st, "html"):
        st.html(markup)
    else:
        compact = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
        st.markdown(compact, unsafe_allow_html=True)


def render_sidebar_html(markup: str) -> None:
    """Render trusted HTML markup in the sidebar without Markdown parsing issues."""
    if hasattr(st.sidebar, "html"):
        st.sidebar.html(markup)
    else:
        compact = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
        st.sidebar.markdown(compact, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# INLINE SVG ASSETS (NO EXTERNAL NETWORK DEPENDENCIES)
# ---------------------------------------------------------------------------

def _svg_data_uri(svg: str) -> str:
    encoded = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


_WAVE_BG_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">'
    '<defs>'
    '<radialGradient id="g1" cx="78%" cy="10%" r="52%">'
    '<stop offset="0%" stop-color="#20C8F5" stop-opacity="0.22"/>'
    '<stop offset="48%" stop-color="#1479F8" stop-opacity="0.10"/>'
    '<stop offset="100%" stop-color="#071638" stop-opacity="0"/>'
    '</radialGradient>'
    '<radialGradient id="g2" cx="15%" cy="88%" r="45%">'
    '<stop offset="0%" stop-color="#1479F8" stop-opacity="0.24"/>'
    '<stop offset="60%" stop-color="#0B2252" stop-opacity="0.06"/>'
    '<stop offset="100%" stop-color="#071638" stop-opacity="0"/>'
    '</radialGradient>'
    '<linearGradient id="w1" x1="0%" y1="0%" x2="100%" y2="0%">'
    '<stop offset="0%" stop-color="#1479F8" stop-opacity="0.02"/>'
    '<stop offset="45%" stop-color="#20C8F5" stop-opacity="0.28"/>'
    '<stop offset="100%" stop-color="#1479F8" stop-opacity="0.04"/>'
    '</linearGradient>'
    '<linearGradient id="w2" x1="0%" y1="0%" x2="100%" y2="0%">'
    '<stop offset="0%" stop-color="#20C8F5" stop-opacity="0.0"/>'
    '<stop offset="55%" stop-color="#1479F8" stop-opacity="0.22"/>'
    '<stop offset="100%" stop-color="#20C8F5" stop-opacity="0.08"/>'
    '</linearGradient>'
    '</defs>'
    '<rect width="1440" height="900" fill="#071638"/>'
    '<rect width="1440" height="900" fill="url(#g1)"/>'
    '<rect width="1440" height="900" fill="url(#g2)"/>'
    '<path d="M-80 180 C 260 40, 520 310, 880 140 C 1140 20, 1290 120, 1520 60" fill="none" stroke="url(#w1)" stroke-width="2.2"/>'
    '<path d="M-80 205 C 280 65, 540 335, 900 165 C 1160 45, 1310 145, 1520 85" fill="none" stroke="url(#w2)" stroke-width="1.3"/>'
    '<path d="M-60 760 C 240 610, 520 860, 880 710 C 1140 600, 1300 720, 1520 640" fill="none" stroke="url(#w1)" stroke-width="2"/>'
    '<path d="M-60 790 C 260 645, 540 885, 900 740 C 1160 635, 1320 755, 1520 675" fill="none" stroke="url(#w2)" stroke-width="1.2"/>'
    '<path d="M-40 820 C 310 700, 620 910, 1020 780 C 1220 715, 1360 790, 1520 730 L1520 900 L-40 900 Z" fill="#0B2252" fill-opacity="0.34"/>'
    '</svg>'
)

_SIDEBAR_WAVE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 900" preserveAspectRatio="xMidYMid slice">'
    '<defs>'
    '<linearGradient id="sg" x1="0%" y1="0%" x2="0%" y2="100%">'
    '<stop offset="0%" stop-color="#071638"/>'
    '<stop offset="55%" stop-color="#091D47"/>'
    '<stop offset="100%" stop-color="#06122E"/>'
    '</linearGradient>'
    '<linearGradient id="sw1" x1="0%" y1="0%" x2="100%" y2="0%">'
    '<stop offset="0%" stop-color="#1479F8" stop-opacity="0.06"/>'
    '<stop offset="50%" stop-color="#20C8F5" stop-opacity="0.45"/>'
    '<stop offset="100%" stop-color="#1479F8" stop-opacity="0.06"/>'
    '</linearGradient>'
    '</defs>'
    '<rect width="240" height="900" fill="url(#sg)"/>'
    '<path d="M-20 640 C 50 580, 110 700, 180 635 C 215 600, 235 620, 260 600" fill="none" stroke="url(#sw1)" stroke-width="2"/>'
    '<path d="M-20 662 C 55 602, 115 722, 185 657 C 220 622, 240 642, 260 622" fill="none" stroke="url(#sw1)" stroke-width="1.2" opacity="0.7"/>'
    '<path d="M-20 684 C 60 624, 120 744, 190 679 C 225 644, 245 664, 260 644" fill="none" stroke="url(#sw1)" stroke-width="0.9" opacity="0.45"/>'
    '</svg>'
)

_NAV_ICON_HOME = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5"/></svg>'
)
_NAV_ICON_HOME_INACTIVE = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#CBD5E1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5"/></svg>'
)
_NAV_ICON_BULK = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#CBD5E1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>'
)
_NAV_ICON_BULK_ACTIVE = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>'
)
_NAV_ICON_INFO = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#CBD5E1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
)
_NAV_ICON_INFO_ACTIVE = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
)

LOGO_BRAIN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80" width="52" height="52" aria-hidden="true">'
    '<defs>'
    '<linearGradient id="aiqBrainGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#20C8F5"/>'
    '<stop offset="100%" stop-color="#1479F8"/>'
    '</linearGradient>'
    '<filter id="aiqGlow" x="-30%" y="-30%" width="160%" height="160%">'
    '<feGaussianBlur stdDeviation="2.2" result="blur"/>'
    '<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
    '</filter>'
    '</defs>'
    '<g fill="none" stroke="url(#aiqBrainGrad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" filter="url(#aiqGlow)">'
    '<path d="M39 14c-6 0-11 4-12 10-5 1-9 6-9 11 0 4 2 7 5 9-1 2-1 4-1 6 0 6 5 11 11 11 2 0 4-.5 6-1.5V14z"/>'
    '<path d="M41 14c6 0 11 4 12 10 5 1 9 6 9 11 0 4-2 7-5 9 1 2 1 4 1 6 0 6-5 11-11 11-2 0-4-.5-6-1.5V14z"/>'
    '<path d="M30 28c3 0 5 2 6 4M26 39c4 0 8 2 10 5M28 51c3-1 6-1 8 1"/>'
    '<path d="M50 28c-3 0-5 2-6 4M54 39c-4 0-8 2-10 5M52 51c-3-1-6-1-8 1"/>'
    '</g>'
    '<g fill="#20C8F5">'
    '<circle cx="29" cy="28" r="2.1"/><circle cx="25" cy="39" r="2.1"/><circle cx="27" cy="51" r="2.1"/>'
    '<circle cx="51" cy="28" r="2.1"/><circle cx="55" cy="39" r="2.1"/><circle cx="53" cy="51" r="2.1"/>'
    '</g>'
    '<line x1="40" y1="61" x2="40" y2="69" stroke="#20C8F5" stroke-width="2.4" stroke-linecap="round"/>'
    '<circle cx="40" cy="70" r="2.4" fill="#20C8F5"/>'
    '</svg>'
)

REVIEW_ILLUSTRATION_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 210 150" width="100%" height="124" style="max-width:195px;" aria-hidden="true">'
    '<defs>'
    '<linearGradient id="illCard" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#E8F1FF"/>'
    '<stop offset="100%" stop-color="#D4E5FF"/>'
    '</linearGradient>'
    '<linearGradient id="illLens" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#20C8F5" stop-opacity="0.32"/>'
    '<stop offset="100%" stop-color="#1479F8" stop-opacity="0.12"/>'
    '</linearGradient>'
    '</defs>'
    '<ellipse cx="106" cy="128" rx="76" ry="12" fill="#1479F8" fill-opacity="0.10"/>'
    '<rect x="26" y="42" width="108" height="72" rx="12" fill="#FFFFFF" stroke="#C7DAFC" stroke-width="1.5"/>'
    '<rect x="40" y="59" width="76" height="7" rx="3.5" fill="#CBD5E1"/>'
    '<rect x="40" y="74" width="60" height="7" rx="3.5" fill="#93C5FD"/>'
    '<rect x="40" y="89" width="68" height="7" rx="3.5" fill="#E2E8F0"/>'
    '<rect x="40" y="102" width="42" height="5" rx="2.5" fill="#BBF7D0"/>'
    '<rect x="88" y="14" width="96" height="36" rx="10" fill="url(#illCard)" stroke="#B8D2FC" stroke-width="1.2"/>'
    '<g fill="#F59E0B" transform="translate(99,24)">'
    '<polygon points="7,0 9.1,4.6 14,5.2 10.4,8.6 11.4,13.5 7,11.1 2.6,13.5 3.6,8.6 0,5.2 4.9,4.6"/>'
    '<polygon points="23,0 25.1,4.6 30,5.2 26.4,8.6 27.4,13.5 23,11.1 18.6,13.5 19.6,8.6 16,5.2 20.9,4.6"/>'
    '<polygon points="39,0 41.1,4.6 46,5.2 42.4,8.6 43.4,13.5 39,11.1 34.6,13.5 35.6,8.6 32,5.2 36.9,4.6"/>'
    '<polygon points="55,0 57.1,4.6 62,5.2 58.4,8.6 59.4,13.5 55,11.1 50.6,13.5 51.6,8.6 48,5.2 52.9,4.6"/>'
    '<polygon points="71,0 73.1,4.6 78,5.2 74.4,8.6 75.4,13.5 71,11.1 66.6,13.5 67.6,8.6 64,5.2 68.9,4.6" fill="#CBD5E1"/>'
    '</g>'
    '<rect x="116" y="64" width="68" height="44" rx="10" fill="#FFFFFF" stroke="#B8D2FC" stroke-width="1.3"/>'
    '<rect x="126" y="75" width="44" height="6" rx="3" fill="#CBD5E1"/>'
    '<rect x="126" y="87" width="32" height="6" rx="3" fill="#FCA5A5"/>'
    '<rect x="126" y="98" width="24" height="4" rx="2" fill="#E2E8F0"/>'
    '<circle cx="150" cy="82" r="24" fill="url(#illLens)" stroke="#1479F8" stroke-width="4.5"/>'
    '<path d="M137 73 a16 16 0 0 1 12-5" fill="none" stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round" opacity="0.85"/>'
    '<line x1="168" y1="100" x2="188" y2="120" stroke="#0B2252" stroke-width="7.5" stroke-linecap="round"/>'
    '<line x1="168" y1="100" x2="188" y2="120" stroke="#1479F8" stroke-width="4" stroke-linecap="round"/>'
    '</svg>'
)

HEADER_AI_NODES_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 48" width="108" height="42" class="aiq-header-nodes" aria-hidden="true">'
    '<defs><linearGradient id="hnG" x1="0%" y1="0%" x2="100%" y2="0%">'
    '<stop offset="0%" stop-color="#1479F8" stop-opacity="0.28"/>'
    '<stop offset="100%" stop-color="#20C8F5" stop-opacity="0.90"/>'
    '</linearGradient></defs>'
    '<g stroke="url(#hnG)" stroke-width="1.3" fill="none">'
    '<path d="M6 34 L34 20 L66 28 L92 12 L114 19"/>'
    '<path d="M18 12 L34 20 L54 10 L92 12"/>'
    '<path d="M34 20 L48 40 L82 36 L114 19"/>'
    '</g>'
    '<g fill="#20C8F5">'
    '<circle cx="6" cy="34" r="2.8" opacity="0.45"/>'
    '<circle cx="18" cy="12" r="2.4" opacity="0.55"/>'
    '<circle cx="34" cy="20" r="3.6" opacity="0.85"/>'
    '<circle cx="54" cy="10" r="2.5" opacity="0.7"/>'
    '<circle cx="66" cy="28" r="3.1" opacity="0.85"/>'
    '<circle cx="48" cy="40" r="2.2" opacity="0.5"/>'
    '<circle cx="82" cy="36" r="2.8" opacity="0.7"/>'
    '<circle cx="92" cy="12" r="3.8"/>'
    '<circle cx="114" cy="19" r="3.1"/>'
    '</g></svg>'
)

ICONS = {
    "doc": '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>',
    "keyboard": '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="2.5" y="5" width="19" height="14" rx="2"/><path d="M6 9h.01M10 9h.01M14 9h.01M18 9h.01M6 12h.01M10 12h.01M14 12h.01M18 12h.01M8 16h8"/></svg>',
    "target": '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "smile": '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>',
    "frown": '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>',
    "meh": '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="8" y1="15" x2="16" y2="15"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>',
    "chat": '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><circle cx="8" cy="10" r="1" fill="currentColor"/><circle cx="12" cy="10" r="1" fill="currentColor"/><circle cx="16" cy="10" r="1" fill="currentColor"/></svg>',
    "check": '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "chart": '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "database": '<svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
    "info": '<svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "cpu": '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "star": '<svg viewBox="0 0 24 24" width="17" height="17" fill="currentColor"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
    "upload": '<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="#1479F8" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "tag": '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>',
}


# ---------------------------------------------------------------------------
# GLOBAL CSS THEME
# ---------------------------------------------------------------------------

def inject_theme_css() -> None:
    """Inject the complete AspectIQ dark-navy & electric-blue SaaS stylesheet."""
    global _panel_counter
    _panel_counter = 0

    bg_uri = _svg_data_uri(_WAVE_BG_SVG)
    sb_uri = _svg_data_uri(_SIDEBAR_WAVE_SVG)

    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
  --aiq-navy-deep: #071638;
  --aiq-navy-dark: #0B2252;
  --aiq-blue: #1479F8;
  --aiq-cyan: #20C8F5;
  --aiq-white: #FFFFFF;
  --aiq-panel: #F2F6FF;
  --aiq-border: #DCE7FA;
  --aiq-text-dark: #0F172A;
  --aiq-text-muted: #475569;
  --aiq-pos: #16A34A;
  --aiq-neg: #DC2626;
  --aiq-neu: #64748B;
}}

html, body, [class*="css"] {{
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, sans-serif !important;
}}

/* Hide duplicate Streamlit multipage nav and footer chrome */
[data-testid="stSidebarNav"],
[data-testid="stSidebarNavSeparator"],
#MainMenu,
footer {{
  display: none !important;
}}

/* Transparent slim header & subtle Deploy button */
header[data-testid="stHeader"] {{
  background: transparent !important;
  backdrop-filter: none !important;
  height: 2.6rem !important;
}}
[data-testid="stAppDeployButton"] button {{
  background: rgba(11, 34, 82, 0.72) !important;
  border: 1px solid rgba(32, 200, 245, 0.30) !important;
  color: #E2E8F0 !important;
  border-radius: 8px !important;
  font-size: 0.76rem !important;
}}

/* Main canvas background with glowing blue waves */
[data-testid="stAppViewContainer"] {{
  background: #071638 url("{bg_uri}") center center / cover no-repeat fixed !important;
  overflow-x: hidden !important;
}}
[data-testid="stAppViewContainer"] > .main,
main[data-testid="stMain"] {{
  background: transparent !important;
  overflow-x: hidden !important;
}}
.main .block-container,
[data-testid="stMainBlockContainer"] {{
  padding: 2.2rem 1.4rem 1.8rem 1.4rem !important;
  max-width: 1440px !important;
  box-sizing: border-box !important;
}}

/* Compact, professional dark-navy sidebar */
section[data-testid="stSidebar"] {{
  background: #071638 url("{sb_uri}") center bottom / cover no-repeat !important;
  border-right: 1px solid rgba(32, 200, 245, 0.22) !important;
  box-shadow: 4px 0 24px rgba(3, 12, 34, 0.45) !important;
  width: 224px !important;
  min-width: 224px !important;
  max-width: 224px !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
  width: 224px !important;
  background: transparent !important;
  padding: 0.9rem 0.75rem 1rem 0.75rem !important;
}}
section[data-testid="stSidebar"][aria-expanded="false"] {{
  min-width: 0 !important;
  width: 0 !important;
  margin-left: 0 !important;
}}
section[data-testid="stSidebar"][aria-expanded="false"] > div:first-child {{
  width: 0 !important;
  padding: 0 !important;
}}

/* Sidebar collapse button visibility */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button,
[data-testid="stExpandSidebarButton"] {{
  color: #E2E8F0 !important;
  background: rgba(11, 34, 82, 0.85) !important;
  border: 1px solid rgba(32, 200, 245, 0.32) !important;
  border-radius: 8px !important;
}}

/* Sidebar brand block */
.aiq-brand {{
  text-align: center;
  padding: 0.35rem 0.15rem 0.75rem 0.15rem;
}}
.aiq-brand-logo {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 62px;
  height: 62px;
  border-radius: 16px;
  background: radial-gradient(circle at 50% 40%, rgba(32, 200, 245, 0.18), rgba(20, 121, 248, 0.05));
  border: 1px solid rgba(32, 200, 245, 0.28);
  margin-bottom: 0.5rem;
}}
.aiq-brand-name {{
  color: #FFFFFF;
  font-size: 1.42rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  margin: 0;
  line-height: 1.15;
}}
.aiq-brand-sub {{
  color: #93C5FD;
  font-size: 0.73rem;
  font-weight: 500;
  margin: 0.26rem 0 0 0;
  line-height: 1.32;
}}
.aiq-sidebar-divider {{
  height: 1px;
  background: linear-gradient(90deg, rgba(32,200,245,0), rgba(32,200,245,0.40), rgba(32,200,245,0));
  margin: 0.65rem 0 0.85rem 0;
}}

/* Sidebar radio navigation -> sleek SaaS pills (Streamlit 1.69 React Aria + legacy) */
section[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
  display: none !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"],
section[data-testid="stSidebar"] div[role="radiogroup"] {{
  display: flex !important;
  flex-direction: column !important;
  gap: 0.42rem !important;
  width: 100% !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
  display: flex !important;
  align-items: center !important;
  gap: 0.55rem !important;
  padding: 0.62rem 0.78rem !important;
  border-radius: 10px !important;
  border: 1px solid rgba(255, 255, 255, 0.04) !important;
  background: rgba(255, 255, 255, 0.03) !important;
  cursor: pointer !important;
  transition: all 0.16s ease !important;
  margin: 0 !important;
  width: 100% !important;
  box-sizing: border-box !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
  background: rgba(20, 121, 248, 0.18) !important;
  border-color: rgba(32, 200, 245, 0.30) !important;
}}
/* Hide default radio circle in React Aria Radio and legacy BaseWeb Radio */
section[data-testid="stSidebar"] [data-testid="stRadioOption"] input[type="radio"],
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]),
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
  display: none !important;
}}
/* Text color inside radio option */
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p,
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
  color: #CBD5E1 !important;
  font-size: 0.85rem !important;
  font-weight: 500 !important;
  margin: 0 !important;
  line-height: 1.25 !important;
  white-space: nowrap !important;
}}
/* Vector icons via ::before */
section[data-testid="stSidebar"] [data-testid="stRadioOption"]::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {{
  content: "";
  width: 16px;
  height: 16px;
  flex-shrink: 0;
  background-repeat: no-repeat;
  background-position: center;
  background-size: contain;
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(1) [data-testid="stRadioOption"]::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(1)::before {{
  background-image: url("{_NAV_ICON_HOME_INACTIVE}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(2) [data-testid="stRadioOption"]::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(2)::before {{
  background-image: url("{_NAV_ICON_BULK}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(3) [data-testid="stRadioOption"]::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(3)::before {{
  background-image: url("{_NAV_ICON_INFO}");
}}
/* Active nav pill */
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
  background: linear-gradient(90deg, #0C56C9 0%, #0845A3 100%) !important;
  border-color: rgba(32, 200, 245, 0.58) !important;
  box-shadow: 0 5px 16px rgba(20, 121, 248, 0.42) !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
  color: #FFFFFF !important;
  font-weight: 600 !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(1) [data-testid="stRadioOption"][data-selected="true"]::before,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(1) [data-testid="stRadioOption"]:has(input:checked)::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(1):has(input:checked)::before {{
  background-image: url("{_NAV_ICON_HOME}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(2) [data-testid="stRadioOption"][data-selected="true"]::before,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(2) [data-testid="stRadioOption"]:has(input:checked)::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(2):has(input:checked)::before {{
  background-image: url("{_NAV_ICON_BULK_ACTIVE}");
}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(3) [data-testid="stRadioOption"][data-selected="true"]::before,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(3) [data-testid="stRadioOption"]:has(input:checked)::before,
section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(3):has(input:checked)::before {{
  background-image: url("{_NAV_ICON_INFO_ACTIVE}");
}}

/* Sidebar multipage link buttons */
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
  padding: 0.58rem 0.78rem !important;
  border-radius: 10px !important;
  color: #CBD5E1 !important;
  font-size: 0.85rem !important;
  font-weight: 500 !important;
  border: 1px solid transparent !important;
}}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{
  background: rgba(20, 121, 248, 0.18) !important;
  border-color: rgba(32, 200, 245, 0.28) !important;
  color: #FFFFFF !important;
}}

.aiq-sidebar-foot {{
  margin-top: 1.8rem;
  padding: 0.85rem 0.65rem;
  text-align: center;
  color: #BFDBFE;
  font-size: 0.78rem;
  font-weight: 500;
  line-height: 1.45;
  border-radius: 12px;
  background: rgba(11, 34, 82, 0.52);
  border: 1px solid rgba(32, 200, 245, 0.18);
}}

section[data-testid="stSidebar"] button[kind="secondary"] {{
  background: rgba(255, 255, 255, 0.06) !important;
  color: #E2E8F0 !important;
  border: 1px solid rgba(147, 197, 253, 0.30) !important;
  border-radius: 9px !important;
  font-size: 0.76rem !important;
  padding: 0.3rem 0.6rem !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
  background: rgba(20, 121, 248, 0.24) !important;
  border-color: rgba(32, 200, 245, 0.50) !important;
}}

/* ------------------------------------------------------------
   PAGE HEADER
   ------------------------------------------------------------ */
.aiq-header {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.85rem;
  padding: 0.2rem 0 0.85rem 0;
  border-bottom: 1px solid rgba(32, 200, 245, 0.20);
  margin-bottom: 0.95rem;
  flex-wrap: wrap;
}}
.aiq-header-left {{
  display: flex;
  align-items: center;
  gap: 0.78rem;
  min-width: 0;
}}
.aiq-header-icon {{
  width: 44px;
  height: 44px;
  border-radius: 12px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #1479F8 0%, #20C8F5 100%);
  color: #FFFFFF;
  box-shadow: 0 7px 20px rgba(20, 121, 248, 0.38);
  flex-shrink: 0;
}}
.aiq-header-title {{
  color: #FFFFFF !important;
  font-size: 1.65rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  margin: 0;
  line-height: 1.18;
}}
.aiq-header-sub {{
  color: #BFDBFE !important;
  font-size: 0.88rem;
  font-weight: 400;
  margin: 0.14rem 0 0 0;
}}
.aiq-header-right {{
  display: flex;
  align-items: center;
  gap: 0.7rem;
  flex-shrink: 0;
}}
.aiq-status-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  padding: 0.38rem 0.82rem;
  border-radius: 999px;
  background: rgba(11, 34, 82, 0.82);
  border: 1px solid rgba(34, 197, 94, 0.52);
  color: #DCFCE7;
  font-size: 0.76rem;
  font-weight: 600;
  white-space: nowrap;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
}}
.aiq-status-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #22C55E;
  box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.24);
}}
.aiq-status-pill.standby {{
  border-color: rgba(32, 200, 245, 0.52);
  color: #E0F2FE;
}}
.aiq-status-pill.standby .aiq-status-dot {{
  background: #20C8F5;
  box-shadow: 0 0 0 3px rgba(32, 200, 245, 0.24);
}}

/* ------------------------------------------------------------
   KPI STAT CARDS ROW
   ------------------------------------------------------------ */
.aiq-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.72rem;
  width: 100%;
  box-sizing: border-box;
}}
.aiq-kpi-card {{
  border-radius: 13px;
  padding: 0.82rem 0.85rem;
  color: #FFFFFF;
  display: flex;
  align-items: center;
  gap: 0.65rem;
  border: 1px solid rgba(255, 255, 255, 0.22);
  box-shadow: 0 8px 22px rgba(3, 12, 34, 0.30);
  transition: transform 0.16s ease, box-shadow 0.16s ease;
  min-width: 0;
  box-sizing: border-box;
}}
.aiq-kpi-card:hover {{
  transform: translateY(-2px);
  box-shadow: 0 12px 26px rgba(3, 12, 34, 0.40);
}}
.aiq-kpi-blue   {{ background: linear-gradient(135deg, #0C56C9 0%, #0845A3 100%); }}
.aiq-kpi-indigo {{ background: linear-gradient(135deg, #4338CA 0%, #312E81 100%); }}
.aiq-kpi-green  {{ background: linear-gradient(135deg, #15803D 0%, #166534 100%); }}
.aiq-kpi-red    {{ background: linear-gradient(135deg, #B91C1C 0%, #991B1B 100%); }}
.aiq-kpi-slate  {{ background: linear-gradient(135deg, #475569 0%, #334155 100%); }}

.aiq-kpi-icon {{
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.18);
  border: 1px solid rgba(255, 255, 255, 0.26);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: #FFFFFF;
}}
.aiq-kpi-body {{
  min-width: 0;
  flex: 1;
}}
.aiq-kpi-label {{
  font-size: 0.71rem;
  font-weight: 600;
  color: rgba(255, 255, 255, 0.92);
  line-height: 1.22;
  margin-bottom: 0.16rem;
}}
.aiq-kpi-value-row {{
  display: flex;
  align-items: baseline;
  gap: 0.32rem;
  flex-wrap: wrap;
}}
.aiq-kpi-value {{
  font-size: 1.35rem;
  font-weight: 800;
  line-height: 1.08;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
  color: #FFFFFF;
}}
.aiq-kpi-pct {{
  font-size: 0.72rem;
  font-weight: 600;
  color: rgba(255, 255, 255, 0.88);
  font-variant-numeric: tabular-nums;
}}
.aiq-dark-note {{
  color: #93C5FD;
  font-size: 0.76rem;
  margin: 0.45rem 0 0.75rem 0;
}}

/* ------------------------------------------------------------
   BRIGHT WHITE / LIGHT-BLUE PANELS (st.container(border=True, key=...))
   Supports Streamlit 1.69 .st-key-* + legacy BorderWrapper
   ------------------------------------------------------------ */
[class*="st-key-aiq_white_"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-white) {{
  background: linear-gradient(180deg, #FFFFFF 0%, #F4F8FF 100%) !important;
  border: 1px solid rgba(20, 121, 248, 0.22) !important;
  border-radius: 16px !important;
  padding: 1.05rem 1.2rem !important;
  box-shadow: 0 10px 28px rgba(3, 12, 34, 0.28) !important;
  margin-bottom: 0.85rem !important;
  box-sizing: border-box !important;
  color: #0F172A !important;
  overflow: visible !important;
}}
[class*="st-key-aiq_soft_"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-soft) {{
  background: #F2F6FF !important;
  border: 1px solid #D8E5FC !important;
  border-radius: 13px !important;
  padding: 0.85rem 0.95rem !important;
  box-shadow: 0 3px 12px rgba(11, 34, 82, 0.06) !important;
  box-sizing: border-box !important;
  color: #0F172A !important;
  overflow: visible !important;
}}

/* High-contrast dark typography inside white & soft panels */
[class*="st-key-aiq_white_"] p,
[class*="st-key-aiq_white_"] li,
[class*="st-key-aiq_white_"] label,
[class*="st-key-aiq_white_"] h1,
[class*="st-key-aiq_white_"] h2,
[class*="st-key-aiq_white_"] h3,
[class*="st-key-aiq_white_"] h4,
[class*="st-key-aiq_soft_"] p,
[class*="st-key-aiq_soft_"] li,
[class*="st-key-aiq_soft_"] label,
[class*="st-key-aiq_soft_"] h1,
[class*="st-key-aiq_soft_"] h2,
[class*="st-key-aiq_soft_"] h3,
[class*="st-key-aiq_soft_"] h4 {{
  color: #0F172A !important;
}}
[class*="st-key-aiq_white_"] [data-testid="stCaptionContainer"] p,
[class*="st-key-aiq_soft_"] [data-testid="stCaptionContainer"] p {{
  color: #475569 !important;
}}

/* Inputs inside white panels */
[class*="st-key-aiq_white_"] textarea,
[class*="st-key-aiq_white_"] input[type="text"] {{
  background: #FFFFFF !important;
  color: #0F172A !important;
  caret-color: #071638 !important;
  border: 1.5px solid #CBD5E1 !important;
  border-radius: 10px !important;
  font-size: 0.92rem !important;
  padding: 0.72rem 0.85rem !important;
  box-shadow: inset 0 1px 3px rgba(15, 23, 42, 0.05) !important;
}}
[class*="st-key-aiq_white_"] textarea::placeholder {{
  color: #64748B !important;
}}
[class*="st-key-aiq_white_"] textarea:focus,
[class*="st-key-aiq_white_"] input[type="text"]:focus {{
  border-color: #1479F8 !important;
  box-shadow: 0 0 0 3px rgba(20, 121, 248, 0.16) !important;
}}
[class*="st-key-aiq_white_"] [data-testid="InputInstructions"] {{
  color: #64748B !important;
}}

/* Primary & secondary buttons */
main[data-testid="stMain"] button[kind="primary"] {{
  background: linear-gradient(90deg, #0C56C9 0%, #0845A3 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 10px !important;
  padding: 0.54rem 1.25rem !important;
  font-weight: 600 !important;
  font-size: 0.90rem !important;
  box-shadow: 0 6px 16px rgba(20, 121, 248, 0.34) !important;
  min-width: 148px !important;
  white-space: nowrap !important;
}}
main[data-testid="stMain"] button[kind="primary"] p,
main[data-testid="stMain"] button[kind="primary"] span {{
  color: #FFFFFF !important;
  font-weight: 600 !important;
}}
main[data-testid="stMain"] button[kind="primary"]:hover {{
  background: linear-gradient(90deg, #0845A3 0%, #073B8A 100%) !important;
  box-shadow: 0 8px 20px rgba(20, 121, 248, 0.44) !important;
}}
[class*="st-key-aiq_white_"] button[kind="secondary"],
[class*="st-key-aiq_white_"] [data-testid="stDownloadButton"] button {{
  background: #FFFFFF !important;
  color: #0B2252 !important;
  border: 1.5px solid #93C5FD !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.86rem !important;
}}
[class*="st-key-aiq_white_"] button[kind="secondary"] p,
[class*="st-key-aiq_white_"] [data-testid="stDownloadButton"] button p {{
  color: #0B2252 !important;
}}

/* Drag & drop uploader inside white panels */
[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"] {{
  background: #EEF4FF !important;
  border: 2px dashed #60A5FA !important;
  border-radius: 13px !important;
  padding: 1.25rem 1rem !important;
}}
[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"]:hover {{
  background: #E4EEFF !important;
  border-color: #1479F8 !important;
}}
[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"] span,
[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"] small,
[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"] div {{
  color: #1E3A8A !important;
}}
[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"] button {{
  background: #FFFFFF !important;
  color: #1479F8 !important;
  border: 1.5px solid #93C5FD !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
}}

/* Expander inside white panel */
[class*="st-key-aiq_white_"] [data-testid="stExpander"] {{
  background: #F4F8FF !important;
  border: 1px solid #D8E5FC !important;
  border-radius: 11px !important;
}}
[class*="st-key-aiq_white_"] [data-testid="stExpander"] summary,
[class*="st-key-aiq_white_"] [data-testid="stExpander"] summary * {{
  color: #0B2252 !important;
}}

/* ------------------------------------------------------------
   SECTION HEADINGS & PILLS
   ------------------------------------------------------------ */
.aiq-section-title {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  color: #0B2252 !important;
  font-size: 1.06rem;
  font-weight: 750;
  margin: 0 0 0.5rem 0;
  letter-spacing: -0.015em;
  line-height: 1.25;
}}
.aiq-section-icon {{
  width: 28px;
  height: 28px;
  border-radius: 8px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: #E0ECFF;
  color: #1479F8;
  flex-shrink: 0;
}}
.aiq-section-icon.green {{ background: #DCFCE7; color: #16A34A; }}
.aiq-section-icon.indigo {{ background: #E0E7FF; color: #4338CA; }}
.aiq-section-icon.amber {{ background: #FEF3C7; color: #D97706; }}

.aiq-input-tab-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
  padding: 0.3rem 0.72rem;
  border-radius: 8px;
  background: #EBF3FF;
  border: 1.5px solid #1479F8;
  color: #0B5ED7;
  font-size: 0.78rem;
  font-weight: 600;
  margin-bottom: 0.38rem;
}}
.aiq-muted-note {{
  color: #475569 !important;
  font-size: 0.77rem;
  margin: 0.32rem 0 0 0;
  line-height: 1.42;
}}

/* ------------------------------------------------------------
   RESULTS SUBCARDS, TABLE, HIGHLIGHTS & DISTRIBUTION
   ------------------------------------------------------------ */
.aiq-subcard {{
  background: #F4F8FF;
  border: 1px solid #D8E5FC;
  border-radius: 12px;
  padding: 0.82rem 0.9rem;
  box-sizing: border-box;
  overflow-x: auto;
}}
.aiq-subcard-title {{
  display: flex;
  align-items: center;
  gap: 0.4rem;
  color: #0B2252 !important;
  font-size: 0.86rem;
  font-weight: 700;
  margin: 0 0 0.55rem 0;
}}
.aiq-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
}}
.aiq-table th {{
  text-align: left;
  padding: 0.45rem 0.5rem;
  color: #475569;
  font-size: 0.73rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  border-bottom: 1.5px solid #D8E5FC;
}}
.aiq-table td {{
  padding: 0.5rem 0.5rem;
  border-bottom: 1px solid #E8F0FE;
  color: #0F172A;
  vertical-align: middle;
}}
.aiq-table tr:last-child td {{ border-bottom: none; }}
.aiq-aspect-name {{
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-weight: 600;
  color: #0B2252;
}}
.aiq-badge {{
  display: inline-block;
  padding: 0.18rem 0.58rem;
  border-radius: 999px;
  font-size: 0.73rem;
  font-weight: 700;
  white-space: nowrap;
}}
.aiq-badge-positive {{ background: #DCFCE7; color: #15803D; border: 1px solid #BBF7D0; }}
.aiq-badge-negative {{ background: #FEE2E2; color: #B91C1C; border: 1px solid #FECACA; }}
.aiq-badge-neutral  {{ background: #E2E8F0; color: #334155; border: 1px solid #CBD5E1; }}
.aiq-conf {{ font-variant-numeric: tabular-nums; font-weight: 600; color: #1E293B; }}

.aiq-review-box {{
  background: #FFFFFF;
  border: 1px solid #DCE7FA;
  border-radius: 10px;
  padding: 0.78rem 0.88rem;
  color: #1E293B !important;
  font-size: 0.90rem;
  line-height: 1.7;
  word-break: break-word;
}}
.aiq-hl {{
  display: inline-block;
  padding: 0.04rem 0.38rem;
  border-radius: 6px;
  font-weight: 600;
  border: 1px solid transparent;
  line-height: 1.38;
}}
.aiq-hl-positive {{ background: #DCFCE7; color: #14532D; border-color: #86EFAC; }}
.aiq-hl-negative {{ background: #FEE2E2; color: #7F1D1D; border-color: #FCA5A5; }}
.aiq-hl-neutral  {{ background: #E2E8F0; color: #1E293B; border-color: #CBD5E1; }}

.aiq-dist-bar {{
  display: flex;
  width: 100%;
  height: 16px;
  border-radius: 8px;
  overflow: hidden;
  background: #E2E8F0;
  gap: 2px;
  margin: 0.35rem 0 0.75rem 0;
}}
.aiq-dist-seg-pos {{ background: #16A34A; }}
.aiq-dist-seg-neg {{ background: #DC2626; }}
.aiq-dist-seg-neu {{ background: #64748B; }}
.aiq-dist-legend {{ display: flex; flex-direction: column; gap: 0.42rem; }}
.aiq-dist-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.83rem;
  color: #1E293B;
}}
.aiq-dist-left {{ display: inline-flex; align-items: center; gap: 0.45rem; font-weight: 600; }}
.aiq-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
.aiq-dot-pos {{ background: #16A34A; }}
.aiq-dot-neg {{ background: #DC2626; }}
.aiq-dot-neu {{ background: #64748B; }}
.aiq-dist-val {{ font-variant-numeric: tabular-nums; font-weight: 700; color: #0B2252; }}

/* ------------------------------------------------------------
   BULK SENTIMENT OVERVIEW CARDS
   ------------------------------------------------------------ */
.aiq-bulk-overview {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.6rem;
  margin-top: 0.3rem;
}}
.aiq-bulk-card {{
  border-radius: 12px;
  padding: 0.78rem 0.5rem;
  text-align: center;
  border: 1px solid transparent;
}}
.aiq-bulk-card.pos {{ background: #EAFBF0; border-color: #BBF7D0; }}
.aiq-bulk-card.neg {{ background: #FEF0F0; border-color: #FECACA; }}
.aiq-bulk-card.neu {{ background: #EEF2F7; border-color: #CBD5E1; }}
.aiq-bulk-icon {{
  width: 36px;
  height: 36px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 0.38rem;
  color: #FFFFFF;
}}
.aiq-bulk-card.pos .aiq-bulk-icon {{ background: #16A34A; }}
.aiq-bulk-card.neg .aiq-bulk-icon {{ background: #DC2626; }}
.aiq-bulk-card.neu .aiq-bulk-icon {{ background: #64748B; }}
.aiq-bulk-lbl {{ font-size: 0.78rem; font-weight: 700; color: #334155; }}
.aiq-bulk-pct {{ font-size: 1.25rem; font-weight: 800; color: #0B2252; font-variant-numeric: tabular-nums; }}
.aiq-bulk-cnt {{ font-size: 0.71rem; color: #475569; margin-top: 0.1rem; font-variant-numeric: tabular-nums; }}

/* ------------------------------------------------------------
   WORKFLOW STRIP
   ------------------------------------------------------------ */
.aiq-flow {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.65rem;
}}
.aiq-flow-step {{
  background: #F4F8FF;
  border: 1px solid #DCE7FA;
  border-radius: 11px;
  padding: 0.72rem 0.8rem;
}}
.aiq-flow-num {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 21px;
  height: 21px;
  border-radius: 6px;
  background: #1479F8;
  color: #FFFFFF;
  font-size: 0.70rem;
  font-weight: 700;
  margin-right: 0.4rem;
  flex-shrink: 0;
}}
.aiq-flow-title {{
  font-size: 0.84rem;
  font-weight: 700;
  color: #0B2252;
  display: flex;
  align-items: center;
  margin-bottom: 0.22rem;
}}
.aiq-flow-desc {{ font-size: 0.76rem; color: #475569; line-height: 1.38; margin: 0; }}

/* ------------------------------------------------------------
   ABOUT MODEL: LISTS, ARCHITECTURE & EVAL STAT TILES
   ------------------------------------------------------------ */
.aiq-about-list {{
  list-style: none;
  padding: 0;
  margin: 0.15rem 0 0 0;
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}}
.aiq-about-list li {{
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  font-size: 0.84rem;
  color: #1E293B !important;
  line-height: 1.44;
}}
.aiq-about-bullet {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #1479F8;
  margin-top: 0.44rem;
  flex-shrink: 0;
}}
.aiq-about-bullet.green {{
  width: 17px;
  height: 17px;
  background: #DCFCE7;
  color: #16A34A;
  border: 1px solid #86EFAC;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.66rem;
  font-weight: 800;
  margin-top: 0.12rem;
}}
.aiq-code-pill {{
  background: #E8F1FF;
  color: #0B4A99;
  border: 1px solid #C7DCFC;
  padding: 0.06rem 0.34rem;
  border-radius: 5px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  font-weight: 600;
  overflow-wrap: anywhere;
}}

/* Clean 6-step architecture grid with no dangling arrows */
.aiq-arch-grid {{
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 0.55rem;
  padding: 0.25rem 0;
}}
.aiq-arch-node {{
  background: #F2F6FF;
  border: 1.5px solid #C7DCFC;
  border-radius: 11px;
  padding: 0.65rem 0.5rem;
  text-align: center;
  position: relative;
  min-width: 0;
}}
.aiq-arch-step {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #DBEAFE;
  color: #1479F8;
  font-size: 0.65rem;
  font-weight: 800;
  margin-bottom: 0.28rem;
}}
.aiq-arch-node.highlight {{
  background: linear-gradient(135deg, #1479F8 0%, #0C56C9 100%);
  border-color: #1479F8;
}}
.aiq-arch-node.highlight .aiq-arch-step {{
  background: rgba(255, 255, 255, 0.22);
  color: #FFFFFF;
}}
.aiq-arch-node.highlight .aiq-arch-lbl,
.aiq-arch-node.highlight .aiq-arch-sub {{
  color: #FFFFFF !important;
}}
.aiq-arch-lbl {{ font-size: 0.77rem; font-weight: 700; color: #0B2252; line-height: 1.24; }}
.aiq-arch-sub {{ font-size: 0.68rem; color: #475569; margin-top: 0.14rem; }}

/* Crisp non-truncating evaluation metric tiles */
.aiq-eval-card-title {{
  font-size: 0.90rem;
  font-weight: 750;
  color: #0B2252;
  margin: 0 0 0.18rem 0;
  line-height: 1.25;
}}
.aiq-eval-card-sub {{
  font-size: 0.73rem;
  color: #475569;
  margin: 0 0 0.65rem 0;
  line-height: 1.35;
  min-height: 2.0em;
}}
.aiq-eval-stats {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}}
.aiq-eval-stat {{
  flex: 1 1 74px;
  background: #FFFFFF;
  border: 1px solid #D8E5FC;
  border-radius: 9px;
  padding: 0.5rem 0.58rem;
  min-width: 0;
}}
.aiq-eval-stat-lbl {{
  font-size: 0.68rem;
  font-weight: 600;
  color: #64748B;
  text-transform: uppercase;
  letter-spacing: 0.02em;
  white-space: nowrap;
}}
.aiq-eval-stat-val {{
  font-size: 1.12rem;
  font-weight: 800;
  color: #0B2252;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
  margin-top: 0.1rem;
  white-space: nowrap;
}}

/* Upload banner */
.aiq-upload-banner {{
  text-align: center;
  padding: 0.15rem 0 0.45rem 0;
}}
.aiq-upload-banner h4 {{
  color: #0B2252 !important;
  font-size: 1.02rem;
  font-weight: 750;
  margin: 0.25rem 0 0.12rem 0;
}}
.aiq-upload-banner p {{
  color: #475569 !important;
  font-size: 0.81rem;
  margin: 0;
}}

/* Empty state card */
.aiq-empty-state {{
  text-align: center;
  padding: 1.25rem 0.9rem;
  background: #F4F8FF;
  border: 1.5px dashed #BFDBFE;
  border-radius: 12px;
  color: #475569;
}}
.aiq-empty-state strong {{ color: #0B2252; font-size: 0.94rem; }}
.aiq-empty-state p {{ font-size: 0.82rem; margin: 0.28rem 0 0 0; color: #475569 !important; }}

/* Footer */
.aiq-footer {{
  text-align: center;
  color: #93C5FD;
  font-size: 0.76rem;
  padding-top: 0.75rem;
  margin-top: 0.5rem;
  border-top: 1px solid rgba(32, 200, 245, 0.16);
}}

/* ------------------------------------------------------------
   RESPONSIVE BREAKPOINTS
   ------------------------------------------------------------ */
@media (max-width: 1180px) {{
  .aiq-kpi-grid {{
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }}
  .aiq-arch-grid {{
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }}
  .aiq-flow {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
}}
@media (max-width: 980px) {{
  section[data-testid="stSidebar"] {{
    width: 204px !important;
    min-width: 204px !important;
    max-width: 204px !important;
  }}
  section[data-testid="stSidebar"] > div:first-child {{
    width: 204px !important;
    padding-left: 0.6rem !important;
    padding-right: 0.6rem !important;
  }}
  .aiq-header-nodes {{
    display: none;
  }}
  .aiq-header-title {{
    font-size: 1.42rem;
  }}
}}
@media (max-width: 780px) {{
  .main .block-container,
  [data-testid="stMainBlockContainer"] {{
    padding: 2.1rem 0.85rem 1.4rem 0.85rem !important;
  }}
  .aiq-kpi-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .aiq-bulk-overview {{
    grid-template-columns: 1fr;
  }}
  .aiq-arch-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .aiq-flow {{
    grid-template-columns: 1fr;
  }}
  div[data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
    gap: 0.65rem !important;
  }}
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 0 !important;
  }}
}}
@media (max-width: 520px) {{
  .aiq-kpi-grid {{
    grid-template-columns: 1fr;
  }}
  .aiq-arch-grid {{
    grid-template-columns: 1fr;
  }}
  .aiq-header-title {{
    font-size: 1.22rem;
  }}
  [class*="st-key-aiq_white_"],
  div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-white) {{
    padding: 0.85rem 0.75rem !important;
  }}
}}

/* Premium glass finish layered over the existing AspectIQ components */
[data-testid="stAppViewContainer"] {{
  background-color: #071638 !important;
  background-image:
    radial-gradient(ellipse at 82% 8%, rgba(32, 200, 245, 0.17), transparent 38%),
    radial-gradient(ellipse at 12% 78%, rgba(20, 121, 248, 0.18), transparent 44%),
    url("{bg_uri}") !important;
  background-position: center, center, center !important;
  background-size: cover, cover, cover !important;
  background-repeat: no-repeat, no-repeat, no-repeat !important;
  background-attachment: fixed, fixed, fixed !important;
}}

.main .block-container,
[data-testid="stMainBlockContainer"] {{
  padding-top: 2rem !important;
}}

section[data-testid="stSidebar"] {{
  background-color: rgba(5, 17, 43, 0.96) !important;
  border-right-color: rgba(103, 199, 255, 0.28) !important;
  box-shadow: 8px 0 34px rgba(1, 8, 24, 0.42), inset -1px 0 0 rgba(255, 255, 255, 0.035) !important;
  backdrop-filter: blur(22px) saturate(135%);
  -webkit-backdrop-filter: blur(22px) saturate(135%);
}}

.aiq-brand-logo {{
  position: relative;
  width: 66px;
  height: 66px;
  border-radius: 19px;
  background:
    radial-gradient(circle at 28% 20%, rgba(100, 226, 255, 0.32), transparent 52%),
    linear-gradient(145deg, rgba(31, 116, 227, 0.34), rgba(7, 28, 67, 0.78));
  border: 1px solid rgba(98, 213, 255, 0.56);
  box-shadow: 0 10px 28px rgba(3, 12, 34, 0.45),
    inset 0 1px 0 rgba(255, 255, 255, 0.22),
    0 0 24px rgba(32, 200, 245, 0.14);
}}

.aiq-brand-logo::before {{
  content: "IQ";
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  border: 1px solid rgba(166, 236, 255, 0.52);
  border-radius: 13px;
  background: linear-gradient(145deg, rgba(32, 200, 245, 0.16), rgba(20, 121, 248, 0.24));
  color: #E5FAFF;
  font-size: 1rem;
  font-weight: 800;
  letter-spacing: -0.07em;
  text-shadow: 0 0 14px rgba(32, 200, 245, 0.55);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22);
}}

.aiq-brand-name {{
  letter-spacing: -0.035em;
  text-shadow: 0 3px 18px rgba(32, 200, 245, 0.18);
}}

section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
  background: linear-gradient(105deg, rgba(20, 121, 248, 0.92), rgba(20, 77, 166, 0.83)) !important;
  border-color: rgba(113, 222, 255, 0.68) !important;
  box-shadow: 0 8px 22px rgba(20, 121, 248, 0.26),
    inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
}}

.aiq-header {{
  padding: 0.82rem 1rem;
  border: 1px solid rgba(113, 190, 255, 0.24);
  border-radius: 17px;
  background: linear-gradient(112deg, rgba(6, 24, 61, 0.86), rgba(10, 47, 98, 0.48));
  box-shadow: 0 12px 30px rgba(2, 8, 23, 0.22),
    inset 0 1px 0 rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(16px) saturate(140%);
  -webkit-backdrop-filter: blur(16px) saturate(140%);
  border-bottom-color: rgba(113, 190, 255, 0.24);
}}

.aiq-header-title {{
  background: linear-gradient(95deg, #FFFFFF 8%, #DDF5FF 70%, #84DCFF 100%);
  background-clip: text;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  filter: drop-shadow(0 3px 14px rgba(32, 200, 245, 0.16));
}}

.aiq-header-icon {{
  border: 1px solid rgba(176, 239, 255, 0.48);
  background: linear-gradient(145deg, #35A4FF 0%, #1263D7 56%, #1549B5 100%);
  box-shadow: 0 10px 25px rgba(20, 121, 248, 0.34),
    inset 0 1px 0 rgba(255, 255, 255, 0.26);
}}

.aiq-header-icon::before {{
  content: "+";
  color: #FFFFFF;
  font-size: 1.65rem;
  font-weight: 500;
  line-height: 1;
  text-shadow: 0 0 12px rgba(211, 246, 255, 0.65);
}}

.aiq-kpi-card {{
  position: relative;
  isolation: isolate;
  overflow: hidden;
  min-height: 84px;
  border: 1px solid rgba(194, 230, 255, 0.34);
  box-shadow: 0 14px 30px rgba(2, 8, 23, 0.32),
    inset 0 1px 0 rgba(255, 255, 255, 0.22),
    inset 0 -1px 0 rgba(3, 12, 34, 0.18);
  transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
}}

.aiq-kpi-card::before {{
  content: "";
  position: absolute;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  background: radial-gradient(ellipse at 94% 4%, rgba(255, 255, 255, 0.24), transparent 48%),
    linear-gradient(130deg, rgba(255, 255, 255, 0.10), transparent 46%);
}}

.aiq-kpi-icon,
.aiq-kpi-body {{
  position: relative;
  z-index: 1;
}}

.aiq-kpi-icon {{
  font-size: 0;
  text-shadow: 0 2px 9px rgba(5, 23, 55, 0.22);
}}

.aiq-kpi-icon::before {{
  color: #FFFFFF;
  font-size: 1.05rem;
  font-weight: 800;
  line-height: 1;
}}

.aiq-kpi-blue .aiq-kpi-icon::before {{ content: "R"; }}
.aiq-kpi-indigo .aiq-kpi-icon::before {{ content: "A"; }}
.aiq-kpi-green .aiq-kpi-icon::before {{ content: "+"; }}
.aiq-kpi-red .aiq-kpi-icon::before {{ content: "-"; }}
.aiq-kpi-slate .aiq-kpi-icon::before {{ content: "~"; }}

.aiq-kpi-blue {{
  background: linear-gradient(140deg, #1979E8 0%, #1259C2 52%, #0A3D91 100%);
}}

.aiq-kpi-indigo {{
  background: linear-gradient(140deg, #6865EE 0%, #4945C8 52%, #302C8B 100%);
}}

.aiq-kpi-green {{
  background: linear-gradient(140deg, #26A879 0%, #16845D 52%, #0D5B46 100%);
}}

.aiq-kpi-red {{
  background: linear-gradient(140deg, #E15B70 0%, #BD3A56 52%, #85233E 100%);
}}

.aiq-kpi-slate {{
  background: linear-gradient(140deg, #5276A5 0%, #34577F 52%, #1B365B 100%);
}}

.aiq-kpi-card:hover {{
  transform: perspective(900px) translateY(-3px) rotateX(1deg);
  border-color: rgba(208, 242, 255, 0.62);
  box-shadow: 0 20px 36px rgba(2, 8, 23, 0.38),
    inset 0 1px 0 rgba(255, 255, 255, 0.28);
}}

[class*="st-key-aiq_white_"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-white) {{
  background:
    linear-gradient(142deg, rgba(255, 255, 255, 0.93), rgba(237, 245, 255, 0.87)) !important;
  border: 1px solid rgba(151, 196, 255, 0.55) !important;
  border-radius: 18px !important;
  box-shadow: 0 18px 42px rgba(1, 8, 24, 0.30),
    inset 0 1px 0 rgba(255, 255, 255, 0.96),
    0 0 0 1px rgba(32, 200, 245, 0.035) !important;
  backdrop-filter: blur(18px) saturate(145%);
  -webkit-backdrop-filter: blur(18px) saturate(145%);
  transition: border-color 180ms ease, box-shadow 180ms ease;
}}

[class*="st-key-aiq_white_"]:hover,
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-white):hover {{
  border-color: rgba(98, 176, 255, 0.66) !important;
  box-shadow: 0 21px 48px rgba(1, 8, 24, 0.34),
    inset 0 1px 0 rgba(255, 255, 255, 0.98),
    0 0 22px rgba(32, 200, 245, 0.075) !important;
}}

[class*="st-key-aiq_soft_"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-soft) {{
  background: linear-gradient(145deg, rgba(249, 252, 255, 0.92), rgba(227, 239, 255, 0.82)) !important;
  border: 1px solid rgba(158, 194, 242, 0.52) !important;
  border-radius: 14px !important;
  box-shadow: 0 8px 20px rgba(14, 43, 92, 0.085),
    inset 0 1px 0 rgba(255, 255, 255, 0.92) !important;
  backdrop-filter: blur(12px) saturate(135%);
  -webkit-backdrop-filter: blur(12px) saturate(135%);
}}

.aiq-section-title {{
  color: #0A2454 !important;
  font-size: 1.1rem;
  font-weight: 780;
  letter-spacing: -0.025em;
}}

.aiq-section-icon {{
  border: 1px solid rgba(20, 121, 248, 0.14);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8);
}}

.aiq-section-icon::before {{
  content: "+";
  font-size: 1rem;
  font-weight: 800;
  line-height: 1;
}}

.aiq-section-icon.green::before {{ content: "\\2713"; }}
.aiq-section-icon.indigo::before {{ content: "\\25C6"; }}
.aiq-section-icon.amber::before {{ content: "\\2605"; }}

.aiq-input-tabs {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 0.58rem;
}}

.aiq-input-tabs .aiq-input-tab-pill {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.42rem;
  max-width: 100%;
  min-height: 2.35rem;
  margin: 0;
  padding: 0.45rem 0.78rem;
  border: 1px solid rgba(20, 121, 248, 0.3);
  border-radius: 10px;
  background: rgba(235, 243, 255, 0.88);
  color: #1555A2;
  font: inherit;
  font-size: 0.78rem;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
  cursor: pointer;
  transition: background 160ms ease, border-color 160ms ease, color 160ms ease, box-shadow 160ms ease;
}}

.aiq-input-tabs .aiq-input-tab-pill svg {{
  flex: 0 0 auto;
}}

.aiq-mic-icon {{
  position: relative;
  display: inline-block;
  flex: 0 0 17px;
  width: 17px;
  height: 17px;
  color: inherit;
}}

.aiq-mic-icon::before,
.aiq-mic-icon::after {{
  position: absolute;
  box-sizing: border-box;
  content: "";
}}

.aiq-mic-icon::before {{
  top: 1px;
  left: 5px;
  width: 7px;
  height: 10px;
  border: 1.7px solid currentColor;
  border-radius: 5px;
}}

.aiq-mic-icon::after {{
  top: 5px;
  left: 3px;
  width: 11px;
  height: 6px;
  border: 1.7px solid currentColor;
  border-top: 0;
  border-radius: 0 0 7px 7px;
}}

.aiq-mic-icon span {{
  position: absolute;
  top: 11px;
  left: 7.5px;
  width: 1.7px;
  height: 3px;
  border-radius: 1px;
  background: currentColor;
}}

.aiq-mic-icon span::after {{
  position: absolute;
  bottom: -1px;
  left: -3px;
  width: 8px;
  height: 1.7px;
  border-radius: 1px;
  background: currentColor;
  content: "";
}}

.aiq-input-tabs .aiq-input-tab-pill:hover {{
  border-color: rgba(32, 200, 245, 0.68);
  background: linear-gradient(135deg, rgba(20, 121, 248, 0.14), rgba(32, 200, 245, 0.18));
  box-shadow: 0 4px 12px rgba(20, 121, 248, 0.12);
}}

.aiq-input-tabs .aiq-input-tab-pill--active {{
  border-color: #071638;
  background: linear-gradient(135deg, #071638 0%, #0E2D6B 100%);
  color: #FFFFFF;
  box-shadow: 0 5px 14px rgba(7, 22, 56, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.16);
  opacity: 1;
}}

.aiq-input-tabs .aiq-input-tab-pill--active:hover {{
  border-color: #0B2252;
  background: linear-gradient(135deg, #0B2252 0%, #133A85 100%);
  color: #FFFFFF;
  box-shadow: 0 6px 16px rgba(7, 22, 56, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.2);
}}

.aiq-input-tabs .aiq-input-tab-pill--listening {{
  border-color: #20C8F5;
  box-shadow: 0 0 0 3px rgba(32, 200, 245, 0.24), 0 5px 14px rgba(7, 22, 56, 0.32);
}}

.aiq-voice-status {{
  display: inline-flex;
  align-items: center;
  gap: 0.34rem;
  margin-left: 0.15rem;
  color: #1555A2;
  font-size: 0.74rem;
  font-weight: 600;
  line-height: 1.2;
}}

.aiq-voice-status:empty {{
  display: none;
}}

.aiq-voice-status.is-listening::before {{
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #DC2626;
  animation: aiq-voice-pulse 1.2s ease-out infinite;
}}

.aiq-voice-status.is-error {{
  color: #B91C1C;
}}

@keyframes aiq-voice-pulse {{
  0% {{ box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.55); }}
  70% {{ box-shadow: 0 0 0 6px rgba(220, 38, 38, 0); }}
  100% {{ box-shadow: 0 0 0 0 rgba(220, 38, 38, 0); }}
}}

.aiq-upload-banner::before {{
  content: "\\2191";
  display: grid;
  place-items: center;
  width: 44px;
  height: 44px;
  margin: 0 auto 0.28rem;
  border: 1px solid rgba(20, 121, 248, 0.24);
  border-radius: 14px;
  background: linear-gradient(145deg, rgba(32, 200, 245, 0.12), rgba(20, 121, 248, 0.08));
  color: #1263D7;
  font-size: 1.45rem;
  font-weight: 700;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9), 0 6px 16px rgba(20, 121, 248, 0.08);
}}

main[data-testid="stMain"] button[data-testid="stBaseButton-primary"],
main[data-testid="stMain"] button[kind="primary"] {{
  background: linear-gradient(105deg, #1688FF 0%, #1263D7 54%, #0B4BAF 100%) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(169, 224, 255, 0.36) !important;
  border-radius: 11px !important;
  box-shadow: 0 9px 22px rgba(14, 91, 199, 0.30),
    inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
  transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
}}

main[data-testid="stMain"] button[data-testid="stBaseButton-primary"] p,
main[data-testid="stMain"] button[data-testid="stBaseButton-primary"] span,
main[data-testid="stMain"] button[kind="primary"] p,
main[data-testid="stMain"] button[kind="primary"] span {{
  color: #FFFFFF !important;
}}

main[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover,
main[data-testid="stMain"] button[kind="primary"]:hover {{
  transform: translateY(-1px);
  filter: brightness(1.06);
  box-shadow: 0 12px 26px rgba(14, 91, 199, 0.38),
    inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
}}

[class*="st-key-aiq_white_"] textarea,
[class*="st-key-aiq_white_"] input,
[class*="st-key-aiq_white_"] [data-baseweb="select"] > div {{
  border-radius: 11px !important;
  border-color: #B8CBE5 !important;
  box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.035) !important;
  transition: border-color 150ms ease, box-shadow 150ms ease;
}}

[class*="st-key-aiq_white_"] textarea:focus,
[class*="st-key-aiq_white_"] input:focus,
[class*="st-key-aiq_white_"] [data-baseweb="select"] > div:focus-within {{
  border-color: #1479F8 !important;
  box-shadow: 0 0 0 3px rgba(20, 121, 248, 0.15) !important;
}}

[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"] {{
  background: linear-gradient(145deg, rgba(240, 247, 255, 0.92), rgba(228, 240, 255, 0.82)) !important;
  border: 1.5px dashed #6CA9F1 !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92);
  transition: background 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
}}

[class*="st-key-aiq_white_"] [data-testid="stFileUploaderDropzone"]:hover {{
  background: linear-gradient(145deg, #F5FAFF, #E5F1FF) !important;
  border-color: #1479F8 !important;
  box-shadow: 0 0 0 3px rgba(20, 121, 248, 0.08),
    inset 0 1px 0 rgba(255, 255, 255, 0.96);
}}

main[data-testid="stMain"] [data-testid="stAlert"] {{
  border-radius: 13px !important;
  border: 1px solid rgba(133, 163, 205, 0.30) !important;
  box-shadow: 0 8px 22px rgba(1, 8, 24, 0.16),
    inset 0 1px 0 rgba(255, 255, 255, 0.10);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}}

div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"] {{
  max-width: 100%;
  min-width: 0;
}}

.aiq-review-box,
.aiq-table td,
.aiq-about-list li {{
  overflow-wrap: anywhere;
}}

@media (max-width: 520px) {{
  .aiq-header {{
    padding: 0.72rem 0.78rem;
    border-radius: 14px;
  }}
  .aiq-header-right {{
    width: 100%;
    justify-content: flex-start;
  }}
  section[data-testid="stSidebar"] {{
    width: min(224px, 82vw) !important;
    min-width: min(224px, 82vw) !important;
    max-width: min(224px, 82vw) !important;
  }}
  section[data-testid="stSidebar"] > div:first-child {{
    width: min(224px, 82vw) !important;
  }}
}}

@media (prefers-reduced-motion: reduce) {{
  *,
  *::before,
  *::after {{
    scroll-behavior: auto !important;
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }}
}}

/* Final dimensional pass: brighter glass edges, deeper elevation, and the hero robot */
[class*="st-key-aiq_white_"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-white) {{
  background:
    radial-gradient(ellipse at 8% 0%, rgba(255, 255, 255, 0.56), transparent 34%),
    linear-gradient(145deg, rgba(249, 252, 255, 0.88), rgba(214, 231, 255, 0.78)) !important;
  border-color: rgba(145, 196, 255, 0.76) !important;
  box-shadow:
    0 25px 54px rgba(1, 8, 24, 0.38),
    0 5px 18px rgba(32, 200, 245, 0.075),
    inset 0 1px 0 rgba(255, 255, 255, 0.94),
    inset 0 0 0 1px rgba(255, 255, 255, 0.46) !important;
  backdrop-filter: blur(24px) saturate(155%);
  -webkit-backdrop-filter: blur(24px) saturate(155%);
}}

[class*="st-key-aiq_white_"]:hover,
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-white):hover {{
  border-color: rgba(93, 179, 255, 0.88) !important;
  box-shadow:
    0 29px 62px rgba(1, 8, 24, 0.42),
    0 0 26px rgba(32, 200, 245, 0.14),
    inset 0 1px 0 rgba(255, 255, 255, 0.98),
    inset 0 0 0 1px rgba(255, 255, 255, 0.52) !important;
}}

[class*="st-key-aiq_soft_"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.aiq-panel-soft) {{
  background:
    linear-gradient(145deg, rgba(247, 251, 255, 0.86), rgba(208, 227, 255, 0.73)) !important;
  border-color: rgba(140, 184, 238, 0.68) !important;
  box-shadow:
    0 13px 28px rgba(10, 34, 76, 0.14),
    inset 0 1px 0 rgba(255, 255, 255, 0.92),
    inset 0 0 0 1px rgba(255, 255, 255, 0.32) !important;
  backdrop-filter: blur(18px) saturate(145%);
  -webkit-backdrop-filter: blur(18px) saturate(145%);
}}

[class*="st-key-aiq_white_dash_input"] {{
  background-image:
    radial-gradient(ellipse at 88% 42%, rgba(32, 200, 245, 0.17), transparent 36%),
    radial-gradient(ellipse at 4% 0%, rgba(255, 255, 255, 0.56), transparent 34%),
    linear-gradient(145deg, rgba(249, 252, 255, 0.90), rgba(214, 231, 255, 0.79)) !important;
}}

section[data-testid="stSidebar"] {{
  box-shadow:
    12px 0 42px rgba(1, 8, 24, 0.54),
    inset -1px 0 0 rgba(132, 213, 255, 0.12),
    inset -12px 0 28px rgba(20, 121, 248, 0.055) !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadioOption"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
  background: linear-gradient(110deg, rgba(255, 255, 255, 0.055), rgba(255, 255, 255, 0.018)) !important;
  border-color: rgba(145, 197, 255, 0.09) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045);
}}

section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
  box-shadow:
    0 9px 24px rgba(20, 121, 248, 0.31),
    inset 3px 0 0 rgba(109, 228, 255, 0.95),
    inset 0 1px 0 rgba(255, 255, 255, 0.22),
    inset 0 -1px 0 rgba(4, 25, 68, 0.32) !important;
}}

.aiq-header {{
  border-color: rgba(111, 197, 255, 0.38);
  box-shadow:
    0 18px 38px rgba(1, 8, 24, 0.29),
    0 0 22px rgba(32, 200, 245, 0.055),
    inset 0 1px 0 rgba(255, 255, 255, 0.11),
    inset 0 0 0 1px rgba(255, 255, 255, 0.035);
}}

.aiq-kpi-card {{
  transform: perspective(1050px) rotateX(1.2deg);
  transform-style: preserve-3d;
  border-color: rgba(207, 238, 255, 0.48);
  box-shadow:
    0 18px 34px rgba(2, 8, 23, 0.39),
    0 4px 14px rgba(32, 200, 245, 0.085),
    inset 0 1px 0 rgba(255, 255, 255, 0.31),
    inset 0 -2px 0 rgba(3, 12, 34, 0.22);
}}

.aiq-kpi-card::before {{
  background:
    radial-gradient(ellipse at 94% 4%, rgba(255, 255, 255, 0.30), transparent 48%),
    linear-gradient(130deg, rgba(255, 255, 255, 0.14), transparent 46%);
}}

.aiq-kpi-card:hover {{
  transform: perspective(950px) translateY(-5px) rotateX(2.4deg) rotateY(-0.7deg);
  box-shadow:
    0 25px 42px rgba(2, 8, 23, 0.44),
    0 0 22px rgba(32, 200, 245, 0.15),
    inset 0 1px 0 rgba(255, 255, 255, 0.34);
}}

.aiq-section-title {{
  font-size: 1.12rem;
  letter-spacing: -0.03em;
}}

.aiq-hero-copy {{
  margin: 0.05rem 0 0.72rem;
}}

.aiq-hero-eyebrow {{
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
  color: #1555A2;
  font-size: 0.64rem;
  font-weight: 800;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}}

.aiq-hero-eyebrow::before {{
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #16A7E8;
  box-shadow: 0 0 0 3px rgba(32, 200, 245, 0.13), 0 0 10px rgba(32, 200, 245, 0.35);
}}

.aiq-hero-copy p {{
  margin: 0.18rem 0 0;
  color: #334A68 !important;
  font-size: 0.81rem;
  line-height: 1.42;
}}

.aiq-robot-stage {{
  position: relative;
  isolation: isolate;
  display: grid;
  place-items: center;
  width: 100%;
  max-width: 340px;
  aspect-ratio: 1 / 1;
  margin: 0 auto;
  perspective: 1000px;
  overflow: visible;
}}

.aiq-robot-stage::before {{
  content: "";
  position: absolute;
  z-index: -1;
  width: 78%;
  aspect-ratio: 1;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(32, 200, 245, 0.21), rgba(20, 121, 248, 0.10) 43%, transparent 72%);
  filter: blur(12px);
}}

.aiq-robot-aura {{
  position: absolute;
  width: 75%;
  aspect-ratio: 1;
  border: 1px solid rgba(92, 192, 255, 0.23);
  border-radius: 50%;
  background: radial-gradient(circle at 50% 46%, rgba(69, 168, 255, 0.10), rgba(8, 46, 99, 0.055) 54%, transparent 72%);
  box-shadow: inset 0 0 22px rgba(32, 200, 245, 0.08), 0 0 26px rgba(32, 200, 245, 0.08);
}}

.aiq-robot-orbit {{
  position: absolute;
  border: 1px solid rgba(73, 174, 255, 0.34);
  border-radius: 50%;
  pointer-events: none;
}}

.aiq-robot-orbit-back {{
  width: 93%;
  height: 52%;
  transform: rotate(-24deg);
  box-shadow: 0 0 10px rgba(32, 200, 245, 0.06);
}}

.aiq-robot-orbit-front {{
  width: 66%;
  height: 91%;
  transform: rotate(31deg);
  border-color: rgba(32, 200, 245, 0.22);
  border-style: dashed;
}}

.aiq-robot-head {{
  position: relative;
  z-index: 3;
  width: 65%;
  height: 73%;
  margin-top: -1%;
  transform: translateZ(22px) rotateY(-10deg) rotateX(4deg);
  transform-style: preserve-3d;
  filter: drop-shadow(14px 22px 18px rgba(2, 13, 36, 0.36));
  animation: aiq-robot-float 6.5s ease-in-out infinite;
}}

.aiq-robot-shell {{
  position: absolute;
  inset: 0;
  overflow: hidden;
  border: 1px solid rgba(222, 243, 255, 0.9);
  border-radius: 45% 45% 38% 38% / 39% 39% 35% 35%;
  background: linear-gradient(112deg, #637792 0%, #C6D5E8 13%, #F4F8FF 31%, #A6B8CF 49%, #536B8B 72%, #D4E1F0 91%, #7188A6 100%);
  box-shadow:
    inset 9px 1px 13px rgba(255, 255, 255, 0.62),
    inset -17px -2px 25px rgba(4, 17, 40, 0.46),
    inset 0 3px 6px rgba(255, 255, 255, 0.82),
    0 0 0 1px rgba(37, 97, 158, 0.28);
  transform: translateZ(8px);
}}

.aiq-robot-shell::before {{
  content: "";
  position: absolute;
  top: 2%;
  left: 18%;
  width: 48%;
  height: 28%;
  border-radius: 50%;
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.83), rgba(255, 255, 255, 0.04));
  filter: blur(8px);
  transform: rotate(-17deg);
}}

.aiq-robot-shell::after {{
  content: "";
  position: absolute;
  left: 25%;
  right: 25%;
  bottom: 8%;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(203, 240, 255, 0.78), transparent);
  box-shadow: 0 0 12px rgba(32, 200, 245, 0.34);
}}

.aiq-robot-faceplate {{
  position: absolute;
  inset: 17% 13% 14%;
  overflow: hidden;
  border: 1px solid rgba(136, 217, 255, 0.48);
  border-radius: 43% 43% 37% 37% / 38% 38% 34% 34%;
  background: linear-gradient(145deg, #142A4B 0%, #0A1B38 43%, #07142C 75%, #1D3D63 100%);
  box-shadow:
    inset 0 5px 13px rgba(151, 221, 255, 0.16),
    inset 0 -9px 18px rgba(0, 5, 19, 0.68),
    0 4px 12px rgba(2, 12, 34, 0.5);
  transform: translateZ(12px);
}}

.aiq-robot-faceplate::before {{
  content: "";
  position: absolute;
  top: 3%;
  left: 17%;
  width: 65%;
  height: 24%;
  border-radius: 50%;
  background: linear-gradient(180deg, rgba(114, 204, 255, 0.20), transparent);
  filter: blur(5px);
}}

.aiq-robot-antenna {{
  position: absolute;
  z-index: 4;
  top: -11%;
  left: calc(50% - 2px);
  width: 4px;
  height: 19%;
  border-radius: 999px;
  background: linear-gradient(90deg, #7288A4, #F2F8FF 47%, #6E84A1);
  box-shadow: 0 0 8px rgba(32, 200, 245, 0.2);
}}

.aiq-robot-antenna::before {{
  content: "";
  position: absolute;
  top: -5px;
  left: -4px;
  width: 12px;
  height: 12px;
  border: 1px solid rgba(193, 244, 255, 0.9);
  border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, #E8FFFF, #52D9FF 36%, #1479F8 72%);
  box-shadow: 0 0 9px rgba(32, 200, 245, 0.75), 0 0 20px rgba(32, 200, 245, 0.34);
}}

.aiq-robot-ear {{
  position: absolute;
  z-index: 1;
  top: 34%;
  width: 18%;
  height: 32%;
  border: 1px solid rgba(232, 247, 255, 0.72);
  border-radius: 11px;
  background: linear-gradient(100deg, #536B88, #D8E4F2 34%, #748AA5 72%, #263E60);
  box-shadow: inset 0 2px 5px rgba(255, 255, 255, 0.55), 0 6px 12px rgba(2, 13, 34, 0.32);
}}

.aiq-robot-ear-left {{ left: -10%; }}
.aiq-robot-ear-right {{ right: -10%; }}

.aiq-robot-ear i {{
  position: absolute;
  left: 27%;
  width: 46%;
  height: 4px;
  border-radius: 999px;
  background: linear-gradient(90deg, #1B6BBC, #4AE0FF, #1A69B8);
  box-shadow: 0 0 7px rgba(32, 200, 245, 0.48);
}}

.aiq-robot-ear i:first-child {{ top: 37%; }}
.aiq-robot-ear i:last-child {{ top: 55%; opacity: 0.56; }}

.aiq-robot-forehead {{
  position: absolute;
  top: 15%;
  left: 33%;
  width: 34%;
  height: 6%;
  border: 1px solid rgba(142, 223, 255, 0.5);
  border-radius: 999px;
  background: linear-gradient(90deg, #2777B8, #8CF1FF 50%, #286CB0);
  box-shadow: 0 0 9px rgba(32, 200, 245, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.76);
}}

.aiq-robot-forehead span {{
  position: absolute;
  top: 1px;
  left: 43%;
  width: 14%;
  height: 3px;
  border-radius: 999px;
  background: #F2FFFF;
  box-shadow: 0 0 7px rgba(149, 244, 255, 0.82);
}}

.aiq-robot-eyes {{
  position: absolute;
  top: 39%;
  left: 17%;
  display: flex;
  justify-content: space-between;
  width: 66%;
}}

.aiq-robot-eyes i {{
  position: relative;
  display: block;
  width: 28%;
  height: 9px;
  border: 1px solid rgba(178, 246, 255, 0.85);
  border-radius: 999px;
  background: radial-gradient(ellipse at 48% 35%, #FFFFFF 0%, #B8FAFF 18%, #35D9FF 42%, #0879D9 100%);
  box-shadow:
    0 0 5px rgba(191, 251, 255, 0.96),
    0 0 13px rgba(32, 200, 245, 0.82),
    0 0 23px rgba(20, 121, 248, 0.45);
  transform: skewX(-13deg);
}}

.aiq-robot-eyes i::after {{
  content: "";
  position: absolute;
  top: 1px;
  left: 25%;
  width: 32%;
  height: 2px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.96);
  filter: blur(0.5px);
}}

.aiq-robot-bridge {{
  position: absolute;
  top: 51%;
  left: calc(50% - 2px);
  width: 4px;
  height: 13%;
  border-radius: 0 0 5px 5px;
  background: linear-gradient(90deg, #476886, #A9E8FA 52%, #315579);
  box-shadow: 0 2px 5px rgba(1, 8, 24, 0.52);
}}

.aiq-robot-mouth {{
  position: absolute;
  top: 73%;
  left: 34%;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  width: 32%;
  height: 7px;
  border: 1px solid rgba(111, 206, 245, 0.36);
  border-radius: 999px;
  background: rgba(4, 16, 36, 0.75);
  box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.55);
}}

.aiq-robot-mouth i {{
  width: 4px;
  height: 2px;
  border-radius: 999px;
  background: #53DFFF;
  box-shadow: 0 0 5px rgba(32, 200, 245, 0.65);
}}

.aiq-robot-cheek {{
  position: absolute;
  top: 57%;
  width: 12%;
  height: 12%;
  border-top: 1px solid rgba(89, 190, 239, 0.66);
  border-radius: 50%;
  opacity: 0.7;
}}

.aiq-robot-cheek-left {{ left: 8%; transform: rotate(32deg); }}
.aiq-robot-cheek-right {{ right: 8%; transform: rotate(-32deg); }}

.aiq-robot-neck {{
  position: absolute;
  z-index: 1;
  bottom: 9%;
  width: 32%;
  height: 22%;
  border: 1px solid rgba(197, 231, 255, 0.68);
  border-radius: 9px 9px 15px 15px;
  background: linear-gradient(90deg, #516987, #D6E4F4 29%, #8399B4 58%, #344B6C 100%);
  box-shadow: inset 0 3px 6px rgba(255, 255, 255, 0.52), 0 7px 15px rgba(3, 14, 36, 0.32);
}}

.aiq-robot-neck-base {{
  position: absolute;
  z-index: 2;
  bottom: 4%;
  width: 48%;
  height: 8%;
  border: 1px solid rgba(210, 241, 255, 0.66);
  border-radius: 50%;
  background: linear-gradient(180deg, #C4D5E8, #526B8A 62%, #1F385B);
  box-shadow: 0 10px 18px rgba(2, 13, 35, 0.4), inset 0 2px 4px rgba(255, 255, 255, 0.68);
}}

.aiq-robot-pedestal {{
  position: absolute;
  z-index: 1;
  bottom: 1%;
  width: 57%;
  height: 5%;
  border-radius: 50%;
  background: radial-gradient(ellipse, rgba(32, 200, 245, 0.32), rgba(20, 121, 248, 0.12) 44%, transparent 72%);
  filter: blur(3px);
}}

@keyframes aiq-robot-float {{
  0%, 100% {{ transform: translateY(0) translateZ(22px) rotateY(-10deg) rotateX(4deg); }}
  50% {{ transform: translateY(-4px) translateZ(22px) rotateY(-10deg) rotateX(4deg); }}
}}

main[data-testid="stMain"] button[data-testid="stBaseButton-primary"],
main[data-testid="stMain"] button[kind="primary"] {{
  box-shadow:
    0 12px 26px rgba(10, 72, 163, 0.38),
    0 3px 10px rgba(32, 200, 245, 0.12),
    inset 0 1px 0 rgba(255, 255, 255, 0.28),
    inset 0 -2px 0 rgba(3, 29, 78, 0.3) !important;
}}

main[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover,
main[data-testid="stMain"] button[kind="primary"]:hover {{
  transform: translateY(-2px);
  box-shadow:
    0 16px 31px rgba(10, 72, 163, 0.44),
    0 0 18px rgba(32, 200, 245, 0.17),
    inset 0 1px 0 rgba(255, 255, 255, 0.34) !important;
}}

main[data-testid="stMain"] button:focus-visible,
section[data-testid="stSidebar"] button:focus-visible {{
  outline: 3px solid rgba(74, 213, 255, 0.82) !important;
  outline-offset: 3px !important;
}}

@media (max-width: 780px) {{
  .aiq-robot-stage {{
    max-width: 292px;
    margin: 0.2rem auto 0;
  }}
}}

@media (max-width: 520px) {{
  .aiq-robot-stage {{
    max-width: 246px;
  }}
  .aiq-hero-copy {{
    margin-bottom: 0.58rem;
  }}
  .aiq-input-tabs {{
    gap: 0.38rem;
  }}
  .aiq-input-tabs .aiq-input-tab-pill {{
    min-height: 2.2rem;
    padding: 0.4rem 0.6rem;
    font-size: 0.72rem;
  }}
}}
</style>"""
    render_html(css)


# ---------------------------------------------------------------------------
# SESSION METRICS TRACKING (REAL, HONEST, NO HARDCODED NUMBERS)
# ---------------------------------------------------------------------------

def _normalize_sentiment(value: Any) -> str:
    raw = str(value).strip().lower()
    if raw == "positive":
        return "Positive"
    if raw == "negative":
        return "Negative"
    if raw == "neutral":
        return "Neutral"
    return str(value).strip().title() or "Neutral"


def init_session_state() -> None:
    """Ensure session tracking keys exist without fabricating data."""
    if "aiq_session_records" not in st.session_state:
        st.session_state["aiq_session_records"] = []
    if "aiq_last_single_review" not in st.session_state:
        st.session_state["aiq_last_single_review"] = ""
    if "aiq_last_single_results" not in st.session_state:
        st.session_state["aiq_last_single_results"] = None
    if "aiq_bulk_result_df" not in st.session_state:
        st.session_state["aiq_bulk_result_df"] = None
    if "aiq_bulk_review_count" not in st.session_state:
        st.session_state["aiq_bulk_review_count"] = 0


def record_session_analysis(source: str, review_text: str, predictions: list[dict]) -> None:
    """Append a real analyzed review and its predictions to session history."""
    init_session_state()
    st.session_state["aiq_session_records"].append(
        {
            "source": source,
            "review": review_text,
            "predictions": list(predictions or []),
        }
    )


def reset_session_metrics() -> None:
    st.session_state["aiq_session_records"] = []
    st.session_state["aiq_last_single_review"] = ""
    st.session_state["aiq_last_single_results"] = None
    st.session_state["aiq_bulk_result_df"] = None
    st.session_state["aiq_bulk_review_count"] = 0


def compute_session_metrics() -> dict[str, Any]:
    """Compute exact aggregate statistics strictly from real session predictions."""
    init_session_state()
    records = st.session_state["aiq_session_records"]
    total_reviews = len(records)
    pos = neg = neu = total_aspects = 0

    for rec in records:
        for pred in rec.get("predictions", []):
            total_aspects += 1
            sent = _normalize_sentiment(pred.get("sentiment", ""))
            if sent == "Positive":
                pos += 1
            elif sent == "Negative":
                neg += 1
            elif sent == "Neutral":
                neu += 1

    denom = pos + neg + neu
    return {
        "total_reviews": total_reviews,
        "total_aspects": total_aspects,
        "positive": pos,
        "negative": neg,
        "neutral": neu,
        "pos_pct": (pos / denom * 100.0) if denom else 0.0,
        "neg_pct": (neg / denom * 100.0) if denom else 0.0,
        "neu_pct": (neu / denom * 100.0) if denom else 0.0,
    }


def _check_pipeline_status() -> tuple[bool, str, str]:
    """Inspect real loaded state of the ATE/ASC models without triggering a download."""
    ate_loaded = False
    asc_loaded = False
    try:
        import src.aspect_extraction as ate_mod
        ate_loaded = getattr(ate_mod, "_model", None) is not None
    except Exception:
        pass
    try:
        import models.sentiment_model.sentiment as asc_mod
        info = asc_mod._load.cache_info()
        asc_loaded = info.currsize > 0
    except Exception:
        pass

    if ate_loaded and asc_loaded:
        return True, "Models Loaded", "Both ATE and ASC DistilBERT models are loaded in memory."
    if ate_loaded or asc_loaded:
        return False, "Partially Loaded", "One model is loaded in memory; the other loads on demand."
    return False, "Pipeline Ready", "ATE and ASC models load automatically on your first analysis."


# ---------------------------------------------------------------------------
# EVALUATION METRICS LOADER (SINGLE SOURCE OF TRUTH)
# ---------------------------------------------------------------------------

def load_evaluation_metrics() -> dict[str, Any]:
    """Read real evaluation metrics from evaluation/results/integrated_evaluation.json."""
    if EVAL_RESULTS_PATH.exists():
        try:
            with EVAL_RESULTS_PATH.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


# ---------------------------------------------------------------------------
# PANEL CONTEXT HELPER
# ---------------------------------------------------------------------------

def open_panel(variant: str = "white", key: str | None = None):
    """Create a styled rounded container panel using Streamlit key class hooks."""
    global _panel_counter
    _panel_counter += 1
    safe_variant = "white" if variant == "white" else "soft"
    panel_key = key or f"aiq_{safe_variant}_{_panel_counter}"
    if not panel_key.startswith(f"aiq_{safe_variant}_"):
        panel_key = f"aiq_{safe_variant}_{panel_key}"
    return st.container(border=True, key=panel_key)


# ---------------------------------------------------------------------------
# REUSABLE PRESENTATION COMPONENTS
# ---------------------------------------------------------------------------

def render_sidebar_brand() -> None:
    render_sidebar_html(
        f'<div class="aiq-brand">'
        f'<div class="aiq-brand-logo">{LOGO_BRAIN_SVG}</div>'
        f'<h1 class="aiq-brand-name">AspectIQ</h1>'
        f'<p class="aiq-brand-sub">Aspect-Based<br/>Sentiment Analysis</p>'
        f'</div>'
        f'<div class="aiq-sidebar-divider"></div>'
    )


def render_sidebar_footer(show_reset: bool = True) -> None:
    metrics = compute_session_metrics()
    if show_reset and metrics["total_reviews"] > 0:
        render_sidebar_html(
            '<div class="aiq-sidebar-divider"></div>'
            f'<div style="color:#93C5FD;font-size:0.75rem;text-align:center;margin-bottom:0.35rem;">'
            f'Session: <strong style="color:#FFFFFF;">{metrics["total_reviews"]}</strong> review(s) &middot; '
            f'<strong style="color:#FFFFFF;">{metrics["total_aspects"]}</strong> aspect(s)</div>'
        )
        if st.sidebar.button(
            "Reset Session Metrics",
            key="aiq_reset_session_btn",
            width="stretch",
        ):
            reset_session_metrics()
            st.rerun()

    render_sidebar_html(
        '<div class="aiq-sidebar-foot">'
        'Understand<br/>Customer Feedback<br/>with AI'
        '</div>'
    )


def render_sidebar(nav_key: str = "aspectiq_main_nav_radio") -> str:
    """Render the full branded dark-navy sidebar and return the selected page name."""
    render_sidebar_brand()
    page = st.sidebar.radio(
        "Navigation",
        NAV_ITEMS,
        key=nav_key,
        label_visibility="collapsed",
    )
    render_sidebar_footer(show_reset=True)
    return page


def render_multipage_sidebar() -> None:
    """Render the same branded sidebar for standalone multipage scripts under app/pages/."""
    render_sidebar_brand()
    st.sidebar.page_link("app.py", label="Dashboard")
    st.sidebar.page_link("pages/1_Bulk_Review_Analysis.py", label="Bulk Review Analysis")
    st.sidebar.page_link("pages/2_About_Model.py", label="About Model")
    render_sidebar_footer(show_reset=True)


def render_page_header(title: str, subtitle: str, icon_key: str | None = None, show_nodes: bool = True) -> None:
    loaded, label, tooltip = _check_pipeline_status()
    pill_cls = "aiq-status-pill" if loaded else "aiq-status-pill standby"
    icon_html = (
        f'<div class="aiq-header-icon">{ICONS.get(icon_key, "")}</div>'
        if icon_key
        else ""
    )
    nodes_html = HEADER_AI_NODES_SVG if show_nodes else ""

    render_html(
        f'<div class="aiq-header">'
        f'<div class="aiq-header-left">{icon_html}'
        f'<div><h1 class="aiq-header-title">{html.escape(title)}</h1>'
        f'<p class="aiq-header-sub">{html.escape(subtitle)}</p></div></div>'
        f'<div class="aiq-header-right">'
        f'<span class="{pill_cls}" title="{html.escape(tooltip)}">'
        f'<span class="aiq-status-dot"></span>{html.escape(label)}</span>'
        f'{nodes_html}</div></div>'
    )


def render_kpi_row(metrics: dict[str, Any]) -> None:
    """Render the 5 horizontal color-coded KPI statistic cards from real session metrics."""
    cards = [
        ("aiq-kpi-blue", "doc", "Total Reviews<br/>Analyzed", f'{metrics["total_reviews"]:,}', ""),
        ("aiq-kpi-indigo", "target", "Total Aspects<br/>Detected", f'{metrics["total_aspects"]:,}', ""),
        ("aiq-kpi-green", "smile", "Positive<br/>Aspects", f'{metrics["positive"]:,}', f'({metrics["pos_pct"]:.1f}%)'),
        ("aiq-kpi-red", "frown", "Negative<br/>Aspects", f'{metrics["negative"]:,}', f'({metrics["neg_pct"]:.1f}%)'),
        ("aiq-kpi-slate", "meh", "Neutral<br/>Aspects", f'{metrics["neutral"]:,}', f'({metrics["neu_pct"]:.1f}%)'),
    ]
    parts = []
    for cls, icon_key, label, value, pct in cards:
        pct_html = f'<span class="aiq-kpi-pct">{pct}</span>' if pct else ""
        parts.append(
            f'<div class="aiq-kpi-card {cls}">'
            f'<div class="aiq-kpi-icon">{ICONS[icon_key]}</div>'
            f'<div class="aiq-kpi-body">'
            f'<div class="aiq-kpi-label">{label}</div>'
            f'<div class="aiq-kpi-value-row">'
            f'<span class="aiq-kpi-value">{value}</span>{pct_html}'
            f'</div></div></div>'
        )
    note = (
        "Live session metrics &mdash; currently 0. Analyze a review below or run Bulk Review Analysis to populate real statistics."
        if metrics["total_reviews"] == 0
        else "Showing live totals from all reviews analyzed in your current session."
    )
    render_html(
        f'<div class="aiq-kpi-grid">{"".join(parts)}</div>'
        f'<p class="aiq-dark-note">{note}</p>'
    )


def render_section_heading(title: str, icon_key: str, icon_variant: str = "") -> None:
    variant_cls = f" {icon_variant}" if icon_variant else ""
    render_html(
        f'<div class="aiq-section-title">'
        f'<span class="aiq-section-icon{variant_cls}">{ICONS.get(icon_key, "")}</span>'
        f'<span>{html.escape(title)}</span>'
        f'</div>'
    )


def render_eval_stat_card(title: str, subtitle: str, stats: list[tuple[str, str]]) -> None:
    """Render a crisp evaluation summary card with non-truncating stat tiles."""
    items = "".join(
        f'<div class="aiq-eval-stat">'
        f'<div class="aiq-eval-stat-lbl">{html.escape(lbl)}</div>'
        f'<div class="aiq-eval-stat-val">{html.escape(val)}</div>'
        f'</div>'
        for lbl, val in stats
    )
    render_html(
        f'<div class="aiq-eval-card-title">{html.escape(title)}</div>'
        f'<div class="aiq-eval-card-sub">{html.escape(subtitle)}</div>'
        f'<div class="aiq-eval-stats">{items}</div>'
    )


def render_results_table(results_df: pd.DataFrame) -> None:
    """Render an HTML aspect-sentiment table and available confidence scores."""
    has_confidence = (
        "score" in results_df.columns
        and results_df["score"].map(
            lambda value: value is not None and pd.notna(value)
        ).any()
    )
    rows_html = []
    for _, row in results_df.iterrows():
        aspect = html.escape(str(row.get("aspect", "")))
        sentiment = _normalize_sentiment(row.get("sentiment", ""))
        badge_cls = (
            "aiq-badge-positive"
            if sentiment == "Positive"
            else "aiq-badge-negative"
            if sentiment == "Negative"
            else "aiq-badge-neutral"
        )
        confidence_cell = ""
        if has_confidence:
            score = row.get("score")
            if score is not None and pd.notna(score):
                try:
                    confidence = f"{float(score) * 100:.1f}%"
                except (TypeError, ValueError):
                    confidence = "—"
            else:
                confidence = "—"
            confidence_cell = f'<td class="aiq-conf">{confidence}</td>'

        rows_html.append(
            f'<tr>'
            f'<td><span class="aiq-aspect-name"><span style="color:#1479F8;">{ICONS["tag"]}</span>{aspect}</span></td>'
            f'<td><span class="aiq-badge {badge_cls}">{html.escape(sentiment)}</span></td>'
            f'{confidence_cell}'
            f'</tr>'
        )

    confidence_header = "<th>Confidence</th>" if has_confidence else ""
    render_html(
        f'<div class="aiq-subcard">'
        f'<div class="aiq-subcard-title"><span style="color:#1479F8;">{ICONS["doc"]}</span> Aspect-wise Results</div>'
        f'<table class="aiq-table">'
        f'<thead><tr><th>Aspect</th><th>Sentiment</th>{confidence_header}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )


def render_highlighted_review(review_text: str, predictions: list[dict]) -> None:
    """Highlight extracted aspect spans directly inside the original review using real offsets."""
    spans = []
    text_len = len(review_text)

    for item in predictions:
        start = item.get("start")
        end = item.get("end")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= text_len:
            spans.append(
                {
                    "start": start,
                    "end": end,
                    "sentiment": _normalize_sentiment(item.get("sentiment", "")),
                    "score": item.get("score"),
                }
            )

    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))

    chunks = []
    cursor = 0
    for sp in spans:
        if sp["start"] < cursor:
            continue
        if sp["start"] > cursor:
            chunks.append(html.escape(review_text[cursor:sp["start"]]))
        hl_cls = (
            "aiq-hl-positive"
            if sp["sentiment"] == "Positive"
            else "aiq-hl-negative"
            if sp["sentiment"] == "Negative"
            else "aiq-hl-neutral"
        )
        score_txt = ""
        if sp["score"] is not None:
            try:
                score_txt = f" ({float(sp['score']) * 100:.1f}%)"
            except (TypeError, ValueError):
                pass
        tooltip = html.escape(f"{sp['sentiment']}{score_txt}")
        segment = html.escape(review_text[sp["start"]:sp["end"]])
        chunks.append(f'<span class="aiq-hl {hl_cls}" title="{tooltip}">{segment}</span>')
        cursor = sp["end"]

    if cursor < text_len:
        chunks.append(html.escape(review_text[cursor:]))

    if not spans:
        highlighted_html = html.escape(review_text)
        note_html = '<p class="aiq-muted-note">Character offsets not available for highlighting.</p>'
    else:
        highlighted_html = "".join(chunks)
        note_html = (
            '<p class="aiq-muted-note">'
            '<span class="aiq-hl aiq-hl-positive">Positive</span> '
            '<span class="aiq-hl aiq-hl-negative">Negative</span> '
            '<span class="aiq-hl aiq-hl-neutral">Neutral</span>'
            '</p>'
        )

    render_html(
        f'<div class="aiq-subcard">'
        f'<div class="aiq-subcard-title"><span style="color:#1479F8;">{ICONS["doc"]}</span> Original Review</div>'
        f'<div class="aiq-review-box">{highlighted_html}</div>'
        f'{note_html}</div>'
    )


def render_sentiment_distribution_card(counts: dict[str, int], title: str = "Sentiment Distribution") -> None:
    """Render a sleek horizontal stacked bar + breakdown legend from real counts."""
    pos = int(counts.get("Positive", 0))
    neg = int(counts.get("Negative", 0))
    neu = int(counts.get("Neutral", 0))
    total = pos + neg + neu

    pos_pct = (pos / total * 100.0) if total else 0.0
    neg_pct = (neg / total * 100.0) if total else 0.0
    neu_pct = (neu / total * 100.0) if total else 0.0

    segs = []
    if pos > 0:
        segs.append(f'<div class="aiq-dist-seg-pos" style="width:{pos_pct:.2f}%;" title="Positive: {pos} ({pos_pct:.1f}%)"></div>')
    if neg > 0:
        segs.append(f'<div class="aiq-dist-seg-neg" style="width:{neg_pct:.2f}%;" title="Negative: {neg} ({neg_pct:.1f}%)"></div>')
    if neu > 0:
        segs.append(f'<div class="aiq-dist-seg-neu" style="width:{neu_pct:.2f}%;" title="Neutral: {neu} ({neu_pct:.1f}%)"></div>')

    render_html(
        f'<div class="aiq-subcard">'
        f'<div class="aiq-subcard-title"><span style="color:#1479F8;">{ICONS["chart"]}</span> {html.escape(title)}</div>'
        f'<div class="aiq-dist-bar">{"".join(segs)}</div>'
        f'<div class="aiq-dist-legend">'
        f'<div class="aiq-dist-row"><span class="aiq-dist-left"><span class="aiq-dot aiq-dot-pos"></span>Positive</span>'
        f'<span class="aiq-dist-val">{pos_pct:.1f}% <span style="color:#64748B;font-weight:500;">({pos})</span></span></div>'
        f'<div class="aiq-dist-row"><span class="aiq-dist-left"><span class="aiq-dot aiq-dot-neg"></span>Negative</span>'
        f'<span class="aiq-dist-val">{neg_pct:.1f}% <span style="color:#64748B;font-weight:500;">({neg})</span></span></div>'
        f'<div class="aiq-dist-row"><span class="aiq-dist-left"><span class="aiq-dot aiq-dot-neu"></span>Neutral</span>'
        f'<span class="aiq-dist-val">{neu_pct:.1f}% <span style="color:#64748B;font-weight:500;">({neu})</span></span></div>'
        f'</div></div>'
    )


def render_bulk_sentiment_overview(counts: dict[str, int]) -> None:
    """Render the 3 pastel sentiment summary cards used on the Bulk Analysis page."""
    pos = int(counts.get("Positive", 0))
    neg = int(counts.get("Negative", 0))
    neu = int(counts.get("Neutral", 0))
    total = pos + neg + neu

    pos_pct = (pos / total * 100.0) if total else 0.0
    neg_pct = (neg / total * 100.0) if total else 0.0
    neu_pct = (neu / total * 100.0) if total else 0.0

    render_html(
        f'<div class="aiq-subcard-title" style="margin-bottom:0.35rem;">Overall Sentiment Overview</div>'
        f'<div class="aiq-bulk-overview">'
        f'<div class="aiq-bulk-card pos"><div class="aiq-bulk-icon">{ICONS["smile"]}</div>'
        f'<div class="aiq-bulk-lbl">Positive</div><div class="aiq-bulk-pct">{pos_pct:.1f}%</div>'
        f'<div class="aiq-bulk-cnt">{pos:,} aspects</div></div>'
        f'<div class="aiq-bulk-card neg"><div class="aiq-bulk-icon">{ICONS["frown"]}</div>'
        f'<div class="aiq-bulk-lbl">Negative</div><div class="aiq-bulk-pct">{neg_pct:.1f}%</div>'
        f'<div class="aiq-bulk-cnt">{neg:,} aspects</div></div>'
        f'<div class="aiq-bulk-card neu"><div class="aiq-bulk-icon">{ICONS["meh"]}</div>'
        f'<div class="aiq-bulk-lbl">Neutral</div><div class="aiq-bulk-pct">{neu_pct:.1f}%</div>'
        f'<div class="aiq-bulk-cnt">{neu:,} aspects</div></div>'
        f'</div>'
    )


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 290) -> go.Figure:
    """Apply clean light-panel SaaS Plotly styling matching AspectIQ."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Inter, sans-serif", size=13, color="#0B2252"),
            x=0,
            xanchor="left",
        ) if title else None,
        font=dict(family="Inter, sans-serif", size=11, color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=46, r=20, t=44 if title else 24, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=11, color="#334155"),
        ),
        xaxis=dict(
            showgrid=False,
            linecolor="#CBD5E1",
            tickfont=dict(color="#334155", size=11),
            title_font=dict(color="#475569", size=11),
            automargin=True,
        ),
        yaxis=dict(
            gridcolor="#E2E8F0",
            zeroline=False,
            tickfont=dict(color="#475569", size=11),
            title_font=dict(color="#475569", size=11),
            automargin=True,
        ),
        hoverlabel=dict(
            bgcolor="#0B2252",
            bordercolor="#1479F8",
            font=dict(color="#FFFFFF", family="Inter, sans-serif", size=12),
        ),
    )
    return fig


def build_sentiment_by_aspect_figure(
    df: pd.DataFrame,
    aspect_col: str,
    sentiment_col: str,
    top_n: int = 8,
    height: int = 270,
    title: str = "Sentiment by Aspect",
) -> go.Figure:
    """Create a grouped bar chart of real Positive/Negative/Neutral counts per aspect."""
    work = df[[aspect_col, sentiment_col]].copy()
    work["Aspect"] = work[aspect_col].astype(str).str.strip()
    work["Sentiment"] = work[sentiment_col].apply(_normalize_sentiment)
    work["Aspect_display"] = work["Aspect"].str.title()

    work["Aspect_key"] = work["Aspect"].str.lower()
    top_keys = work["Aspect_key"].value_counts().head(top_n).index.tolist()
    filtered = work[work["Aspect_key"].isin(top_keys)].copy()

    display_map = filtered.groupby("Aspect_key")["Aspect_display"].first().to_dict()
    filtered["Aspect_label"] = filtered["Aspect_key"].map(display_map)

    grouped = (
        filtered.groupby(["Aspect_label", "Sentiment"])
        .size()
        .reset_index(name="Count")
    )

    aspect_order = [display_map[k] for k in top_keys if k in display_map]
    sentiment_order = ["Positive", "Negative", "Neutral"]

    fig = go.Figure()
    for sent in sentiment_order:
        sub = grouped[grouped["Sentiment"] == sent].set_index("Aspect_label")["Count"]
        vals = [int(sub.get(a, 0)) for a in aspect_order]
        if any(v > 0 for v in vals):
            fig.add_trace(
                go.Bar(
                    name=sent,
                    x=aspect_order,
                    y=vals,
                    marker_color=SENTIMENT_COLOR_MAP[sent],
                    text=[str(v) if v > 0 else "" for v in vals],
                    textposition="outside",
                    textfont=dict(size=10, color="#334155"),
                    cliponaxis=False,
                )
            )

    apply_plotly_theme(fig, title=title, height=height)
    max_val = int(grouped["Count"].max()) if not grouped.empty else 1
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(range=[0, max(max_val * 1.25, max_val + 1)], dtick=1 if max_val <= 5 else None)
    return fig


def build_sentiment_donut_figure(counts: dict[str, int], title: str = "Sentiment Breakdown", height: int = 240) -> go.Figure:
    """Create a clean Plotly donut chart matching the AspectIQ sentiment palette."""
    labels = []
    values = []
    colors = []
    for sent in ["Positive", "Negative", "Neutral"]:
        val = int(counts.get(sent, 0))
        if val > 0:
            labels.append(sent)
            values.append(val)
            colors.append(SENTIMENT_COLOR_MAP[sent])

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                textfont=dict(size=12, color="#FFFFFF", family="Inter, sans-serif"),
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    apply_plotly_theme(fig, title=title, height=height)
    fig.update_layout(
        margin=dict(l=12, r=12, t=42 if title else 12, b=16),
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5),
    )
    return fig


def build_score_bar_figure(
    categories: list[str],
    scores: list[float],
    colors: list[str],
    title: str,
    y_title: str = "F1-score (%)",
    height: int = 285,
) -> go.Figure:
    """Create a clean percentage bar chart for model evaluation views."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=scores,
                marker_color=colors,
                text=[f"{v:.2f}%" for v in scores],
                textposition="outside",
                textfont=dict(size=11, color="#0B2252", family="Inter, sans-serif"),
                cliponaxis=False,
                width=0.50,
            )
        ]
    )
    apply_plotly_theme(fig, title=title, height=height)
    fig.update_layout(showlegend=False, margin=dict(l=52, r=20, t=44, b=42))
    fig.update_yaxes(range=[0, 112], title_text=y_title)
    return fig


def build_confusion_matrix_figure(
    matrix: list[list[int]],
    labels: list[str],
    title: str = "ASC Test Confusion Matrix",
    height: int = 305,
) -> go.Figure:
    """Create a styled confusion matrix heatmap matching AspectIQ's blue palette."""
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale=["#EEF4FF", "#93C5FD", "#1479F8", "#0B2252"],
        labels={"x": "Predicted Label", "y": "True Label", "color": "Count"},
    )
    apply_plotly_theme(fig, title=title, height=height)
    fig.update_layout(
        margin=dict(l=72, r=66, t=46, b=52),
        coloraxis_colorbar=dict(
            thickness=13,
            len=0.82,
            x=1.03,
            title=dict(text="Count", side="right", font=dict(color="#334155", size=11)),
            tickfont=dict(color="#475569", size=10),
        ),
    )
    fig.update_xaxes(title_standoff=10, automargin=True)
    fig.update_yaxes(title_standoff=10, automargin=True)
    fig.update_traces(textfont=dict(size=12))
    return fig


def render_footer() -> None:
    render_html(
        '<div class="aiq-footer">'
        'AspectIQ &nbsp;|&nbsp; Aspect-Based Sentiment Analysis Platform &nbsp;|&nbsp; '
        'Powered by DistilBERT, PyTorch &amp; Streamlit'
        '</div>'
    )
