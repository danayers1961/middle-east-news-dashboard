"""
Middle East Live News Dashboard (Triangulation-first)

Run:
  pip install streamlit feedparser pandas python-dateutil streamlit-autorefresh

Then:
  streamlit run middle_east_live_dashboard.py

Notes:
- Uses Google News RSS Search feeds (reliable and free) so you don't need each outlet to offer RSS.
- Built for bias reduction by comparing ("triangulating") across lanes.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import feedparser
import streamlit as st
from dateutil import parser as dtparser
from difflib import SequenceMatcher


GOOGLE_NEWS_RSS_BASE = "https://news.google.com/rss/search"
DEFAULT_LOCALE = {"hl": "en-US", "gl": "US", "ceid": "US:en"}


@dataclass(frozen=True)
class FeedLane:
    lane: str
    query: str


def build_google_news_rss_url(query: str, when: str, locale: Dict[str, str]) -> str:
    """
    Google News RSS Search supports advanced query operators, including time filters like when:24h / when:7d.
    """
    q = f"{query} when:{when}".strip()
    params = {
        "q": q,
        "hl": locale["hl"],
        "gl": locale["gl"],
        "ceid": locale["ceid"],
    }
    return f"{GOOGLE_NEWS_RSS_BASE}?{urllib.parse.urlencode(params)}"


def safe_parse_datetime(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = dtparser.parse(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_lane_entries(lane: FeedLane, when: str, max_items: int, locale: Dict[str, str]) -> pd.DataFrame:
    url = build_google_news_rss_url(lane.query, when=when, locale=locale)
    parsed = feedparser.parse(url)

    rows = []
    for e in parsed.entries[:max_items]:
        published = safe_parse_datetime(getattr(e, "published", "") or getattr(e, "updated", ""))
        rows.append(
            {
                "lane": lane.lane,
                "title": getattr(e, "title", "").strip(),
                "link": getattr(e, "link", "").strip(),
                "source": getattr(getattr(e, "source", None), "title", "") if hasattr(e, "source") else "",
                "published": published.isoformat() if published else "",
                "published_dt": published,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        # Deduplicate within lane by link; keep newest first
        df = df.drop_duplicates(subset=["link"]).sort_values(by=["published_dt"], ascending=False, na_position="last")
        df = df.drop(columns=["published_dt"])
    return df


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def build_consensus_view(df: pd.DataFrame, threshold: float = 0.78) -> pd.DataFrame:
    """
    Groups similar headlines across lanes to find stories covered by multiple independent lanes.
    A higher threshold means tighter grouping (fewer false matches).
    """
    if df.empty:
        return df

    items = df[["lane", "title", "link", "source", "published"]].to_dict(orient="records")

    groups: List[Dict] = []
    for it in items:
        placed = False
        for g in groups:
            if similarity(it["title"], g["representative_title"]) >= threshold:
                g["members"].append(it)
                g["lanes"].add(it["lane"])
                placed = True
                break
        if not placed:
            groups.append(
                {
                    "representative_title": it["title"],
                    "members": [it],
                    "lanes": {it["lane"]},
                }
            )

    rows = []
    for g in groups:
        lanes = sorted(g["lanes"])
        members = g["members"]
        # pick the newest published among members if present
        newest = ""
        newest_dt = None
        for m in members:
            dt = safe_parse_datetime(m.get("published", ""))
            if dt and (newest_dt is None or dt > newest_dt):
                newest_dt = dt
                newest = m.get("published", "")

        rows.append(
            {
                "story": g["representative_title"],
                "lanes_count": len(lanes),
                "lanes": " | ".join(lanes),
                "latest_time": newest,
                "links": " | ".join([m["link"] for m in members if m.get("link")]),
                "sources_seen": ", ".join(sorted({m.get("source", "") for m in members if m.get("source")})),
            }
        )

    out = pd.DataFrame(rows).sort_values(by=["lanes_count", "latest_time"], ascending=[False, False])
    return out.reset_index(drop=True)


def apply_keyword_filters(df: pd.DataFrame, include: str, exclude: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    title = out["title"].fillna("").str.lower()

    if include.strip():
        terms = [t.strip().lower() for t in include.split(",") if t.strip()]
        if terms:
            mask = False
            for t in terms:
                mask = mask | title.str.contains(repr(t)[1:-1], regex=False)
            out = out[mask]

    if exclude.strip():
        terms = [t.strip().lower() for t in exclude.split(",") if t.strip()]
        if terms:
            mask = False
            for t in terms:
                mask = mask | title.str.contains(repr(t)[1:-1], regex=False)
            out = out[~mask]

    return out


def main() -> None:
    st.set_page_config(page_title="Middle East Live News Dashboard", layout="wide")
    st.title("Middle East Live News Dashboard (Triangulation-first)")

    # --- Sidebar controls
    st.sidebar.header("Controls")
    when = st.sidebar.selectbox("Time window (Google News 'when:')", ["1h", "6h", "24h", "7d"], index=2)
    max_items = st.sidebar.slider("Items per lane", min_value=10, max_value=100, value=35, step=5)
    include = st.sidebar.text_input("Include keywords (comma-separated)", value="")
    exclude = st.sidebar.text_input("Exclude keywords (comma-separated)", value="")
    consensus_only = st.sidebar.checkbox("Show only consensus stories (2+ lanes)", value=True)
    similarity_threshold = st.sidebar.slider("Consensus match strictness", 0.65, 0.92, 0.78, 0.01)

    # Auto-refresh (optional)
    auto_refresh_seconds = st.sidebar.selectbox("Auto-refresh", [0, 30, 60, 120, 300], index=2)
    st.sidebar.caption("Tip: auto-refresh uses a lightweight timer; set 0 to disable.")

    # Locale settings
    locale = DEFAULT_LOCALE.copy()
    st.sidebar.subheader("Locale")
    locale["hl"] = st.sidebar.text_input("hl", value=DEFAULT_LOCALE["hl"])
    locale["gl"] = st.sidebar.text_input("gl", value=DEFAULT_LOCALE["gl"])
    locale["ceid"] = st.sidebar.text_input("ceid", value=DEFAULT_LOCALE["ceid"])

    # Load lanes
    with open("feeds.json", "r", encoding="utf-8") as f:
        lane_dicts = json.load(f)
    lanes = [FeedLane(**d) for d in lane_dicts]

    selected = st.sidebar.multiselect(
        "Select lanes",
        options=[l.lane for l in lanes],
        default=[l.lane for l in lanes],
    )
    lanes = [l for l in lanes if l.lane in selected]

    colA, colB = st.columns([1, 1])

    if st.sidebar.button("Refresh now"):
        st.cache_data.clear()
        st.rerun()

    # --- Fetch and combine
    with st.spinner("Fetching feeds..."):
        frames = []
        for lane in lanes:
            frames.append(fetch_lane_entries(lane, when=when, max_items=max_items, locale=locale))
        all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["lane","title","link","source","published"])

    all_df = apply_keyword_filters(all_df, include=include, exclude=exclude)

    # --- Consensus view
    consensus_df = build_consensus_view(all_df, threshold=float(similarity_threshold))
    if consensus_only:
        consensus_df = consensus_df[consensus_df["lanes_count"] >= 2].reset_index(drop=True)

    with colA:
        st.subheader("Consensus / Cross-source stories")
        st.caption("Stories covered by multiple lanes are less likely to be driven by one outlet’s framing.")
        st.dataframe(consensus_df, use_container_width=True, height=520)

        st.download_button(
            "Download consensus CSV",
            data=consensus_df.to_csv(index=False).encode("utf-8"),
            file_name="consensus_stories.csv",
            mime="text/csv",
        )

    with colB:
        st.subheader("All headlines (by lane)")
        st.caption("Use this view to spot omissions, framing differences, and changes over time.")
        st.dataframe(all_df.sort_values(["lane", "published"], ascending=[True, False]), use_container_width=True, height=520)

        st.download_button(
            "Download all headlines CSV",
            data=all_df.to_csv(index=False).encode("utf-8"),
            file_name="all_headlines.csv",
            mime="text/csv",
        )

    # --- Autorefresh
    if auto_refresh_seconds and int(auto_refresh_seconds) > 0:
        # Prefer streamlit-autorefresh if installed; otherwise fallback to timed rerun.
        try:
            from streamlit_autorefresh import st_autorefresh  # type: ignore
            st_autorefresh(interval=int(auto_refresh_seconds) * 1000, limit=None, key="auto_refresh")
        except Exception:
            # Lightweight fallback: rerun if enough time elapsed (won't block the UI).
            now = time.time()
            last = st.session_state.get("_last_auto_refresh", 0.0)
            if now - float(last) >= float(auto_refresh_seconds):
                st.session_state["_last_auto_refresh"] = now
                st.rerun()


if __name__ == "__main__":
    main()
