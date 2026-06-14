
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Atlantic US Playlist Analytics",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

  .main-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 3.2rem;
    letter-spacing: 3px;
    background: linear-gradient(135deg, #f5a623, #e8321c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
  }
  .sub-title {
    color: #888;
    font-size: 1rem;
    font-weight: 300;
    margin-top: 0;
    letter-spacing: 1px;
    text-transform: uppercase;
  }
  .kpi-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: white;
  }
  .kpi-value {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.4rem;
    color: #f5a623;
    line-height: 1;
  }
  .kpi-label {
    font-size: 0.75rem;
    color: #aaa;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
  }
  .section-header {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.6rem;
    letter-spacing: 2px;
    color: #f5a623;
    border-bottom: 2px solid #f5a623;
    padding-bottom: 6px;
    margin-top: 2rem;
  }
  .stSelectbox label, .stMultiselect label, .stSlider label { color: #ccc !important; }
  .sidebar .sidebar-content { background: #0d0d1a; }
</style>
""", unsafe_allow_html=True)

# ── Data loading & feature engineering ───────────────────────────────────────
@st.cache_data
def load_data():
    df = df = pd.read_csv("Atlantic_United_States.csv")

    # Parse dates (mixed format handling)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")

    # Duration in minutes
    df["duration_min"] = (df["duration_ms"] / 60000).round(2)

    # ── Song-level aggregations ──────────────────────────────────────────────
    song_agg = (
        df.groupby("song")
        .agg(
            days_on_chart=("date", "nunique"),
            avg_rank=("position", "mean"),
            best_rank=("position", "min"),
            rank_volatility=("position", "std"),
            avg_popularity=("popularity", "mean"),
            artist=("artist", "first"),
            album_type=("album_type", "first"),
            is_explicit=("is_explicit", "first"),
            duration_min=("duration_min", "first"),
            total_tracks=("total_tracks", "first"),
        )
        .reset_index()
    )
    song_agg["rank_volatility"] = song_agg["rank_volatility"].fillna(0).round(2)
    song_agg["avg_rank"] = song_agg["avg_rank"].round(2)
    song_agg["avg_popularity"] = song_agg["avg_popularity"].round(2)

    # ── Artist-level aggregations ────────────────────────────────────────────
    artist_agg = (
        df.groupby("artist")
        .agg(
            unique_songs=("song", "nunique"),
            total_days=("date", "nunique"),
            avg_popularity=("popularity", "mean"),
            avg_rank=("position", "mean"),
            best_rank=("position", "min"),
        )
        .reset_index()
    )
    artist_agg["dominance_index"] = (
        artist_agg["unique_songs"] * artist_agg["total_days"]
    ).round(0)
    artist_agg["avg_popularity"] = artist_agg["avg_popularity"].round(2)
    artist_agg["avg_rank"] = artist_agg["avg_rank"].round(2)

    return df, song_agg, artist_agg


df, song_agg, artist_agg = load_data()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")

    date_min, date_max = df["date"].min().date(), df["date"].max().date()
    date_range = st.date_input("Date Range", value=(date_min, date_max),
                               min_value=date_min, max_value=date_max)

    rank_range = st.slider("Rank Range", 1, 50, (1, 50))

    all_artists = sorted(df["artist"].unique())
    selected_artists = st.multiselect("Filter by Artist(s)", all_artists,
                                      placeholder="All artists")

    all_songs = sorted(df["song"].unique())
    selected_songs = st.multiselect("Filter by Song(s)", all_songs,
                                    placeholder="All songs")

    album_type_filter = st.multiselect(
        "Album Type", ["album", "single", "compilation"],
        default=["album", "single", "compilation"]
    )
    explicit_filter = st.radio("Explicit Content", ["All", "Explicit only", "Non-explicit only"])

# ── Apply filters ─────────────────────────────────────────────────────────────
if len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_d, end_d = df["date"].min(), df["date"].max()

mask = (
    (df["date"] >= start_d) & (df["date"] <= end_d) &
    (df["position"] >= rank_range[0]) & (df["position"] <= rank_range[1]) &
    (df["album_type"].isin(album_type_filter))
)
if selected_artists:
    mask &= df["artist"].isin(selected_artists)
if selected_songs:
    mask &= df["song"].isin(selected_songs)
if explicit_filter == "Explicit only":
    mask &= df["is_explicit"] == True
elif explicit_filter == "Non-explicit only":
    mask &= df["is_explicit"] == False

fdf = df[mask].copy()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🎵 Atlantic US Playlist Analytics</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Top 50 Daily Streaming Chart Intelligence Dashboard</p>', unsafe_allow_html=True)
st.markdown("---")

# ── KPI Cards ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
kpis = [
    (k1, f"{fdf['date'].nunique():,}", "Snapshot Days"),
    (k2, f"{fdf['song'].nunique():,}", "Unique Songs"),
    (k3, f"{fdf['artist'].nunique():,}", "Unique Artists"),
    (k4, f"{fdf['popularity'].mean():.1f}", "Avg Popularity"),
    (k5, f"{(fdf['is_explicit'].sum()/len(fdf)*100):.1f}%", "Explicit Share"),
    (k6, f"{fdf['position'].mean():.1f}", "Avg Chart Rank"),
]
for col, val, label in kpis:
    with col:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value">{val}</div>
          <div class="kpi-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📅 Playlist Timeline",
    "🎵 Song Performance",
    "🎤 Artist Dominance",
    "📊 Popularity Analytics",
    "🔖 Content Attributes",
])

COLORS = px.colors.qualitative.Vivid

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 – Playlist Timeline
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown('<p class="section-header">Playlist Timeline Explorer</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Daily average popularity over time
        daily_pop = fdf.groupby("date")["popularity"].mean().reset_index()
        fig = px.area(daily_pop, x="date", y="popularity",
                      title="Daily Average Popularity Trend",
                      color_discrete_sequence=["#f5a623"])
        fig.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                          font_color="white", title_font_size=14)
        fig.update_traces(line_width=2, fillcolor="rgba(245,166,35,0.15)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Daily unique songs
        daily_songs = fdf.groupby("date")["song"].nunique().reset_index()
        daily_songs.columns = ["date", "unique_songs"]
        fig2 = px.bar(daily_songs, x="date", y="unique_songs",
                      title="Daily Unique Songs on Chart",
                      color_discrete_sequence=["#e8321c"])
        fig2.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", title_font_size=14)
        st.plotly_chart(fig2, use_container_width=True)

    # Rank movement heatmap for top 20 songs by appearance
    st.markdown("#### Rank Movement Heatmap — Top 20 Songs by Chart Presence")
    top20_songs = (fdf.groupby("song")["date"].nunique()
                   .nlargest(20).index.tolist())
    heat_df = fdf[fdf["song"].isin(top20_songs)].pivot_table(
        index="song", columns="date", values="position", aggfunc="mean"
    )
    fig3 = px.imshow(heat_df, color_continuous_scale="RdYlGn_r",
                     aspect="auto", title="Position Heatmap (green = higher rank)")
    fig3.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white", height=500)
    st.plotly_chart(fig3, use_container_width=True)

    # Entry / Exit behavior
    st.markdown("#### Entry & Exit Analysis")
    c1, c2 = st.columns(2)
    with c1:
        entry_pos = (fdf.sort_values("date")
                     .groupby("song")
                     .first()
                     .reset_index()[["song", "position"]])
        entry_pos.columns = ["song", "entry_rank"]
        fig4 = px.histogram(entry_pos, x="entry_rank", nbins=25,
                            title="Distribution of Entry Ranks",
                            color_discrete_sequence=["#00d4aa"])
        fig4.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white")
        st.plotly_chart(fig4, use_container_width=True)
    with c2:
        exit_pos = (fdf.sort_values("date")
                    .groupby("song")
                    .last()
                    .reset_index()[["song", "position"]])
        exit_pos.columns = ["song", "exit_rank"]
        fig5 = px.histogram(exit_pos, x="exit_rank", nbins=25,
                            title="Distribution of Exit Ranks",
                            color_discrete_sequence=["#ff6b6b"])
        fig5.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white")
        st.plotly_chart(fig5, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 – Song Performance
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<p class="section-header">Song-Level Performance Analysis</p>', unsafe_allow_html=True)

    # Filter song_agg to match selected filters
    filtered_songs = fdf["song"].unique()
    sagg = song_agg[song_agg["song"].isin(filtered_songs)].copy()

    col1, col2 = st.columns(2)

    with col1:
        top_longevity = sagg.nlargest(15, "days_on_chart")
        fig = px.bar(top_longevity, x="days_on_chart", y="song",
                     orientation="h", title="Top 15 Songs — Longest Chart Presence",
                     color="days_on_chart", color_continuous_scale="Oranges",
                     text="days_on_chart")
        fig.update_layout(yaxis={"categoryorder": "total ascending"},
                          plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                          font_color="white", showlegend=False,
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top_pop = sagg.nlargest(15, "avg_popularity")
        fig2 = px.bar(top_pop, x="avg_popularity", y="song",
                      orientation="h", title="Top 15 Songs — Highest Avg Popularity",
                      color="avg_popularity", color_continuous_scale="Reds",
                      text="avg_popularity")
        fig2.update_layout(yaxis={"categoryorder": "total ascending"},
                           plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", showlegend=False,
                           coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Peak rank vs longevity bubble chart
    st.markdown("#### Peak Rank vs Longevity (bubble = avg popularity)")
    fig3 = px.scatter(sagg, x="best_rank", y="days_on_chart",
                      size="avg_popularity", color="rank_volatility",
                      hover_name="song", hover_data=["artist", "avg_rank"],
                      color_continuous_scale="RdYlGn_r",
                      title="Best Rank vs Days on Chart",
                      labels={"best_rank": "Best Rank (1=Top)",
                              "days_on_chart": "Days on Chart",
                              "rank_volatility": "Volatility"})
    fig3.update_xaxes(autorange="reversed")
    fig3.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white", height=500)
    st.plotly_chart(fig3, use_container_width=True)

    # Song ranking trend for specific song
    st.markdown("#### Track a Song's Rank Over Time")
    song_choice = st.selectbox("Select a Song", sorted(fdf["song"].unique()))
    song_trend = fdf[fdf["song"] == song_choice].sort_values("date")
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=song_trend["date"], y=song_trend["position"],
                              mode="lines+markers",
                              line=dict(color="#f5a623", width=2),
                              marker=dict(size=6)))
    fig4.update_yaxes(autorange="reversed", title="Position (1 = Top)")
    fig4.update_xaxes(title="Date")
    fig4.update_layout(title=f"Rank Trend: {song_choice}",
                       plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white")
    st.plotly_chart(fig4, use_container_width=True)

    # Rank Volatility leaderboard
    st.markdown("#### Rank Volatility Index — Most Volatile Songs")
    volatile = sagg.nlargest(10, "rank_volatility")[
        ["song", "artist", "days_on_chart", "avg_rank", "rank_volatility", "best_rank"]
    ].reset_index(drop=True)
    st.dataframe(volatile.style.background_gradient(subset=["rank_volatility"],
                 cmap="Reds"), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 – Artist Dominance
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<p class="section-header">Artist Dominance Leaderboard</p>', unsafe_allow_html=True)

    filtered_artists = fdf["artist"].unique()
    aagg = artist_agg[artist_agg["artist"].isin(filtered_artists)].copy()

    col1, col2 = st.columns(2)

    with col1:
        top_dom = aagg.nlargest(15, "dominance_index")
        fig = px.bar(top_dom, x="dominance_index", y="artist",
                     orientation="h", title="Top 15 Artists — Dominance Index",
                     color="dominance_index", color_continuous_scale="Oranges",
                     text="dominance_index")
        fig.update_layout(yaxis={"categoryorder": "total ascending"},
                          plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                          font_color="white", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top_songs_artist = aagg.nlargest(15, "unique_songs")
        fig2 = px.bar(top_songs_artist, x="unique_songs", y="artist",
                      orientation="h", title="Top 15 Artists — Unique Songs Charted",
                      color="unique_songs", color_continuous_scale="Blues",
                      text="unique_songs")
        fig2.update_layout(yaxis={"categoryorder": "total ascending"},
                           plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Artist popularity vs rank scatter
    st.markdown("#### Artist Avg Popularity vs Avg Rank")
    fig3 = px.scatter(aagg, x="avg_rank", y="avg_popularity",
                      size="total_days", color="unique_songs",
                      hover_name="artist",
                      color_continuous_scale="Viridis",
                      labels={"avg_rank": "Avg Rank (lower=better)",
                              "avg_popularity": "Avg Popularity",
                              "total_days": "Total Days on Chart"},
                      title="Artist Avg Rank vs Popularity")
    fig3.update_xaxes(autorange="reversed")
    fig3.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white", height=500)
    st.plotly_chart(fig3, use_container_width=True)

    # Artist timeline: appearances over time
    st.markdown("#### Artist Chart Presence Over Time")
    top_artists_list = aagg.nlargest(10, "dominance_index")["artist"].tolist()
    artist_choice = st.multiselect("Select Artists to Compare",
                                   sorted(fdf["artist"].unique()),
                                   default=top_artists_list[:5])
    if artist_choice:
        art_time = (fdf[fdf["artist"].isin(artist_choice)]
                    .groupby(["date", "artist"])["position"].mean()
                    .reset_index())
        fig4 = px.line(art_time, x="date", y="position", color="artist",
                       title="Artist Avg Rank Over Time")
        fig4.update_yaxes(autorange="reversed", title="Avg Position")
        fig4.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", height=450)
        st.plotly_chart(fig4, use_container_width=True)

    # Full leaderboard table
    st.markdown("#### Full Artist Leaderboard")
    st.dataframe(
        aagg.sort_values("dominance_index", ascending=False)
        .reset_index(drop=True)
        .style.background_gradient(subset=["dominance_index"], cmap="Oranges"),
        use_container_width=True
    )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 – Popularity Analytics
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<p class="section-header">Popularity Score Analytics</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Popularity vs Rank scatter
        fig = px.scatter(fdf.sample(min(3000, len(fdf)), random_state=42),
                         x="position", y="popularity",
                         color="album_type", opacity=0.6,
                         title="Popularity vs Chart Position",
                         trendline="lowess",
                         labels={"position": "Chart Rank", "popularity": "Popularity Score"})
        fig.update_xaxes(autorange="reversed")
        fig.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                          font_color="white", height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Popularity distribution across tiers
        fdf2 = fdf.copy()
        fdf2["rank_tier"] = pd.cut(fdf2["position"],
                                   bins=[0, 10, 20, 50],
                                   labels=["Top 10", "Top 20", "Top 50"])
        fig2 = px.box(fdf2, x="rank_tier", y="popularity",
                      color="rank_tier",
                      color_discrete_sequence=["#f5a623", "#e8321c", "#6c5ce7"],
                      title="Popularity Distribution by Rank Tier")
        fig2.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Popularity rolling average
    st.markdown("#### Rolling 7-Day Average Popularity by Rank Tier")
    fdf3 = fdf.copy()
    fdf3["rank_tier"] = pd.cut(fdf3["position"], bins=[0, 10, 20, 50],
                               labels=["Top 10", "Top 20", "Top 50"])
    pop_time = (fdf3.groupby(["date", "rank_tier"])["popularity"]
                .mean().reset_index())
    pop_time = pop_time.sort_values("date")
    fig3 = px.line(pop_time, x="date", y="popularity", color="rank_tier",
                   color_discrete_sequence=["#f5a623", "#e8321c", "#6c5ce7"],
                   title="Rolling Popularity by Chart Tier")
    fig3.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white", height=420)
    st.plotly_chart(fig3, use_container_width=True)

    # Popularity vs Volatility
    st.markdown("#### Popularity Stability vs Rank Volatility")
    fig4 = px.scatter(song_agg[song_agg["song"].isin(filtered_songs)],
                      x="rank_volatility", y="avg_popularity",
                      color="days_on_chart", size="days_on_chart",
                      hover_name="song",
                      color_continuous_scale="Plasma",
                      title="Avg Popularity vs Rank Volatility (bubble = longevity)",
                      labels={"rank_volatility": "Rank Volatility (std dev)",
                              "avg_popularity": "Avg Popularity"})
    fig4.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white", height=450)
    st.plotly_chart(fig4, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 – Content Attributes
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<p class="section-header">Content Attribute Analysis</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Explicit vs non-explicit
        exp_stats = fdf.groupby("is_explicit").agg(
            avg_popularity=("popularity", "mean"),
            avg_rank=("position", "mean"),
            count=("song", "count")
        ).reset_index()
        exp_stats["label"] = exp_stats["is_explicit"].map(
            {True: "Explicit", False: "Non-Explicit"})

        fig = px.bar(exp_stats, x="label", y="avg_popularity",
                     color="label",
                     color_discrete_sequence=["#e8321c", "#00d4aa"],
                     title="Avg Popularity: Explicit vs Non-Explicit",
                     text=exp_stats["avg_popularity"].round(1))
        fig.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                          font_color="white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Album type comparison
        alb_stats = fdf.groupby("album_type").agg(
            avg_popularity=("popularity", "mean"),
            avg_rank=("position", "mean"),
            count=("song", "count")
        ).reset_index()
        fig2 = px.bar(alb_stats, x="album_type", y="avg_popularity",
                      color="album_type",
                      color_discrete_sequence=["#f5a623", "#6c5ce7", "#00d4aa"],
                      title="Avg Popularity by Album Type",
                      text=alb_stats["avg_popularity"].round(1))
        fig2.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        # Duration vs popularity
        dur_df = fdf.copy()
        dur_df["duration_bin"] = pd.cut(dur_df["duration_min"],
                                        bins=[0, 2, 2.5, 3, 3.5, 4, 5, 20],
                                        labels=["<2m", "2-2.5m", "2.5-3m",
                                                "3-3.5m", "3.5-4m", "4-5m", ">5m"])
        dur_pop = dur_df.groupby("duration_bin", observed=True)["popularity"].mean().reset_index()
        fig3 = px.bar(dur_pop, x="duration_bin", y="popularity",
                      color="popularity", color_continuous_scale="YlOrRd",
                      title="Avg Popularity by Song Duration",
                      text=dur_pop["popularity"].round(1))
        fig3.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        # Total tracks vs popularity
        trk_df = fdf.copy()
        trk_df["track_bin"] = pd.cut(trk_df["total_tracks"],
                                     bins=[0, 1, 5, 15, 30, 1000],
                                     labels=["Single(1)", "EP(2-5)",
                                             "Standard(6-15)", "Large(16-30)", "Mega(30+)"])
        trk_pop = trk_df.groupby("track_bin", observed=True)["popularity"].mean().reset_index()
        fig4 = px.bar(trk_pop, x="track_bin", y="popularity",
                      color="popularity", color_continuous_scale="Blues",
                      title="Avg Popularity by Album Size",
                      text=trk_pop["popularity"].round(1))
        fig4.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                           font_color="white", coloraxis_showscale=False)
        st.plotly_chart(fig4, use_container_width=True)

    # Explicit share over time
    st.markdown("#### Explicit Content Share Over Time")
    exp_time = fdf.groupby("date").apply(
        lambda x: (x["is_explicit"].sum() / len(x)) * 100
    ).reset_index()
    exp_time.columns = ["date", "explicit_pct"]
    fig5 = px.area(exp_time, x="date", y="explicit_pct",
                   title="Explicit Song Share (%) Over Time",
                   color_discrete_sequence=["#e8321c"])
    fig5.update_traces(fillcolor="rgba(232,50,28,0.15)")
    fig5.update_layout(plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                       font_color="white",
                       yaxis_title="Explicit Share (%)")
    st.plotly_chart(fig5, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#555;font-size:0.8rem;'>"
    "Atlantic Recording Corporation · US Top 50 Playlist Analytics · "
    "Unified Mentor Fellowship Project</p>",
    unsafe_allow_html=True
)

