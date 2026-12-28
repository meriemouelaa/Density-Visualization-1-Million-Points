"""
Beyond the "Blob": visualizing the density of 1 Million points
Interactive Dash / Plotly dashboard
  - Light / Dark theme toggle
  - Cross-filtering by cluster (dropdown + clickable linked view)
  - Cluster boundary overlays (1-sigma / 2-sigma ellipses) with statistical validation

Dependencies: pip install "dash>=2.9" plotly pandas numpy scipy
"""
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sample_colorscale
from scipy.ndimage import gaussian_filter
from dash import Dash, dcc, html, Input, Output, State, Patch, ctx, no_update

# ───────────────────────────── 1. DATA ─────────────────────────────
DATA_PATH = "data/dataset_1M.csv"
N_TOTAL = 1_000_000

# Ground truth of the 3 Gaussians (Table 1 of the report).
# Covariance matrices are pre-computed here and reused for the overlays.
CLUSTERS = {
    1: dict(name="Cluster 1", mean=(0.0, 0.0), sd=(1.0, 1.0), color="#56B4E9"),
    2: dict(name="Cluster 2", mean=(3.0, 3.0), sd=(1.5, 1.5), color="#E69F00"),
    3: dict(name="Cluster 3", mean=(-2.0, 4.0), sd=(2.0, 1.0), color="#CC79A7"),
}
for _spec in CLUSTERS.values():
    _spec["mean"] = np.array(_spec["mean"], dtype=float)
    _spec["cov"] = np.diag(np.array(_spec["sd"], dtype=float) ** 2)
ALL_IDS = list(CLUSTERS.keys())


def generate_dataset(path: str, n: int = N_TOTAL, seed: int = 42) -> pd.DataFrame:
    """Mixture of 3 Gaussians with a categorical cluster_id column (shuffled rows)."""
    rng = np.random.default_rng(seed)
    n1 = n // 3
    n2 = n // 3
    sizes = [n1, n2, n - n1 - n2]  # guarantees exactly n points
    xs, ys, ids = [], [], []
    for (cid, spec), size in zip(CLUSTERS.items(), sizes):
        xs.append(rng.normal(spec["mean"][0], spec["sd"][0], size))
        ys.append(rng.normal(spec["mean"][1], spec["sd"][1], size))
        ids.append(np.full(size, cid, dtype=np.int8))
    out = pd.DataFrame({"x": np.concatenate(xs), "y": np.concatenate(ys), "cluster_id": np.concatenate(ids)})
    # Shuffle so that overplotting is not biased by drawing order
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False, float_format="%.5f")
    return out


def dataset_is_valid(d) -> bool:
    return (d is not None and len(d) == N_TOTAL and {"x", "y", "cluster_id"} <= set(d.columns)
            and set(d["cluster_id"].unique()) == set(ALL_IDS))


print("Loading data...")
t0 = time.time()
df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else None
if not dataset_is_valid(df):
    print("Dataset missing or outdated (needs 1,000,000 rows and a cluster_id column): regenerating...")
    df = generate_dataset(DATA_PATH)

X = df["x"].to_numpy(dtype=np.float64)
Y = df["y"].to_numpy(dtype=np.float64)
CID = df["cluster_id"].to_numpy(dtype=np.int64)
XF, YF = X.astype(np.float32), Y.astype(np.float32)  # lighter WebGL scatter
N = len(df)
XMIN, XMAX, YMIN, YMAX = X.min(), X.max(), Y.min(), Y.max()
RANGE = [[XMIN, XMAX], [YMIN, YMAX]]

# Per-cluster arrays (used for fast cross-filtering)
CX = {c: X[CID == c] for c in ALL_IDS}
CY = {c: Y[CID == c] for c in ALL_IDS}
CLUSTER_N = {c: len(CX[c]) for c in ALL_IDS}

# Statistical validation: share of points inside the 1σ and 2σ ellipses
COVERAGE = {}
for c in ALL_IDS:
    d = np.column_stack([CX[c] - CLUSTERS[c]["mean"][0], CY[c] - CLUSTERS[c]["mean"][1]])
    d2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(CLUSTERS[c]["cov"]), d)  # squared Mahalanobis distance
    COVERAGE[c] = (int((d2 <= 1).sum()), int((d2 <= 4).sum()), CLUSTER_N[c])
THEORY_1 = 1 - np.exp(-1 / 2)  # P(chi2_2 <= 1) = 39.35 %
THEORY_2 = 1 - np.exp(-2)      # P(chi2_2 <= 4) = 86.47 %
print(f"Data loaded in {time.time() - t0:.2f}s - Shape: {df.shape}")

# ───────────────────────────── 2. THEME / UI CONSTANTS ─────────────────────────────
FONT = "Segoe UI, Roboto, Helvetica, Arial, sans-serif"
SCATTER_COLOR = "#2f6fdb"

THEMES = {
    "light": dict(template="plotly_white", paper="rgba(0,0,0,0)", plot="#f4f6f9", grid="#e3e8ef", font="#2c3e50"),
    "dark": dict(template="plotly_dark", paper="rgba(0,0,0,0)", plot="#0f1520", grid="#2a3444", font="#e6edf3"),
}

CSS = """
:root{
  --bg:#f4f6f9; --card:#ffffff; --soft:#f4f6f9; --text:#2c3e50; --muted:#7f8c8d;
  --border:#e3e8ef; --primary:#0145AC; --shadow:0 2px 8px rgba(0,0,0,.08);
}
:root[data-theme="dark"]{
  --bg:#0e131b; --card:#161c27; --soft:#1d2533; --text:#e6edf3; --muted:#9aa7b8;
  --border:#2a3444; --primary:#4c8dff; --shadow:0 2px 10px rgba(0,0,0,.5);
  color-scheme: dark;
  /* Dash 3+ component theming variables */
  --Dash-Fill-Inverse-Strong:#161c27; --Dash-Text-Strong:#e6edf3; --Dash-Text-Weak:#9aa7b8;
  --Dash-Text-Disabled:#6b778a; --Dash-Stroke-Strong:#3a4659; --Dash-Stroke-Weak:#2a3444;
  --Dash-Fill-Interactive-Strong:#4c8dff; --Dash-Fill-Primary-Hover:rgba(76,141,255,.18);
  --Dash-Fill-Primary-Active:rgba(76,141,255,.30); --Dash-Fill-Disabled:#1d2533;
}
html,body{margin:0;background:var(--bg);color:var(--text);font-family:Segoe UI,Roboto,Helvetica,Arial,sans-serif;}
body,.card,.sidebar,.note{transition:background-color .25s,color .25s,border-color .25s;}

.sidebar{position:fixed;top:0;left:0;bottom:0;width:300px;background:var(--card);
  border-right:1px solid var(--border);box-shadow:2px 0 8px rgba(0,0,0,.05);padding:28px 24px;
  overflow-y:auto;box-sizing:border-box;z-index:10;}
.sidebar-title{font-size:1.3em;font-weight:700;color:var(--primary);margin-bottom:24px;}
.section-title{font-size:.75em;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);
  margin:0 0 14px;padding-bottom:6px;border-bottom:1px solid var(--border);}
.field{margin-bottom:18px;}
.label{font-weight:600;font-size:.9em;margin-bottom:6px;display:block;color:var(--text);}
.hint{font-size:.82em;color:var(--muted);line-height:1.5;margin-top:10px;}

.main{margin-left:300px;padding:30px;box-sizing:border-box;min-height:100vh;}
.header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:24px;}
.title{color:var(--primary);margin:0 0 6px;font-size:2em;}
.subtitle{color:var(--muted);font-size:17px;margin:0;}

.card{background:var(--card);border-radius:12px;box-shadow:var(--shadow);}
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;margin-bottom:24px;}
.kpi{padding:18px;text-align:center;border-left:4px solid var(--primary);border-radius:10px;}
.kpi-value{font-size:1.9em;font-weight:bold;color:var(--primary);}
.kpi-label{color:var(--muted);margin-top:5px;font-size:.95em;}

.content-grid{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:20px;align-items:start;}
@media (max-width:1250px){.content-grid{grid-template-columns:1fr;}}
.panel{padding:25px;}
.panel-title{font-weight:700;color:var(--text);margin-bottom:4px;}
.note{margin-top:12px;padding:12px 16px;background:var(--soft);border-radius:8px;font-size:.92em;line-height:1.5;}
.note div + div{margin-top:6px;}

.btn-reset{width:100%;padding:8px;border:1px solid var(--border);background:transparent;color:var(--text);
  border-radius:8px;cursor:pointer;font:inherit;font-size:.88em;margin-top:8px;}
.btn-reset:hover{background:var(--soft);}

.theme-btn{display:inline-flex;border:1px solid var(--border);border-radius:999px;background:var(--card);
  padding:3px;cursor:pointer;font:inherit;}
.theme-btn .opt{padding:6px 16px;border-radius:999px;font-size:.85em;color:var(--muted);}
:root:not([data-theme="dark"]) .theme-btn .opt-light,
:root[data-theme="dark"] .theme-btn .opt-dark{background:var(--primary);color:#fff;}

/* Dark-mode overrides for dcc.Dropdown (Dash 2 class names) and sliders */
:root[data-theme="dark"] .Select-control{background:var(--card);border-color:var(--border);}
:root[data-theme="dark"] .Select-menu-outer{background:var(--card);border-color:var(--border);}
:root[data-theme="dark"] .Select-option{background:var(--card);color:var(--text);}
:root[data-theme="dark"] .Select-option.is-focused{background:rgba(76,141,255,.18);}
:root[data-theme="dark"] .Select-option.is-selected{background:rgba(76,141,255,.30);}
:root[data-theme="dark"] .Select-value-label,
:root[data-theme="dark"] .Select--single > .Select-control .Select-value .Select-value-label{color:var(--text)!important;}
:root[data-theme="dark"] .Select-placeholder{color:var(--muted);}
:root[data-theme="dark"] .Select-input > input{color:var(--text);}
:root[data-theme="dark"] .Select--multi .Select-value{background:rgba(76,141,255,.2);border-color:var(--primary);color:var(--text);}
:root[data-theme="dark"] .Select--multi .Select-value-icon{border-color:var(--primary);}
:root[data-theme="dark"] .Select-arrow{border-top-color:var(--muted);}
:root[data-theme="dark"] .VirtualizedSelectOption{color:var(--text);}
:root[data-theme="dark"] .VirtualizedSelectFocusedOption{background:rgba(76,141,255,.18)!important;}
.rc-slider-mark-text{color:var(--muted)!important;}
.rc-slider-mark-text-active{color:var(--text)!important;}
"""


def fmt(n) -> str:
    return f"{int(n):,}"


def kpi_card(value_id, label, value=None):
    return html.Div(className="card kpi", children=[
        html.Div(value, id=value_id, className="kpi-value"),
        html.Div(label, className="kpi-label"),
    ])


def section_title(text):
    return html.Div(text, className="section-title")


METHOD_NOTES = {
    "scatter": "Scatter plot: every point is drawn. At 1M points, overplotting turns the cloud into an "
               "opaque block where density is invisible.",
    "hist2d": "2D Histogram: the plane is divided into a grid and points are counted per cell. "
              "The clusters appear immediately.",
    "hexbin": "Hexbin: same principle with hexagonal cells (better radial symmetry, fewer grid artifacts).",
    "kde": "KDE: continuous density estimate (Gaussian kernel), read like a topographic map.",
}

# ───────────────────────────── 3. COMPUTATION (server side) ─────────────────────────────
@lru_cache(maxsize=16)
def selection_index(sel: tuple):
    return np.flatnonzero(np.isin(CID, sel))


def selection_count(sel: tuple) -> int:
    return sum(CLUSTER_N[c] for c in sel)


def centers(bins: int):
    xe = np.linspace(XMIN, XMAX, bins + 1)
    ye = np.linspace(YMIN, YMAX, bins + 1)
    return (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, xe[1] - xe[0], ye[1] - ye[0]


@lru_cache(maxsize=128)
def cluster_hist(cid: int, bins: int):
    H, _, _ = np.histogram2d(CX[cid], CY[cid], bins=bins, range=RANGE)
    return H


def selection_hist(sel: tuple, bins: int):
    H = sum(cluster_hist(c, bins) for c in sel)
    xc, yc, _, _ = centers(bins)
    return H, xc, yc


@lru_cache(maxsize=64)
def kde_grid(smooth: int, sel: tuple, grid: int = 250):
    H = sum(cluster_hist(c, grid) for c in sel)
    xc, yc, dx, dy = centers(grid)
    dens = H / (selection_count(sel) * dx * dy)
    return gaussian_filter(dens, sigma=smooth), xc, yc


@lru_cache(maxsize=128)
def hex_cluster(cid: int, bins: int):
    """Hexagonal binning of one cluster (pointy-top grid, axial coordinates)."""
    x, y = CX[cid], CY[cid]
    s = (XMAX - XMIN) / (bins * np.sqrt(3))  # hexagon radius
    cx = (np.sqrt(3) / 3 * x - y / 3) / s
    cz = (2 / 3 * y) / s
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fix_x = (dx > dy) & (dx > dz)
    fix_y = ~fix_x & (dy > dz)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(~fix_x & ~fix_y, -rx - ry, rz)
    key = (rx.astype(np.int64) + 10_000) * 20_001 + (rz.astype(np.int64) + 10_000)
    return np.unique(key, return_counts=True)


@lru_cache(maxsize=64)
def hex_selection(sel: tuple, bins: int):
    parts = [hex_cluster(c, bins) for c in sel]
    keys = np.concatenate([p[0] for p in parts])
    cnts = np.concatenate([p[1] for p in parts])
    uniq, inv = np.unique(keys, return_inverse=True)
    counts = np.bincount(inv, weights=cnts).astype(np.int64)
    s = (XMAX - XMIN) / (bins * np.sqrt(3))
    qq = uniq // 20_001 - 10_000
    rr = uniq % 20_001 - 10_000
    hx = s * np.sqrt(3) * (qq + rr / 2)
    hy = s * 1.5 * rr
    return hx, hy, counts, s


def colorbar_for(vmax: float, log: bool, title: str):
    if log:
        top = int(np.floor(np.log10(max(vmax, 1))))
        vals = list(range(0, top + 1))
        return dict(title=title, tickvals=vals, ticktext=[f"{10 ** v:,}" for v in vals])
    return dict(title=title)


def ellipse_xy(mean, cov, k, n=150):
    """k-sigma ellipse of a 2D Gaussian via eigen-decomposition of its covariance matrix."""
    w, V = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    pts = V @ (k * np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)])) + np.asarray(mean)[:, None]
    return pts[0], pts[1]


# ───────────────────────────── 4. FIGURES ─────────────────────────────
def add_overlay(fig, sel, gl=False):
    """Mathematical cluster boundaries: 1σ (solid) and 2σ (dashed) ellipses with a dark halo for contrast."""
    Trace = go.Scattergl if gl else go.Scatter
    for cid in sel:
        spec = CLUSTERS[cid]
        for k, dash in ((2, "dash"), (1, "solid")):
            ex, ey = ellipse_xy(spec["mean"], spec["cov"], k)
            fig.add_trace(Trace(x=ex, y=ey, mode="lines", showlegend=False, hoverinfo="skip",
                                line=dict(color="rgba(0,0,0,0.65)", width=5, dash=dash)))
            fig.add_trace(Trace(x=ex, y=ey, mode="lines", showlegend=False,
                                line=dict(color=spec["color"], width=2.5, dash=dash),
                                hovertemplate=f"{spec['name']}: {k}σ boundary<extra></extra>"))
        fig.add_annotation(x=spec["mean"][0], y=spec["mean"][1], text=f"C{cid}", showarrow=False,
                           font=dict(color="white", size=12), bgcolor="rgba(0,0,0,0.7)",
                           bordercolor=spec["color"], borderwidth=1.5, borderpad=3)


def overlay_note(sel):
    n = sum(COVERAGE[c][2] for c in sel)
    p1 = 100 * sum(COVERAGE[c][0] for c in sel) / n
    p2 = 100 * sum(COVERAGE[c][1] for c in sel) / n
    return (f"Cluster boundaries (known mean and covariance): solid = 1σ ellipse, containing {p1:.1f}% of the "
            f"selected points (theory {100 * THEORY_1:.1f}%); dashed = 2σ ellipse, containing {p2:.1f}% "
            f"(theory {100 * THEORY_2:.1f}%).")


def fig_scatter(n_points: int, sel: tuple):
    idx = selection_index(sel)
    if 0 < n_points < len(idx):
        idx = idx[:n_points]  # dataset rows are shuffled, so this is a uniform random sample
    n_show = len(idx)
    small = n_show <= 20_000
    fig = go.Figure(go.Scattergl(
        x=XF[idx], y=YF[idx], mode="markers",
        marker=dict(size=3 if small else 2, color=SCATTER_COLOR, opacity=0.5 if small else 0.15),
        hovertemplate="X %{x:.2f}<br>Y %{y:.2f}<extra></extra>",
    ))
    verdict = "still readable" if n_show < 50_000 else ("overplotting starts" if n_show < 500_000
                                                          else "the unreadable blob")
    fig.update_layout(title=f"Scatter Plot ({fmt(n_show)} points) - {verdict}")
    return fig, fmt(n_show)


def fig_hist2d(bins: int, colorscale: str, log: bool, sel: tuple):
    H, xc, yc = selection_hist(sel, bins)
    z = np.where(H > 0, np.log10(np.maximum(H, 1)), np.nan) if log else np.where(H > 0, H, np.nan)
    fig = go.Figure(go.Heatmap(
        x=xc, y=yc, z=z.T, customdata=H.T, colorscale=colorscale, hoverongaps=False,
        colorbar=colorbar_for(H.max(), log, "Points"),
        hovertemplate="X %{x:.2f}<br>Y %{y:.2f}<br>Points: %{customdata:,.0f}<extra></extra>",
    ))
    fig.update_layout(title=f"2D Histogram ({bins}×{bins} bins{', log scale' if log else ''})")
    return fig, f"{fmt((H > 0).sum())} cells"


def fig_hexbin(bins: int, colorscale: str, log: bool, sel: tuple):
    hx, hy, counts, s = hex_selection(sel, bins)
    vals = np.log10(counts) if log else counts.astype(float)
    vmin, vmax = vals.min(), vals.max()
    levels = 24
    lvl = np.minimum(((vals - vmin) / max(vmax - vmin, 1e-9) * levels).astype(int), levels - 1)
    colors = sample_colorscale(colorscale, [(i + 0.5) / levels for i in range(levels)])

    ang = np.deg2rad(30 + 60 * np.arange(7))  # 6 vertices + closing point
    fig = go.Figure()
    for k in range(levels):
        m = lvl == k
        if not m.any():
            continue
        px_ = hx[m][:, None] + s * np.cos(ang)[None, :]
        py_ = hy[m][:, None] + s * np.sin(ang)[None, :]
        px_ = np.hstack([px_, np.full((px_.shape[0], 1), np.nan)]).ravel()
        py_ = np.hstack([py_, np.full((py_.shape[0], 1), np.nan)]).ravel()
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines", fill="toself", fillcolor=colors[k],
                                 line=dict(width=0.3, color=colors[k]), hoverinfo="skip", showlegend=False))
    # invisible points for tooltips + colorbar carrier
    fig.add_trace(go.Scatter(
        x=hx, y=hy, mode="markers", marker=dict(size=8, opacity=0), showlegend=False,
        customdata=counts, hovertemplate="X %{x:.2f}<br>Y %{y:.2f}<br>Points: %{customdata:,}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(colorscale=colorscale, cmin=vmin, cmax=vmax, color=[vmin], showscale=True,
                    colorbar=colorbar_for(counts.max(), log, "Points"))))
    fig.update_layout(title=f"Hexbin (~{bins} hexagons across{', log scale' if log else ''})")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig, f"{fmt(len(counts))} hexagons"


def fig_kde(smooth: int, colorscale: str, sel: tuple):
    dens, xc, yc = kde_grid(smooth, sel)
    fig = go.Figure(go.Contour(
        x=xc, y=yc, z=dens.T, colorscale=colorscale, ncontours=30,
        contours=dict(coloring="fill", showlines=False),
        colorbar=dict(title="Density"),
        hovertemplate="X %{x:.2f}<br>Y %{y:.2f}<br>Density: %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(title=f"2D KDE (Gaussian kernel, smoothing σ = {smooth})")
    return fig, "Continuous surface"


def fig_composition(sel: tuple):
    ids = ALL_IDS
    counts = [CLUSTER_N[c] for c in ids]
    colors = [CLUSTERS[c]["color"] if c in sel else "rgba(150,150,150,0.35)" for c in ids]
    fig = go.Figure(go.Bar(
        x=[CLUSTERS[c]["name"] for c in ids], y=counts, marker_color=colors,
        text=[fmt(n) for n in counts], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>%{y:,} points<br>Click to include / exclude<extra></extra>",
    ))
    fig.update_layout(title=" ", margin=dict(l=50, r=10, t=55, b=40),
                      yaxis=dict(range=[0, max(counts) * 1.18], title="Points"),
                      title_font=dict(size=14), dragmode=False)
    apply_theme(fig, "light" if False else CURRENT_THEME_HOLDER["theme"])
    return fig


def empty_figure(message: str):
    fig = go.Figure()
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=message, showarrow=False, font=dict(size=16))
    return fig


def apply_theme(fig, theme: str):
    t = THEMES[theme]
    fig.update_layout(template=t["template"], paper_bgcolor=t["paper"], plot_bgcolor=t["plot"],
                      font=dict(family=FONT, color=t["font"]))
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"])
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"])


# Small holder so fig_composition can read the theme passed by its callback
CURRENT_THEME_HOLDER = {"theme": "light"}

# ───────────────────────────── 5. APPLICATION ─────────────────────────────
app = Dash(__name__)
app.title = "Density Visualization Dashboard"
app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")

sidebar = html.Div(className="sidebar", children=[
    html.Div("Controls", className="sidebar-title"),

    # Section 1: cross-filter
    section_title("Filter"),
    html.Div(className="field", children=[
        html.Label("Filter by cluster", className="label"),
        dcc.Dropdown(
            id="cluster-filter", multi=True, value=ALL_IDS,
            options=[{"label": f"{CLUSTERS[c]['name']} ({fmt(CLUSTER_N[c])} points)", "value": c}
                     for c in ALL_IDS]),
        html.Button("Reset filter", id="reset-btn", n_clicks=0, className="btn-reset"),
    ]),

    # Section 2: method
    section_title("Visualization"),
    html.Div(className="field", children=[
        html.Label("Method", className="label"),
        dcc.Dropdown(
            id="method-dropdown",
            options=[
                {"label": "Scatter Plot (the problem)", "value": "scatter"},
                {"label": "2D Histogram (density heatmap)", "value": "hist2d"},
                {"label": "Hexbin (hexagonal binning)", "value": "hexbin"},
                {"label": "Contour Plot (KDE)", "value": "contour"},
            ],
            value="scatter", clearable=False),
    ]),

    # Section 3: method-specific parameters
    section_title("Parameters"),
    html.Div(id="points-box", className="field", children=[
        html.Label("Points displayed", className="label"),
        dcc.Dropdown(
            id="points-dropdown",
            options=[
                {"label": "10,000 (readable)", "value": 10_000},
                {"label": "100,000", "value": 100_000},
                {"label": "All selected points (blob)", "value": 0},
            ],
            value=0, clearable=False),
    ]),
    html.Div(id="bins-box", className="field", children=[
        html.Label("Resolution (bins)", className="label"),
        dcc.Slider(id="bins-slider", min=20, max=150, step=10, value=80,
                   marks={20: "20", 50: "50", 80: "80", 110: "110", 150: "150"},
                   tooltip={"placement": "bottom", "always_visible": True}),
    ]),
    html.Div(id="scale-box", className="field", style={"marginTop": "28px"}, children=[
        html.Label("Count scale", className="label"),
        dcc.RadioItems(id="scale-radio",
                       options=[{"label": " Linear", "value": "lin"},
                                {"label": " Logarithmic", "value": "log"}],
                       value="log", inline=True,
                       inputStyle={"marginRight": "4px"}, labelStyle={"marginRight": "16px"}),
    ]),
    html.Div(id="smooth-box", className="field", children=[
        html.Label("KDE smoothing (σ)", className="label"),
        dcc.Slider(id="smooth-slider", min=2, max=14, step=2, value=6,
                   marks={2: "2", 6: "6", 10: "10", 14: "14"},
                   tooltip={"placement": "bottom", "always_visible": True}),
    ]),

    # Section 4: appearance + overlay
    section_title("Appearance"),
    html.Div(id="color-box", className="field", children=[
        html.Label("Color scale", className="label"),
        dcc.Dropdown(
            id="colorscale-dropdown",
            options=[{"label": c, "value": c} for c in ["Viridis", "Plasma", "Cividis", "Blues", "Hot"]],
            value="Viridis", clearable=False),
    ]),
    html.Div(className="field", children=[
        dcc.Checklist(id="overlay-check",
                      options=[{"label": " Show cluster boundaries (1σ / 2σ)", "value": "on"}],
                      value=[], inputStyle={"marginRight": "4px"}),
    ]),

])

main = html.Div(className="main", children=[
    html.Div(className="header", children=[
        html.Div([
            html.H1("Beyond the \"Blob\"", className="title"),
            html.P("Visualizing the density of 1 Million points", className="subtitle"),
        ]),
        html.Button(id="theme-btn", n_clicks=0, className="theme-btn", title="Toggle light / dark theme", children=[
            html.Span("Light", className="opt opt-light"),
            html.Span("Dark", className="opt opt-dark"),
        ]),
    ]),

    # KPI cards (top)
    html.Div(className="kpi-grid", children=[
        kpi_card("kpi-total", f"Selected points (of {fmt(N)})", fmt(N)),
        kpi_card("kpi-clusters", "Clusters selected", f"{len(ALL_IDS)} of {len(ALL_IDS)}"),
        kpi_card("kpi-shown", "Items displayed"),
        kpi_card("kpi-time", "Computation time"),
    ]),

    html.Div(className="content-grid", children=[
        # Main density view
        html.Div(className="card panel", children=[
            dcc.Loading(type="circle", color="#4c8dff", children=dcc.Graph(
                id="main-graph", style={"height": "620px"},
                config={"displaylogo": False,
                        "toImageButtonOptions": {"format": "png", "filename": "density_plot",
                                                 "height": 800, "width": 1200, "scale": 2}})),
            html.Div(id="method-note", className="note"),
        ]),
        # Linked view (cross-filtering)
        html.Div(className="card panel", children=[
            html.Div(" Clauster Breakdown", className="panel-title"),
            dcc.Graph(id="composition-graph", style={"height": "340px"},
                      config={"displayModeBar": False}),
        ]),
    ]),

    dcc.Store(id="theme-store", storage_type="local", data="light"),
    html.Div(id="theme-sink", style={"display": "none"}),
])

app.layout = html.Div([sidebar, main])

# ───────────────────────────── 6. CALLBACKS ─────────────────────────────
# --- Theme toggle (client side) ---
app.clientside_callback(
    """
    function(n, current) {
        if (!n) { return window.dash_clientside.no_update; }
        return (current === 'dark') ? 'light' : 'dark';
    }
    """,
    Output("theme-store", "data"), Input("theme-btn", "n_clicks"), State("theme-store", "data"),
)
app.clientside_callback(
    """
    function(theme) {
        var t = theme || 'light';
        document.documentElement.setAttribute('data-theme', t);
        return t;
    }
    """,
    Output("theme-sink", "children"), Input("theme-store", "data"),
)


# --- Re-theme the main figure without resending the data (Patch) ---
@app.callback(Output("main-graph", "figure", allow_duplicate=True),
              Input("theme-store", "data"), prevent_initial_call=True)
def retheme_main(theme):
    t = THEMES[theme or "light"]
    patched = Patch()
    patched["layout"]["template"] = pio.templates[t["template"]].to_plotly_json()
    patched["layout"]["paper_bgcolor"] = t["paper"]
    patched["layout"]["plot_bgcolor"] = t["plot"]
    patched["layout"]["font"]["color"] = t["font"]
    for axis in ("xaxis", "yaxis"):
        patched["layout"][axis]["gridcolor"] = t["grid"]
        patched["layout"][axis]["zerolinecolor"] = t["grid"]
    return patched


# --- Show only the controls relevant to the selected method ---
@app.callback(
    Output("points-box", "style"), Output("bins-box", "style"), Output("scale-box", "style"),
    Output("smooth-box", "style"), Output("color-box", "style"),
    Input("method-dropdown", "value"),
)
def toggle_controls(method):
    hide = {"display": "none"}
    show = {"display": "block"}
    show_scale = {"display": "block", "marginTop": "28px"}
    return (
        show if method == "scatter" else hide,
        show if method in ("hist2d", "hexbin") else hide,
        show_scale if method in ("hist2d", "hexbin") else hide,
        show if method == "contour" else hide,
        hide if method == "scatter" else show,
    )


# --- Cross-filtering: bar click / reset button update the cluster filter ---
@app.callback(
    Output("cluster-filter", "value"), Output("composition-graph", "clickData"),
    Input("composition-graph", "clickData"), Input("reset-btn", "n_clicks"),
    State("cluster-filter", "value"),
    prevent_initial_call=True,
)
def sync_filter(click, _n, current):
    current = list(current or [])
    if ctx.triggered_id == "reset-btn":
        return ALL_IDS, None
    if ctx.triggered_id == "composition-graph" and click:
        try:
            cid = int(click["points"][0]["x"].split()[-1])
        except (KeyError, IndexError, ValueError):
            return no_update, None
        current = [c for c in current if c != cid] if cid in current else current + [cid]
        return sorted(current), None
    return no_update, no_update


# --- Linked view ---
@app.callback(Output("composition-graph", "figure"),
              Input("cluster-filter", "value"), Input("theme-store", "data"))
def update_composition(clusters, theme):
    CURRENT_THEME_HOLDER["theme"] = theme or "light"
    return fig_composition(tuple(sorted(clusters or [])))


# --- Main density view + KPIs ---
@app.callback(
    Output("main-graph", "figure"), Output("kpi-total", "children"), Output("kpi-clusters", "children"),
    Output("kpi-shown", "children"), Output("kpi-time", "children"), Output("method-note", "children"),
    Input("method-dropdown", "value"), Input("bins-slider", "value"),
    Input("colorscale-dropdown", "value"), Input("points-dropdown", "value"),
    Input("scale-radio", "value"), Input("smooth-slider", "value"),
    Input("cluster-filter", "value"), Input("overlay-check", "value"),
    State("theme-store", "data"),
)
def update_graph(method, bins, colorscale, n_points, scale, smooth, clusters, overlay, theme):
    t0 = time.perf_counter()
    theme = theme or "light"
    sel = tuple(sorted(clusters or []))

    if not sel:
        fig = empty_figure("Select at least one cluster to display data.")
        apply_theme(fig, theme)
        fig.update_layout(margin=dict(l=50, r=20, t=55, b=45), uirevision="empty")
        return fig, "0", f"0 of {len(ALL_IDS)}", "0", "0.00 s", "No cluster selected."

    log = scale == "log"
    gl = False
    if method == "scatter":
        fig, shown = fig_scatter(n_points, sel)
        gl = True
    elif method == "hist2d":
        fig, shown = fig_hist2d(bins, colorscale, log, sel)
    elif method == "hexbin":
        fig, shown = fig_hexbin(bins, colorscale, log, sel)
    else:
        fig, shown = fig_kde(smooth, colorscale, sel)
        method = "kde"

    show_overlay = bool(overlay)
    if show_overlay:
        add_overlay(fig, sel, gl=gl)

    fig.update_layout(
        margin=dict(l=50, r=20, t=55, b=45),
        xaxis_title="Variable X", yaxis_title="Variable Y",
        title_font=dict(size=16),
        uirevision=method,  # keeps zoom when a parameter changes
    )
    apply_theme(fig, theme)
    elapsed = time.perf_counter() - t0

    note = [html.Div(METHOD_NOTES[method])]
    if show_overlay:
        note.append(html.Div(overlay_note(sel)))
    return fig, fmt(selection_count(sel)), f"{len(sel)} of {len(ALL_IDS)}", shown, f"{elapsed:.2f} s", note


if __name__ == "__main__":
    print("\nStarting Dash server...")
    print("Open your browser at: http://127.0.0.1:8050\n")
    app.run(debug=True, host="127.0.0.1", port=8050)