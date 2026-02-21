import streamlit as st
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

st.set_page_config(layout="wide")

# ---------------------------
# CUSTOM FUTURISTIC CSS
# ---------------------------
st.markdown("""
<style>
body {
    background: linear-gradient(-45deg, #0f2027, #203a43, #2c5364, #000000);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
    color: white;
}
@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
.big-title {
    font-size: 48px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 10px;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    opacity: 0.8;
    margin-bottom: 40px;
}
.metric-card {
    background: rgba(255, 255, 255, 0.08);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    backdrop-filter: blur(10px);
    box-shadow: 0 0 20px rgba(0,255,255,0.3);
    transition: 0.3s ease;
}
.metric-card:hover {
    box-shadow: 0 0 30px rgba(0,255,255,0.6);
    transform: scale(1.05);
}
.metric-number {
    font-size: 36px;
    font-weight: bold;
}
.section-title {
    font-size: 28px;
    margin-top: 40px;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# HEADER
# ---------------------------
st.markdown('<div class="big-title">🛰 AI Geo Intelligence Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">U-Net | Sentinel-2 | Chandigarh Urban Analysis</div>', unsafe_allow_html=True)

# ---------------------------
# LOAD DATA
# ---------------------------
gdf = gpd.read_file("data/processed/buildings_clean.geojson")

if gdf.crs.to_string() == "EPSG:4326":
    gdf_proj = gdf.to_crs(epsg=32643)
else:
    gdf_proj = gdf

areas = gdf_proj.geometry.area
total_buildings = len(gdf)
total_area = areas.sum()
avg_area = areas.mean()

# ---------------------------
# METRICS SECTION
# ---------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div>Total Buildings</div>
        <div class="metric-number">{total_buildings}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div>Total Area (m²)</div>
        <div class="metric-number">{total_area:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div>Average Area (m²)</div>
        <div class="metric-number">{avg_area:,.1f}</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------
# MAP SECTION
# ---------------------------
st.markdown('<div class="section-title">🗺 Interactive Map</div>', unsafe_allow_html=True)

m = folium.Map(location=[30.7, 76.8], zoom_start=11, tiles=None)

folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri Satellite",
    name="Satellite",
    overlay=False
).add_to(m)

folium.GeoJson(
    gdf,
    name="Detected Buildings",
    style_function=lambda x: {
        "fillColor": "#00ffff",
        "color": "#00ffff",
        "weight": 1,
        "fillOpacity": 0.5,
    }
).add_to(m)

folium.LayerControl().add_to(m)

st_folium(m, width=1200, height=600)

# ---------------------------
# 3D BUILDING EXTRUSION
# ---------------------------
st.markdown('<div class="section-title">🏙 3D Building Extrusion Simulation</div>', unsafe_allow_html=True)

# Use centroids for pseudo 3D
centroids = gdf_proj.geometry.centroid
xs = centroids.x
ys = centroids.y

# Normalize heights
heights = np.log1p(areas)
heights = (heights / heights.max()) * 200

fig3d = go.Figure()

for x, y, h in zip(xs, ys, heights):
    fig3d.add_trace(go.Scatter3d(
        x=[x, x],
        y=[y, y],
        z=[0, h],
        mode='lines',
        line=dict(
            color='cyan',
            width=2
        ),
        showlegend=False
    ))

fig3d.add_trace(go.Scatter3d(
    x=xs,
    y=ys,
    z=heights,
    mode='markers',
    marker=dict(
        size=3,
        color=heights,
        colorscale='Turbo'
    ),
    showlegend=False
))

fig3d.update_layout(
    template="plotly_dark",
    height=700,
    scene=dict(
        bgcolor="black",
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Relative Height",
    )
)


st.markdown('<div class="section-title">🏙 Advanced 3D Urban Intelligence</div>', unsafe_allow_html=True)

import plotly.graph_objects as go
from shapely.geometry import Polygon

# -------------------------
# CONTROLS
# -------------------------
colA, colB, colC = st.columns(3)

with colA:
    height_scale = st.slider("Height Multiplier", 50, 500, 200)

with colB:
    min_area = st.slider("Minimum Area Filter (m²)", 
                         int(areas.min()), 
                         int(areas.max()), 
                         int(areas.mean()))

with colC:
    view_mode = st.selectbox("Camera View", 
                             ["Isometric", "Top Down", "Side View"])

# -------------------------
# FILTER DATA
# -------------------------
gdf_filtered = gdf_proj[gdf_proj.geometry.area >= min_area]
areas_filtered = gdf_filtered.geometry.area

# Performance sampling
gdf_small = gdf_filtered.sample(min(400, len(gdf_filtered)))
areas_small = gdf_small.geometry.area

# Log scaling
heights = np.log1p(areas_small)
heights = (heights / heights.max()) * height_scale

# Percentile coloring
percentiles = areas_small.rank(pct=True)

fig = go.Figure()

# -------------------------
# BUILD 3D EXTRUSIONS
# -------------------------
for geom, h, pct in zip(gdf_small.geometry, heights, percentiles):

    if geom.geom_type == "Polygon":

        x, y = geom.exterior.coords.xy
        x = np.array(x)
        y = np.array(y)

        z_base = np.zeros_like(x)
        z_top = np.ones_like(x) * h

        fig.add_trace(go.Mesh3d(
            x=x,
            y=y,
            z=z_top,
            intensity=z_top,
            colorscale="Turbo",
            opacity=0.9,
            hoverinfo="text",
            text=f"Area: {int(np.exp(h))} m²<br>Percentile: {pct:.2f}",
            showscale=False
        ))

# -------------------------
# CAMERA PRESETS
# -------------------------
camera_settings = {
    "Isometric": dict(eye=dict(x=1.5, y=1.5, z=1)),
    "Top Down": dict(eye=dict(x=0, y=0, z=3)),
    "Side View": dict(eye=dict(x=3, y=0, z=0.5))
}

fig.update_layout(
    template="plotly_dark",
    height=800,
    scene=dict(
        bgcolor="black",
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Height",
        camera=camera_settings[view_mode]
    )
)

st.plotly_chart(fig, use_container_width=True)

st.plotly_chart(fig3d, use_container_width=True)

st.markdown("""
Each point represents a detected building.  
Height is proportional to building footprint area.  
You can rotate, zoom, and explore the 3D urban structure.
""")

# ---------------------------
# GRAPHS SECTION
# ---------------------------
st.markdown('<div class="section-title">📊 Analytical Insights</div>', unsafe_allow_html=True)

col4, col5 = st.columns(2)

with col4:
    fig1, ax1 = plt.subplots()
    ax1.hist(areas, bins=25)
    ax1.set_title("Building Area Distribution")
    ax1.set_xlabel("Area (m²)")
    ax1.set_ylabel("Frequency")
    st.pyplot(fig1)

with col5:
    fig2, ax2 = plt.subplots()
    ax2.boxplot(areas)
    ax2.set_title("Area Spread")
    st.pyplot(fig2)

# ---------------------------
# FOOTER
# ---------------------------
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("Model: U-Net | Encoder: ResNet18 | Post-processing: Sieve + Threshold", unsafe_allow_html=True)