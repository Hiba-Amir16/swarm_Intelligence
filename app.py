import streamlit as st
import numpy as np
from matplotlib.figure import Figure
import io
import time
from obstacle import Obstacle
from swarm import Swarm
from rag_system import SwarmRAGSystem

# Initialize configuration and page settings (called exactly once)
st.set_page_config(
    page_title="Autonomous Multi-Drone Swarm Navigation Center",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium engineering dashboard styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* Main App styling */
.stApp {
    background-color: #080c14 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #0f131a !important;
    border-right: 1px solid #1e2638 !important;
}

section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Inter', sans-serif !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}

.sidebar-divider {
    height: 1px;
    background: #1e2638;
    margin: 16px 0;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Typography resets */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}

h1 {
    color: #ffffff !important;
}

h2 {
    color: #ffffff !important;
}

h3 {
    color: #ffffff !important;
}

/* Custom cards */
.custom-card {
    background-color: #0f131a !important;
    border: 1px solid #1e2638 !important;
    border-radius: 8px !important;
    padding: 16px !important;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.15) !important;
    margin-bottom: 16px !important;
}

/* Metric card widgets */
.metric-card {
    background-color: #0f131a !important;
    border: 1px solid #1e2638 !important;
    padding: 12px 10px !important;
    border-radius: 8px !important;
    text-align: center !important;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1) !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
}

.metric-card:hover {
    border-color: #38bdf8 !important;
    box-shadow: 0 4px 12px rgba(56, 189, 248, 0.1) !important;
    transform: translateY(-1px) !important;
}

.metric-value {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 20px !important;
    font-weight: 600 !important;
    color: #ffffff !important;
    margin-top: 2px;
}

.metric-label {
    font-size: 10px !important;
    text-transform: uppercase !important;
    color: #94a3b8 !important;
    letter-spacing: 0.05em !important;
    font-weight: 600 !important;
}

/* App Header block */
.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 20px;
    background-color: #0f131a;
    border: 1px solid #1e2638;
    border-radius: 8px;
    margin-bottom: 16px;
}

.header-title {
    margin: 0 !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    color: #ffffff !important;
    letter-spacing: -0.01em !important;
}

.header-subtitle {
    margin: 2px 0 0 0 !important;
    font-size: 11px !important;
    color: #94a3b8 !important;
    font-weight: 400 !important;
}

.status-indicator-active {
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.06);
    border: 1px solid rgba(16, 185, 129, 0.2);
    padding: 5px 10px;
    border-radius: 4px;
}

.status-indicator-paused {
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(148, 163, 184, 0.06);
    border: 1px solid rgba(148, 163, 184, 0.2);
    padding: 5px 10px;
    border-radius: 4px;
}

.status-dot-active {
    width: 7px;
    height: 7px;
    background-color: #10b981;
    border-radius: 50%;
    display: inline-block;
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.5);
    animation: status-pulse 2s infinite;
}

.status-dot-paused {
    width: 7px;
    height: 7px;
    background-color: #94a3b8;
    border-radius: 50%;
    display: inline-block;
}

@keyframes status-pulse {
    0% {
        transform: scale(0.95);
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6);
    }
    70% {
        transform: scale(1);
        box-shadow: 0 0 0 6px rgba(16, 185, 129, 0);
    }
    100% {
        transform: scale(0.95);
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
    }
}

.status-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.status-text-active {
    color: #10b981;
}

.status-text-paused {
    color: #94a3b8;
}

/* Button UI overrides */
div.stButton > button {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    border-radius: 6px !important;
    border: 1px solid #334155 !important;
    transition: all 0.2s ease !important;
    height: auto !important;
    padding: 6px 12px !important;
    box-shadow: none !important;
}

div.stButton > button:hover {
    background: #334155 !important;
    border-color: #475569 !important;
    color: #ffffff !important;
}

/* Primary buttons */
div.stButton > button[kind="primary"] {
    background: #0ea5e9 !important;
    color: #ffffff !important;
    border: 1px solid #0284c7 !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="primary"]:hover {
    background: #0284c7 !important;
    border-color: #0369a1 !important;
}

/* Scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}

::-webkit-scrollbar-track {
    background: #080c14;
}

::-webkit-scrollbar-thumb {
    background: #1e2638;
    border-radius: 3px;
}

::-webkit-scrollbar-thumb:hover {
    background: #334155;
}

/* Hide Streamlit generic headers/footers to make it look like a custom product */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# Helper function to trigger Streamlit rerun
def trigger_rerun():
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()

# ----------------- SESSION STATE SETUP -----------------
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = SwarmRAGSystem()
if 'dim' not in st.session_state:
    st.session_state.dim = 2
if 'swarm' not in st.session_state:
    st.session_state.swarm = Swarm(num_drones=20, dim=2)
if 'target' not in st.session_state:
    st.session_state.target = np.array([85.0, 85.0])
if 'obstacles' not in st.session_state:
    st.session_state.obstacles = [
        Obstacle(30, 40, 12, 20, label="Red Zone Tower"),
        Obstacle(65, 15, 15, 15, label="Blue Zone Warehouse"),
    ]
if 'weights' not in st.session_state:
    st.session_state.weights = {
        'separation': 0.15,
        'alignment': 0.05,
        'cohesion': 0.02,
        'goal': 0.08,
        'obstacle': 0.4,
        'sep_dist': 8.0,
        'neigh_dist': 20.0,
        'obs_dist': 12.0,
        'speed_limit': 2.0
    }
if 'running' not in st.session_state:
    st.session_state.running = False
if 'rag_logs' not in st.session_state:
    st.session_state.rag_logs = []
if 'last_nlp_parsed' not in st.session_state:
    st.session_state.last_nlp_parsed = None
if 'fps' not in st.session_state:
    st.session_state.fps = 0.0
if 'last_time' not in st.session_state:
    st.session_state.last_time = time.time()

# Helper to change dimension cleanly
def update_dimension(new_dim):
    if new_dim != st.session_state.dim:
        st.session_state.dim = new_dim
        st.session_state.swarm.reset(dim=new_dim)
        if new_dim == 3:
            st.session_state.target = np.array([85.0, 85.0, 50.0])
            st.session_state.obstacles = [
                Obstacle(30, 40, 12, 20, z=0.0, depth=60.0, label="Red Zone Tower"),
                Obstacle(65, 15, 15, 15, z=0.0, depth=30.0, label="Blue Zone Warehouse"),
            ]
        else:
            st.session_state.target = np.array([85.0, 85.0])
            st.session_state.obstacles = [
                Obstacle(30, 40, 12, 20, label="Red Zone Tower"),
                Obstacle(65, 15, 15, 15, label="Blue Zone Warehouse"),
            ]
        st.session_state.running = False

# Helper to apply parsed NLP command parameters
def apply_nlp_command(result):
    params = result["parameters"]
    new_dim = params.get("dimension", 2)
    st.session_state.dim = new_dim
    
    # Reset swarm with the target agent size and dimension
    num_drones = params.get("num_drones", 20)
    st.session_state.swarm.reset(num_drones=num_drones, dim=new_dim)
    
    # Configure target coordinates
    st.session_state.target = np.array(params.get("target"))
    
    # Configure obstacles
    new_obstacles = []
    for obs in params.get("obstacles", []):
        new_obstacles.append(
            Obstacle(
                x=obs["x"],
                y=obs["y"],
                width=obs["width"],
                height=obs["height"],
                z=obs.get("z", 0.0),
                depth=obs.get("depth", 0.0),
                label=obs.get("label", "Obstacle")
            )
        )
    st.session_state.obstacles = new_obstacles
    
    # Set speed limit override
    st.session_state.weights['speed_limit'] = params.get("speed_limit", 2.0)
    st.session_state.running = False

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown("<h2 style='font-size: 18px; margin-top:0;'>Simulation Control</h2>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

# Fleet Configuration
st.sidebar.markdown("<h3 style='font-size: 14px; margin-bottom: 8px;'>Fleet Settings</h3>", unsafe_allow_html=True)

# Fleet Size Control
num_drones = st.sidebar.slider("Number of Drones", 5, 50, value=len(st.session_state.swarm.drones), step=1)
if num_drones != len(st.session_state.swarm.drones):
    st.session_state.swarm.reset(num_drones=num_drones, dim=st.session_state.dim)
    st.session_state.running = False
    trigger_rerun()
    
# Dimension Control
mode_options = ["2D Field Simulation", "3D Airspace Simulation"]
selected_mode = st.sidebar.radio(
    "Simulation Mode", 
    mode_options, 
    index=0 if st.session_state.dim == 2 else 1
)
dim_target = 2 if "2D" in selected_mode else 3
if dim_target != st.session_state.dim:
    update_dimension(dim_target)
    trigger_rerun()

# Speed Limit Control
st.session_state.weights['speed_limit'] = st.sidebar.slider(
    "Max Drone Speed", 
    0.5, 4.0, 
    st.session_state.weights.get('speed_limit', 2.0), 
    0.1
)

st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

# Mission settings
st.sidebar.markdown("<h3 style='font-size: 14px; margin-bottom: 8px;'>Mission Settings</h3>", unsafe_allow_html=True)

preset_commands = {
    "Custom Command (Type below)": "",
    "Northern Sector Inspection (12 Drones)": "Deploy 12 drones to scan northern sector and avoid the red zone",
    "Southern Sector Low-Speed Patrol (8 Drones)": "Send 8 drones to patrol southern sector at low speed 1.1",
    "Eastern Sector High-Speed 3D Scan (22 Drones)": "Eastern sector high speed scan with 22 drones avoiding the blue zone in 3D"
}

selected_preset = st.sidebar.selectbox(
    "Quick Presets", 
    list(preset_commands.keys()),
    help="Select a preset to load a command template, or write custom instructions below."
)

default_text = preset_commands[selected_preset]
if selected_preset == "Custom Command (Type below)":
    if 'last_nlp_parsed' in st.session_state and st.session_state.last_nlp_parsed:
        default_text = st.session_state.last_nlp_parsed.get("command", "Deploy 15 drones to scan northern sector and avoid the red zone")
    else:
        default_text = "Deploy 15 drones to scan northern sector and avoid the red zone"

# API Credentials & Status
import os
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    groq_api_key = st.sidebar.text_input(
        "Groq API Key (Llama-3)",
        type="password",
        help="Enter Groq API Key to enable semantic RAG instructions."
    )

if groq_api_key:
    st.sidebar.markdown("<div style='color: #10b981; font-size: 11px; font-weight: 500; font-family: \"JetBrains Mono\", monospace;'>● API CONNECTED</div>", unsafe_allow_html=True)
else:
    st.sidebar.markdown("<div style='color: #94a3b8; font-size: 11px; font-weight: 500; font-family: \"JetBrains Mono\", monospace;'>▲ OFFLINE (LOCAL RULES ACTIVE)</div>", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

# Collapsible force settings
with st.sidebar.expander("🛠️ Advanced Force Tuning", expanded=False):
    st.markdown("<h4 style='font-size: 12px; margin-bottom: 6px;'>Flocking Weights</h4>", unsafe_allow_html=True)
    st.session_state.weights['separation'] = st.slider("Separation (w_sep)", 0.0, 0.8, st.session_state.weights.get('separation', 0.15), 0.01)
    st.session_state.weights['alignment'] = st.slider("Alignment (w_align)", 0.0, 0.5, st.session_state.weights.get('alignment', 0.05), 0.01)
    st.session_state.weights['cohesion'] = st.slider("Cohesion (w_coh)", 0.0, 0.2, st.session_state.weights.get('cohesion', 0.02), 0.005)
    st.session_state.weights['goal'] = st.slider("Goal attraction (w_goal)", 0.0, 0.5, st.session_state.weights.get('goal', 0.08), 0.01)
    st.session_state.weights['obstacle'] = st.slider("Obstacle repulsion (w_obs)", 0.0, 2.0, st.session_state.weights.get('obstacle', 0.4), 0.05)
    
    st.markdown("<h4 style='font-size: 12px; margin-top: 10px; margin-bottom: 6px;'>Interaction Distances</h4>", unsafe_allow_html=True)
    st.session_state.weights['sep_dist'] = st.slider("Separation Distance", 2.0, 15.0, st.session_state.weights.get('sep_dist', 8.0), 0.5)
    st.session_state.weights['neigh_dist'] = st.slider("Neighbor Radius", 5.0, 40.0, st.session_state.weights.get('neigh_dist', 20.0), 1.0)
    st.session_state.weights['obs_dist'] = st.slider("Obstacle Alert Radius", 4.0, 25.0, st.session_state.weights.get('obs_dist', 12.0), 0.5)

st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

if st.sidebar.button("🔄 Reset Fleet Parameters", use_container_width=True):
    st.session_state.swarm.reset(dim=st.session_state.dim)
    st.session_state.running = False
    trigger_rerun()


# ----------------- MAIN LAYOUT -----------------

# 1. App Header Block (Dynamic Status)
status_html = ""
if st.session_state.running:
    fps_text = f"{st.session_state.fps:.1f} FPS"
    status_html = f"""
    <div class="status-indicator-active">
        <span class="status-dot-active"></span>
        <span class="status-text status-text-active">SIMULATION RUNNING ({fps_text})</span>
    </div>
    """
else:
    status_html = """
    <div class="status-indicator-paused">
        <span class="status-dot-paused"></span>
        <span class="status-text status-text-paused">SIMULATION PAUSED</span>
    </div>
    """

st.markdown(f"""
<div class="app-header">
    <div class="header-left">
        <h1 class="header-title">Autonomous Multi-Drone Swarm Navigation</h1>
        <p class="header-subtitle">Real-Time Decentralized Swarm Flight Operations & Cognitive Path Planning</p>
    </div>
    <div class="header-right">
        {status_html}
    </div>
</div>
""", unsafe_allow_html=True)

# Retrieve telemetry data
cohesion = st.session_state.swarm.get_cohesion_index()
avg_path = st.session_state.swarm.get_average_path_length()
avoidance = st.session_state.swarm.avoidance_events
collision_rate = st.session_state.swarm.get_collision_rate()
time_to_target = st.session_state.swarm.time_to_target

# 2. Compact metrics section (6 columns horizontally)
col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Active Drones</div>
        <div class="metric-value">{len(st.session_state.swarm.drones)}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    t_val = "REACHED" if time_to_target is not None else "NAVIGATING"
    t_color = "#10b981" if time_to_target is not None else "#38bdf8"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Target Status</div>
        <div class="metric-value" style="color: {t_color};">{t_val}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Swarm Cohesion</div>
        <div class="metric-value">{cohesion:.2f}<span style="font-size: 11px; color: #94a3b8; font-weight: normal;"> m</span></div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg Path Length</div>
        <div class="metric-value">{avg_path:.1f}<span style="font-size: 11px; color: #94a3b8; font-weight: normal;"> m</span></div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avoidance Steers</div>
        <div class="metric-value" style="color: #f59e0b;">{avoidance}</div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    collision_percent = collision_rate * 100
    collision_color = "#ef4444" if collision_percent > 0 else "#ffffff"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Collision Rate</div>
        <div class="metric-value" style="color: {collision_color};">{collision_percent:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# ----------------- LIVE UPDATE LOOP -----------------
# Render function
def draw_plots():
    fig = Figure(figsize=(8, 4.8))
    dim = st.session_state.dim
    positions = st.session_state.swarm.get_positions()
    velocities = st.session_state.swarm.get_velocities()
    target = st.session_state.target
    obstacles = st.session_state.obstacles
    
    if dim == 3:
        ax = fig.add_subplot(projection='3d')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_zlim(0, 80)
        
        # Color palettes
        colors = []
        for d in st.session_state.swarm.drones:
            if d.collided:
                colors.append('#ef4444')
            elif d.in_avoidance:
                colors.append('#f59e0b')
            else:
                colors.append('#38bdf8')
                
        # Draw target
        ax.scatter([target[0]], [target[1]], [target[2]], color='#ef4444', marker='o', s=80, alpha=0.2, depthshade=False, zorder=5)
        ax.scatter([target[0]], [target[1]], [target[2]], color='#ffffff', edgecolors='#38bdf8', linewidths=1.5, marker='*', s=120, label='Target Spot', depthshade=False, zorder=6)
        
        # Draw obstacles
        for obstacle in obstacles:
            obs_color = "#ef4444" if "red" in obstacle.label.lower() else "#2563eb" if "blue" in obstacle.label.lower() else "#475569"
            obstacle.draw_3d(ax, color=obs_color, alpha=0.08)
            
        # Draw drone trails (last 20 positions)
        for d in st.session_state.swarm.drones:
            if hasattr(d, 'trail') and len(d.trail) > 1:
                trail_arr = np.array(d.trail)
                tr_color = '#ef4444' if d.collided else '#f59e0b' if d.in_avoidance else '#38bdf8'
                ax.plot(trail_arr[:, 0], trail_arr[:, 1], trail_arr[:, 2], color=tr_color, alpha=0.12, linewidth=1.0, zorder=2)
                
        # Draw drone positions
        ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], c=colors, marker='^', s=55, edgecolors='#ffffff', linewidths=0.5, zorder=4, depthshade=False)
        
        # Heading vectors
        norms = np.linalg.norm(velocities, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_vel = velocities / norms * 3.0
        ax.quiver(positions[:, 0], positions[:, 1], positions[:, 2], 
                  norm_vel[:, 0], norm_vel[:, 1], norm_vel[:, 2], 
                  color='#10b981', alpha=0.5, linewidths=1.0, arrow_length_ratio=0.15)
                  
        # Draw guide path from swarm center of mass to target
        center = st.session_state.swarm.get_center_of_mass()
        ax.plot([center[0], target[0]], [center[1], target[1]], [center[2], target[2]], color='#10b981', linestyle='--', alpha=0.3, label='Target Vector')
        
        ax.set_xlabel('X Coordinate', color='#94a3b8', fontsize=8)
        ax.set_ylabel('Y Coordinate', color='#94a3b8', fontsize=8)
        ax.set_zlabel('Altitude', color='#94a3b8', fontsize=8)
        ax.tick_params(colors='#64748b', labelsize=7)
        ax.grid(True, color='#1e2638', alpha=0.3)
        
        # Style 3D panes and grid lines to match dark theme (#0f131a)
        ax.xaxis.set_pane_color((0.059, 0.075, 0.102, 1.0))
        ax.yaxis.set_pane_color((0.059, 0.075, 0.102, 1.0))
        ax.zaxis.set_pane_color((0.059, 0.075, 0.102, 1.0))
        ax.xaxis._axinfo["grid"]['color'] = '#1e2638'
        ax.yaxis._axinfo["grid"]['color'] = '#1e2638'
        ax.zaxis._axinfo["grid"]['color'] = '#1e2638'
        
        # Deduplicate legend items to avoid clutter
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            ax.legend(by_label.values(), by_label.keys(), facecolor='#080c14', edgecolor='#1e2638', labelcolor='#ffffff', framealpha=0.9, prop={'size': 7})
        
    else:
        ax = fig.add_subplot()
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        
        colors = []
        for d in st.session_state.swarm.drones:
            if d.collided:
                colors.append('#ef4444')
            elif d.in_avoidance:
                colors.append('#f59e0b')
            else:
                colors.append('#38bdf8')
                
        # Draw obstacles
        for obstacle in obstacles:
            obs_color = "#ef4444" if "red" in obstacle.label.lower() else "#2563eb" if "blue" in obstacle.label.lower() else "#475569"
            obstacle.draw_2d(ax, color=obs_color, alpha=0.07)
            
        # Draw target
        ax.scatter([target[0]], [target[1]], color='#ef4444', marker='o', s=90, alpha=0.15, zorder=5)
        ax.scatter([target[0]], [target[1]], color='#ffffff', edgecolors='#38bdf8', linewidths=1.5, marker='*', s=110, label='Target Spot', zorder=6)
        
        # Draw swarm center and line
        center = st.session_state.swarm.get_center_of_mass()
        ax.plot([center[0], target[0]], [center[1], target[1]], color='#10b981', linestyle='--', alpha=0.3, label='Target Vector')
        
        # Draw drone trails
        for d in st.session_state.swarm.drones:
            if hasattr(d, 'trail') and len(d.trail) > 1:
                trail_arr = np.array(d.trail)
                tr_color = '#ef4444' if d.collided else '#f59e0b' if d.in_avoidance else '#38bdf8'
                ax.plot(trail_arr[:, 0], trail_arr[:, 1], color=tr_color, alpha=0.12, linewidth=1.2, zorder=2)
                
        # Draw drone positions as oriented triangles instead of circles
        norms = np.linalg.norm(velocities, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_vel = velocities / norms
        
        # Plot triangle marker for direction
        ax.scatter(positions[:, 0], positions[:, 1], c=colors, marker='o', s=65, edgecolors='#ffffff', linewidths=0.5, zorder=4)
        
        # Heading vectors
        ax.quiver(positions[:, 0], positions[:, 1], norm_vel[:, 0]*3.0, norm_vel[:, 1]*3.0, 
                  angles='xy', scale_units='xy', scale=1.0, color='#10b981', alpha=0.5, width=0.004, zorder=3)
        
        ax.set_xlabel('X Coordinate', color='#94a3b8', fontsize=8)
        ax.set_ylabel('Y Coordinate', color='#94a3b8', fontsize=8)
        ax.tick_params(colors='#64748b', labelsize=7)
        ax.grid(True, color='#1e2638', linestyle=':', alpha=0.6)
        ax.set_aspect('equal')
        
        # Apply spines color and weight for 2D plot only
        for spine in ax.spines.values():
            spine.set_color('#1e2638')
            spine.set_linewidth(1.0)
            
        # Deduplicate legend items
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            ax.legend(by_label.values(), by_label.keys(), facecolor='#080c14', edgecolor='#1e2638', labelcolor='#ffffff', framealpha=0.9, prop={'size': 7})
        
    fig.patch.set_facecolor('#0f131a')
    ax.set_facecolor('#0f131a')
    
    ax.set_title(f"TACTICAL VIEW - {dim}D SPACE", fontsize=10, color='#ffffff', fontweight='bold', pad=12, loc='left')
    fig.tight_layout()
    return fig


# 3. Large Central Area dedicated to live swarm simulation
st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
viz_placeholder = st.empty()

# Draw default page status
fig = draw_plots()
viz_placeholder.pyplot(fig, use_container_width=True)

# Simulation controls bar directly under the visualization
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
col_c1, col_c2, col_c3, col_c4, col_c_spacer = st.columns([1, 1, 1, 1, 4])
with col_c1:
    if st.button("▶ Play Feed", key="play_btn", type="primary", use_container_width=True):
        st.session_state.running = True
        trigger_rerun()
with col_c2:
    if st.button("⏸ Pause Feed", key="pause_btn", use_container_width=True):
        st.session_state.running = False
        trigger_rerun()
with col_c3:
    if st.button("➡️ Step Step", key="step_btn", use_container_width=True):
        st.session_state.swarm.update(
            st.session_state.obstacles,
            target=st.session_state.target,
            weights=st.session_state.weights
        )
        trigger_rerun()
with col_c4:
    if st.button("🔄 Reset Sim", key="reset_btn", use_container_width=True):
        st.session_state.swarm.reset()
        st.session_state.running = False
        trigger_rerun()

st.markdown("</div>", unsafe_allow_html=True) # End of visualization card

# 4. Natural Language Mission Input & Telemetry Details Row
col_bottom_left, col_bottom_right = st.columns([7, 5])

with col_bottom_left:
    st.markdown("<div class='custom-card' style='min-height: 290px;'>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0; font-size: 14px; color:#ffffff;'>Cognitive Command Console</h3>", unsafe_allow_html=True)
    
    command_input = st.text_input(
        "Mission Instructions (Natural Language)", 
        value=default_text if default_text else "Deploy 15 drones to scan northern sector and avoid the red zone",
        placeholder="e.g., Deploy 20 drones to inspect the northern sector while avoiding the red zone.",
        label_visibility="collapsed"
    )
    
    col_run_nlp, col_run_spacer = st.columns([3, 4])
    with col_run_nlp:
        if st.button("🚀 Transmit Flight Plan", type="primary", use_container_width=True):
            with st.spinner("Compiling cognitive parameters..."):
                res = st.session_state.rag_system.parse_command(command_input, groq_api_key=groq_api_key)
                st.session_state.last_nlp_parsed = res
                apply_nlp_command(res)
                
                # Log action
                st.session_state.rag_logs.append({
                    "timestamp": time.strftime("%H:%M:%S"),
                    "command": command_input,
                    "mode": res["mode"],
                    "explanation": res["parameters"]["explanation"]
                })
                st.success("Target and boundaries active. Fleet re-routing.")
                trigger_rerun()
                
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    
    # Active cognitive settings panel
    if 'last_nlp_parsed' in st.session_state and st.session_state.last_nlp_parsed:
        params = st.session_state.last_nlp_parsed["parameters"]
        explanation_text = params.get("explanation", "No active plan parsed.")
        target_coord = params.get("target", [])
        obs_names = [o.get("label", "Obstacle") for o in params.get("obstacles", [])]
        obs_str = ", ".join(obs_names) if obs_names else "None detected"
        speed = params.get("speed_limit", 2.0)
        
        st.markdown(f"""
        <div style="background-color: #131722; border: 1px solid #1e2638; padding: 12px; border-radius: 6px; font-size: 12px;">
            <div style="font-weight: 600; color: #38bdf8; margin-bottom: 6px; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 0.5px;">ACTIVE COGNITIVE GUIDES</div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 6px;">
                <div><strong style="color: #94a3b8;">Target Coordinates:</strong> <span style="font-family: monospace; color: #ffffff;">{target_coord}</span></div>
                <div><strong style="color: #94a3b8;">Speed Limit:</strong> <span style="font-family: monospace; color: #ffffff;">{speed} units</span></div>
            </div>
            <div style="margin-bottom: 6px;"><strong style="color: #94a3b8;">Avoidance Boundaries:</strong> <span style="color: #ffffff;">{obs_str}</span></div>
            <div style="border-top: 1px solid #1e2638; margin-top: 6px; padding-top: 6px; color: #e2e8f0; line-height: 1.4;">
                <strong style="color: #38bdf8;">Plan Explanation:</strong> {explanation_text}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background-color: #131722; border: 1px solid #1e2638; padding: 24px; border-radius: 6px; font-size: 12px; color: #94a3b8; text-align: center;">
            Console idle. No mission commands loaded. Write instructions or load a quick preset.
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True) # End of bottom left card

with col_bottom_right:
    st.markdown("<div class='custom-card' style='min-height: 290px;'>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0; font-size: 14px; color:#ffffff;'>Mission Log & Operations History</h3>", unsafe_allow_html=True)
    
    # Display logs in scrollbox
    if st.session_state.rag_logs:
        log_html = ""
        for log in reversed(st.session_state.rag_logs):
            log_html += f"""
            <div style="border-bottom: 1px solid #1e2638; padding: 6px 0; font-size: 11px; font-family: 'JetBrains Mono', monospace;">
                <span style="color: #64748b;">[{log['timestamp']}]</span> 
                <strong style="color: #38bdf8;">{log['mode']}:</strong> 
                <span style="color: #e2e8f0;">"{log['command']}"</span>
            </div>
            """
        st.markdown(f"""
        <div style="background-color: #080c14; border: 1px solid #1e2638; padding: 10px; border-radius: 6px; height: 200px; overflow-y: auto;">
            {log_html}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background-color: #080c14; border: 1px solid #1e2638; padding: 48px 16px; border-radius: 6px; font-size: 12px; color: #94a3b8; text-align: center; height: 200px; display: flex; align-items: center; justify-content: center;">
            No mission logs recorded for this session.
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True) # End of bottom right card


# ----------------- ANIMATION CLOCK TICK -----------------
# Run animation if play is active
if st.session_state.running:
    # Compute FPS
    now = time.time()
    elapsed = now - st.session_state.last_time
    st.session_state.last_time = now
    if elapsed > 0:
        current_fps = 1.0 / elapsed
        st.session_state.fps = 0.85 * st.session_state.fps + 0.15 * current_fps
        
    # Tick simulation one step
    st.session_state.swarm.update(
        st.session_state.obstacles,
        target=st.session_state.target,
        weights=st.session_state.weights
    )
    
    # Add a short delay to throttle FPS cleanly
    time.sleep(0.015)
    trigger_rerun()
else:
    st.session_state.fps = 0.0
    st.session_state.last_time = time.time()
