"""
E04 Heat Exchanger Digital Twin + Fouling Soft Sensor
Stable, self-contained Streamlit application.

Modes:
1) Prediction: calculate outlet temperatures from inlet conditions and a
   user-selected fouling resistance using a counter-current effectiveness-NTU
   model.
2) Soft sensor: predict the clean baseline outlet temperatures with two
   XGBoost regressors trained on clearly labelled synthetic clean cases, then
   estimate the additional fouling resistance from measured outlet temperatures.

IMPORTANT:
This is a simplified, self-contained application model. It uses the nominal
E04 overall clean U and geometry values documented for this project. It does
not reproduce every detailed shell-side/tube-side correlation in the original
Colab Model B notebook. Replace/extend the calculation core with the validated
Model B hx_static() function when that complete function is available.
"""

import math
import traceback

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ---------------------------- Page configuration ----------------------------
st.set_page_config(
    page_title="E04 Heat Exchanger Digital Twin",
    page_icon="♨️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------- Nominal E04 data -------------------------------
# Project nominal geometry and clean overall heat-transfer coefficient.
DO_M = 0.02540
L_M = 6.09
NT = 888
DS_M = 1.270  # Shell diameter used for this schematic 3D representation (m).
U_CLEAN_NOMINAL = 297.4  # W m-2 K-1, nominal clean Model B result
AREA_OUT = math.pi * DO_M * L_M * NT

# Constant heat capacities are explicit approximations for this simplified app.
# They are not substitutes for the temperature-dependent project correlations.
CP_CRUDE = 2300.0  # J kg-1 K-1, illustrative crude-oil value
CP_SS4 = 2500.0   # J kg-1 K-1, illustrative SS4 value


# ---------------------------- 3D visualization -------------------------------
def build_3d_geometry(rf=0.0):
    """
    Build a schematic 3D view of the E04 shell-and-tube exchanger.

    This is a visualization only. It does not change or feed into the
    heat-transfer or fouling calculations. The tube layout and baffles are
    schematic, not a fabrication drawing or verified tube-sheet layout.
    Fouling resistance is shown in the title only; deposit thickness is not
    calculated by this simplified app.
    """
    shell_radius = DS_M / 2.0
    tube_radius = DO_M / 2.0
    pitch = 1.25 * DO_M

    fig = go.Figure()

    # Transparent cylindrical shell: a surface of constant radius.
    theta = np.linspace(0.0, 2.0 * np.pi, 48)
    x_shell = np.linspace(0.0, L_M, 30)
    theta_grid, x_grid = np.meshgrid(theta, x_shell)
    y_shell = shell_radius * np.cos(theta_grid)
    z_shell = shell_radius * np.sin(theta_grid)

    fig.add_trace(
        go.Surface(
            x=x_grid,
            y=y_shell,
            z=z_shell,
            opacity=0.12,
            showscale=False,
            colorscale=[[0, "#8FA3B8"], [1, "#8FA3B8"]],
            name="Shell",
            hoverinfo="skip",
            lighting=dict(ambient=0.8, diffuse=0.3, specular=0.1),
        )
    )

    # Generate a triangular-pitch bundle of tube centerlines.
    # The bundle is clipped to a conservative fraction of the shell radius.
    bundle_limit = 0.82 * shell_radius
    tube_y = []
    tube_z = []
