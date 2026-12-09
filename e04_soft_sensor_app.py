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
U_CLEAN_NOMINAL = 297.4  # W m-2 K-1, nominal clean Model B result
AREA_OUT = math.pi * DO_M * L_M * NT

# Constant heat capacities are explicit approximations for this simplified app.
# They are not substitutes for the temperature-dependent project correlations.
CP_CRUDE = 2300.0  # J kg-1 K-1, illustrative crude-oil value
CP_SS4 = 2500.0   # J kg-1 K-1, illustrative SS4 value


def build_3d_geometry(rf=0.0):

    fig = go.Figure()

    radius = 1.270 / 2
    length = L_M
    tube_radius = DO_M / 2

    # Transparent shell
    theta = np.linspace(0, 2*np.pi, 30)
    z = np.linspace(0, length, 12)
    TH, Z = np.meshgrid(theta, z)

    fig.add_trace(go.Surface(
        x=radius*np.cos(TH),
        y=radius*np.sin(TH),
        z=Z,
        opacity=0.12,
        colorscale=[[0, "lightblue"], [1, "lightblue"]],
        showscale=False,
        name="Shell"
    ))

    # Schematic triangular tube arrangement
    pitch = 1.25 * DO_M
    spacing = pitch * np.sqrt(3) / 2
    bundle_radius = radius * 0.85

    positions = []

    for row in range(-int(bundle_radius/spacing),
                     int(bundle_radius/spacing)+1):
        for col in range(-int(bundle_radius/pitch),
                         int(bundle_radius/pitch)+1):

            x = col*pitch + (row % 2)*pitch/2
            y = row*spacing

            if x*x + y*y <= bundle_radius**2:
                positions.append((x, y))

    positions.sort(key=lambda v: v[0]**2 + v[1]**2)
    positions = positions[:NT]

    # All tube centre-lines in a single trace
    tx, ty, tz = [], [], []

    for x, y in positions:
        tx.extend([x, x, None])
        ty.extend([y, y, None])
        tz.extend([0, length, None])

    fig.add_trace(go.Scatter3d(
        x=tx,
        y=ty,
        z=tz,
        mode="lines",
        line=dict(color="darkorange", width=3),
        name="Tube bundle"
    ))

    # Simplified segmental baffles
    grid = np.linspace(-radius, radius, 30)
    BX, BY = np.meshgrid(grid, grid)
    inside = BX**2 + BY**2 <= radius**2

    for i in range(9):
        zb = (i+1)*length/10

        if i % 2 == 0:
            mask = inside & (BY <= 0.30*radius)
        else:
            mask = inside & (BY >= -0.30*radius)

        BZ = np.where(mask, zb, np.nan)

        fig.add_trace(go.Surface(
            x=BX,
            y=BY,
            z=BZ,
            opacity=0.3,
            colorscale=[[0, "gray"], [1, "gray"]],
            showscale=False,
            name="Baffles" if i == 0 else None,
            showlegend=(i == 0)
        ))

    fig.update_layout(
        title=f"E04 Heat Exchanger — Fouling Resistance: {rf:.6f} m²K/W",
        height=650,
        margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(
            xaxis_title="Width (m)",
            yaxis_title="Height (m)",
            zaxis_title="Length (m)",
            aspectmode="data"
        )
    )

    return fig

# ---------------------------- Calculation functions -------------------------
def countercurrent_effectiveness(ntu: float, cr: float) -> float:
    """Counter-current exchanger effectiveness, including Cr ~= 1 limit."""
    ntu = max(float(ntu), 0.0)
    cr = min(max(float(cr), 0.0), 1.0)
    if ntu == 0:
        return 0.0
    if abs(1.0 - cr) < 1e-8:
        return ntu / (1.0 + ntu)
    e = math.exp(-ntu * (1.0 - cr))
    return (1.0 - e) / (1.0 - cr * e)


def simulate_exchanger(
    crude_flow: float,
    ss4_flow: float,
    crude_in_c: float,
    ss4_in_c: float,
    fouling_resistance: float,
) -> dict:
    """Simplified counter-current effectiveness-NTU digital-twin calculation."""
    values = [crude_flow, ss4_flow, crude_in_c, ss4_in_c, fouling_resistance]
    if not all(np.isfinite(v) for v in values):
        raise ValueError("All inputs must be finite numbers.")
    if crude_flow <= 0 or ss4_flow <= 0:
        raise ValueError("Both mass flow rates must be greater than zero.")
    if crude_in_c <= ss4_in_c:
        raise ValueError(
            "For this hot-crude/cold-SS4 configuration, crude inlet temperature "
            "must be higher than SS4 inlet temperature."
        )
    if fouling_resistance < 0:
        raise ValueError("Fouling resistance cannot be negative.")

    c_hot = crude_flow * CP_CRUDE
    c_cold = ss4_flow * CP_SS4
    c_min = min(c_hot, c_cold)
    c_max = max(c_hot, c_cold)
    cr = c_min / c_max

    u_dirty = 1.0 / (1.0 / U_CLEAN_NOMINAL + fouling_resistance)
    ua = u_dirty * AREA_OUT
    ntu = ua / c_min
    eps = countercurrent_effectiveness(ntu, cr)

    q_max = c_min * (crude_in_c - ss4_in_c)
    duty_w = eps * q_max
    crude_out_c = crude_in_c - duty_w / c_hot
    ss4_out_c = ss4_in_c + duty_w / c_cold

    return {
        "crude_out_c": crude_out_c,
        "ss4_out_c": ss4_out_c,
        "duty_mw": duty_w / 1e6,
        "u_w_m2k": u_dirty,
        "u_clean_w_m2k": U_CLEAN_NOMINAL,
        "area_m2": AREA_OUT,
        "ntu": ntu,
        "effectiveness": eps,
        "crude_heat_capacity_rate_kw_k": c_hot / 1000,
        "ss4_heat_capacity_rate_kw_k": c_cold / 1000,
    }


def lmtd_countercurrent(hot_in, hot_out, cold_in, cold_out):
    """Counter-current LMTD in K; returns None if terminal differences invalid."""
    dt1 = hot_in - cold_out
    dt2 = hot_out - cold_in
    if dt1 <= 0 or dt2 <= 0:
        return None
    if abs(dt1 - dt2) < 1e-10:
        return 0.5 * (dt1 + dt2)
    ratio = dt1 / dt2
    if ratio <= 0:
        return None
    return (dt1 - dt2) / math.log(ratio)


def estimate_fouling_from_measurements(
    crude_flow,
    ss4_flow,
    crude_in_c,
    ss4_in_c,
    crude_out_c,
    ss4_out_c,
    clean_crude_out_c,
    clean_ss4_out_c,
):
    """Estimate extra resistance using measured duty and counter-current LMTD."""
    q_hot = crude_flow * CP_CRUDE * (crude_in_c - crude_out_c)
    q_cold = ss4_flow * CP_SS4 * (ss4_out_c - ss4_in_c)
    q_mean = 0.5 * (q_hot + q_cold)
    q_balance_error = (
        abs(q_hot - q_cold) / max(abs(q_mean), 1.0) * 100.0
    )

    lmtd_dirty = lmtd_countercurrent(
        crude_in_c, crude_out_c, ss4_in_c, ss4_out_c
    )
    lmtd_clean = lmtd_countercurrent(
        crude_in_c, clean_crude_out_c, ss4_in_c, clean_ss4_out_c
    )
    if lmtd_dirty is None or lmtd_clean is None:
        raise ValueError(
            "The terminal temperature differences are not physically valid. "
            "Check inlet and outlet temperatures."
        )

    u_dirty = q_mean / (AREA_OUT * lmtd_dirty)
    q_clean_hot = crude_flow * CP_CRUDE * (crude_in_c - clean_crude_out_c)
    q_clean_cold = ss4_flow * CP_SS4 * (clean_ss4_out_c - ss4_in_c)
    q_clean = 0.5 * (q_clean_hot + q_clean_cold)
    u_clean_from_baseline = q_clean / (AREA_OUT * lmtd_clean)

    # Use the clean baseline U calculated from the model, rather than assuming
    # the measured condition is perfectly equal to the nominal U.
    if u_dirty <= 0 or u_clean_from_baseline <= 0:
        raise ValueError("Calculated heat-transfer coefficient is non-positive.")
    rf_est = (1.0 / u_dirty) - (1.0 / u_clean_from_baseline)

    return {
        "q_hot_mw": q_hot / 1e6,
        "q_cold_mw": q_cold / 1e6,
        "q_mean_mw": q_mean / 1e6,
        "balance_error_pct": q_balance_error,
        "lmtd_dirty_k": lmtd_dirty,
        "lmtd_clean_k": lmtd_clean,
        "u_dirty": u_dirty,
        "u_clean": u_clean_from_baseline,
        "rf_est": rf_est,
    }


# ---------------------------- Soft-sensor training ---------------------------
@st.cache_resource(show_spinner="Preparing the synthetic clean-baseline models...")
def train_clean_baseline_models():
    """Train two XGBoost clean-outlet models on synthetic model-generated cases."""
    from xgboost import XGBRegressor

    rows = []
    # Grid deliberately kept around nominal operating conditions.
    for mf_crude in np.linspace(40.5, 49.5, 5):
        for mf_ss4 in np.linspace(20.25, 24.75, 5):
            for t_crude in np.linspace(150.0, 170.0, 5):
                for t_ss4 in np.linspace(310.0, 330.0, 5):
                    # This project's hot/cold naming: SS4 is the hotter stream
                    # in the supplied nominal case (593.15 K vs 433.15 K).
                    # The estimator below treats SS4 as the hot stream.
                    result = simulate_exchanger(
                        crude_flow=mf_ss4,
                        ss4_flow=mf_crude,
                        crude_in_c=t_ss4,
                        ss4_in_c=t_crude,
                        fouling_resistance=0.0,
                    )
                    rows.append(
                        [
                            mf_crude, mf_ss4, t_crude, t_ss4,
                            result["ss4_out_c"], result["crude_out_c"],
                        ]
                    )
    data = np.asarray(rows, dtype=float)
    x = data[:, :4]
    y_crude = data[:, 4]
    y_ss4 = data[:, 5]

    model_crude = XGBRegressor(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )
    model_ss4 = XGBRegressor(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )
    model_crude.fit(x, y_crude)
    model_ss4.fit(x, y_ss4)
    return model_crude, model_ss4


# -------------------------------- User interface -----------------------------
st.title("E04 Heat Exchanger Digital Twin")
st.caption(
    "Department of Chemical Engineering | Prediction and fouling-monitoring prototype"
)
st.info(
    "This is a simulation prototype. The soft-sensor baseline is trained on "
    "synthetic model-generated cases, not live plant historian data."
)

mode = st.sidebar.radio(
    "Select operating mode",
    ["Prediction mode", "Soft-sensor mode"],
    index=0,
)

st.sidebar.header("Operating conditions")
crude_flow = st.sidebar.number_input(
    "Crude mass flow rate (kg/s)", min_value=1.0, max_value=100.0,
    value=45.0, step=0.5
)
ss4_flow = st.sidebar.number_input(
    "SS4 mass flow rate (kg/s)", min_value=1.0, max_value=100.0,
    value=22.5, step=0.5
)
crude_in_c = st.sidebar.number_input(
    "Crude inlet temperature (°C)", min_value=20.0, max_value=450.0,
    value=160.0, step=1.0
)
ss4_in_c = st.sidebar.number_input(
    "SS4 inlet temperature (°C)", min_value=20.0, max_value=450.0,
    value=320.0, step=1.0
)

# The original project nomenclature has crude as the lower-temperature stream
# and SS4 as the higher-temperature stream at the nominal point. The calculation
# core is called with SS4 as hot and crude as cold to preserve that arrangement.
if mode == "Prediction mode":
    st.subheader("Prediction mode")
    st.write(
        "Enter inlet conditions and fouling resistance. The digital twin "
        "calculates both outlet temperatures; no measured outlet temperatures "
        "are required."
    )
    rf_input = st.sidebar.number_input(
        "Fouling resistance (m² K/W)",
        min_value=0.0,
        max_value=0.01,
        value=0.0002,
        step=0.00005,
        format="%.6f",
    )
    try:
        result = simulate_exchanger(
            crude_flow=ss4_flow,
            ss4_flow=crude_flow,
            crude_in_c=ss4_in_c,
            ss4_in_c=crude_in_c,
            fouling_resistance=rf_input,
        )
        # Map the internal hot stream (SS4) and cold stream (crude) back to labels.
       st.subheader("3D Heat Exchanger Visualization")

fig_3d = build_3d_geometry(rf_input)

st.plotly_chart(
    fig_3d,
    use_container_width=True,
    config={"scrollZoom": True}
) 
       col1, col2, col3 = st.columns(3)
        col1.metric("Predicted crude outlet", f'{result["ss4_out_c"]:.2f} °C')
        col2.metric("Predicted SS4 outlet", f'{result["crude_out_c"]:.2f} °C')
        col3.metric("Heat duty", f'{result["duty_mw"]:.3f} MW')

        st.subheader("Heat-exchanger performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("Overall U", f'{result["u_w_m2k"]:.1f} W/m² K')
        m2.metric("Effectiveness", f'{result["effectiveness"]:.3f}')
        m3.metric("Heat-transfer area", f'{result["area_m2"]:.1f} m²')

        chart_df = pd.DataFrame(
            {
                "Stream": ["Crude", "SS4"],
                "Inlet temperature (°C)": [crude_in_c, ss4_in_c],
                "Outlet temperature (°C)": [
                    result["ss4_out_c"], result["crude_out_c"]
                ],
            }
        )
        st.dataframe(chart_df, use_container_width=True, hide_index=True)
        st.caption(
            "Calculation basis: counter-current effectiveness-NTU model, "
            "nominal clean U = 297.4 W/m² K, and lumped fouling resistance."
        )
    except Exception as exc:
        st.error(str(exc))

else:
    st.subheader("Soft-sensor mode")
    st.write(
        "Enter measured outlet temperatures from the exchanger. The soft sensor "
        "compares them with its synthetic clean-baseline predictions."
    )
    st.sidebar.header("Measured outlet temperatures")
    crude_out_meas = st.sidebar.number_input(
        "Measured crude outlet temperature (°C)",
        min_value=0.0, max_value=450.0, value=220.45, step=0.5
    )
    ss4_out_meas = st.sidebar.number_input(
        "Measured SS4 outlet temperature (°C)",
        min_value=0.0, max_value=450.0, value=211.97, step=0.5
    )

    try:
        model_crude, model_ss4 = train_clean_baseline_models()
        x_input = np.array(
            [[crude_flow, ss4_flow, crude_in_c, ss4_in_c]], dtype=float
        )
        # Training features/labels follow the displayed crude and SS4 labels.
        # The clean-baseline model is built from the same simplified model core.
        clean_crude_pred = float(model_crude.predict(x_input)[0])
        clean_ss4_pred = float(model_ss4.predict(x_input)[0])

        # For the resistance calculation, SS4 is treated as the hot stream.
        est = estimate_fouling_from_measurements(
            crude_flow=ss4_flow,
            ss4_flow=crude_flow,
            crude_in_c=ss4_in_c,
            ss4_in_c=crude_in_c,
            crude_out_c=ss4_out_meas,
            ss4_out_c=crude_out_meas,
            clean_crude_out_c=clean_ss4_pred,
            clean_ss4_out_c=clean_crude_pred,
        )

        c1, c2 = st.columns(2)
        c1.metric("Clean-baseline crude outlet", f"{clean_crude_pred:.2f} °C")
        c2.metric("Clean-baseline SS4 outlet", f"{clean_ss4_pred:.2f} °C")

        st.subheader("Fouling estimate")
        a, b, c = st.columns(3)
        a.metric("Estimated fouling resistance", f'{est["rf_est"]:.6f} m² K/W')
        b.metric("Estimated dirty U", f'{est["u_dirty"]:.1f} W/m² K')
        c.metric("Clean-baseline U", f'{est["u_clean"]:.1f} W/m² K')

        d, e, f = st.columns(3)
        d.metric("Energy-balance mismatch", f'{est["balance_error_pct"]:.2f}%')
        e.metric("Hot-side duty", f'{est["q_hot_mw"]:.3f} MW')
        f.metric("Cold-side duty", f'{est["q_cold_mw"]:.3f} MW')

        if est["balance_error_pct"] > 5:
            st.warning(
                "Energy-balance mismatch exceeds 5%. Check instrument readings "
                "and steady-state conditions before interpreting the fouling estimate."
            )
        if est["rf_est"] < 0:
            st.warning(
                "The estimated resistance is negative. This can occur from "
                "measurement noise, model mismatch, or operation outside the "
                "baseline range; do not interpret it as physical negative fouling."
            )
        else:
            st.success("The estimated additional thermal resistance is non-negative.")

        lower = np.array([40.5, 20.25, 150.0, 310.0])
        upper = np.array([49.5, 24.75, 170.0, 330.0])
        if np.any(x_input[0] < lower) or np.any(x_input[0] > upper):
            st.warning(
                "At least one operating input is outside the synthetic training "
                "range. Clean-baseline predictions may be unreliable."
            )

        result_table = pd.DataFrame(
            {
                "Quantity": [
                    "Clean crude outlet prediction (°C)",
                    "Clean SS4 outlet prediction (°C)",
                    "Measured crude outlet (°C)",
                    "Measured SS4 outlet (°C)",
                    "Estimated fouling resistance (m² K/W)",
                    "Dirty overall U (W/m² K)",
                    "Clean baseline U (W/m² K)",
                    "Energy balance mismatch (%)",
                ],
                "Value": [
                    clean_crude_pred, clean_ss4_pred, crude_out_meas,
                    ss4_out_meas, est["rf_est"], est["u_dirty"],
                    est["u_clean"], est["balance_error_pct"],
                ],
            }
        )
        st.download_button(
            "Download soft-sensor results (CSV)",
            data=result_table.to_csv(index=False).encode("utf-8"),
            file_name="e04_soft_sensor_results.csv",
            mime="text/csv",
        )
        st.dataframe(result_table, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Soft-sensor calculation could not be completed: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())

st.divider()
st.caption(
    "Model limitation: this stable replacement uses a simplified constant-Cp "
    "effectiveness-NTU calculation to keep the interface self-contained and "
    "reliable. It is a prototype, not a validated plant digital twin. The "
    "detailed Model B correlations and original research-paper property "
    "relations should be restored before reporting engineering predictions."
)
