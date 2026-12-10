"""
E04 Heat Exchanger Digital Twin — Prediction, Soft Sensor and 3D Model
The calculation core is retained from the previous app. The interface is separated
into three dashboards. The XGBoost clean baseline is trained on synthetic model
outputs, not live plant data.
"""
import math
import traceback
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="E04 Heat Exchanger Digital Twin",
    page_icon="♨️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------- Nominal project data ----------------------------
DO_M = 0.02540
L_M = 6.09
NT = 888
DS_M = 1.270
U_CLEAN_NOMINAL = 297.4
AREA_OUT = math.pi * DO_M * L_M * NT
CP_CRUDE = 2300.0
CP_SS4 = 2500.0

# ------------------------------ 3D geometry ----------------------------------
def build_3d_geometry(rf=0.0):
    """Schematic exchanger geometry; not a fabrication drawing or fouling mesh."""
    shell_radius = DS_M / 2.0
    pitch = 1.25 * DO_M
    fig = go.Figure()

    theta = np.linspace(0.0, 2.0 * np.pi, 48)
    x_shell = np.linspace(0.0, L_M, 30)
    theta_grid, x_grid = np.meshgrid(theta, x_shell)
    fig.add_trace(go.Surface(
        x=x_grid, y=shell_radius*np.cos(theta_grid),
        z=shell_radius*np.sin(theta_grid), opacity=0.12,
        showscale=False, colorscale=[[0, "#8FA3B8"], [1, "#8FA3B8"]],
        name="Shell", hoverinfo="skip",
    ))

    bundle_limit = 0.82 * shell_radius
    tube_y, tube_z = [], []
    row_spacing = pitch * math.sqrt(3.0) / 2.0
    max_rows = int(bundle_limit / row_spacing) + 2
    for row in range(-max_rows, max_rows + 1):
        z = row * row_spacing
        offset = 0.5 * pitch if row % 2 else 0.0
        max_cols = int(bundle_limit / pitch) + 2
        for col in range(-max_cols, max_cols + 1):
            y = col * pitch + offset
            if y*y + z*z <= bundle_limit*bundle_limit:
                tube_y.append(y)
                tube_z.append(z)
    tube_y, tube_z = tube_y[:NT], tube_z[:NT]

    xs, ys, zs = [], [], []
    for y, z in zip(tube_y, tube_z):
        xs.extend([0.0, L_M, None])
        ys.extend([y, y, None])
        zs.extend([z, z, None])
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines",
        line=dict(color="#D97706", width=2),
        name="Schematic tube bundle", hoverinfo="skip",
    ))

    baffle_count = 9
    baffle_x = np.linspace(L_M/(baffle_count+1),
                           L_M*baffle_count/(baffle_count+1), baffle_count)
    angle = np.linspace(0.0, 2.0*np.pi, 48)
    radial = np.linspace(0.0, shell_radius*0.96, 18)
    ag, rg = np.meshgrid(angle, radial)
    yb, zb = rg*np.cos(ag), rg*np.sin(ag)
    for i, xpos in enumerate(baffle_x):
        side = 1 if i % 2 == 0 else -1
        mask = (np.abs(zb) > shell_radius*0.28) | (side*yb < -shell_radius*0.15)
        fig.add_trace(go.Surface(
            x=np.full_like(yb, xpos), y=yb, z=np.where(mask, zb, np.nan),
            opacity=0.20, showscale=False,
            colorscale=[[0, "#64748B"], [1, "#64748B"]],
            name="Schematic baffles" if i == 0 else None,
            showlegend=(i == 0), hoverinfo="skip",
        ))
    fig.update_layout(
        title=f"Schematic E04 exchanger | reference Rf = {rf:.6f} m² K/W",
        height=650, margin=dict(l=0, r=0, t=55, b=0),
        legend=dict(orientation="h", y=1.02, x=0),
        scene=dict(
            xaxis_title="Exchanger length (m)",
            yaxis_title="Shell width (m)", zaxis_title="Shell height (m)",
            aspectmode="data", camera=dict(eye=dict(x=1.7, y=1.5, z=1.2)),
        ),
    )
    return fig

# --------------------------- Calculation functions --------------------------
def countercurrent_effectiveness(ntu, cr):
    ntu = max(float(ntu), 0.0)
    cr = min(max(float(cr), 0.0), 1.0)
    if ntu == 0:
        return 0.0
    if abs(1.0-cr) < 1e-8:
        return ntu/(1.0+ntu)
    e = math.exp(-ntu*(1.0-cr))
    return (1.0-e)/(1.0-cr*e)

def simulate_exchanger(crude_flow, ss4_flow, crude_in_c, ss4_in_c, fouling_resistance):
    vals = [crude_flow, ss4_flow, crude_in_c, ss4_in_c, fouling_resistance]
    if not all(np.isfinite(v) for v in vals):
        raise ValueError("All inputs must be finite numbers.")
    if crude_flow <= 0 or ss4_flow <= 0:
        raise ValueError("Both mass flow rates must be greater than zero.")
    if crude_in_c <= ss4_in_c:
        raise ValueError("The internal hot-stream inlet temperature must exceed the cold-stream inlet temperature.")
    if fouling_resistance < 0:
        raise ValueError("Fouling resistance cannot be negative.")
    c_hot, c_cold = crude_flow*CP_CRUDE, ss4_flow*CP_SS4
    c_min, c_max = min(c_hot, c_cold), max(c_hot, c_cold)
    cr = c_min/c_max
    u_dirty = 1.0/(1.0/U_CLEAN_NOMINAL + fouling_resistance)
    ua = u_dirty*AREA_OUT
    ntu = ua/c_min
    eps = countercurrent_effectiveness(ntu, cr)
    qmax = c_min*(crude_in_c-ss4_in_c)
    duty = eps*qmax
    return {
        "crude_out_c": crude_in_c-duty/c_hot,
        "ss4_out_c": ss4_in_c+duty/c_cold,
        "duty_mw": duty/1e6,
        "u_w_m2k": u_dirty,
        "u_clean_w_m2k": U_CLEAN_NOMINAL,
        "area_m2": AREA_OUT,
        "ntu": ntu,
        "effectiveness": eps,
    }

def lmtd_countercurrent(hot_in, hot_out, cold_in, cold_out):
    dt1, dt2 = hot_in-cold_out, hot_out-cold_in
    if dt1 <= 0 or dt2 <= 0:
        return None
    if abs(dt1-dt2) < 1e-10:
        return 0.5*(dt1+dt2)
    return (dt1-dt2)/math.log(dt1/dt2)

def estimate_fouling_from_measurements(
    crude_flow, ss4_flow, crude_in_c, ss4_in_c, crude_out_c, ss4_out_c,
    clean_crude_out_c, clean_ss4_out_c,
):
    q_hot = crude_flow*CP_CRUDE*(crude_in_c-crude_out_c)
    q_cold = ss4_flow*CP_SS4*(ss4_out_c-ss4_in_c)
    q_mean = 0.5*(q_hot+q_cold)
    mismatch = abs(q_hot-q_cold)/max(abs(q_mean), 1.0)*100.0
    lmtd_dirty = lmtd_countercurrent(crude_in_c, crude_out_c, ss4_in_c, ss4_out_c)
    lmtd_clean = lmtd_countercurrent(crude_in_c, clean_crude_out_c, ss4_in_c, clean_ss4_out_c)
    if lmtd_dirty is None or lmtd_clean is None:
        raise ValueError("Outlet temperatures give invalid counter-current terminal temperature differences.")
    u_dirty = q_mean/(AREA_OUT*lmtd_dirty)
    qch = crude_flow*CP_CRUDE*(crude_in_c-clean_crude_out_c)
    qcc = ss4_flow*CP_SS4*(clean_ss4_out_c-ss4_in_c)
    u_clean = (0.5*(qch+qcc))/(AREA_OUT*lmtd_clean)
    if u_dirty <= 0 or u_clean <= 0:
        raise ValueError("Calculated overall heat-transfer coefficient is non-positive.")
    return {
        "q_hot_mw": q_hot/1e6, "q_cold_mw": q_cold/1e6,
        "q_mean_mw": q_mean/1e6, "balance_error_pct": mismatch,
        "lmtd_dirty_k": lmtd_dirty, "lmtd_clean_k": lmtd_clean,
        "u_dirty": u_dirty, "u_clean": u_clean,
        "rf_est": 1.0/u_dirty-1.0/u_clean,
    }

@st.cache_resource(show_spinner="Training clean-baseline models on synthetic cases...")
def train_clean_baseline_models():
    from xgboost import XGBRegressor
    rows = []
    for mf_crude in np.linspace(40.5, 49.5, 5):
        for mf_ss4 in np.linspace(20.25, 24.75, 5):
            for t_crude in np.linspace(150.0, 170.0, 5):
                for t_ss4 in np.linspace(310.0, 330.0, 5):
                    sim = simulate_exchanger(mf_ss4, mf_crude, t_ss4, t_crude, 0.0)
                    rows.append([mf_crude, mf_ss4, t_crude, t_ss4,
                                 sim["ss4_out_c"], sim["crude_out_c"]])
    data = np.asarray(rows, dtype=float)
    x = data[:, :4]
    common = dict(n_estimators=180, max_depth=3, learning_rate=0.04,
                  subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0,
                  objective="reg:squarederror", random_state=42,
                  n_jobs=1, verbosity=0)
    model_crude = XGBRegressor(**common).fit(x, data[:, 4])
    model_ss4 = XGBRegressor(**common).fit(x, data[:, 5])
    return model_crude, model_ss4

# ------------------------------- App layout ----------------------------------
st.title("E04 Heat Exchanger Digital Twin")
st.caption("Department of Chemical Engineering | Prediction, fouling monitoring and 3D visualization")

dashboard = st.sidebar.radio(
    "Select dashboard",
    ["Prediction", "Soft Sensor", "3D Model"],
    index=0,
)
st.sidebar.header("Operating conditions")
crude_flow = st.sidebar.number_input("Crude mass flow rate (kg/s)", 1.0, 100.0, 45.0, 0.5)
ss4_flow = st.sidebar.number_input("SS4 mass flow rate (kg/s)", 1.0, 100.0, 22.5, 0.5)
crude_in_c = st.sidebar.number_input("Crude inlet temperature (°C)", 20.0, 450.0, 160.0, 1.0)
ss4_in_c = st.sidebar.number_input("SS4 inlet temperature (°C)", 20.0, 450.0, 320.0, 1.0)

# Keep the previous internal stream mapping unchanged in this interface revision.
if dashboard == "Prediction":
    st.header("Prediction Dashboard")
    st.write("Forward simulation: specify fouling resistance and calculate exchanger performance.")
    rf_input = st.sidebar.number_input(
        "Assumed fouling resistance (m² K/W)", 0.0, 0.01, 0.0002, 0.00005, format="%.6f"
    )
    try:
        result = simulate_exchanger(ss4_flow, crude_flow, ss4_in_c, crude_in_c, rf_input)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted crude outlet", f'{result["ss4_out_c"]:.2f} °C')
        c2.metric("Predicted SS4 outlet", f'{result["crude_out_c"]:.2f} °C')
        c3.metric("Predicted heat duty", f'{result["duty_mw"]:.3f} MW')
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted overall U", f'{result["u_w_m2k"]:.1f} W/m² K')
        p2.metric("Effectiveness", f'{result["effectiveness"]:.3f}')
        p3.metric("Heat-transfer area", f'{result["area_m2"]:.1f} m²')
        st.subheader("Predicted stream temperatures")
        pred_df = pd.DataFrame({
            "Stream": ["Crude", "SS4"],
            "Inlet temperature (°C)": [crude_in_c, ss4_in_c],
            "Predicted outlet temperature (°C)": [result["ss4_out_c"], result["crude_out_c"]],
        })
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        st.caption("Calculation basis: counter-current effectiveness–NTU model, nominal clean U = 297.4 W/m² K, and lumped fouling resistance.")
    except Exception as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("Cleaning Recommendation — reported benchmark cases")
    st.caption("These are presentation benchmarks, not newly optimized values for arbitrary operating conditions.")
    basis = st.selectbox("Optimization basis", [
        "Economic optimum — baseline case",
        "Minimum-duty constrained case",
        "Joint flow-rate and cleaning optimization",
    ])
    cases = {
        "Economic optimum — baseline case": (45.0, 78, "Economic optimum at 45 kg/s."),
        "Minimum-duty constrained case": (45.0, 53, "45 kg/s case subject to the minimum-duty constraint."),
        "Joint flow-rate and cleaning optimization": (60.0, 48, "Joint grid-search optimum at 60 kg/s."),
    }
    ref_flow, interval, description = cases[basis]
    st.write(f"Selected crude flow: **{crude_flow:.1f} kg/s** | Benchmark flow: **{ref_flow:.1f} kg/s**")
    if abs(crude_flow-ref_flow) < 1e-6:
        elapsed = st.number_input("Days since last cleaning", 0, 1000, 0, 1)
        remaining = interval-elapsed
        a, b = st.columns(2)
        a.metric("Benchmark cleaning interval", f"{interval} days")
        b.metric("Days remaining", f"{max(0, remaining)} days")
        if remaining <= 0:
            st.warning("The benchmark cleaning interval has been reached.")
        else:
            st.info(f"Approximately {remaining} operating days remain in this benchmark interval.")
        st.caption(description)
    else:
        st.warning(f"No validated interval is available at {crude_flow:.1f} kg/s for this benchmark. It applies at {ref_flow:.1f} kg/s; no interpolation is performed.")

elif dashboard == "Soft Sensor":
    st.header("Soft-Sensor Dashboard")
    st.write("Indirect fouling estimation from outlet-temperature readings compared with a synthetic clean baseline.")
    st.info("The clean-baseline XGBoost models are trained on synthetic outputs from the simplified exchanger model. They are not trained or validated on live plant historian data.")
    st.sidebar.subheader("Outlet-temperature readings")
    crude_out_meas = st.sidebar.number_input("Measured crude outlet temperature (°C)", 0.0, 450.0, 220.45, 0.5)
    ss4_out_meas = st.sidebar.number_input("Measured SS4 outlet temperature (°C)", 0.0, 450.0, 211.97, 0.5)
    try:
        model_crude, model_ss4 = train_clean_baseline_models()
        x_input = np.array([[crude_flow, ss4_flow, crude_in_c, ss4_in_c]], dtype=float)
        clean_crude_pred = float(model_crude.predict(x_input)[0])
        clean_ss4_pred = float(model_ss4.predict(x_input)[0])
        est = estimate_fouling_from_measurements(
            crude_flow=ss4_flow, ss4_flow=crude_flow,
            crude_in_c=ss4_in_c, ss4_in_c=crude_in_c,
            crude_out_c=ss4_out_meas, ss4_out_c=crude_out_meas,
            clean_crude_out_c=clean_ss4_pred, clean_ss4_out_c=clean_crude_pred,
        )

        st.subheader("Outlet-temperature comparison")
        comp = pd.DataFrame({
            "Stream": ["Crude", "SS4"],
            "Clean-baseline outlet (°C)": [clean_crude_pred, clean_ss4_pred],
            "Entered outlet reading (°C)": [crude_out_meas, ss4_out_meas],
        })
        comp["Reading deviation (°C)"] = comp["Entered outlet reading (°C)"] - comp["Clean-baseline outlet (°C)"]
        st.dataframe(comp, use_container_width=True, hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Clean baseline", x=comp["Stream"], y=comp["Clean-baseline outlet (°C)"]))
        fig.add_trace(go.Bar(name="Entered reading", x=comp["Stream"], y=comp["Entered outlet reading (°C)"]))
        fig.update_layout(barmode="group", yaxis_title="Outlet temperature (°C)", height=380)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Estimated fouling condition")
        a, b, c = st.columns(3)
        a.metric("Estimated fouling resistance", f'{est["rf_est"]:.6f} m² K/W')
        b.metric("Estimated dirty overall U", f'{est["u_dirty"]:.1f} W/m² K')
        c.metric("Clean-baseline overall U", f'{est["u_clean"]:.1f} W/m² K')
        d, e, f = st.columns(3)
        d.metric("Energy-balance mismatch", f'{est["balance_error_pct"]:.2f}%')
        e.metric("Hot-side duty", f'{est["q_hot_mw"]:.3f} MW')
        f.metric("Cold-side duty", f'{est["q_cold_mw"]:.3f} MW')

        if est["balance_error_pct"] > 5:
            st.warning("Energy-balance mismatch exceeds 5%. Check readings and steady-state conditions before interpreting the fouling estimate.")
        if est["rf_est"] < 0:
            st.warning("Estimated resistance is negative. This indicates model mismatch, measurement noise, or operation outside the baseline range; it is not physical negative fouling.")
        else:
            st.success("The estimated additional thermal resistance is non-negative.")

        lower = np.array([40.5, 20.25, 150.0, 310.0])
        upper = np.array([49.5, 24.75, 170.0, 330.0])
        if np.any(x_input[0] < lower) or np.any(x_input[0] > upper):
            st.warning("At least one operating input is outside the synthetic training range; clean-baseline predictions may be unreliable.")

        result_table = pd.DataFrame({
            "Quantity": ["Clean crude outlet prediction (°C)", "Clean SS4 outlet prediction (°C)",
                         "Measured crude outlet (°C)", "Measured SS4 outlet (°C)",
                         "Estimated fouling resistance (m² K/W)", "Dirty overall U (W/m² K)",
                         "Clean baseline U (W/m² K)", "Energy-balance mismatch (%)"],
            "Value": [clean_crude_pred, clean_ss4_pred, crude_out_meas, ss4_out_meas,
                      est["rf_est"], est["u_dirty"], est["u_clean"], est["balance_error_pct"]],
        })
        st.download_button("Download soft-sensor results (CSV)",
                           result_table.to_csv(index=False).encode("utf-8"),
                           "e04_soft_sensor_results.csv", "text/csv")
    except Exception as exc:
        st.error(f"Soft-sensor calculation could not be completed: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())

else:
    st.header("3D Model Dashboard")
    st.write("Explore the schematic E04 shell-and-tube exchanger independently of the prediction and soft-sensor calculations.")
    rf_view = st.slider("Reference fouling resistance shown in model title (m² K/W)", 0.0, 0.005, 0.0, 0.0001, format="%.4f")
    st.plotly_chart(build_3d_geometry(rf_view), use_container_width=True, config={"scrollZoom": True})
    st.markdown(
        """
        **Geometry represented**
        - Shell-and-tube arrangement with one shell pass and four tube passes represented schematically.
        - Nominal tube count: 888; tube outside diameter: 25.40 mm; exchanger length: 6.09 m.
        - Nine schematic baffle planes are shown to indicate shell-side flow guidance.

        **Visualization limitation:** this is a schematic geometry view. The displayed reference fouling resistance changes the title only; it does not generate a physical deposit layer or alter tube diameters in the 3D mesh. Use the Prediction and Soft Sensor dashboards for calculated performance and estimated fouling results.
        """
    )

st.divider()
st.caption("Model limitation: this app retains the simplified constant-Cp effectiveness–NTU calculation. It is a prototype, not a plant-validated digital twin; the detailed Model B correlations and research-paper property relations are not implemented in this calculation core.")
