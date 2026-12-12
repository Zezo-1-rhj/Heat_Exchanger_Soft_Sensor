import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, brentq

# =============================================================================
# E04 Model-B-type digital twin — based on the corrected CEP Appendix C model
# =============================================================================
st.set_page_config(
    page_title="E04 Heat Exchanger Model",
    page_icon="♨️",
    layout="wide",
    initial_sidebar_state="expanded",
)

R_GAS = 8.314
DAY = 86400.0


@dataclass(frozen=True)
class Params:
    # E04 geometry
    Ds: float = 1.270
    Do: float = 0.02540
    Di: float = 0.01986
    L: float = 6.09
    Nt: int = 888
    Np: int = 4
    n_baffles: int = 9
    rough: float = 0.046e-3
    # Fouling kinetics
    alpha: float = 280.7
    gamma: float = 9.83e-7
    Ef: float = 28380.0
    # Cleaning
    t_clean: float = 9.0
    c_clean: float = 27000.0
    # Explicit CEP assumptions
    pitch_ratio: float = 1.25
    kw: float = 45.0
    kd: float = 0.5
    Kr: float = 4.0
    hs_mult: float = 1.0
    # Operating point
    mt: float = 45.0
    ms: float = 22.5
    Tti: float = 433.15
    Tsi: float = 593.15
    # Economics
    ce: float = 8.0


def crude(T):
    return (-0.975*T + 1156.3,
            -1.21e-4*T + 0.156,
            3.192*T + 1064.7,
            9.69e-6*np.exp(1815.7/T))


def ss4(T):
    return (-0.733*T + 1125.7,
            -1.31e-4*T + 0.169,
            3.284*T + 1076.3,
            7.95e-6*np.exp(2190.8/T))


def geometry(p, Rf=0.0):
    # Deposit thickness relation, CEP Appendix C Eq. (2)
    delta = 0.5*p.Di*(1.0 - np.exp(-p.kd*Rf/(0.5*p.Do)))
    de = p.Di - 2.0*delta
    pt = p.pitch_ratio*p.Do
    B = p.L/(p.n_baffles+1)
    return {
        "delta": delta,
        "de": de,
        "At": (p.Nt/p.Np)*np.pi/4.0*de**2,
        "Ao": np.pi*p.Do*p.L*p.Nt,
        "Ai": np.pi*de*p.L*p.Nt,
        "pt": pt,
        "B": B,
        "As": p.Ds*(pt-p.Do)*B/pt,
        "De": 4.0*(pt**2-np.pi*p.Do**2/4.0)/(np.pi*p.Do),
        "Rw": p.Do*np.log(p.Do/p.Di)/(2.0*p.kw),
    }


def hx_static(Rf, p, guess=(480.0, 480.0, 470.0), tol=1e-9, itmax=200):
    """Quasi-steady P-NTU exchanger and tube-side Ebert–Panchal state."""
    if Rf < 0:
        raise ValueError("Fouling resistance cannot be negative.")
    g = geometry(p, Rf)
    Tto, Tso, Tw = guess
    for _ in range(itmax):
        Ttm = 0.5*(p.Tti + Tto)
        Tsm = 0.5*(p.Tsi + Tso)
        rt, lt, ct, mut = crude(Ttm)
        rs, ls, cs, mus = ss4(Tsm)
        muw = crude(Tw)[3]

        # Tube-side Sieder–Tate
        u = p.mt/(rt*g["At"])
        Re = rt*u*g["de"]/mut
        Pr = ct*mut/lt
        ht = 0.027*Re**0.8*Pr**(1.0/3.0)*(mut/muw)**0.14*lt/g["de"]

        # Shell-side Kern
        Res = p.ms*g["De"]/(g["As"]*mus)
        Prs = cs*mus/ls
        hs = p.hs_mult*0.36*Res**0.55*Prs**(1.0/3.0)*ls/g["De"]

        U = 1.0/(1.0/hs + Rf + g["Rw"] + (p.Do/g["de"])/ht)
        Ct, Cs = p.mt*ct, p.ms*cs
        Cmin, Cmax = min(Ct, Cs), max(Ct, Cs)
        Cr = Cmin/Cmax
        NTU = U*g["Ao"]/Cmin
        s = np.sqrt(1.0 + Cr**2)
        e = np.exp(-NTU*s)
        eps = 2.0/(1.0 + Cr + s*(1.0+e)/(1.0-e))
        Q = eps*Cmin*(p.Tsi-p.Tti)
        Tto_n = p.Tti + Q/Ct
        Tso_n = p.Tsi - Q/Cs
        Tw_n = Ttm + Q/(ht*g["Ai"])
        err = max(abs(Tto_n-Tto), abs(Tso_n-Tso), abs(Tw_n-Tw))
        Tto, Tso, Tw = Tto_n, Tso_n, Tw_n
        if err < tol:
            break
    else:
        raise RuntimeError("E04 static heat-exchanger iteration did not converge.")

    # Haaland Darcy friction factor; Fanning Cf = fD/4
    fD = (-1.8*np.log10((p.rough/g["de"]/3.7)**1.11 + 6.9/Re))**-2
    Cf = fD/4.0
    tau = Cf*rt*u**2/2.0
    dP_t = (4.0*Cf*p.Np*p.L/g["de"] + p.Kr*p.Np)*rt*u**2/2.0

    # Ebert–Panchal deposition and shear-removal terms
    Tf = 0.5*(Ttm+Tw)
    dep = p.alpha*Re**-0.66*Pr**-0.33*np.exp(-p.Ef/(R_GAS*Tf))
    rem = p.gamma*tau

    # Report's approximate Kern shell-side pressure-drop extension
    Gs = p.ms/g["As"]
    f_shell = np.exp(0.576 - 0.19*np.log(max(Res, 1e-12)))
    dP_s = f_shell*Gs**2*p.Ds*(p.n_baffles+1)/(2.0*rs*g["De"])

    return {
        "Rf": Rf, "Tto": Tto, "Tso": Tso, "Tw": Tw,
        "Ttm": Ttm, "Tsm": Tsm, "Tf": Tf, "Q": Q, "U": U,
        "NTU": NTU, "eps": eps, "Cr": Cr, "Ct": Ct, "Cs": Cs,
        "ht": ht, "hs": hs, "u": u, "Re": Re, "Pr": Pr,
        "Res": Res, "Prs": Prs, "rho_t": rt, "rho_s": rs,
        "mu_t": mut, "mu_s": mus, "fD": fD, "Cf": Cf,
        "tau": tau, "dP_t": dP_t, "dP_s": dP_s,
        "dep": dep, "rem": rem, "drdt": dep-rem,
        "delta": g["delta"], "de": g["de"], "Ao": g["Ao"],
        "Ai": g["Ai"], "At": g["At"], "As": g["As"],
        "De": g["De"], "B": g["B"], "pt": g["pt"],
        "state": (Tto, Tso, Tw),
    }


def trajectory(p, t_end=365.0, dt=0.5, Rf0=0.0):
    state = {"guess": (480.0, 480.0, 470.0)}

    def rhs(t, y):
        r = hx_static(max(float(y[0]), 0.0), p, state["guess"])
        state["guess"] = r["state"]
        return [r["drdt"]]

    t = np.arange(0.0, t_end+1e-9, dt)
    sol = solve_ivp(rhs, (0.0, t_end), [Rf0], method="LSODA",
                    t_eval=t, rtol=1e-8, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    Rf = np.maximum(sol.y[0], 0.0)
    rows, guess = [], (480.0, 480.0, 470.0)
    for value in Rf:
        r = hx_static(float(value), p, guess)
        guess = r["state"]
        rows.append(r)
    return t, Rf, rows


def cum_energy_loss(t, Q):
    dQ = Q[0]-Q
    return np.concatenate([[0.0], np.cumsum(
        0.5*(dQ[1:]+dQ[:-1])*np.diff(t)*DAY
    )])


def average_cost_rate(tc, t, cum_loss_j, Q0, p):
    energy_loss_gj = np.interp(tc, t, cum_loss_j)/1e9
    downtime_loss_gj = Q0*p.t_clean*DAY/1e9
    return (p.c_clean + p.ce*(downtime_loss_gj+energy_loss_gj))/(tc+p.t_clean)


def optimize_cleaning_interval(p, horizon=365.0):
    """Recompute trajectory and minimize repeated-cycle average cost for current inputs."""
    t, Rf, rows = trajectory(p, t_end=horizon, dt=0.5)
    Q = np.array([r["Q"] for r in rows])
    cum_loss = cum_energy_loss(t, Q)
    result = minimize_scalar(
        lambda tc: average_cost_rate(tc, t, cum_loss, Q[0], p),
        bounds=(5.0, horizon-1.0), method="bounded",
        options={"xatol": 0.05}
    )
    return {
        "t": t, "Rf": Rf, "rows": rows, "Q": Q,
        "interval": float(result.x),
        "cost_rate": float(result.fun),
        "cum_loss": cum_loss,
    }


@st.cache_data(show_spinner="Calculating fouling trajectory and optimizing cleaning interval...")
def cached_optimization(mt, ms, Tti, Tsi, ce, c_clean, t_clean, horizon=365.0):
    p = replace(Params(), mt=float(mt), ms=float(ms),
                Tti=float(Tti), Tsi=float(Tsi),
                ce=float(ce), c_clean=float(c_clean),
                t_clean=float(t_clean))
    opt = optimize_cleaning_interval(p, horizon)
    # Dataframe is cache-friendly and used for charts/exports.
    frame = pd.DataFrame({
        "Operating day": opt["t"],
        "Fouling resistance (m2 K/W)": opt["Rf"],
        "Heat duty (MW)": opt["Q"]/1e6,
        "Tube pressure drop (bar)": [r["dP_t"]/1e5 for r in opt["rows"]],
        "Shell pressure drop (bar)": [r["dP_s"]/1e5 for r in opt["rows"]],
        "Deposit thickness (mm)": [r["delta"]*1e3 for r in opt["rows"]],
        "Overall U (W/m2 K)": [r["U"] for r in opt["rows"]],
    })
    return opt["interval"], opt["cost_rate"], frame


def make_3d_exchanger(rf, p):
    """3D engineering schematic; deposit layer is drawn on a representative tube subset."""
    g = geometry(p, rf)
    shell_r = p.Ds/2.0
    pitch = p.pitch_ratio*p.Do
    row_spacing = pitch*np.sqrt(3)/2
    bundle_r = 0.82*shell_r
    coords = []
    nrow = int(bundle_r/row_spacing)+1
    ncol = int(bundle_r/pitch)+1
    for iz in range(-nrow, nrow+1):
        z = iz*row_spacing
        offset = 0.5*pitch if iz % 2 else 0.0
        for iy in range(-ncol, ncol+1):
            y = iy*pitch+offset
            if y*y+z*z <= bundle_r*bundle_r:
                coords.append((y,z))
    # Thin display subset keeps the browser responsive; count is disclosed.
    if len(coords) > 180:
        idx = np.linspace(0, len(coords)-1, 180).astype(int)
        coords = [coords[i] for i in idx]

    fig = go.Figure()
    theta = np.linspace(0, 2*np.pi, 48)
    x = np.linspace(0, p.L, 28)
    th, xx = np.meshgrid(theta, x)
    yy = shell_r*np.cos(th)
    zz = shell_r*np.sin(th)
    fig.add_trace(go.Surface(
        x=xx, y=yy, z=zz, opacity=0.10, showscale=False,
        colorscale=[[0, "#9AA8B8"], [1, "#9AA8B8"]],
        name="Shell", hoverinfo="skip"
    ))

    # Shell baffles as alternating segment plates.
    radial = np.linspace(0, shell_r*0.97, 18)
    ang = np.linspace(0, 2*np.pi, 64)
    aa, rr = np.meshgrid(ang, radial)
    by, bz = rr*np.cos(aa), rr*np.sin(aa)
    baffle_x = np.linspace(p.L/(p.n_baffles+1),
                           p.L*p.n_baffles/(p.n_baffles+1),
                           p.n_baffles)
    for j, xpos in enumerate(baffle_x):
        side = 1 if j % 2 == 0 else -1
        mask = (np.abs(bz) > shell_r*0.28) | (side*by < -shell_r*0.15)
        fig.add_trace(go.Surface(
            x=np.full_like(by, xpos), y=by, z=np.where(mask, bz, np.nan),
            opacity=0.16, showscale=False,
            colorscale=[[0, "#66788A"], [1, "#66788A"]],
            name="Baffles" if j == 0 else None,
            showlegend=(j == 0), hoverinfo="skip"
        ))

    # Representative tubes: actual outside tube diameter plus a deposit sleeve
    # at the inner wall is represented schematically as an outer colored sleeve.
    xs, ys, zs = [], [], []
    deposit_x, deposit_y, deposit_z = [], [], []
    for y0, z0 in coords:
        xs.extend([0, p.L, None])
        ys.extend([y0, y0, None])
        zs.extend([z0, z0, None])
        deposit_x.extend([0, p.L, None])
        deposit_y.extend([y0, y0, None])
        deposit_z.extend([z0, z0, None])
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines",
        line=dict(color="#C47A32", width=3),
        name=f"Tube bundle (shown: {len(coords)} of {p.Nt})",
        hoverinfo="skip"
    ))
    if rf > 0:
        # Deposit overlay is exaggerated only for visibility; numeric thickness is shown.
        fig.add_trace(go.Scatter3d(
            x=deposit_x, y=deposit_y, z=deposit_z, mode="lines",
            line=dict(color="#7B3F26", width=7),
            name="Fouling deposit (visual overlay)",
            hoverinfo="skip"
        ))

    # End plates / channel heads
    for xpos in (0, p.L):
        fig.add_trace(go.Surface(
            x=np.full((24, 24), xpos),
            y=np.outer(np.linspace(-0.28, 0.28, 24), np.ones(24)),
            z=np.outer(np.ones(24), np.linspace(-0.28, 0.28, 24)),
            opacity=0.22, showscale=False,
            colorscale=[[0, "#64748B"], [1, "#64748B"]],
            name="Tube sheet" if xpos == 0 else None,
            showlegend=(xpos == 0), hoverinfo="skip"
        ))

    fig.update_layout(
        title=f"E04 shell-and-tube schematic | Rf = {rf:.5f} m² K/W | deposit δ = {g['delta']*1000:.3f} mm",
        height=690, margin=dict(l=0, r=0, t=65, b=0),
        legend=dict(orientation="h", y=1.02, x=0),
        scene=dict(
            xaxis_title="Length (m)", yaxis_title="Shell width (m)",
            zaxis_title="Shell height (m)", aspectmode="data",
            camera=dict(eye=dict(x=1.65, y=1.5, z=1.25))
        )
    )
    return fig, g["delta"], len(coords)


def clean_baseline_model(p):
    return hx_static(0.0, p)


# =============================================================================
# Sidebar — only operating inputs and economic assumptions
# =============================================================================
st.title("E04 Heat Exchanger Digital Twin")
st.caption("Corrected CEP Model-B-type calculation | E04 shell-and-tube exchanger")

st.sidebar.header("Operating conditions")
mt = st.sidebar.number_input("Crude flow rate (kg/s)", min_value=20.0, max_value=100.0,
                             value=45.0, step=1.0)
ms = st.sidebar.number_input("SS4 flow rate (kg/s)", min_value=5.0, max_value=60.0,
                             value=22.5, step=0.5)
Tti_c = st.sidebar.number_input("Crude inlet temperature (°C)", min_value=100.0,
                                max_value=250.0, value=160.0, step=1.0)
Tsi_c = st.sidebar.number_input("SS4 inlet temperature (°C)", min_value=200.0,
                                max_value=400.0, value=320.0, step=1.0)

st.sidebar.header("Cleaning economics")
ce = st.sidebar.number_input("Lost-heat value (USD/GJ)", min_value=0.1,
                             max_value=100.0, value=8.0, step=0.5)
clean_cost = st.sidebar.number_input("Cleaning cost (USD/event)", min_value=1000.0,
                                     max_value=200000.0, value=27000.0, step=1000.0)
clean_days = st.sidebar.number_input("Cleaning downtime (days)", min_value=1.0,
                                     max_value=30.0, value=9.0, step=1.0)

p = replace(Params(), mt=mt, ms=ms, Tti=Tti_c+273.15,
            Tsi=Tsi_c+273.15, ce=ce, c_clean=clean_cost, t_clean=clean_days)

tab_prediction, tab_sensor, tab_3d = st.tabs(["Prediction", "Soft Sensor", "3D Model"])

# =============================================================================
# Prediction dashboard
# =============================================================================
with tab_prediction:
    st.header("Prediction and cleaning optimization")
    st.caption("All predictions below are recalculated from the current operating inputs.")

    try:
        clean = clean_baseline_model(p)
        interval, cost_rate, trajectory_df = cached_optimization(
            mt, ms, p.Tti, p.Tsi, ce, clean_cost, clean_days
        )
        # Fouled comparison at user-selectable resistance
        rf_compare = st.number_input("Fouled comparison resistance (m² K/W)",
                                     min_value=0.0, max_value=0.02,
                                     value=0.002, step=0.0005, format="%.5f")
        dirty = hx_static(rf_compare, p)

        st.subheader("Current operating-point performance")
        a, b, c = st.columns(3)
        a.metric("Clean heat duty", f"{clean['Q']/1e6:.3f} MW")
        b.metric("Fouled heat duty", f"{dirty['Q']/1e6:.3f} MW",
                 f"{(dirty['Q']/clean['Q']-1)*100:.1f}%")
        c.metric("Optimized cleaning interval", f"{interval:.1f} operating days")
        d, e, f = st.columns(3)
        d.metric("Clean overall U", f"{clean['U']:.1f} W/m²K")
        e.metric("Fouled overall U", f"{dirty['U']:.1f} W/m²K")
        f.metric("Minimum average cost rate", f"${cost_rate:,.0f}/day")

        st.subheader("Clean and fouled pressure drops")
        dp = pd.DataFrame({
            "Pressure-drop component": ["Tube side", "Shell side"],
            "Clean (bar)": [clean["dP_t"]/1e5, clean["dP_s"]/1e5],
            "Fouled comparison (bar)": [dirty["dP_t"]/1e5, dirty["dP_s"]/1e5],
        })
        dp["Change (%)"] = (dp["Fouled comparison (bar)"] /
                            dp["Clean (bar)"] - 1.0)*100.0
        st.dataframe(dp, use_container_width=True, hide_index=True)
        st.caption(
            "Tube-side pressure drop uses the Appendix C Haaland friction relation. "
            "Shell-side pressure drop uses the report's approximate Kern-type hydraulic "
            "extension; shell-side fouling blockage and detailed baffle leakage are not modeled."
        )

        st.subheader("Cleaning optimization for the selected flow rates")
        c1, c2 = st.columns(2)
        c1.metric("Optimum operating period", f"{interval:.1f} days")
        c2.metric("Average penalty rate", f"${cost_rate:,.2f}/day")
        st.write(
            f"For crude flow **{mt:.1f} kg/s** and SS4 flow **{ms:.1f} kg/s**, "
            f"the model minimizes the repeated-cycle average penalty using the selected "
            f"cleaning cost, downtime and lost-heat value."
        )
        st.caption(
            "This is recalculated by simulating the fouling trajectory at the selected "
            "conditions; it is not interpolation from the 45 kg/s benchmark. It is a "
            "single-exchanger economic optimum, not a refinery-wide schedule."
        )

        chart1 = go.Figure()
        chart1.add_trace(go.Scatter(
            x=trajectory_df["Operating day"],
            y=trajectory_df["Fouling resistance (m2 K/W)"],
            mode="lines", name="Fouling resistance"
        ))
        chart1.add_vline(x=interval, line_dash="dash",
                         annotation_text=f"Optimum ≈ {interval:.1f} d")
        chart1.update_layout(height=360, xaxis_title="Operating time (days)",
                             yaxis_title="Rf (m² K/W)")
        st.plotly_chart(chart1, use_container_width=True)

        chart2 = go.Figure()
        chart2.add_trace(go.Scatter(
            x=trajectory_df["Operating day"],
            y=trajectory_df["Heat duty (MW)"],
            mode="lines", name="Heat duty"
        ))
        chart2.update_layout(height=340, xaxis_title="Operating time (days)",
                             yaxis_title="Heat duty (MW)")
        st.plotly_chart(chart2, use_container_width=True)

        st.subheader("Fouling trajectory and pressure-drop trend")
        chart3 = go.Figure()
        chart3.add_trace(go.Scatter(
            x=trajectory_df["Operating day"],
            y=trajectory_df["Tube pressure drop (bar)"],
            mode="lines", name="Tube-side ΔP"
        ))
        chart3.add_trace(go.Scatter(
            x=trajectory_df["Operating day"],
            y=trajectory_df["Shell pressure drop (bar)"],
            mode="lines", name="Shell-side ΔP"
        ))
        chart3.update_layout(height=340, xaxis_title="Operating time (days)",
                             yaxis_title="Pressure drop (bar)")
        st.plotly_chart(chart3, use_container_width=True)

        csv = trajectory_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download prediction and fouling results (CSV)",
                           csv, "e04_prediction_results.csv", "text/csv")

    except Exception as exc:
        st.error(f"Prediction calculation failed: {exc}")
        st.exception(exc)


# =============================================================================
# Soft-sensor dashboard — measurement-based physics inversion, not ML
# =============================================================================
with tab_sensor:
    st.header("Soft Sensor — fouling estimation from outlet temperatures")
    st.info(
        "This is a physics-based estimator, not a trained machine-learning model. "
        "It compares measured outlet temperatures with the clean Model B baseline "
        "and estimates the fouling resistance that best matches the measured duty."
    )
    col_a, col_b = st.columns(2)
    with col_a:
        tto_meas_c = st.number_input("Measured crude outlet temperature (°C)",
                                     value=220.45, step=0.5)
    with col_b:
        tso_meas_c = st.number_input("Measured SS4 outlet temperature (°C)",
                                     value=211.97, step=0.5)
    try:
        q_hot = p.mt*crude(0.5*(p.Tti+(tto_meas_c+273.15)))[2] * (
            (tto_meas_c+273.15)-p.Tti
        )
        q_cold = p.ms*ss4(0.5*(p.Tsi+(tso_meas_c+273.15)))[2] * (
            p.Tsi-(tso_meas_c+273.15)
        )
        q_meas = 0.5*(q_hot+q_cold)
        mismatch = abs(q_hot-q_cold)/max(abs(q_meas), 1.0)*100.0

        # Robust inversion: duty decreases monotonically with tube-side Rf
        # over the supported search interval. Handle boundary cases explicitly.
        rf_min, rf_max = 0.0, 0.02
        baseline = hx_static(rf_min, p)
        max_fouled = hx_static(rf_max, p)
        q_clean = baseline["Q"]
        q_at_max_rf = max_fouled["Q"]

        if q_meas >= q_clean:
            rf_est = 0.0
            estimate_status = (
                "Measured duty is at or above the clean-model duty. "
                "The estimate is therefore at the clean boundary (Rf = 0)."
            )
        elif q_meas <= q_at_max_rf:
            rf_est = rf_max
            estimate_status = (
                "Measured duty is below the model's supported duty range. "
                "The estimate has reached the upper Rf bound (0.020 m²K/W)."
            )
        else:
            rf_est = float(brentq(
                lambda rf: hx_static(float(rf), p)["Q"] - q_meas,
                rf_min, rf_max, xtol=1e-9
            ))
            estimate_status = "A bounded duty inversion was successful."

        estimated = hx_static(rf_est, p)

        x1, x2, x3 = st.columns(3)
        x1.metric("Estimated Rf", f"{rf_est:.6f} m²K/W")
        x2.metric("Estimated dirty U", f"{estimated['U']:.1f} W/m²K")
        x3.metric("Clean U", f"{baseline['U']:.1f} W/m²K")
        st.write(f"Crude-side duty from readings: **{q_hot/1e6:.3f} MW**")
        st.write(f"SS4-side duty from readings: **{q_cold/1e6:.3f} MW**")
        st.write(f"Energy-balance mismatch: **{mismatch:.2f}%**")
        st.caption(estimate_status)
        st.write(
            f"Model duty range for this operating point: "
            f"**{q_at_max_rf/1e6:.3f} to {q_clean/1e6:.3f} MW** "
            f"(Rf = 0.020 to 0 m²K/W)."
        )
        if mismatch > 5:
            st.warning("Energy-balance mismatch exceeds 5%; check measurements and steady-state conditions.")
        if q_meas <= 0:
            st.warning("The measured temperatures imply non-positive heat duty; the estimate is not physically interpretable.")
        elif mismatch <= 5:
            st.success("The two measured stream duties are reasonably consistent for this screening estimate.")
        sensor_df = pd.DataFrame({
            "Stream": ["Crude", "SS4"],
            "Inlet (°C)": [Tti_c, Tsi_c],
            "Measured outlet (°C)": [tto_meas_c, tso_meas_c],
            "Calculated duty (MW)": [q_hot/1e6, q_cold/1e6],
        })
        st.dataframe(sensor_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Soft-sensor calculation failed: {exc}")
        st.exception(exc)


# =============================================================================
# 3D visualization
# =============================================================================
with tab_3d:
    st.header("E04 three-dimensional exchanger schematic")
    st.caption("The model uses the fouling resistance selected in the Prediction tab only when entered here.")
    rf_3d = st.slider("Fouling resistance for 3D view (m² K/W)",
                      min_value=0.0, max_value=0.02,
                      value=0.002, step=0.0005, format="%.4f")
    try:
        fig3d, delta, n_shown = make_3d_exchanger(rf_3d, p)
        st.plotly_chart(fig3d, use_container_width=True,
                        config={"scrollZoom": True, "displaylogo": False})
        x, y = st.columns(2)
        x.metric("Calculated deposit thickness", f"{delta*1000:.3f} mm")
        y.metric("Tubes represented in view", f"{n_shown} / {p.Nt}")
        st.caption(
            "The exchanger geometry is schematic. A representative subset of tubes is "
            "rendered for browser performance. The dark deposit overlay is deliberately "
            "exaggerated for visibility; its thickness value is calculated from the CEP "
            "deposit-resistance relation. It is not a manufacturing drawing or a CFD mesh."
        )
    except Exception as exc:
        st.error(f"3D visualization failed: {exc}")
        st.exception(exc)

st.divider()
st.caption(
    "Model scope: simplified E04 Model-B-type P-NTU calculation with tube-side "
    "Ebert–Panchal fouling dynamics. Results reproduce the corrected CEP baseline "
    "numerically under its assumptions; they are not plant-validated predictions. "
    "Shell-side pressure drop is an approximate Kern-type extension."
)
