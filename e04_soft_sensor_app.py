import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dataclasses import dataclass
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, brentq

RG=8.314
DAY=86400.0

@dataclass(frozen=True)
class P:
    Ds:float=1.270; Do:float=.02540; Di:float=.01986; L:float=6.09
    Nt:int=888; Np:int=4; nb:int=9; rough:float=.046e-3
    alpha:float=280.7; gamma:float=9.83e-7; Ef:float=28380.
    tclean:float=9.; cclean:float=27000.
    pitch:float=1.25; kw:float=45.; kd:float=.5; Kr:float=4.
    mt:float=45.; ms:float=22.5; Tti:float=433.15; Tsi:float=593.15
    ce:float=8.

def crude(T):
    return (-.975*T+1156.3,-1.21e-4*T+.156,3.192*T+1064.7,9.69e-6*np.exp(1815.7/T))
def ss4(T):
    return (-.733*T+1125.7,-1.31e-4*T+.169,3.284*T+1076.3,7.95e-6*np.exp(2190.8/T))

def geom(p,rf):
    delta=.5*p.Di*(1-np.exp(-p.kd*rf/(.5*p.Do)))
    de=p.Di-2*delta
    if de<=0: raise ValueError("Effective tube diameter became non-positive.")
    pt=p.pitch*p.Do; B=p.L/(p.nb+1)
    return dict(delta=delta,de=de,At=(p.Nt/p.Np)*np.pi/4*de**2,
      Ao=np.pi*p.Do*p.L*p.Nt,Ai=np.pi*de*p.L*p.Nt,pt=pt,B=B,
      As=p.Ds*(pt-p.Do)*B/pt,De=4*(pt**2-np.pi*p.Do**2/4)/(np.pi*p.Do),
      Rw=p.Do*np.log(p.Do/p.Di)/(2*p.kw))

def hx(rf,p,guess=(480.,480.,470.)):
    g=geom(p,rf); Tto,Tso,Tw=guess
    for _ in range(300):
        Ttm=.5*(p.Tti+Tto); Tsm=.5*(p.Tsi+Tso)
        rt,lt,ct,mut=crude(Ttm); rs,ls,cs,mus=ss4(Tsm); muw=crude(Tw)[3]
        u=p.mt/(rt*g["At"]); Re=rt*u*g["de"]/mut; Pr=ct*mut/lt
        ht=.027*Re**.8*Pr**(1/3)*(mut/muw)**.14*lt/g["de"]
        Res=p.ms*g["De"]/(g["As"]*mus); Prs=cs*mus/ls
        hs=.36*Res**.55*Prs**(1/3)*ls/g["De"]
        U=1/(1/hs+rf+g["Rw"]+(p.Do/g["de"])/ht)
        Ct=p.mt*ct; Cs=p.ms*cs; Cmin=min(Ct,Cs); Cr=Cmin/max(Ct,Cs)
        NTU=U*g["Ao"]/Cmin; s=np.sqrt(1+Cr**2); e=np.exp(-NTU*s)
        eps=2/(1+Cr+s*(1+e)/(1-e)); Q=eps*Cmin*(p.Tsi-p.Tti)
        tn=p.Tti+Q/Ct; sn=p.Tsi-Q/Cs; wn=Ttm+Q/(ht*g["Ai"])
        err=max(abs(tn-Tto),abs(sn-Tso),abs(wn-Tw))
        Tto,Tso,Tw=tn,sn,wn
        if err<1e-9: break
    else: raise RuntimeError("hx_static iteration did not converge")
    fD=(-1.8*np.log10((p.rough/g["de"]/3.7)**1.11+6.9/Re))**-2
    Cf=fD/4; tau=Cf*rt*u*u/2
    dP=(4*Cf*p.Np*p.L/g["de"]+p.Kr*p.Np)*rt*u*u/2
    Tf=.5*(Ttm+Tw)
    dep=p.alpha*Re**-.66*Pr**(-.33)*np.exp(-p.Ef/(RG*Tf)); rem=p.gamma*tau
    return dict(Rf=rf,Tto=Tto,Tso=Tso,Tw=Tw,Tf=Tf,Q=Q,U=U,ht=ht,hs=hs,
      eps=eps,NTU=NTU,Re=Re,Pr=Pr,u=u,tau=tau,dP=dP,dep=dep,rem=rem,
      drdt=dep-rem,delta=g["delta"],de=g["de"],Ao=g["Ao"],rho_t=rt,rho_s=rs,
      cp_t=ct,cp_s=cs,state=(Tto,Tso,Tw))

def runtraj(p,horizon,dt):
    t=np.arange(0,horizon+1e-9,dt)
    if t[-1]<horizon:t=np.r_[t,horizon]
    sol=solve_ivp(lambda _,y:[hx(max(y[0],0),p)["drdt"]],(0,horizon),[0.],
      method="LSODA",t_eval=t,rtol=1e-8,atol=1e-12)
    if not sol.success:raise RuntimeError(sol.message)
    rf=np.maximum(sol.y[0],0); rows=[]; guess=(480.,480.,470.)
    for x in rf:
        r=hx(float(x),p,guess);guess=r["state"];rows.append(r)
    return t,rf,rows

def cumloss(t,q):
    dq=q[0]-q
    return np.r_[0.,np.cumsum(.5*(dq[1:]+dq[:-1])*np.diff(t)*DAY)]
def javg(tc,t,cum,q0,p):
    E=np.interp(tc,t,cum)/1e9
    return (p.cclean+p.ce*q0*p.tclean*DAY/1e9+p.ce*E)/(tc+p.tclean)
def optclean(t,q,p):
    cum=cumloss(t,q)
    z=minimize_scalar(lambda x:javg(x,t,cum,q[0],p),bounds=(5.,t[-1]-1.),method="bounded",options={"xatol":.01})
    return float(z.x),float(z.fun)
def estimate_rf(q,p):
    fn=lambda x:hx(x,p)["Q"]-q
    if fn(0)*fn(.02)>0:raise ValueError("Measured duty is outside the 0–0.02 m²K/W model inversion range.")
    return brentq(fn,0,.02)

st.set_page_config(page_title="E04 Digital Twin",layout="wide")
st.title("E04 Shell-and-Tube Heat Exchanger — Digital Twin")
st.caption("Original CEP Model-B-type P–NTU model with tube-side Ebert–Panchal fouling.")
with st.sidebar:
    st.header("Operating inputs")
    mt=st.number_input("Crude flow through E04 (kg/s)",1.,150.,45.,.5)
    ms=st.number_input("SS4 flow (kg/s)",1.,150.,22.5,.5)
    Tti=st.number_input("Crude inlet temperature (K)",300.,600.,433.15,1.)
    Tsi=st.number_input("SS4 inlet temperature (K)",350.,700.,593.15,1.)
    horizon=st.number_input("Simulation period (days)",30,1000,365,5)
    dt=st.select_slider("Integration output step (days)",[.25,.5,1.,2.],value=.5)
    st.subheader("Economic inputs")
    ce=st.number_input("Heat value (USD/GJ)",.1,100.,8.,.5)
    cclean=st.number_input("Cleaning cost (USD)",0.,200000.,27000.,1000.)
    tclean=st.number_input("Cleaning downtime (days)",0.,60.,9.,1.)
p=P(mt=mt,ms=ms,Tti=Tti,Tsi=Tsi,ce=ce,cclean=cclean,tclean=tclean)
try:
    clean=hx(0.,p); t,rf,rows=runtraj(p,float(horizon),float(dt))
    q=np.array([x["Q"] for x in rows]); u=np.array([x["U"] for x in rows]); dp=np.array([x["dP"] for x in rows])
    tc,j=optclean(t,q,p)
except Exception as e:
    st.error(f"Calculation failed: {e}");st.stop()

tab1,tab2,tab3=st.tabs(["Prediction & Fouling","Soft Sensor","3D Deposit"])
with tab1:
    st.subheader("Calculated performance")
    a=st.columns(5)
    a[0].metric("Clean duty",f"{clean['Q']/1e6:.3f} MW")
    a[1].metric("Clean Uo",f"{clean['U']:.1f} W/m²K")
    a[2].metric("Clean tube ΔP",f"{clean['dP']/1e5:.3f} bar")
    a[3].metric("Economic interval",f"{tc:.1f} days")
    a[4].metric("Average cost rate",f"${j:,.0f}/day")
    if abs(mt-45)<1e-8 and abs(ms-22.5)<1e-8 and abs(Tti-433.15)<1e-6 and abs(Tsi-593.15)<1e-6:
        foul=hx(.002,p)
        st.subheader("Nominal report-reference verification")
        st.dataframe(pd.DataFrame([
          ["Clean duty (MW)",clean["Q"]/1e6,6.920],
          ["Clean Uo (W/m²K)",clean["U"],297.4],
          ["Clean tube ΔP (bar)",clean["dP"]/1e5,.156],
          ["Fouled duty at Rf=.002 (MW)",foul["Q"]/1e6,6.043],
          ["Fouled Uo at Rf=.002",foul["U"],188.9],
          ["Fouled tube ΔP at Rf=.002 (bar)",foul["dP"]/1e5,.226]
        ],columns=["Quantity","Calculated","Report reference"]),hide_index=True,use_container_width=True)
    else: st.info("Report-reference values are for 45/22.5 kg/s and inlet temperatures 433.15/593.15 K.")
    fig=go.Figure();fig.add_scatter(x=t,y=rf*1000,name="Rf");fig.update_layout(xaxis_title="Days",yaxis_title="Rf (10⁻³ m²K/W)",height=300);st.plotly_chart(fig,use_container_width=True)
    for key,title,ylabel,scale in [("Q","Heat duty","Duty (MW)",1e6),("U","Overall U","Uo (W/m²K)",1),("dP","Tube pressure drop","ΔP (bar)",1e5)]:
        vals={"Q":q,"U":u,"dP":dp}[key]/scale
        f=go.Figure();f.add_scatter(x=t,y=vals,name=title);f.update_layout(title=title,xaxis_title="Operating days",yaxis_title=ylabel,height=300);st.plotly_chart(f,use_container_width=True)
    f=go.Figure();f.add_scatter(x=t,y=[r["Tto"] for r in rows],name="Crude outlet");f.add_scatter(x=t,y=[r["Tso"] for r in rows],name="SS4 outlet");f.update_layout(title="Outlet temperatures",xaxis_title="Operating days",yaxis_title="Temperature (K)",height=300);st.plotly_chart(f,use_container_width=True)
    st.subheader("Cleaning count scan over selected horizon")
    scan={}
    for n in range(0,min(12,int(horizon//(tclean+5))+1)):
        seg=(horizon-n*tclean)/(n+1)
        starts=[k*seg+(k-1)*tclean for k in range(1,n+1)] if seg>0 else []
        tt=np.arange(0,horizon+.125,.25); qt=np.zeros_like(tt)
        for i,x in enumerate(tt):
            kk=max([k for k,s in enumerate(starts) if s<=x],default=-1)
            if kk>=0 and x<starts[kk]+tclean:continue
            age=x-(starts[kk]+tclean) if kk>=0 else x
            qt[i]=np.interp(age,t,q)
        loss=np.trapezoid(q[0]-qt,tt)*DAY/1e9
        scan[n]=ce*loss+cclean*n
    best=min(scan,key=scan.get)
    st.write(f"Lowest total penalty in this finite-horizon equal-spacing scan: **{best} cleanings**, ${scan[best]:,.0f}.")
    st.dataframe(pd.DataFrame({"Cleanings":list(scan),"Total penalty (USD)":list(scan.values())}),hide_index=True,use_container_width=True)
    csv=pd.DataFrame({"time_days":t,"Rf_m2K_W":rf,"duty_W":q,"Uo_W_m2K":u,"tube_dP_Pa":dp,
      "crude_outlet_K":[r["Tto"] for r in rows],"SS4_outlet_K":[r["Tso"] for r in rows],
      "deposit_mm":[r["delta"]*1000 for r in rows]}).to_csv(index=False)
    st.download_button("Download trajectory CSV",csv,"E04_trajectory.csv","text/csv")
with tab2:
    st.subheader("Physics-based soft sensor")
    st.write("Estimate tube-side fouling resistance by inverting the exchanger equations against a measured heat duty. This is a model-based estimator, not a separately trained ML model.")
    measured=st.number_input("Measured heat duty (MW)",.01,30.,float(clean["Q"]/1e6),.05)
    if st.button("Estimate Rf"):
        try:
            est_rf=estimate_rf(measured*1e6,p); est=hx(est_rf,p)
            x=st.columns(3);x[0].metric("Estimated Rf",f"{est_rf:.6f} m²K/W");x[1].metric("Deposit thickness",f"{est['delta']*1000:.3f} mm");x[2].metric("Estimated Uo",f"{est['U']:.1f} W/m²K")
        except Exception as e:st.error(str(e))
with tab3:
    st.subheader("Cylindrical tube deposit geometry")
    rf3=st.slider("Fouling resistance (m²K/W)",0.,.01,.002,.0001,format="%.4f")
    g=geom(p,rf3);theta=np.linspace(0,2*np.pi,80);z=np.linspace(0,p.L,25);th,zz=np.meshgrid(theta,z)
    fig=go.Figure()
    fig.add_surface(x=p.Do/2*np.cos(th),y=p.Do/2*np.sin(th),z=zz,opacity=.2,showscale=False,name="Tube OD")
    fig.add_surface(x=g["de"]/2*np.cos(th),y=g["de"]/2*np.sin(th),z=zz,opacity=.85,showscale=False,name="Fluid passage")
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="m",yaxis_title="m",zaxis_title="Tube length (m)"),height=500)
    st.plotly_chart(fig,use_container_width=True)
    st.write(f"Deposit thickness: **{g['delta']*1000:.3f} mm** | Effective ID: **{g['de']*1000:.3f} mm**")
st.divider()
st.caption("Scope: single shell pass, four tube passes; Sieder–Tate tube side; Kern shell side; Haaland tube friction; Ebert–Panchal tube-side fouling only. No shell-side fouling or shell-side pressure-drop model. Results are conditional on stated assumptions and are not plant-validated.")
