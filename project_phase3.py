import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T0, p0, M0 = 231.205, 3667.96, 0.318
gamma, R, cp = 1.4, 287.053, 1005.0
a0 = np.sqrt(gamma * R * T0)
V0 = M0 * a0
rho0 = p0 / (R * T0)

P_SH1, P_EL, P_SH2, P_AUX = 241.79e3, 12.0e3, 289.60e3, 15.0e3
ETA_ELEC, ETA_PROP = 0.90, 0.85
LHV, RHO_LH2, TANK_IDX = 120e6, 70.8, 0.63


def eval_cycle(p_cath=50e3, T_cath=350.0, lam=2.0, V_cell=0.65, eta_c=0.75, eta_e=0.75,
               T_ic=260.0, pi_d=0.97, dp_ic=0.02, dp_after=0.02, dp_stack=0.10,
               fl_p0=p0, fl_T0=T0, fl_V0=V0, P_sh=P_SH1):
    a_fl = np.sqrt(gamma * R * fl_T0)
    M_fl = fl_V0 / a_fl
    Tt = fl_T0 * (1.0 + 0.2 * M_fl**2)
    pt = fl_p0 * (1.0 + 0.2 * M_fl**2)**3.5
    pt1 = pi_d * pt
    p3 = p_cath / (1.0 - dp_after)
    PRt = p3 / pt1

    if PRt > 1.3:
        stages = 2
        r = np.sqrt(p3 / (pt1 * (1.0 - dp_ic)))
        use_exp = True
    else:
        stages = 1
        r = PRt
        use_exp = False

    eta_stack = V_cell / 1.254
    P_bus = P_sh / ETA_ELEC + P_EL + P_AUX
    Pg = P_bus * 1.15

    for _ in range(100):
        mH2 = Pg / (eta_stack * LHV)
        mair = lam * mH2 * (31.998 / (2.0 * 2.016)) / 0.2314
        Tt23 = Tt * (1.0 + (r**0.2857 - 1.0) / eta_c)
        pt23 = pt1 * r

        if stages == 2:
            Tt25 = T_ic
            pt25 = pt23 * (1.0 - dp_ic)
            Tt3 = Tt25 * (1.0 + (r**0.2857 - 1.0) / eta_c)
            pt3 = pt25 * r
            P_comp = mair * cp * ((Tt23 - Tt) + (Tt3 - Tt25))
            Q_ic = mair * cp * max(Tt23 - T_ic, 0.0)
        else:
            Tt25, pt25 = Tt23, pt23
            Tt3, pt3 = Tt23, pt23
            P_comp = mair * cp * (Tt23 - Tt)
            Q_ic = 0.0

        Q_after = mair * cp * (Tt3 - T_cath)
        p4 = (1.0 - dp_stack) * p_cath
        m_ex = mair + mH2
        p5 = 1.05 * fl_p0

        if use_exp and p4 > p5:
            cp_g = 1.03 * cp
            gam_g = cp_g / (cp_g - R)
            Tt5 = T_cath * (1.0 - eta_e * (1.0 - (p4 / p5)**(-(gam_g - 1.0) / gam_g)))
            P_exp = m_ex * cp_g * (T_cath - Tt5)
        else:
            Tt5, P_exp, p5 = T_cath, 0.0, p4

        Pg_new = P_bus + P_comp - P_exp
        if abs(Pg_new - Pg) < 1e-6:
            Pg = Pg_new
            break
        Pg = Pg_new

    Pf = Pg / eta_stack
    eta_sys = (P_sh + P_EL) / Pf
    F_eq = ETA_PROP * P_sh / fl_V0
    Fs = F_eq / mair
    TSFC = mH2 * 1e6 / F_eq
    Q_stack = Pf - Pg
    Q_chain = P_sh / ETA_ELEC - P_sh
    Q_LH2 = mH2 * 4.5e6
    Q_rad = max(Q_stack + Q_chain + P_AUX - Q_LH2, 1.0)
    UA = Q_rad / (T_cath - fl_T0)
    T9 = Tt5 * (fl_p0 / p5)**0.2857 if use_exp and p5 > fl_p0 else Tt5

    stations = [
        ("0", "Free stream", Tt, pt, mair),
        ("1", "Intake exit", Tt, pt1, mair),
        ("2.3", "LPC exit", Tt23, pt23, mair),
        ("2.5", "Intercooler exit", Tt25, pt25, mair),
        ("3", "HPC exit", Tt3, pt3, mair),
        ("3.5", "Aftercooler exit = cathode in", T_cath, p_cath, mair),
        ("4", "Cathode exit = expander in", T_cath, p4, m_ex),
        ("5", "Expander exit", Tt5, p5, m_ex),
        ("9", "Nozzle exit", T9, fl_p0, m_ex),
    ]

    return dict(
        Pg=Pg, Pf=Pf, eta_sys=eta_sys, mH2=mH2, mair=mair,
        P_comp=P_comp, P_exp=P_exp, F_eq=F_eq, Fs=Fs, TSFC=TSFC,
        Q_rad=Q_rad, UA_rad=UA, r=r, PRt=PRt, stations=stations
    )


def nozzle_exit(d1):
    T5, p5 = d1["stations"][-2][2], d1["stations"][-2][3]
    T9, p9 = d1["stations"][-1][2], d1["stations"][-1][3]
    cp_g = 1.03 * cp
    V9 = np.sqrt(2.0 * cp_g * max(T5 - T9, 0.0))
    A9 = d1["stations"][-1][4] / ((p9 / (R * T9)) * V9)
    return V9, A9


def mission(d1, AR=24.0, CD0=0.022, tank_idx=TANK_IDX, climb=180.0):
    k = 1.0 / (np.pi * 0.85 * AR)
    LD = 1.10 / (CD0 + k * 1.10**2)
    c_pwr = (9.80665**1.5 * np.sqrt(2.0 / (rho0 * 200.0 * 1.10))) / LD

    m = 0.97 * 6000.0
    dt = 600.0
    mf = 0.0

    for _ in range(int(144 * 3600 / dt)):
        P_sh = c_pwr * (m**1.5) / ETA_PROP
        load_ratio = np.clip(P_sh / P_SH1, 0.0, 1.0)
        V_c = np.clip(0.650 + 0.125 * (1.0 - load_ratio), 0.650, 0.775)
        mH2 = eval_cycle(V_cell=V_c, P_sh=P_sh)["mH2"]
        mf += mH2 * dt
        m -= mH2 * dt

    mf_tot = mf + climb + 0.05 * mf
    m_prop = 1.15 * (d1["Pg"] / 3000.0 + 40.0 + 60.0 + 150.0 * d1["Q_rad"] / 277e3 + 40.0 + 60.0 + 30.0 + 60.0)
    avail = 6000.0 - 300.0 - 1450.0 - m_prop
    V_tank = mf_tot / RHO_LH2 / 0.95 * 1.15

    return dict(
        loiter=mf,
        total=mf_tot,
        fuel_tank=mf_tot / tank_idx,
        m_prop=m_prop,
        avail=avail,
        margin=avail - mf_tot / tank_idx,
        Vf=mf_tot / RHO_LH2,
        V_tank=V_tank,
    )


def _draw_ts_axis(ax, d1, curved=True):
    st = {s[0]: s for s in d1["stations"]}
    T = lambda k: st[k][2]
    p = lambda k: st[k][3]
    s_of = lambda Tx, px: (cp * np.log(Tx / T0) - R * np.log(px / p0)) / 1000.0

    def poly(k1, k2, n=35):
        ps = np.geomspace(p(k1), p(k2), n)
        ex = np.log(T(k2) / T(k1)) / np.log(p(k2) / p(k1))
        Ts = T(k1) * (ps / p(k1))**ex
        return [s_of(a, b) for a, b in zip(Ts, ps)], Ts

    def lin(k1, k2, n=25):
        Ts = np.linspace(T(k1), T(k2), n)
        ps = np.linspace(p(k1), p(k2), n)
        return [s_of(a, b) for a, b in zip(Ts, ps)], Ts

    if curved:
        Tg = np.linspace(200, 480, 60)
        for pp, lab in ((p0, "p0"), (p("3"), "p3")):
            ax.plot([s_of(t, pp) for t in Tg], Tg, color="0.82", lw=0.9)
            ax.text(s_of(470, pp), 474, lab, fontsize=8, color="0.45", ha="center")

        ax.plot([0, 0], [T0, T("0")], "k:", lw=1)
        ax.plot([s_of(T("0"), p("0")), s_of(T("1"), p("1"))], [T("0"), T("1")], "k-", lw=1.6)
        for (a, b), col in ((("1", "2.3"), "b"), (("2.5", "3"), "b"), (("4", "5"), "m")):
            x, y = poly(a, b)
            ax.plot(x, y, col + "-", lw=1.8)
        for (a, b) in (("2.3", "2.5"), ("3", "3.5")):
            x, y = lin(a, b)
            ax.plot(x, y, "g-", lw=1.8)
        ax.plot([s_of(T("3.5"), p("3.5")), s_of(T("4"), p("4"))], [T("3.5"), T("4")], "r-", lw=2)
        ps9 = np.geomspace(p("5"), p("9"), 20)
        ax.plot(
            [s_of(T("5") * (q_ / p("5"))**0.2857, q_) for q_ in ps9],
            [T("5") * (q_ / p("5"))**0.2857 for q_ in ps9],
            "k-", lw=1.6
        )
        Tr = np.linspace(T("9"), T0, 20)
        ax.plot([s_of(t, p0) for t in Tr], Tr, "k--", lw=1)
    else:
        ax.plot([0, 0], [T0, T("0")], "k:", lw=1)
        ax.plot([s_of(T("0"), p("0")), s_of(T("1"), p("1"))], [T("0"), T("1")],
                 "o-", color="tab:blue", lw=1.8, ms=4.5)
        for (a, b) in (("1", "2.3"), ("2.5", "3"), ("4", "5")):
            x, y = poly(a, b)
            ax.plot(x, y, "o-", color="tab:blue", lw=1.8, ms=4.5, markevery=[0, -1])
        for (a, b) in (("2.3", "2.5"), ("3", "3.5"), ("3.5", "4")):
            x, y = lin(a, b)
            ax.plot(x, y, "o-", color="tab:blue", lw=1.8, ms=4.5, markevery=[0, -1])
        ps9 = np.geomspace(p("5"), p("9"), 20)
        ax.plot(
            [s_of(T("5") * (q_ / p("5"))**0.2857, q_) for q_ in ps9],
            [T("5") * (q_ / p("5"))**0.2857 for q_ in ps9],
            "o-", color="tab:blue", lw=1.8, ms=4.5, markevery=[0, -1]
        )

    offsets = {
        "0": (-12, -12),
        "1": (6, -3),
        "2.3": (6, 4),
        "2.5": (6, -4),
        "3": (0, 7),
        "3.5": (-26, 6),
        "4": (6, 6),
        "5": (-24 if curved else 7, 5 if curved else 3),
        "9": (6 if curved else 7, -10),
    }

    for k in st:
        xk = s_of(T(k), p(k)) if k != "0" else 0.0
        yk = T(k) if k != "0" else T0
        dx, dy = offsets.get(k, (5, 4))
        ax.plot(xk, yk, "ko" if curved else "o", color=None if curved else "tab:blue", ms=4.5)
        ax.annotate(k, (xk, yk), textcoords="offset points", xytext=(dx, dy), fontsize=9, weight="bold")

    ax.margins(x=0.10, y=0.10)
    ax.set_xlabel("s − s0 [kJ/(kg·K)]")
    ax.set_ylabel("Tt [K]")
    ax.grid(alpha=0.25)


def ts_curved(d1, fname):
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    _draw_ts_axis(ax, d1, curved=True)
    ax.set_title("T–s diagram (Candidate C, Point 1)")
    ax.text(
        0.02, 0.98,
        "blue: compressors / green: intercooler/aftercooler / red: cathode\nmagenta: expander",
        transform=ax.transAxes, fontsize=8, va="top"
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def _draw_carpet_axis(ax, d1):
    lam_vals = [1.5, 2.0, 2.5, 3.0]
    vc_vals = [0.60, 0.63, 0.65, 0.68, 0.70, 0.72]

    for lam in lam_vals:
        xs = [eval_cycle(p_cath=50e3, lam=lam, V_cell=vc)["Fs"] for vc in vc_vals]
        ys = [eval_cycle(p_cath=50e3, lam=lam, V_cell=vc)["TSFC"] for vc in vc_vals]
        ax.plot(xs, ys, "o-", lw=1.6, ms=4.5, label=f"lambda={lam:.1f}")

    ax.plot(d1["Fs"], d1["TSFC"], "ro", ms=9, zorder=5, label="Design (50 kPa, lam=2)")
    ax.margins(x=0.06, y=0.08)
    ax.set_xlabel("Fs [N·s/kg]")
    ax.set_ylabel("TSFC [mg/(N·s)]")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)


def carpet_plot(d1, fname):
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    _draw_carpet_axis(ax, d1)
    ax.set_title("Carpet Plot: Specific Thrust vs TSFC (Candidate C, Point 1)")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def make_phase3_summary(d1, fname):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    _draw_ts_axis(ax1, d1, curved=False)
    ax1.set_title("T-s Diagram (Candidate C, Point 1)")

    _draw_carpet_axis(ax2, d1)
    ax2.set_title("Carpet Plot: Specific Thrust vs TSFC")

    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    d1 = eval_cycle()

    print("=== STATION STATE TABLE (POINT 1: 74,000 ft, ISA+12 K) ===")
    for sid, desc, Tt, Pt, mdot in d1["stations"]:
        print(f"{sid:<4} | {desc:<32} | Tt={Tt:6.1f} K | Pt={Pt/1e3:6.3f} kPa | m={mdot:6.4f} kg/s")

    print(
        f"\neta_sys={d1['eta_sys']:.3f}, Pg={d1['Pg']/1e3:.1f} kW, "
        f"mH2={d1['mH2']*1e3:.2f} g/s, mair={d1['mair']:.3f} kg/s"
    )
    print(
        f"Fs={d1['Fs']:.0f} N*s/kg, TSFC={d1['TSFC']:.3f} mg/(N*s), "
        f"Q_rad={d1['Q_rad']/1e3:.1f} kW, UA={d1['UA_rad']/1e3:.2f} kW/K"
    )

    A0 = d1["mair"] / (rho0 * V0)
    A2 = d1["mair"] / (rho0 * 0.5 * a0)
    V9, A9 = nozzle_exit(d1)
    D2 = np.sqrt(4.0 * A2 / (np.pi * (1.0 - 0.4**2)))
    print(f"\nAreas: A0={A0:.4f} m2, A2={A2:.4f} m2 (D2={D2:.3f} m), A9={A9:.4f} m2 (V9={V9:.1f} m/s)")

    m = mission(d1)
    print(
        f"\nMission: loiter={m['loiter']:.0f} kg, total_mf={m['total']:.0f} kg, "
        f"fuel+tank={m['fuel_tank']:.0f} kg (margin={m['margin']:+.0f} kg, "
        f"Vf={m['Vf']:.1f} m3, V_tank={m['V_tank']:.1f} m3)"
    )

    ts_curved(d1, os.path.join(out, "fig_ts_curved.png"))
    carpet_plot(d1, os.path.join(out, "fig_carpet.png"))
    make_phase3_summary(d1, os.path.join(out, "phase3.png"))
  