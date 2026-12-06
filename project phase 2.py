import numpy as np

# PHASE 2 : Quantitative Architecture Trade Study 

TOGW0, m_pay, m_empty, m_prop_ref = 6000, 300, 2100, 650
m_struct = m_empty - m_prop_ref                   
P_sh1, P_el, P_sh2 = 241.79, 12, 289.6          
P_mech1 = P_sh1 + P_el
LHV, rho_LH2, tank_idx, dh_LH2 = 120e6, 70.8, 0.63, 4.5e6
T0, p0, M0 = 231.205, 3.668, 0.318
Tt0 = T0 * (1.0 + 0.2 * M0**2)
p0t = p0 * (1.0 + 0.2 * M0**2)**3.5

# fuel budget at eta_th = 0.40 
mf_loiter, eta_ref = 2038, 0.40
mf_tot_ref = mf_loiter + 180.0 + 0.05 * mf_loiter  

# Candidate C
def fuelcell_chain(PR=12.7, lam=2.0, V_cell=0.65, eta_c=0.75, eta_e=0.75,
                   eta_elec=0.90, stages=2, T_ic=260.0, Tcath=350.0, dp=0.9, aux=15.0):
    eta_stack = V_cell / 1.254                     
    P_bus = P_sh1 / eta_elec + P_el + aux       
    Pg = P_bus
    for _ in range(100):
        mH2 = Pg * 1e3 / (eta_stack * LHV)
        mair = mH2 * 8.0 / 0.232 * lam
        prs = PR**(1.0 / stages)
        T = Tt0
        w = 0.0
        for _s in range(stages):
            w += 1005.0 * T * (prs**0.2857 - 1.0) / eta_c
            T = T_ic
        Pcomp = mair * w / 1e3
        PRe = dp * PR * p0t / p0
        Pexp = mair * 1.02 * 1005.0 * Tcath * (1.0 - PRe**-0.2857) * eta_e / 1e3
        Pg_new = P_bus + Pcomp - Pexp
        if abs(Pg_new - Pg) < 1e-9:
            break
        Pg = Pg_new
    Pf = Pg / eta_stack
    return dict(eta_stack=eta_stack, Pg=Pg, Pcomp=Pcomp, Pexp=Pexp,
                mair=mair, mH2=mH2, Pf=Pf, eta_sys=P_mech1 / Pf)

Cchain = fuelcell_chain()

cand = {
    "A": dict(name="Turbocharged LH2 piston",   eta=0.35, m_prop=700.0, T_rad=400.0, p_cath=90.0, turn=1.2,  trl=3),
    "B": dict(name="Recuperated LH2 turboshaft", eta=0.32, m_prop=750.0, T_rad=350.0, PR=8.0,    turn=20.0, trl=3),
    "C": dict(name="LH2 PEM fuel cell + electric motor", eta=round(Cchain["eta_sys"], 2), m_prop=650.0, T_rad=350.0, PR=12.7, turn=1.2, trl=2),
}

for k, c in cand.items():
    c["mf"] = mf_tot_ref * eta_ref / c["eta"]
    c["Vf"] = c["mf"] / rho_LH2
    c["m_ft"] = c["mf"] / tank_idx
    c["avail"] = TOGW0 - m_pay - m_struct - c["m_prop"]
    c["margin"] = c["avail"] - c["m_ft"]
    c["eta_min"] = (mf_tot_ref * eta_ref / tank_idx) / c["avail"]
    c["Pf"]  = P_mech1 / c["eta"]
    if k == "A":
        Q = 0.30 * c["Pf"]
    elif k == "B":
        Q = 15.0
    else:
        Q = 0.70 * (c["Pf"] - P_mech1) - c["Pf"] * 1e3 / LHV * dh_LH2 / 1e3
    c["Q"], c["UA"] = Q, Q / (c["T_rad"] - T0)
    c["PR"] = c.get("PR", c.get("p_cath", 0.0) / p0t)

keys = list(cand)
def minmax(v, hb):
    v = np.array(v, float)
    s = (v - v.min()) / (v.max() - v.min())
    return 1.0 + 4.0 * (s if hb else 1.0 - s)

S = {
    "closure": minmax([cand[k]["margin"] for k in keys], True),
    "heat":    minmax([cand[k]["UA"] for k in keys], False),
    "comp":    minmax([cand[k]["PR"] for k in keys], False),
    "turn":    minmax([cand[k]["turn"] for k in keys], False),
    "trl":     np.array([cand[k]["trl"] for k in keys], float),
}

wsets = {
    "main": dict(closure=0.35, heat=0.15, comp=0.10, turn=0.15, trl=0.25),
    "closure-heavy": dict(closure=0.45, heat=0.10, comp=0.10, turn=0.10, trl=0.25),
    "heat-heavy": dict(closure=0.30, heat=0.25, comp=0.10, turn=0.15, trl=0.20),
    "TRL-heavy": dict(closure=0.25, heat=0.10, comp=0.10, turn=0.10, trl=0.45),
    "equal": dict(closure=0.20, heat=0.20, comp=0.20, turn=0.20, trl=0.20),
}

if __name__ == "__main__":
    print(f"Tt0={Tt0:.1f} K | p0t={p0t:.3f} kPa | fuel budget @0.40 = {mf_tot_ref:.0f} kg")
    print("C chain:", {k: round(v, 3) for k, v in Cchain.items()})
    for k, c in cand.items():
        print(f"{k} | {c['name']:28s} | eta={c['eta']:.2f} | mf={c['mf']:.0f} kg | Vf={c['Vf']:.1f} m3 | "
              f"fuel+tank={c['m_ft']:.0f} kg | margin={c['margin']:+.0f} kg | eta_min={c['eta_min']:.3f} | "
              f"Q={c['Q']:.0f} kW | UA={c['UA']:.2f} kW/K | PR={c['PR']:.1f}")
    for wn, w in wsets.items():
        print(f"{wn:14s}:", {k: round(sum(w[n] * S[n][i] for n in w), 2) for i, k in enumerate(keys)})
    rng = np.random.default_rng(1)
    names = list(wsets["main"])
    Wr = rng.dirichlet(np.ones(5), 20000)
    M = np.array([[S[n][i] for n in names] for i in range(3)])
    win = np.argmax(Wr @ M.T, axis=1)
    print("Random-weight wins [%]:", {k: round(100.0 * float((win == i).mean()), 1) for i, k in enumerate(keys)})