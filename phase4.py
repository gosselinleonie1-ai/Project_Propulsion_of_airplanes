import numpy as np
import matplotlib.pyplot as plt

T0 = 231.205         
p0 = 3667.96   
M0 = 0.318           
gamma = 1.4         
R = 287.053          
cp = 1005.0         

a0 = np.sqrt(gamma * R * T0)   
V0 = M0 * a0                   
rho0 = p0 / (R * T0)           
q0 = 0.5 * rho0 * V0**2       
S_aile = 200.0               

Q_rad = 351.3e3      
m_H2 = 5.81e-3      
m_air = 0.398        
P_exp = 54.3e3       

T_cool = 350.0       
Tt0 = T0 * (1 + 0.2 * M0**2)              
pt0 = p0 * (1 + 0.2 * M0**2)**3.5       
eps = 0.65           

dT_air = eps * (T_cool - Tt0)           
m_rad = Q_rad / (cp * dT_air)             

def calcul_radiateur(A_f, K_core=4.0):
    rho_f = p0 / (R * Tt0)
    V_f = m_rad / (rho_f * A_f)         
    
    dp_tot = K_core * 0.5 * rho_f * V_f**2 + 0.15 * q0
    pt_sortie = pt0 - dp_tot
    
    if pt_sortie > p0:
        T_sortie = Tt0 + dT_air
        V_e = np.sqrt(2 * cp * T_sortie * (1 - (p0 / pt_sortie)**0.2857))
    else:
        V_e = 0.0
        
    D_rad = m_rad * (V0 - V_e)          
    CD_rad = D_rad / (q0 * S_aile)        
    return V_f, D_rad, CD_rad

print("Radiator results (A_f = 3.0 m2)")
for K in [2.0, 4.0, 8.0]:
    Vf, D, CD = calcul_radiateur(A_f=3.0, K_core=K)
    print(f"K_core = {K:.0f} -> V_f = {Vf:.1f} m/s | Drag D_rad = {D:.0f} N | CD_cool = {CD + 0.0005:.4f}")

m_H2_fin = 2.88e-3   
h_fg = 0.446e6      
Q_max_tolere = m_H2_fin * h_fg   

epaisseur = 0.072 
S_tank = 75.0    
dT_tank = 231.2 - 20.3  
k_mousse = 0.025    

Q_fuite_mousse = k_mousse * S_tank * dT_tank / epaisseur
k_eff_requis = Q_max_tolere * epaisseur / (S_tank * dT_tank)

print("\nLH2 Tank insulation")
print(f"Maximum heat tolerated at the end of the flight : {Q_max_tolere/1e3:.2f} kW")
print(f"Leak : {Q_fuite_mousse/1e3:.2f} kW (too high -> requires a vacuum)")
print(f"Maximum required conductivity : {k_eff_requis:.4f} W/(m.K)")

m_eau = m_H2 * (18.015 / 2.016)         
m_total_echap = m_air + m_H2             
chaleur_latente_eau = m_eau * 2.834e6   

print("Turbine icing risk")
print(f"Total exhaust flow rate : {m_total_echap:.3f} kg/s (of which {m_eau*1e3:.1f} g/s of water)")
print(f"Latent heat of freezing of water : {chaleur_latente_eau/1e3:.0f} kW (vs {P_exp/1e3:.1f} kW produced by the turbine)")

surfaces = np.linspace(1.6, 6.0, 100)
plt.figure(figsize=(7, 4))

for K, couleur, nom in [(2.0, "green", "K_core = 2"), (4.0, "blue", "K_core = 4 (base)"), (8.0, "red", "K_core = 8")]:
    trainees = [calcul_radiateur(A, K_core=K)[1] for A in surfaces]
    plt.plot(surfaces, trainees, color=couleur, label=nom)

plt.axhline(156, color="black", linestyle="--", label="Limit Phase 1 (156 N)")
plt.scatter([3.0], [calcul_radiateur(3.0, 4.0)[1]], color="gold", edgecolor="black", s=100, zorder=5, label="Choosed point (3.0 m²)")
plt.xlabel("Radiator surface A_f [m²]")
plt.ylabel("Cooling trail D_rad [N]")
plt.title("Radiator drag")
plt.ylim(-30, 480)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("phase4.png", dpi=150)

# === APPENDIX: SENSITIVITY AUDIT ON LOSS & EFFICIENCY ASSUMPTIONS ===
T0, p0, M0 = 231.205, 3667.96, 0.318
gamma, cp = 1.4, 1005.0
Tt0 = T0 * (1 + 0.5 * (gamma - 1) * M0**2)
pt0 = p0 * (1 + 0.5 * (gamma - 1) * M0**2)**(gamma / (gamma - 1))

Psh1, Pel, Paux, eta_elec = 241.79e3, 12.0e3, 15.0e3, 0.90
P_bus = Psh1 / eta_elec + Pel + Paux
V_cell, LHV = 0.65, 120e6
eta_stack = V_cell / 1.254
Pcath, Tcath, Tic, F_eq = 50.0e3, 350.0, 260.0, 2121.0
stoich = 0.3982 / (361.1e3 / (eta_stack * LHV))

def sensitivity_case(pi_d, dp_ic, dp_after, dp_stack, eta_c, eta_e):
    pt1 = pt0 * pi_d
    PR_st = (Pcath / (pt1 * (1 - dp_ic) * (1 - dp_after)))**0.5
    Tt23 = Tt0 * (1 + (PR_st**((gamma - 1) / gamma) - 1) / eta_c)
    Tt3 = Tic * (1 + (PR_st**((gamma - 1) / gamma) - 1) / eta_c)
    pt4 = Pcath * (1 - dp_stack)
    pt5 = 3851.0
    w_comp = cp * ((Tt23 - Tt0) + (Tt3 - Tic))
    gam_mix, cp_mix = 1.383, 1034.0
    Tt5 = Tcath * (1 - eta_e * (1 - (pt5 / pt4)**((gam_mix - 1) / gam_mix)))
    w_exp = cp_mix * (Tcath - Tt5) * (1 + 1 / stoich)
    m_air = P_bus / (eta_stack * LHV / stoich - (w_comp - w_exp))
    m_H2 = m_air / stoich
    Pg = eta_stack * m_H2 * LHV
    eta_sys = (Psh1 + Pel) / (m_H2 * LHV)
    Fs = F_eq / m_air
    TSFC = (m_H2 * 1e6) / F_eq
    return Pg / 1e3, m_H2 * 1e3, eta_sys, Fs, TSFC

base = sensitivity_case(0.97, 0.02, 0.02, 0.10, 0.75, 0.75)
no_dp = sensitivity_case(1.00, 0.00, 0.00, 0.00, 0.75, 0.75)
ideal = sensitivity_case(1.00, 0.00, 0.00, 0.00, 1.00, 1.00)

for label, res in [("Baseline", base), ("No pressure losses", no_dp), ("Ideal turbomachinery", ideal)]:
    err_fs = (res[3] - base[3]) / base[3] * 100
    err_tsfc = (res[4] - base[4]) / base[4] * 100
    print(f"{label:22s} | Pg={res[0]:.1f} kW | mH2={res[1]:.2f} g/s | eta={res[2]:.3f} | Fs={res[3]:.0f} ({err_fs:+.2f}%) | TSFC={res[4]:.3f} ({err_tsfc:+.2f}%)")
