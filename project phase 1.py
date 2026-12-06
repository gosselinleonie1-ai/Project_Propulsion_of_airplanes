import numpy as np

# PHASE 1: MISSION REQUIREMENTS & COUPLED ASSUMPTIONS 

# 1. Parameters
X = 4
Y = 9
m_pay = 180 + 5 * X           
P_pay = 6 + 0.4 * Y              
P_aux = 2.4                        
P_elec = P_pay + P_aux            

h_ft = 72000 + 500 * X      
h_m = h_ft * 0.3048                
dT_ISA = float(Y + 3)              
t_loiter_hr = 6.0 * 24.0           

# constants
g0 = 9.80665                       
R_air = 287.053                    
gamma_air = 1.4

def isa_atmosphere(h, dT=0.0):
    if h <= 11000:
        T_std = 288.15 - 0.0065 * h
        p = 101325 * (T_std / 288.15) ** (g0 / (0.0065 * R_air))
    elif h <= 20000:
        T_std = 216.65
        p = 22632.06 * np.exp(-g0 * (h - 11000) / (R_air * T_std))
    else:
        T_std = 216.65 + 0.001 * (h - 20000)
        p = 5474.889 * (T_std / 216.65) ** (-g0 / (0.001 * R_air))
    T = T_std + dT
    rho = p / (R_air * T)
    a = np.sqrt(gamma_air * R_air * T)
    # Sutherland's law for dynamic viscosity [Pa*s]
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    return T, p, rho, a, mu

# 2. Airframe & Aerodynamic Baseline
TOGW0 = 6000                     
WS_kg = 30                       
AR = 24                         
e = 0.85                         

S = TOGW0 / WS_kg                  
b = np.sqrt(AR * S)                
c_bar = S / b                      
k = 1 / (np.pi * e * AR)           

def evaluate_flight_point(h, dT, mass, CD0, eta_p, CL=None, CL_max=None, ROC=0.0):
    T, p, rho, a, mu = isa_atmosphere(h, dT)
    W = mass * g0
    if CL is not None:
        V = np.sqrt(2.0 * W / (rho * S * CL))
    else:
        V_stall = np.sqrt(2.0 * W / (rho * S * CL_max))
        V = 1.2 * V_stall
        CL = 2.0 * W / (rho * V**2 * S)

    CD = CD0 + k * CL**2
    D = 0.5 * rho * V**2 * S * CD
    F_req = D + W * (ROC / V)
    P_thrust = F_req * V
    P_shaft = P_thrust / eta_p
    Re = rho * V * c_bar / mu

    return {
        "T_K": T,
        "P_kPa": p / 1e3,
        "rho_kgm3": rho,
        "V_ms": V,
        "Mach": V / a,
        "CL": CL,
        "CD": CD,
        "L_D": CL / CD,
        "Re": Re,
        "F_req_kN": F_req / 1e3,
        "P_thrust_kW": P_thrust / 1e3,
        "P_shaft_kW": P_shaft / 1e3,
        "P_elec_kW": P_elec,
    }

# Point 1: Start-of-Loiter (74,000 ft, ISA+12 K, 97% TOGW0)
pt1 = evaluate_flight_point(h_m, dT_ISA, 0.97 * TOGW0, CD0=0.022, eta_p=0.85, CL=1.10, ROC=0.0)

# Point 2: Sea-Level Climb Pinch (0 ft, ISA+12 K, 100% TOGW0, ROC = 2.5 m/s)
pt2 = evaluate_flight_point(0.0, dT_ISA, 1.00 * TOGW0, CD0=0.028, eta_p=0.70, CL_max=1.50, ROC=2.5)

if __name__ == "__main__":
    print(f"Geometry: S = {S:.1f} m^2, b = {b:.2f} m, c_bar = {c_bar:.2f} m")
    print(f"(L/D)_max at loiter = {0.5 / np.sqrt(k * 0.022):.2f}\n")
    for label, res in [("Point 1 (Loiter)", pt1), ("Point 2 (SL Climb)", pt2)]:
        print(f"--- {label} ---")
        for key, val in res.items():
            if key == "Re":
                print(f"  {key:12s}: {val:.2e}")
            else:
                print(f"  {key:12s}: {val:.3f}")