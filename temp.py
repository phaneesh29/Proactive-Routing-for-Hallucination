import numpy as np
import matplotlib.pyplot as plt

# --- Nano Banana Engine Parameters ---
N = 8000 # rpm
R_outer2 = 0.07 # meters (70mm)
rho = 7850 # kg/m^3
nu = 0.3 # Poisson's ratio

# Convert to rad/s
omega = N * 2 * np.pi / 60

# Radial points (Path from center to edge)
r = np.linspace(0, R_outer2, 100)

# --- Analytical Equations (ANSYS Solver Logic) ---
# Hoop Stress (Tangential)
sigma_theta = ((3 + nu) / 8) * rho * omega*2 * (R_outer2 - ((1 + 3*nu) / (3 + nu)) * r*2)

# Radial Stress
sigma_r = ((3 + nu) / 8) * rho * omega*2 * (R_outer2 - r*2)

# --- Plotting (ANSYS Style) ---
plt.figure(figsize=(8, 5))
plt.plot(r*1000, sigma_theta/1e6, label='Normal Stress (Hoop) [MPa]', color='#0072C6', linewidth=2) # ANSYS Blue
plt.plot(r*1000, sigma_r/1e6, label='Normal Stress (Radial) [MPa]', color='#E67E22', linewidth=2)  # ANSYS Orange
plt.title(f'Static Structural: Stress Distribution (N={N} rpm)', fontsize=12, fontweight='bold')
plt.xlabel('Radial Position [mm]', fontsize=10)
plt.ylabel('Stress [MPa]', fontsize=10)
plt.grid(True, which='both', linestyle='--', linewidth=0.5, color='gray', alpha=0.7)
plt.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='gray')
plt.xlim(0, 70)
plt.ylim(bottom=0)
plt.tight_layout()

# Show plot
plt.show()