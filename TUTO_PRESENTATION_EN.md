# Weekly Work Presentation
## For the supervisor

---

## 1. Project Overview

Starting from Zonghao Li's open-source code (University of Toronto) which uses:
- **ngspice** : electronics circuit simulator (SPICE)
- **Python** : RL agent (DDPG) + graph neural network (RGCN)
- **SKY130 PDK** : SkyWater open-source fabrication technology

The RL agent chooses transistor dimensions (W, L, M) for the LDO, launches an ngspice simulation, reads the results, computes a reward, and repeats until performance is optimized.

---

## 2. ngspice Results Visualization (`plot_ngspice.py`)

A Python script (`plot_ngspice.py`) that reads ngspice output files and plots 4 graphs:

**Figure 1 — DC Sweep**
- X axis: Vdd (supply voltage) from 1V to 3V
- Y axis: Vreg (output voltage)
- What we see: the regulation plateau → the LDO maintains 1.8V as long as Vdd > ~2V

**Figure 2 — Load Regulation (transient)**
- X axis: time in µs
- Y axis: Vreg in V
- Load current steps from 10µA to 10mA at t=0, then back at t=50µs
- Undershoot and overshoot are visible

**Figure 3 — Loop Gain (Tian method)**
- Bode plot: magnitude (dB) + phase (°)
- Two curves: minimum load (10µA) and maximum load (10mA)
- Used to read phase margin and crossover frequency

**Figure 4 — PSRR**
- Power Supply Rejection Ratio vs frequency
- ~-30 dB at low frequency, degrades beyond 10 MHz

---

## 3. Settling Time Measurement

### Definition
The settling time (Ts) is the time it takes for Vreg to return within ±1% of its steady-state value after a load step.

### Method
1. Identify the two steady-state voltages:
   - V_stable at max load (10mA) = **1.7736 V**
   - V_stable at min load (10µA) = **1.8036 V**
2. Find the last instant where Vreg is still outside the ±1% band
3. The next point = settling time

### Results
| Parameter | Value |
|---|---|
| Load regulation ΔV | 30.04 mV |
| Undershoot (10µA→10mA) | -501.89 mV |
| Overshoot (10mA→10µA) | +196.00 mV |
| **Ts rising step** | **11.54 µs** |
| **Ts falling step** | **27.38 µs** |

---

## 4. Full PMIC with CPU Model (`pmic_cpu_tb.spice`)

### Goal
Simulate the LDO in a realistic system context: powering a CPU with variable current consumption.

### CPU Model Used
A PWL (piecewise linear) current source reproduces the power states of a real CPU:

| Time | CPU State | Current |
|---|---|---|
| 0 → 50µs | Idle (sleep) | 0.5 mA |
| 50 → 100µs | Normal compute | 5 mA |
| 100 → 130µs | Burst (interrupt) | 10 mA |
| 130 → 200µs | Normal compute | 5 mA |
| 200 → 250µs | Idle (sleep) | 0.5 mA |

A 100 nF decoupling capacitor was added in parallel (typical on a real PCB).

### Results
- Steady state: Vreg ≈ 1.80 V → the LDO regulates correctly
- During current steps: -390 mV undershoot and +156 mV overshoot
- **Conclusion:** The LDO is fine in steady state but fast transients remain its weak point → this is exactly what the RL agent aims to optimize

---

## 5. NMOS Current Mirror (`current_mirror_tb.spice`)

### What is a Current Mirror?
A 2-transistor circuit that copies a reference current into another branch.
- **M1** (reference): diode-connected (Vgs = Vds), sets the gate voltage
- **M2** (mirror): same Vgs as M1 → reproduces the same current

It is a fundamental building block in analog circuits. In the LDO studied, M3 and M4 of the diff_pair form a PMOS current mirror.

### Simulation Performed
- Transistors: sky130_fd_pr__nfet_01v8, W=1µm, L=1µm
- Reference current: Iref = 100 µA
- DC analysis: Vout swept from 0V to 1.8V

### Results
- **Linear region** (Vout < 0.4V): Iout rises from 0 to 100µA → mirror not working properly
- **Saturation region** (Vout > 0.4V): Iout ≈ 100µA constant → mirror correctly copies Iref
- **Vdsat ≈ 0.4V**: minimum output voltage for correct mirror operation
- Slight slope in saturation = **Early effect** (finite output resistance)

---

## 6. Next Steps (rest of the internship)

- Further improve RL agent performance (reward currently at -0.14)
- Test other LDO topologies (folded cascode already present in the codebase)
- Apply the methodology to optimize current transmission in electronic boards (final internship goal)

---

## Key Files to Show

| File | Role |
|---|---|
| `python/plot_ngspice.py` | 4-curve visualization script |
| `python/simulations/pmic_cpu_tb.spice` | PMIC+CPU testbench |
| `python/simulations/current_mirror_tb.spice` | Current mirror testbench |
| `rapport_stage.tex` | LaTeX report with everything documented |
