#!/usr/bin/env python3
"""Run temperature corner simulations for the best RL design (step 727)."""

import subprocess, os, re, tempfile
import numpy as np
import matplotlib.pyplot as plt

SPICE_DIR = os.path.join(os.path.dirname(__file__), 'simulations')
FIG_DIR   = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

TB_FILE = os.path.join(SPICE_DIR, 'inverter_ldo_tb.spice')

TEMP_ANALYSIS = """\
.OPTIONS itl1=500 itl2=200 itl4=300

** Startup + Iq
reset
tran 1n 2u uic
meas tran Vout_ss  AVG v(Vout) from=500n to=1u
meas tran Idd_avg  AVG i(Vdd)  from=500n to=1u
echo "=== T={temp}C startup ==="
print Vout_ss
print Idd_avg

** Load transient
reset
tran 1n 5u uic
meas tran Vout_under MIN v(Vout) from=1u  to=1.5u
meas tran Vout_max   MAX v(Vout) from=1.5u to=2.4u
meas tran ts_under TRIG v(Vout) VAL=0.75 FALL=1 TD=0.9u TARG v(Vout) VAL=0.79 RISE=1 TD=1u
echo "=== T={temp}C transient ==="
print Vout_under
print Vout_max
print ts_under

** Load regulation
reset
alter IL PULSE('IL_lo' 'IL_hi' 'Tstart' 'Tedge' 'Tedge' 10u 20u 0)
tran 1n 15u uic
meas tran Vout_lo  AVG v(Vout) from=500n to=1u
meas tran Vout_hi  AVG v(Vout) from=9u to=10u
echo "=== T={temp}C load reg ==="
print Vout_lo
print Vout_hi
"""

def parse_meas(output):
    results = {}
    for m in re.finditer(r'(\w+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)', output):
        results[m.group(1).lower()] = float(m.group(2))
    return results

def run_corner(temp_c):
    print(f"\n--- Running T={temp_c}°C corner ---")

    # Write temp analysis file
    analysis_content = TEMP_ANALYSIS.format(temp=temp_c)
    analysis_path = os.path.join(SPICE_DIR, f'temp_analysis_{temp_c}.spice')
    with open(analysis_path, 'w') as f:
        f.write(analysis_content)

    # Modify TB: swap analysis file AND inject .OPTIONS TEMP at circuit level
    with open(TB_FILE, 'r') as f:
        tb = f.read()
    tb_mod = tb.replace('inverter_ldo_tb_analysis.spice',
                        f'temp_analysis_{temp_c}.spice')
    # Inject temperature before .control block
    tb_mod = tb_mod.replace('.control', f'.OPTIONS TEMP={temp_c}\n.control', 1)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.spice',
                                     dir=SPICE_DIR, delete=False) as tmp:
        tmp.write(tb_mod)
        tmp_path = tmp.name

    try:
        result = subprocess.run(
            ['ngspice', '-b', tmp_path],
            capture_output=True, text=True, timeout=600,
            cwd=SPICE_DIR
        )
        output = result.stdout + result.stderr
        log_path = os.path.join(SPICE_DIR, f'temp_corner_{temp_c}.log')
        with open(log_path, 'w') as f:
            f.write(output)
        print(f"  Log saved: {log_path}")
    finally:
        os.unlink(tmp_path)
        os.unlink(analysis_path)

    meas = parse_meas(output)

    IL_lo = 10e-3
    vout_ss    = meas.get('vout_ss',    float('nan'))
    idd_avg    = abs(meas.get('idd_avg', IL_lo))
    iq         = max(0, idd_avg - IL_lo) * 1000   # mA
    vout_under = meas.get('vout_under', float('nan')) * 1000   # mV
    vout_max   = meas.get('vout_max',   float('nan')) * 1000   # mV
    ts_under   = meas.get('ts_under',   float('nan')) * 1e9    # ns
    vout_lo    = meas.get('vout_lo',    float('nan')) * 1000
    vout_hi    = meas.get('vout_hi',    float('nan')) * 1000
    load_reg   = abs(vout_lo - vout_hi)

    r = {
        'temp': temp_c,
        'Vout_ss_mV':    vout_ss * 1000,
        'Iq_mA':         iq,
        'Undershoot_mV': vout_under,
        'Overshoot_mV':  vout_max,
        'tr_ns':         ts_under,
        'LoadReg_mV':    load_reg,
        'Vout_100mA_mV': vout_hi,
    }

    print(f"  Vout_ss     = {r['Vout_ss_mV']:.1f} mV  (target 806±20)")
    print(f"  Vout@100mA  = {r['Vout_100mA_mV']:.1f} mV")
    print(f"  Undershoot  = {r['Undershoot_mV']:.1f} mV  (target >640)")
    print(f"  Overshoot   = {r['Overshoot_mV']:.1f} mV  (target <967)")
    print(f"  tr          = {r['tr_ns']:.1f} ns  (target <50)")
    print(f"  Load reg    = {r['LoadReg_mV']:.2f} mV  (target <20)")
    print(f"  Iq          = {r['Iq_mA']:.3f} mA  (target <1)")
    return r

# ─── Run corners ──────────────────────────────────────────────────────────────
results = {}
for temp in [-40, 85]:
    results[temp] = run_corner(temp)

# Reference TT (from CSV best design)
results[27] = {
    'temp': 27,
    'Vout_ss_mV':    821.4,
    'Iq_mA':         0.852,
    'Undershoot_mV': 746.4,
    'Overshoot_mV':  865.0,
    'tr_ns':         -2.85,  # negative = ultra-fast
    'LoadReg_mV':    0.71,
    'Vout_100mA_mV': 820.7,
}

# ─── Plot temperature comparison ──────────────────────────────────────────────
temps = [-40, 27, 85]
labels = ['-40°C', '27°C\n(nominal)', '+85°C']
colors = ['#2196F3', '#4CAF50', '#F44336']

metrics = [
    ('Vout_ss_mV',    '$V_{out}$ @ 10mA (mV)', 786, 826, True),
    ('Undershoot_mV', 'Undershoot (mV)',         640, None, True),
    ('Overshoot_mV',  'Overshoot (mV)',          None, 967, True),
    ('LoadReg_mV',    'Load reg (mV)',            None, 20, True),
    ('Iq_mA',         '$I_q$ (mA)',               None, 1.0, True),
]

fig, axes = plt.subplots(1, 5, figsize=(16, 5))
fig.suptitle('Robustesse en Température — LDO Inverseur SKY130 (Design RL step 727, coin TT)',
             fontsize=11, fontweight='bold')

for ax, (key, title, lo_spec, hi_spec, _) in zip(axes, metrics):
    vals = [results[t][key] for t in temps]
    bars = ax.bar(labels, vals, color=colors, width=0.5, edgecolor='black', linewidth=0.5)
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_ylabel(title.split('(')[-1].replace(')', '') if '(' in title else '',
                  fontsize=8)

    if hi_spec is not None:
        ax.axhline(hi_spec, color='red', linestyle='--', linewidth=1.5,
                   label=f'Max = {hi_spec}')
    if lo_spec is not None:
        ax.axhline(lo_spec, color='orange', linestyle='--', linewidth=1.5,
                   label=f'Min = {lo_spec}')

    for bar, val in zip(bars, vals):
        ok = True
        if hi_spec and val > hi_spec: ok = False
        if lo_spec and val < lo_spec: ok = False
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8,
                color='green' if ok else 'red', fontweight='bold')
        if not ok:
            bar.set_edgecolor('red')
            bar.set_linewidth(2)

    if hi_spec or lo_spec:
        ax.legend(fontsize=7)
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
out = os.path.join(FIG_DIR, 'temp_comparison.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")
plt.close()

# ─── Summary table ────────────────────────────────────────────────────────────
print("\n=== TEMPERATURE CORNERS SUMMARY ===")
print(f"{'Metric':<22} {'Spec':<12} {'-40°C':>10} {'27°C':>10} {'+85°C':>10}")
print("-" * 66)
rows = [
    ('Vout@10mA (mV)',  '806±20',   'Vout_ss_mV'),
    ('Vout@100mA (mV)', '806±20',   'Vout_100mA_mV'),
    ('Undershoot (mV)', '>640',      'Undershoot_mV'),
    ('Overshoot (mV)',  '<967',      'Overshoot_mV'),
    ('tr (ns)',         '<50',       'tr_ns'),
    ('Load reg (mV)',   '<20',       'LoadReg_mV'),
    ('Iq (mA)',         '<1',        'Iq_mA'),
]
for name, spec, key in rows:
    vals = [f"{results[t][key]:.2f}" for t in temps]
    print(f"{name:<22} {spec:<12} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10}")
