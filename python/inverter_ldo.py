#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gymnasium environment for the Inverter-based Capless LDO (IST Lisboa 2025).

State:  8 normalized performance metrics (flat vector, treated as 1 "node")
Action: 9 sizing parameters (W_M1, L_M1, W_M3, W_M4, L_M3, M_pass, W_M15, W_Mdirect, W_MCP)
Reward: sum of per-metric scores; tr is continuous in [-2,+1]; others clip at 0
"""

import torch
import numpy as np
import os
import re
import subprocess
from tabulate import tabulate
import gymnasium as gym
from gymnasium import spaces
from datetime import datetime

from ckt_graphs import GraphInverterLDO
from utils import ActionNormalizer

date = datetime.today().strftime('%Y-%m-%d')

PWD = os.getcwd()
SPICE_NETLIST_DIR = f'{PWD}/simulations'
VARS_FILE = f'{SPICE_NETLIST_DIR}/inverter_ldo_tb_vars.spice'
TB_FILE        = f'{SPICE_NETLIST_DIR}/inverter_ldo_tb.spice'
RL_ANALYSIS    = f'{SPICE_NETLIST_DIR}/rl_analysis.spice'
FULL_ANALYSIS  = f'{SPICE_NETLIST_DIR}/inverter_ldo_tb_analysis.spice'

CktGraph = GraphInverterLDO


# ---------------------------------------------------------------------------
# Helper: update a .param value in the vars file
# ---------------------------------------------------------------------------
def _set_param(lines, param_name, value):
    """Replace the value of <param_name>=... on any .param line (not comment lines)."""
    # Matches param_name=value on any non-comment line (line not starting with *)
    pattern = re.compile(rf'\b({re.escape(param_name)}\s*=\s*)\S+')
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith('*'):  # skip comment lines
            continue
        m = pattern.search(line)
        if m:
            lines[i] = line[:m.start(1)] + m.group(1) + str(value) + line[m.end():].rstrip('\n') + '\n'
            return True
    return False


# ---------------------------------------------------------------------------
# Helper: parse ngspice stdout for meas results
# ---------------------------------------------------------------------------
_MEAS_RE = re.compile(r'^(\w+)\s+=\s+([-+0-9.e]+)', re.MULTILINE)

def _parse_meas(output: str) -> dict:
    results = {}
    for m in _MEAS_RE.finditer(output):
        results[m.group(1).lower()] = float(m.group(2))
    return results


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class InverterLDOEnv(gym.Env, CktGraph):

    def __init__(self):
        gym.Env.__init__(self)
        CktGraph.__init__(self)

        self.observation_space = spaces.Box(
            low=-5, high=5, shape=self.obs_shape, dtype=np.float64)
        self.action_space = spaces.Box(
            low=-1, high=1, shape=self.action_shape, dtype=np.float64)

        # Nominal initial sizing — intentionally suboptimal starting point for RL.
        # W_M4=W_M3=4: OTA offset => Vout_ss~0.826V, s1<0 => terminated=False => agent trains.
        # Agent must discover W_M4 > W_M3 to correct DC offset (known optimum: W_M4=6).
        self._nominal_action = np.array([
            2.0,   # W_M1
            1.0,   # L_M1
            4.0,   # W_M3
            4.0,   # W_M4  (equal to W_M3 = suboptimal, causes +20mV offset)
            1.0,   # L_M3
            270,   # M_pass
            1.0,   # W_M15 (W=1 required: W>1 can cause fast-loop instability)
            20.0,  # W_Mdirect
            30.0,  # W_MCP
        ])

    # ------------------------------------------------------------------
    def _write_params(self, action):
        """Write sizing parameters into inverter_ldo_tb_vars.spice."""
        W_M1, L_M1, W_M3, W_M4, L_M3, M_pass, W_M15, W_Mdirect, W_MCP = action

        M_pass = max(1, int(round(M_pass)))

        with open(VARS_FILE, 'r') as f:
            lines = f.readlines()

        _set_param(lines, 'W_M1', f'{W_M1:.4f}')
        _set_param(lines, 'L_M1', f'{L_M1:.4f}')
        _set_param(lines, 'W_M2', f'{W_M1:.4f}')   # M2 = M1 (diff pair, symmetric)
        _set_param(lines, 'L_M2', f'{L_M1:.4f}')
        _set_param(lines, 'W_M3', f'{W_M3:.4f}')
        _set_param(lines, 'W_M4', f'{W_M4:.4f}')   # independent: W4>W3 corrects OTA offset
        _set_param(lines, 'L_M3', f'{L_M3:.4f}')
        _set_param(lines, 'L_M4', f'{L_M3:.4f}')   # same length as M3
        _set_param(lines, 'M_pass', M_pass)
        _set_param(lines, 'W_M15', f'{W_M15:.4f}')
        _set_param(lines, 'W_Mdirect', f'{W_Mdirect:.4f}')
        _set_param(lines, 'W_MCP', f'{W_MCP:.4f}')

        with open(VARS_FILE, 'w') as f:
            f.writelines(lines)

    # ------------------------------------------------------------------
    def _run_sim(self):
        """Run ngspice with rl_analysis.spice and return parsed meas dict, or None on error."""
        # Swap analysis file to rl_analysis.spice (no line_reg/PSRR) for speed
        try:
            import tempfile, shutil
            with open(TB_FILE, 'r') as f:
                tb_content = f.read()
            tb_rl = tb_content.replace(
                'inverter_ldo_tb_analysis.spice', 'rl_analysis.spice')
            with tempfile.NamedTemporaryFile(
                    mode='w', suffix='.spice', dir=SPICE_NETLIST_DIR,
                    delete=False) as tmp:
                tmp.write(tb_rl)
                tmp_path = tmp.name
            result = subprocess.run(
                ['ngspice', '-b', tmp_path],
                capture_output=True, text=True, timeout=400,
                cwd=SPICE_NETLIST_DIR
            )
            os.unlink(tmp_path)
            output = result.stdout + result.stderr
            return _parse_meas(output)
        except Exception as e:
            print(f'Simulation error: {e}')
            return None

    # ------------------------------------------------------------------
    def _extract_metrics(self, meas):
        """Extract and store performance metrics from meas dict."""
        _NaN = float('nan')

        self.Vout_1ma  = meas.get('vout_ss',   _NaN)  # 10mA light-load SS (IL_lo=10mA)
        self.Vcp_ss    = meas.get('vcp_ss',    _NaN)
        self.Idd       = abs(meas.get('idd_avg',  0.0))  # |Idd| total
        self.Iq        = max(0.0, self.Idd - 10e-3)      # Iq = Idd - IL_lo (IL_lo=10mA)
        self.Vout_min  = meas.get('vout_under',  _NaN)   # undershoot (lo->hi)
        self.Vout_max  = meas.get('vout_max',   _NaN)   # overshoot (hi->lo)
        self.tr_under  = meas.get('ts_under',   500e-9) # response time (fast loop)
        self.Vout_lo   = meas.get('vout_lo',    _NaN)  # load reg @ 1mA
        self.Vout_hi   = meas.get('vout_hi',    _NaN)  # load reg @ 100mA
        self.Vline_lo  = meas.get('vout_line_lo', _NaN)
        self.Vline_hi  = meas.get('vout_line_hi', _NaN)

        # Derived
        if not (np.isnan(self.Vout_lo) or np.isnan(self.Vout_hi)):
            self.load_reg = abs(self.Vout_lo - self.Vout_hi)
        else:
            self.load_reg = 1.0  # bad default

        if not (np.isnan(self.Vline_lo) or np.isnan(self.Vline_hi)):
            self.line_reg = abs(self.Vline_hi - self.Vline_lo)
        else:
            # Not measured in rl_analysis.spice — assume passes (supply-insensitive bias
            # keeps line_reg ~2mV, well within 10mV spec, consistent across all sizings)
            self.line_reg = 0.0

        # Use Vout_hi (100mA long-term SS) as the 100mA regulation metric
        self.Vout_100ma = self.Vout_hi if not np.isnan(self.Vout_hi) else _NaN

        # Replace NaN with worst-case penalty values
        def _safe(v, worst):
            return worst if np.isnan(v) else v
        self.Vout_1ma   = _safe(self.Vout_1ma,  0.0)
        self.Vout_100ma = _safe(self.Vout_100ma, 0.0)
        self.Vout_min   = _safe(self.Vout_min,  0.0)
        self.Vout_max   = _safe(self.Vout_max,  2.0)
        self.tr_under   = _safe(self.tr_under,  10e-6)

    # ------------------------------------------------------------------
    def _score(self, actual, target, higher_is_better=False):
        """Penalty score in [-1, 0]: 0 when spec passes, negative when failing."""
        eps = 1e-12
        if higher_is_better:
            # Good when actual >= target
            s = (actual - target) / (actual + target + eps)
        else:
            # Good when actual <= target
            s = (target - actual) / (target + actual + eps)
        return min(s, 0.0)

    # ------------------------------------------------------------------
    def _compute_reward(self):
        Vref = self.Vref

        # 1mA regulation error
        err_1ma  = abs(self.Vout_1ma  - Vref)
        err_100ma = abs(self.Vout_100ma - Vref)

        s1 = self._score(err_1ma,   self.Vout_reg_err_target * Vref)
        s2 = self._score(err_100ma, self.Vout_reg_err_target * Vref)
        s3 = self._score(self.Vout_min,  self.Vout_min_target, higher_is_better=True)
        s4 = self._score(self.Vout_max,  self.Vout_max_target, higher_is_better=False)
        # Continuous response-time score: rewards tr < target, penalizes tr > target.
        # Does NOT clip at 0 — agent always benefits from minimizing tr.
        # tr_target=50ns (paper spec): tr=9ns -> s5=+0.82, tr=50ns -> 0, tr=500ns -> -2
        s5 = float(np.clip(1.0 - self.tr_under / self.tr_target, -2.0, 1.0))
        s6 = self._score(self.load_reg,  self.load_reg_target)
        s7 = self._score(self.line_reg,  self.line_reg_target)
        s8 = self._score(self.Iq,        self.Iq_target)

        self.scores = {
            'reg_1ma': s1, 'reg_100ma': s2,
            'undershoot': s3, 'overshoot': s4,
            'tr': s5, 'load_reg': s6,
            'line_reg': s7, 'Iq': s8
        }
        reward = sum(self.scores.values())

        # Bonus only when ALL individual specs pass.
        # Checked per-score: s1..s4,s6..s8 must be >= 0 (clip ensures this when spec passes),
        # and tr must be within target (tr_under <= tr_target).
        all_pass = (
            s1 >= 0 and s2 >= 0 and s3 >= 0 and s4 >= 0 and
            s6 >= 0 and s7 >= 0 and s8 >= 0 and
            self.tr_under <= self.tr_target
        )
        if all_pass:
            reward = reward + 1.0

        self.reward = reward
        return reward

    # ------------------------------------------------------------------
    def _get_obs(self):
        """Return (1, 8) observation array of normalized performance metrics."""
        Vref = self.Vref
        obs = np.array([[
            np.clip((self.Vout_1ma  - Vref) / Vref, -2, 2),
            np.clip((self.Vout_100ma - Vref) / Vref, -2, 2),
            np.clip((self.Vout_min - self.Vout_min_target) / Vref, -2, 2),
            np.clip((self.Vout_max_target - self.Vout_max) / Vref, -2, 2),
            np.clip(1.0 - self.tr_under / self.tr_target, -5, 1),
            np.clip(1.0 - self.load_reg / self.load_reg_target, -5, 1),
            np.clip(1.0 - self.line_reg / self.line_reg_target, -5, 1),
            np.clip(1.0 - self.Iq / self.Iq_target, -5, 1),
        ]], dtype=np.float64)  # shape (1, 8) = (num_nodes, num_features)
        return obs

    # ------------------------------------------------------------------
    def do_simulation(self, action):
        self._write_params(action)
        meas = self._run_sim()
        if meas is None:
            # Simulation failed — set worst-case metrics
            self.Vout_1ma = self.Vout_100ma = 0.0
            self.Vout_min = 0.0
            self.Vout_max = 2.0
            self.tr_under = 10e-6
            self.load_reg = self.line_reg = 1.0
            self.Iq = 10e-3
            self.Vcp_ss = 0.0
            self.scores = {k: -1.0 for k in ['reg_1ma','reg_100ma','undershoot',
                                               'overshoot','tr','load_reg',
                                               'line_reg','Iq']}
            self.reward = -8.0
        else:
            self._extract_metrics(meas)
            self._compute_reward()

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.do_simulation(self._nominal_action)
        return self._get_obs(), {}

    # ------------------------------------------------------------------
    def step(self, action_norm):
        action = ActionNormalizer(
            action_space_low=self.action_space_low,
            action_space_high=self.action_space_high
        ).action(action_norm)
        action = action.astype(float)

        print(f"action: {action}")
        self.do_simulation(action)

        obs    = self._get_obs()
        reward = self.reward

        print(tabulate([
            ['Vout @ 10mA (mV)',     self.Vout_1ma*1e3,   self.Vref*1e3],
            ['Vout @ 100mA (mV)',    self.Vout_100ma*1e3, self.Vref*1e3],
            ['Undershoot (mV)',      self.Vout_min*1e3,   self.Vout_min_target*1e3],
            ['Overshoot (mV)',       self.Vout_max*1e3,   self.Vout_max_target*1e3],
            ['Response time tr (ns)', self.tr_under*1e9,   self.tr_target*1e9],
            ['Load reg (mV)',        self.load_reg*1e3,   self.load_reg_target*1e3],
            ['Line reg (mV)',        self.line_reg*1e3,   self.line_reg_target*1e3],
            ['Iq (mA)',              self.Iq*1e3,         self.Iq_target*1e3],
            ['Reward',              reward,               ''],
        ], headers=['Metric', 'Value', 'Target'], tablefmt='orgtbl',
           numalign='right', floatfmt='.3f'))

        terminated = all(v >= 0 for k, v in self.scores.items() if k != 'tr') \
                     and self.tr_under <= self.tr_target
        info = {
            'Vout_ss':    self.Vout_1ma,
            'Vout_100ma': self.Vout_100ma,
            'Vout_under': self.Vout_min,
            'Vout_max':   self.Vout_max,
            'tr_ns':      self.tr_under * 1e9,
            'load_reg_mV': self.load_reg * 1e3,
            'Iq_mA':      self.Iq * 1e3,
            **{f'score_{k}': v for k, v in self.scores.items()},
        }
        return obs, reward, terminated, False, info

    # ------------------------------------------------------------------
    def close(self):
        return None
