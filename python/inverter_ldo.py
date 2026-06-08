#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gymnasium environment for the Inverter-based Capless LDO (IST Lisboa 2025).

State:  8 normalized performance metrics (flat vector, treated as 1 "node")
Action: 8 sizing parameters (W_M1, L_M1, W_M3, L_M3, M_pass, W_M15, W_Mdirect, W_MCP)
Reward: sum of per-metric penalty scores in [-1, 0]; bonus when all specs pass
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
TB_FILE   = f'{SPICE_NETLIST_DIR}/inverter_ldo_tb.spice'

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

        # Nominal initial sizing
        self._nominal_action = np.array([
            2.0,   # W_M1
            1.0,   # L_M1
            4.0,   # W_M3
            1.0,   # L_M3
            270,   # M_pass
            4.0,   # W_M15
            5.0,   # W_Mdirect
            20.0,  # W_MCP
        ])

    # ------------------------------------------------------------------
    def _write_params(self, action):
        """Write sizing parameters into inverter_ldo_tb_vars.spice."""
        W_M1, L_M1, W_M3, L_M3, M_pass, W_M15, W_Mdirect, W_MCP = action

        M_pass = max(1, int(round(M_pass)))

        with open(VARS_FILE, 'r') as f:
            lines = f.readlines()

        _set_param(lines, 'W_M1', f'{W_M1:.4f}')
        _set_param(lines, 'L_M1', f'{L_M1:.4f}')
        _set_param(lines, 'W_M2', f'{W_M1:.4f}')   # M2 = M1 (diff pair)
        _set_param(lines, 'L_M2', f'{L_M1:.4f}')
        _set_param(lines, 'W_M3', f'{W_M3:.4f}')
        _set_param(lines, 'L_M3', f'{L_M3:.4f}')
        _set_param(lines, 'W_M4', f'{W_M3:.4f}')   # M4 = M3 (active load)
        _set_param(lines, 'L_M4', f'{L_M3:.4f}')
        _set_param(lines, 'M_pass', M_pass)
        _set_param(lines, 'W_M15', f'{W_M15:.4f}')
        _set_param(lines, 'W_Mdirect', f'{W_Mdirect:.4f}')
        _set_param(lines, 'W_MCP', f'{W_MCP:.4f}')

        with open(VARS_FILE, 'w') as f:
            f.writelines(lines)

    # ------------------------------------------------------------------
    def _run_sim(self):
        """Run ngspice and return parsed meas dict, or None on error."""
        try:
            result = subprocess.run(
                ['ngspice', '-b', TB_FILE],
                capture_output=True, text=True, timeout=300,
                cwd=SPICE_NETLIST_DIR
            )
            output = result.stdout + result.stderr
            return _parse_meas(output)
        except Exception as e:
            print(f'Simulation error: {e}')
            return None

    # ------------------------------------------------------------------
    def _extract_metrics(self, meas):
        """Extract and store performance metrics from meas dict."""
        _NaN = float('nan')

        self.Vout_1ma  = meas.get('vout_ss',   _NaN)  # 1mA light-load SS
        self.Vcp_ss    = meas.get('vcp_ss',    _NaN)
        self.Idd       = abs(meas.get('idd_avg',  0.0))  # |Idd| total
        self.Iq        = max(0.0, self.Idd - 1e-3)       # Iq = Idd - IL_lo
        self.Vout_min  = meas.get('vout_min',   _NaN)  # undershoot
        self.Vout_max  = meas.get('vout_max',   _NaN)  # overshoot
        self.ts_under  = meas.get('ts_under',   500e-9) # recovery time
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
            self.line_reg = 1.0

        # Use Vout_hi (100mA long-term SS) as the 100mA regulation metric
        self.Vout_100ma = self.Vout_hi if not np.isnan(self.Vout_hi) else _NaN

        # Replace NaN with worst-case penalty values
        def _safe(v, worst):
            return worst if np.isnan(v) else v
        self.Vout_1ma   = _safe(self.Vout_1ma,  0.0)
        self.Vout_100ma = _safe(self.Vout_100ma, 0.0)
        self.Vout_min   = _safe(self.Vout_min,  0.0)
        self.Vout_max   = _safe(self.Vout_max,  2.0)
        self.ts_under   = _safe(self.ts_under,  10e-6)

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
        s5 = self._score(self.ts_under,  self.ts_target)
        s6 = self._score(self.load_reg,  self.load_reg_target)
        s7 = self._score(self.line_reg,  self.line_reg_target)
        s8 = self._score(self.Iq,        self.Iq_target)

        self.scores = {
            'reg_1ma': s1, 'reg_100ma': s2,
            'undershoot': s3, 'overshoot': s4,
            'recovery': s5, 'load_reg': s6,
            'line_reg': s7, 'Iq': s8
        }
        reward = sum(self.scores.values())

        # Bonus when all specs pass
        if reward >= 0:
            reward = reward + 1.0  # small positive bonus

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
            np.clip(1.0 - self.ts_under / self.ts_target, -5, 1),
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
            self.ts_under = 10e-6
            self.load_reg = self.line_reg = 1.0
            self.Iq = 10e-3
            self.Vcp_ss = 0.0
            self.scores = {k: -1.0 for k in ['reg_1ma','reg_100ma','undershoot',
                                               'overshoot','recovery','load_reg',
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
            ['Vout @ 1mA (mV)',      self.Vout_1ma*1e3,   self.Vref*1e3],
            ['Vout @ 100mA (mV)',    self.Vout_100ma*1e3, self.Vref*1e3],
            ['Undershoot (mV)',      self.Vout_min*1e3,   self.Vout_min_target*1e3],
            ['Overshoot (mV)',       self.Vout_max*1e3,   self.Vout_max_target*1e3],
            ['Recovery ts (ns)',     self.ts_under*1e9,   self.ts_target*1e9],
            ['Load reg (mV)',        self.load_reg*1e3,   self.load_reg_target*1e3],
            ['Line reg (mV)',        self.line_reg*1e3,   self.line_reg_target*1e3],
            ['Iq (mA)',              self.Iq*1e3,         self.Iq_target*1e3],
            ['Reward',              reward,               ''],
        ], headers=['Metric', 'Value', 'Target'], tablefmt='orgtbl',
           numalign='right', floatfmt='.3f'))

        terminated = reward >= 0
        return obs, reward, terminated, False, {}

    # ------------------------------------------------------------------
    def close(self):
        return None
