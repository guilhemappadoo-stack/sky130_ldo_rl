#!/usr/bin/env python3
"""
Dashboard web pour suivre l'entraînement RL en temps réel.
Accès : http://<ip-machine>:8080
"""

import http.server
import pandas as pd
import numpy as np
import json
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), 'suivi_stage.csv')
PORT = 8080

HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="30">
<title>LDO RL Training Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  body { font-family: monospace; background: #1a1a2e; color: #eee; margin: 0; padding: 20px; }
  h1 { color: #00d4ff; text-align: center; margin-bottom: 5px; }
  .subtitle { text-align: center; color: #888; margin-bottom: 30px; font-size: 0.9em; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 30px; }
  .card { background: #16213e; border-radius: 10px; padding: 20px; text-align: center; border: 1px solid #0f3460; }
  .card .label { font-size: 0.8em; color: #888; margin-bottom: 8px; }
  .card .value { font-size: 1.8em; font-weight: bold; }
  .good { color: #00ff88; }
  .bad  { color: #ff4757; }
  .neutral { color: #00d4ff; }
  .chart-box { background: #16213e; border-radius: 10px; padding: 20px; margin-bottom: 20px; border: 1px solid #0f3460; }
  .chart-box h2 { color: #00d4ff; margin-top: 0; font-size: 1em; }
  .specs { background: #16213e; border-radius: 10px; padding: 20px; border: 1px solid #0f3460; }
  .specs h2 { color: #00d4ff; margin-top: 0; font-size: 1em; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85em; }
  th { color: #888; text-align: left; padding: 6px 10px; border-bottom: 1px solid #0f3460; }
  td { padding: 6px 10px; }
  tr:hover { background: #0f3460; }
  .ok { color: #00ff88; } .ko { color: #ff4757; }
  .refresh { text-align: center; color: #555; font-size: 0.75em; margin-top: 20px; }
</style>
</head>
<body>
<h1>LDO RL Training Dashboard</h1>
<div class="subtitle">Inverter-based Capless LDO — SKY130 — DDPG+MLP &nbsp;|&nbsp; Rafraîchissement toutes les 30s</div>

<div class="grid">
  <div class="card">
    <div class="label">Steps simulés</div>
    <div class="value neutral">__STEPS__ / 10000</div>
  </div>
  <div class="card">
    <div class="label">Meilleur reward</div>
    <div class="value __BEST_CLASS__">__BEST__</div>
  </div>
  <div class="card">
    <div class="label">Reward (50 derniers)</div>
    <div class="value __MOY_CLASS__">__MOY50__</div>
  </div>
  <div class="card">
    <div class="label">Dernier reward</div>
    <div class="value __LAST_CLASS__">__LAST__</div>
  </div>
</div>

<div class="chart-box">
  <h2>Reward par step</h2>
  <canvas id="rewardChart" height="80"></canvas>
</div>

<div class="specs">
  <h2>Meilleur design trouvé (step __BEST_STEP__)</h2>
  <table>
    <tr><th>Métrique</th><th>Valeur</th><th>Cible</th><th>OK ?</th></tr>
    __SPECS_ROWS__
  </table>
</div>

<div class="refresh">Dernière mise à jour : __TIME__ &nbsp;|&nbsp; Rafraîchissement auto toutes les 30s</div>

<script>
const steps = __STEPS_DATA__;
const rewards = __REWARDS_DATA__;
const rolling = __ROLLING_DATA__;

const ctx = document.getElementById('rewardChart').getContext('2d');
new Chart(ctx, {
  type: 'line',
  data: {
    labels: steps,
    datasets: [
      {
        label: 'Reward instantané',
        data: rewards,
        borderColor: 'rgba(0,212,255,0.3)',
        backgroundColor: 'transparent',
        pointRadius: 0,
        borderWidth: 1,
      },
      {
        label: 'Moyenne mobile (50)',
        data: rolling,
        borderColor: '#00ff88',
        backgroundColor: 'transparent',
        pointRadius: 0,
        borderWidth: 2,
      }
    ]
  },
  options: {
    animation: false,
    plugins: { legend: { labels: { color: '#eee' } } },
    scales: {
      x: { ticks: { color: '#888', maxTicksLimit: 10 }, grid: { color: '#0f3460' } },
      y: { ticks: { color: '#888' }, grid: { color: '#0f3460' } }
    }
  }
});
</script>
</body>
</html>
"""

def build_page():
    from datetime import datetime

    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        return "<h2 style='color:white;text-align:center;margin-top:100px'>En attente des données...</h2>"

    df = pd.read_csv(CSV_PATH, on_bad_lines='skip')
    if len(df) < 2:
        return "<h2 style='color:white;text-align:center;margin-top:100px'>Simulation en cours (step 1)...</h2>"

    r = df['Reward']
    steps = df['Step'].tolist() if 'Step' in df.columns else list(range(1, len(df)+1))
    best_idx = int(r.idxmax())
    best = df.iloc[best_idx]

    # Rolling mean
    rolling = r.rolling(window=50, min_periods=1).mean().round(4).tolist()

    def cls(val):
        return 'good' if val >= 0 else ('neutral' if val >= -1.5 else 'bad')

    # Specs table
    specs = [
        ('Vout @ 10mA (mV)',   best.get('Vout_ss', float('nan'))*1000,    806.0,  True,  20),
        ('Vout @ 100mA (mV)',  best.get('Vout_100ma', float('nan'))*1000,  806.0,  True,  20),
        ('Undershoot (mV)',    best.get('Vout_under', float('nan'))*1000,  640.0,  True,  None),
        ('Overshoot (mV)',     best.get('Vout_max', float('nan'))*1000,    967.0,  False, None),
        ('tr (ns)',            best.get('tr_ns', float('nan')),             50.0,   False, None),
        ('Load reg (mV)',      best.get('load_reg_mV', float('nan')),       20.0,   False, None),
        ('Iq (mA)',            best.get('Iq_mA', float('nan')),             1.0,    False, None),
    ]

    rows = ''
    for name, val, target, higher_is_better, tol in specs:
        if tol:
            ok = abs(val - target) <= tol
        elif higher_is_better:
            ok = val >= target
        else:
            ok = val <= target
        sym = '✓' if ok else '✗'
        cls_td = 'ok' if ok else 'ko'
        op = '>' if higher_is_better else '<'
        rows += f'<tr><td>{name}</td><td>{val:.2f}</td><td>{op}{target}</td><td class="{cls_td}">{sym}</td></tr>\n'

    html = HTML
    html = html.replace('__STEPS__', str(len(df)))
    html = html.replace('__BEST__', f'{r.max():.4f}')
    html = html.replace('__BEST_CLASS__', cls(r.max()))
    html = html.replace('__MOY50__', f'{r.tail(50).mean():.4f}')
    html = html.replace('__MOY_CLASS__', cls(r.tail(50).mean()))
    html = html.replace('__LAST__', f'{r.iloc[-1]:.4f}')
    html = html.replace('__LAST_CLASS__', cls(r.iloc[-1]))
    html = html.replace('__BEST_STEP__', str(best_idx + 1))
    html = html.replace('__SPECS_ROWS__', rows)
    html = html.replace('__TIME__', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    html = html.replace('__STEPS_DATA__', json.dumps(steps))
    html = html.replace('__REWARDS_DATA__', json.dumps(r.round(4).tolist()))
    html = html.replace('__ROLLING_DATA__', json.dumps(rolling))
    return html


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        content = build_page().encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', len(content))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        pass  # Silence logs


if __name__ == '__main__':
    import socket
    hostname = socket.gethostname()
    try:
        ip = socket.gethostbyname(hostname)
    except:
        ip = '0.0.0.0'
    print(f"Dashboard disponible sur :")
    print(f"  http://localhost:{PORT}")
    print(f"  http://{ip}:{PORT}")
    print(f"Rafraîchissement auto toutes les 30s. Ctrl+C pour arrêter.")
    with http.server.HTTPServer(('0.0.0.0', PORT), Handler) as srv:
        srv.serve_forever()
