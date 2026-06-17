#!/bin/bash
# Watchdog tunnel serveo.net — vérifie toutes les 2h et relance si mort

LOG="/home/admin/sky130_ldo_rl/python/tunnel.log"

while true; do
    # Vérifie si le tunnel ssh est vivant
    if ! pgrep -f "ssh.*serveo" > /dev/null; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tunnel mort, relance..." >> "$LOG"
        pkill -f "ssh.*serveo" 2>/dev/null
        sleep 2
        ssh -o StrictHostKeyChecking=no \
            -o ServerAliveInterval=60 \
            -o ServerAliveCountMax=10 \
            -R 80:localhost:8080 serveo.net >> "$LOG" 2>&1 &
        sleep 10
        # Récupère la nouvelle URL dans le log
        URL=$(grep -o 'https://[^ ]*serveousercontent.com' "$LOG" | tail -1)
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tunnel relancé : $URL" >> "$LOG"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tunnel OK" >> "$LOG"
    fi
    sleep 7200  # vérifie toutes les 2h
done
