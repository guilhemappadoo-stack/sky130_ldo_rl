#!/bin/bash
# Run inverter LDO PVT corners: tt, ss, ff
# Generates a summary of key metrics per corner
# Usage: bash run_pvt_corners.sh

SIMDIR="$(dirname "$0")"
cd "$SIMDIR"

echo "======================================"
echo "  PVT CORNERS - INVERTER LDO SKY130"
echo "======================================"

for CORNER in tt ss ff; do
    echo ""
    echo "--- Corner: $CORNER ---"

    # Create temp tb with this corner
    sed "s|corners/tt\.spice|corners/${CORNER}.spice|g; \
         s|corners/tt/specialized_cells|corners/${CORNER}/specialized_cells|g" \
        inverter_ldo_tb.spice > inverter_ldo_tb_${CORNER}_tmp.spice

    # Run simulation and capture key metrics
    ngspice -b inverter_ldo_tb_${CORNER}_tmp.spice 2>&1 | \
        grep -E "(vout_ss|vout_under|vout_dip|vout_max|ts_under|idd_avg|vout_lo|vout_hi)" | \
        grep -v "from=" | grep -v "Attendu"

    rm -f inverter_ldo_tb_${CORNER}_tmp.spice
done

echo ""
echo "======================================"
echo "  SPECS REFERENCE"
echo "  Vout_ss:    ~0.806V  (DC target)"
echo "  Vout_under: >0.640V  (undershoot lo->hi)"
echo "  Vout_max:   <0.967V  (overshoot hi->lo)"
echo "  ts_under:   <500ns"
echo "  Load reg:   <20mV"
echo "======================================"
