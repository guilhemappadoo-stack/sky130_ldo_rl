#!/bin/bash
# Run temperature corner simulations for inverter LDO best design
# step 727: vars already set in inverter_ldo_tb_vars.spice

cd /home/admin/sky130_ldo_rl/python/simulations

echo "=== Running T=-40°C and T=+85°C corners ==="
echo "Log: temp_corners.log"

# Create a temp testbench that sources the temp analysis script
cat > inverter_ldo_tb_temp.spice << 'SPICE'
** Temperature corners testbench — inverter LDO
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/corners/tt.spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/r+c/res_typical__cap_typical.spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/r+c/res_typical__cap_typical__lin.spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/corners/tt/specialized_cells.spice
.include inverter_ldo_tb.spice
.control
.include inverter_ldo_tb_vars.spice
.include inverter_ldo_tb_temp_analysis.spice
.endc
SPICE

ngspice -b inverter_ldo_tb_temp.spice > temp_corners.log 2>&1
echo "Done. Exit code: $?"
