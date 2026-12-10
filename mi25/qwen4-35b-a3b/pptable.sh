#!/bin/bash
# pptable.sh W | stock: run as root. Patches the MI25's LIVE PowerPlay table (sysfs pp_table, card found by PCI id
# 1002:6860) so its PPT power limit (SocketPowerLimit, BatteryPowerLimit, SmallPowerLimit) is W watts, then sets power1_cap to
# CAP_W (default W). The driver takes power1_cap_max from SocketPowerLimit (vega10_processpptables.c usSocketPowerLimit ->
# usMaximumPowerDeliveryLimit -> default_power_limit; amd_powerplay.c caps writes at it), so no ppfeaturemask is needed.
# Writing any table resets powerplay and turns AVFS off (pp_dpm_set_pp_table: avfs_control(hwmgr, false)); MEASURED 12-09,
# AVFS off costs ~15 % decode at 110 W (higher vddgfx a clock), so this script turns AVFS back on through pp_features
# (SMU feature bit 0x400) after every write. Refuses unless the live table is the stock
# 110 W table (sha256 STOCK below) or a table this script wrote; a flashed vBIOS has another table, so it refuses there.
# "stock" writes the saved stock bytes back. Needs upp (pip install upp; UPP=path, default: upp on PATH).
# STOCK= the sha256 of your card's stock table (default: our vBIOS 113-D0513500-N00). The first run saves the live stock table
# as pp_table.stock.bin beside this script. Measured version: homelab-atlas mi25/qwen4-35b-a3b.md; this public copy differs
# from the measured script only in the upp default, STOCK= and the first-run save.
set -eu
W=${1:?usage: pptable.sh W|stock}; CAP_W=${CAP_W:-$W}; H=$(cd "$(dirname "$0")" && pwd)
STOCK=${STOCK:-87adbd7dec9615e6455fed3ef31b468f5c49063e40f27061f672b06b057c7784}
UPP=${UPP:-upp}
D=; for d in /sys/bus/pci/devices/*; do [ "$(cat $d/vendor):$(cat $d/device)" = "0x1002:0x6860" ] && { D=$d; break; }; done
[ -n "$D" ] || { echo "no MI25 (1002:6860)"; exit 2; }
HW=$(ls -d $D/hwmon/hwmon* | head -1); T=$(mktemp); cat $D/pp_table > $T
cur=$(sha256sum < $T | cut -c1-64)
if [ ! -f $H/pp_table.stock.bin ] && [ "$cur" = "$STOCK" ]; then cp $T $H/pp_table.stock.bin; echo "saved the stock table to $H/pp_table.stock.bin"; fi
[ -f $H/pp_table.stock.bin ] || { echo "no pp_table.stock.bin and the live table is not stock (sha $cur): refuse"; exit 3; }
if [ "$W" = stock ]; then cat $H/pp_table.stock.bin > $D/pp_table; echo "stock table written"; cat $HW/power1_cap_max; exit 0; fi
if [ "$cur" != "$STOCK" ]; then
  # a table this script wrote differs from stock only in the three power limits
  cp $H/pp_table.stock.bin $T.s; $UPP -p $T.s set PowerTuneTable/SocketPowerLimit=$("$UPP" -p $T get PowerTuneTable/SocketPowerLimit) \
    PowerTuneTable/BatteryPowerLimit=$("$UPP" -p $T get PowerTuneTable/SocketPowerLimit) PowerTuneTable/SmallPowerLimit=$("$UPP" -p $T get PowerTuneTable/SocketPowerLimit) --write > /dev/null
  cmp -s $T $T.s || { echo "live table is neither stock nor ours (sha $cur): refuse"; exit 3; }
fi
$UPP -p $T set PowerTuneTable/SocketPowerLimit=$W PowerTuneTable/BatteryPowerLimit=$W PowerTuneTable/SmallPowerLimit=$W --write > /dev/null
if ! cmp -s $T <(cat $D/pp_table); then cat $T > $D/pp_table; echo "table written: SocketPowerLimit $W W"; fi
f=$(head -1 $D/pp_features | grep -o '0x[0-9a-f]*'); if [ $(( f & 0x400 )) = 0 ]; then printf '0x%x\n' $(( f | 0x400 )) > $D/pp_features; echo "AVFS re-enabled: $(head -1 $D/pp_features)"; fi
echo $((CAP_W * 1000000)) > $HW/power1_cap
echo "cap_max $(( $(cat $HW/power1_cap_max) / 1000000 )) W, cap $(( $(cat $HW/power1_cap) / 1000000 )) W"
