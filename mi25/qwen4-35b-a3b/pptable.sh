#!/bin/bash
# pptable.sh W | stock: run as root. Patches the MI25's LIVE PowerPlay table (sysfs pp_table, card found by PCI id
# 1002:6860) so its PPT power limit (SocketPowerLimit, BatteryPowerLimit, SmallPowerLimit) is W watts, then sets power1_cap to
# CAP_W (default W). The driver takes power1_cap_max from SocketPowerLimit (vega10_processpptables.c usSocketPowerLimit ->
# usMaximumPowerDeliveryLimit -> default_power_limit; amd_powerplay.c caps writes at it), so no ppfeaturemask is needed.
# Writing any table resets powerplay and turns AVFS off (pp_dpm_set_pp_table: avfs_control(hwmgr, false)); measured, AVFS off
# costs about 20 % of batched decode at 110 W (a higher voltage at each clock), so after a W write this script turns AVFS back
# on through pp_features (SMU feature bit 0x400).
# Safety: before ANY write (W or stock) the live table must be the stock table (sha256 STOCK) or one this script wrote (the stock
# table with only the three power limits changed); a flashed vBIOS or another card's table is refused. The saved stock copy
# (pp_table.stock.bin beside this script) must itself hash to STOCK, or the script refuses.
# "stock" writes the saved stock bytes back. Writing that table turns AVFS off too and this arm does not turn it back on: a
# reboot is the full undo (stock table, AVFS on).
# Needs upp (pip install upp; UPP=path, default: upp on PATH). STOCK= the sha256 of your card's stock table (default: our vBIOS
# 113-D0513500-N00). The first run on a stock table saves it as pp_table.stock.bin. This public copy differs from the script we
# measured with in the upp default, STOCK=, the first-run save and the checks before the stock write.
set -eu
W=${1:?usage: pptable.sh W|stock}; CAP_W=${CAP_W:-$W}; H=$(cd "$(dirname "$0")" && pwd)
STOCK=${STOCK:-87adbd7dec9615e6455fed3ef31b468f5c49063e40f27061f672b06b057c7784}
UPP=${UPP:-upp}; S=$H/pp_table.stock.bin
D=; for d in /sys/bus/pci/devices/*; do [ "$(cat $d/vendor):$(cat $d/device)" = "0x1002:0x6860" ] && { D=$d; break; }; done
[ -n "$D" ] || { echo "no MI25 (1002:6860)"; exit 2; }
HW=$(ls -d $D/hwmon/hwmon* | head -1); T=$(mktemp); cat $D/pp_table > $T
cur=$(sha256sum < $T | cut -c1-64)
# the saved stock copy: made from a live stock table on the first run, and never trusted unless it hashes to STOCK
if [ ! -f $S ] && [ "$cur" = "$STOCK" ]; then cp $T $S; echo "saved the stock table to $S"; fi
[ -f $S ] || { echo "no $S and the live table is not stock (sha $cur): refuse"; exit 3; }
[ "$(sha256sum < $S | cut -c1-64)" = "$STOCK" ] || { echo "$S does not hash to STOCK: refuse"; exit 3; }
# the live table: stock, or the stock table with only the three power limits changed (one this script wrote)
if [ "$cur" != "$STOCK" ]; then
  p=$("$UPP" -p $T get PowerTuneTable/SocketPowerLimit)
  cp $S $T.s; $UPP -p $T.s set PowerTuneTable/SocketPowerLimit=$p PowerTuneTable/BatteryPowerLimit=$p PowerTuneTable/SmallPowerLimit=$p --write > /dev/null
  cmp -s $T $T.s || { echo "live table is neither stock nor ours (sha $cur): refuse"; exit 3; }
fi
if [ "$W" = stock ]; then cat $S > $D/pp_table; echo "stock table written (AVFS is now off until a reboot)"; cat $HW/power1_cap_max; exit 0; fi
$UPP -p $T set PowerTuneTable/SocketPowerLimit=$W PowerTuneTable/BatteryPowerLimit=$W PowerTuneTable/SmallPowerLimit=$W --write > /dev/null
if ! cmp -s $T <(cat $D/pp_table); then cat $T > $D/pp_table; echo "table written: SocketPowerLimit $W W"; fi
f=$(head -1 $D/pp_features | grep -o '0x[0-9a-f]*'); if [ $(( f & 0x400 )) = 0 ]; then printf '0x%x\n' $(( f | 0x400 )) > $D/pp_features; echo "AVFS re-enabled: $(head -1 $D/pp_features)"; fi
echo $((CAP_W * 1000000)) > $HW/power1_cap
echo "cap_max $(( $(cat $HW/power1_cap_max) / 1000000 )) W, cap $(( $(cat $HW/power1_cap) / 1000000 )) W"
