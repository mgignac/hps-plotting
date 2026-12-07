#!/bin/bash
python scripts/plot_cutflow_comparison.py \
    /sdf/data/hps/physics2021/preselection/v11_8hits/ap_signal_smeared/ap120MeV \
    /sdf/data/hps/physics2021/preselection/v11_8hits/ap_signal_smeared_notimecuts/ap120MeV \
    --label1 "Nominal" \
    --label2 "No timing cuts" \
    --normalize \
    -o plots/cutflow_ap120_notimecuts.pdf
