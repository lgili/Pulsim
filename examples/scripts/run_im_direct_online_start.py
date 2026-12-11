#!/usr/bin/env python3
"""Three-phase squirrel-cage induction motor — Direct-On-Line (DOL) start.

The simplest possible IM showcase:

    Va, Vb, Vc  ── 3-phase 50 Hz sinusoidal mains
                   ↓                ↓                ↓
              stator phases a, b, c ─── neutral n
              (``CircuitBuilder.add_induction_machine_mna``: the machine
               is solved inside the matrix; speed = voltage of node w)

A 4 kW / 400 V / 50 Hz 4-pole machine is energised at full voltage
from standstill. The rotor accelerates under no-load against its
inertia. The script plots:

  * stator phase currents during inrush + steady-state
  * mechanical speed climbing toward synchronous
  * electromagnetic torque (high inrush, settling to load-balancing
    value)
  * rotor flux α-β trajectory (spiral that locks onto a circle once
    flux is established)

This is the analogue of the run_pmsm_foc.py / run_bldc_demo.py demos
for the new induction-motor model in v1.5.

The script prints the final speed, slip, torque and rotor flux. With the
deprecated observer (``add_induction_motor``, removed in 4.0) the same
run read ω_final 157.13 rad/s (slip −0.03 %, above synchronous with no
load) and |ψ_r| 0.9551 Wb (0.9556 Wb here).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import pulsim as p


# --- 4 kW / 400 V / 50 Hz / 4-pole reference machine ------------------------

P_RATED = 4_000.0
V_LL    = 400.0
F_LINE  = 50.0
PP      = 2          # 4-pole

DT      = 50e-6       # 50 µs — fine enough for 50 Hz × 20 (1 kHz visible)
T_END   = 1.5         # 1.5 s — let the motor reach quasi-steady-state


def build_plant():
    """Three-phase mains source + IM stator. No inverter — straight
    connection (DOL = direct on line)."""
    b = p.CircuitBuilder()

    # Three-phase 400 V LL sinusoidal source, neutral grounded.
    V_amp = V_LL * math.sqrt(2.0 / 3.0)    # peak phase voltage
    b.add_sine_voltage_source(
        "Va", "a", "gnd", 0.0, V_amp, F_LINE, 0.0)
    b.add_sine_voltage_source(
        "Vb", "b", "gnd", 0.0, V_amp, F_LINE, -2.0 * math.pi / 3.0)
    b.add_sine_voltage_source(
        "Vc", "c", "gnd", 0.0, V_amp, F_LINE, +2.0 * math.pi / 3.0)

    # IM equivalent-circuit from nameplate (heuristic split — see docs).
    kw = p.im_parameters_from_nameplate(
        P_rated_W=P_RATED, V_LL_V=V_LL, f_Hz=F_LINE, pole_pairs=PP)
    print("  Nameplate-derived IM parameters:")
    for key in ("R_s", "L_s", "R_r", "L_r", "L_m", "J"):
        print(f"    {key:8s} = {kw[key]:.4e}")
    print(f"    sigma    = {1 - kw['L_m']**2/(kw['L_s']*kw['L_r']):.4f}")
    print(f"    T_rated  = {kw['_diagnostics']['T_rated_Nm']:.2f} Nm")
    print(f"    omega_s  = {kw['_diagnostics']['omega_sync_rad_s']:.2f} rad/s")

    # Strip the diagnostics blob before passing kwargs through.
    diag = kw.pop("_diagnostics")
    b.add_induction_machine_mna("IM", "a", "b", "c", "n", "w", kw["R_s"],
                                kw["L_s"] - kw["L_m"], kw["R_r"],
                                kw["L_r"] - kw["L_m"], kw["L_m"], PP, kw["J"])

    # Star-point leakage to keep MNA non-singular.
    b.add_resistor("R_leak", "n", "gnd", 1.0e6)

    return b, diag


def main():
    b, diag = build_plant()
    state_size = b.pool.state_size(b.graph)
    print(f"  state_size: {state_size}, "
          f"switches: {b.graph.num_switches}, dt = {DT*1e6:.0f} µs")

    print(f"\n  Starting DOL run: {T_END} s @ dt = {DT*1e6:.0f} µs "
          f"= {int(T_END/DT):,} steps")
    res = p.simulate(
        b, t_end=T_END, dt=DT,
        switch_fn=lambda t: p.SwitchStateMask(0),    # no inverter
        progress=True,
    )

    omega_sync = diag["omega_sync_rad_s"]
    omega_final = float(res.v("w")[-1])
    psi_a = float(res.v("IM_psi_ra")[-1])
    psi_b = float(res.v("IM_psi_rb")[-1])
    slip_final = (omega_sync - omega_final) / omega_sync

    print("\n  Result:")
    print(f"    ω_final  = {omega_final:.2f} rad/s "
          f"({omega_final * 60 / (2*math.pi):.1f} rpm)")
    print(f"    slip     = {slip_final*100:.2f} %")
    print(f"    T_em     = {float(res.signal('IM.T_em')[-1]):.2f} Nm")
    print(f"    ψ_rα     = {psi_a:.4f} Wb")
    print(f"    ψ_rβ     = {psi_b:.4f} Wb")
    psi_r_mag = math.hypot(psi_a, psi_b)
    print(f"    |ψ_r|    = {psi_r_mag:.4f} Wb")
    print(f"    steps    = {res.num_steps():,}")

    # ---- Save a quick CSV so the user can plot ---------------------------
    try:
        import csv
        t_arr = np.asarray(res.times)
        i_abc = [np.asarray(res.i(f"IM_{ph}")) for ph in "abc"]
        out_path = Path(__file__).with_name("im_direct_online_trace.csv")
        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "i_a_A", "i_b_A", "i_c_A"])
            for i in range(0, len(t_arr), max(1, len(t_arr) // 4000)):
                w.writerow([t_arr[i], i_abc[0][i], i_abc[1][i], i_abc[2][i]])
        print(f"    trace    → {out_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"    (CSV export skipped: {exc})")


if __name__ == "__main__":
    main()
