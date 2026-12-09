#!/usr/bin/env python3
"""PMSM sensorless FOC with a sliding-mode observer: start-up, load step,
speed reversal.

Plant: the MNA-native PMSM (``CircuitBuilder.add_pmsm_mna``), R_s = 0.5 Ω,
L_d = L_q = 2 mH, ψ_pm = 50 mWb, pp = 4, J = 1e-3 kg·m². Ratings used
here: 3000 rpm (ω_m = 314.16 rad/s, ω_e = 1256.6 rad/s), 10 A, so
T_rated = 1.5·pp·ψ·10 A = 3.0 Nm. Three ideal voltage sources (no PWM)
drive it through 10 mΩ shunts; the controller reads the shunt drops and
the terminal voltages, nothing else. The rotor speed and angle nodes are
read only to LOG the error of the estimate.

Controller (``MixedDomainBlockChain``)::

  shunts ── Clarke ── Park(θ) ── PI(i_d), PI(i_q) ── iPark(θ) ── iClarke ── sources
  terminals ── Clarke ──┐
  shunt i_αβ ───────────┴── SlidingModeObserver ── θ̂, ω̂
  ω* (table of time) ── PI(ω*, ω̂/pp) ── i_q* ─┐
  I_IF ─────────────────────────────────────── SignalMux(mode) ── i_q_ref
  supervisor(ω*, θ̂) ── θ, mode

Every block is a built-in one; the SMO is pulsim's own block (it runs in
Python). The only script block is the supervisor (no built-in block
holds a re-synchronised open-loop angle): it owns the start-up and the
low-speed rule.

Low speed: the SMO reads the back-EMF E = pp·ψ·ω_m, which vanishes at
standstill, so no back-EMF observer gives the angle there. Measured
here: its angle error exceeds 18.2° (below 95 % torque per amp) only at
|ω| <= 23.6 rad/s (7.5 % rated); inside the reversal's I-f window it
reaches 179.9°. The drive never uses it there. The rule (supervisor):

* I-f mode while |ω*| < 10 % rated (31.4 rad/s), and at start: the
  current vector (i_d = 0, i_q = I_IF = 5 A) is turned at ω_IF, which
  follows ω* at no more than A_IF = 60 % of what I_IF can accelerate;
  θ = θ_IF, θ_IF += pp·ω_IF·dt. The rotor follows by the synchronising
  torque. The speed PI is idle (its measured input is ω*).
* I-f -> sensorless when |ω_IF| and |ω*| are both >= 10 % rated with the
  same sign: θ = θ̂ (SMO), i_q* from the speed PI on ω̂/pp.
* sensorless -> I-f when |ω*| < 10 % rated: θ_IF starts at θ̂ + δ0 − 90°
  with I_IF·sin δ0 = i_q (the torque of that step is kept) and ω_IF at
  ω̂/pp, so the commanded angle does not jump.

The hand-overs are not bumpless in torque: the I-f vector has no damping,
so the rotor swings about it (41.2 rad/s against ω* = 31.4 rad/s at the
first hand-over) and the speed PI, starting from that error, moves the
true torque by up to 55 % rated within 20 ms (I-f -> SMO), 15 % the
other way (measured; printed as "largest change").

Start-up: the rotor is parked at θ_e = 0 (``theta0 = 0``: as after a
d-axis alignment, or a previous stop), and I-f starts with its vector
on that q axis. The start does not find an unknown rotor angle: from
θ_m = 0.4 rad (θ_e = 92°) it still pulls in; from 0.7 rad (160°) and
1.2 rad (275°) the rotor is not following at the hand-over and the run
fails (measured). The load has almost no damping (B = 1e-4), so an
alignment pulse would leave the rotor swinging; finding the angle at
standstill needs signal injection, which pulsim does not ship.

The SMO runs all the time with ``compensate_lpf_lag=True`` (its 1 kHz
filter would otherwise make the angle lag atan(ω_e/ω_lpf): 11.3° at
rated speed). Before 2026-11-30 the SMO locked 180° off at negative
speed (the sign of E flips); it now adds π when its frequency is
negative, which is what lets this drive come out of the reversal.

Sequence: ω* ramps 0 -> 50 % rated in 200 ms; a 1.5 Nm (50 % rated) load
step from 0.5 s to 0.8 s; 50 % -> 25 % at 0.9-1.0 s; reversal +25 % ->
−25 % at 1.2-1.4 s (785 rad/s², through the I-f window); hold to 2.0 s.

Measured at dt = 10 µs: hand-overs at 40.0 ms and 1.340 s; the speed
estimate is within 1 % rated 1.33 ms after a hand-over; angle error
<= 4.51° on every sensorless sample, <= 0.61° from 10 ms after a
hand-over; speed estimate within 0.321 % of ω at >= 25 % rated; the
speed is within 1 % of −25 % rated 195 ms after the reference gets
there and within 0.157 % in the last 300 ms. Under the load i_q matches
the torque balance (T_load + B·ω + J·dω/dt)/K_t to 0.04 %.
``test_examples_claims.py`` checks these against bounds derived in its
comments.
"""

from __future__ import annotations

import math

import numpy as np

import pulsim as p

R_S, L_S, PSI, PP = 0.5, 2e-3, 0.05, 4
J, B = 1e-3, 1e-4
R_SH = 0.01
W_RATED = 2.0 * math.pi * 3000.0 / 60.0          # 314.16 rad/s mech
I_RATED = 10.0
KT = 1.5 * PP * PSI                               # 0.3 Nm/A
T_RATED = KT * I_RATED                            # 3.0 Nm
T_LOAD = 0.5 * T_RATED
V_LIM = 300.0 / math.sqrt(3.0)                    # 300 V bus, phase peak
W_CL = 2.0 * math.pi * 500.0                      # current loop
KP_I, KI_I = L_S * W_CL, R_S * W_CL               # PI zero on R/L
W_SP = 2.0 * math.pi * 10.0                       # speed loop
KP_W = J * W_SP / KT
KI_W = KP_W * W_SP / 5.0
I_IF = 5.0
W_ON = 0.10 * W_RATED                             # hand-over threshold
A_IF = 0.6 * I_IF * KT / J                        # I-f slew: 60 % of its torque
DT = 10e-6
T_END = 2.0
PROFILE = ((0.0, 0.0), (0.2, 0.5), (0.9, 0.5), (1.0, 0.25), (1.2, 0.25),
           (1.4, -0.25), (T_END, -0.25))
T_REV_END = 1.4
LOAD_ON, LOAD_OFF = 0.5, 0.8
THETA0 = 0.0      # rotor parked at θ_e = 0: see "Start-up" in the docstring
ANGLE_BOUND = math.degrees(math.acos(0.95))       # 18.2°: 95 % of torque per amp
SMO_LPF = 2.0 * math.pi * 1000.0


class Supervisor:
    """I-f start-up angle and the hand-over rule (see the docstring)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode, self.theta_if, self.w_if = 0.0, 0.0, 0.0

    def update(self, *, w_ref, theta_hat, w_hat, i_q, dt):
        if self.mode and abs(w_ref) < W_ON:          # sensorless -> I-f
            # place the I_IF vector so it keeps the torque of this step:
            # I_IF·sin(δ0) = i_q, δ0 measured from the estimated d axis
            d0 = math.asin(max(-1.0, min(1.0, i_q / I_IF)))
            self.theta_if = theta_hat + d0 - 0.5 * math.pi
            self.mode, self.w_if = 0.0, w_hat
        if not self.mode:
            step = A_IF * dt                          # turn the vector at <= A_IF
            self.w_if += max(-step, min(step, w_ref - self.w_if))
            self.theta_if += PP * self.w_if * dt
            if abs(self.w_if) >= W_ON and abs(w_ref) >= W_ON \
                    and self.w_if * w_ref > 0.0:      # I-f -> sensorless
                self.mode = 1.0
        return (theta_hat if self.mode else self.theta_if), self.mode


def main():
    b = p.CircuitBuilder()
    src = []
    for ph in "abc":
        src.append(b.graph.num_branches)
        b.add_voltage_source(f"V{ph}", f"s{ph}", "gnd", 0.0)
        b.add_resistor(f"Rsh_{ph}", f"s{ph}", ph, R_SH)
    b.add_pmsm_mna("M", "a", "b", "c", "n", "w", "th", R_S, L_S, L_S, PSI, PP, J, B,
                   theta0=THETA0)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    # the load torque is a current drawn out of the speed node
    b.add_pulse_current_source("T_load", "gnd", "w", 0.0, T_LOAD, LOAD_ON,
                               LOAD_OFF - LOAD_ON)
    src_idx = [b.pool.branch_var_id_for_source(s, b.graph) for s in src]

    ch = p.MixedDomainBlockChain()
    for ph in "abc":
        ch.add(f"d{ph}", p.Subtract(), inputs=dict(a=f"s{ph}", b=ph), output=f"d{ph}")
        ch.add(f"i{ph}", p.Gain(k=1.0 / R_SH), inputs=dict(x=f"channel:d{ph}"),
               output=f"i_{ph}")
    ch.add("clarke", p.ClarkeTransform(),
           inputs=dict(a="channel:i_a", b="channel:i_b", c="channel:i_c"),
           output=("i_al", "i_be", "i_0"))
    ch.add("vclarke", p.ClarkeTransform(), inputs=dict(a="a", b="b", c="c"),
           output=("v_al_m", "v_be_m", "v_0m"))
    ch.add("smo", p.SlidingModeObserver(
        Rs=R_S, Ls=L_S, K_sl=100.0, epsilon=1.0, f_init_hz=0.0, omega_lpf=SMO_LPF,
        Kp_pll=400.0, Ki_pll=4e4, low_speed_threshold=0.05 * PP * PSI * W_RATED,
        compensate_lpf_lag=True),
        inputs=dict(v_alpha="channel:v_al_m", v_beta="channel:v_be_m",
                    i_alpha="channel:i_al", i_beta="channel:i_be", dt="dt"),
        output=("theta_hat", "omega_hat", "e_a", "e_b", "low_speed"))
    ch.add("w_hat_m", p.Gain(k=1.0 / PP), inputs=dict(x="channel:omega_hat"),
           output="w_hat_m")
    ch.add("w_ref", p.LookupTable1D(xs=tuple(t for t, _ in PROFILE),
                                    ys=tuple(W_RATED * s for _, s in PROFILE)),
           inputs=dict(x="time"), output="w_ref")
    # i_q of the previous step (the measurement depends on the angle chosen)
    ch.add("i_q_prev", p.DelayBlock(), inputs=dict(x="channel:i_q"), output="i_q_prev")
    ch.add("sup", p.PythonBlock(Supervisor()),
           inputs=dict(w_ref="channel:w_ref", theta_hat="channel:theta_hat",
                       w_hat="channel:w_hat_m", i_q="channel:i_q_prev", dt="dt"),
           output=("theta", "mode"))
    ch.add("w_meas", p.SignalMux(),
           inputs=dict(selector="channel:mode", inputs=("channel:w_ref", "channel:w_hat_m")),
           output="w_meas")
    ch.add("pi_w", p.PIController(Kp=KP_W, Ki=KI_W, output_min=-I_RATED,
                                  output_max=I_RATED),
           inputs=dict(setpoint="channel:w_ref", measured="channel:w_meas", dt="dt"),
           output="iq_pi")
    ch.add("iq_ref", p.SignalMux(),
           inputs=dict(selector="channel:mode", inputs=(I_IF, "channel:iq_pi")),
           output="iq_ref")
    ch.add("park", p.ParkTransform(),
           inputs=dict(alpha="channel:i_al", beta="channel:i_be", theta="channel:theta"),
           output=("i_d", "i_q"))
    for ax, ref in (("d", 0.0), ("q", "channel:iq_ref")):
        ch.add(f"pi_{ax}", p.PIController(Kp=KP_I, Ki=KI_I, output_min=-V_LIM,
                                          output_max=V_LIM),
               inputs=dict(setpoint=ref, measured=f"channel:i_{ax}", dt="dt"),
               output=f"v_{ax}")
    ch.add("ipark", p.InverseParkTransform(),
           inputs=dict(d="channel:v_d", q="channel:v_q", theta="channel:theta"),
           output=("v_al", "v_be"))
    ch.add("iclarke", p.InverseClarkeTransform(),
           inputs=dict(alpha="channel:v_al", beta="channel:v_be"),
           output=("v_a", "v_b", "v_c"))
    chain_obs = ch.make_step_observer(b, dt=DT)

    wi, thi = b.node_id_of("w"), b.node_id_of("th")
    keys = ("t", "w", "th", "theta_hat", "omega_hat", "mode", "w_ref", "i_q", "i_d",
            "low_speed", "i_al", "i_be")
    log = {k: [] for k in keys}

    def step_observer(t, x):
        chain_obs(t, x)
        log["t"].append(t)
        log["w"].append(x[wi])
        log["th"].append(x[thi])
        for k in keys[3:]:
            log[k].append(ch.get(k))

    n = b.pool.state_size(b.graph)

    def b_extra(t):
        out = [0.0] * n
        for idx, name in zip(src_idx, ("v_a", "v_b", "v_c")):
            out[idx] -= ch.get(name)      # a voltage source's row carries -V
        return out

    # The controller's output changes at every step and reaches the circuit through b_extra_fn.
    # A plain step applies the mean of the last two outputs (a line between them); declaring
    # that line makes the restart steps after a source jump (the load-torque steps here) read
    # it too. Undeclared, those three steps read the new output for the whole step, a half-step
    # shift that the sliding-mode observer answers with a speed-error spike (1.12 % of ω against
    # 0.32 %, the value both settings converge to with the plant sub-stepped 4x and 16x).
    b_extra.interpolate_between_steps = True
    p.simulate(b, t_end=T_END, dt=DT, switch_fn=lambda t: p.SwitchStateMask(0),
               step_observer=step_observer, b_extra_fn=b_extra)

    L = {k: np.asarray(v) for k, v in log.items()}
    t, w = L["t"], L["w"]
    err = np.degrees(np.remainder(L["theta_hat"] - PP * L["th"] + np.pi, 2 * np.pi) - np.pi)
    sl = L["mode"] > 0.5
    w_err = np.abs(L["omega_hat"] / PP - w) / W_RATED * 100.0
    edges = np.flatnonzero(np.diff(L["mode"])) + 1          # mode changes
    t_on = t[edges[L["mode"][edges] > 0.5]]                 # I-f -> sensorless
    # sensorless samples more than 10 ms after a hand-over
    late = sl & np.all([(t < h) | (t >= h + 0.01) for h in t_on], axis=0)
    conv = []
    for h in t_on:                    # last sample of the segment over 1 % rated
        seg = sl & (t >= h) & (t < (t[edges[edges > np.searchsorted(t, h)]][0]
                                     if np.any(t[edges] > h) else T_END + 1))
        bad = seg & (w_err > 1.0)
        conv.append((t[bad][-1] - h) if bad.any() else 0.0)
    lost = np.abs(err) > ANGLE_BOUND

    print("  PMSM sensorless FOC (SMO), MixedDomainBlockChain")
    print(f"    rated {W_RATED:.2f} rad/s, {T_RATED:.1f} Nm; hand-over at |ω*| = "
          f"{W_ON:.1f} rad/s; I-f current {I_IF} A")
    print(f"\n  hand-overs I-f -> SMO at t = {', '.join(f'{h:.4f}' for h in t_on)} s "
          f"(ω = {', '.join(f'{np.interp(h, t, w):.1f}' for h in t_on)} rad/s)")
    print(f"    speed estimate within 1 % rated {max(conv)*1e3:.2f} ms after a hand-over "
          f"(worst of {len(t_on)})")
    # the true torque K_t·i_q in the ROTOR frame (from the angle node)
    th_e = PP * L["th"]
    i_al, i_be = L["i_al"], L["i_be"]
    T_true = KT * (-i_al * np.sin(th_e) + i_be * np.cos(th_e))
    jumps = []
    for e in edges:
        pre = T_true[max(0, e - 200):e].mean()          # 2 ms before
        post = T_true[e:e + 2000]                       # 20 ms after
        jumps.append(np.max(np.abs(post - pre)) / T_RATED * 100.0)
    print(f"    true torque, largest change within 20 ms of a mode change: "
          f"{', '.join(f'{j:.0f}' for j in jumps)} % rated (max {max(jumps):.1f})")
    print("\n  sensorless mode (the angle the drive uses):")
    print(f"    angle error, every sensorless sample: max {np.max(np.abs(err[sl])):.2f}°")
    print(f"    angle error, >10 ms after a hand-over: max {np.max(np.abs(err[late])):.2f}°")
    print(f"    speed-estimate error, >10 ms after a hand-over: max "
          f"{np.max(w_err[late]):.3f} % rated")
    hi = late & (np.abs(w) >= 0.25 * W_RATED)
    print(f"    speed-estimate error, >10 ms after a hand-over, |ω| >= 25 % rated: max "
          f"{np.max(w_err[hi] * W_RATED / np.abs(w[hi])):.3f} % of ω")
    print(f"    SMO angle error > {ANGLE_BOUND:.1f}° only at |ω| <= "
          f"{np.max(np.abs(w[lost])):.1f} rad/s ({np.max(np.abs(w[lost]))/W_RATED*100:.1f} % "
          f"rated); sensorless samples among them: {int(np.sum(lost & sl))}")

    k_load = (t >= LOAD_ON) & (t < LOAD_OFF)
    k_end = (t >= LOAD_OFF - 0.1) & (t < LOAD_OFF)
    acc = np.polyfit(t[k_end], w[k_end], 1)[0]
    iq_bal = (T_LOAD + B * np.mean(w[k_end]) + J * acc) / KT
    print(f"\n  load step {T_LOAD:.2f} Nm at {LOAD_ON} s: speed dip "
          f"{(0.5*W_RATED - np.min(w[k_load]))/W_RATED*100:.2f} % rated")
    iq_end = np.mean(L['i_q'][k_end])
    print(f"    i_q (last 100 ms of the load) = {iq_end:.4f} A; torque balance "
          f"(T_load + B·ω + J·dω/dt)/K_t = {iq_bal:.4f} A; ratio {iq_end/iq_bal:.5f}")

    low = (t >= 1.2) & (t < T_REV_END + 0.1) & ~sl
    print(f"\n  reversal +25 % -> −25 %: I-f from {t[low][0]:.4f} to {t[low][-1]:.4f} s "
          f"(ω {w[low][0]:+.1f} -> {w[low][-1]:+.1f} rad/s)")
    print(f"    SMO angle error inside that window (not used by the drive): max "
          f"{np.max(np.abs(err[low])):.1f}°")
    w_target = PROFILE[-1][1] * W_RATED
    bad = (t >= T_REV_END) & (np.abs(w - w_target) > 0.01 * abs(w_target))
    print(f"    speed within 1 % of ω* {(t[bad][-1] - T_REV_END)*1e3:.1f} ms after the "
          f"reference reaches −25 %")
    print(f"    speed error, last 300 ms: max "
          f"{np.max(np.abs(w[t > T_END - 0.3] - w_target))/abs(w_target)*100:.3f} % of |ω*|")
    still = np.abs(w) < 0.03 * W_RATED
    fast = np.abs(w) > 0.10 * W_RATED
    print(f"\n  low_speed_flag: set on {np.mean(L['low_speed'][still] > 0.5)*100:.1f} % of samples "
          f"with |ω| < 3 % rated, on {np.mean(L['low_speed'][fast] > 0.5)*100:.1f} % with |ω| > 10 %")
    print(f"  non-finite samples: {sum(int(np.sum(~np.isfinite(v))) for v in L.values())}; "
          f"peak |i_q| {np.max(np.abs(L['i_q'])):.2f} A")


if __name__ == "__main__":
    main()
