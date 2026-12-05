"""Follow-up task 12.2: where tutorial 11's junction temperature loses an order under the
restart rule. Runs the tutorial's first two python blocks (its XML is written to a temp dir).
No arguments; run from any folder.

Per step size, restart rule on:
  * the Cauer network's energy balance against the booked Q1 heat over the whole run (the
    network's stored heat plus what R1 passed to ambient, minus the booked E_on + E_off + E_cond),
  * the deficit the seam mechanism predicts: per edge h/2 * (power the last restart step of the
    window injects - power the step before the edge injected), from the conduction heat of the
    steps around each edge recomputed from the V_on table,
  * the junction temperature with that missing power put back as a DC current into Tj_Q1.
Then the conduction-only and switching-only splits at two step sizes, rule on and off.
"""
import os
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pulsim as p

print(p.__file__, p.__version__, flush=True)
ROOT = Path(__file__).resolve().parents[4]
src = (ROOT / "docs/tutorials/11-electrothermal-plecs-buck.md").read_text()
blocks = re.findall(r"```python\n(.*?)```", src, re.S)
warnings.simplefilter("ignore")
ns = {}
cwd = os.getcwd()
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    try:
        exec(compile(blocks[0], "b0", "exec"), ns)
    finally:
        os.chdir(cwd)
exec(compile(blocks[1].split("b_closed = make_buck()")[0], "b1", "exec"), ns)
part, make_buck, F_SW, DUTY = ns["part"], ns["make_buck"], ns["F_SW"], ns["DUTY"]
T_END, TAMB, R0, R1, C0, C1 = 0.02, 40.0, 0.4, 0.6, 0.002, 0.005
PERIOD = 1.0 / F_SW
IAX = np.array([0.0, 10.0, 20.0])
V25, V125 = np.array([0.0, 1.5, 2.0]), np.array([0.0, 1.8, 2.5])   # the XML's V_on rows


def p_cond(i, tj):
    w = (tj - 25.0) / 100.0
    a = np.abs(i)
    return ((1 - w) * np.interp(a, IAX, V25) + w * np.interp(a, IAX, V125)) * a


def build(variant="full", i_fix=0.0):
    """The tutorial's attach_losses network, written out so the tables can be split."""
    b = make_buck()
    b.add_voltage_source("Th_Q1_amb", "Tamb_Q1", "gnd", TAMB)
    b.add_resistor("Th_Q1_R1", "Tamb_Q1", "Th_Q1_n1", R1)
    b.add_capacitor("Th_Q1_C1", "Th_Q1_n1", "gnd", C1, TAMB)
    b.add_resistor("Th_Q1_R0", "Th_Q1_n1", "Tj_Q1", R0)
    b.add_capacitor("Th_Q1_C0", "Tj_Q1", "gnd", C0, TAMB)
    if i_fix:
        b.add_current_source("Ifix", "Tj_Q1", "gnd", i_fix)
    i, tj, v = (np.asarray(a, float) for a in part.conduction["v_on"])
    scale = 0.0 if variant == "sw_only" else 1.0
    kw = {"V_on": p.ConductionTable(i.tolist(), tj.tolist(), (scale * v).ravel().tolist())}
    if variant != "cond_only":
        kw.update(E_on=part.loss_tables["Eon"], E_off=part.loss_tables["Eoff"])
    b.set_device_losses("Q1", junction="Tj_Q1", conduction="table", **kw)
    return b


def run(dt, rule, variant="full", i_fix=0.0):
    b = build(variant, i_fix)
    sw = p.make_pwm_switch_fn(F_SW, DUTY, b.switch_index_of("Q1"), b.graph.num_switches)
    return p.simulate(b, T_END, dt=dt, switch_fn=sw, discontinuity_restart=rule)


def balance(res, i_fix=0.0):
    t = np.asarray(res.times)
    tj, n1 = np.asarray(res.v("Tj_Q1")), np.asarray(res.v("Th_Q1_n1"))
    # energy the network holds plus what it passed to ambient, minus the fix source's share
    out = np.concatenate([[0.0], np.cumsum(np.diff(t) * 0.5 * (n1[1:] + n1[:-1] - 2 * TAMB) / R1)])
    w = C0 * (tj - TAMB) + C1 * (n1 - TAMB) + out - i_fix * (t - t[0])
    e = res.device_energy("Q1")
    booked = e["E_on"] + e["E_off"] + e["E_cond_table"]
    tj_mean = p.time_average(t, tj, t_from=T_END - 1e-3, t_to=T_END)
    return t, tj, w, booked, None, tj_mean


def predicted_deficit(res, dt):
    """Seam mechanism, per period: h/2 * (P of the window's last step - P of the pre-edge step)."""
    t = np.asarray(res.times)
    tj, iq = np.asarray(res.v("Tj_Q1")), np.asarray(res.i("Q1"))
    pw = p_cond(iq, tj) * (np.abs(iq) > 1e-3)
    heat = 0.5 * (pw[:-1] + pw[1:])                  # step k's conduction heat / h (no edge inside)
    acc = []
    for k in range(int(round((T_END - 10e-3) / PERIOD)), int(round(T_END / PERIOD)) - 1):
        on = int(round(k * PERIOD / dt))              # row of the turn-on edge
        off = int(round((k + 0.5) * PERIOD / dt))     # row of the turn-off edge
        # turn-on: before 0, the window's last step injects the heat of the step [on+1, on+2]
        # turn-off: the step before the edge injects the heat of [off-2, off-1]; the window 0
        acc.append(0.5 * dt * (heat[on + 1] - heat[off - 2]))
    return np.mean(acc) / PERIOD


print("\nfull tutorial circuit, restart rule on (and off at the end)")
print(" dt      Tj(C)     booked(W)  network-booked(W)  predicted(W)  Tj, predicted deficit put back(C)")
for dt in (1e-6, 5e-7, 2e-7, 1e-7):
    res = run(dt, True)
    _, _, w, booked, _, tj_mean = balance(res)
    booked_w = booked / T_END
    measured = (w[-1] - booked) / T_END        # whole run; heat_pending is 0 under the rule
    pred = predicted_deficit(res, dt)          # last 10 ms
    fix = run(dt, True, i_fix=-pred)
    _, _, _, booked_f, _, tj_fix = balance(fix, i_fix=-pred)
    print(f" {dt:5.0e}  {tj_mean:8.4f}  {booked_w:9.5f}  {measured:+12.5f}  {pred:+12.5f}  "
          f"{tj_fix:8.4f} (booked {booked_f / T_END:.5f} W)", flush=True)
for dt in (1e-6, 1e-7):
    res = run(dt, False)
    _, _, w, booked, _, tj_mean = balance(res)
    print(f" rule off {dt:5.0e}  Tj {tj_mean:8.4f}  booked {booked / T_END:9.5f} W  network-booked "
          f"{(w[-1] - booked) / T_END:+.5f} W (pending {res.heat_pending / T_END:.5f} W)")

print("\nsplit by kind: whole-run network intake minus booked heat (J), restart rule on / off")
for variant in ("cond_only", "sw_only"):
    for dt in (1e-6, 2e-7):
        row = []
        for rule in (True, False):
            res = run(dt, rule, variant)
            _, _, w, booked, _, _ = balance(res)
            row.append(f"{w[-1] - booked:+.3e} (pending {res.heat_pending:.2e})")
        print(f" {variant:9s} dt={dt:5.0e}: on {row[0]}   off {row[1]}", flush=True)
