"""Follow-up task 7.2: common-mode voltage of the flyback secondary in the restart rule's cut rows.
Run from any folder.

Usage: flyback_cut_row_common_mode.py <case> [t_end, default 2e-3]
cases: base, tie<ohms> (e.g. tie1e6), cap100p, roff1e7, roff1e11, dt5e8, dt2e7
"""
import sys, warnings, numpy as np, pulsim as p
print(p.__file__, p.__version__, flush=True)
case = sys.argv[1]
t_end = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-3
dt = {"dt5e8": 5e-8, "dt2e7": 2e-7}.get(case, 1e-7)
r_off = {"roff1e7": 1e7, "roff1e11": 1e11}.get(case, 1e9)

b = p.CircuitBuilder()
b.add_voltage_source("Vin", "vin", "gnd", 24.0)
b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
b.add_mosfet("Q1", "sw_pri", "gnd", R_off=r_off)
b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6)
b.add_resistor("R_L", "vout", "sec_gnd", 10.0)
if case.startswith("tie"):
    b.add_resistor("R_tie", "sec_gnd", "gnd", float(case[3:]))
elif case == "cap100p":
    b.add_capacitor("C_tie", "sec_gnd", "gnd", 100e-12)
pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    res = p.simulate(b, t_end=t_end, dt=dt, switch_fn=pwm)
print(f"case={case} dt={dt} R_off={r_off} t_end={t_end}")
names = [n for n in b.graph.node_names()] if hasattr(b.graph, "node_names") else None
g = np.asarray(res.v("sec_gnd"))
print("grid max|sec_gnd| %.3g  rows %d" % (np.abs(g).max(), len(g)))
view = p.with_event_limits(res)
tv = np.asarray(view.times)
sg, sp, vo, sw = (np.asarray(view.v(n)) for n in ("sec_gnd", "sec_pos", "vout", "sw_pri"))
ph = (tv / 1e-5) % 1.0
cut = np.flatnonzero(np.abs(ph - 0.4) < 1e-6)
# a turn-off instant appears twice (left sample, right limit): keep rows that are not grid samples
gset = set(np.round(np.asarray(res.times) / dt).astype(np.int64).tolist())
print("view rows %d, rows at turn-off phase %d" % (len(tv), len(cut)))
a = np.abs(sg[cut])
for lo, hi in ((0, 1), (1, 1e3), (1e3, 1e6), (1e6, 1e11), (1e11, 1e30)):
    print("  |sec_gnd| in [%g, %g): %d" % (lo, hi, int(((a >= lo) & (a < hi)).sum())))
big = cut[a > 1e3]
if len(big):
    mags = np.abs(sg[big])
    print("big rows %d; distinct |sec_gnd| (4 sig) with counts:" % len(big))
    u, c = np.unique(np.round(mags, -int(np.floor(np.log10(mags.min()))) + 3), return_counts=True)
    for x, n in sorted(zip(u, c), key=lambda z: -z[1])[:8]:
        print("    %.4e x%d" % (x, n))
    print("  sec_gnd*G_tie-equiv current at 1e-9 S: %.4g A" % (np.median(mags) * 1e-9))
    print("  median |sw_pri| on big rows %.4g; on small cut rows %.4g" %
          (np.median(np.abs(sw[big])), np.median(np.abs(sw[cut[a <= 1e3]])) if (a <= 1e3).any() else np.nan))
    print("  vout-sec_gnd big rows: %.4f..%.4f" % ((vo - sg)[big].min(), (vo - sg)[big].max()))
    print("  sec_pos-sec_gnd big rows: %.4f..%.4f" % ((sp - sg)[big].min(), (sp - sg)[big].max()))
    # ratio of sec_gnd offset to ulp of quantities
    k = big[0]
    print("  first big row t=%.9g sec_gnd=%.6e sw_pri=%.6e" % (tv[k], sg[k], sw[k]))
small = cut[a <= 1e3]
if len(small):
    print("small cut rows: median |sec_gnd| %.3g, max %.3g; median |sw_pri| %.4g" %
          (np.median(np.abs(sg[small])), np.abs(sg[small]).max(), np.median(np.abs(sw[small]))))
recs = [r for r in res.reinit_records if r.kind == "cut_set"]
print("cut_set records %d; first: devices %s states %s lambda %.4g dW %.4g" %
      (len(recs), list(recs[0].devices), list(recs[0].states), recs[0].lambda_, recs[0].dW) if recs else "no records")
for m in sorted({str(x.message)[:300] for x in w if "reached" in str(x.message) or "cut the" in str(x.message)}):
    print("W:", m)
