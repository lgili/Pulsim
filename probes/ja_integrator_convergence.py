"""JA integrator convergence: pulsim.hysteresis.JilesAthertonModel (forward Euler until 2026-11-30)
vs the in-loop device's RK4 law (_pulsim.ja_replay), against a fine-step
reference of the JA ODE (RK4, Jiles' guard, sub-step a/2000, true sign(dH)).

Metrics per loop (last full cycle): area = closed integral of H dB (J/m^3 per
cycle, = hysteresis loss), Br = B at the H=0 crossing on the descending leg,
Hc = |H| at the B=0 crossing on the descending leg.
"""
import math
import sys

import numpy as np

from pulsim import _pulsim as K
from pulsim.hysteresis import JilesAthertonModel, reference_material

MU0 = 4e-7 * math.pi


def langevin(x):
    if abs(x) < 1e-4:
        return x / 3 - x**3 / 45
    return 1 / math.tanh(x) - 1 / x


def dlangevin(x):
    if abs(x) < 1e-4:
        return 1 / 3 - x * x / 15
    return 1 / (x * x) - 1 / math.sinh(x) ** 2


def dMdH_guard(p, H, M, d):
    He = H + p.alpha * M
    x = He / p.a
    Man = p.Ms * langevin(x)
    dMan = p.Ms / p.a * dlangevin(x)
    diff = Man - M
    irr = 0.0
    if diff * d > 0:
        den = p.k * d - p.alpha * diff
        if abs(den) >= max(1e-9, 1e-6 * p.k):
            irr = max(diff / den, 0.0)
    rd = 1 - p.c * p.alpha * dMan
    rev = p.c * dMan / rd
    return max((1 - p.c) * irr + rev, 0.0)


def reference(p, H, frac=1 / 2000):
    M = 0.0
    out = [M]
    for j in range(1, len(H)):
        dH = H[j] - H[j - 1]
        d = 1.0 if dH >= 0 else -1.0
        n = max(1, math.ceil(abs(dH) / (frac * p.a)))
        h = dH / n
        x = H[j - 1]
        for _ in range(n):
            k1 = dMdH_guard(p, x, M, d)
            k2 = dMdH_guard(p, x + h / 2, M + h / 2 * k1, d)
            k3 = dMdH_guard(p, x + h / 2, M + h / 2 * k2, d)
            k4 = dMdH_guard(p, x + h, M + h * k3, d)
            M = min(max(M + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, -p.Ms), p.Ms)
            x += h
        out.append(M)
    return np.array(out)


def euler(p, H):
    m = JilesAthertonModel(p)
    out = []
    for h in H:
        m.update(h, 1.0)
        out.append(m.M)
    return np.array(out)


def rk4_device(p, H):
    # N=1, A=1, l_m=1, no gap: H = i exactly.
    _, M, _ = K.ja_replay(1.0, 1e-4, 1.0, 0.0, p.Ms, p.a, p.alpha, p.c, p.k, 0.0, np.asarray(H, float))
    return np.asarray(M)


def metrics(H, M, per):
    B = MU0 * (H + M)
    h, b = H[-per - 1:], B[-per - 1:]
    area = float(np.sum(0.5 * (h[:-1] + h[1:]) * np.diff(b)))
    Br = Hc = float("nan")
    for j in range(len(h) - 1):
        if h[j] > 0 >= h[j + 1] and h[j] > h[j + 1]:   # descending leg, H through 0
            Br = b[j] + (b[j + 1] - b[j]) * (0 - h[j]) / (h[j + 1] - h[j])
        if b[j] > 0 >= b[j + 1] and h[j] > h[j + 1]:
            Hc = abs(h[j] + (h[j + 1] - h[j]) * (0 - b[j]) / (b[j + 1] - b[j]))
    return area, Br, Hc


def run(name, p, H, per):
    ref = metrics(H, reference(p, H), per)
    eu = metrics(H, euler(p, H), per)
    rk = metrics(H, rk4_device(p, H), per)
    print(f"\n{name}")
    print(f"  {'':10s} {'area J/m3':>12s} {'Br T':>10s} {'Hc A/m':>10s}")
    for lab, m in (("reference", ref), ("py model", eu), ("rk4 dev", rk)):
        err = "  ".join(f"{(x - r) / abs(r) * 100:+7.2f}%" for x, r in zip(m, ref)) if lab != "reference" else ""
        print(f"  {lab:10s} {m[0]:12.2f} {m[1]:10.5f} {m[2]:10.3f}   {err}")


if __name__ == "__main__":
    mats = sys.argv[1:] or ["si_steel_m19", "ferrite_n87"]
    for mat in mats:
        p = reference_material(mat)
        for steps in (100, 400, 2000):
            t = np.arange(3 * steps + 1) / steps
            run(f"{mat} major loop, Hmax=10a, {steps} steps/cycle", p, 10 * p.a * np.sin(2 * np.pi * t), steps)
            run(f"{mat} minor loop, Hmax=0.5a, {steps} steps/cycle", p, 0.5 * p.a * np.sin(2 * np.pi * t), steps)
