"""The port LCP of a gauge mode, posed by hand (design of task 7.3, no engine change).

Single-phase ideal-diode bridge: source v_a on node a (b = ground), D1 a->p, D2 b->p,
D3 n->a, D4 n->b, R || C on p-n (the island {p, n} has no path to ground when the four
diodes are open). Backward-Euler companion of step h_e; the island is pinned by a
conductance g at one node, as the exact engine's settle does (DECISIONS F14).

Three formulations of one instant:
  (A) the mixed LCP  0 <= i _|_ w = M i + q - S theta >= 0,  S^T i = 0,  theta free,
      solved as a standard LCP with theta = theta+ - theta- (Lemke, the test oracle);
  (B) the gauge-anchored reduction: one boundary port r per island exchanges its
      current for its gap (i_r from the island's KCL, theta from w_r), a standard
      k-port LCP with no free variable (Lemke);
  (C) the closed form the settle reproduces: all OFF, theta at the centre of the
      interval the OFF diodes allow, v(p) = (v_a + v_C)/2 (DECISIONS F14).
Run: python3 gauge_mlcp.py   (NumPy only; imports the repository's Lemke oracle)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                                "python", "tests", "oracles"))
from lcp_reference import enumerate_lcp, lemke  # noqa: E402

R, C, V_F = 100.0, 1e-3, 0.7
H_E = 1e-7 * 0.02                     # h_e = 1e-7 T_ref (task 3.2's default), T_ref = 20 ms
F = np.array([[1.0, 1.0, 0.0, 0.0],   # island KCL: port currents into p ...
              [0.0, 0.0, -1.0, -1.0]])  # ... and out of n
S = -F.T @ np.ones(2)                 # d(port voltage)/d(theta): [-1, -1, +1, +1]


def port(v_a, v_c, g, pin):
    """Pinned k-port: v = u - Z i (+ S theta on the island's common mode)."""
    gc = 1.0 / R + C / H_E
    K = gc * np.array([[1.0, -1.0], [-1.0, 1.0]])
    K[pin, pin] += g
    b = (C * v_c / H_E) * np.array([1.0, -1.0])
    c = np.array([v_a, 0.0, -v_a, 0.0])
    u = c - F.T @ np.linalg.solve(K, b)
    Z = F.T @ np.linalg.solve(K, F)
    return u, Z


def mixed(M, q):
    """(A): theta = tp - tm; z = (i, tp, tm)."""
    k = len(q)
    s = S.reshape(-1, 1)
    A = np.block([[M, -s, s], [s.T, np.zeros((1, 2))], [-s.T, np.zeros((1, 2))]])
    z, w, piv, st = lemke(A, np.concatenate([q, [0.0, 0.0]]))
    return z[:k], z[k] - z[k + 1], piv, st


def reduced(M, q, r):
    """(B): z = (w_r, i_{-r}), w_hat = (i_r, w_{-r}). Returns H, q_hat and the maps."""
    k = len(q)
    sr = S[r]
    A = np.eye(k)
    A[r] = -sr * S
    A[r, r] = 0.0                        # i = A z  (i_r from S^T i = 0)
    th_row = sr * (M[r] @ A - np.eye(k)[r])   # theta = th_row z + sr q_r
    H = M @ A - np.outer(S, th_row)
    H[r] = A[r]
    qh = q - S * sr * q[r]
    qh[r] = 0.0
    return H, qh, A, th_row, sr * q[r]


def instant(v_a, v_c, R_on, g=1.0, pin=1, label=""):
    u, Z = port(v_a, v_c, g, pin)
    M = Z + R_on * np.eye(4)
    q = V_F - u
    ia, tha, pa, sa = mixed(M, q)
    wa = M @ ia + q - S * tha
    H, qh, A, th_row, th0 = reduced(M, q, r=0)
    z, wh, pb, sb = lemke(H, qh)
    ib = A @ z
    thb = th_row @ z + th0
    wb = M @ ib + q - S * thb
    sym = 0.5 * (H + H.T)
    # theta moves w_j by -S_j dtheta: OFF boundary ports bound it on both sides
    on_b = (ib > 1e-9) & (S != 0)
    if on_b.any():
        th_c, iv = thb, None
    else:
        # theta + d moves w_j to w_j - S_j d >= 0: S_j = +1 bounds d above, -1 below
        lo_d = max(-wb[j] for j in range(4) if S[j] < 0)
        hi_d = min(wb[j] for j in range(4) if S[j] > 0)
        th_c, iv = thb + 0.5 * (lo_d + hi_d), (thb + lo_d, thb + hi_d)
    wc = M @ ib + q - S * th_c
    v_p = np.linalg.solve(_K(g, pin), _b(v_c) + F @ ib)[0] + th_c if pin == 1 else None
    ens = enumerate_lcp(np.block([[M, -S.reshape(-1, 1), S.reshape(-1, 1)],
                                  [S.reshape(1, -1), np.zeros((1, 2))],
                                  [-S.reshape(1, -1), np.zeros((1, 2))]]),
                        np.concatenate([q, [0.0, 0.0]]))
    modes = sorted({tuple(int(x) for x in (e[0][:4] > 1e-9)) for e in ens})
    print(f"--- {label}: v_a = {v_a} V, v_C = {v_c} V, R_on = {R_on}, pin g = {g} at "
          f"{'pn'[pin]}")
    print(f"  (A) mixed LCP, Lemke: {sa}, {pa} pivots, mode {(ia > 1e-9).astype(int)}, "
          f"i = {np.array2string(ia, precision=6)}, min w = {wa.min():.3e}")
    print(f"  (B) reduced LCP, Lemke: {sb}, {pb} pivots, mode {(ib > 1e-9).astype(int)}, "
          f"i = {np.array2string(ib, precision=6)}, min w = {wb.min():.3e}, "
          f"|S^T i| = {abs(S @ ib):.1e}")
    print(f"      H's symmetric part: min eigenvalue {np.linalg.eigvalsh(sym).min():.3e} "
          f"(scale {np.abs(H).max():.3e}); diag H[r, r] = {H[0, 0]}")
    print(f"  every complementary mode (enumeration of (A)): {modes}")
    if iv is not None:
        print(f"  theta interval [{iv[0]:.9f}, {iv[1]:.9f}] V, centre {th_c:.9f} V; "
              f"v(p) = {v_p:.9f} V, closed form (v_a + v_C)/2 = {(v_a + v_c) / 2:.9f} V, "
              f"diff {v_p - (v_a + v_c) / 2:.2e}; with v_C at the end of the companion step "
              f"(v_C / (1 + h_e/RC)): diff {v_p - (v_a + v_c / (1 + H_E / (R * C))) / 2:.2e}; "
              f"centred gaps min {wc.min():.6f} V")
    else:
        print(f"  theta determined: {th_c:.9f} V (a boundary port conducts); v(p) = {v_p:.9f} V")
    return ib, th_c, v_p


def _K(g, pin):
    gc = 1.0 / R + C / H_E
    K = gc * np.array([[1.0, -1.0], [-1.0, 1.0]])
    K[pin, pin] += g
    return K


def _b(v_c):
    return (C * v_c / H_E) * np.array([1.0, -1.0])


def direct_on(v_a, v_c, R_on):
    """Mode {D1, D4} ON solved without any pin: v_n = V_F + R_on i4 (n -> ground)..."""
    # unknowns V_p, V_n, i (one current through D1, the load, D4); D1: v_a - V_p = V_F + R_on i
    # D4: V_n - 0 = V_F + R_on i ; load KCL at p: i = gc (V_p - V_n) - C v_c / h_e
    gc = 1.0 / R + C / H_E
    A = np.array([[1.0, 0.0, R_on], [0.0, 1.0, -R_on], [-gc, gc, 1.0]])
    rhs = np.array([v_a - V_F, V_F, -C * v_c / H_E])
    V_p, V_n, i = np.linalg.solve(A, rhs)
    return V_p, V_n, i


if __name__ == "__main__":
    np.set_printoptions(linewidth=140)
    print("1. OFF interval (the settle's case): every diode OFF, the island floats")
    ib, th, vp = instant(50.0, 90.0, 0.01, label="R_on = 0.01")
    instant(50.0, 90.0, 0.0, label="R_on = 0 (ideal)")
    print("   pin invariance (the reduced problem must not depend on the pin):")
    for g, pin in ((1e-6, 1), (1e6, 1)):
        ib2, th2, vp2 = instant(50.0, 90.0, 0.01, g=g, pin=pin, label=f"g = {g}")
        print(f"   -> v(p) moved by {vp2 - vp:.2e} V")
    print("\n2. conduction (D1 and D4 ON): theta is determined by the conducting ports")
    ib, th, vp = instant(95.0, 90.0, 0.01, label="R_on = 0.01")
    V_p, V_n, i = direct_on(95.0, 90.0, 0.01)
    print(f"   direct mode solve (no pin): V_n = {V_n:.9f} V, V_p = {V_p:.9f}, i = {i:.6f} A; "
          f"diff theta {th - V_n:.2e} V, v(p) {vp - V_p:.2e} V, i1 {ib[0] - i:.2e} A")
    ib, th, vp = instant(95.0, 90.0, 0.0, label="R_on = 0 (ideal)")
    V_p, V_n, i = direct_on(95.0, 90.0, 0.0)
    print(f"   direct mode solve (no pin): V_n = {V_n:.9f}, i = {i:.6f} A; diff theta "
          f"{th - V_n:.2e} V, i1 {ib[0] - i:.2e} A")
    print("\n3. the closing instant: v_a = 2 V_F + v_C / (1 + h_e/RC), the interval has zero "
          "width (a tie: i = 0 and w = 0 on the binding pair D1, D4)")
    v_close = 2 * V_F + 90.0 / (1 + H_E / (R * C))
    instant(v_close, 90.0, 0.01, label="R_on = 0.01, at the closing instant")
    instant(v_close - 1e-6, 90.0, 0.01, label="1 uV before it")
    instant(v_close + 1e-6, 90.0, 0.01, label="1 uV after it")
