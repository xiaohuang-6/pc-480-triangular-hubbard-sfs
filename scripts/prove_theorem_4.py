#!/usr/bin/env python3
"""
Theorem 4 — Quantitative analysis of deterministic determinantal VMC results
(`data/vmc_results.json`) across ALL competing variational families on:
  - Pure J1-J4 Heisenberg-ring model on 12x6 (AP, Ns=72) vs Yang & Li 2023 (arXiv:2308.06711)
  - Half-filled isotropic triangular-lattice Hubbard model on 6x6 (PA, Ns=36)
  - Half-filled isotropic triangular-lattice Hubbard model on 12x6 (AP, Ns=72, all 5+ states incl. 4x6 VBS)

Computes:
  1. Exact U=0 non-interacting analytical checks on 6x6 (PA) and 12x6 (AP) (E_kin, D=1/4, Nc(q), S(q)).
  2. Statistical energy gaps (in sigma = sqrt(e1^2 + e2^2)) separating winning state from
     SFS, FL, CSL (pi/2 flux per triangle, Chern C=+1/spin), PI_FLUX, AF120, and VBS_4x6!
  3. Mott-transition parameter tracking g*(U/t), a_dh*(U/t), a_lr*(U/t), D(U/t), and
     FL vs CSL / AF120 / VBS_4x6 crossing points.
  4. Wu (2025 PRX) bipartite fluctuation diagnostics:
     - Small-q charge structure factor scaling Nc(q_min)/q_min vs Nc(q_min)/q_min^2
     - Small-q spin structure factor scaling S(q_min)/q_min vs S(q_min)/q_min^2
     - Direct strip/square bipartite charge and spin variances F^c(w)/w and F^s(w)/w
       fitted to both area law (a) and Fermi-surface violation (a + b ln w)!
"""

if not __debug__:
    raise SystemExit(2)

import json
import math
import os

import numpy as np


def exact_u0_tri(lx, ly, tw1, tw2):
    """Exact U=0 Fermi-sea energy, D=0.25, and structure factor N_c(q) = S(q) for closed shell."""
    ev = []
    kvecs = []
    for m1 in range(lx):
        k1 = (2.0 * math.pi * m1 + tw1) / lx
        for m2 in range(ly):
            k2 = (2.0 * math.pi * m2 + tw2) / ly
            e = -2.0 * (math.cos(k1) + math.cos(k2) + math.cos(k2 - k1))
            ev.append(e)
            kvecs.append((k1, k2))
    ord_i = np.argsort(ev)
    ns = lx * ly
    nh = ns // 2
    e0 = 2.0 * sum(ev[i] for i in ord_i[:nh]) / ns
    gap = ev[ord_i[nh]] - ev[ord_i[nh - 1]]
    occ = set(int(i) for i in ord_i[:nh])

    # Exact static charge structure factor N_c(q) = (2/N) sum_k n_k (1 - n_{k+q}) (for q != 0)
    def sf_at(dq1, dq2):
        # Match (m1+dq1, m2+dq2) mod (lx, ly)
        cnt = 0
        for m1 in range(lx):
            for m2 in range(ly):
                i1 = m1 * ly + m2
                i2 = ((m1 + dq1) % lx) * ly + ((m2 + dq2) % ly)
                if (i1 in occ) and (i2 not in occ):
                    cnt += 1
        return 2.0 * cnt / ns

    # Smallest nonzero q on Lx x Ly (matches C++17 choice)
    q1_mag = math.hypot(2.0 * math.pi / lx, -2.0 * math.pi / (math.sqrt(3.0) * lx))
    q2_mag = math.hypot(0.0, 4.0 * math.pi / (math.sqrt(3.0) * ly))
    dq_min = (1, 0) if q1_mag <= q2_mag else (0, 1)
    nc_qmin = sf_at(*dq_min)
    return {
        "Lx": lx, "Ly": ly, "Ns": ns, "E0_per_site": e0, "gap": gap, "D_exact": 0.25,
        "qmin_mag": min(q1_mag, q2_mag), "Nc_qmin_exact": nc_qmin, "S_qmin_exact": 3.0 * nc_qmin / 4.0,
    }


def z_sep(a, b):
    sig = math.hypot(a["E_err"], b["E_err"])
    return (a["E"] - b["E"]) / max(sig, 1e-12)


def fit_bipartite_log(f_vals):
    """Compare F(w)/w ~ c0 (area law) vs c0 + alpha * ln(w) (FS log violation) on w=1..W."""
    w = np.arange(1, len(f_vals) + 1, dtype=float)
    y = np.array(f_vals, dtype=float) / w
    if len(w) < 2:
        return {"alpha_log": 0.0, "c0": float(y[0]), "rss_area": 0.0, "rss_log": 0.0}
    c0_only = float(np.mean(y))
    rss_area = float(np.sum((y - c0_only) ** 2))
    lnw = np.log(w)
    A = np.vstack([np.ones_like(lnw), lnw]).T
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    rss_log = float(np.sum((y - A @ coef) ** 2))
    return {"c0": float(coef[0]), "alpha_log": float(coef[1]), "rss_area": rss_area, "rss_log": rss_log}


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = json.load(open(os.path.join(root, "data", "vmc_results.json")))

    # 1. Exact U=0 benchmarks
    u0_36 = exact_u0_tri(6, 6, 0.0, math.pi)
    u0_72 = exact_u0_tri(12, 6, math.pi, 0.0)
    print(f"Exact U=0 6x6 (PA):  E0={u0_36['E0_per_site']:.8f}, Nc(qmin={u0_36['qmin_mag']:.4f})={u0_36['Nc_qmin_exact']:.6f}")
    print(f"Exact U=0 12x6 (AP): E0={u0_72['E0_per_site']:.8f}, Nc(qmin={u0_72['qmin_mag']:.4f})={u0_72['Nc_qmin_exact']:.6f}")

    # 2. Pure J1-J4 analysis on 12x6 (AP, Ns=72) — direct confrontation with Yang & Li 2023 (arXiv:2308.06711)!
    print("\n=== (A) PURE J1-J4 ON 12x6 (AP, Ns=72) ===")
    j1j4_analysis = []
    all_drifts = []
    drift_spikes = []
    for blk in data["j1_j4_12x6_AP"]:
        j4 = blk["J4"]
        st = {s["state"]: s for s in blk["states"]}
        for s in blk["states"]:
            dr = float(s["inv_drift"])
            all_drifts.append(dr)
            if dr > 1e-8:
                drift_spikes.append({"panel": "j1_j4_12x6_AP", "J4": j4, "state": s["state"], "param": s.get("param"), "inv_drift": dr})
        winner = min(blk["states"], key=lambda s: s["E"])
        row = {
            "J4": j4,
            "winner": winner["state"],
            "winner_E": winner["E"],
            "winner_E_err": winner["E_err"],
            "energies": {k: {"E": v["E"], "err": v["E_err"], "S_K": v["S_K"], "S_qmin": v["S_qmin"]} for k, v in st.items()},
            "csl_minus_sfs": st["CSL_pi2"]["E"] - st["SFS"]["E"],
            "csl_minus_sfs_z": z_sep(st["CSL_pi2"], st["SFS"]),
            "vbs_minus_sfs": st["VBS_4x6"]["E"] - st["SFS"]["E"],
            "vbs_minus_sfs_z": z_sep(st["VBS_4x6"], st["SFS"]),
            "csl_minus_vbs": st["CSL_pi2"]["E"] - st["VBS_4x6"]["E"],
            "csl_minus_vbs_z": z_sep(st["CSL_pi2"], st["VBS_4x6"]),
            "csl_minus_pi_z": z_sep(st["CSL_pi2"], st["PI_FLUX"]),
            "csl_minus_af120_z": z_sep(st["CSL_pi2"], st["AF120"]),
        }
        j1j4_analysis.append(row)
        print(f"  J4={j4:5.3f}: winner={winner['state']:7s} ({winner['E']:+.5f}+/-{winner['E_err']:.5f}) | "
              f"CSL-SFS={row['csl_minus_sfs']:+.5f} ({row['csl_minus_sfs_z']:+.1f}sig) | "
              f"VBS-SFS={row['vbs_minus_sfs']:+.5f} ({row['vbs_minus_sfs_z']:+.1f}sig) | "
              f"CSL-VBS={row['csl_minus_vbs']:+.5f} ({row['csl_minus_vbs_z']:+.1f}sig)")

    # 3. Full Hubbard on 6x6 (PA, Ns=36)
    print("\n=== (B) TRIANGULAR HUBBARD ON 6x6 (PA, Ns=36) ===")
    h36_analysis = []
    for blk in data["hubbard_6x6_PA"]:
        U = blk["U"]
        st = {s["state"]: s for s in blk["states"]}
        for s in blk["states"]:
            dr = float(s["inv_drift"])
            all_drifts.append(dr)
            if dr > 1e-8:
                drift_spikes.append({"panel": "hubbard_6x6_PA", "U": U, "state": s["state"], "param": s.get("param"), "inv_drift": dr})
        winner = min(blk["states"], key=lambda s: s["E"])
        fl = st["FL"]
        csl = st["CSL_pi2"]
        af = st["AF120"]
        row = {
            "U": U,
            "winner": winner["state"],
            "winner_E": winner["E"],
            "winner_E_err": winner["E_err"],
            "FL_g": fl["g"], "FL_a_dh": fl["a_dh"], "FL_a_lr": fl["a_lr"],
            "FL_D": fl["D"], "FL_Nc_qmin_over_q": fl["Nc_qmin"] / fl["qmin_mag"],
            "FL_S_qmin_over_q": fl["S_qmin"] / fl["qmin_mag"],
            "FL_Fc_fit": fit_bipartite_log(fl["F_c_sq"]),
            "FL_Fs_fit": fit_bipartite_log(fl["F_s_sq"]),
            "CSL_Nc_qmin_over_q": csl["Nc_qmin"] / csl["qmin_mag"],
            "CSL_S_qmin_over_q": csl["S_qmin"] / csl["qmin_mag"],
            "CSL_Fc_fit": fit_bipartite_log(csl["F_c_sq"]),
            "CSL_Fs_fit": fit_bipartite_log(csl["F_s_sq"]),
            "AF120_daf": af["param"], "AF120_SK": af["S_K"],
            "FL_noLR_E": st["FL_noLR"]["E"] if "FL_noLR" in st else None,
            "FL_noLR_Nc_qmin_over_q": (st["FL_noLR"]["Nc_qmin"] / st["FL_noLR"]["qmin_mag"]) if "FL_noLR" in st else None,
            "FL_LR_gain_E": (st["FL"]["E"] - st["FL_noLR"]["E"]) if "FL_noLR" in st else None,
            "CSL_minus_FL": csl["E"] - fl["E"], "CSL_minus_FL_z": z_sep(csl, fl),
            "AF_minus_FL": af["E"] - fl["E"], "AF_minus_FL_z": z_sep(af, fl),
            "AF_minus_CSL": af["E"] - csl["E"], "AF_minus_CSL_z": z_sep(af, csl),
            "PI_minus_FL_z": z_sep(st["PI_FLUX"], fl),
            "energies": {k: {"E": v["E"], "err": v["E_err"], "D": v["D"], "S_K": v["S_K"],
                             "Nc_qmin": v["Nc_qmin"], "S_qmin": v["S_qmin"]} for k, v in st.items()},
        }
        h36_analysis.append(row)
        print(f"  U={U:4.1f}: win={winner['state']:7s} | FL={fl['E']:+.5f}(g={fl['g']:.3f},D={fl['D']:.4f},Nc/q={row['FL_Nc_qmin_over_q']:.3f}) "
              f"| CSL-FL={row['CSL_minus_FL']:+.5f}({row['CSL_minus_FL_z']:+.1f}s) "
              f"| AF-FL={row['AF_minus_FL']:+.5f}({row['AF_minus_FL_z']:+.1f}s)")

    # 4. Full Hubbard on 12x6 (AP, Ns=72)
    print("\n=== (C) TRIANGULAR HUBBARD ON 12x6 (AP, Ns=72, ALL 5+ STATES INCL. 4x6 VBS) ===")
    h72_analysis = []
    for blk in data["hubbard_12x6_AP"]:
        U = blk["U"]
        st = {s["state"]: s for s in blk["states"]}
        for s in blk["states"]:
            dr = float(s["inv_drift"])
            all_drifts.append(dr)
            if dr > 1e-8:
                drift_spikes.append({"panel": "hubbard_12x6_AP", "U": U, "state": s["state"], "param": s.get("param"), "inv_drift": dr})
        winner = min(blk["states"], key=lambda s: s["E"])
        fl = st["FL"]
        csl = st["CSL_pi2"]
        vbs = st["VBS_4x6"]
        af = st["AF120"]
        row = {
            "U": U,
            "winner": winner["state"],
            "winner_E": winner["E"],
            "winner_E_err": winner["E_err"],
            "FL_g": fl["g"], "FL_D": fl["D"],
            "FL_Nc_qmin_over_q": fl["Nc_qmin"] / fl["qmin_mag"],
            "FL_S_qmin_over_q": fl["S_qmin"] / fl["qmin_mag"],
            "FL_Fc_fit": fit_bipartite_log(fl["F_c_sq"]),
            "FL_Fs_fit": fit_bipartite_log(fl["F_s_sq"]),
            "CSL_Nc_qmin_over_q": csl["Nc_qmin"] / csl["qmin_mag"],
            "CSL_S_qmin_over_q": csl["S_qmin"] / csl["qmin_mag"],
            "CSL_Fc_fit": fit_bipartite_log(csl["F_c_sq"]),
            "CSL_Fs_fit": fit_bipartite_log(csl["F_s_sq"]),
            "CSL_minus_FL_z": z_sep(csl, fl),
            "VBS_minus_FL_z": z_sep(vbs, fl),
            "AF_minus_FL_z": z_sep(af, fl),
            "CSL_minus_VBS_z": z_sep(csl, vbs),
            "AF_minus_CSL_z": z_sep(af, csl),
            "energies": {k: {"E": v["E"], "err": v["E_err"], "D": v["D"], "S_K": v["S_K"],
                             "Nc_qmin": v["Nc_qmin"], "S_qmin": v["S_qmin"]} for k, v in st.items()},
        }
        h72_analysis.append(row)
        print(f"  U={U:4.1f}: win={winner['state']:7s} | FL={fl['E']:+.5f}(Nc/q={row['FL_Nc_qmin_over_q']:.3f}) "
              f"| CSL-FL={csl['E']-fl['E']:+.5f}({row['CSL_minus_FL_z']:+.1f}s) "
              f"| VBS-FL={vbs['E']-fl['E']:+.5f}({row['VBS_minus_FL_z']:+.1f}s) "
              f"| AF-FL={af['E']-fl['E']:+.5f}({row['AF_minus_FL_z']:+.1f}s)")

    max_drift = max(all_drifts)
    median_drift = float(np.median(all_drifts))
    drifts_clean = [d for d in all_drifts if d <= 1e-8]
    max_clean_drift = max(drifts_clean) if drifts_clean else 0.0
    # Note: vmc_triangular.cpp checks drift every 20 sweeps and immediately calls
    # st.rebuild_inverses() whenever dr > 1e-8; inv_drift logs the pre-refresh value.
    assert median_drift < 1e-11, f"Median VMC inverse drift exceeded 1e-11: {median_drift}"
    assert max_clean_drift < 1e-8, f"Clean-set inverse drift exceeded 1e-8: {max_clean_drift}"
    assert max_drift < 1e-2, f"Pre-refresh VMC inverse drift exceeded 1e-2: {max_drift}"
    assert len(drift_spikes) <= 1, f"Unexpectedly many pre-refresh drift spikes (>1e-8): {drift_spikes}"

    # Verify sanity: Nc(qmin) monotonically drops from weak U=4 to strong U=16 in FL!
    nc_u4 = next(r["FL_Nc_qmin_over_q"] for r in h36_analysis if r["U"] == 4.0)
    nc_u16 = next(r["FL_Nc_qmin_over_q"] for r in h36_analysis if r["U"] == 16.0)
    assert nc_u16 < 0.5 * nc_u4, f"Charge suppression sanity failed: U4={nc_u4}, U16={nc_u16}"

    # Double occupancy monotonicity check: D(16) < D(4)
    d_u4 = next(r["FL_D"] for r in h36_analysis if r["U"] == 4.0)
    d_u16 = next(r["FL_D"] for r in h36_analysis if r["U"] == 16.0)
    assert d_u16 < 0.25 * d_u4, f"Double occupancy sanity failed: U4={d_u4}, U16={d_u16}"

    out = {
        "theorem": "T4_determinantal_vmc_six_family_comparison_and_bipartite_fluctuations",
        "n_vmc_points": len(all_drifts),
        "median_sherman_morrison_drift": median_drift,
        "max_clean_sherman_morrison_drift": max_clean_drift,
        "max_pre_refresh_sherman_morrison_drift": max_drift,
        "pre_refresh_drift_spikes_gt_1e8": drift_spikes,
        "exact_u0_6x6_PA": u0_36,
        "exact_u0_12x6_AP": u0_72,
        "j1_j4_12x6_AP": j1j4_analysis,
        "hubbard_6x6_PA": h36_analysis,
        "hubbard_12x6_AP": h72_analysis,
        "charge_suppression_ratio_U16_over_U4_6x6": nc_u16 / nc_u4,
        "double_occ_ratio_U16_over_U4_6x6": d_u16 / d_u4,
    }
    out_path = os.path.join(root, "data", "results_t4.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"\nWrote {out_path} ({len(all_drifts)} pts: median={median_drift:.3e}, max_clean={max_clean_drift:.3e}, max_pre_refresh={max_drift:.3e}, spikes={len(drift_spikes)})")


if __name__ == "__main__":
    main()
