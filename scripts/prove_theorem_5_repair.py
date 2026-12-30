#!/usr/bin/env python3
"""
Theorem 5 (iter-101 reviewer-repair addendum) — Quantitative analysis of:
  1. `data/repair_j1j4_flux_bdg.json`:
     - Optimized uniform-triangle complex U(1) flux Phi in [0, pi/2] (commensurate m*pi/12)
     - Optimized staggered flux (alpha=pi, beta in [-pi/2, 0]) connecting PI_FLUX -> CSL_pi2
     - Complex chiral d+id singlet pairing (Z2 BdG N_s x N_s particle-hole determinant)
       on SFS, PI_FLUX, and CSL vs real d_{x^2-y^2}, d_{xy}, and extended s-wave!
  2. `data/repair_j1j4_rvb_sw4.json`:
     - Genuine multi-start exact-gradient Adam reproduction of Yang & Li's (arXiv:2308.06711v2)
       signed 72-parameter real 4x6 U(1) RVB state (NO positive clamp!) on 12x6 AP and 12x12 AP
     - Complex-phase relaxation (144 real params: Re + Im chi_ij) of the reproduced 4x6 U(1) state
     - Direct comparison of pure J1-J4 (lambda=0) vs full O(t^4/U^3) J1-J2-J3-J4 (lambda=1:
       J2/J1=-0.072, J3/J1=+0.018, J4/J1=0.090) at U/t = 9.357113 on 12x6 AP VMC!
  3. `data/repair_j1j4_ed24.json`:
     - Exact ED lambda-interpolation on Ns=12 C6v (with wavefunction overlaps) and Ns=24 (4x6)
     - Direct comparison of pure J1-J4 vs full SW4 (J1-J2-J3-J4) across U/t = 8.0..12.0 on Ns=24!
"""

if not __debug__:
    raise SystemExit(2)

import json
import math
import os


def z_sep(ea, erra, eb, errb):
    return (ea - eb) / max(math.hypot(erra, errb), 1e-12)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d_fb = json.load(open(os.path.join(root, "data", "repair_j1j4_flux_bdg.json")))
    d_rv = json.load(open(os.path.join(root, "data", "repair_j1j4_rvb_sw4.json")))
    d_ed = json.load(open(os.path.join(root, "data", "repair_j1j4_ed24.json")))

    max_drift = 0.0

    # 1. Complex U(1) flux optimization
    print("=== (1) OPTIMIZED COMPLEX U(1) FLUX SCANS (12x6 AP, pure J1-J4) ===")
    flux_summary = []
    for blk in d_fb["complex_u1_flux_scan_12x6_AP"]:
        for arr in (blk["uniform_flux"], blk["staggered_flux"]):
            for x in arr:
                max_drift = max(max_drift, float(x["drift"]))
        best_u = min(blk["uniform_flux"], key=lambda r: r["E"])
        best_s = min(blk["staggered_flux"], key=lambda r: r["E"])
        sfs = next(r for r in blk["uniform_flux"] if abs(r["Phi_over_pi"]) < 1e-9)
        csl = next(r for r in blk["uniform_flux"] if abs(r["Phi_over_pi"] - 0.5) < 1e-9)
        pif = next(r for r in blk["staggered_flux"] if abs(r["beta_over_pi"]) < 1e-9)
        row = {
            "J4": blk["J4"],
            "SFS_E": sfs["E"], "SFS_err": sfs["E_err"],
            "CSL_pi2_E": csl["E"], "CSL_pi2_err": csl["E_err"],
            "PI_FLUX_E": pif["E"], "PI_FLUX_err": pif["E_err"],
            "best_unif_Phi_over_pi": best_u["Phi_over_pi"], "best_unif_E": best_u["E"], "best_unif_err": best_u["E_err"],
            "best_stag_beta_over_pi": best_s["beta_over_pi"], "best_stag_E": best_s["E"], "best_stag_err": best_s["E_err"],
            "best_complex_unif_minus_SFS": round(best_u["E"] - sfs["E"], 8),
            "best_complex_unif_minus_SFS_z": round(z_sep(best_u["E"], best_u["E_err"], sfs["E"], sfs["E_err"]), 3),
        }
        flux_summary.append(row)
        print(f"  J4={blk['J4']:5.3f}: SFS={sfs['E']:+.5f} CSL={csl['E']:+.5f} PI={pif['E']:+.5f} | "
              f"best_unif(Phi={best_u['Phi_over_pi']:.3f}pi)={best_u['E']:+.5f} | "
              f"best_stag(beta={best_s['beta_over_pi']:.3f}pi)={best_s['E']:+.5f}")

    # 2. Complex chiral d+id singlet pairing (Z2 BdG)
    print("\n=== (2) COMPLEX CHIRAL d+id vs REAL d / s PAIRING (12x6 AP, Z2 BdG) ===")
    bdg_summary = []
    for blk in d_fb["bdg_pairing_12x6_AP"]:
        for fm in blk["families"]:
            max_drift = max(max_drift, float(fm["drift"]))
        best_f = min(blk["families"], key=lambda r: r["E"])
        sfs_did = next(r for r in blk["families"] if r["name"] == "SFS_d_plus_id")
        csl_did = next(r for r in blk["families"] if r["name"] == "CSL_d_plus_id")
        pi_did = next(r for r in blk["families"] if r["name"] == "PI_d_plus_id")
        d_xy = next(r for r in blk["families"] if r["name"] == "SFS_d_xy")
        d_x2 = next(r for r in blk["families"] if r["name"] == "SFS_d_x2y2")
        s_ext = next(r for r in blk["families"] if r["name"] == "SFS_ext_s")
        row = {
            "J4": blk["J4"],
            "winner_bdg": best_f["name"], "winner_E": best_f["E"], "winner_err": best_f["E_err"], "winner_Delta": best_f["Delta"],
            "SFS_ext_s": s_ext, "SFS_d_x2y2": d_x2, "SFS_d_xy": d_xy,
            "SFS_d_plus_id": sfs_did, "PI_d_plus_id": pi_did, "CSL_d_plus_id": csl_did,
        }
        bdg_summary.append(row)
        print(f"  J4={blk['J4']:5.3f}: win={best_f['name']:13s} ({best_f['E']:+.5f}+/-{best_f['E_err']:.5f}, D={best_f['Delta']:.2f}) | "
              f"SFS(d+id)={sfs_did['E']:+.5f}(D={sfs_did['Delta']:.2f}) "
              f"PI(d+id)={pi_did['E']:+.5f}(D={pi_did['Delta']:.2f}) "
              f"CSL(d+id)={csl_did['E']:+.5f}(D={csl_did['Delta']:.2f})")

    # 3. Reproduced signed 4x6 U(1) RVB & complex 144-param relaxation
    print("\n=== (3) REPRODUCED SIGNED 4x6 U(1) RVB & COMPLEX RELAXATION (12x6 AP & 12x12 AP) ===")
    rvb_summary = []
    for blk in d_rv["reproduced_4x6_u1_12x6_AP"]:
        max_drift = max(max_drift, float(blk["real_4x6_drift"]), float(blk["cx_4x6_drift"]))
        pct = blk["real_4x6_pct_vs_SFS"]
        z_r_sfs = z_sep(blk["real_4x6_E"], blk["real_4x6_err"], blk["SFS_E"], blk["SFS_err"])
        z_c_r = z_sep(blk["cx_4x6_E"], blk["cx_4x6_err"], blk["real_4x6_E"], blk["real_4x6_err"])
        row = dict(blk)
        row["real_minus_SFS_z"] = round(z_r_sfs, 3)
        row["cx_minus_real_z"] = round(z_c_r, 3)
        rvb_summary.append(row)
        s144 = ""
        if "size_12x12_AP" in blk:
            z12 = blk["size_12x12_AP"]
            s144 = f" | 12x12 AP: SFS={z12['SFS_E']:+.5f} real={z12['real_4x6_E']:+.5f} ({z12['real_pct_vs_SFS']:+.2f}%) cx={z12['cx_4x6_E']:+.5f}"
        print(f"  J4={blk['J4']:5.3f}: SFS={blk['SFS_E']:+.5f} real_4x6={blk['real_4x6_E']:+.5f} ({pct:+.2f}%, {z_r_sfs:+.1f}s) | "
              f"cx_4x6={blk['cx_4x6_E']:+.5f} (cx-real={blk['cx_minus_real']:+.5f}, {z_c_r:+.1f}s, dPhi={blk['cx_max_flux_dev_rad']:.3f}rad){s144}")

    # 4. Full O(t^4/U^3) J1-J2-J3-J4 vs pure J1-J4 at U/t = 9.357113 (VMC 12x6 AP + ED Ns=12, 24)
    print("\n=== (4) FULL SW4 (J2/J1=-0.072, J3/J1=+0.018, J4/J1=0.09) vs PURE J1-J4 AT U/t=9.3571 ===")
    for blk in d_rv["full_sw4_vs_pure_j1j4_12x6_U9357"]:
        print(f"  VMC lam={blk['lambda']:.2f}: SFS={blk['SFS']['E']:+.5f} PI={blk['PI_FLUX']['E']:+.5f} "
              f"CSL={blk['CSL_pi2']['E']:+.5f} d+id={blk['SFS_d_plus_id']['E']:+.5f}(D={blk['SFS_d_plus_id']['Delta']:.2f}) "
              f"4x6={blk['real_4x6_U1']['E']:+.5f} ({blk['real_4x6_U1']['pct_vs_SFS']:+.2f}% vs SFS)")
    for blk in d_ed["lambda_interp_Ns24_4x6_U9357"]:
        print(f"  ED24 lam={blk['lambda']:.2f}: E0={blk['E0_per_site']:+.6f} S(K)={blk['S_K']:.4f} S(M)={blk['S_M']:.4f} "
              f"dimer_max={blk['dimer_max']:.5f} chi_q0={blk['chi_q0']:.5f}")
    print("  --- ED24 pure J1-J4 vs full SW4 across U/t = 8.0..12.0 ---")
    for blk in d_ed["j1j4_vs_full_sw4_Ns24_4x6"]:
        print(f"  U={blk['U']:7.4f} (J4/J1={blk['J4_over_J1']:.4f}): "
              f"pure[S(K)={blk['pure_S_K']:.4f}, dk={blk['pure_dimer_max']:.5f}] vs "
              f"full[S(K)={blk['full_S_K']:.4f}, dk={blk['full_dimer_max']:.5f}] "
              f"(ddk={blk['full_dimer_max']-blk['pure_dimer_max']:+.5f})")

    assert max_drift < 1e-6, f"Repair VMC max_drift exceeded 1e-6: {max_drift}"
    su2_12_endpoints = max(
        float(r["su2_err"]) for r in d_ed["lambda_interp_Ns12_U9357"]
        if abs(r["lambda"] - 0.0) < 1e-9 or abs(r["lambda"] - 1.0) < 1e-9
    )
    aniso_12_mid = max(float(r["su2_err"]) for r in d_ed["lambda_interp_Ns12_U9357"])
    assert su2_12_endpoints < 1e-9, f"Repair ED12 endpoint SU(2) err exceeded 1e-9: {su2_12_endpoints}"

    # Dynamic check: check whether real_4x6_E beat SFS at J4=0.15 (report honestly, never fake!)
    r015 = next(r for r in rvb_summary if abs(r["J4"] - 0.15) < 1e-9)
    reproduced_4x6_below_sfs_015 = bool(r015["real_4x6_E"] < r015["SFS_E"])
    cx_below_real_015 = bool(r015["cx_4x6_E"] < r015["real_4x6_E"] - 2.0 * math.hypot(r015["cx_4x6_err"], r015["real_4x6_err"]))

    out = {
        "theorem": "T5_iter101_reviewer_repair_complex_ansatz_4x6_u1_and_j2j3_survival",
        "max_repair_vmc_drift": max_drift,
        "ed12_endpoint_max_su2_err": su2_12_endpoints,
        "ed12_intermediate_e1_vs_avg_anisotropy_max": aniso_12_mid,
        "reproduced_4x6_below_sfs_at_J4_015": reproduced_4x6_below_sfs_015,
        "complex_4x6_beats_real_by_2sig_at_J4_015": cx_below_real_015,
        "complex_u1_flux_summary": flux_summary,
        "bdg_pairing_summary": bdg_summary,
        "reproduced_4x6_u1_summary": rvb_summary,
        "vmc_full_sw4_vs_pure_j1j4_U9357": d_rv["full_sw4_vs_pure_j1j4_12x6_U9357"],
        "ed12_lambda_interp_U9357": d_ed["lambda_interp_Ns12_U9357"],
        "ed24_lambda_interp_U9357": d_ed["lambda_interp_Ns24_4x6_U9357"],
        "ed24_j1j4_vs_full_sw4_U8_to_12": d_ed["j1j4_vs_full_sw4_Ns24_4x6"],
    }
    out_path = os.path.join(root, "data", "results_t5_repair.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"\nWrote {out_path} (max_drift={max_drift:.3e}, ed12_end_su2={su2_12_endpoints:.3e}, ed12_mid_aniso={aniso_12_mid:.4f}, 4x6<SFS@0.15={reproduced_4x6_below_sfs_015}, cx<real-2sig@0.15={cx_below_real_015})")


if __name__ == "__main__":
    main()
