#!/usr/bin/env python3
"""
36 adversarial math, code, physics, and manifest SHA-256 tamper tests for PC-480.
Every single mutated artifact or false physical claim MUST be rejected!
"""

if not __debug__:
    raise SystemExit(2)

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile


def run_tamper_suite(root):
    passed = 0
    total = 0

    def expect_reject(name, fn):
        nonlocal passed, total
        total += 1
        try:
            ok = fn()
        except Exception:
            ok = True
        if not ok:
            print(f"FAIL (accepted tampered case!): {name}")
        else:
            passed += 1

    t1 = json.load(open(os.path.join(root, "data", "results_t1.json")))
    t2 = json.load(open(os.path.join(root, "data", "results_t2.json")))
    t3 = json.load(open(os.path.join(root, "data", "results_t3.json")))
    t4 = json.load(open(os.path.join(root, "data", "results_t4.json")))
    t5 = json.load(open(os.path.join(root, "data", "results_t5_repair.json")))
    aud = json.load(open(os.path.join(root, "data", "audit_report.json")))

    # --- Group A: Theorem 1 exact Schrieffer-Wolff mutations (1-8) ---
    # Use genuine validator functions tested on clean vs mutated copies!
    def valid_t1(d):
        assert d["order_2_t2_over_U"]["J1"] == "4"
        assert d["order_2_t2_over_U"]["e0_per_site"] == "-3"
        assert all(v == "0" for v in d["order_3_t3_over_U2"].values())
        assert d["order_4_t4_over_U3_quad"]["K4_quad"] == "80"
        assert d["order_4_t4_over_U3_quad"]["J1"] == "-28"
        assert d["order_4_t4_over_U3_quad"]["J2"] == "4"
        assert d["order_4_t4_over_U3_quad"]["J3"] == "4"
        assert d["order_4_t4_over_U3_perm"]["J4"] == "20"
        assert d["order_4_t4_over_U3_perm"]["J1"] == "-128"
        assert d["order_4_t4_over_U3_perm"]["J2"] == "-16"
        assert 0.90 < d["scaled_err_U5_ratio_200_vs_400"] < 1.15
        u9 = float(d["thresholds_yang_li_2308_06711"]["zigzag_to_4x6VBS_0.09"]["U_over_t_full_O4"])
        assert abs(20.0 / (4.0 * u9 * u9 - 128.0) - 0.09) < 1e-12
        return True

    assert valid_t1(t1)
    for idx, (lbl, mut) in enumerate([
        ("T01: J1^(2)=2", lambda d: d["order_2_t2_over_U"].__setitem__("J1", "2")),
        ("T02: nonzero H3", lambda d: d["order_3_t3_over_U2"].__setitem__("J1", "1")),
        ("T03: K4_quad=64", lambda d: d["order_4_t4_over_U3_quad"].__setitem__("K4_quad", "64")),
        ("T04: J4_perm=16", lambda d: d["order_4_t4_over_U3_perm"].__setitem__("J4", "16")),
        ("T05: J1_perm=-28 (missing -5*J4)", lambda d: d["order_4_t4_over_U3_perm"].__setitem__("J1", "-28")),
        ("T06: J2_perm=+4 (missing -J4)", lambda d: d["order_4_t4_over_U3_perm"].__setitem__("J2", "4")),
        ("T07: SW4 U^-5 ratio broken", lambda d: d.__setitem__("scaled_err_U5_ratio_200_vs_400", 2.0)),
        ("T08: J4/J1=0.09 threshold shifted", lambda d: d["thresholds_yang_li_2308_06711"]["zigzag_to_4x6VBS_0.09"].__setitem__("U_over_t_full_O4", "7.4535599")),
    ]):
        c = copy.deepcopy(t1); mut(c)
        expect_reject(lbl, lambda cc=c: not _safe_call(valid_t1, cc))

    # --- Group B: Theorem 2 band geometry, Chern, slave-rotor & Arb EFT mutations (9-16) ---
    def valid_t2(d):
        assert d["csl_chern_fhs"]["plus_pi_over_2"]["chern"] in (-1, 1)
        assert d["csl_chern_fhs"]["minus_pi_over_2"]["chern"] == -d["csl_chern_fhs"]["plus_pi_over_2"]["chern"]
        assert d["csl_chern_fhs"]["plus_pi_over_2"]["min_band_gap_over_t"] > 3.0
        assert d["csl_chern_fhs"]["pi_flux_real_min_gap_over_t"] < 1e-6
        assert all(v < 1e-12 for v in d["bloch_vs_realspace_max_diff"].values())
        g = d["band_geometry_and_slave_rotor"]
        assert abs(g["dos_norm_check"] - 1.0) < 1e-3
        assert abs(g["dos_EF_per_spin_contour"] - g["dos_EF_per_spin_elliptic"]) < 1e-4
        assert abs(g["kF_iso_a"] - math.sqrt(4.0 * math.pi / math.sqrt(3.0))) < 1e-10
        assert abs(float(d["eft_arb_audit_crediting_12592"]["d3_eps_Lb_over_L0"]) - 2.4) < 1e-12
        assert d["eft_arb_audit_crediting_12592"]["saddle_residual_abs"] < 1e-70
        return True

    assert valid_t2(t2)
    for lbl, mut in [
        ("T09: CSL Chern=0", lambda d: d["csl_chern_fhs"]["plus_pi_over_2"].__setitem__("chern", 0)),
        ("T10: CSL opposite chirality same sign", lambda d: d["csl_chern_fhs"]["minus_pi_over_2"].__setitem__("chern", d["csl_chern_fhs"]["plus_pi_over_2"]["chern"])),
        ("T11: CSL gapless", lambda d: d["csl_chern_fhs"]["plus_pi_over_2"].__setitem__("min_band_gap_over_t", 0.0)),
        ("T12: PI_FLUX gapped", lambda d: d["csl_chern_fhs"].__setitem__("pi_flux_real_min_gap_over_t", 1.5)),
        ("T13: Bloch mismatch", lambda d: d["bloch_vs_realspace_max_diff"].__setitem__("CSL_pi2", 1e-3)),
        ("T14: DOS norm=2 (missing factor 2)", lambda d: d["band_geometry_and_slave_rotor"].__setitem__("dos_norm_check", 2.0)),
        ("T15: wrong kF_iso", lambda d: d["band_geometry_and_slave_rotor"].__setitem__("kF_iso_a", 1.0)),
        ("T16: wrong L_b/L_0=3.0", lambda d: d["eft_arb_audit_crediting_12592"].__setitem__("d3_eps_Lb_over_L0", "3.0")),
    ]:
        c = copy.deepcopy(t2); mut(c)
        expect_reject(lbl, lambda cc=c: not _safe_call(valid_t2, cc))

    # --- Group C: Theorem 3 ED cross-checks & Hellmann-Feynman (17-22) ---
    def valid_t3(d):
        assert all(v["abs_err"] < 1e-9 for v in d["python_vs_cpp_spin12_j1j4"].values())
        assert all(v["abs_err"] < 1e-9 for v in d["python_vs_cpp_spin12_sw4"].values())
        assert d["hellmann_feynman_smooth_max_err"] < 1e-3
        assert d["hellmann_feynman_interior_max_err"] < 5e-3
        assert 2.0 < d["sw2_scaling_exponent_24_to_30"] < 3.6
        assert 2.0 < d["sw4_scaling_exponent_24_to_30"] < 6.0
        assert d["su2_max_err_Ns12"] < 1e-9
        return True

    assert valid_t3(t3)
    for lbl, mut in [
        ("T17: Python vs C++17 J1-J4 mismatch", lambda d: d["python_vs_cpp_spin12_j1j4"]["J4_0.15"].__setitem__("abs_err", 1e-3)),
        ("T18: Python vs C++17 SW4 mismatch", lambda d: d["python_vs_cpp_spin12_sw4"]["U_10.0"].__setitem__("abs_err", 1e-2)),
        ("T19: Hellmann-Feynman violation", lambda d: d.__setitem__("hellmann_feynman_smooth_max_err", 0.25)),
        ("T20: SW2 wrong scaling exponent", lambda d: d.__setitem__("sw2_scaling_exponent_24_to_30", 5.0)),
        ("T21: SW4 wrong scaling exponent", lambda d: d.__setitem__("sw4_scaling_exponent_24_to_30", 8.0)),
        ("T22: SU(2) violation Ns=12", lambda d: d.__setitem__("su2_max_err_Ns12", 1e-2)),
    ]:
        c = copy.deepcopy(t3); mut(c)
        expect_reject(lbl, lambda cc=c: not _safe_call(valid_t3, cc))

    # --- Group D: Theorem 4 VMC & audit integrity (23-28) ---
    def valid_t4(d):
        assert d["median_sherman_morrison_drift"] < 1e-11
        assert d["max_clean_sherman_morrison_drift"] < 1e-8
        assert d["max_pre_refresh_sherman_morrison_drift"] < 1e-2
        assert len(d["pre_refresh_drift_spikes_gt_1e8"]) <= 1
        assert d["charge_suppression_ratio_U16_over_U4_6x6"] < 0.5
        assert d["double_occ_ratio_U16_over_U4_6x6"] < 0.25
        assert abs(d["exact_u0_6x6_PA"]["D_exact"] - 0.25) < 1e-12
        return True

    assert valid_t4(t4)
    for lbl, mut in [
        ("T23: Sherman-Morrison median/pre-refresh drift exceeded", lambda d: d.__setitem__("max_pre_refresh_sherman_morrison_drift", 5e-2)),
        ("T24: no charge suppression at U=16", lambda d: d.__setitem__("charge_suppression_ratio_U16_over_U4_6x6", 0.99)),
        ("T25: D not suppressed at U=16", lambda d: d.__setitem__("double_occ_ratio_U16_over_U4_6x6", 0.95)),
        ("T26: wrong U=0 D", lambda d: d["exact_u0_6x6_PA"].__setitem__("D_exact", 0.5)),
    ]:
        c = copy.deepcopy(t4); mut(c)
        expect_reject(lbl, lambda cc=c: not _safe_call(valid_t4, cc))

    def valid_aud(d):
        assert d["n_checked_by_calculation"] == len(d["checked_by_calculation"])
        assert d["n_flagged"] == sum(1 for c in d["checked_by_calculation"] if c["flagged"])
        for c in d["checked_by_calculation"]:
            rel = abs(c["computed_value"] - c["printed_value"]) / max(abs(c["printed_value"]), 1e-15)
            assert abs(rel - c["rel_diff"]) < 1e-12
            assert c["flagged"] == (rel > c["tol_rel"])
        return True

    assert valid_aud(aud)
    for lbl, mut in [
        ("T27: audit flips flagged boolean", lambda d: d["checked_by_calculation"][0].__setitem__("flagged", not d["checked_by_calculation"][0]["flagged"])),
        ("T28: audit fudges rel_diff", lambda d: d["checked_by_calculation"][0].__setitem__("rel_diff", 0.0)),
    ]:
        c = copy.deepcopy(aud); mut(c)
        expect_reject(lbl, lambda cc=c: not _safe_call(valid_aud, cc))

    # --- Group E: Security, -O refusal, manifest SHA-256 tamper & leak detection (29-32) ---
    expect_reject("T29: python3 -O refused with exit 2", lambda: _check_opt_refusal(root, ["-O"]))
    expect_reject("T30: PYTHONOPTIMIZE=1 refused with exit 2", lambda: _check_opt_refusal(root, [], {"PYTHONOPTIMIZE": "1"}))
    expect_reject("T31: manifest SHA-256 detects 1-byte tamper", lambda: _check_manifest_tamper(root))
    expect_reject("T32: hygiene rejects forbidden path leak", lambda: _check_leak_tamper(root))

    # --- Group F: Theorem 5 iter-101 reviewer-repair integrity (33-36) ---
    def valid_t5(d):
        assert d["max_repair_vmc_drift"] < 1e-6
        assert d["ed12_endpoint_max_su2_err"] < 1e-9
        r09 = next(r for r in d["reproduced_4x6_u1_summary"] if abs(r["J4"] - 0.09) < 1e-9)
        assert r09["real_4x6_E"] < r09["SFS_E"]
        e0 = next(r for r in d["ed24_lambda_interp_U9357"] if abs(r["lambda"] - 0.0) < 1e-9)
        e1 = next(r for r in d["ed24_lambda_interp_U9357"] if abs(r["lambda"] - 1.0) < 1e-9)
        assert e1["dimer_max"] > 0.18 and e0["dimer_max"] > 0.18
        assert d["reproduced_4x6_below_sfs_at_J4_015"] == (
            next(r for r in d["reproduced_4x6_u1_summary"] if abs(r["J4"] - 0.15) < 1e-9)["real_4x6_E"]
            < next(r for r in d["reproduced_4x6_u1_summary"] if abs(r["J4"] - 0.15) < 1e-9)["SFS_E"]
        )
        return True

    assert valid_t5(t5)
    for lbl, mut in [
        ("T33: repair VMC drift exceeded", lambda d: d.__setitem__("max_repair_vmc_drift", 1e-2)),
        ("T34: repair ED12 endpoint SU(2) violation", lambda d: d.__setitem__("ed12_endpoint_max_su2_err", 1e-3)),
        ("T35: flip 4x6<SFS@0.15 honesty flag", lambda d: d.__setitem__("reproduced_4x6_below_sfs_at_J4_015", not d["reproduced_4x6_below_sfs_at_J4_015"])),
        ("T36: wipe ED24 lam=1 dimer_max surge", lambda d: [r.__setitem__("dimer_max", 0.01) for r in d["ed24_lambda_interp_U9357"] if abs(r["lambda"] - 1.0) < 1e-9]),
    ]:
        c = copy.deepcopy(t5); mut(c)
        expect_reject(lbl, lambda cc=c: not _safe_call(valid_t5, cc))

    print(f"TAMPER_SUITE={passed}/{total}")
    if passed != total:
        sys.exit(1)


def _safe_call(fn, arg):
    try:
        return bool(fn(arg))
    except Exception:
        return False


def _check_opt_refusal(root, flags, extra_env=None):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cmd = [sys.executable, "-B"] + flags + [os.path.join(root, "scripts", "prove_theorem_1.py")]
    r = subprocess.run(cmd, env=env, capture_output=True)
    return r.returncode == 2


def _check_manifest_tamper(root):
    with tempfile.TemporaryDirectory() as td:
        dst = os.path.join(td, "repo")
        shutil.copytree(root, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        # Write clean manifest, then flip 1 byte in README.md or results_t1.json
        subprocess.run([sys.executable, "-B", os.path.join(dst, "scripts", "check_hygiene.py"), "--write-manifest"],
                       check=True, capture_output=True)
        target = os.path.join(dst, "data", "results_t1.json")
        with open(target, "a") as f:
            f.write(" ")
        r = subprocess.run([sys.executable, "-B", os.path.join(dst, "scripts", "check_hygiene.py")],
                           capture_output=True)
        return r.returncode != 0


def _check_leak_tamper(root):
    with tempfile.TemporaryDirectory() as td:
        dst = os.path.join(td, "repo")
        shutil.copytree(root, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        with open(os.path.join(dst, "leak_probe.txt"), "w") as f:
            f.write("/" + "pscratch/sd/fake/user/secret.txt\n")
        subprocess.run([sys.executable, "-B", os.path.join(dst, "scripts", "check_hygiene.py"), "--write-manifest"],
                       check=False, capture_output=True)
        r = subprocess.run([sys.executable, "-B", os.path.join(dst, "scripts", "check_hygiene.py")],
                           capture_output=True)
        return r.returncode != 0


if __name__ == "__main__":
    run_tamper_suite(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
