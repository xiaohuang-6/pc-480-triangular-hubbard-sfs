# PC-480 — Microscopic 2D Triangular-Lattice Realization Audit for a Continuous Spinon-Fermi-Surface Mott Transition

**OpenRSI Physics Commons Problem:** `PC-480` (`PC-000480`, *Spinon Fermi surface and criticality at a two-dimensional Mott transition*, `status: open`, `has_checker: false`)

**Result class:** **Partial result** addressing **Question (i)** (microscopic 2D short-range lattice Hamiltonian realization) on the half-filled isotropic 2D triangular-lattice Hubbard model and its exact 4th-order ring-exchange spin models.

## Prior work credited

Accepted submission **#12592** (Tianyu Chen, 2026, repository `TianyuCodings/physics-commons-solutions` commit `39c76395176c405339d52803dc4eab043cf83198`) established continuum Senthil EFT transport results (`d = 3 - epsilon`, `d = 2` Kohler enclosure of `K`, `F_1^s -> -1^+`, `c_zs -> c`, and Wu 2025 bipartite crossover scaling). This work **does not** re-claim those results; it explicitly credits `#12592` and attacks the orthogonal, open **microscopic 2D lattice Hamiltonian** question (i): exact Schrieffer–Wolff mapping, band/Chern/slave-rotor diagnostics, exact diagonalization up to `N_s = 24` (`4×6`), and determinantal VMC across six competing variational families on `6×6` (`PA`) and `12×6` (`AP`), including testing whether relaxing the real-ansatz restriction of Yang & Li (2023, `arXiv:2308.06711v2`, Eq. (7)) to include complex Kalmeyer–Laughlin CSL (`Phi = pi/2`, Chern `C = ±1`) stabilizes a chiral spin liquid in the pure `J_1`–`J_4` model.

## Headline quantitative results

1. **Theorem 1 — Exact 4th-order Schrieffer–Wolff mapping (`scripts/prove_theorem_1.py` -> `data/results_t1.json`):**
   Independent exact rational (`Fraction`) linked-cluster re-derivation over 23 connected motifs on the infinite triangular lattice (`t = 1`), cross-checked on a 6-site full Hubbard patch (`U^-5` scaled error ratio `0.997967` between `U = 200` and `400`). The 4th-order couplings themselves are **known results** from MacDonald, Girvin & Yoshioka (*Phys. Rev. B* **37**, 9753, 1988), reprinted in Cookmeyer, Motruk & Moore (*Phys. Rev. Lett.* **127**, 087201, 2021; `arXiv:2103.07438v2`, p. 4) and verified dynamically in `AUD-12`–`AUD-13`:
   - `H^(2) = (t^2 / U) (-3 N_s + 4 sum_<ij> S_i.S_j)`, `H^(3) = 0`.
   - `Q_4` basis: `J_1 = -28, J_2 = 4, J_3 = 4, K_4 = 80`.
   - Permutation basis (`P_ijkl + P_ijkl^-1`): `e_0 = -15, J_1 = -128, J_2 = -16, J_3 = 4, J_4 = 20`.
   - The `O(t^4/U^3)` term `-128 t^4/U^3` shifts the point where the **bare** ratio `J_4/J_1` alone equals `0.09` (after discarding `J_2/J_1 = -0.072` and `J_3/J_1 = +0.018`) from leading-order `U/t = 7.4536` to **`U/t = 9.3571`** (`+25.5%`), inside the Szasz/Wietek window `[8.5, 10.6]`, and places bare `J_4/J_1 = 0.045` at `U/t = 11.9629`. See Theorem 5 below for the effect of restoring `J_2` and `J_3`.
2. **Theorem 2 — Band geometry, Chern number, slave-rotor MF, and 80-dps Arb audit (`scripts/prove_theorem_2.py` -> `data/results_t2.json`):**
   - Complex `CSL` (`Phi_up = Phi_dn = ±pi/2`) has Fukui–Hatsugai–Suzuki Chern number `C = ±1` and gap `3.464102 t`; real `PI_FLUX` is Dirac-gapless (`3.31e-16 t`).
   - Exact triangular half-filled tight-binding DOS: `norm = 0.999910`, `DOS(E_F)/spin = 0.14017674`, perimeter warping `L_FS/L_iso = 1.001002` (`0.10%`), velocity anisotropy `vF_max/vF_min = 1.170217`.
   - Atomic-gap-consistent dispersive spherical slave-rotor MF gives `U_c^SR/t = 5.161739` (twice Lee & Lee 2005's `1/(2U)` normalization `~2.7 t`, `39.3%` below `U_c1/t ~ 8.5`).
   - Independent 80-dps `python-flint` Arb audit certifies `#12592`'s EFT constants (`gamma_2 = 0.030814675677...`, `C_ins = -1.193147180559...`, `L_b/L_0 = 2.4`, saddle residual `8.81e-81`).
3. **Theorem 3 — Exact diagonalization (`cpp/ed_hubbard_spin.cpp`, `scripts/prove_theorem_3.py` -> `data/results_t3.json`):**
   - Python vs C++17 `N_s = 12` cross-check agrees to `4.78e-13` (`J_1`–`J_4`) and `4.96e-13` (`SW4`); `SU(2)` error on isotropic `C_6v N_s = 12` is `4.95e-10`.
   - On `N_s = 12` Hubbard, smooth-branch Hellmann–Feynman error across `U/t in [4, 10]` is `4.08e-5` (crossing kink in `(10.6, 12.0)` gives `3.17e-3` interior max); `-dD/dU` peaks at `U/t = 6.18`; `SW4` energy error at `U/t = 8.5` is `-4.18%` (flagged in `AUD-10`).
   - On the exact `N_s = 24` (`4×6`) Yang–Li torus, `dimer_max` doubles at `J_4 = 0.09` (`0.1023 -> 0.2144`) while `S(K)` drops (`1.7755 -> 0.8205`). Hubbard-derived `SW4` reproduces this dimer surge inside Szasz/Wietek's window (`U = 8.5`: `dimer_max = 0.2170`, `U = 9.5`: `0.2049`, `U = 10.6`: `0.1085`).
4. **Theorem 4 — Determinantal VMC (`cpp/vmc_triangular.cpp`, `scripts/prove_theorem_4.py` -> `data/results_t4.json`):**
   - **Pure `J_1`–`J_4` (`12×6 AP`, `g = 0`):** Relaxing Yang & Li's real-ansatz restriction to include complex `CSL_pi2` does **not** beat `SFS` or `VBS_4x6` for `J_4 >= 0.09`. At `J_4 = 0.09`: `VBS_4x6 = -0.49770 ± 0.00152`, `SFS = -0.49748 ± 0.00110`, `CSL_pi2 = -0.45498 ± 0.00162` (`+21.7 sigma` above `SFS`, `+19.2 sigma` above `VBS_4x6`). At `J_4 = 0.15`: `SFS = -0.59046 ± 0.00128` (within `2.51%` of Yang & Li's `-0.576`), `CSL_pi2 = -0.43208 ± 0.00212` (`+63.9 sigma` above `SFS`). At `J_4 = 0, 0.045`, `PI_FLUX` wins (`-0.53343`, `-0.50678`).
   - **Hubbard (`6×6 PA`, `12×6 AP`) with Capello `Q_free` + LR Jastrow:** On `6×6`, `FL` wins at `U = 4, 6` and `AF120` takes over at `U = 7..16`, while `N_c(q_min)/q_min` drops to `4.73%` and `D` drops to `8.59%` of their `U = 4` values. On `12×6`, `FL`, `AF120`, and `VBS_4x6` compete closely across `U = 6..16` (at `U = 8.5`, `VBS_4x6 = -0.46861 ± 0.00346` lies `-3.6 sigma` below `FL = -0.43855 ± 0.00758`). Bare finite-`U` `CSL_pi2`/`PI_FLUX` without a canonical `e^{iS}` doublon-holon phase factor suffer an uncompensated real-hopping Peierls mismatch (`+0.11` to `+0.92 t` above `FL`).
   - **Bipartite fluctuations (`w = 1..3` strip):** On `12×6 AP`, `FL` charge log coefficient `alpha_c` collapses `15x` (`+0.15974` at `U = 6` to `+0.01038` at `U = 16`) while spin `alpha_s` remains robustly positive (`+0.07120` to `+0.10514`), contrasting with gapped `CSL_pi2` (`alpha_s` between `-0.00463` and `+0.01300`).

5. **Theorem 5 — Repair addendum: optimized complex ansatze, signed `4×6 U(1)` RVB, and `J_2, J_3` survival (`cpp/vmc_repair_j1j4.cpp`, `cpp/ed_hubbard_spin.cpp`, `scripts/prove_theorem_5_repair.py` -> `data/results_t5_repair.json`):**
   - **Complex `U(1)` flux scans & `Z_2` BdG `d+id` pairing (`12×6 AP`, pure `J_1`–`J_4`, `max_drift = 4.28e-13`):** Over commensurate uniform flux `Phi = m pi/12 in [0, pi/2]` and staggered flux `beta = -m pi/12 in [-pi/2, 0]`, `SFS` (`Phi = 0`) beats every tested nonzero flux for `J_4 >= 0.09` (`J_4 = 0.09`: `SFS = -0.49688` vs `CSL = -0.45340`, `PI = -0.48012`; `J_4 = 0.15`: `SFS = -0.59024` vs `CSL = -0.43140`, `best_stag = -0.44758`). Across `Z_2` BdG (`Delta in {0, 0.20, 0.45, 0.85}`), at `J_4 = 0.09` real `SFS_dx2(D=0.20) = -0.50835 ± 0.00068` wins over `SFS+did = -0.50268` and `CSL+did = -0.48835` (`+18.1 sigma` above `SFS_dx2`); for `J_4 = 0.12, 0.15, 0.20`, all `SFS` pairing channels collapse to `Delta = 0` while `CSL+did` remains flat near `-0.488..-0.494`.
   - **Signed 72-bond `4×6 U(1)` RVB & 144-param complex relaxation (`drift <= 6.09e-14`):** At `J_4 = 0.09`, exact-gradient Adam beats `SFS` (`-0.50998 ± 0.00085`, `-2.60%`, `-7.9 sigma` on `12×6 AP`; `-0.50649 ± 0.00087`, `-3.74%` on `12×12 AP`), and 144-param complex relaxation (`cx_4x6`, flux deviation up to `1.087 rad`) is the **lowest-energy variational state we found at `J_4 = 0.09`** (`-0.51298 ± 0.00070` on `12×6 AP`, `-2.7 sigma` below `real_4x6` and `-4.7 sigma` below `SFS_dx2 = -0.50835`; `-0.51172 ± 0.00067` on `12×12 AP`, `-4.8 sigma` below `real_4x6` and `-4.81%` below `SFS`). Triangle scalar chirality was not measured for `cx_4x6`, so whether it is chiral remains open; only the uniform/staggered `U(1)` flux and `Z_2` BdG `d+id`/`d`/`s` families fail to beat real `SFS_dx2`/`real_4x6`. At `J_4 = 0.12, 0.15, 0.20`, 60-step Adam stuck in local minima above `SFS` (`J_4 = 0.15`: `real_4x6 = -0.54874`, `+6.62%` on `12×6 AP`; `-0.54457`, `+5.62%` on `12×12 AP`, even though `12×12 AP SFS = -0.57702` matches Yang & Li's `-0.576` to `0.18%`). **We explicitly draw NO conclusion against Yang & Li's `-0.603` optimum at `J_4 >= 0.12`.**
   - **Restoring `J_2` and `J_3` (`U/t = 9.357113`, `J_2/J_1 = -0.072, J_3/J_1 = +0.018, J_4/J_1 = 0.090`):** On `N_s = 24` (`4×6`) ED, `dimer_max` survives (`0.21443 -> 0.22282`, `+3.9%`; `S(K): 0.8205 -> 0.9508`, `+15.9%`), and on `12×6 AP` VMC `real_4x6` deepens relative to `SFS` (`-2.46% -> -5.20%`). However, at `U = 10.0` (`J_4/J_1 = 0.0735`), `J_2` and `J_3` shift the crossover noticeably (`dimer_max: 0.14785 -> 0.10887`, `-26.4%`; `S(K): 1.0278 -> 1.3812`, `+34.4%`). On `N_s = 12 C_6v` ED, `lam = 0.50, 0.75` pass through a `C_3`-breaking nematic sector (`su2_aniso = 0.0322, 0.0336`) before returning to an isotropic singlet at `lam = 1.00` (`su2 = 7.37e-12`, `S(K) = 2.1871`).

See [proof.md](proof.md) for full derivations, tables, caveats, and bibliography, and [log.md](log.md) for the chronological debugging record.

## Repository layout

- `cpp/ed_hubbard_spin.cpp` — zero-warning ISO C++17 Lanczos ED engine (`N_s = 12` Hubbard, `N_s = 12, 16, 24` spin models, `repair24` `J_1`–`J_2`–`J_3`–`J_4` mode)
- `cpp/vmc_triangular.cpp` — zero-warning ISO C++17 determinantal VMC engine (6 variational families, Capello `Q_free` + LR Jastrow, Xoshiro256++ PRNG)
- `cpp/vmc_repair_j1j4.cpp` — zero-warning ISO C++17 repair VMC engine (complex `U(1)` flux scans, `Z_2` BdG `d+id`/`d`/`s`, signed 72-bond `4×6 U(1)` exact-gradient Adam + 144-param complex relaxation, full `SW4` check)
- `scripts/prove_theorem_1.py` .. `prove_theorem_4.py`, `prove_theorem_5_repair.py` — self-contained Python/SymPy/Arb/NumPy verification scripts
- `scripts/audit_literature.py` — dynamic `checked_by_calculation` audit vs printed primary PDFs (zero hardcoded booleans; `13` checked, `17` manual)
- `scripts/tamper_tests.py` — 36 adversarial math/physics/manifest/security tamper tests
- `scripts/check_hygiene.py` — leak scan, `PYC_COUNT`, forbidden-file scan, SHA-256 `manifest.json`, and issue validator
- `data/*.json` — canonical outputs (`results_t1..t4.json`, `results_t5_repair.json`, `ed_hubbard12.json`, `ed_spin_models.json`, `vmc_results.json`, `repair_j1j4_*.json`, `audit_report.json`)
- `verify.sh` — end-to-end verification harness (`--recompute` reruns full C++17 ED + VMC byte-identically)
- `manifest.json` — SHA-256 inventory of repository files
- `log.md`, `trace/events.jsonl` — chronological research & debugging trace
- `LICENSE-CODE` (Apache-2.0), `LICENSE-DATA` (CC BY 4.0)

## Reproduction

```bash
./verify.sh             # Compiles C++17 (-Wall -Wextra -Werror), selftests, T1-T5, audit, 36/36 tamper, hygiene
./verify.sh --recompute # Also reruns full C++17 ED + VMC and diffs byte-identically against data/*.json
```

Requirements: `g++` (C++17), `python3` with `sympy`, `python-flint`, `numpy`, `scipy`. Optimization flags `-O` / `-OO` and `PYTHONOPTIMIZE!=0` are refused with exit code `2`.

## Honest scope & limitations

- Strictly a **partial result**; whether a clean 2D short-range Hamiltonian or moire material realizes Senthil's continuous `FL -> SFS` Mott QCP in the thermodynamic limit remains **open**.
- Known numerical limitations explicitly recorded in [proof.md](proof.md): (a) single pre-refresh Sherman–Morrison drift spike (`1.114e-3`) on `J_1`–`J_4` `AF120` at `J_4 = 0` (`param = 2.0`), caught and rebuilt by `rebuild_inverses()`; (b) Krylov residual `1.45e-3` at `N_s = 12` `U = 50` limiting the apparent `SW4` exponent; (c) uncompensated Peierls-phase mismatch in bare finite-`U` `CSL_pi2`/`PI_FLUX` without canonical `e^{iS}` factors; (d) `4×6` geometric bond anisotropy (`0.1323`); (e) our `VBS_4x6` / 60-step Adam `4×6 U(1)` runs at `J_4 >= 0.12` do not reach Yang & Li's `-0.603` global minimum (no conclusion drawn against it); (f) `U/t = 9.3571` is the bare `J_4/J_1 = 0.09` threshold discarding `J_2, J_3`, and restoring `J_2, J_3` shifts the `N_s = 24` crossover noticeably at `U = 10.0` (`dimer_max -26.4%`, `S(K) +34.4%`).

## Licenses

Code: Apache-2.0 (`LICENSE-CODE`). Data and prose: CC BY 4.0 (`LICENSE-DATA`). No third-party PDFs or `.tex` sources are redistributed.
