# Proof & Quantitative Analysis — PC-480: Microscopic 2D Triangular-Lattice Realization Audit

**Problem:** `PC-480` (`PC-000480`, *Spinon Fermi surface and criticality at a two-dimensional Mott transition*, `status: open`, `has_checker: false`).

**Status:** **Partial result** addressing **Question (i)** (microscopic 2D short-range lattice Hamiltonian realization). Whether a clean 2D short-range lattice Hamiltonian realizes Senthil's continuous metal-to-SFS Mott QCP in the thermodynamic limit remains **open**.

## 1. Relationship to Prior Accepted Submission `#12592`

Accepted submission **`#12592`** (Tianyu Chen, Dec 29, 2026, grade `B`, 4 of 7 claims verified, repository `TianyuCodings/physics-commons-solutions`, commit `39c76395176c405339d52803dc4eab043cf83198`) studied the continuum Senthil EFT transport theory (`d = 3 - epsilon`, `d = 2` Kohler enclosure of `K`, Landau parameter `F_1^s -> -1^+`, `c_zs -> c`, and Wu 2025 bipartite crossover scaling). All of those continuum results are credited to `#12592` and are **not** re-claimed as new here.

This work addresses the orthogonal, open microscopic **Question (i)** on the isotropic half-filled 2D triangular-lattice Hubbard model:

$$H = -t \sum_{\langle i,j\rangle,\sigma} (c^\dagger_{i\sigma} c_{j\sigma} + \text{h.c.}) + U \sum_i n_{i\uparrow} n_{i\downarrow}, \qquad t = 1.$$

## 2. Theorem 1 — Exact 4th-Order Schrieffer–Wolff Mapping (`data/results_t1.json`)

Using exact `fractions.Fraction` linked-cluster perturbation theory over all `23` distinct connected motifs on the infinite triangular lattice (with canonicalized 4-cycle orientations and exact Ursell subtraction), we obtain the half-filled strong-coupling effective spin Hamiltonian through $O(t^4/U^3)$:

- **Order $t^2/U$:** $e_0 = -3$, $J_1 = 4$, $J_2 = J_3 = K_4 = 0$.
- **Order $t^3/U^2$:** $H^{(3)} \equiv 0$ identically (all couplings vanish despite non-bipartite triangles).
- **Order $t^4/U^3$ ($Q_4$ basis):** $e_0 = 0$, $J_1 = -28$, $J_2 = 4$, $J_3 = 4$, $K_4 = 80$, where $Q_4 = (\mathbf{S}_i\cdot\mathbf{S}_j)(\mathbf{S}_k\cdot\mathbf{S}_l) + (\mathbf{S}_i\cdot\mathbf{S}_l)(\mathbf{S}_j\cdot\mathbf{S}_k) - (\mathbf{S}_i\cdot\mathbf{S}_k)(\mathbf{S}_j\cdot\mathbf{S}_l)$.
- **Order $t^4/U^3$ (cyclic permutation basis $P_{ijkl} + P_{ijkl}^{-1}$):** Using the exact identities $J_4 = K_4/4$, $J_1^{\mathrm{perm}} = J_1^{\mathrm{quad}} - 5 J_4$ (each NN bond lies on 4 rhombus perimeters plus 1 short diagonal), $J_2^{\mathrm{perm}} = J_2^{\mathrm{quad}} - J_4$, $J_3^{\mathrm{perm}} = J_3^{\mathrm{quad}}$, and $e_0^{\mathrm{perm}} = e_0^{\mathrm{quad}} - \frac{3}{4} J_4$:

$$e_0^{\mathrm{perm}} = -15, \quad J_1^{\mathrm{perm}} = -128, \quad J_2^{\mathrm{perm}} = -16, \quad J_3^{\mathrm{perm}} = 4, \quad J_4^{\mathrm{perm}} = 20.$$

**Independent verification:** Exact diagonalization of a 6-site full Hubbard patch yields residual error $\Delta E_0(U) \cdot U^5 = 4596.95, 4643.72, 4655.96, 4665.44$ at $U/t = 50, 100, 200, 400$; the asymptotic ratio between $U = 200$ and $400$ is `0.9979672222674382` (confirming exact $O(U^{-5})$ cancellation through $O(U^{-3})$).

**Exact mapping of Yang–Li `J_4/J_1` thresholds (`arXiv:2308.06711v2`):**

| Benchmark $J_4/J_1$ | Leading $U/t = \sqrt{5/(J_4/J_1)}$ | Full $O(t^4/U^3)$ $U/t$ | Shift |
|---|---:|---:|---:|
| `0.20` | `5.000000` | `7.549834` | `+51.0%` |
| `0.15` | `5.773503` | `8.082904` | `+40.0%` |
| `0.09` (`zigzag -> 4×6 VBS`) | `7.453560` | **`9.357113`** | **`+25.5%`** |
| `0.045` (`pi -> zigzag`) | `10.540926` | `11.962906` | `+13.5%` |

Note the exact pole where $J_1^{\mathrm{perm}} = 4t^2/U - 128t^4/U^3 = 0$: $U/t = \sqrt{32} = 5.65685424949238\ldots$. Across the Szasz/Wietek window $U/t \in [8.5, 10.6]$, the exact $O(t^4/U^3)$ mapping spans $J_4/J_1 \in [0.062220, 0.124224]$, crossing `0.09` at $U/t = 9.357113$ (`AUD-01`: flagged `+25.54%` shift vs naive leading order).

## 3. Theorem 2 — Band Geometry, CSL Chern Number, Slave-Rotor MF & 80-dps Arb Audit (`data/results_t2.json`)

- **Bloch vs real-space consistency:** Maximum eigenvalue discrepancy is `3.55e-15` (`UNIFORM`), `4.00e-15` (`PI_FLUX`), and `4.88e-15` (`CSL_pi2`).
- **Topology (Fukui–Hatsugai–Suzuki):** Complex Kalmeyer–Laughlin `CSL` with flux $(\Phi_\uparrow, \Phi_\downarrow) = (+\pi/2, +\pi/2)$ carries Chern number $C = +1$ (raw `0.9999999999999988`) and minimum band gap `3.464102 t` ($2\sqrt{3}\,t$); $(-\pi/2, -\pi/2)$ carries $C = -1$ (raw `-0.999999999999999`). Real `PI_FLUX` is Dirac-gapless (`3.31e-16 t`).
- **Closed-shell clusters:** Identified `6×6 PA` (`gap = 0.267949 t`, `E_free/N_s = -1.93247832`) and `12×6 AP` (`gap = 0.346065 t`, `E_free/N_s = -2.00059150`) as closed-shell `FL`/`SFS` tori; `CSL_pi2` and `PI_FLUX` are both closed-shell on `6×6 PA` and `12×6 AP`.
- **Exact half-filled triangular-lattice DOS & warping:** Contour and elliptic-integral evaluations agree to `1.3e-16`: `DOS(E_F)/spin = 0.1401767392908976` (norm `0.9999097030737452`), `mu_0/t = 0.8347456877535484`, `e_kin(U=0)/N_s = -1.977923350606128`, `k_F^iso a = 2.693547374177197`, hexagonal perimeter ratio **`L_FS/L_iso = 1.0010021275484118`** (`0.10%`, confirming `#12592`'s circular-perimeter assumption, `AUD-09`), and Fermi-velocity anisotropy `vF_max/vF_min = 1.1702169188327722`.
- **Dispersive spherical slave-rotor MF:** With the `1/U` Matsubara kernel matching the exact atomic gap $\Delta_c = U$, we obtain `U_c^SR/t = 5.161738564381437` (`0.573527 W`), with Bethe sanity check `U_c/D = 3pi/4 = 2.356194` (`38.8%` above Florens–Georges single-site `16/(3pi) = 1.697653`, `AUD-06`). Lee & Lee (2005, `cond-mat/0502139`) use the `1/(2U) |d_tau X|^2` normalization and report `U_c/t ~ 2.7` (`5.1617/2 = 2.5809`, `AUD-04`). Relative to the numerical Mott transition `U_c1/t ~ 8.5`, mean-field underestimates `U_c` by `39.3%` (`AUD-05`).
- **80-dps `python-flint` Arb audit of `#12592` constants:** `gamma_2 = sqrt(5)/(48 pi ln phi) = 0.03081467567708779353954179781973009660203` (`diff = 1.06e-81`, vs WK 2012 printed `0.031`, `AUD-07`), `C_ins = -ln 2 - 1/2 = -1.193147180559945309417232121458176568076` (vs `#12592` numerical `-1.193107`, `AUD-08`), `L_b/L_0 = 2.4`, `sigma_0 = 1/(54 pi)`, `K_0 = 2 pi / 135`, saddle residual `8.81e-81`.

## 4. Theorem 3 — Exact Diagonalization (`data/ed_hubbard12.json`, `data/ed_spin_models.json`, `data/results_t3.json`)

Compiled with `g++ -std=c++17 -O2 -Wall -Wextra -Werror` (zero warnings) and run on Perlmutter CPU (`64174585` `pc480-hub12` `RC=0`, `64174586` `pc480-spin2` `RC=0`, packed in `64174599`).

- **Python vs C++17 cross-check (`N_s = 12 C_6v`):** Max `|E_py - E_cpp|` is `4.78e-13` (`J_1`–`J_4`, `J_4 = 0.15`) and `4.96e-13` (`SW4`, `U = 50`). Max `SU(2)` error on isotropic `C_6v N_s = 12` is `4.95278e-10`.
- **Full `N_s = 12` Hubbard (`dim = 71,256`):**
  - Smooth-branch Hellmann–Feynman check ($dE_0/dU = D$) over $U/t \in [4, 10]$ has max error **`4.08e-5`**. A sharp momentum-sector level crossing (`best_ki: 1 -> 4`) occurs in $U/t \in (10.6, 12.0)$: `D` jumps down `0.04118 -> 0.02692`, `S(K)` jumps `1.4925 -> 1.9362`, and `chi_q0` jumps `0.1233 -> 0.1852` (interior finite-difference error including the crossing kink: `3.17e-3`).
  - Double-occupancy susceptibility $-dD/dU$ peaks at **`U/t = 6.18`** (`0.02050`).
  - Exact `SW4` error vs Hubbard: `-4.18%` at `U = 8.5` (`AUD-10` flagged `>1%`), crossing zero between `U = 10.0` (`-1.00%`) and `U = 10.6` (`+0.51%`), dropping to `0.40%` at `U = 50`. Observed large-$U$ exponents (`SW2`: `2.84`, `SW4`: `2.58` on `24->30` and `2.79` on `30->50`) reflect the fixed `max_iter = 110` Krylov residual (`1.45e-3` at `U = 50`, `4.50e-3` at `U = 12`).
- **Exact `N_s = 12 C_6v` `J_1`–`J_4` projected overlaps:**
  - `J_4 = 0 .. 0.045`: `SFS_AP` leads (`0.03513 -> 0.03320`).
  - `J_4 = 0.06 .. 0.15`: `PI_FLUX` dominates (`0.03401 -> 0.05479 -> 0.04771`), while `CSL_2D_sum` (`C = ±1`) rises `50x` from `4.89e-4` (`J_4 = 0`) to `0.02442` (`J_4 = 0.15`, `39x` above `SFS_AP = 6.32e-4`).
  - `J_4 = 0.20, 0.25`: sector crossing drops `PI_FLUX` to `1.6e-24` and lifts `SFS_AP` (`0.02968`) above `CSL_2D_sum` (`0.02115`).
- **Exact `N_s = 24` (`4×6`) Yang–Li torus:**

| Model / Point | $E_0/N_s$ | $S(K)$ | $S(M)$ | `dimer_max` | $\chi_{q_0}$ |
|---|---:|---:|---:|---:|---:|
| `J_1-J_4`, `J_4 = 0.000` | `-0.552332` | `1.775481` | `0.525544` | `0.123459` | `0.217611` |
| `J_1-J_4`, `J_4 = 0.045` | `-0.534878` | `1.354462` | `0.884111` | `0.102292` | `0.181054` |
| `J_1-J_4`, `J_4 = 0.090` | `-0.570790` | `0.820471` | `0.620738` | **`0.214434`** | `0.122979` |
| `J_1-J_4`, `J_4 = 0.150` | `-0.669425` | `0.794106` | `0.642038` | `0.163689` | `0.109275` |
| `SW4`, `U = 8.5` (`J_4/J_1 = 0.1242`) | `-0.544195` | `0.851754` | `0.575292` | **`0.217024`** | `0.123417` |
| `SW4`, `U = 9.5` (`J_4/J_1 = 0.0858`) | `-0.489777` | `1.016647` | `0.619702` | **`0.204876`** | `0.134272` |
| `SW4`, `U = 10.6` (`J_4/J_1 = 0.0622`) | `-0.445090` | `1.386321` | `0.839520` | `0.108549` | `0.145401` |
| `SW4`, `U = 16.0` (`J_4/J_1 = 0.0223`) | `-0.310647` | `1.776173` | `0.527820` | `0.120703` | `0.213184` |

Note: On the anisotropic `4×6` torus, geometric bond anisotropy between `e_1` and the bond average reaches `0.132338` at `J_4 = 0` (distinct from the isotropic `C_6v N_s = 12` `SU(2)` check `4.95e-10`).

## 5. Theorem 4 — Determinantal VMC (`data/vmc_results.json`, `data/results_t4.json`)

Compiled with `g++ -std=c++17 -O2 -Wall -Wextra -Werror` (zero warnings), 5/5 exact selftests passed (including `FL36_U0`: exact `-1.9324783` vs VMC `-1.9324783 ± 2.41e-16` zero variance!), and run on Perlmutter CPU (`64174587` `pc480-vmc2` `RC=0`, packed in `64174599`).

### 5.1 Pure `J_1`–`J_4` on `12×6 AP` (`N_s = 72`, `g = 0`) — Direct test of complex CSL vs Yang & Li (2023)

Visual inspection of `arXiv:2308.06711v2` p. 3 Eq. (7) shows that Yang & Li restricted mean-field parameters $\chi_{ij}, \Delta_{ij}$ to **real numbers**, excluding the complex Kalmeyer–Laughlin `CSL_pi2` ($\Phi_\uparrow = \Phi_\downarrow = \pi/2$, $C = \pm 1$). Relaxing that restriction directly in VMC yields:

| $J_4/J_1$ | Winner | `SFS` | `PI_FLUX` | `CSL_pi2` | `VBS_4x6` | `AF120` | `CSL - SFS` ($\sigma$) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.000` | `PI_FLUX` | `-0.36071 ± 0.00132` | **`-0.53343 ± 0.00115`** | `-0.47752 ± 0.00119` | `-0.35538 ± 0.00108` | `-0.42902 ± 0.00392`* | `-65.5` |
| `0.045` | `PI_FLUX` | `-0.42918 ± 0.00105` | **`-0.50678 ± 0.00064`** | `-0.46677 ± 0.00133` | `-0.42443 ± 0.00158` | `-0.43059 ± 0.00395` | `-22.2` |
| `0.090` | `VBS_4x6` | `-0.49748 ± 0.00110` | `-0.48336 ± 0.00114` | `-0.45498 ± 0.00162` | **`-0.49770 ± 0.00152`** | `-0.49262 ± 0.00188` | **`+21.7`** |
| `0.120` | `SFS` | **`-0.54286 ± 0.00142`** | `-0.46608 ± 0.00156` | `-0.44189 ± 0.00171` | `-0.54051 ± 0.00144` | `-0.54066 ± 0.00195` | **`+45.5`** |
| `0.150` | `SFS` | **`-0.59046 ± 0.00128`** | `-0.44668 ± 0.00121` | `-0.43208 ± 0.00212` | `-0.58606 ± 0.00115` | `-0.58650 ± 0.00184` | **`+63.9`** |
| `0.200` | `AF120` | `-0.66824 ± 0.00117` | `-0.41695 ± 0.00138` | `-0.42008 ± 0.00191` | `-0.66593 ± 0.00125` | **`-0.67102 ± 0.00157`** | **`+110.6`** |

- At $J_4 = 0.15$, our `12×6 AP` `SFS` (`-0.59046`) matches Yang & Li's printed `12×12 PBC` `-0.576` within `2.51%` (`AUD-02`), while `CSL_pi2` (`-0.43208`) is **`+0.15838 J_1` (`+63.9 sigma`)** higher than `SFS` and `+0.171 J_1` (`+28.3%`, `AUD-03`) above Yang & Li's `4×6 U(1)` VBS `-0.603`.
- \*Transparency note on `AF120` at $J_4 = 0$: the coarse optimization scan locked onto `param = 2.0` (classical-limit pinning, `S_K = 13.667`, `E = -0.42902`), which also produced the **single** pre-refresh Sherman–Morrison drift spike (`1.114e-3`) across all `130` VMC points (caught and rebuilt immediately by `if (dr > 1e-8) st.rebuild_inverses()`). The remaining `129/130` points satisfy `max_inv_drift <= 6.971e-12`, and the global median across all `130` points is `1.033e-13`. At $J_4 = 0$, the winner `PI_FLUX` (`-0.53343`, `drift = 1.93e-12`) has no free pinning parameter.

### 5.2 Triangular-lattice Hubbard model (`6×6 PA`, `12×6 AP`)

- **`6×6 PA` (`13` values of $U/t \in [4, 16]$):** The Capello unbound doublon–holon correlator `exp(-a_dh Q_free)` plus long-range charge Jastrow lowers `FL` relative to `FL_noLR` at `12/13` points (only $U = 12$: `+0.00995`, within MC noise). `FL` wins at `U = 4` (`-1.05569 ± 0.00234`) and `U = 6` (`-0.71940 ± 0.00304`), while `AF120` wins at `U = 7..16` (e.g. `U = 8`: `-0.47655` vs `-0.41761`, `-7.1 sigma`; `U = 10`: `-0.32243` vs `-0.27462`, `-5.1 sigma`). From $U = 4$ to $16$, `FL` `N_c(q_min)/q_min` drops to **`4.73%`** (`0.1654 -> 0.0078`) and `D` drops to **`8.59%`** (`0.1580 -> 0.0136`).
- **`12×6 AP` (`7` values of $U/t \in [6, 16]$):** `FL`, `AF120`, and `VBS_4x6` remain tightly competitive across the Mott region (`U = 6`: `FL -0.78622`; `U = 8`: `AF120 -0.52387`; `U = 8.5`: `VBS_4x6 -0.46861 ± 0.00346`, `-3.6 sigma` below `FL -0.43855 ± 0.00758`; `U = 9.5`: `AF120 -0.37200`; `U = 10.5`: `FL -0.30458`; `U = 12`: `FL -0.23882`; `U = 16`: `VBS_4x6 -0.15422`).
- **Peierls-phase mismatch caveat (critical physics):** Bare Gutzwiller-projected `CSL_pi2` and `PI_FLUX` applied to the finite-$U$ Hubbard Hamiltonian *without* a canonical Schrieffer–Wolff $e^{iS}$ (or complex doublon–holon phase) transformation suffer severe kinetic-energy cancellation: the bare real hopping `-t sum c^dag_i c_j` evaluates to $\mathrm{Re}(e^{i\phi_{ij}}) = 0$ on $\pi/2$-flux bonds (`+0.885 t` above `FL` at `U = 4`, `+0.113 t` at `U = 16` on `12×6`). Thus bare finite-$U$ energies do **not** rule out canonically dressed `CSL` phases in the Hubbard model — only our gauge-invariant pure $J_1$–$J_4$ VMC (Section 5.1) tests `CSL_pi2` free of that phase mismatch.
- **Wu (2025 PRX) finite-size bipartite fluctuation diagnostic (`12×6 AP`, $w = 1..3$):** Fitting $F(w)/w \approx c_0 + \alpha \ln w$ shows `FL` charge $\alpha_c$ dropping `15×` (`+0.15974` at `U = 6` to `+0.01038` at `U = 16`) while spin $\alpha_s$ remains robustly positive (`+0.07120`, `+0.08501`, `+0.10514`, `+0.10032` at `U = 6, 8.5, 12, 16`), in sharp contrast to gapped `CSL_pi2` (`alpha_s` in `[-0.00463, +0.01300]`). Because $w \le 3$, these are finite-size indicators rather than asymptotic corner-law coefficients.

## 6. Dynamic Primary-Source Audit Summary (`data/audit_report.json`)

`scripts/audit_literature.py` performs `11` dynamically recomputed checks (`0` hardcoded booleans), flagging `6` real physical or convention discrepancies (`AUD-01`, `AUD-03`, `AUD-04`, `AUD-05`, `AUD-06`, `AUD-10`) and confirming `5` agreements within tolerance (`AUD-02`, `AUD-07`, `AUD-08`, `AUD-09`, `AUD-11`), plus `16` `manual_reading_only` entries covering all downloaded primary PDFs and `#12592`.

## 7. Primary Bibliography

1. T. Senthil, *Theory of a continuous Mott transition in two dimensions*, Phys. Rev. B 78, 045109 (2008), https://arxiv.org/abs/0804.1555
2. W. Witczak-Krempa, P. Ghaemi, T. Senthil, and Y. B. Kim, *Universal transport near a quantum critical Mott transition in two dimensions*, Phys. Rev. B 86, 245102 (2012), https://arxiv.org/abs/1206.3309
3. A. Szasz, J. Motruk, M. P. Zaletel, and J. E. Moore, *Chiral Spin Liquid Phase of the Triangular Lattice Hubbard Model: A Density Matrix Renormalization Group Study*, Phys. Rev. X 10, 021042 (2020), https://arxiv.org/abs/1808.00463
4. A. Wietek, R. Rossi, F. Šimkovic IV, M. Klett, P. Hansmann, M. Ferrero, E. M. Stoudenmire, T. Schäfer, and A. Georges, *Mott Insulating States with Competing Orders in the Triangular Lattice Hubbard Model*, Phys. Rev. X 11, 041013 (2021), https://arxiv.org/abs/2102.12904
5. T. Li, S. Jiang, L. Li, Y. Zhang, K. Kang, J. Zhu, K. Watanabe, T. Taniguchi, D. Chowdhury, L. Fu, J. Shan, and K. F. Mak, *Continuous Mott transition in semiconductor moiré superlattices*, Nature 597, 350 (2021), https://arxiv.org/abs/2103.09779
6. Y. Xu, K. Kang, K. Watanabe, T. Taniguchi, K. F. Mak, and J. Shan (2022), PRX 12, 021067, https://arxiv.org/abs/2106.14910
7. S. Kim, T. Senthil, and D. Chowdhury, *Continuous Mott Transition in Moiré Semiconductors: Role of Long-Wavelength Inhomogeneities*, Phys. Rev. Lett. 130, 066301 (2023), https://arxiv.org/abs/2204.10865
8. W.-J. Yang and T. Li, *Variational study of the J1-J4 model on the triangular lattice*, Phys. Rev. B (2023), https://arxiv.org/abs/2308.06711
9. X.-C. Wu, *Bipartite fluctuations across a continuous Mott transition*, Phys. Rev. X 15, 031035 (2025), https://arxiv.org/abs/2404.04331 (https://doi.org/10.1103/dflw-rksw)
10. Z. Cai and M. Cheng (2024), https://arxiv.org/abs/2404.04334
11. Z. Zheng and M. Kargarian (2025/2026), https://arxiv.org/abs/2505.01509
12. Y. Wang, J. Liu, Z. Liu, and X.-Y. Song (2026), https://arxiv.org/abs/2602.15334
13. O. I. Motrunich, *Variational study of triangular lattice spin-1/2 model with ring exchanges and spin liquid state in $\kappa$-(ET)$_2$Cu$_2$(CN)$_3$*, Phys. Rev. B 72, 045105 (2005), https://arxiv.org/abs/cond-mat/0412556
14. S.-S. Lee and P. A. Lee, *U(1) Gauge Theory of the Hubbard Model: Spin Liquid States and Possible Application to $\kappa$-(BEDT-TTF)$_2$Cu$_2$(CN)$_3$*, Phys. Rev. Lett. 95, 036403 (2005), https://arxiv.org/abs/cond-mat/0502139
15. S. Florens and A. Georges, *Slave-rotor mean-field theories of strongly correlated systems and the Mott transition in finite dimensions*, Phys. Rev. B 70, 035114 (2004), https://arxiv.org/abs/cond-mat/0404334
16. S. M. Chester, W. Landry, J. Liu, D. Poland, D. Simmons-Duffin, N. Su, and A. Vichi, *Carving out OPE space and precise O(2) model critical exponents*, JHEP 06 (2020) 142, https://arxiv.org/abs/1912.03324
17. Accepted PC-480 submission `#12592` (Tianyu Chen, Dec 29, 2026), https://github.com/OpenRSI-Foundation/physics-commons/issues/12592
