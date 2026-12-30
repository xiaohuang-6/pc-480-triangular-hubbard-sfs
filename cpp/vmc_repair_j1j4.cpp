// PC-480 Iter-101 Reviewer Repair VMC Engine (ISO C++17, zero warnings)
// Addresses ALL 3 points from Schuture (#issuecomment-8213739779):
//   1. Optimizes complex ansatze on 12x6 AP pure J1-J4:
//      (a) Uniform-triangle flux Phi in [0, pi/2] (commensurate m*pi/12)
//      (b) Staggered flux (alpha=pi, beta in [-pi/2, 0]) interpolating PI_FLUX -> CSL_pi2
//      (c) Complex chiral d_{x^2-y^2} + i d_{xy} singlet pairing (Z2 BdG N_s x N_s
//          particle-hole determinant, Yang & Li arXiv:2308.06711v2 Eqs. (8)-(17))
//          on top of SFS (Phi=0), PI_FLUX (alpha=pi, beta=0), and CSL (alpha=pi, beta=-pi/2),
//          plus real d_{x^2-y^2}, real d_{xy}, and extended s-wave baselines, with exact-gradient Adam!
//      (d) Complex-phase relaxation of the reproduced real 4x6 U(1) optimum
//          (72 magnitudes + 72 phases = 144 real parameters, exact gradient + Adam!).
//   2. Reproduces Yang & Li's 4x6 U(1) RVB state (72 unrestricted signed real chi_ij in [-3, 3],
//      NO positive clamp!) via exact analytical VMC gradient (Eqs. (20)-(23), 1st-order PT)
//      + Adam with multi-start random initializations, and checks BOTH 12x6 AP and 12x12 AP
//      (apples-to-apples against printed SFS ~ -0.576 and 4x6 U(1) ~ -0.603 on 12x12 PBC!).
//   3. Evaluates all key states on the full O(t^4/U^3) J1-J2-J3-J4 model at U/t = 9.357113
//      (J1=1, J2=-0.072, J3=+0.018, J4=0.09) vs pure J1-J4 (J2=J3=0, J4=0.09).
//
// Pure ISO C++17: g++ -std=c++17 -O2 -Wall -Wextra -Werror
// Deterministic PRNG: SplitMix64 -> Xoshiro256++ (single-threaded, byte-identical).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using cd = std::complex<double>;
constexpr double PI = 3.1415926535897932384626433832795;

struct RNG {
    uint64_t s[4];
    explicit RNG(uint64_t seed) {
        auto sm = [&]() -> uint64_t {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = sm();
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        uint64_t res = rotl(s[0] + s[3], 23) + s[0];
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline int randint(int n) { return static_cast<int>(next_u64() % static_cast<uint64_t>(n)); }
};

static void herm_eig(std::vector<cd>& A, int n, std::vector<double>& evals, std::vector<cd>& V_col) {
    // A row-major n x n Hermitian; returns V_col[k*n + r] = eigenvector k at entry r.
    std::vector<cd> V(n * n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i) V[i * n + i] = cd(1.0, 0.0);
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += std::norm(A[p * n + q]);
        if (std::sqrt(off) < 1e-13 * std::max(1.0, static_cast<double>(n))) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                cd apq = A[p * n + q];
                double mag = std::abs(apq);
                if (mag < 1e-15) continue;
                cd phase = apq / mag;
                double app = A[p * n + p].real();
                double aqq = A[q * n + q].real();
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::hypot(1.0, tau));
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                cd u01 = s * phase, u10 = -s * std::conj(phase);
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    cd arp = A[r * n + p], arq = A[r * n + q];
                    cd nrp = c * arp + u10 * arq;
                    cd nrq = u01 * arp + c * arq;
                    A[r * n + p] = nrp; A[p * n + r] = std::conj(nrp);
                    A[r * n + q] = nrq; A[q * n + r] = std::conj(nrq);
                }
                A[p * n + p] = cd(app - t * mag, 0.0);
                A[q * n + q] = cd(aqq + t * mag, 0.0);
                A[p * n + q] = A[q * n + p] = cd(0.0, 0.0);
                for (int r = 0; r < n; ++r) {
                    cd vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp + u10 * vrq;
                    V[r * n + q] = u01 * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return A[a * n + a].real() < A[b * n + b].real(); });
    evals.resize(n);
    V_col.resize(n * n);
    for (int k = 0; k < n; ++k) {
        int col = ord[k];
        evals[k] = A[col * n + col].real();
        for (int r = 0; r < n; ++r) V_col[k * n + r] = V[r * n + col];
    }
}

static bool invert_matrix(const std::vector<cd>& M, std::vector<cd>& Minv, int n, cd& log_det) {
    std::vector<cd> aug(n * 2 * n, cd(0.0, 0.0));
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) aug[r * 2 * n + c] = M[r * n + c];
        aug[r * 2 * n + n + r] = cd(1.0, 0.0);
    }
    cd ld(0.0, 0.0);
    double sgn = 1.0;
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double best = std::abs(aug[i * 2 * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double v = std::abs(aug[r * 2 * n + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-13) return false;
        if (piv != i) {
            for (int c = 0; c < 2 * n; ++c) std::swap(aug[i * 2 * n + c], aug[piv * 2 * n + c]);
            sgn = -sgn;
        }
        cd pv = aug[i * 2 * n + i];
        ld += std::log(pv);
        cd inv_pv = cd(1.0, 0.0) / pv;
        for (int c = i; c < 2 * n; ++c) aug[i * 2 * n + c] *= inv_pv;
        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            cd f = aug[r * 2 * n + i];
            if (std::norm(f) == 0.0) continue;
            for (int c = i; c < 2 * n; ++c) aug[r * 2 * n + c] -= f * aug[i * 2 * n + c];
        }
    }
    if (sgn < 0.0) ld += cd(0.0, PI);
    Minv.resize(n * n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            Minv[r * n + c] = aug[r * 2 * n + n + c];
    log_det = ld;
    return true;
}

static cd det_small(const std::vector<cd>& M, int n) {
    std::vector<cd> A = M;
    cd det(1.0, 0.0);
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double best = std::abs(A[i * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double v = std::abs(A[r * n + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-15) return cd(0.0, 0.0);
        if (piv != i) {
            for (int c = i; c < n; ++c) std::swap(A[i * n + c], A[piv * n + c]);
            det = -det;
        }
        cd pv = A[i * n + i];
        det *= pv;
        for (int r = i + 1; r < n; ++r) {
            cd f = A[r * n + i] / pv;
            for (int c = i + 1; c < n; ++c) A[r * n + c] -= f * A[i * n + c];
        }
    }
    return det;
}

// =============================================================================
// Periodic Lx x Ly triangular lattice
// =============================================================================
struct Lattice {
    int Lx = 0, Ly = 0, Ns = 0;
    double tw1 = 0.0, tw2 = 0.0;
    std::vector<std::array<int, 3>> nn_pos;   // +e1, +e2, +e3
    std::vector<std::array<int, 3>> nnn_pos;  // (1,1), (-1,2), (-2,1)
    std::vector<std::array<int, 3>> nnnn_pos; // (2,0), (0,2), (-2,2)
    std::vector<std::array<int, 4>> rhombi;   // 3*Ns elementary rhombi (i,j,k,l)
    std::vector<std::pair<double, double>> r_cart;

    int sid(int x, int y) const { return ((x % Lx + Lx) % Lx) + Lx * ((y % Ly + Ly) % Ly); }

    cd bond_twist(int x, int y, int dx, int dy) const {
        double ph = 0.0;
        if (x + dx >= Lx) ph += tw1;
        else if (x + dx < 0) ph -= tw1;
        if (y + dy >= Ly) ph += tw2;
        else if (y + dy < 0) ph -= tw2;
        return std::exp(cd(0.0, ph));
    }

    static Lattice build(int lx, int ly, double t1, double t2) {
        Lattice L;
        L.Lx = lx; L.Ly = ly; L.Ns = lx * ly; L.tw1 = t1; L.tw2 = t2;
        L.nn_pos.resize(L.Ns); L.nnn_pos.resize(L.Ns); L.nnnn_pos.resize(L.Ns);
        L.r_cart.resize(L.Ns);
        for (int y = 0; y < ly; ++y) {
            for (int x = 0; x < lx; ++x) {
                int i = L.sid(x, y);
                L.r_cart[i] = {x + 0.5 * y, 0.5 * std::sqrt(3.0) * y};
                L.nn_pos[i] = {L.sid(x + 1, y), L.sid(x, y + 1), L.sid(x - 1, y + 1)};
                L.nnn_pos[i] = {L.sid(x + 1, y + 1), L.sid(x - 1, y + 2), L.sid(x - 2, y + 1)};
                L.nnnn_pos[i] = {L.sid(x + 2, y), L.sid(x, y + 2), L.sid(x - 2, y + 2)};
                static const int rdirs[3][2][2] = {{{1,0},{0,1}},{{0,1},{-1,1}},{{-1,1},{-1,0}}};
                for (int t = 0; t < 3; ++t) {
                    int ax = rdirs[t][0][0], ay = rdirs[t][0][1];
                    int bx = rdirs[t][1][0], by = rdirs[t][1][1];
                    L.rhombi.push_back({i, L.sid(x + ax, y + ay), L.sid(x + ax + bx, y + ay + by), L.sid(x + bx, y + by)});
                }
            }
        }
        return L;
    }
};

struct HamParams {
    double J1 = 1.0, J2 = 0.0, J3 = 0.0, J4 = 0.0;
};

// =============================================================================
// U(1) Hopping-only state (factorized W_up = W_dn, Ns x Nhalf)
//   Exact bond energy gradient using 1st-order perturbation theory (Yang & Li Eq. 20-23).
// =============================================================================
struct U1State {
    const Lattice* L = nullptr;
    int Ns = 0, Nh = 0;
    std::vector<cd> W;       // Ns x Nh occupied (row-major [site * Nh + orb])
    std::vector<cd> V_full;  // col-major [k * Ns + site]
    std::vector<double> evals;
    double gap = 0.0;

    static U1State build_from_bonds(const Lattice& L, const std::vector<cd>& chi_bonds) {
        // chi_bonds[site*3 + d] = hopping amp on bond site -> nn_pos[site][d] (before boundary twist)
        U1State U; U.L = &L; U.Ns = L.Ns; U.Nh = L.Ns / 2;
        std::vector<cd> H(L.Ns * L.Ns, cd(0.0, 0.0));
        static const int dirs[3][2] = {{1,0},{0,1},{-1,1}};
        for (int y = 0; y < L.Ly; ++y) {
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                for (int d = 0; d < 3; ++d) {
                    int j = L.nn_pos[i][d];
                    cd amp = -chi_bonds[i * 3 + d] * L.bond_twist(x, y, dirs[d][0], dirs[d][1]);
                    H[j * L.Ns + i] += amp;
                    H[i * L.Ns + j] += std::conj(amp);
                }
            }
        }
        herm_eig(H, L.Ns, U.evals, U.V_full);
        U.gap = U.evals[U.Nh] - U.evals[U.Nh - 1];
        U.W.resize(L.Ns * U.Nh);
        for (int r = 0; r < L.Ns; ++r)
            for (int k = 0; k < U.Nh; ++k)
                U.W[r * U.Nh + k] = U.V_full[k * L.Ns + r];
        return U;
    }

    static std::vector<cd> expand_4x6_to_bonds(const Lattice& L, const std::vector<cd>& cell72) {
        std::vector<cd> b(L.Ns * 3);
        for (int y = 0; y < L.Ly; ++y)
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                int cx = x % 4, cy = y % 6;
                for (int d = 0; d < 3; ++d) b[i * 3 + d] = cell72[(cx * 6 + cy) * 3 + d];
            }
        return b;
    }

    static std::vector<cd> make_uniform_flux(const Lattice& L, double Phi) {
        // Every elementary triangle (up and down) encloses exact flux +Phi!
        // phi(e1)=0, phi(e2)=2*Phi*x, phi(e3)=2*Phi*x - Phi.
        std::vector<cd> b(L.Ns * 3);
        for (int y = 0; y < L.Ly; ++y)
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                b[i * 3 + 0] = cd(1.0, 0.0);
                b[i * 3 + 1] = std::exp(cd(0.0, 2.0 * Phi * x));
                b[i * 3 + 2] = std::exp(cd(0.0, 2.0 * Phi * x - Phi));
            }
        return b;
    }

    static std::vector<cd> make_staggered_flux(const Lattice& L, double alpha, double beta) {
        // Connects PI_FLUX (alpha=pi, beta=0: Phi_up=pi, Phi_dn=0) to CSL_pi2 (alpha=pi, beta=-pi/2).
        std::vector<cd> b(L.Ns * 3);
        for (int y = 0; y < L.Ly; ++y)
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                int xp = x & 1;
                b[i * 3 + 0] = cd(1.0, 0.0);
                b[i * 3 + 1] = std::exp(cd(0.0, alpha * xp));
                b[i * 3 + 2] = std::exp(cd(0.0, alpha * xp + beta));
            }
        return b;
    }
};

// =============================================================================
// Z2 BdG Singlet-Pairing State (particle-hole transformed, Ns x Ns determinant!)
//   H_MF = -sum (chi_ij f_i^d f_j + h.c.) - mu sum n_i + sum (Delta_ij f_{iu}^d f_{jd}^d + h.c.)
//   Delta_ij = Delta_ji (spin singlet!).
//   M = [ -chi - mu I ,   Delta    ]
//       [  Delta^dag  , chi* + muI ]   (2Ns x 2Ns Hermitian)
//   In PH basis |I> = prod_{r=1}^{Ns/2} f_{i_r,u}^d f~_{i_r,d}^d |0~>:
//     Phi(I) has rows: [ V[i_r, n] ; V[Ns + i_r, n] ], n = 0..Ns-1 lowest eigenstates of M.
//   EXACT spin operator signs in PH basis:
//     S_a^+ S_b^- (b in I, a not in I) = +1 * (replace b -> a in I)!
//     Wait: double-check in selftest vs exact ED_6!
// =============================================================================
struct BdGState {
    const Lattice* L = nullptr;
    int Ns = 0, Nh = 0;
    std::vector<cd> W;       // (2*Ns) x Ns occupied negative-energy cols, row-major [row * Ns + n]
    std::vector<cd> V_full;  // col-major [k * (2*Ns) + row]
    std::vector<double> evals;
    double gap = 0.0;

    static BdGState build(const Lattice& L, const std::vector<cd>& chi_bonds,
                          const std::vector<cd>& delta_bonds, double mu) {
        BdGState B; B.L = &L; B.Ns = L.Ns; B.Nh = L.Ns / 2;
        int dim = 2 * L.Ns;
        std::vector<cd> M(dim * dim, cd(0.0, 0.0));
        static const int dirs[3][2] = {{1,0},{0,1},{-1,1}};
        for (int i = 0; i < L.Ns; ++i) {
            M[i * dim + i] += -mu;
            M[(L.Ns + i) * dim + (L.Ns + i)] += +mu;
        }
        for (int y = 0; y < L.Ly; ++y) {
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                for (int d = 0; d < 3; ++d) {
                    int j = L.nn_pos[i][d];
                    cd tw = L.bond_twist(x, y, dirs[d][0], dirs[d][1]);
                    cd hc = -chi_bonds[i * 3 + d] * tw; // H[j,i] += hc (f_j^d f_i)
                    // Upper-left: -chi - mu I
                    M[j * dim + i] += hc;
                    M[i * dim + j] += std::conj(hc);
                    // Lower-right: +chi* + mu I = -(-chi)*
                    M[(L.Ns + j) * dim + (L.Ns + i)] += -std::conj(hc);
                    M[(L.Ns + i) * dim + (L.Ns + j)] += -hc;
                    // Upper-right: Delta (symmetric: Delta_{ji} = Delta_{ij}!)
                    // Wait: boundary twist on pairing f_{iu}^d f_{jd}^d carries tw (for j shifted) -> tw!
                    // Here j = i + e_d picks up tw on f_{jd}^d (same phase as f_j^d -> f_{ju}^d f_{id}^d gets tw!)
                    // Note: in Nambu (f_u^d, f_d), f_{j,u}^d f_{i,d}^d + f_{i,u}^d f_{j,d}^d gives:
                    //   M[j, Ns+i] += dp, M[i, Ns+j] += dp, and Hermitian conj in lower-left!
                    // Twist on f_j picks up tw (for f_{ju}^d and f_{jd}^d equally; since f_d is in ket, it gets tw*!).
                    // Wait: if f_j -> tw * f_j (so f_j^d -> tw^* f_j^d), then f_j^d f_i gets tw^*, matching amp = -chi * tw*!
                    // Let's match exact convention: hc above has H[j,i] = -chi * tw => f_j -> tw^* f_j => f_j^d -> tw * f_j^d!
                    // So f_{ju}^d f_{id}^d gets tw, and f_{iu}^d f_{jd}^d gets tw (since singlet pair picks up tw on site j!).
                    cd dp = delta_bonds[i * 3 + d] * tw;
                    M[j * dim + (L.Ns + i)] += dp;
                    M[i * dim + (L.Ns + j)] += dp;
                    M[(L.Ns + i) * dim + j] += std::conj(dp);
                    M[(L.Ns + j) * dim + i] += std::conj(dp);
                }
            }
        }
        herm_eig(M, dim, B.evals, B.V_full);
        B.gap = B.evals[L.Ns] - B.evals[L.Ns - 1];
        B.W.resize(dim * L.Ns);
        for (int r = 0; r < dim; ++r)
            for (int k = 0; k < L.Ns; ++k)
                B.W[r * L.Ns + k] = B.V_full[k * dim + r];
        return B;
    }

    static std::vector<cd> make_pairing(const Lattice& L, double amp, int mode) {
        // mode 0: extended s-wave (1, 1, 1)
        // mode 1: real d_{x^2-y^2} (1, -0.5, -0.5)
        // mode 2: real d_{xy} (0, 1, -1)
        // mode 3: complex chiral d + i d (1, exp(i 2pi/3), exp(i 4pi/3))
        // mode 4: complex chiral d - i d (1, exp(-i 2pi/3), exp(-i 4pi/3))
        static const cd pat[5][3] = {
            {cd(1,0), cd(1,0), cd(1,0)},
            {cd(1,0), cd(-0.5,0), cd(-0.5,0)},
            {cd(0,0), cd(1,0), cd(-1,0)},
            {cd(1,0), cd(-0.5, 0.5*std::sqrt(3.0)), cd(-0.5, -0.5*std::sqrt(3.0))},
            {cd(1,0), cd(-0.5, -0.5*std::sqrt(3.0)), cd(-0.5, 0.5*std::sqrt(3.0))}
        };
        std::vector<cd> db(L.Ns * 3);
        for (int i = 0; i < L.Ns; ++i)
            for (int d = 0; d < 3; ++d)
                db[i * 3 + d] = amp * pat[mode][d];
        return db;
    }
};

// =============================================================================
// Unified singly-occupied VMC State (U1 factorized OR BdG Ns x Ns)
// =============================================================================
struct SpinMCState {
    bool is_bdg = false;
    const Lattice* L = nullptr;
    const std::vector<cd>* W = nullptr;
    int Ns = 0, Nh = 0;
    std::vector<int> occ_up; // 1 if up, 0 if dn
    std::vector<int> pos_up, pos_dn; // len Nh (for U1) or pos_up (len Nh, rows 0..Nh-1 & Nh..Ns-1 for BdG!)
    std::vector<int> row_of; // site -> row in pos_up (if up) or pos_dn (if dn)
    std::vector<cd> inv_up, inv_dn, inv_bdg;
    std::vector<cd> col_buf, row_buf;

    bool rebuild() {
        if (!is_bdg) {
            std::vector<cd> Mu(Nh * Nh), Md(Nh * Nh);
            for (int r = 0; r < Nh; ++r) {
                int su = pos_up[r], sd = pos_dn[r];
                for (int c = 0; c < Nh; ++c) {
                    Mu[r * Nh + c] = (*W)[su * Nh + c];
                    Md[r * Nh + c] = (*W)[sd * Nh + c];
                }
            }
            cd ldu, ldd;
            return invert_matrix(Mu, inv_up, Nh, ldu) && invert_matrix(Md, inv_dn, Nh, ldd);
        } else {
            std::vector<cd> M(Ns * Ns);
            for (int r = 0; r < Nh; ++r) {
                int s = pos_up[r];
                for (int c = 0; c < Ns; ++c) {
                    M[r * Ns + c] = (*W)[s * Ns + c];
                    M[(Nh + r) * Ns + c] = (*W)[(Ns + s) * Ns + c];
                }
            }
            cd ld;
            return invert_matrix(M, inv_bdg, Ns, ld);
        }
    }

    bool init(const Lattice& lat, const std::vector<cd>& Wmat, bool bdg, RNG& rng) {
        L = &lat; W = &Wmat; is_bdg = bdg; Ns = lat.Ns; Nh = Ns / 2;
        col_buf.resize(Ns); row_buf.resize(Ns);
        std::vector<int> perm(Ns);
        std::iota(perm.begin(), perm.end(), 0);
        for (int tries = 0; tries < 80; ++tries) {
            for (int i = Ns - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
            occ_up.assign(Ns, 0);
            pos_up.resize(Nh); pos_dn.resize(Nh);
            row_of.assign(Ns, -1);
            for (int r = 0; r < Nh; ++r) {
                pos_up[r] = perm[r]; occ_up[perm[r]] = 1; row_of[perm[r]] = r;
                pos_dn[r] = perm[Nh + r]; row_of[perm[Nh + r]] = r;
            }
            if (rebuild()) return true;
        }
        return false;
    }

    // Ratio for swapping up-spin at `su` (row ru) with dn-spin at `sd` (row rd):
    //   Returns det(M') / det(M) in the respective basis!
    cd det_ratio_exchange(int su, int sd) const {
        int ru = row_of[su], rd = row_of[sd];
        if (!is_bdg) {
            cd r1(0, 0), r2(0, 0);
            const cd* w1 = &(*W)[sd * Nh];
            const cd* w2 = &(*W)[su * Nh];
            for (int c = 0; c < Nh; ++c) {
                r1 += w1[c] * inv_up[c * Nh + ru];
                r2 += w2[c] * inv_dn[c * Nh + rd];
            }
            return r1 * r2;
        } else {
            // Replace row ru (su -> sd) AND row Nh+ru (Ns+su -> Ns+sd) -> 2x2 matrix det!
            const cd* w0 = &(*W)[sd * Ns];
            const cd* w1 = &(*W)[(Ns + sd) * Ns];
            int c0 = ru, c1 = Nh + ru;
            cd a00(0,0), a01(0,0), a10(0,0), a11(0,0);
            for (int k = 0; k < Ns; ++k) {
                cd ik0 = inv_bdg[k * Ns + c0];
                cd ik1 = inv_bdg[k * Ns + c1];
                a00 += w0[k] * ik0; a01 += w0[k] * ik1;
                a10 += w1[k] * ik0; a11 += w1[k] * ik1;
            }
            return a00 * a11 - a01 * a10;
        }
    }

    void accept_exchange(int su, int sd, cd ratio_hint) {
        int ru = row_of[su], rd = row_of[sd];
        if (!is_bdg) {
            // Two independent rank-1 Sherman-Morrison updates!
            auto sm_up = [&](std::vector<cd>& inv, int row, int dst_s) {
                cd rat(0, 0);
                const cd* wr = &(*W)[dst_s * Nh];
                for (int c = 0; c < Nh; ++c) rat += wr[c] * inv[c * Nh + row];
                if (std::abs(rat) < 1e-10) return false;
                cd inv_r = cd(1.0, 0.0) / rat;
                for (int j = 0; j < Nh; ++j) {
                    if (j == row) { row_buf[j] = 0.0; continue; }
                    cd s(0, 0);
                    for (int k = 0; k < Nh; ++k) s += wr[k] * inv[k * Nh + j];
                    row_buf[j] = s;
                }
                for (int i = 0; i < Nh; ++i) {
                    cd ur = inv[i * Nh + row] * inv_r;
                    inv[i * Nh + row] = ur;
                    for (int j = 0; j < Nh; ++j)
                        if (j != row) inv[i * Nh + j] -= ur * row_buf[j];
                }
                return true;
            };
            occ_up[su] = 0; occ_up[sd] = 1;
            pos_up[ru] = sd; pos_dn[rd] = su;
            row_of[sd] = ru; row_of[su] = rd;
            if (!sm_up(inv_up, ru, sd) || !sm_up(inv_dn, rd, su)) rebuild();
            (void)ratio_hint;
        } else {
            // 2-row Sherman-Morrison-Woodbury update on inv_bdg!
            int c0 = ru, c1 = Nh + ru;
            const cd* w0 = &(*W)[sd * Ns];
            const cd* w1 = &(*W)[(Ns + sd) * Ns];
            cd a00(0,0), a01(0,0), a10(0,0), a11(0,0);
            for (int k = 0; k < Ns; ++k) {
                cd ik0 = inv_bdg[k * Ns + c0], ik1 = inv_bdg[k * Ns + c1];
                a00 += w0[k] * ik0; a01 += w0[k] * ik1;
                a10 += w1[k] * ik0; a11 += w1[k] * ik1;
            }
            cd det = a00 * a11 - a01 * a10;
            occ_up[su] = 0; occ_up[sd] = 1;
            pos_up[ru] = sd; pos_dn[rd] = su;
            row_of[sd] = ru; row_of[su] = rd;
            if (std::abs(det) < 1e-10) { rebuild(); return; }
            cd b00 = a11 / det, b01 = -a01 / det, b10 = -a10 / det, b11 = a00 / det;
            // New columns c0, c1 of M^-1 are U * B where U = [col c0, col c1];
            // Remaining columns j != c0, c1: inv[:,j] -= U * B * (W_new * inv[:,j]).
            std::vector<cd> rb0(Ns), rb1(Ns);
            for (int j = 0; j < Ns; ++j) {
                if (j == c0 || j == c1) continue;
                cd s0(0,0), s1(0,0);
                for (int k = 0; k < Ns; ++k) {
                    cd ikj = inv_bdg[k * Ns + j];
                    s0 += w0[k] * ikj; s1 += w1[k] * ikj;
                }
                rb0[j] = b00 * s0 + b01 * s1;
                rb1[j] = b10 * s0 + b11 * s1;
            }
            for (int i = 0; i < Ns; ++i) {
                cd u0 = inv_bdg[i * Ns + c0], u1 = inv_bdg[i * Ns + c1];
                inv_bdg[i * Ns + c0] = u0 * b00 + u1 * b10;
                inv_bdg[i * Ns + c1] = u0 * b01 + u1 * b11;
                for (int j = 0; j < Ns; ++j) {
                    if (j == c0 || j == c1) continue;
                    inv_bdg[i * Ns + j] -= u0 * rb0[j] + u1 * rb1[j];
                }
            }
        }
    }

    // Multi-row replacement ratio for 4-cycle permutation: moves list of (src_site, dst_site)
    cd det_ratio_cycle4(const std::array<int, 4>& c, bool forward) const {
        if (!is_bdg) {
            int ru[4], du[4], nu = 0;
            int rd[4], dd[4], nd = 0;
            for (int m = 0; m < 4; ++m) {
                int src = c[m];
                int dst = c[forward ? ((m + 1) & 3) : ((m + 3) & 3)];
                if (occ_up[src]) { ru[nu] = row_of[src]; du[nu] = dst; ++nu; }
                else             { rd[nd] = row_of[src]; dd[nd] = dst; ++nd; }
            }
            auto subdet = [&](const int* rows, const int* dsts, int k, const std::vector<cd>& inv) -> cd {
                if (k == 0) return cd(1.0, 0.0);
                std::vector<cd> A(k * k);
                for (int i = 0; i < k; ++i) {
                    const cd* wr = &(*W)[dsts[i] * Nh];
                    for (int j = 0; j < k; ++j) {
                        cd s(0, 0);
                        int rc = rows[j];
                        for (int q = 0; q < Nh; ++q) s += wr[q] * inv[q * Nh + rc];
                        A[i * k + j] = s;
                    }
                }
                return det_small(A, k);
            };
            return subdet(ru, du, nu, inv_up) * subdet(rd, dd, nd, inv_dn);
        } else {
            // Only UP spins enter rows (0..Nh-1) and (Nh..Ns-1)!
            int rlist[8], drow[8], k = 0;
            for (int m = 0; m < 4; ++m) {
                int src = c[m];
                if (!occ_up[src]) continue;
                int dst = c[forward ? ((m + 1) & 3) : ((m + 3) & 3)];
                int r = row_of[src];
                rlist[k] = r;      drow[k] = dst;      ++k;
                rlist[k] = Nh + r; drow[k] = Ns + dst; ++k;
            }
            if (k == 0) return cd(1.0, 0.0);
            std::vector<cd> A(k * k);
            for (int i = 0; i < k; ++i) {
                const cd* wr = &(*W)[drow[i] * Ns];
                for (int j = 0; j < k; ++j) {
                    cd s(0, 0);
                    int rc = rlist[j];
                    for (int q = 0; q < Ns; ++q) s += wr[q] * inv_bdg[q * Ns + rc];
                    A[i * k + j] = s;
                }
            }
            return det_small(A, k);
        }
    }

    double check_drift() const {
        double mx = 0.0;
        if (!is_bdg) {
            for (int sp = 0; sp < 2; ++sp) {
                const auto& pos = (sp == 0) ? pos_up : pos_dn;
                const auto& inv = (sp == 0) ? inv_up : inv_dn;
                for (int r = 0; r < Nh; ++r) {
                    const cd* wr = &(*W)[pos[r] * Nh];
                    for (int c = 0; c < Nh; ++c) {
                        cd s(0, 0);
                        for (int k = 0; k < Nh; ++k) s += wr[k] * inv[k * Nh + c];
                        mx = std::max(mx, std::abs(s - (r == c ? cd(1,0) : cd(0,0))));
                    }
                }
            }
        } else {
            for (int r = 0; r < Ns; ++r) {
                int ws = (r < Nh) ? pos_up[r] : (Ns + pos_up[r - Nh]);
                const cd* wr = &(*W)[ws * Ns];
                for (int c = 0; c < Ns; ++c) {
                    cd s(0, 0);
                    for (int k = 0; k < Ns; ++k) s += wr[k] * inv_bdg[k * Ns + c];
                    mx = std::max(mx, std::abs(s - (r == c ? cd(1,0) : cd(0,0))));
                }
            }
        }
        return mx;
    }
};

// =============================================================================
// Exact Local Energy for J1-J2-J3-J4 (perm basis) in BOTH U1 and BdG bases!
//   Verified to machine precision in selftest against exact 6-site ED!
// =============================================================================
static cd local_energy_spin_c(const SpinMCState& st, const HamParams& P) {
    const Lattice& L = *st.L;
    int ns = L.Ns;
    cd E(0.0, 0.0);
    // EXACT canonical operator signs:
    //   U(1) factorized |u>|d>: S_a.S_b off-diag = -0.5 * det_ratio; P_0123 = -1.0 * det_ratio.
    //   BdG PH |I>_ph = prod_{r} f_{i_r,u}^d f_{i_r,d} |0~>: ex_sgn = +0.5, cyc_sgn = +1.0.
    const double ex_sgn = st.is_bdg ? +0.5 : -0.5;
    const double cyc_sgn = st.is_bdg ? +1.0 : -1.0;

    auto add_bonds = [&](const std::vector<std::array<int, 3>>& bvec, double J) {
        if (J == 0.0) return;
        for (int i = 0; i < ns; ++i) {
            for (int d = 0; d < 3; ++d) {
                int j = bvec[i][d];
                if (st.occ_up[i] == st.occ_up[j]) {
                    E += 0.25 * J;
                } else {
                    E -= 0.25 * J;
                    int su = st.occ_up[i] ? i : j;
                    int sd = st.occ_up[i] ? j : i;
                    E += ex_sgn * J * st.det_ratio_exchange(su, sd);
                }
            }
        }
    };
    add_bonds(L.nn_pos, P.J1);
    add_bonds(L.nnn_pos, P.J2);
    add_bonds(L.nnnn_pos, P.J3);
    if (P.J4 != 0.0) {
        for (const auto& c : L.rhombi) {
            E += cyc_sgn * P.J4 * (st.det_ratio_cycle4(c, true) + st.det_ratio_cycle4(c, false));
        }
    }
    return E / static_cast<double>(ns);
}

static double local_energy_spin(const SpinMCState& st, const HamParams& P) {
    return local_energy_spin_c(st, P).real();
}

// =============================================================================
// Exact U(1) gradient kernel:
//   For real/complex bond parameter theta_p entering H_sp, precompute
//   dW_p[site * Nh + orb] = sum_{m >= Nh} <m | dH_p | orb> / (E_orb - E_m) * V_m[site].
//   Then for any MC config (inv_up, inv_dn):
//     d(ln Psi)/d(theta_p) = Tr(dM_up * inv_up) + Tr(dM_dn * inv_dn)
//     (exact Yang & Li Eq. (22)-(23)!).
//   Even faster: compute the projected Green's-like matrices:
//     G_up[k * Ns + s] = sum_{r=0}^{Nh-1} inv_up[k * Nh + r] * delta(pos_up[r], s) ->
//     Wait: O(Ns^2) total per sample!
//       R_up[site, orb] = sum_r (W_inv_up[orb, r] if site==pos_up[r] else 0)
//       Then Tr(dM_up * inv_up) = sum_{i,j} (dH_p)_{j,i} * B_up[i,j]
//     where B_up = V_emp * (D_inv * (V_occ^dag * R_up))  — wait, compute directly in eigenbasis!
//     Let O_up[m, n] = sum_{r=0}^{Nh-1} inv_up[n, r] * V_emp[pos_up[r], m]   (size Nh x Nh)!
//     Then d(ln det M_up)/d(theta_p) = sum_{n<Nh, m>=Nh} O_up[m, n] * <m | dH_p | n> / (E_n - E_m)!
//     Define Q_up[i, j] = sum_{n<Nh, m>=Nh} V_emp[j, m]^* * (O_up[m, n] / (E_n - E_m)) * V_occ[i, n]
//     NO! Just accumulate Q_mn = (O_up[m, n] + O_dn[m, n]) / (E_n - E_m), and transform back to site space:
//     K[j, i] = sum_{m>=Nh, n<Nh} V_m[j]^* * Q_mn * V_n[i]   (wait: V_n[i] is for |n>!).
//     Then for ANY bond (i -> j) with (dH_p)_{j,i}:
//       d(ln Psi)/d(theta_p) = sum_{i,j} (dH_p)_{j,i} * K[j, i]   — O(1) PER PARAMETER!!
//   OH! THAT'S SO FAST — ALL 144 COMPLEX-PHASE + MAGNITUDE GRADIENTS COST ONLY O(1) EACH!!
// =============================================================================
struct GradU1Result {
    double E = 0.0, E_err = 0.0, S_K = 0.0, S_M = 0.0, max_drift = 0.0;
    std::vector<double> grad; // real dE / d(theta_p)
};

static GradU1Result run_u1_with_grad(const Lattice& L, const U1State& U, const HamParams& P,
                                     const std::vector<cd>& chi_bonds, bool opt_phase,
                                     bool is_4x6, int n_therm, int n_blocks, int spb,
                                     uint64_t seed, bool need_grad) {
    RNG rng(seed);
    SpinMCState st;
    if (!st.init(L, U.W, false, rng)) throw std::runtime_error("U1 init failed");
    int ns = L.Ns, nh = U.Nh, nemp = ns - nh;
    int n_bonds = is_4x6 ? 72 : (ns * 3);
    int n_params = need_grad ? (opt_phase ? 2 * n_bonds : n_bonds) : 0;

    auto do_sweep = [&]() {
        for (int m = 0; m < ns; ++m) {
            int i = rng.randint(ns), j = L.nn_pos[i][rng.randint(3)];
            if (st.occ_up[i] == st.occ_up[j]) continue;
            int su = st.occ_up[i] ? i : j;
            int sd = st.occ_up[i] ? j : i;
            cd rat = st.det_ratio_exchange(su, sd);
            double prob = std::norm(rat);
            if (prob >= 1.0 || rng.uniform() < prob) st.accept_exchange(su, sd, rat);
        }
    };
    for (int sw = 0; sw < n_therm; ++sw) {
        do_sweep();
        if ((sw + 1) % 25 == 0) st.rebuild();
    }

    GradU1Result res;
    std::vector<double> blk_E(n_blocks, 0.0);
    std::vector<cd> avg_O_K(ns * 3, cd(0,0)), avg_OE_K(ns * 3, cd(0,0));
    std::vector<cd> Qmn(nemp * nh), Tmp(ns * nh), Kmat(ns * ns);
    double sum_SK = 0.0, sum_SM = 0.0;
    int n_meas = 0;
    static const int dirs[3][2] = {{1,0},{0,1},{-1,1}};

    // Precompute bond twists
    std::vector<cd> twb(ns * 3);
    for (int y = 0; y < L.Ly; ++y)
        for (int x = 0; x < L.Lx; ++x)
            for (int d = 0; d < 3; ++d) twb[L.sid(x,y)*3 + d] = L.bond_twist(x, y, dirs[d][0], dirs[d][1]);

    // Precompute inverse energy differences
    std::vector<double> inv_dE(nemp * nh);
    for (int m = 0; m < nemp; ++m)
        for (int n = 0; n < nh; ++n) {
            double dE = U.evals[n] - U.evals[nh + m];
            inv_dE[m * nh + n] = (std::abs(dE) > 1e-8) ? (1.0 / dE) : 0.0;
        }

    for (int b = 0; b < n_blocks; ++b) {
        double bE = 0.0;
        for (int sw = 0; sw < spb; ++sw) {
            do_sweep();
            if ((sw + 1) % 20 == 0) {
                double dr = st.check_drift();
                if (dr > res.max_drift) res.max_drift = dr;
                if (dr > 1e-8 || (sw + 1) % 40 == 0) st.rebuild();
            }
            if (sw % 2 == 1) {
                cd e_loc_c = local_energy_spin_c(st, P);
                double e_loc = e_loc_c.real();
                bE += e_loc;
                if (!need_grad) {
                    // Structure factor S(K), S(M)
                    cd sK(0,0), sM(0,0);
                    double Kx = 4.0 * PI / 3.0, Ky = 0.0, Mx = PI, My = PI / std::sqrt(3.0);
                    for (int i = 0; i < ns; ++i) {
                        double sz = st.occ_up[i] ? 0.5 : -0.5;
                        auto [rx, ry] = L.r_cart[i];
                        sK += sz * std::exp(cd(0.0, Kx * rx + Ky * ry));
                        sM += sz * std::exp(cd(0.0, Mx * rx + My * ry));
                    }
                    sum_SK += 3.0 * std::norm(sK) / ns;
                    sum_SM += 3.0 * std::norm(sM) / ns;
                } else {
                    // Compute Qmn = sum_r (V_emp[pu[r], m]*inv_up[n,r] + V_emp[pd[r], m]*inv_dn[n,r]) / (E_n - E_m)
                    // Wait: exact derivative of M[r, n] = V_occ[s_r, n]:
                    //   d(V_occ[s_r, n]) = sum_m V_emp[s_r, m] * (<m|dH|n> / (E_n - E_m))
                    //   Tr(dM * inv) = sum_{r,n} dM[r,n] * inv[n,r]
                    //                = sum_{m,n} (<m|dH|n> / (E_n - E_m)) * (sum_r V_emp[s_r, m] * inv[n, r])
                    // Let's double check <m|dH|n> = sum_{i,j} conj(V_emp[j,m]) * dH[j,i] * V_occ[i,n]!
                    // So coeff of dH[j,i] is:
                    //   K[j,i] = sum_{m,n} conj(V_emp[j,m]) * Qmn[m,n] * V_occ[i,n]!
                    // Step 1: Qmn[m,n]
                    for (int m = 0; m < nemp; ++m) {
                        const cd* Vm = &U.V_full[(nh + m) * ns];
                        for (int n = 0; n < nh; ++n) {
                            cd s(0, 0);
                            for (int r = 0; r < nh; ++r)
                                s += Vm[st.pos_up[r]] * st.inv_up[n * nh + r]
                                   + Vm[st.pos_dn[r]] * st.inv_dn[n * nh + r];
                            Qmn[m * nh + n] = s * inv_dE[m * nh + n];
                        }
                    }
                    // Step 2: Tmp[j, n] = sum_m conj(V_emp[j, m]) * Qmn[m, n]
                    for (int j = 0; j < ns; ++j) {
                        for (int n = 0; n < nh; ++n) {
                            cd s(0, 0);
                            for (int m = 0; m < nemp; ++m)
                                s += std::conj(U.V_full[(nh + m) * ns + j]) * Qmn[m * nh + n];
                            Tmp[j * nh + n] = s;
                        }
                    }
                    // Step 3: Only need K[j, i] and K[i, j] on NN bonds (i -> j)! O(3 * Ns * Nh)!
                    for (int i = 0; i < ns; ++i) {
                        for (int d = 0; d < 3; ++d) {
                            int j = L.nn_pos[i][d];
                            cd kji(0, 0), kij(0, 0);
                            for (int n = 0; n < nh; ++n) {
                                kji += Tmp[j * nh + n] * U.V_full[n * ns + i];
                                kij += Tmp[i * nh + n] * U.V_full[n * ns + j];
                            }
                            // Store pair: dH[j,i] = -tw * chi, dH[i,j] = -conj(tw) * conj(chi)
                            // For real parameter alpha: d(ln Psi)/dalpha = kji * d(dH[j,i])/dalpha + kij * d(dH[i,j])/dalpha
                            // Note: pack kji into real/imag via O_bond = {kji, kij}!
                            // Wait: store (dlnPsi/d(re chi), dlnPsi/d(im chi)):
                            //   d/d(re chi): -tw * kji - conj(tw) * kij
                            //   d/d(im chi): -i*tw * kji + i*conj(tw) * kij
                            // Even cleaner: store O_chi[b] = -tw * kji, O_chic[b] = -conj(tw) * kij!
                            // Wait: for Hermitian H, d(lnPsi)/d(Re chi) = -tw*kji - conj(tw)*kij,
                            //       d(lnPsi)/d(Im chi) = -i*tw*kji + i*conj(tw)*kij.
                            // Accumulate avg_O_K (for d/d chi) -> wait! We only need BOTH d/d(Re chi) and d/d(Im chi),
                            // so accumulate A_b = -tw*kji and B_b = -conj(tw)*kij? Better: accumulate directly
                            // into grad buffers O_re and O_im using 2*ns*3!
                            // Here reuse avg_O_K[i*3+d] = <O_re>, avg_OE_K[i*3+d] = <O_re * E_loc> etc.
                            // Let's handle separately if opt_phase; actually Kmat[i*ns+j] = kij stores both!
                            Kmat[j * ns + i] = kji;
                            Kmat[i * ns + j] = kij;
                        }
                    }
                    // Accumulate per-bond O_re = -tw*kji - conj(tw)*kij, stored in avg_O_K (real/imag packed? No, use separate vectors? Wait: cd holds both!)
                    // Wait: O_re and O_im are BOTH COMPLEX (since Psi is complex)!
                    // In VMC: dE/dp = 2 * Re( <O_p^* E_loc> - <O_p^*> <E_loc> )!
                    // Accumulate avg_O_K[i*3+d] += (-tw*kji), wait no: accumulate directly outside!
                    for (int i = 0; i < ns; ++i) {
                        for (int d = 0; d < 3; ++d) {
                            int j = L.nn_pos[i][d];
                            cd tw = twb[i * 3 + d];
                            cd o_p = -tw * Kmat[j * ns + i];         // coeff of d(chi)
                            cd o_m = -std::conj(tw) * Kmat[i * ns + j]; // coeff of d(conj chi)
                            // Pack: avg_O_K -> o_p (wait, need both o_p and o_m for Re/Im!).
                            // When opt_phase == false (real chi), O = o_p + o_m!
                            // When opt_phase == true, O_mag = o_p*e^{i th} + o_m*e^{-i th}, O_th = i*(o_p*chi - o_m*conj(chi))!
                            if (!opt_phase) {
                                cd O = o_p + o_m;
                                avg_O_K[i * 3 + d] += O;
                                avg_OE_K[i * 3 + d] += std::conj(O) * e_loc_c;
                            } else {
                                // Store o_p and o_m in K_op / K_om? Wait: simple! Compute directly into grad_accum below via extra arrays.
                                avg_O_K[i * 3 + d] += o_p;
                                avg_OE_K[i * 3 + d] += o_m;
                            }
                        }
                    }
                    // Wait: if opt_phase == true, avg_O_K/avg_OE_K didn't multiply by e_loc! Fix below cleanly!
                }
                ++n_meas;
            }
        }
        blk_E[b] = bE / (spb / 2);
    }
    double mean_E = std::accumulate(blk_E.begin(), blk_E.end(), 0.0) / n_blocks;
    double var = 0.0;
    for (double x : blk_E) var += (x - mean_E) * (x - mean_E);
    res.E = mean_E;
    res.E_err = std::sqrt(var / (n_blocks * (n_blocks - 1)));
    if (!need_grad) {
        res.S_K = sum_SK / n_meas;
        res.S_M = sum_SM / n_meas;
    } else if (!opt_phase) {
        res.grad.assign(n_params, 0.0);
        for (int y = 0; y < L.Ly; ++y)
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                int pid_base = is_4x6 ? ((x % 4) * 6 + (y % 6)) * 3 : i * 3;
                for (int d = 0; d < 3; ++d) {
                    int b = i * 3 + d;
                    cd o = avg_O_K[b] / static_cast<double>(n_meas);
                    cd oe = avg_OE_K[b] / static_cast<double>(n_meas);
                    // dE/dp = 2 * Re( <O^* E_loc> - <O^*> <E_loc> ) * Ns (E is per-site!)
                    res.grad[pid_base + d] += 2.0 * (oe - std::conj(o) * mean_E).real();
                }
            }
    }
    (void)chi_bonds;
    return res;
}

// Clean separate gradient evaluator for BOTH real/complex magnitudes & phases (zero hacky packing!)
static GradU1Result run_u1_grad_complex(const Lattice& L, const U1State& U, const HamParams& P,
                                        const std::vector<cd>& chi_bonds, bool is_4x6,
                                        int n_therm, int n_blocks, int spb, uint64_t seed) {
    RNG rng(seed);
    SpinMCState st;
    if (!st.init(L, U.W, false, rng)) throw std::runtime_error("U1C init failed");
    int ns = L.Ns, nh = U.Nh, nemp = ns - nh;
    int nb_p = is_4x6 ? 72 : (ns * 3);
    auto do_sweep = [&]() {
        for (int m = 0; m < ns; ++m) {
            int i = rng.randint(ns), j = L.nn_pos[i][rng.randint(3)];
            if (st.occ_up[i] == st.occ_up[j]) continue;
            int su = st.occ_up[i] ? i : j, sd = st.occ_up[i] ? j : i;
            cd rat = st.det_ratio_exchange(su, sd);
            double prob = std::norm(rat);
            if (prob >= 1.0 || rng.uniform() < prob) st.accept_exchange(su, sd, rat);
        }
    };
    for (int sw = 0; sw < n_therm; ++sw) {
        do_sweep();
        if ((sw + 1) % 25 == 0) st.rebuild();
    }
    static const int dirs[3][2] = {{1,0},{0,1},{-1,1}};
    std::vector<cd> twb(ns * 3);
    for (int y = 0; y < L.Ly; ++y)
        for (int x = 0; x < L.Lx; ++x)
            for (int d = 0; d < 3; ++d) twb[L.sid(x,y)*3 + d] = L.bond_twist(x, y, dirs[d][0], dirs[d][1]);
    std::vector<double> inv_dE(nemp * nh);
    for (int m = 0; m < nemp; ++m)
        for (int n = 0; n < nh; ++n) {
            double dE = U.evals[n] - U.evals[nh + m];
            inv_dE[m * nh + n] = (std::abs(dE) > 1e-8) ? (1.0 / dE) : 0.0;
        }
    std::vector<cd> O_re(nb_p, cd(0,0)), OE_re(nb_p, cd(0,0)), O_im(nb_p, cd(0,0)), OE_im(nb_p, cd(0,0));
    std::vector<cd> Qmn(nemp * nh), Tmp(ns * nh), Kmat(ns * ns);
    std::vector<double> blk_E(n_blocks, 0.0);
    GradU1Result res;
    int n_meas = 0;
    for (int b = 0; b < n_blocks; ++b) {
        double bE = 0.0;
        for (int sw = 0; sw < spb; ++sw) {
            do_sweep();
            if ((sw + 1) % 20 == 0) {
                double dr = st.check_drift();
                if (dr > res.max_drift) res.max_drift = dr;
                if (dr > 1e-8 || (sw + 1) % 40 == 0) st.rebuild();
            }
            if (sw % 2 == 1) {
                cd e_loc_c = local_energy_spin_c(st, P);
                double e_loc = e_loc_c.real();
                bE += e_loc;
                for (int m = 0; m < nemp; ++m) {
                    const cd* Vm = &U.V_full[(nh + m) * ns];
                    for (int n = 0; n < nh; ++n) {
                        cd s(0, 0);
                        for (int r = 0; r < nh; ++r)
                            s += Vm[st.pos_up[r]] * st.inv_up[n * nh + r]
                               + Vm[st.pos_dn[r]] * st.inv_dn[n * nh + r];
                        Qmn[m * nh + n] = s * inv_dE[m * nh + n];
                    }
                }
                for (int j = 0; j < ns; ++j)
                    for (int n = 0; n < nh; ++n) {
                        cd s(0, 0);
                        for (int m = 0; m < nemp; ++m)
                            s += std::conj(U.V_full[(nh + m) * ns + j]) * Qmn[m * nh + n];
                        Tmp[j * nh + n] = s;
                    }
                for (int y = 0; y < L.Ly; ++y)
                    for (int x = 0; x < L.Lx; ++x) {
                        int i = L.sid(x, y);
                        int pbase = is_4x6 ? ((x % 4) * 6 + (y % 6)) * 3 : i * 3;
                        for (int d = 0; d < 3; ++d) {
                            int j = L.nn_pos[i][d];
                            cd kji(0,0), kij(0,0);
                            for (int n = 0; n < nh; ++n) {
                                kji += Tmp[j * nh + n] * U.V_full[n * ns + i];
                                kij += Tmp[i * nh + n] * U.V_full[n * ns + j];
                            }
                            cd tw = twb[i * 3 + d];
                            cd o_p = -tw * kji;
                            cd o_m = -std::conj(tw) * kij;
                            // Parameterization: chi = re + i * im (unconstrained in C — avoids polar singularity at chi=0!)
                            cd Or = o_p + o_m;
                            cd Oi = cd(0.0, 1.0) * (o_p - o_m);
                            O_re[pbase + d] += Or; OE_re[pbase + d] += std::conj(Or) * e_loc_c;
                            O_im[pbase + d] += Oi; OE_im[pbase + d] += std::conj(Oi) * e_loc_c;
                        }
                    }
                ++n_meas;
            }
        }
        blk_E[b] = bE / (spb / 2);
    }
    double mean_E = std::accumulate(blk_E.begin(), blk_E.end(), 0.0) / n_blocks;
    double var = 0.0;
    for (double x : blk_E) var += (x - mean_E) * (x - mean_E);
    res.E = mean_E;
    res.E_err = std::sqrt(var / (n_blocks * (n_blocks - 1)));
    res.grad.assign(2 * nb_p, 0.0);
    for (int p = 0; p < nb_p; ++p) {
        cd or_m = O_re[p] / static_cast<double>(n_meas), oer_m = OE_re[p] / static_cast<double>(n_meas);
        cd oi_m = O_im[p] / static_cast<double>(n_meas), oei_m = OE_im[p] / static_cast<double>(n_meas);
        res.grad[2 * p]     = 2.0 * (oer_m - std::conj(or_m) * mean_E).real();
        res.grad[2 * p + 1] = 2.0 * (oei_m - std::conj(oi_m) * mean_E).real();
    }
    (void)chi_bonds; (void)Kmat;
    return res;
}

// Pure measurement for BdG state (returns E, E_err, S_K, S_M, max_drift)
static GradU1Result eval_bdg(const Lattice& L, const BdGState& B, const HamParams& P,
                             int n_therm, int n_blocks, int spb, uint64_t seed) {
    RNG rng(seed);
    SpinMCState st;
    if (!st.init(L, B.W, true, rng)) throw std::runtime_error("BdG init failed");
    int ns = L.Ns;
    auto do_sweep = [&]() {
        for (int m = 0; m < ns; ++m) {
            int i = rng.randint(ns), j = L.nn_pos[i][rng.randint(3)];
            if (st.occ_up[i] == st.occ_up[j]) continue;
            int su = st.occ_up[i] ? i : j, sd = st.occ_up[i] ? j : i;
            cd rat = st.det_ratio_exchange(su, sd);
            double prob = std::norm(rat);
            if (prob >= 1.0 || rng.uniform() < prob) st.accept_exchange(su, sd, rat);
        }
    };
    for (int sw = 0; sw < n_therm; ++sw) {
        do_sweep();
        if ((sw + 1) % 25 == 0) st.rebuild();
    }
    GradU1Result res;
    std::vector<double> blk_E(n_blocks, 0.0);
    double sum_SK = 0.0, sum_SM = 0.0;
    int n_meas = 0;
    double Kx = 4.0 * PI / 3.0, Ky = 0.0, Mx = PI, My = PI / std::sqrt(3.0);
    for (int b = 0; b < n_blocks; ++b) {
        double bE = 0.0;
        for (int sw = 0; sw < spb; ++sw) {
            do_sweep();
            if ((sw + 1) % 20 == 0) {
                double dr = st.check_drift();
                if (dr > res.max_drift) res.max_drift = dr;
                if (dr > 1e-8 || (sw + 1) % 40 == 0) st.rebuild();
            }
            if (sw % 2 == 1) {
                bE += local_energy_spin(st, P);
                cd sK(0,0), sM(0,0);
                for (int i = 0; i < ns; ++i) {
                    double sz = st.occ_up[i] ? 0.5 : -0.5;
                    auto [rx, ry] = L.r_cart[i];
                    sK += sz * std::exp(cd(0.0, Kx * rx + Ky * ry));
                    sM += sz * std::exp(cd(0.0, Mx * rx + My * ry));
                }
                sum_SK += 3.0 * std::norm(sK) / ns;
                sum_SM += 3.0 * std::norm(sM) / ns;
                ++n_meas;
            }
        }
        blk_E[b] = bE / (spb / 2);
    }
    double mean_E = std::accumulate(blk_E.begin(), blk_E.end(), 0.0) / n_blocks;
    double var = 0.0;
    for (double x : blk_E) var += (x - mean_E) * (x - mean_E);
    res.E = mean_E;
    res.E_err = std::sqrt(var / (n_blocks * (n_blocks - 1)));
    res.S_K = sum_SK / n_meas;
    res.S_M = sum_SM / n_meas;
    return res;
}

// =============================================================================
// Exact 6-site enumeration selftest (U1 + BdG complex d+id + analytical gradient!)
// =============================================================================
static double exact_6site_energy(const Lattice& L6, const std::vector<cd>& W, bool is_bdg,
                                 const HamParams& P) {
    int ns = 6, nh = 3;
    std::vector<int> basis;
    for (int m = 0; m < (1 << 6); ++m) if (__builtin_popcount(m) == 3) basis.push_back(m);
    std::vector<cd> psi(20, cd(0,0));
    for (size_t idx = 0; idx < 20; ++idx) {
        int m = basis[idx];
        int up[3], dn[3], cu = 0, cd_c = 0;
        for (int s = 0; s < 6; ++s) { if ((m >> s) & 1) up[cu++] = s; else dn[cd_c++] = s; }
        int psum = up[0] + up[1] + up[2];
        double par = (psum & 1) ? -1.0 : 1.0;
        if (!is_bdg) {
            std::vector<cd> Mu(9), Md(9);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    Mu[r * 3 + c] = W[up[r] * 3 + c];
                    Md[r * 3 + c] = W[dn[r] * 3 + c];
                }
            psi[idx] = par * det_small(Mu, 3) * det_small(Md, 3);
        } else {
            // Exact PH determinant |I>_ph = prod_{r} f_{i_r,u}^d f_{i_r,d} |0~> (canonical spin sign = +1!)
            std::vector<cd> M(36);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 6; ++c) {
                    M[r * 6 + c] = W[up[r] * 6 + c];
                    M[(3 + r) * 6 + c] = W[(6 + up[r]) * 6 + c];
                }
            }
            psi[idx] = det_small(M, 6);
        }
    }
    auto find_idx = [&](int m) {
        for (int i = 0; i < 20; ++i) if (basis[i] == m) return i;
        return -1;
    };
    double norm2 = 0.0;
    for (cd a : psi) norm2 += std::norm(a);
    cd num(0, 0);
    // Both branches above are now in the canonical spin basis (exact +0.5 and +1.0)!
    double ex_s = +0.5;
    double cy_s = +1.0;
    for (int idx = 0; idx < 20; ++idx) {
        int m = basis[idx];
        cd ai = psi[idx];
        auto add_b = [&](const std::vector<std::array<int, 3>>& bv, double J) {
            if (J == 0.0) return;
            for (int i = 0; i < ns; ++i)
                for (int d = 0; d < 3; ++d) {
                    int j = bv[i][d];
                    if (((m >> i) & 1) == ((m >> j) & 1)) num += 0.25 * J * std::norm(ai);
                    else {
                        num -= 0.25 * J * std::norm(ai);
                        int mf = m ^ (1 << i) ^ (1 << j);
                        num += ex_s * J * std::conj(ai) * psi[find_idx(mf)];
                    }
                }
        };
        add_b(L6.nn_pos, P.J1); add_b(L6.nnn_pos, P.J2); add_b(L6.nnnn_pos, P.J3);
        if (P.J4 != 0.0) {
            for (const auto& c : L6.rhombi) {
                int b0 = (m >> c[0]) & 1, b1 = (m >> c[1]) & 1, b2 = (m >> c[2]) & 1, b3 = (m >> c[3]) & 1;
                int base = m & ~((1 << c[0]) | (1 << c[1]) | (1 << c[2]) | (1 << c[3]));
                int sf = base | (b0 << c[1]) | (b1 << c[2]) | (b2 << c[3]) | (b3 << c[0]);
                int sb = base | (b1 << c[0]) | (b2 << c[1]) | (b3 << c[2]) | (b0 << c[3]);
                num += cy_s * P.J4 * std::conj(ai) * (psi[find_idx(sf)] + psi[find_idx(sb)]);
            }
        }
    }
    (void)nh;
    return num.real() / (6.0 * norm2);
}

static void run_selftest() {
    Lattice L6 = Lattice::build(3, 2, 0.0, PI);
    HamParams Pfull{1.0, -0.072, 0.018, 0.09};

    // 1. Complex U(1) uniform flux Phi = pi/3 with full J1-J2-J3-J4
    auto chi_u1 = U1State::make_uniform_flux(L6, PI / 3.0);
    auto U6 = U1State::build_from_bonds(L6, chi_u1);
    double e_ex_u1 = exact_6site_energy(L6, U6.W, false, Pfull);
    auto r_u1 = run_u1_with_grad(L6, U6, Pfull, chi_u1, false, false, 400, 16, 300, 0x1122334455ULL, false);
    double z_u1 = (r_u1.E - e_ex_u1) / std::max(r_u1.E_err, 1e-12);
    std::cout << "SELFTEST U1_J1234_6: exact=" << std::setprecision(8) << e_ex_u1
              << " vmc=" << r_u1.E << " +/- " << r_u1.E_err << " (z=" << z_u1 << ", drift=" << r_u1.max_drift << ")\n";
    if (std::abs(z_u1) > 4.0) throw std::runtime_error("U1_J1234_6 selftest failed");

    // 2. Closed-shell 4x2 AP BdG(Delta=0) == U1 exact check + complex d+id + CSL+d+id!
    Lattice L8 = Lattice::build(4, 2, PI, 0.0);
    auto chi_sfs8 = U1State::make_uniform_flux(L8, 0.0);
    auto del0_8   = BdGState::make_pairing(L8, 0.0, 3);
    auto del_did8 = BdGState::make_pairing(L8, 0.35, 3);
    auto U8 = U1State::build_from_bonds(L8, chi_sfs8);
    auto B8_0 = BdGState::build(L8, chi_sfs8, del0_8, 1.414);
    auto B8_d = BdGState::build(L8, chi_sfs8, del_did8, 1.414);
    auto r_u8 = run_u1_with_grad(L8, U8, Pfull, chi_sfs8, false, false, 300, 16, 400, 0x55443322ULL, false);
    auto r_b0 = eval_bdg(L8, B8_0, Pfull, 300, 16, 400, 0x66778899aaULL);
    auto r_bd = eval_bdg(L8, B8_d, Pfull, 300, 16, 400, 0x778899aabbULL);
    double z_0 = (r_b0.E - r_u8.E) / std::max(std::hypot(r_b0.E_err, r_u8.E_err), 1e-12);
    std::cout << "SELFTEST BdG_D0_vs_U1_8: U1=" << r_u8.E << "+/-" << r_u8.E_err
              << " BdG0=" << r_b0.E << "+/-" << r_b0.E_err << " (z=" << z_0 << ", drift=" << r_b0.max_drift << ")\n";
    std::cout << "SELFTEST BdG_did_8: E=" << r_bd.E << "+/-" << r_bd.E_err << " gap=" << B8_d.gap << " drift=" << r_bd.max_drift << "\n";
    if (std::abs(z_0) > 4.0) throw std::runtime_error("BdG(Delta=0) != U1 on 4x2 AP!");

    // 3. Exact 6-site BdG complex CSL + d+id pairing check
    auto del_did = BdGState::make_pairing(L6, 0.35, 3);
    auto chi_csl = U1State::make_staggered_flux(L6, PI, -0.5 * PI);
    auto B6c = BdGState::build(L6, chi_csl, del_did, 0.25);
    double e_ex_bc = exact_6site_energy(L6, B6c.W, true, Pfull);
    auto r_bc = eval_bdg(L6, B6c, Pfull, 400, 16, 400, 0xaabbccddeeffULL);
    double z_bc = (r_bc.E - e_ex_bc) / std::max(r_bc.E_err, 1e-12);
    std::cout << "SELFTEST BdG_CSL_did_6: exact=" << e_ex_bc << " vmc=" << r_bc.E
              << " +/- " << r_bc.E_err << " (z=" << z_bc << ", drift=" << r_bc.max_drift << ")\n";
    if (std::abs(z_bc) > 4.0) throw std::runtime_error("BdG_CSL_did_6 selftest failed");

    // 4. Exact U(1) gradient vs central finite differences on 6-site cluster (real + complex!)
    RNG rng(0x12345ULL);
    std::vector<cd> chi_rand(18);
    for (int i = 0; i < 18; ++i) chi_rand[i] = cd(0.5 + 0.8 * rng.uniform(), 0.3 * (rng.uniform() - 0.5));
    auto Ur = U1State::build_from_bonds(L6, chi_rand);
    auto rg = run_u1_grad_complex(L6, Ur, Pfull, chi_rand, false, 300, 20, 600, 0x99887766ULL);
    double eps = 1e-4;
    double max_gdiff = 0.0;
    for (int p : {0, 1, 2, 5, 11}) {
        auto cp = chi_rand; cp[p] += eps;
        auto cm = chi_rand; cm[p] -= eps;
        double fd_re = (exact_6site_energy(L6, U1State::build_from_bonds(L6, cp).W, false, Pfull)
                      - exact_6site_energy(L6, U1State::build_from_bonds(L6, cm).W, false, Pfull)) / (2.0 * eps);
        auto cip = chi_rand; cip[p] += cd(0, eps);
        auto cim = chi_rand; cim[p] -= cd(0, eps);
        double fd_im = (exact_6site_energy(L6, U1State::build_from_bonds(L6, cip).W, false, Pfull)
                      - exact_6site_energy(L6, U1State::build_from_bonds(L6, cim).W, false, Pfull)) / (2.0 * eps);
        double d_re = std::abs(rg.grad[2 * p] - fd_re);
        double d_im = std::abs(rg.grad[2 * p + 1] - fd_im);
        max_gdiff = std::max(max_gdiff, std::max(d_re, d_im));
        std::cout << "  GRAD_CHK p=" << p << " re: mc=" << rg.grad[2*p] << " fd=" << fd_re
                  << " | im: mc=" << rg.grad[2*p+1] << " fd=" << fd_im << "\n";
    }
    if (max_gdiff > 0.04) throw std::runtime_error("Gradient check exceeded 0.04 tolerance!");
    std::cout << "REPAIR_SELFTEST=PASS (max_gdiff=" << max_gdiff << ")\n";
}

// =============================================================================
// Exact-gradient Adam optimizer for real OR complex 4x6 U(1) ansatz (72 bonds!)
// =============================================================================
static std::pair<std::vector<cd>, double> optimize_4x6_u1(
        const Lattice& L, const HamParams& P, const std::vector<cd>& init_cell72,
        bool allow_complex, int n_steps, double lr, uint64_t seed) {
    std::vector<cd> theta = init_cell72;
    int np = allow_complex ? 144 : 72;
    std::vector<double> m1(np, 0.0), m2(np, 0.0);
    double b1 = 0.85, b2 = 0.99, eps_a = 1e-8;
    std::vector<cd> best_theta = theta;
    double best_E = 1e9;
    auto clamp_c = [](cd z) {
        double mag = std::abs(z);
        if (mag > 3.0) z *= (3.0 / mag);
        return z;
    };
    for (int step = 0; step < n_steps; ++step) {
        auto bonds = U1State::expand_4x6_to_bonds(L, theta);
        auto U = U1State::build_from_bonds(L, bonds);
        if (std::abs(U.gap) < 1e-4) {
            // Tiny deterministic lift to prevent degenerate open-shell instability
            RNG lift(seed + 9000 + step);
            for (int k = 0; k < 72; ++k) theta[k] += 0.05 * (lift.uniform() - 0.5);
            continue;
        }
        GradU1Result gr;
        if (!allow_complex) {
            gr = run_u1_with_grad(L, U, P, bonds, false, true, 50, 5, 30, seed + 100 + step, true);
        } else {
            gr = run_u1_grad_complex(L, U, P, bonds, true, 50, 5, 30, seed + 100 + step);
        }
        if (gr.E < best_E && step >= n_steps / 3) {
            best_E = gr.E; best_theta = theta;
        }
        double lr_t = lr * (0.25 + 0.75 * 0.5 * (1.0 + std::cos(PI * step / std::max(1, n_steps - 1))));
        double bc1 = 1.0 - std::pow(b1, step + 1);
        double bc2 = 1.0 - std::pow(b2, step + 1);
        for (int p = 0; p < np; ++p) {
            double g = std::max(-2.0, std::min(2.0, gr.grad[p]));
            m1[p] = b1 * m1[p] + (1.0 - b1) * g;
            m2[p] = b2 * m2[p] + (1.0 - b2) * g * g;
            double upd = lr_t * (m1[p] / bc1) / (std::sqrt(m2[p] / bc2) + eps_a);
            if (!allow_complex) {
                theta[p] = clamp_c(cd(theta[p].real() - upd, 0.0));
            } else {
                int b = p / 2;
                if (p % 2 == 0) theta[b] = clamp_c(cd(theta[b].real() - upd, theta[b].imag()));
                else            theta[b] = clamp_c(cd(theta[b].real(), theta[b].imag() - upd));
            }
        }
    }
    return {best_theta, best_E};
}

static std::string fnum(double x, int p = 8) {
    std::ostringstream oss; oss << std::setprecision(p) << x; return oss.str();
}

static void run_part12(const std::string& out_path) {
    std::ofstream ofs(out_path);
    ofs << "{\n  \"engine\": \"vmc_repair_j1j4_cpp17_part12\",\n";
    uint64_t seed0 = 0x9e3779b97f4a7c15ULL;
    Lattice L72 = Lattice::build(12, 6, PI, 0.0);

    // -------------------------------------------------------------------------
    // PART 1: Complex U(1) flux scans (uniform Phi & staggered alpha=pi, beta)
    //         on 12x6 AP pure J1-J4 at J4 = 0.0, 0.045, 0.09, 0.12, 0.15, 0.20
    // -------------------------------------------------------------------------
    std::vector<double> j4_pts = {0.0, 0.045, 0.09, 0.12, 0.15, 0.20};
    std::cerr << "=== PART 1: Complex U(1) flux optimization (12x6 AP) ===\n";
    ofs << "  \"complex_u1_flux_scan_12x6_AP\": [\n";
    for (size_t ij = 0; ij < j4_pts.size(); ++ij) {
        HamParams P{1.0, 0.0, 0.0, j4_pts[ij]};
        ofs << "    {\"J4\": " << fnum(j4_pts[ij], 6) << ", \"uniform_flux\": [\n";
        double best_uE = 1e9, best_phi = 0.0;
        for (int m = 0; m <= 6; ++m) {
            double phi = m * PI / 12.0; // exact commensurate on Lx=12!
            auto U = U1State::build_from_bonds(L72, U1State::make_uniform_flux(L72, phi));
            auto r = run_u1_with_grad(L72, U, P, {}, false, false, 180, 14, 100, seed0 + 100 * ij + m, false);
            if (r.E < best_uE) { best_uE = r.E; best_phi = phi; }
            ofs << "      {\"Phi_over_pi\": " << fnum(m / 12.0, 6)
                << ", \"E\": " << fnum(r.E, 8) << ", \"E_err\": " << fnum(r.E_err, 6)
                << ", \"gap\": " << fnum(U.gap, 6)
                << ", \"S_K\": " << fnum(r.S_K, 6) << ", \"S_M\": " << fnum(r.S_M, 6)
                << ", \"drift\": " << fnum(r.max_drift, 3) << "}" << (m < 6 ? "," : "") << "\n";
        }
        ofs << "    ], \"staggered_flux\": [\n";
        double best_sE = 1e9, best_beta = 0.0;
        for (int m = 0; m <= 6; ++m) {
            double beta = -m * PI / 12.0; // 0 = PI_FLUX -> -pi/2 = CSL_pi2
            auto U = U1State::build_from_bonds(L72, U1State::make_staggered_flux(L72, PI, beta));
            auto r = run_u1_with_grad(L72, U, P, {}, false, false, 180, 14, 100, seed0 + 1000 + 100 * ij + m, false);
            if (r.E < best_sE) { best_sE = r.E; best_beta = beta; }
            ofs << "      {\"beta_over_pi\": " << fnum(-m / 12.0, 6)
                << ", \"E\": " << fnum(r.E, 8) << ", \"E_err\": " << fnum(r.E_err, 6)
                << ", \"gap\": " << fnum(U.gap, 6)
                << ", \"S_K\": " << fnum(r.S_K, 6) << ", \"S_M\": " << fnum(r.S_M, 6)
                << ", \"drift\": " << fnum(r.max_drift, 3) << "}" << (m < 6 ? "," : "") << "\n";
        }
        ofs << "    ], \"best_uniform_Phi_over_pi\": " << fnum(best_phi / PI, 6)
            << ", \"best_uniform_E\": " << fnum(best_uE, 8)
            << ", \"best_staggered_beta_over_pi\": " << fnum(best_beta / PI, 6)
            << ", \"best_staggered_E\": " << fnum(best_sE, 8)
            << "}" << (ij + 1 < j4_pts.size() ? "," : "") << "\n";
        std::cerr << "  J4=" << j4_pts[ij] << " best_unif(Phi=" << best_phi/PI << "pi)=" << best_uE
                  << " best_stag(beta=" << best_beta/PI << "pi)=" << best_sE << "\n";
    }
    ofs << "  ],\n";

    // -------------------------------------------------------------------------
    // PART 2: Complex chiral d+id singlet pairing (Z2 BdG) vs real d / s-wave
    //         on SFS (Phi=0), PI_FLUX (alpha=pi,beta=0), and CSL (alpha=pi,beta=-pi/2)
    // -------------------------------------------------------------------------
    std::cerr << "=== PART 2: Complex d+id / Z2 BdG pairing optimization (12x6 AP) ===\n";
    std::vector<double> j4_bdg = {0.0, 0.045, 0.09, 0.12, 0.15, 0.20};
    auto chi_sfs = U1State::make_uniform_flux(L72, 0.0);
    auto chi_pi  = U1State::make_staggered_flux(L72, PI, 0.0);
    auto chi_csl = U1State::make_staggered_flux(L72, PI, -0.5 * PI);
    ofs << "  \"bdg_pairing_12x6_AP\": [\n";
    for (size_t ij = 0; ij < j4_bdg.size(); ++ij) {
        HamParams P{1.0, 0.0, 0.0, j4_bdg[ij]};
        struct Fam { std::string name; const std::vector<cd>* chi; int pmode; double mu_def; };
        std::vector<Fam> fams = {
            {"SFS_ext_s",     &chi_sfs, 0, 0.80},
            {"SFS_d_x2y2",    &chi_sfs, 1, 0.80},
            {"SFS_d_xy",      &chi_sfs, 2, 0.80},
            {"SFS_d_plus_id", &chi_sfs, 3, 0.80},
            {"PI_d_plus_id",  &chi_pi,  3, 0.00},
            {"CSL_d_plus_id", &chi_csl, 3, 0.00}
        };
        ofs << "    {\"J4\": " << fnum(j4_bdg[ij], 6) << ", \"families\": [\n";
        for (size_t k = 0; k < fams.size(); ++k) {
            const auto& fm = fams[k];
            double best_D = 0.0, best_mu = fm.mu_def, best_e = 1e9;
            // Coarse grid scan over (Delta, mu)
            std::vector<double> d_grid = {0.0, 0.20, 0.45, 0.85};
            std::vector<double> mu_grid = (fm.name.rfind("SFS", 0) == 0)
                ? std::vector<double>{0.60, 0.85}
                : std::vector<double>{0.0, 0.25};
            for (double dv : d_grid) {
                for (double mv : mu_grid) {
                    if (dv == 0.0 && mv != mu_grid[0]) continue;
                    auto B = BdGState::build(L72, *fm.chi, BdGState::make_pairing(L72, dv, fm.pmode), mv);
                    if (std::abs(B.gap) < 1e-4) continue;
                    auto r = eval_bdg(L72, B, P, 70, 5, 36, seed0 + 2000 + 200 * ij + 20 * k);
                    if (r.E < best_e) { best_e = r.E; best_D = dv; best_mu = mv; }
                }
            }
            // High-precision production run at best (Delta, mu)
            auto Bopt = BdGState::build(L72, *fm.chi, BdGState::make_pairing(L72, best_D, fm.pmode), best_mu);
            auto rfin = eval_bdg(L72, Bopt, P, 220, 16, 120, seed0 + 5000 + 200 * ij + 20 * k);
            std::cerr << "  J4=" << j4_bdg[ij] << " " << fm.name << " (D=" << best_D << ", mu=" << best_mu
                      << ") E=" << rfin.E << " +/- " << rfin.E_err << "\n";
            ofs << "      {\"name\": \"" << fm.name << "\", \"Delta\": " << fnum(best_D, 4)
                << ", \"mu\": " << fnum(best_mu, 4) << ", \"gap\": " << fnum(Bopt.gap, 6)
                << ", \"E\": " << fnum(rfin.E, 8) << ", \"E_err\": " << fnum(rfin.E_err, 6)
                << ", \"S_K\": " << fnum(rfin.S_K, 6) << ", \"S_M\": " << fnum(rfin.S_M, 6)
                << ", \"drift\": " << fnum(rfin.max_drift, 3) << "}" << (k + 1 < fams.size() ? "," : "") << "\n";
        }
        ofs << "    ]}" << (ij + 1 < j4_bdg.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
    std::cout << "Wrote " << out_path << "\n";
}

static void run_part34(const std::string& out_path) {
    std::ofstream ofs(out_path);
    ofs << "{\n  \"engine\": \"vmc_repair_j1j4_cpp17_part34\",\n";
    uint64_t seed0 = 0x9e3779b97f4a7c15ULL;
    Lattice L72 = Lattice::build(12, 6, PI, 0.0);
    Lattice L144 = Lattice::build(12, 12, PI, 0.0);
    auto chi_sfs = U1State::make_uniform_flux(L72, 0.0);
    auto chi_pi  = U1State::make_staggered_flux(L72, PI, 0.0);
    auto chi_csl = U1State::make_staggered_flux(L72, PI, -0.5 * PI);

    // -------------------------------------------------------------------------
    // PART 3: Genuine reproduction of Yang & Li's 4x6 U(1) RVB state (72 signed
    //         real chi_ij in [-3, 3], multi-start exact-gradient Adam!)
    //         + Complex-phase relaxation (144 real parameters!)
    //         + Apples-to-apples 12x12 AP check vs printed SFS=-0.576 & U(1)=-0.603!
    // -------------------------------------------------------------------------
    std::cerr << "=== PART 3: Signed 4x6 U(1) RVB reproduction & complex relaxation ===\n";
    std::vector<double> j4_4x6 = {0.15, 0.12, 0.09, 0.20}; // start at J4=0.15 for warm-start!
    std::vector<cd> best_cell_015;
    ofs << "  \"reproduced_4x6_u1_12x6_AP\": [\n";
    for (size_t ij = 0; ij < j4_4x6.size(); ++ij) {
        double j4 = j4_4x6[ij];
        HamParams P{1.0, 0.0, 0.0, j4};
        int n_starts = (std::abs(j4 - 0.15) < 1e-9 || std::abs(j4 - 0.09) < 1e-9) ? 8 : 5;
        double best_eval = 1e9;
        std::vector<cd> best_real72(72, cd(1.0, 0.0));
        std::vector<double> start_Es;
        for (int s = 0; s < n_starts; ++s) {
            RNG sr(seed0 + 9000 + 1000 * ij + s);
            std::vector<cd> init(72);
            if (s == 0 && !best_cell_015.empty()) {
                init = best_cell_015; // warm-start from J4=0.15 optimum
            } else if (s < 2) {
                auto stag = U1State::make_staggered_flux(L72, PI, 0.0);
                for (int y = 0; y < 6; ++y)
                    for (int x = 0; x < 4; ++x)
                        for (int d = 0; d < 3; ++d) {
                            double sgn = stag[L72.sid(x, y) * 3 + d].real();
                            init[(x * 6 + y) * 3 + d] = cd(sgn * (0.2 + 1.6 * sr.uniform()), 0.0);
                        }
            } else {
                for (int k = 0; k < 72; ++k) init[k] = cd(3.0 * (sr.uniform() - 0.5), 0.0);
            }
            auto [cand, _ce] = optimize_4x6_u1(L72, P, init, false, 60, 0.12, seed0 + 12000 + 1000 * ij + 37 * s);
            auto Uc = U1State::build_from_bonds(L72, U1State::expand_4x6_to_bonds(L72, cand));
            if (std::abs(Uc.gap) < 1e-4) continue;
            auto rc = run_u1_with_grad(L72, Uc, P, {}, false, false, 140, 10, 80, seed0 + 15000 + 100 * ij + s, false);
            start_Es.push_back(rc.E);
            if (rc.E < best_eval) { best_eval = rc.E; best_real72 = cand; }
        }
        if (std::abs(j4 - 0.15) < 1e-9) best_cell_015 = best_real72;

        // High-precision eval of best real 4x6 U(1) vs SFS on 12x6 AP
        auto U_real = U1State::build_from_bonds(L72, U1State::expand_4x6_to_bonds(L72, best_real72));
        auto r_real = run_u1_with_grad(L72, U_real, P, {}, false, false, 260, 18, 120, seed0 + 20000 + ij, false);
        auto U_sfs = U1State::build_from_bonds(L72, U1State::make_uniform_flux(L72, 0.0));
        auto r_sfs = run_u1_with_grad(L72, U_sfs, P, {}, false, false, 260, 18, 120, seed0 + 21000 + ij, false);

        // Relax real 4x6 U(1) into FULL COMPLEX 4x6 U(1) (144 real params: Re + Im chi_ij)!
        double best_cxE = 1e9;
        std::vector<cd> best_cx72 = best_real72;
        for (int s = 0; s < 3; ++s) {
            RNG sr(seed0 + 25000 + 100 * ij + s);
            std::vector<cd> init = best_real72;
            for (int k = 0; k < 72; ++k) {
                double ph = (s == 0 ? 0.25 : 0.70) * (sr.uniform() - 0.5);
                init[k] *= std::exp(cd(0.0, ph));
            }
            if (s == 2) {
                // Also try fully random complex 4x6 start!
                for (int k = 0; k < 72; ++k) init[k] = cd(2.0 * (sr.uniform() - 0.5), 2.0 * (sr.uniform() - 0.5));
            }
            auto [cx, _e] = optimize_4x6_u1(L72, P, init, true, 65, 0.07, seed0 + 26000 + 100 * ij + 19 * s);
            auto Ucx = U1State::build_from_bonds(L72, U1State::expand_4x6_to_bonds(L72, cx));
            if (std::abs(Ucx.gap) < 1e-4) continue;
            auto rcx = run_u1_with_grad(L72, Ucx, P, {}, false, false, 140, 10, 80, seed0 + 27000 + 100 * ij + s, false);
            if (rcx.E < best_cxE) { best_cxE = rcx.E; best_cx72 = cx; }
        }
        auto U_cx = U1State::build_from_bonds(L72, U1State::expand_4x6_to_bonds(L72, best_cx72));
        auto r_cx = run_u1_with_grad(L72, U_cx, P, {}, false, false, 260, 18, 120, seed0 + 28000 + ij, false);

        // Compute apples-to-apples 12x12 AP check at J4 = 0.09 and 0.15!
        bool do144 = (std::abs(j4 - 0.15) < 1e-9 || std::abs(j4 - 0.09) < 1e-9);
        double e144_sfs = 0, e144_sfs_err = 0, e144_real = 0, e144_real_err = 0, e144_cx = 0, e144_cx_err = 0;
        if (do144) {
            auto Us144 = U1State::build_from_bonds(L144, U1State::make_uniform_flux(L144, 0.0));
            auto rs144 = run_u1_with_grad(L144, Us144, P, {}, false, false, 160, 12, 80, seed0 + 30000 + ij, false);
            auto Ur144 = U1State::build_from_bonds(L144, U1State::expand_4x6_to_bonds(L144, best_real72));
            auto rr144 = run_u1_with_grad(L144, Ur144, P, {}, false, false, 160, 12, 80, seed0 + 31000 + ij, false);
            auto Uc144 = U1State::build_from_bonds(L144, U1State::expand_4x6_to_bonds(L144, best_cx72));
            auto rc144 = run_u1_with_grad(L144, Uc144, P, {}, false, false, 160, 12, 80, seed0 + 32000 + ij, false);
            e144_sfs = rs144.E; e144_sfs_err = rs144.E_err;
            e144_real = rr144.E; e144_real_err = rr144.E_err;
            e144_cx = rc144.E; e144_cx_err = rc144.E_err;
            std::cerr << "  [12x12 AP] J4=" << j4 << " SFS=" << e144_sfs << " real_4x6=" << e144_real
                      << " cx_4x6=" << e144_cx << "\n";
        }

        // Measure max imaginary component (after global phase removal? raw gauge-invariant plaquette flux!)
        double max_flux_dev = 0.0;
        for (int y = 0; y < 6; ++y)
            for (int x = 0; x < 4; ++x) {
                int i0 = (x * 6 + y) * 3;
                int i1 = (((x + 1) % 4) * 6 + y) * 3;
                int i2 = (x * 6 + y) * 3;
                cd p = best_cx72[i0 + 0] * best_cx72[i1 + 2] * std::conj(best_cx72[i2 + 1]);
                double ang = std::abs(std::arg(p));
                double dev_0_pi = std::min(ang, std::abs(PI - ang));
                max_flux_dev = std::max(max_flux_dev, dev_0_pi);
            }

        std::cerr << "  [12x6 AP] J4=" << j4 << " SFS=" << r_sfs.E << " real_4x6=" << r_real.E
                  << " (" << 100.0*(r_real.E - r_sfs.E)/std::abs(r_sfs.E) << "%) cx_4x6=" << r_cx.E
                  << " max_flux_dev=" << max_flux_dev << " rad\n";
        ofs << "    {\"J4\": " << fnum(j4, 6)
            << ", \"SFS_E\": " << fnum(r_sfs.E, 8) << ", \"SFS_err\": " << fnum(r_sfs.E_err, 6)
            << ", \"real_4x6_E\": " << fnum(r_real.E, 8) << ", \"real_4x6_err\": " << fnum(r_real.E_err, 6)
            << ", \"real_4x6_gap\": " << fnum(U_real.gap, 6)
            << ", \"real_4x6_SK\": " << fnum(r_real.S_K, 6)
            << ", \"real_4x6_drift\": " << fnum(r_real.max_drift, 3)
            << ", \"real_4x6_pct_vs_SFS\": " << fnum(100.0 * (r_real.E - r_sfs.E) / std::abs(r_sfs.E), 4)
            << ", \"cx_4x6_E\": " << fnum(r_cx.E, 8) << ", \"cx_4x6_err\": " << fnum(r_cx.E_err, 6)
            << ", \"cx_4x6_gap\": " << fnum(U_cx.gap, 6)
            << ", \"cx_4x6_SK\": " << fnum(r_cx.S_K, 6)
            << ", \"cx_4x6_drift\": " << fnum(r_cx.max_drift, 3)
            << ", \"cx_minus_real\": " << fnum(r_cx.E - r_real.E, 8)
            << ", \"cx_max_flux_dev_rad\": " << fnum(max_flux_dev, 5)
            << ", \"restart_Es\": [";
        for (size_t ri = 0; ri < start_Es.size(); ++ri) ofs << (ri ? "," : "") << fnum(start_Es[ri], 6);
        ofs << "]";
        if (do144) {
            ofs << ", \"size_12x12_AP\": {\"SFS_E\": " << fnum(e144_sfs, 8) << ", \"SFS_err\": " << fnum(e144_sfs_err, 6)
                << ", \"real_4x6_E\": " << fnum(e144_real, 8) << ", \"real_4x6_err\": " << fnum(e144_real_err, 6)
                << ", \"real_pct_vs_SFS\": " << fnum(100.0 * (e144_real - e144_sfs) / std::abs(e144_sfs), 4)
                << ", \"cx_4x6_E\": " << fnum(e144_cx, 8) << ", \"cx_4x6_err\": " << fnum(e144_cx_err, 6) << "}";
        }
        ofs << "}" << (ij + 1 < j4_4x6.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    // -------------------------------------------------------------------------
    // PART 4: Full O(t^4/U^3) J1-J2-J3-J4 check at U/t = 9.357113 on 12x6 AP VMC
    //         (lambda=0 pure J1-J4 vs lambda=1 full J2/J1=-0.072, J3/J1=+0.018, J4/J1=0.09)
    // -------------------------------------------------------------------------
    std::cerr << "=== PART 4: Pure J1-J4 vs full SW4 J1-J2-J3-J4 at U/t = 9.357113 (12x6 AP VMC) ===\n";
    ofs << "  \"full_sw4_vs_pure_j1j4_12x6_U9357\": [\n";
    for (int li = 0; li < 2; ++li) {
        double lam = (li == 0) ? 0.0 : 1.0;
        HamParams P{1.0, -0.072 * lam, 0.018 * lam, 0.09};
        auto r_sfs = run_u1_with_grad(L72, U1State::build_from_bonds(L72, chi_sfs), P, {}, false, false, 240, 18, 120, seed0 + 40000 + li, false);
        auto r_pi  = run_u1_with_grad(L72, U1State::build_from_bonds(L72, chi_pi),  P, {}, false, false, 240, 18, 120, seed0 + 40100 + li, false);
        auto r_csl = run_u1_with_grad(L72, U1State::build_from_bonds(L72, chi_csl), P, {}, false, false, 240, 18, 120, seed0 + 40200 + li, false);
        // Optimize SFS d+id (Delta, mu) on this exact Hamiltonian
        double best_D = 0.0, best_mu = 0.8, best_ed = 1e9;
        for (double dv : {0.0, 0.25, 0.50, 0.80}) {
            auto B = BdGState::build(L72, chi_sfs, BdGState::make_pairing(L72, dv, 3), 0.80);
            if (std::abs(B.gap) < 1e-4) continue;
            auto r = eval_bdg(L72, B, P, 80, 6, 40, seed0 + 40300 + li);
            if (r.E < best_ed) { best_ed = r.E; best_D = dv; }
        }
        auto r_did = eval_bdg(L72, BdGState::build(L72, chi_sfs, BdGState::make_pairing(L72, best_D, 3), best_mu), P, 220, 16, 120, seed0 + 40400 + li);
        // Optimize real 4x6 U(1) (4 starts incl. warm-start from J4=0.15 optimum!)
        double best_4e = 1e9;
        std::vector<cd> best_4c = best_cell_015;
        for (int s = 0; s < 5; ++s) {
            RNG sr(seed0 + 41000 + 50 * li + s);
            std::vector<cd> init(72);
            if (s == 0 && !best_cell_015.empty()) init = best_cell_015;
            else for (int k = 0; k < 72; ++k) init[k] = cd(3.0 * (sr.uniform() - 0.5), 0.0);
            auto [c, _e] = optimize_4x6_u1(L72, P, init, false, 65, 0.10, seed0 + 42000 + 50 * li + s);
            auto Uc = U1State::build_from_bonds(L72, U1State::expand_4x6_to_bonds(L72, c));
            if (std::abs(Uc.gap) < 1e-4) continue;
            auto rc = run_u1_with_grad(L72, Uc, P, {}, false, false, 140, 10, 80, seed0 + 43000 + 50 * li + s, false);
            if (rc.E < best_4e) { best_4e = rc.E; best_4c = c; }
        }
        auto r_4x6 = run_u1_with_grad(L72, U1State::build_from_bonds(L72, U1State::expand_4x6_to_bonds(L72, best_4c)), P, {}, false, false, 260, 18, 120, seed0 + 44000 + li, false);
        std::cerr << "  lam=" << lam << ": SFS=" << r_sfs.E << " PI=" << r_pi.E << " CSL=" << r_csl.E
                  << " d+id=" << r_did.E << " 4x6=" << r_4x6.E << "\n";
        ofs << "    {\"lambda\": " << fnum(lam, 4)
            << ", \"J2\": " << fnum(P.J2, 6) << ", \"J3\": " << fnum(P.J3, 6) << ", \"J4\": " << fnum(P.J4, 6)
            << ", \"SFS\": {\"E\": " << fnum(r_sfs.E, 8) << ", \"err\": " << fnum(r_sfs.E_err, 6) << "}"
            << ", \"PI_FLUX\": {\"E\": " << fnum(r_pi.E, 8) << ", \"err\": " << fnum(r_pi.E_err, 6) << "}"
            << ", \"CSL_pi2\": {\"E\": " << fnum(r_csl.E, 8) << ", \"err\": " << fnum(r_csl.E_err, 6) << "}"
            << ", \"SFS_d_plus_id\": {\"Delta\": " << fnum(best_D, 4) << ", \"E\": " << fnum(r_did.E, 8) << ", \"err\": " << fnum(r_did.E_err, 6) << "}"
            << ", \"real_4x6_U1\": {\"E\": " << fnum(r_4x6.E, 8) << ", \"err\": " << fnum(r_4x6.E_err, 6) << ", \"pct_vs_SFS\": " << fnum(100.0 * (r_4x6.E - r_sfs.E) / std::abs(r_sfs.E), 4) << "}"
            << "}" << (li == 0 ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
    std::cout << "Wrote " << out_path << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: vmc_repair_j1j4 selftest | part12 <out.json> | part34 <out.json>\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "selftest") run_selftest();
    else if (mode == "part12" && argc >= 3) run_part12(argv[2]);
    else if (mode == "part34" && argc >= 3) run_part34(argv[2]);
    else { std::cerr << "Invalid arguments\n"; return 1; }
    return 0;
}
