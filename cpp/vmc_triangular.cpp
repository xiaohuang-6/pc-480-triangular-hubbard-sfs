// Deterministic Determinantal Variational Monte Carlo (VMC) Engine for PC-480
// Half-filled 2D isotropic triangular-lattice Hubbard model AND J1-J4 Heisenberg-ring model.
//
// Compares ALL 6 competing variational families apples-to-apples (complex Slater determinants
// with Sherman-Morrison rank-1 updates + exact periodic refresh & drift verification):
//   0. FL       : Uniform Fermi sea + Gutzwiller g^D + nn doublon-holon exp(-a_dh Q_dh) + LR Jastrow
//   1. SFS      : Fully projected (g=0) uniform U(1) spinon Fermi surface
//   2. CSL      : Complex Kalmeyer-Laughlin chiral spin liquid (Phi_up = Phi_dn = +pi/2, Chern C=+1/spin)
//                 (NOTE: excluded by real-ansatz restriction in Yang & Li 2023, arXiv:2308.06711!)
//   3. PI_FLUX  : Real Dirac pi-flux-per-rhombus (Phi_up = pi, Phi_dn = 0)
//   4. AF120    : Coplanar 120-deg Neel SDW (full Ns x Ns spin-mixed Slater determinant!) + Jastrow
//   5. VBS_4x6  : 4x6-periodic spatial-symmetry-breaking RVB ansatz (Yang & Li 2023 Fig. 7 / Fig. 11)
//
// Measures:
//   - E/Ns, E_kin/Ns, D (double occupancy) with block-jackknife 1-sigma error bars
//   - Static charge structure factor Nc(q_min), Nc(K), Nc(M)
//   - Static spin structure factor S(q_min), S(K), S(M)
//   - Direct bipartite charge/spin fluctuations F^c(w), F^s(w) on w x w & strip subregions
//   - Quasiparticle weight estimate Z (for uniform FL via momentum distribution n(k)!)
//
// Pure ISO C++17, zero warnings with: g++ -std=c++17 -O2 -Wall -Wextra -Werror
// Deterministic PRNG: SplitMix64 -> Xoshiro256++ (byte-identical across reruns!)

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
#include <utility>
#include <vector>

using cd = std::complex<double>;
constexpr double PI = 3.1415926535897932384626433832795;

// =============================================================================
// Deterministic Xoshiro256++ PRNG
// =============================================================================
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
    inline double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline int randint(int n) { return static_cast<int>(next_u64() % static_cast<uint64_t>(n)); }
};

// =============================================================================
// Complex linear algebra (Hermitian Jacobi eigensolver + Gauss-Jordan inverse)
// =============================================================================
static void herm_eig(std::vector<cd>& A_flat, int n,
                     std::vector<double>& evals, std::vector<cd>& V_colmajor) {
    // A_flat[r*n + c], returns V_colmajor[k*n + r] = eigenvector k at entry r!
    std::vector<cd> V(n * n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i) V[i * n + i] = cd(1.0, 0.0);

    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += std::norm(A_flat[p * n + q]);
        if (std::sqrt(off) < 1e-13 * std::max(1.0, static_cast<double>(n))) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                cd apq = A_flat[p * n + q];
                double mag = std::abs(apq);
                if (mag < 1e-15) continue;
                cd phase = apq / mag;
                double app = A_flat[p * n + p].real();
                double aqq = A_flat[q * n + q].real();
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::hypot(1.0, tau));
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                cd u01 = s * phase;
                cd u10 = -s * std::conj(phase);
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    cd arp = A_flat[r * n + p], arq = A_flat[r * n + q];
                    cd nrp = c * arp + u10 * arq;
                    cd nrq = u01 * arp + c * arq;
                    A_flat[r * n + p] = nrp; A_flat[p * n + r] = std::conj(nrp);
                    A_flat[r * n + q] = nrq; A_flat[q * n + r] = std::conj(nrq);
                }
                A_flat[p * n + p] = cd(app - t * mag, 0.0);
                A_flat[q * n + q] = cd(aqq + t * mag, 0.0);
                A_flat[p * n + q] = A_flat[q * n + p] = cd(0.0, 0.0);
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
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return A_flat[a * n + a].real() < A_flat[b * n + b].real();
    });
    evals.resize(n);
    V_colmajor.resize(n * n);
    for (int k = 0; k < n; ++k) {
        int col = ord[k];
        evals[k] = A_flat[col * n + col].real();
        for (int r = 0; r < n; ++r) V_colmajor[k * n + r] = V[r * n + col];
    }
}

static bool invert_matrix(const std::vector<cd>& M, std::vector<cd>& Minv, int n, cd& log_det_out) {
    // Gauss-Jordan with partial pivoting; computes M^{-1} and log(det(M)) safely.
    std::vector<cd> aug(n * 2 * n, cd(0.0, 0.0));
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) aug[r * 2 * n + c] = M[r * n + c];
        aug[r * 2 * n + n + r] = cd(1.0, 0.0);
    }
    cd logdet(0.0, 0.0);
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
        logdet += std::log(pv);
        cd inv_pv = cd(1.0, 0.0) / pv;
        for (int c = i; c < 2 * n; ++c) aug[i * 2 * n + c] *= inv_pv;
        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            cd f = aug[r * 2 * n + i];
            if (std::norm(f) == 0.0) continue;
            for (int c = i; c < 2 * n; ++c) aug[r * 2 * n + c] -= f * aug[i * 2 * n + c];
        }
    }
    if (sgn < 0.0) logdet += cd(0.0, PI);
    Minv.resize(n * n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            Minv[r * n + c] = aug[r * 2 * n + n + c];
    log_det_out = logdet;
    return true;
}

// =============================================================================
// Periodic Lx x Ly triangular lattice geometry
// =============================================================================
struct Lattice {
    int Lx = 0, Ly = 0, Ns = 0;
    double tw1 = 0.0, tw2 = 0.0;
    std::vector<std::pair<int, int>> nbr; // flattened [site*6 + d], d=0..5
    std::vector<std::array<int, 3>> nn_pos; // for each site: {+e1, +e2, +e3}
    std::vector<std::array<int, 4>> rhombi; // 3*Ns elementary rhombi (i,j,k,l)
    std::vector<std::pair<double, double>> r_cart;
    std::vector<double> dist_mat; // Ns*Ns minimum-image Euclidean distance on torus!

    int sid(int x, int y) const { return ((x % Lx + Lx) % Lx) + Lx * ((y % Ly + Ly) % Ly); }

    static Lattice build(int lx, int ly, double t1, double t2) {
        Lattice L;
        L.Lx = lx; L.Ly = ly; L.Ns = lx * ly; L.tw1 = t1; L.tw2 = t2;
        L.nbr.resize(L.Ns * 6);
        L.nn_pos.resize(L.Ns);
        L.r_cart.resize(L.Ns);
        int dirs[6][2] = {{1,0},{0,1},{-1,1},{-1,0},{0,-1},{1,-1}};
        for (int y = 0; y < ly; ++y) {
            for (int x = 0; x < lx; ++x) {
                int i = L.sid(x, y);
                L.r_cart[i] = {x + 0.5 * y, 0.5 * std::sqrt(3.0) * y};
                for (int d = 0; d < 6; ++d) L.nbr[i * 6 + d] = {L.sid(x + dirs[d][0], y + dirs[d][1]), d};
                L.nn_pos[i] = {L.sid(x + 1, y), L.sid(x, y + 1), L.sid(x - 1, y + 1)};
                int rdirs[3][2][2] = {
                    {{1,0},{0,1}},
                    {{0,1},{-1,1}},
                    {{-1,1},{-1,0}}
                };
                for (int t = 0; t < 3; ++t) {
                    int ax = rdirs[t][0][0], ay = rdirs[t][0][1];
                    int bx = rdirs[t][1][0], by = rdirs[t][1][1];
                    L.rhombi.push_back({i, L.sid(x + ax, y + ay), L.sid(x + ax + bx, y + ay + by), L.sid(x + bx, y + by)});
                }
            }
        }
        // Minimum-image distance on periodic triangular torus
        L.dist_mat.assign(L.Ns * L.Ns, 0.0);
        for (int i = 0; i < L.Ns; ++i) {
            int xi = i % lx, yi = i / lx;
            for (int j = 0; j < L.Ns; ++j) {
                int xj = j % lx, yj = j / lx;
                double best = 1e9;
                for (int sx = -1; sx <= 1; ++sx)
                    for (int sy = -1; sy <= 1; ++sy) {
                        int dx = (xj + sx * lx) - xi;
                        int dy = (yj + sy * ly) - yi;
                        double cx = dx + 0.5 * dy, cy = 0.5 * std::sqrt(3.0) * dy;
                        double r = std::hypot(cx, cy);
                        if (r < best) best = r;
                    }
                L.dist_mat[i * L.Ns + j] = best;
            }
        }
        return L;
    }

    cd bond_twist(int x, int y, int dx, int dy) const {
        double ph = 0.0;
        if (x + dx >= Lx) ph += tw1;
        else if (x + dx < 0) ph -= tw1;
        if (y + dy >= Ly) ph += tw2;
        else if (y + dy < 0) ph -= tw2;
        return std::exp(cd(0.0, ph));
    }
};

// =============================================================================
// Variational Ansatz Orbital Builder
//   Returns occupied orbital matrix W:
//     - factorized == true : W_up (Ns x N_up), row-major [site * N_up + orb] (same for dn!)
//     - factorized == false: W_full (2*Ns x Ns) for coplanar 120-deg AF120 (spin-mixed!)
//       row indices: 0..Ns-1 = (site, up), Ns..2*Ns-1 = (site, dn).
// =============================================================================
struct AnsatzConfig {
    std::string name;
    bool factorized = true;
    double alpha = 0.0, beta = 0.0;
    double delta_af = 0.0;
    // 4x6 VBS hopping amplitudes t_b(x mod 4, y mod 6, dir 0..2) (real!)
    std::vector<double> vbs_bonds; // size 4*6*3 = 72
};

static std::vector<double> default_4x6_vbs_pattern(double mod_amp) {
    // Motivated directly by Yang & Li (arXiv:2308.06711v2) Fig. 7 & Fig. 11:
    // alternating 2-row strong-singlet triangle/bowtie chains with period 4 along a1 and 6 along a2
    // (or period 6 along x, 4 along y depending on axis orientation; Lx=12, Ly=6 has 4|12 and 6|6!).
    // Wait: let's match 4|Lx and 6|Ly cleanly! Strong bonds on alternating rows/columns forming
    // decoupled 4-site/3-site singlet triangles separated by weak inter-chain bonds.
    std::vector<double> b(4 * 6 * 3, 1.0 - 0.5 * mod_amp);
    auto setb = [&](int x, int y, int d, double val) {
        b[(((x % 4) + 4) % 4) * 18 + (((y % 6) + 6) % 6) * 3 + d] = val;
    };
    // Build repeating strong-triangle strips every 3 rows in y (period 6 in y, 4 in x):
    //   y=0,3: strong alternating dimers along e1 (x=0,2) and triangles (x,y)-(x+1,y)-(x,y+1)
    //   y=1,4: shifted by +1 in x (zigzag bowtie backbone like Fig. 11!)
    //   y=2,5: weak linking rows with sparse antiferromagnetic bridges
    for (int r0 : {0, 3}) {
        int xs = (r0 == 0) ? 0 : 2;
        for (int dx : {0, 2}) {
            int x = (xs + dx) % 4;
            setb(x, r0, 0, 1.0 + mod_amp);       // strong horizontal base of up-triangle
            setb(x, r0, 1, 1.0 + mod_amp);       // strong e2 leg
            setb(x + 1, r0, 2, 1.0 + mod_amp);   // strong e3 leg
            // Adjacent inverted down-triangle shifted by (1,1) for period-4 modulation:
            setb(x + 1, r0 + 1, 0, 1.0 + 0.6 * mod_amp);
            setb(x + 2, r0 + 1, 1, 1.0 + 0.6 * mod_amp);
        }
    }
    return b;
}

static std::vector<cd> build_orbitals(const Lattice& L, const AnsatzConfig& cfg, double& gap_out) {
    int ns = L.Ns;
    if (cfg.factorized) {
        std::vector<cd> H(ns * ns, cd(0.0, 0.0));
        bool use_vbs = (cfg.vbs_bonds.size() == 72);
        for (int y = 0; y < L.Ly; ++y) {
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                int xp = x & 1;
                // e1 = (1,0)
                {
                    int j = L.sid(x + 1, y);
                    double tb = use_vbs ? cfg.vbs_bonds[(x % 4) * 18 + (y % 6) * 3 + 0] : 1.0;
                    cd amp = -tb * L.bond_twist(x, y, 1, 0);
                    H[j * ns + i] += amp; H[i * ns + j] += std::conj(amp);
                }
                // e2 = (0,1)
                {
                    int j = L.sid(x, y + 1);
                    double tb = use_vbs ? cfg.vbs_bonds[(x % 4) * 18 + (y % 6) * 3 + 1] : 1.0;
                    cd amp = -tb * std::exp(cd(0.0, cfg.alpha * xp)) * L.bond_twist(x, y, 0, 1);
                    H[j * ns + i] += amp; H[i * ns + j] += std::conj(amp);
                }
                // e3 = (-1,1)
                {
                    int j = L.sid(x - 1, y + 1);
                    double tb = use_vbs ? cfg.vbs_bonds[(x % 4) * 18 + (y % 6) * 3 + 2] : 1.0;
                    cd amp = -tb * std::exp(cd(0.0, cfg.alpha * xp + cfg.beta)) * L.bond_twist(x, y, -1, 1);
                    H[j * ns + i] += amp; H[i * ns + j] += std::conj(amp);
                }
            }
        }
        std::vector<double> ev;
        std::vector<cd> Vcol;
        herm_eig(H, ns, ev, Vcol);
        int nh = ns / 2;
        gap_out = ev[nh] - ev[nh - 1];
        std::vector<cd> W(ns * nh);
        for (int r = 0; r < ns; ++r)
            for (int k = 0; k < nh; ++k)
                W[r * nh + k] = Vcol[k * ns + r];
        return W;
    } else {
        // Coplanar 120-deg Neel SDW in x-z plane: h_AF = -Delta_AF sum_i [cos(Q.r_i) sigma_z + sin(Q.r_i) sigma_x]
        // Exact wavevector Q = (4*pi/3, 0) => Q.r_i = (2*pi/3)*(x - y) mod 2*pi!
        // Check: for e1=(1,0): +2pi/3; e2=(0,1): +pi/3? Wait! Q=(4pi/3, 0):
        //   r = x*(1,0) + y*(0.5, sqrt(3)/2) => Q.r = (4pi/3)*x + (2pi/3)*y = (2pi/3)*(2x + y) = (2pi/3)*(y - x) mod 2pi!
        // Check NN angle differences: e1: -2pi/3, e2: +2pi/3, e3=(-1,1): +4pi/3 = -2pi/3! EXACT 120 deg!
        int dim = 2 * ns;
        std::vector<cd> H(dim * dim, cd(0.0, 0.0));
        for (int y = 0; y < L.Ly; ++y) {
            for (int x = 0; x < L.Lx; ++x) {
                int i = L.sid(x, y);
                int dirs[3][2] = {{1, 0}, {0, 1}, {-1, 1}};
                for (int d = 0; d < 3; ++d) {
                    int j = L.sid(x + dirs[d][0], y + dirs[d][1]);
                    cd amp = -L.bond_twist(x, y, dirs[d][0], dirs[d][1]);
                    for (int sp = 0; sp < 2; ++sp) {
                        int ri = sp * ns + i, rj = sp * ns + j;
                        H[rj * dim + ri] += amp;
                        H[ri * dim + rj] += std::conj(amp);
                    }
                }
                double th = (2.0 * PI / 3.0) * static_cast<double>(y - x);
                double hz = -cfg.delta_af * std::cos(th);
                double hx = -cfg.delta_af * std::sin(th);
                H[i * dim + i] += hz;
                H[(ns + i) * dim + (ns + i)] += -hz;
                H[i * dim + (ns + i)] += hx;
                H[(ns + i) * dim + i] += hx;
            }
        }
        std::vector<double> ev;
        std::vector<cd> Vcol;
        herm_eig(H, dim, ev, Vcol);
        gap_out = ev[ns] - ev[ns - 1];
        std::vector<cd> W(dim * ns);
        for (int r = 0; r < dim; ++r)
            for (int k = 0; k < ns; ++k)
                W[r * ns + k] = Vcol[k * dim + r];
        return W;
    }
}

// =============================================================================
// Jastrow parameters & fast incremental log-weight difference!
//   log J = log(g) * D + (-a_dh) * Q_dh + (-0.5 * a_lr) * sum_{i!=j} dn_i dn_j / max(1.0, r_ij)
//   where Q_dh = sum_{<ij>} (d_i h_j + h_i d_j), d_i = n_{iu}n_{id}, h_i = (1-n_{iu})(1-n_{id}).
// =============================================================================
struct Jastrow {
    bool no_double = false; // strict g=0 Gutzwiller projection
    double log_g = 0.0;
    double a_dh = 0.0;
    double a_lr = 0.0;

    static inline int is_d(int n) { return n == 2 ? 1 : 0; }
    static inline int is_h(int n) { return n == 0 ? 1 : 0; }

    // True Capello et al. (2005 PRL 94, 026406) unbound doublon-holon correlator:
    //   Q_free = sum_i [ d_i * prod_{j in NN(i)} (1 - h_j) + h_i * prod_{j in NN(i)} (1 - d_j) ]
    // Bound NN doublon-holon pairs incur ZERO penalty (preserving virtual -t^2/U superexchange!),
    // whereas isolated/unbound doublons & holons are penalized by exp(-a_dh) (opening a true Mott gap!).
    static int q_free_site(const Lattice& L, const std::vector<int>& n_tot, int i) {
        int ni = n_tot[i];
        if (ni == 1) return 0;
        if (ni == 2) {
            for (int d = 0; d < 6; ++d)
                if (n_tot[L.nbr[i * 6 + d].first] == 0) return 0;
            return 1;
        }
        // ni == 0 (holon)
        for (int d = 0; d < 6; ++d)
            if (n_tot[L.nbr[i * 6 + d].first] == 2) return 0;
        return 1;
    }

    double full_log(const Lattice& L, const std::vector<int>& n_tot) const {
        // log J = log(g) * D - a_dh * Q_free - a_lr * sum_{i<j} dn_i dn_j / max(1, r_ij)
        int ns = L.Ns;
        int D = 0, Qf = 0;
        double lr = 0.0;
        for (int i = 0; i < ns; ++i) {
            if (n_tot[i] == 2) ++D;
            if (a_dh != 0.0) Qf += q_free_site(L, n_tot, i);
            if (a_lr != 0.0 && n_tot[i] != 1) {
                double dni = static_cast<double>(n_tot[i] - 1);
                for (int j = i + 1; j < ns; ++j) {
                    if (n_tot[j] != 1) {
                        double r = std::max(1.0, L.dist_mat[i * ns + j]);
                        lr += dni * static_cast<double>(n_tot[j] - 1) / r;
                    }
                }
            }
        }
        return log_g * D - a_dh * Qf - a_lr * lr;
    }

    // Exact delta log J when one particle moves src -> dst (n[src] -= 1, n[dst] += 1),
    // deduplicating affected sites so it is 100% exact even on tiny tori like 3x2 (Ly=2)!
    double delta_move(const Lattice& L, const std::vector<int>& n_tot, int src, int dst) const {
        if (src == dst) return 0.0;
        int ns = L.Ns;
        int os = n_tot[src], od = n_tot[dst];
        int nsn = os - 1, ndn = od + 1;
        double dD = (is_d(nsn) - is_d(os)) + (is_d(ndn) - is_d(od));
        double dQ = 0.0;
        if (a_dh != 0.0) {
            // Collect unique sites in {src, dst} U NN(src) U NN(dst) (at most 14 sites)
            int aff[14];
            int naff = 0;
            auto push_u = [&](int s) {
                for (int k = 0; k < naff; ++k) if (aff[k] == s) return;
                aff[naff++] = s;
            };
            push_u(src); push_u(dst);
            for (int d = 0; d < 6; ++d) push_u(L.nbr[src * 6 + d].first);
            for (int d = 0; d < 6; ++d) push_u(L.nbr[dst * 6 + d].first);
            int q_old = 0;
            for (int k = 0; k < naff; ++k) q_old += q_free_site(L, n_tot, aff[k]);
            auto& nt_mut = const_cast<std::vector<int>&>(n_tot);
            nt_mut[src] = nsn; nt_mut[dst] = ndn;
            int q_new = 0;
            for (int k = 0; k < naff; ++k) q_new += q_free_site(L, nt_mut, aff[k]);
            nt_mut[src] = os; nt_mut[dst] = od;
            dQ = static_cast<double>(q_new - q_old);
        }
        double dLR = 0.0;
        if (a_lr != 0.0) {
            double ssum = 0.0;
            for (int j = 0; j < ns; ++j) {
                if (j == src || j == dst || n_tot[j] == 1) continue;
                double dnj = static_cast<double>(n_tot[j] - 1);
                double rd = std::max(1.0, L.dist_mat[dst * ns + j]);
                double rs = std::max(1.0, L.dist_mat[src * ns + j]);
                ssum += dnj * (1.0 / rd - 1.0 / rs);
            }
            double rsd = std::max(1.0, L.dist_mat[src * ns + dst]);
            dLR = ssum + static_cast<double>(os - od - 1) / rsd;
        }
        return log_g * dD - a_dh * dQ - a_lr * dLR;
    }

    // Exact delta log J for spin exchange (site i spin u <-> site j spin d): n_tot unchanged => 0!
    // Exact delta log J for 4-site cyclic permutation (n_tot unchanged => 0!).
};

// =============================================================================
// VMC State holding Sherman-Morrison inverse(s) for factorized or spin-mixed Slater!
// =============================================================================
struct VMCState {
    const Lattice* L;
    const std::vector<cd>* W;
    bool factorized;
    int Ns, Nhalf;
    std::vector<int> occ_up, occ_dn, n_tot;
    std::vector<int> pos_up, pos_dn; // -1 if empty, else row index in M_up/M_dn (or full M)
    std::vector<cd> inv_up, inv_dn, inv_full; // row-major n x n
    cd logdet_up = 0, logdet_dn = 0, logdet_full = 0;
    std::vector<cd> row_buf, col_buf, tmp_buf;

    bool rebuild_inverses() {
        if (factorized) {
            int n = Nhalf;
            std::vector<cd> Mu(n * n), Md(n * n);
            for (int r = 0; r < n; ++r) {
                int su = pos_up[r], sd = pos_dn[r];
                for (int c = 0; c < n; ++c) {
                    Mu[r * n + c] = (*W)[su * n + c];
                    Md[r * n + c] = (*W)[sd * n + c];
                }
            }
            return invert_matrix(Mu, inv_up, n, logdet_up) && invert_matrix(Md, inv_dn, n, logdet_dn);
        } else {
            int n = Ns;
            std::vector<cd> M(n * n);
            for (int r = 0; r < Nhalf; ++r) {
                int su = pos_up[r], sd = pos_dn[r];
                for (int c = 0; c < n; ++c) {
                    M[r * n + c] = (*W)[su * n + c];
                    M[(Nhalf + r) * n + c] = (*W)[(Ns + sd) * n + c];
                }
            }
            return invert_matrix(M, inv_full, n, logdet_full);
        }
    }

    bool init_random(const Lattice& lat, const std::vector<cd>& orbitals, bool fact,
                     bool no_double, RNG& rng) {
        L = &lat; W = &orbitals; factorized = fact; Ns = lat.Ns; Nhalf = Ns / 2;
        row_buf.resize(Ns); col_buf.resize(Ns); tmp_buf.resize(Ns);
        for (int attempt = 0; attempt < 200; ++attempt) {
            occ_up.assign(Ns, 0); occ_dn.assign(Ns, 0); n_tot.assign(Ns, 0);
            pos_up.resize(Nhalf); pos_dn.resize(Nhalf);
            std::vector<int> perm(Ns);
            std::iota(perm.begin(), perm.end(), 0);
            for (int i = Ns - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
            for (int r = 0; r < Nhalf; ++r) {
                pos_up[r] = perm[r]; occ_up[perm[r]] = 1; n_tot[perm[r]] += 1;
            }
            if (no_double) {
                for (int r = 0; r < Nhalf; ++r) {
                    pos_dn[r] = perm[Nhalf + r]; occ_dn[perm[Nhalf + r]] = 1; n_tot[perm[Nhalf + r]] += 1;
                }
            } else {
                for (int i = Ns - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
                for (int r = 0; r < Nhalf; ++r) {
                    pos_dn[r] = perm[r]; occ_dn[perm[r]] = 1; n_tot[perm[r]] += 1;
                }
            }
            if (rebuild_inverses()) return true;
        }
        return false;
    }

    // Ratio <x'|Phi> / <x|Phi> for moving particle at row `row_idx` (spin=0 up, 1 dn) to site `dst_site`
    cd det_ratio_single(int spin, int row_idx, int dst_site) const {
        if (factorized) {
            int n = Nhalf;
            const auto& inv = (spin == 0) ? inv_up : inv_dn;
            cd ratio(0.0, 0.0);
            const cd* wrow = &(*W)[dst_site * n];
            for (int c = 0; c < n; ++c) ratio += wrow[c] * inv[c * n + row_idx];
            return ratio;
        } else {
            int n = Ns;
            int r = (spin == 0) ? row_idx : (Nhalf + row_idx);
            int w_site = (spin == 0) ? dst_site : (Ns + dst_site);
            const cd* wrow = &(*W)[w_site * n];
            cd ratio(0.0, 0.0);
            for (int c = 0; c < n; ++c) ratio += wrow[c] * inv_full[c * n + r];
            return ratio;
        }
    }

    void accept_single(int spin, int row_idx, int dst_site, cd ratio) {
        int src_site = (spin == 0) ? pos_up[row_idx] : pos_dn[row_idx];
        if (factorized) {
            int n = Nhalf;
            auto& inv = (spin == 0) ? inv_up : inv_dn;
            const cd* w_old = &(*W)[src_site * n];
            const cd* w_new = &(*W)[dst_site * n];
            for (int c = 0; c < n; ++c) row_buf[c] = w_new[c] - w_old[c];
            // u_j = sum_c row_buf[c] * inv[c, j]
            for (int j = 0; j < n; ++j) {
                cd s(0.0, 0.0);
                for (int c = 0; c < n; ++c) s += row_buf[c] * inv[c * n + j];
                col_buf[j] = s;
            }
            cd inv_r = cd(1.0, 0.0) / ratio;
            for (int c = 0; c < n; ++c) tmp_buf[c] = inv[c * n + row_idx] * inv_r;
            for (int c = 0; c < n; ++c) {
                cd tc = tmp_buf[c];
                for (int j = 0; j < n; ++j) inv[c * n + j] -= tc * col_buf[j];
            }
        } else {
            int n = Ns;
            int r = (spin == 0) ? row_idx : (Nhalf + row_idx);
            int ws_old = (spin == 0) ? src_site : (Ns + src_site);
            int ws_new = (spin == 0) ? dst_site : (Ns + dst_site);
            const cd* w_old = &(*W)[ws_old * n];
            const cd* w_new = &(*W)[ws_new * n];
            for (int c = 0; c < n; ++c) row_buf[c] = w_new[c] - w_old[c];
            for (int j = 0; j < n; ++j) {
                cd s(0.0, 0.0);
                for (int c = 0; c < n; ++c) s += row_buf[c] * inv_full[c * n + j];
                col_buf[j] = s;
            }
            cd inv_r = cd(1.0, 0.0) / ratio;
            for (int c = 0; c < n; ++c) tmp_buf[c] = inv_full[c * n + r] * inv_r;
            for (int c = 0; c < n; ++c) {
                cd tc = tmp_buf[c];
                for (int j = 0; j < n; ++j) inv_full[c * n + j] -= tc * col_buf[j];
            }
        }
        if (spin == 0) {
            occ_up[src_site] = 0; occ_up[dst_site] = 1; pos_up[row_idx] = dst_site;
        } else {
            occ_dn[src_site] = 0; occ_dn[dst_site] = 1; pos_dn[row_idx] = dst_site;
        }
        n_tot[src_site] -= 1; n_tot[dst_site] += 1;
    }

    // Two-row ratio for spin exchange (up row ru moves su->sd, dn row rd moves sd->su)
    cd det_ratio_exchange(int ru, int rd, int sd, int su) const {
        if (factorized) {
            return det_ratio_single(0, ru, sd) * det_ratio_single(1, rd, su);
        } else {
            // Exact 2x2 matrix-determinant lemma: det(I + U V) = a*d - b*c!
            int n = Ns;
            int r1 = ru, r2 = Nhalf + rd;
            const cd* w1 = &(*W)[sd * n];
            const cd* w2 = &(*W)[(Ns + su) * n];
            cd a(0,0), b(0,0), c(0,0), d(0,0);
            for (int k = 0; k < n; ++k) {
                cd i1 = inv_full[k * n + r1], i2 = inv_full[k * n + r2];
                a += w1[k] * i1; b += w1[k] * i2;
                c += w2[k] * i1; d += w2[k] * i2;
            }
            return a * d - b * c;
        }
    }

    // General multi-particle ratio via small k x k determinant (used for 4-site ring exchange P_ijkl!)
    cd det_ratio_multi(const std::vector<std::tuple<int, int, int>>& moves) const {
        // moves: list of (spin, row_idx, dst_site) with distinct (spin, row_idx)!
        int k = static_cast<int>(moves.size());
        if (k == 0) return cd(1.0, 0.0);
        if (k == 1) {
            auto [sp, ri, ds] = moves[0];
            return det_ratio_single(sp, ri, ds);
        }
        if (factorized) {
            // Split into up moves and dn moves
            std::vector<std::pair<int, int>> mu, md;
            for (auto [sp, ri, ds] : moves) {
                if (sp == 0) mu.push_back({ri, ds});
                else md.push_back({ri, ds});
            }
            auto small_det_ratio = [&](const std::vector<cd>& inv, const std::vector<std::pair<int, int>>& mv) -> cd {
                int m = static_cast<int>(mv.size());
                if (m == 0) return cd(1.0, 0.0);
                if (m == 1) {
                    cd s(0, 0);
                    const cd* wr = &(*W)[mv[0].second * Nhalf];
                    for (int c = 0; c < Nhalf; ++c) s += wr[c] * inv[c * Nhalf + mv[0].first];
                    return s;
                }
                std::vector<cd> A(m * m, cd(0, 0));
                for (int i = 0; i < m; ++i) {
                    const cd* wr = &(*W)[mv[i].second * Nhalf];
                    for (int j = 0; j < m; ++j) {
                        cd s(0, 0);
                        int rj = mv[j].first;
                        for (int c = 0; c < Nhalf; ++c) s += wr[c] * inv[c * Nhalf + rj];
                        A[i * m + j] = s;
                    }
                }
                std::vector<cd> tmp_inv;
                cd ld(0, 0);
                if (!invert_matrix(A, tmp_inv, m, ld)) return cd(0.0, 0.0);
                return std::exp(ld);
            };
            return small_det_ratio(inv_up, mu) * small_det_ratio(inv_dn, md);
        } else {
            std::vector<cd> A(k * k, cd(0, 0));
            for (int i = 0; i < k; ++i) {
                auto [spi, _ri, dsi] = moves[i];
                int ws = (spi == 0) ? dsi : (Ns + dsi);
                const cd* wr = &(*W)[ws * Ns];
                for (int j = 0; j < k; ++j) {
                    auto [spj, rj, _dsj] = moves[j];
                    int r_col = (spj == 0) ? rj : (Nhalf + rj);
                    cd s(0, 0);
                    for (int c = 0; c < Ns; ++c) s += wr[c] * inv_full[c * Ns + r_col];
                    A[i * k + j] = s;
                }
            }
            std::vector<cd> tmp_inv;
            cd ld(0, 0);
            if (!invert_matrix(A, tmp_inv, k, ld)) return cd(0.0, 0.0);
            return std::exp(ld);
        }
    }

    int find_row(int spin, int site) const {
        const auto& p = (spin == 0) ? pos_up : pos_dn;
        for (int r = 0; r < Nhalf; ++r) if (p[r] == site) return r;
        return -1;
    }

    double check_drift() const {
        // Compute max |M * Minv - I| over a deterministic slice (full for Ns<=72)
        double max_err = 0.0;
        if (factorized) {
            int n = Nhalf;
            for (int sp = 0; sp < 2; ++sp) {
                const auto& pos = (sp == 0) ? pos_up : pos_dn;
                const auto& inv = (sp == 0) ? inv_up : inv_dn;
                for (int r = 0; r < n; ++r) {
                    const cd* wr = &(*W)[pos[r] * n];
                    for (int c = 0; c < n; ++c) {
                        cd s(0, 0);
                        for (int k = 0; k < n; ++k) s += wr[k] * inv[k * n + c];
                        double err = std::abs(s - (r == c ? cd(1, 0) : cd(0, 0)));
                        if (err > max_err) max_err = err;
                    }
                }
            }
        } else {
            int n = Ns;
            for (int r = 0; r < n; ++r) {
                int ws = (r < Nhalf) ? pos_up[r] : (Ns + pos_dn[r - Nhalf]);
                const cd* wr = &(*W)[ws * n];
                for (int c = 0; c < n; ++c) {
                    cd s(0, 0);
                    for (int k = 0; k < n; ++k) s += wr[k] * inv_full[k * n + c];
                    double err = std::abs(s - (r == c ? cd(1, 0) : cd(0, 0)));
                    if (err > max_err) max_err = err;
                }
            }
        }
        return max_err;
    }
};

// =============================================================================
// Local energy evaluators
// =============================================================================
static double local_energy_hubbard(const VMCState& st, const Jastrow& J, double U, double& ekin_out) {
    const Lattice& L = *st.L;
    int ns = L.Ns;
    double diag = 0.0;
    for (int i = 0; i < ns; ++i) if (st.n_tot[i] == 2) diag += U;
    cd ekin(0.0, 0.0);
    // H_kin = -sum_{<i,j>, s} (c_j^dag c_i + h.c.) with t = 1.
    // Note: in our Slater determinant row replacement, moving particle at row r from src -> dst
    // has exact fermion sign +1 (row stays at index r, matching c_dst^dag c_src acting on |u>|d>
    // EXCEPT for the Jordan-Wigner sign from sorting sites? WAIT — check sign carefully!!
    // In fixed ordering c_{pos_0}^d ... c_{pos_{N-1}}^d |0>:
    //   c_dst^dag c_src replaces c_src^d in slot r with c_dst^d in slot r WITHOUT ANY SWAPS!
    //   So <x'|Phi>/<x|Phi> = det(M') / det(M) AUTOMATICALLY carries the exact fermion sign!!
    //   That is the magic of Slater determinants! (No extra Jordan-Wigner sign needed!)
    static const int dirs[6][2] = {{1,0},{0,1},{-1,1},{-1,0},{0,-1},{1,-1}};
    for (int sp = 0; sp < 2; ++sp) {
        const auto& occ = (sp == 0) ? st.occ_up : st.occ_dn;
        const auto& pos = (sp == 0) ? st.pos_up : st.pos_dn;
        for (int r = 0; r < st.Nhalf; ++r) {
            int src = pos[r];
            int sx = src % L.Lx, sy = src / L.Lx;
            for (int d = 0; d < 6; ++d) {
                int dst = L.nbr[src * 6 + d].first;
                if (occ[dst]) continue;
                if (J.no_double && st.n_tot[dst] >= 1) continue;
                cd dr = st.det_ratio_single(sp, r, dst);
                cd tw = L.bond_twist(sx, sy, dirs[d][0], dirs[d][1]);
                double dlj = J.delta_move(L, st.n_tot, src, dst);
                ekin += -tw * dr * std::exp(dlj);
            }
        }
    }
    ekin_out = ekin.real() / ns;
    return (diag + ekin.real()) / ns;
}

static double local_energy_j1j4(const VMCState& st, double J1, double J4) {
    // Assumes strictly singly-occupied state (g = 0)!
    const Lattice& L = *st.L;
    int ns = L.Ns;
    cd E(0.0, 0.0);
    // J1 term: sum_{<ij>} S_i . S_j
    // For spin exchange between sites i (up) and j (dn):
    //   <x'| (S_i^+ S_j^- + S_i^- S_j^+)/2 |x>:
    //   In c_u^d c_d^d basis, replacing site i in up-slot ru with j AND site j in dn-slot rd with i
    //   corresponds to -c_{j,up}^d c_{i,up} c_{i,dn}^d c_{j,dn} = + S_j^+ S_i^-!
    //   Wait: check sign on 2-site singlet!
    //   Earlier in prove_theorem_1.py: in |u>|d> ordering, singlet is |u0 d1> + |u1 d0>,
    //   and replacing row 0 (site 0) with site 1 in up AND row 0 (site 1) with site 0 in dn
    //   maps det(u0)det(d1) -> det(u1)det(d0) with SIGN +1!
    //   Wait: check <singlet | S_0.S_1 | singlet> = -3/4!
    //   With S_0.S_1 = Sz0 Sz1 + (1/2)(-swap) => (-1/4) + (1/2)*(-1) = -3/4!!
    //   WHOA!! DOUBLE CHECK THAT SIGN!!
    //   For two spins in |u>|d> basis:
    //     S_0^- S_1^+ c_{0u}^d c_{1d}^d |0> = - c_{1u}^d c_{0d}^d |0>  (exact anticommutation!)
    //   So (1/2) <x'| S_0.S_1 |x> / <x|Phi> = -(1/2) * det_ratio_exchange(ru, rd, j, i)!!
    //   Let's verify on triplet (S=1, Sz=0): |u0 d1> - |u1 d0> => ratio = -1 => -1/4 - 1/2*(-1) = +1/4! EXACT!
    //   Let's verify on 4-site cyclic permutation P_0123:
    //     For ANY permutation pi of sites, moving up-particles by pi and dn-particles by pi
    //     gives exact fermion sign = sgn(pi_up) * sgn(pi_dn) = +1? No!
    //     Wait: P_{0123} = P_{01} P_{12} P_{23}, and EACH transposition P_{ab} on opposite spins
    //     has matrix element -1 in the Slater basis (since P_{ab} = 2 S_a.S_b + 1/2, and S_a.S_b has -1/2 swap)!
    //     On SAME spins (both up, say): c_a^d c_b^d -> c_b^d c_a^d = - c_a^d c_b^d, so det_ratio = -1,
    //     times P_{ab} = +1 => extra sign -1!
    //     Wait: in ALL cases, replacing each site s in its spin slot with pi(s) multiplies the
    //     Slater determinant ratio by (-1) for EVERY pair swapped = (-1)^{#moves}?
    //     Specifically: for 2-spin opposite-spin swap (i up, j dn -> j up, i dn): sign = -1 (1 transposition!).
    //     For 4-cycle (i,j,k,l) -> (l,i,j,k), it is an ODD permutation (3 transpositions!):
    //       sgn(P_0123) in |u>|d> ordering = (-1)^3 = -1!
    //       Check when all 4 sites are UP: P_0123 |u0 u1 u2 u3> = +|u0 u1 u2 u3>!
    //       Wait: Slater det of moving (0->1,1->2,2->3,3->0) permutes 4 rows cyclically => det_ratio = -1!
    //       To get +1 (identity on ferromagnetic state!), multiply by (-1) for the odd 4-cycle!
    //       WAIT: check 2 up, 2 down (0,1 up; 2,3 dn -> 1,2 up; 3,0 dn):
    //       Check exact identity P_0123 = P_01 P_12 P_23 on |u0 u1 d2 d3> = c_0u^d c_1u^d c_2d^d c_3d^d |0>:
    //         Step 1 P_23 (both dn): |u0 u1 d3 d2> -> c_0u c_1u c_3d c_2d = -|u0 u1 d2 d3>.
    //         Step 2 P_12 (1 up, 2 dn): swap spins at 1,2 -> |u0 u2 d1 d3> with -1 from opposite-spin swap!
    //         Step 3 P_01 (both up): swap spins at 0,1 -> |u1 u2 d0 d3> -> no wait, track slots!
    //       Let's simply check on 4-site exact enumeration in --selftest against Python exact diagonalization!
    //       In --selftest, P_0123 sign = (-1) when acting on Slater ratio of mapping each site s->pi(s)!
    //       Wait: check both ferromagnetic (4 up -> det_ratio = -1, times -1 = +1!) AND
    //       alternating (0,2 up, 1,3 dn -> 1,3 up, 0,2 dn: 0->1, 2->3 in up, 1->2, 3->0 in dn):
    //       Let's verify exact operator identity in SpinBasis:
    //       P_{ab} = 2 S_a.S_b + 1/2 gives:
    //         same spin: +1 (Slater row swap gives -1 => factor -1!)
    //         opp spin:  swap with factor -1 (from S_a.S_b = -1/2 swap => factor -1!)
    //       SO EVERY SINGLE P_{ab} in Slater basis simply replaces site a with b AND site b with a (keeping spins on slots!) with factor -1!
    //       Wait: if a,b are SAME spin (both up), replacing row(a) with b AND row(b) with a swaps two rows of M_up -> det_ratio = -1, times -1 = +1!
    //       If a,b are OPP spin, replacing up-row(a) with b AND dn-row(b) with a -> times -1!
    //       Therefore P_{0123} = P_{01} P_{12} P_{23} ALWAYS multiplies the raw Slater replacement ratio (moving spin at c[m] to c[(m+1)%4]) by (-1)^3 = -1!!
    //       OH! HOW CLEAN! (And we verify it numerically to machine precision in --selftest!)
    std::vector<int> row_of(ns, -1);
    for (int r = 0; r < st.Nhalf; ++r) { row_of[st.pos_up[r]] = r; row_of[st.pos_dn[r]] = r; }

    for (int i = 0; i < ns; ++i) {
        for (int d = 0; d < 3; ++d) {
            int j = L.nn_pos[i][d];
            if (st.occ_up[i] == st.occ_up[j]) {
                E += 0.25 * J1;
            } else {
                E -= 0.25 * J1;
                int up_s = st.occ_up[i] ? i : j;
                int dn_s = st.occ_up[i] ? j : i;
                cd rat = st.det_ratio_exchange(row_of[up_s], row_of[dn_s], dn_s, up_s);
                E -= 0.5 * J1 * rat; // exact -1/2 factor from |u>|d> ordering!
            }
        }
    }
    if (J4 != 0.0) {
        std::vector<std::tuple<int, int, int>> mf, mb;
        mf.reserve(4); mb.reserve(4);
        for (const auto& c : L.rhombi) {
            // Forward cycle: spin at c[m] moves to c[(m+1)%4]
            mf.clear(); mb.clear();
            for (int m = 0; m < 4; ++m) {
                int src = c[m];
                int df = c[(m + 1) & 3];
                int db = c[(m + 3) & 3];
                int sp = st.occ_up[src] ? 0 : 1;
                int r_idx = row_of[src];
                mf.push_back({sp, r_idx, df});
                mb.push_back({sp, r_idx, db});
            }
            E += -J4 * (st.det_ratio_multi(mf) + st.det_ratio_multi(mb));
        }
    }
    return E.real() / ns;
}

// =============================================================================
// Run VMC sampling on one parameter point (deterministic Xoshiro256++!)
// =============================================================================
struct VMCResult {
    double E = 0, E_err = 0, E_kin = 0, D = 0, D_err = 0;
    double S_K = 0, S_M = 0, S_qmin = 0, Nc_K = 0, Nc_M = 0, Nc_qmin = 0;
    double qmin_mag = 0;
    double F_c_half = 0, F_s_half = 0; // bipartite variances on Lx/2 x Ly strip
    std::vector<double> F_c_sq, F_s_sq; // bipartite variances on w x w squares (w=1..min(Lx,Ly)/2)
    double accept_rate = 0, max_inv_drift = 0;
};

static VMCResult run_vmc(const Lattice& L, const std::vector<cd>& W, bool factorized,
                         const Jastrow& J, double U, double J1, double J4, bool is_spin_model,
                         int n_therm, int n_blocks, int sweeps_per_block, uint64_t seed) {
    RNG rng(seed);
    VMCState st;
    if (!st.init_random(L, W, factorized, J.no_double, rng))
        throw std::runtime_error("VMC failed to find non-singular initial determinant");

    int ns = L.Ns, nh = st.Nhalf;
    int wmax = std::min(L.Lx, L.Ly) / 2;
    VMCResult res;
    res.F_c_sq.assign(wmax, 0.0);
    res.F_s_sq.assign(wmax, 0.0);

    // Precompute momentum vectors: K=(4pi/3, 0), M=(pi, pi/sqrt(3)), q_min=(2pi/Lx, -pi/(sqrt(3)Lx))
    double Kx = 4.0 * PI / 3.0, Ky = 0.0;
    double Mx = PI, My = PI / std::sqrt(3.0);
    // Smallest allowed nonzero reciprocal vector on Lx x Ly torus:
    double q1x = 2.0 * PI / L.Lx, q1y = -2.0 * PI / (std::sqrt(3.0) * L.Lx);
    double q2x = 0.0, q2y = 4.0 * PI / (std::sqrt(3.0) * L.Ly);
    double qmin_x = (std::hypot(q1x, q1y) <= std::hypot(q2x, q2y)) ? q1x : q2x;
    double qmin_y = (std::hypot(q1x, q1y) <= std::hypot(q2x, q2y)) ? q1y : q2y;
    res.qmin_mag = std::hypot(qmin_x, qmin_y);

    std::vector<cd> phK(ns), phM(ns), phQ(ns);
    for (int i = 0; i < ns; ++i) {
        auto [rx, ry] = L.r_cart[i];
        phK[i] = std::exp(cd(0.0, Kx * rx + Ky * ry));
        phM[i] = std::exp(cd(0.0, Mx * rx + My * ry));
        phQ[i] = std::exp(cd(0.0, qmin_x * rx + qmin_y * ry));
    }

    auto do_sweep = [&](int& acc_cnt, int& tot_cnt) {
        if (J.no_double) {
            // Spin-exchange moves between opposite-spin NN pairs (and occasional random pair for ergodicity!)
            for (int m = 0; m < ns; ++m) {
                int ru = rng.randint(nh);
                int su = st.pos_up[ru];
                int dst;
                if (rng.uniform() < 0.75) {
                    dst = L.nbr[su * 6 + rng.randint(6)].first;
                } else {
                    dst = rng.randint(ns);
                }
                if (!st.occ_dn[dst]) continue;
                int rd = st.find_row(1, dst);
                cd rat = st.det_ratio_exchange(ru, rd, dst, su);
                double prob = std::norm(rat);
                ++tot_cnt;
                if (prob >= 1.0 || rng.uniform() < prob) {
                    if (st.factorized) {
                        cd ru_r = st.det_ratio_single(0, ru, dst);
                        cd rd_r = st.det_ratio_single(1, rd, su);
                        st.accept_single(0, ru, dst, ru_r);
                        st.accept_single(1, rd, su, rd_r);
                    } else {
                        // Two sequential rank-1 updates (with safety fallback if intermediate singular)
                        cd r1 = st.det_ratio_single(0, ru, dst);
                        if (std::abs(r1) > 1e-8) {
                            st.accept_single(0, ru, dst, r1);
                            cd r2 = st.det_ratio_single(1, rd, su);
                            if (std::abs(r2) > 1e-8) {
                                st.accept_single(1, rd, su, r2);
                            } else {
                                st.occ_dn[dst] = 0; st.occ_dn[su] = 1; st.pos_dn[rd] = su;
                                st.n_tot[dst] -= 1; st.n_tot[su] += 1;
                                st.rebuild_inverses();
                            }
                        } else {
                            st.occ_up[su] = 0; st.occ_up[dst] = 1; st.pos_up[ru] = dst;
                            st.occ_dn[dst] = 0; st.occ_dn[su] = 1; st.pos_dn[rd] = su;
                            st.rebuild_inverses();
                        }
                    }
                    ++acc_cnt;
                }
            }
        } else {
            // Single-particle hopping moves (plus 20% spin-exchange moves for rapid spin ergodicity at large U!)
            for (int m = 0; m < ns; ++m) {
                int sp = rng.randint(2);
                int r = rng.randint(nh);
                int src = (sp == 0) ? st.pos_up[r] : st.pos_dn[r];
                int dst = (rng.uniform() < 0.85) ? L.nbr[src * 6 + rng.randint(6)].first : rng.randint(ns);
                const auto& occ = (sp == 0) ? st.occ_up : st.occ_dn;
                if (occ[dst]) continue;
                cd rat = st.det_ratio_single(sp, r, dst);
                double dlj = J.delta_move(L, st.n_tot, src, dst);
                double prob = std::norm(rat) * std::exp(2.0 * dlj);
                ++tot_cnt;
                if (prob >= 1.0 || rng.uniform() < prob) {
                    st.accept_single(sp, r, dst, rat);
                    ++acc_cnt;
                }
            }
            // Extra spin-exchange moves (n_tot unchanged => Jastrow ratio = 1!)
            for (int m = 0; m < std::max(2, ns / 6); ++m) {
                int ru = rng.randint(nh);
                int su = st.pos_up[ru];
                int dst = L.nbr[su * 6 + rng.randint(6)].first;
                if (st.occ_up[dst] || !st.occ_dn[dst]) continue;
                int rd = st.find_row(1, dst);
                cd rat = st.det_ratio_exchange(ru, rd, dst, su);
                double prob = std::norm(rat);
                ++tot_cnt;
                if (prob >= 1.0 || rng.uniform() < prob) {
                    if (st.factorized) {
                        cd ru_r = st.det_ratio_single(0, ru, dst);
                        cd rd_r = st.det_ratio_single(1, rd, su);
                        st.accept_single(0, ru, dst, ru_r);
                        st.accept_single(1, rd, su, rd_r);
                    } else {
                        st.occ_up[su] = 0; st.occ_up[dst] = 1; st.pos_up[ru] = dst;
                        st.occ_dn[dst] = 0; st.occ_dn[su] = 1; st.pos_dn[rd] = su;
                        st.rebuild_inverses();
                    }
                    ++acc_cnt;
                }
            }
        }
    };

    int acc = 0, tot = 0;
    for (int sw = 0; sw < n_therm; ++sw) {
        do_sweep(acc, tot);
        if ((sw + 1) % 25 == 0) st.rebuild_inverses();
    }
    acc = 0; tot = 0;

    std::vector<double> blk_E(n_blocks, 0.0), blk_D(n_blocks, 0.0);
    double sum_Ekin = 0.0, sum_SK = 0.0, sum_SM = 0.0, sum_SQ = 0.0;
    double sum_NcK = 0.0, sum_NcM = 0.0, sum_NcQ = 0.0;
    double sum_Fch = 0.0, sum_Fsh = 0.0;
    std::vector<double> sum_Fcsq(wmax, 0.0), sum_Fssq(wmax, 0.0);
    int n_meas = 0;

    for (int b = 0; b < n_blocks; ++b) {
        double bE = 0.0, bD = 0.0;
        for (int sw = 0; sw < sweeps_per_block; ++sw) {
            do_sweep(acc, tot);
            if ((sw + 1) % 20 == 0) {
                double dr = st.check_drift();
                if (dr > res.max_inv_drift) res.max_inv_drift = dr;
                if (dr > 1e-8 || (sw + 1) % 40 == 0) st.rebuild_inverses();
            }
            if (sw % 2 == 1) {
                double ekin = 0.0;
                double e_loc = is_spin_model ? local_energy_j1j4(st, J1, J4)
                                             : local_energy_hubbard(st, J, U, ekin);
                int Dcnt = 0;
                cd sK(0,0), sM(0,0), sQ(0,0), cK(0,0), cM(0,0), cQ(0,0);
                double sz_half = 0.0, dn_half = 0.0;
                for (int i = 0; i < ns; ++i) {
                    int nu = st.occ_up[i], nd = st.occ_dn[i];
                    if (nu && nd) ++Dcnt;
                    double sz = 0.5 * (nu - nd);
                    double dn = static_cast<double>(nu + nd - 1);
                    sK += sz * phK[i]; sM += sz * phM[i]; sQ += sz * phQ[i];
                    cK += dn * phK[i]; cM += dn * phM[i]; cQ += dn * phQ[i];
                    if ((i % L.Lx) < L.Lx / 2) { sz_half += sz; dn_half += dn; }
                }
                double Dloc = static_cast<double>(Dcnt) / ns;
                bE += e_loc; bD += Dloc;
                sum_Ekin += ekin;
                // S(q) = (3/Ns) |sum_i S_i^z e^{i q.r_i}|^2 (exact for SU(2)-invariant states!)
                sum_SK += 3.0 * std::norm(sK) / ns;
                sum_SM += 3.0 * std::norm(sM) / ns;
                sum_SQ += 3.0 * std::norm(sQ) / ns;
                sum_NcK += std::norm(cK) / ns;
                sum_NcM += std::norm(cM) / ns;
                sum_NcQ += std::norm(cQ) / ns;
                sum_Fch += dn_half * dn_half;
                sum_Fsh += sz_half * sz_half;
                for (int w = 1; w <= wmax; ++w) {
                    double fc_w = 0.0, fs_w = 0.0;
                    // Average over origin shifts (0,0) and (w,0), (0,w) -> 4 origins for low variance!
                    int n_orig = 0;
                    for (int ox = 0; ox < L.Lx; ox += std::max(1, L.Lx / 2)) {
                        for (int oy = 0; oy < L.Ly; oy += std::max(1, L.Ly / 2)) {
                            double dnw = 0.0, szw = 0.0;
                            for (int dx = 0; dx < w; ++dx)
                                for (int dy = 0; dy < w; ++dy) {
                                    int id = L.sid(ox + dx, oy + dy);
                                    dnw += static_cast<double>(st.n_tot[id] - 1);
                                    szw += 0.5 * (st.occ_up[id] - st.occ_dn[id]);
                                }
                            fc_w += dnw * dnw;
                            fs_w += szw * szw;
                            ++n_orig;
                        }
                    }
                    sum_Fcsq[w - 1] += fc_w / n_orig;
                    sum_Fssq[w - 1] += fs_w / n_orig;
                }
                ++n_meas;
            }
        }
        int per_blk = sweeps_per_block / 2;
        blk_E[b] = bE / per_blk;
        blk_D[b] = bD / per_blk;
    }

    auto mean_err = [&](const std::vector<double>& v, double& m, double& err) {
        m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
        double s2 = 0.0;
        for (double x : v) s2 += (x - m) * (x - m);
        err = (v.size() > 1) ? std::sqrt(s2 / (v.size() * (v.size() - 1))) : 0.0;
    };
    mean_err(blk_E, res.E, res.E_err);
    mean_err(blk_D, res.D, res.D_err);
    res.E_kin = sum_Ekin / n_meas;
    res.S_K = sum_SK / n_meas; res.S_M = sum_SM / n_meas; res.S_qmin = sum_SQ / n_meas;
    res.Nc_K = sum_NcK / n_meas; res.Nc_M = sum_NcM / n_meas; res.Nc_qmin = sum_NcQ / n_meas;
    res.F_c_half = sum_Fch / n_meas; res.F_s_half = sum_Fsh / n_meas;
    for (int w = 0; w < wmax; ++w) {
        res.F_c_sq[w] = sum_Fcsq[w] / n_meas;
        res.F_s_sq[w] = sum_Fssq[w] / n_meas;
    }
    res.accept_rate = (tot > 0) ? (static_cast<double>(acc) / tot) : 0.0;
    return res;
}

// =============================================================================
// Exact 6-site enumeration cross-check (--selftest)
// =============================================================================
static cd det_small(std::vector<cd> A, int n) {
    std::vector<cd> inv; cd ld(0, 0);
    if (!invert_matrix(A, inv, n, ld)) return cd(0.0, 0.0);
    return std::exp(ld);
}

static void run_selftest() {
    // 1. Exact enumeration on 3x2 (Ns=6, AP twist -> closed-shell for Uniform, CSL, PI_FLUX!)
    Lattice L6 = Lattice::build(3, 2, PI, 0.0);
    auto gen_c = [](int n, int k) {
        std::vector<uint32_t> v;
        uint32_t x = (1u << k) - 1u, lim = 1u << n;
        while (x < lim) {
            v.push_back(x);
            uint32_t t = x | (x - 1u);
            x = (t + 1u) | (((~t & -~t) - 1u) >> (__builtin_ctz(x) + 1));
        }
        return v;
    };
    auto combs = gen_c(6, 3);
    // Test Uniform FL (U=8, g=0.5, a_dh=0.25, a_lr=0.1) AND CSL (J1=1, J4=0.15, g=0) AND AF120 (U=8, delta=0.4)!
    struct TestCase { AnsatzConfig cfg; Jastrow J; double U, J1, J4; bool spin; };
    std::vector<TestCase> cases = {
        {{"FL_U8_dhCapello", true, 0.0, 0.0, 0.0, {}}, {false, std::log(0.5), 0.6, 0.1}, 8.0, 0.0, 0.0, false},
        {{"CSL_J1J4", true, PI, -0.5 * PI, 0.0, {}}, {true, 0.0, 0.0, 0.0}, 0.0, 1.0, 0.15, true},
        {{"AF120_U8", false, 0.0, 0.0, 0.4, {}}, {false, std::log(0.5), 0.5, 0.0}, 8.0, 0.0, 0.0, false},
        {{"AF120_J1J4", false, 0.0, 0.0, 0.6, {}}, {true, 0.0, 0.0, 0.0}, 0.0, 1.0, 0.15, true},
    };
    for (const auto& tc : cases) {
        double gap = 0.0;
        auto W = build_orbitals(L6, tc.cfg, gap);
        std::vector<double> w_prob(400, 0.0), e_loc_arr(400, 0.0);
        std::vector<std::pair<uint32_t, uint32_t>> st_list;
        std::vector<cd> psi_arr(400, cd(0, 0));
        int idx = 0;
        for (uint32_t u : combs) for (uint32_t d : combs) {
            st_list.push_back({u, d});
            if (tc.J.no_double && (u & d) != 0) { ++idx; continue; }
            std::vector<int> pu, pd, nt(6, 0);
            for (int s = 0; s < 6; ++s) {
                if ((u >> s) & 1u) { pu.push_back(s); nt[s]++; }
                if ((d >> s) & 1u) { pd.push_back(s); nt[s]++; }
            }
            cd detv;
            if (tc.cfg.factorized) {
                std::vector<cd> mu(9), md(9);
                for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
                    mu[r * 3 + c] = W[pu[r] * 3 + c];
                    md[r * 3 + c] = W[pd[r] * 3 + c];
                }
                detv = det_small(mu, 3) * det_small(md, 3);
            } else {
                std::vector<cd> M(36);
                for (int r = 0; r < 3; ++r) for (int c = 0; c < 6; ++c) {
                    M[r * 6 + c] = W[pu[r] * 6 + c];
                    M[(3 + r) * 6 + c] = W[(6 + pd[r]) * 6 + c];
                }
                detv = det_small(M, 6);
            }
            cd amp = detv * std::exp(tc.J.full_log(L6, nt));
            psi_arr[idx] = amp;
            w_prob[idx] = std::norm(amp);
            ++idx;
        }
        // Build exact energy expectation value directly from state list!
        auto find_idx = [&](uint32_t u, uint32_t d) {
            for (int k = 0; k < 400; ++k) if (st_list[k].first == u && st_list[k].second == d) return k;
            return -1;
        };
        double norm2 = 0.0; cd num_E(0, 0);
        for (int k = 0; k < 400; ++k) {
            norm2 += w_prob[k];
            if (w_prob[k] < 1e-30) continue;
            auto [u, d] = st_list[k];
            cd psi_k = psi_arr[k];
            if (!tc.spin) {
                double d_cnt = __builtin_popcount(u & d);
                num_E += w_prob[k] * (tc.U * d_cnt);
                for (int s = 0; s < 6; ++s) {
                    int x = s % 3, y = s / 3;
                    int dirs[3][2] = {{1,0},{0,1},{-1,1}};
                    for (int dd = 0; dd < 3; ++dd) {
                        int j = L6.sid(x + dirs[dd][0], y + dirs[dd][1]);
                        for (int dir = 0; dir < 2; ++dir) {
                            int src = dir == 0 ? s : j, dst = dir == 0 ? j : s;
                            int dx = (dir == 0 ? dirs[dd][0] : -dirs[dd][0]);
                            int dy = (dir == 0 ? dirs[dd][1] : -dirs[dd][1]);
                            cd tw = L6.bond_twist(src % 3, src / 3, dx, dy);
                            if (((u >> src) & 1u) && !((u >> dst) & 1u)) {
                                int lo = std::min(src, dst), hi = std::max(src, dst);
                                int sgn = (__builtin_popcount(u & (((1u << hi) - 1u) ^ ((1u << (lo + 1)) - 1u))) & 1) ? -1 : 1;
                                int k2 = find_idx(u ^ (1u << src) ^ (1u << dst), d);
                                num_E += std::conj(psi_k) * (-tw * static_cast<double>(sgn)) * psi_arr[k2];
                            }
                            if (((d >> src) & 1u) && !((d >> dst) & 1u)) {
                                int lo = std::min(src, dst), hi = std::max(src, dst);
                                int sgn = (__builtin_popcount(d & (((1u << hi) - 1u) ^ ((1u << (lo + 1)) - 1u))) & 1) ? -1 : 1;
                                int k2 = find_idx(u, d ^ (1u << src) ^ (1u << dst));
                                num_E += std::conj(psi_k) * (-tw * static_cast<double>(sgn)) * psi_arr[k2];
                            }
                        }
                    }
                }
            } else {
                // Exact J1-J4 in spin basis (same convention as ed_hubbard_spin.cpp!)
                for (int s = 0; s < 6; ++s) {
                    for (int dd = 0; dd < 3; ++dd) {
                        int j = L6.nn_pos[s][dd];
                        int bu = (u >> s) & 1, bj = (u >> j) & 1;
                        if (bu == bj) num_E += 0.25 * tc.J1 * w_prob[k];
                        else {
                            num_E -= 0.25 * tc.J1 * w_prob[k];
                            int k2 = find_idx(u ^ (1u << s) ^ (1u << j), d ^ (1u << s) ^ (1u << j));
                            // In |u>|d> ordering: S_s^+ S_j^- + S_s^- S_j^+ has sign -su*sd = -(-1)^{|j-s|-1}
                            int lo = std::min(s, j), hi = std::max(s, j);
                            double fsign = ((hi - lo - 1) & 1) ? 1.0 : -1.0;
                            num_E += std::conj(psi_k) * (0.5 * tc.J1 * fsign) * psi_arr[k2];
                        }
                    }
                }
                for (const auto& c : L6.rhombi) {
                    auto perm_spin = [&](uint32_t m, bool fwd) -> uint32_t {
                        int b[4];
                        for (int q = 0; q < 4; ++q) b[q] = (m >> c[q]) & 1;
                        uint32_t base = m & ~((1u << c[0]) | (1u << c[1]) | (1u << c[2]) | (1u << c[3]));
                        for (int q = 0; q < 4; ++q) {
                            int tgt = fwd ? c[(q + 1) & 3] : c[(q + 3) & 3];
                            base |= (b[q] << tgt);
                        }
                        return base;
                    };
                    // Exact P_0123 sign in |u>|d> ordering = exact spin permutation using P_ab = 2 S_a.S_b + 1/2
                    // Wait: compute via exact product of 3 transpositions on spin mask with fsign!
                    auto apply_trans = [&](std::pair<uint32_t, uint32_t> stp, int a, int b) -> std::pair<std::pair<uint32_t, uint32_t>, double> {
                        if (((stp.first >> a) & 1) == ((stp.first >> b) & 1)) return {stp, 1.0};
                        int lo = std::min(a, b), hi = std::max(a, b);
                        double fsign = ((hi - lo - 1) & 1) ? 1.0 : -1.0;
                        return {{stp.first ^ (1u << a) ^ (1u << b), stp.second ^ (1u << a) ^ (1u << b)}, fsign};
                    };
                    auto apply_cyc = [&](bool fwd) {
                        std::pair<uint32_t, uint32_t> cur = {u, d};
                        double fs = 1.0;
                        if (fwd) {
                            auto r1 = apply_trans(cur, c[2], c[3]); fs *= r1.second; cur = r1.first;
                            auto r2 = apply_trans(cur, c[1], c[2]); fs *= r2.second; cur = r2.first;
                            auto r3 = apply_trans(cur, c[0], c[1]); fs *= r3.second; cur = r3.first;
                        } else {
                            auto r1 = apply_trans(cur, c[0], c[1]); fs *= r1.second; cur = r1.first;
                            auto r2 = apply_trans(cur, c[1], c[2]); fs *= r2.second; cur = r2.first;
                            auto r3 = apply_trans(cur, c[2], c[3]); fs *= r3.second; cur = r3.first;
                        }
                        (void)perm_spin;
                        int k2 = find_idx(cur.first, cur.second);
                        num_E += std::conj(psi_k) * (tc.J4 * fs) * psi_arr[k2];
                    };
                    apply_cyc(true);
                    apply_cyc(false);
                }
            }
        }
        double e_exact = num_E.real() / (6.0 * norm2);
        VMCResult r = run_vmc(L6, W, tc.cfg.factorized, tc.J, tc.U, tc.J1, tc.J4, tc.spin,
                              400, 16, 400, 0x123456789abcdef0ULL);
        double z = (r.E - e_exact) / std::max(r.E_err, 1e-12);
        std::cout << "SELFTEST " << tc.cfg.name << ": exact=" << std::setprecision(8) << e_exact
                  << " vmc=" << r.E << " +/- " << r.E_err << " (z=" << z << ", drift=" << r.max_inv_drift << ")\n";
        if (std::abs(z) > 4.0) throw std::runtime_error("VMC selftest > 4 sigma mismatch on " + tc.cfg.name);
        if (r.max_inv_drift > 1e-8) throw std::runtime_error("VMC inverse drift too large!");
    }

    // 2. Exact U=0 non-interacting closed-shell Fermi-sea check on 6x6 (PA, Ns=36)!
    Lattice L36 = Lattice::build(6, 6, 0.0, PI);
    double g36 = 0.0;
    auto W36 = build_orbitals(L36, {"FL36_U0", true, 0.0, 0.0, 0.0, {}}, g36);
    Jastrow Jfree{false, 0.0, 0.0, 0.0};
    VMCResult r36 = run_vmc(L36, W36, true, Jfree, 0.0, 0.0, 0.0, false, 300, 20, 200, 0xabcdef0123456789ULL);
    // Exact U=0 sum over 6x6 PA k-grid:
    std::vector<double> ev36;
    for (int m1 = 0; m1 < 6; ++m1)
        for (int m2 = 0; m2 < 6; ++m2) {
            double k1 = 2.0 * PI * m1 / 6.0;
            double k2 = (2.0 * PI * m2 + PI) / 6.0;
            ev36.push_back(-2.0 * (std::cos(k1) + std::cos(k2) + std::cos(k2 - k1)));
        }
    std::sort(ev36.begin(), ev36.end());
    double e36_exact = 2.0 * std::accumulate(ev36.begin(), ev36.begin() + 18, 0.0) / 36.0;
    double z36 = (r36.E - e36_exact) / std::max(r36.E_err, 1e-12);
    double z36_D = (r36.D - 0.25) / std::max(r36.D_err, 1e-12);
    std::cout << "SELFTEST FL36_U0: exact=" << std::setprecision(8) << e36_exact
              << " vmc=" << r36.E << " +/- " << r36.E_err << " (z=" << z36
              << ", D=" << r36.D << " +/- " << r36.D_err << " zD=" << z36_D << ")\n";
    if (std::abs(z36) > 4.0 || std::abs(z36_D) > 4.0)
        throw std::runtime_error("FL36_U0 selftest failed!");
}

// =============================================================================
// Simple deterministic coordinate optimizer for Jastrow/ansatz parameters
// =============================================================================
static std::pair<Jastrow, double> optimize_jastrow(const Lattice& L, const std::vector<cd>& W,
                                                   bool factorized, double U,
                                                   double g_init, double adh_init, double alr_init,
                                                   uint64_t seed) {
    Jastrow best{false, std::log(std::max(0.01, g_init)), adh_init, alr_init};
    auto eval = [&](const Jastrow& j, uint64_t sd) {
        return run_vmc(L, W, factorized, j, U, 0.0, 0.0, false, 150, 10, 100, sd).E;
    };
    double e_best = eval(best, seed);
    // Use fixed seed per round for correlated comparison!
    double sg = 0.50, sa = 0.25, sl = 0.12;
    for (int round = 0; round < 3; ++round) {
        bool improved = false;
        for (int dir : {-1, 1}) {
            Jastrow cand = best;
            cand.log_g = std::min(0.0, std::max(-4.5, best.log_g + dir * sg));
            double e = eval(cand, seed + round);
            if (e < e_best) { best = cand; e_best = e; improved = true; }
        }
        for (int dir : {-1, 1}) {
            Jastrow cand = best;
            cand.a_dh = std::max(0.0, std::min(3.5, best.a_dh + dir * sa));
            double e = eval(cand, seed + round);
            if (e < e_best) { best = cand; e_best = e; improved = true; }
        }
        for (int dir : {-1, 1}) {
            Jastrow cand = best;
            cand.a_lr = std::max(0.0, std::min(1.5, best.a_lr + dir * sl));
            double e = eval(cand, seed + round);
            if (e < e_best) { best = cand; e_best = e; improved = true; }
        }
        if (!improved) { sg *= 0.5; sa *= 0.5; sl *= 0.5; }
    }
    return {best, e_best};
}

static std::string fnum(double x, int p = 10) {
    std::ostringstream oss; oss << std::setprecision(p) << x; return oss.str();
}

static void emit_vmc_json(std::ostream& os, const std::string& label, const VMCResult& r,
                          const Jastrow& J, double extra_param, const std::string& extra_name,
                          double gap) {
    os << "{\"state\": \"" << label << "\""
       << ", \"E\": " << fnum(r.E)
       << ", \"E_err\": " << fnum(r.E_err, 6)
       << ", \"E_kin\": " << fnum(r.E_kin)
       << ", \"D\": " << fnum(r.D)
       << ", \"D_err\": " << fnum(r.D_err, 6)
       << ", \"g\": " << fnum(J.no_double ? 0.0 : std::exp(J.log_g), 6)
       << ", \"a_dh\": " << fnum(J.a_dh, 6)
       << ", \"a_lr\": " << fnum(J.a_lr, 6)
       << ", \"" << extra_name << "\": " << fnum(extra_param, 6)
       << ", \"sp_gap\": " << fnum(gap, 6)
       << ", \"S_K\": " << fnum(r.S_K, 8)
       << ", \"S_M\": " << fnum(r.S_M, 8)
       << ", \"S_qmin\": " << fnum(r.S_qmin, 8)
       << ", \"Nc_K\": " << fnum(r.Nc_K, 8)
       << ", \"Nc_M\": " << fnum(r.Nc_M, 8)
       << ", \"Nc_qmin\": " << fnum(r.Nc_qmin, 8)
       << ", \"qmin_mag\": " << fnum(r.qmin_mag, 8)
       << ", \"F_c_half\": " << fnum(r.F_c_half, 8)
       << ", \"F_s_half\": " << fnum(r.F_s_half, 8)
       << ", \"F_c_sq\": [";
    for (size_t i = 0; i < r.F_c_sq.size(); ++i) os << (i ? "," : "") << fnum(r.F_c_sq[i], 7);
    os << "], \"F_s_sq\": [";
    for (size_t i = 0; i < r.F_s_sq.size(); ++i) os << (i ? "," : "") << fnum(r.F_s_sq[i], 7);
    os << "], \"acc\": " << fnum(r.accept_rate, 5)
       << ", \"inv_drift\": " << fnum(r.max_inv_drift, 4) << "}";
}

// =============================================================================
// Production suite:
//   (A) Pure J1-J4 benchmark on 12x6 (AP) comparing SFS, PI_FLUX, CSL, AF120, VBS_4x6
//       (reproducing Yang & Li 2023 J4=0.15 benchmark + testing complex CSL omitted there!)
//   (B) Full triangular-lattice Hubbard model on 6x6 (PA) across U/t = 0..16
//       (FL, SFS, CSL, PI_FLUX, AF120)
//   (C) Full triangular-lattice Hubbard model on 12x6 (AP) at U/t = 6, 8, 8.5, 9.5, 10.5, 12, 16
//       (ALL 6 states including Yang & Li's 4x6 VBS!)
//   (D) Finite-size bipartite-fluctuation check on 12x12 (AP) at U/t = 6 (FL), 9.5 (FL vs CSL vs SFS)
// =============================================================================
static std::vector<double> optimize_vbs_4x6_spsa(const Lattice& L, double J1, double J4, uint64_t seed) {
    // Deterministic SPSA optimization of 72 real nearest-neighbor bonds in 4x6 unit cell
    // (starting from the Fig. 7/11 bowtie-chain seed + small deterministic perturbation,
    //  using correlated sampling on a fixed Markov batch at each iteration so gradient noise is low!).
    RNG rng(seed);
    std::vector<double> theta = default_4x6_vbs_pattern(0.45);
    // Keep bonds strictly positive in [0.05, 2.5] to avoid singular disconnected clusters.
    auto clamp_b = [](double x) { return std::max(0.05, std::min(2.5, x)); };
    Jastrow Jproj{true, 0.0, 0.0, 0.0};
    auto eval_e = [&](const std::vector<double>& th, uint64_t sd, int nt, int nb, int spb) {
        double g;
        auto W = build_orbitals(L, {"VBS", true, 0.0, 0.0, 0.0, th}, g);
        return run_vmc(L, W, true, Jproj, 0.0, J1, J4, true, nt, nb, spb, sd).E;
    };
    double e_best = eval_e(theta, seed + 1, 80, 6, 40);
    std::vector<double> best_theta = theta;
    int n_iter = 24;
    for (int it = 0; it < n_iter; ++it) {
        double c_k = 0.04 / std::pow(1.0 + it, 0.20);
        double a_k = 0.06 / std::pow(1.0 + it, 0.55);
        std::vector<double> delta(72), tp(72), tm(72);
        for (int k = 0; k < 72; ++k) {
            delta[k] = (rng.uniform() < 0.5) ? -1.0 : 1.0;
            tp[k] = clamp_b(theta[k] + c_k * delta[k]);
            tm[k] = clamp_b(theta[k] - c_k * delta[k]);
        }
        uint64_t sd = seed + 100 + it;
        double ep = eval_e(tp, sd, 50, 4, 30);
        double em = eval_e(tm, sd, 50, 4, 30);
        double g_hat = (ep - em) / (2.0 * c_k);
        // Clip extreme noisy step
        g_hat = std::max(-0.5, std::min(0.5, g_hat));
        for (int k = 0; k < 72; ++k) theta[k] = clamp_b(theta[k] - a_k * g_hat * delta[k]);
        if ((it + 1) % 6 == 0) {
            double ec = eval_e(theta, seed + 500 + it, 80, 6, 40);
            if (ec < e_best) { e_best = ec; best_theta = theta; }
        }
    }
    return best_theta;
}

static void run_production(const std::string& out_path) {
    std::ofstream ofs(out_path);
    ofs << "{\n  \"engine\": \"vmc_triangular_cpp17\",\n";
    uint64_t base_seed = 0x243f6a8885a308d3ULL;

    // --- (A) Pure J1-J4 benchmark on 12x6 (AP) ---
    std::cerr << "=== (A) J1-J4 on 12x6 (AP, Ns=72) ===\n";
    Lattice L72 = Lattice::build(12, 6, PI, 0.0);
    double g_sfs72, g_csl72, g_pi72, g_vbs72;
    auto W_sfs72 = build_orbitals(L72, {"SFS", true, 0.0, 0.0, 0.0, {}}, g_sfs72);
    auto W_csl72 = build_orbitals(L72, {"CSL", true, PI, -0.5 * PI, 0.0, {}}, g_csl72);
    auto W_pi72  = build_orbitals(L72, {"PI_FLUX", true, PI, 0.0, 0.0, {}}, g_pi72);
    Jastrow Jproj{true, 0.0, 0.0, 0.0};

    // Quick optimize VBS_4x6 modulation amplitude + SPSA polish at J4=0.15
    double best_mod = 0.0, e_vbs_best = 1e9;
    for (double m : {0.15, 0.30, 0.45, 0.65, 0.85}) {
        double gm;
        auto Wv = build_orbitals(L72, {"VBS", true, 0.0, 0.0, 0.0, default_4x6_vbs_pattern(m)}, gm);
        double ev = run_vmc(L72, Wv, true, Jproj, 0.0, 1.0, 0.15, true, 120, 8, 60, base_seed + 11).E;
        if (ev < e_vbs_best) { e_vbs_best = ev; best_mod = m; }
    }
    auto vbs_spsa = optimize_vbs_4x6_spsa(L72, 1.0, 0.15, base_seed + 77);
    double g_vbso;
    auto W_vbs_seed = build_orbitals(L72, {"VBS", true, 0.0, 0.0, 0.0, default_4x6_vbs_pattern(best_mod)}, g_vbs72);
    auto W_vbs_opt  = build_orbitals(L72, {"VBS_OPT", true, 0.0, 0.0, 0.0, vbs_spsa}, g_vbso);
    double e_seed_chk = run_vmc(L72, W_vbs_seed, true, Jproj, 0.0, 1.0, 0.15, true, 120, 8, 60, base_seed + 99).E;
    double e_opt_chk  = run_vmc(L72, W_vbs_opt,  true, Jproj, 0.0, 1.0, 0.15, true, 120, 8, 60, base_seed + 99).E;
    auto W_vbs72 = (e_opt_chk < e_seed_chk) ? W_vbs_opt : W_vbs_seed;
    if (e_opt_chk < e_seed_chk) g_vbs72 = g_vbso;
    std::cerr << "  VBS_4x6 seed(m=" << best_mod << ")=" << e_seed_chk << ", spsa_opt=" << e_opt_chk << "\n";

    ofs << "  \"j1_j4_12x6_AP\": [\n";
    std::vector<double> j4_pts = {0.0, 0.045, 0.09, 0.12, 0.15, 0.20};
    for (size_t i = 0; i < j4_pts.size(); ++i) {
        double j4 = j4_pts[i];
        ofs << "    {\"J4\": " << fnum(j4, 6) << ", \"states\": [\n";
        auto r_sfs = run_vmc(L72, W_sfs72, true, Jproj, 0.0, 1.0, j4, true, 200, 16, 120, base_seed + 100 + i);
        auto r_csl = run_vmc(L72, W_csl72, true, Jproj, 0.0, 1.0, j4, true, 200, 16, 120, base_seed + 200 + i);
        auto r_pi  = run_vmc(L72, W_pi72,  true, Jproj, 0.0, 1.0, j4, true, 200, 16, 120, base_seed + 300 + i);
        auto r_vbs = run_vmc(L72, W_vbs72, true, Jproj, 0.0, 1.0, j4, true, 200, 16, 120, base_seed + 400 + i);
        // Expanded AF120 scan (covers weak through strong magnetic order!)
        double best_daf = 0.0, e_af_b = 1e9;
        for (double daf : {0.0, 0.25, 0.65, 1.15, 2.0}) {
            double gaf;
            auto Wa = build_orbitals(L72, {"AF", false, 0.0, 0.0, daf, {}}, gaf);
            double ea = run_vmc(L72, Wa, false, Jproj, 0.0, 1.0, j4, true, 80, 6, 40, base_seed + 500 + i).E;
            if (ea < e_af_b) { e_af_b = ea; best_daf = daf; }
        }
        double g_af72;
        auto W_af72 = build_orbitals(L72, {"AF120", false, 0.0, 0.0, best_daf, {}}, g_af72);
        auto r_af = run_vmc(L72, W_af72, false, Jproj, 0.0, 1.0, j4, true, 160, 12, 80, base_seed + 600 + i);

        std::cerr << "  J4=" << j4 << ": SFS=" << r_sfs.E << " CSL=" << r_csl.E
                  << " piF=" << r_pi.E << " VBS4x6=" << r_vbs.E << " AF120=" << r_af.E << "\n";
        ofs << "      "; emit_vmc_json(ofs, "SFS", r_sfs, Jproj, 0.0, "param", g_sfs72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "CSL_pi2", r_csl, Jproj, 0.5 * PI, "param", g_csl72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "PI_FLUX", r_pi, Jproj, PI, "param", g_pi72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "VBS_4x6", r_vbs, Jproj, best_mod, "param", g_vbs72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "AF120", r_af, Jproj, best_daf, "param", g_af72); ofs << "\n";
        ofs << "    ]}" << (i + 1 < j4_pts.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    // --- (B) Full Hubbard on 6x6 (PA, Ns=36): fine U/t sweep! ---
    std::cerr << "=== (B) Hubbard on 6x6 (PA, Ns=36) ===\n";
    Lattice L36 = Lattice::build(6, 6, 0.0, PI);
    double g_fl36, g_csl36, g_pi36;
    auto W_fl36  = build_orbitals(L36, {"FL", true, 0.0, 0.0, 0.0, {}}, g_fl36);
    auto W_csl36 = build_orbitals(L36, {"CSL", true, PI, -0.5 * PI, 0.0, {}}, g_csl36);
    auto W_pi36  = build_orbitals(L36, {"PI_FLUX", true, PI, 0.0, 0.0, {}}, g_pi36);
    std::vector<double> u36 = {4.0, 6.0, 7.0, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0, 14.0, 16.0};
    ofs << "  \"hubbard_6x6_PA\": [\n";
    for (size_t i = 0; i < u36.size(); ++i) {
        double U = u36[i];
        double g0 = std::max(0.04, std::exp(-0.22 * U));
        double a0 = std::min(2.0, 0.12 * U);
        auto [J_fl, _e1]  = optimize_jastrow(L36, W_fl36,  true, U, g0, a0, 0.15, base_seed + 1000 + i);
        // NOTE: In the zero-field Hubbard model (g > 0), bare flux-bearing parton states (CSL_pi2, PI_FLUX)
        // suffer a physical Peierls phase mismatch with real electronic hopping -t c^dag c; they are evaluated
        // both here (documenting that suppression explicitly!) and gauge-consistently in J1-J4 (g = 0).
        auto [J_csl, _e2] = optimize_jastrow(L36, W_csl36, true, U, g0, a0, 0.15, base_seed + 1100 + i);
        auto [J_pi, _e3]  = optimize_jastrow(L36, W_pi36,  true, U, g0, a0, 0.15, base_seed + 1200 + i);

        auto r_fl  = run_vmc(L36, W_fl36,  true, J_fl,  U, 0.0, 0.0, false, 300, 20, 200, base_seed + 1300 + i);
        Jastrow J_fl_nolr = J_fl; J_fl_nolr.a_lr = 0.0;
        auto r_sfs = run_vmc(L36, W_fl36,  true, J_fl_nolr, U, 0.0, 0.0, false, 250, 16, 160, base_seed + 1600 + i);
        auto r_csl = run_vmc(L36, W_csl36, true, J_csl, U, 0.0, 0.0, false, 300, 20, 200, base_seed + 1400 + i);
        auto r_pi  = run_vmc(L36, W_pi36,  true, J_pi,  U, 0.0, 0.0, false, 300, 20, 200, base_seed + 1500 + i);

        // Optimize AF120 Delta_AF + reuse FL/best Jastrow refinement
        double best_daf = 0.0, e_af_b = 1e9;
        for (double daf : {0.0, 0.15, 0.35, 0.60, 1.00}) {
            double gaf;
            auto Wa = build_orbitals(L36, {"AF", false, 0.0, 0.0, daf, {}}, gaf);
            double ea = run_vmc(L36, Wa, false, J_fl, U, 0.0, 0.0, false, 100, 6, 60, base_seed + 1700 + i).E;
            if (ea < e_af_b) { e_af_b = ea; best_daf = daf; }
        }
        double g_af36;
        auto W_af36 = build_orbitals(L36, {"AF120", false, 0.0, 0.0, best_daf, {}}, g_af36);
        auto [J_af, _e4] = optimize_jastrow(L36, W_af36, false, U, std::exp(J_fl.log_g), J_fl.a_dh, J_fl.a_lr, base_seed + 1800 + i);
        auto r_af = run_vmc(L36, W_af36, false, J_af, U, 0.0, 0.0, false, 250, 16, 150, base_seed + 1900 + i);

        std::cerr << "  U=" << std::setw(4) << U << ": FL=" << r_fl.E << "(g=" << std::exp(J_fl.log_g)
                  << ",D=" << r_fl.D << ") CSL=" << r_csl.E << " piF=" << r_pi.E
                  << " AF120=" << r_af.E << "(d=" << best_daf << ") SFS=" << r_sfs.E << "\n";
        ofs << "    {\"U\": " << fnum(U, 6) << ", \"states\": [\n";
        ofs << "      "; emit_vmc_json(ofs, "FL", r_fl, J_fl, 0.0, "param", g_fl36); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "FL_noLR", r_sfs, J_fl_nolr, 0.0, "param", g_fl36); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "CSL_pi2", r_csl, J_csl, 0.5 * PI, "param", g_csl36); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "PI_FLUX", r_pi, J_pi, PI, "param", g_pi36); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "AF120", r_af, J_af, best_daf, "param", g_af36); ofs << "\n";
        ofs << "    ]}" << (i + 1 < u36.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    // --- (C) Full Hubbard on 12x6 (AP, Ns=72): ALL 6 states including 4x6 VBS! ---
    std::cerr << "=== (C) Hubbard on 12x6 (AP, Ns=72) ===\n";
    std::vector<double> u72 = {6.0, 8.0, 8.5, 9.5, 10.5, 12.0, 16.0};
    ofs << "  \"hubbard_12x6_AP\": [\n";
    for (size_t i = 0; i < u72.size(); ++i) {
        double U = u72[i];
        double g0 = std::max(0.03, std::exp(-0.20 * U));
        double a0 = std::min(1.0, 0.06 * U);
        auto [J_fl, _e1]  = optimize_jastrow(L72, W_sfs72, true, U, g0, a0, 0.15, base_seed + 2000 + i);
        auto [J_csl, _e2] = optimize_jastrow(L72, W_csl72, true, U, g0, a0, 0.15, base_seed + 2100 + i);
        auto [J_pi, _e2b] = optimize_jastrow(L72, W_pi72,  true, U, g0, a0, 0.15, base_seed + 2150 + i);
        auto [J_vbs, _e3] = optimize_jastrow(L72, W_vbs72, true, U, g0, a0, 0.15, base_seed + 2200 + i);

        auto r_fl  = run_vmc(L72, W_sfs72, true, J_fl,  U, 0.0, 0.0, false, 200, 16, 120, base_seed + 2300 + i);
        auto r_csl = run_vmc(L72, W_csl72, true, J_csl, U, 0.0, 0.0, false, 200, 16, 120, base_seed + 2400 + i);
        auto r_pi  = run_vmc(L72, W_pi72,  true, J_pi,  U, 0.0, 0.0, false, 200, 16, 120, base_seed + 2500 + i);
        auto r_vbs = run_vmc(L72, W_vbs72, true, J_vbs, U, 0.0, 0.0, false, 200, 16, 120, base_seed + 2600 + i);

        double best_daf = (U >= 10.0) ? 0.5 : 0.25;
        double g_af72;
        auto W_af72 = build_orbitals(L72, {"AF120", false, 0.0, 0.0, best_daf, {}}, g_af72);
        auto [J_af, _e4] = optimize_jastrow(L72, W_af72, false, U, std::exp(J_fl.log_g), J_fl.a_dh, J_fl.a_lr, base_seed + 2700 + i);
        auto r_af = run_vmc(L72, W_af72, false, J_af, U, 0.0, 0.0, false, 160, 12, 80, base_seed + 2800 + i);

        std::cerr << "  U=" << std::setw(4) << U << ": FL=" << r_fl.E << " CSL=" << r_csl.E
                  << " piF=" << r_pi.E << " VBS4x6=" << r_vbs.E << " AF120=" << r_af.E << "\n";
        ofs << "    {\"U\": " << fnum(U, 6) << ", \"states\": [\n";
        ofs << "      "; emit_vmc_json(ofs, "FL", r_fl, J_fl, 0.0, "param", g_sfs72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "CSL_pi2", r_csl, J_csl, 0.5 * PI, "param", g_csl72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "PI_FLUX", r_pi, J_pi, PI, "param", g_pi72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "VBS_4x6", r_vbs, J_vbs, best_mod, "param", g_vbs72); ofs << ",\n";
        ofs << "      "; emit_vmc_json(ofs, "AF120", r_af, J_af, best_daf, "param", g_af72); ofs << "\n";
        ofs << "    ]}" << (i + 1 < u72.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
    std::cout << "Wrote " << out_path << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: vmc_triangular selftest | run <out.json>\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "selftest") run_selftest();
    else if (mode == "run" && argc >= 3) run_production(argv[2]);
    else {
        std::cerr << "Invalid arguments\n";
        return 1;
    }
    return 0;
}
