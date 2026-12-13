// D2B smooth-support stencil. Same Gaussian core as D2A, with a C2 taper.
// Serial float64. No fast-math.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr double INV_SQRT2 = 0.7071067811865475244;
constexpr double INV_SQRT_2PI = 0.39894228040143267794;
constexpr double Q = 8.0;

double phi(double t, double sigma) {
    double u = t / sigma;
    return std::exp(-0.5 * u * u) * (INV_SQRT_2PI / sigma);
}

double ndtr_diff(double hi, double lo) {
    if (lo >= 0.0) return 0.5 * (std::erfc(lo * INV_SQRT2) - std::erfc(hi * INV_SQRT2));
    if (hi <= 0.0) return 0.5 * (std::erfc(-hi * INV_SQRT2) - std::erfc(-lo * INV_SQRT2));
    return 0.5 * std::erfc(-hi * INV_SQRT2) - 0.5 * std::erfc(-lo * INV_SQRT2);
}

double pixel_mass(int index, double center, double sigma) {
    double hi = (static_cast<double>(index) + 0.5 - center) / sigma;
    double lo = (static_cast<double>(index) - 0.5 - center) / sigma;
    return ndtr_diff(hi, lo);
}

void taper(double d, double& a, double& ap) {
    if (d <= 6.0) { a = 1.0; ap = 0.0; return; }
    if (d >= 8.0) { a = 0.0; ap = 0.0; return; }
    double t = (d - 6.0) * 0.5;
    double u = 1.0 - t;
    a = u * u * u * (1.0 + 3.0 * t + 6.0 * t * t);
    ap = -15.0 * t * t * u * u;
}

void lateral(int index, double center, double sigma, double& G, double& dG) {
    double delta = static_cast<double>(index) - center;
    double W = pixel_mass(index, center, sigma);
    double dW = phi(delta - 0.5, sigma) - phi(delta + 0.5, sigma);
    double dist = std::max(std::abs(delta) - 0.5, 0.0);
    double a, ap;
    taper(dist / sigma, a, ap);
    double da = 0.0;
    if (std::abs(delta) > 0.5) {
        double sgn = (delta > 0.0) - (delta < 0.0);
        da = ap * (-sgn / sigma);
    }
    G = W * a;
    dG = dW * a + W * da;
}

void axial(int index, double center, double sigma, double& Z, double& dZ) {
    double delta = static_cast<double>(index) - center;
    double p = phi(delta, sigma);
    double dp = delta * p / (sigma * sigma);
    double a, ap;
    taper(std::abs(delta) / sigma, a, ap);
    double da = 0.0;
    if (delta != 0.0) {
        double sgn = (delta > 0.0) - (delta < 0.0);
        da = ap * (-sgn / sigma);
    }
    Z = p * a;
    dZ = dp * a + p * da;
}

struct Window {
    int k_lo, k_hi, i_lo, i_hi, j_lo, j_hi;
    bool empty;
};

Window window_for(double z, double r, double c, double sigma_xy, double sigma_z,
                  int k0, int i0, int j0, int nk, int ni, int nj) {
    Window w;
    w.k_lo = std::max(k0, static_cast<int>(std::ceil(z - Q * sigma_z)));
    w.k_hi = std::min(k0 + nk - 1, static_cast<int>(std::floor(z + Q * sigma_z)));
    w.i_lo = std::max(i0, static_cast<int>(std::ceil(r - Q * sigma_xy - 0.5)));
    w.i_hi = std::min(i0 + ni - 1, static_cast<int>(std::floor(r + Q * sigma_xy + 0.5)));
    w.j_lo = std::max(j0, static_cast<int>(std::ceil(c - Q * sigma_xy - 0.5)));
    w.j_hi = std::min(j0 + nj - 1, static_cast<int>(std::floor(c + Q * sigma_xy + 0.5)));
    w.empty = w.k_lo > w.k_hi || w.i_lo > w.i_hi || w.j_lo > w.j_hi;
    return w;
}
}

extern "C" void smooth_forward(
    const double* mz, const double* mr, const double* mc, const double* weight, int npoints,
    double sigma_xy, double sigma_z,
    int k0, int i0, int j0, int nk, int ni, int nj, double* grid) {
    std::vector<double> Z, dZ, Gi, dGi, Gj, dGj;
    for (int p = 0; p < npoints; ++p) {
        if (!(weight[p] > 0.0)) continue;
        Window w = window_for(mz[p], mr[p], mc[p], sigma_xy, sigma_z, k0, i0, j0, nk, ni, nj);
        if (w.empty) continue;
        int nk_l = w.k_hi - w.k_lo + 1, ni_l = w.i_hi - w.i_lo + 1, nj_l = w.j_hi - w.j_lo + 1;
        Z.resize(nk_l); dZ.resize(nk_l); Gi.resize(ni_l); dGi.resize(ni_l); Gj.resize(nj_l); dGj.resize(nj_l);
        for (int k = w.k_lo; k <= w.k_hi; ++k) axial(k, mz[p], sigma_z, Z[k - w.k_lo], dZ[k - w.k_lo]);
        for (int i = w.i_lo; i <= w.i_hi; ++i) lateral(i, mr[p], sigma_xy, Gi[i - w.i_lo], dGi[i - w.i_lo]);
        for (int j = w.j_lo; j <= w.j_hi; ++j) lateral(j, mc[p], sigma_xy, Gj[j - w.j_lo], dGj[j - w.j_lo]);
        for (int k = 0; k < nk_l; ++k) {
            for (int i = 0; i < ni_l; ++i) {
                double scale = weight[p] * Z[k] * Gi[i];
                if (scale == 0.0) continue;
                double* dest = grid + (static_cast<size_t>(w.k_lo + k - k0) * ni + (w.i_lo + i - i0)) * nj + (w.j_lo - j0);
                for (int t = 0; t < nj_l; ++t) dest[t] += scale * Gj[t];
            }
        }
    }
}

extern "C" void smooth_jvp(
    const double* mz, const double* mr, const double* mc, const double* weight,
    const double* dmz, const double* dmr, const double* dmc, int npoints,
    double sigma_xy, double sigma_z,
    int k0, int i0, int j0, int nk, int ni, int nj, double* grid) {
    std::vector<double> Z, dZ, Gi, dGi, Gj, dGj;
    for (int p = 0; p < npoints; ++p) {
        if (!(weight[p] > 0.0)) continue;
        Window w = window_for(mz[p], mr[p], mc[p], sigma_xy, sigma_z, k0, i0, j0, nk, ni, nj);
        if (w.empty) continue;
        int nk_l = w.k_hi - w.k_lo + 1, ni_l = w.i_hi - w.i_lo + 1, nj_l = w.j_hi - w.j_lo + 1;
        Z.resize(nk_l); dZ.resize(nk_l); Gi.resize(ni_l); dGi.resize(ni_l); Gj.resize(nj_l); dGj.resize(nj_l);
        for (int k = w.k_lo; k <= w.k_hi; ++k) axial(k, mz[p], sigma_z, Z[k - w.k_lo], dZ[k - w.k_lo]);
        for (int i = w.i_lo; i <= w.i_hi; ++i) lateral(i, mr[p], sigma_xy, Gi[i - w.i_lo], dGi[i - w.i_lo]);
        for (int j = w.j_lo; j <= w.j_hi; ++j) lateral(j, mc[p], sigma_xy, Gj[j - w.j_lo], dGj[j - w.j_lo]);
        for (int k = 0; k < nk_l; ++k) {
            for (int i = 0; i < ni_l; ++i) {
                double coef_g = weight[p] * (dZ[k] * dmz[p] * Gi[i] + Z[k] * dGi[i] * dmr[p]);
                double coef_dg = weight[p] * Z[k] * Gi[i] * dmc[p];
                if (coef_g == 0.0 && coef_dg == 0.0) continue;
                double* dest = grid + (static_cast<size_t>(w.k_lo + k - k0) * ni + (w.i_lo + i - i0)) * nj + (w.j_lo - j0);
                for (int t = 0; t < nj_l; ++t) dest[t] += coef_g * Gj[t] + coef_dg * dGj[t];
            }
        }
    }
}

extern "C" void smooth_vjp(
    const double* mz, const double* mr, const double* mc, const double* weight, int npoints,
    double sigma_xy, double sigma_z,
    int k0, int i0, int j0, int nk, int ni, int nj, const double* residual,
    double* out_z, double* out_r, double* out_c) {
    std::vector<double> Z, dZ, Gi, dGi, Gj, dGj;
    for (int p = 0; p < npoints; ++p) {
        out_z[p] = 0.0; out_r[p] = 0.0; out_c[p] = 0.0;
        if (!(weight[p] > 0.0)) continue;
        Window w = window_for(mz[p], mr[p], mc[p], sigma_xy, sigma_z, k0, i0, j0, nk, ni, nj);
        if (w.empty) continue;
        int nk_l = w.k_hi - w.k_lo + 1, ni_l = w.i_hi - w.i_lo + 1, nj_l = w.j_hi - w.j_lo + 1;
        Z.resize(nk_l); dZ.resize(nk_l); Gi.resize(ni_l); dGi.resize(ni_l); Gj.resize(nj_l); dGj.resize(nj_l);
        for (int k = w.k_lo; k <= w.k_hi; ++k) axial(k, mz[p], sigma_z, Z[k - w.k_lo], dZ[k - w.k_lo]);
        for (int i = w.i_lo; i <= w.i_hi; ++i) lateral(i, mr[p], sigma_xy, Gi[i - w.i_lo], dGi[i - w.i_lo]);
        for (int j = w.j_lo; j <= w.j_hi; ++j) lateral(j, mc[p], sigma_xy, Gj[j - w.j_lo], dGj[j - w.j_lo]);
        double acc_z = 0.0, acc_r = 0.0, acc_c = 0.0;
        for (int k = 0; k < nk_l; ++k) {
            for (int i = 0; i < ni_l; ++i) {
                const double* arow = residual + (static_cast<size_t>(w.k_lo + k - k0) * ni + (w.i_lo + i - i0)) * nj + (w.j_lo - j0);
                double sG = 0.0, sdG = 0.0;
                for (int t = 0; t < nj_l; ++t) {
                    sG += arow[t] * Gj[t];
                    sdG += arow[t] * dGj[t];
                }
                acc_z += dZ[k] * Gi[i] * sG;
                acc_r += Z[k] * dGi[i] * sG;
                acc_c += Z[k] * Gi[i] * sdG;
            }
        }
        out_z[p] = weight[p] * acc_z;
        out_r[p] = weight[p] * acc_r;
        out_c[p] = weight[p] * acc_c;
    }
}
