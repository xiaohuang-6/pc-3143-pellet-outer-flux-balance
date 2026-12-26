"""Dimensional 1D radial particle-transport model for PC-3143.

Pure Python standard library (zero third-party dependencies).
Solves the flux-surface-averaged tokamak electron continuity PDE in SI units:

    dn_e/dt + (1/V'(rho)) * d/drho [ V'(rho) * (Gamma_e / a) ] = S_ext(rho, t)

with shaped toroidal shell Jacobian V'(rho) = 4 * pi^2 * R * a^2 * kappa * rho,
flux-conservative finite volumes, Scharfetter-Gummel exponential face flux,
exact outer Dirichlet boundary (half-cell distance dr/2), Kahan-compensated
cumulative particle balance, and additive physical flux decomposition:

    Gamma_e(rho, t) = Gamma_neo + Gamma_turb(R/L_n, nu_e*, f_t) + Gamma_RMP(rho, nu_e*)
"""

import json
import math
import os


def kahan_add(total, comp, val):
    y = val - comp
    t = total + y
    return t, (t - total) - y


def bernoulli(z):
    """Exact B(z) = z / (exp(z) - 1) with overflow/cancellation protection."""
    if abs(z) < 1.0e-5:
        return 1.0 - 0.5 * z + (z * z) / 12.0 - (z ** 4) / 720.0
    if z > 500.0:
        return 0.0
    if z < -500.0:
        return -z
    return z / math.expm1(z)


def thomas_solve(a, b, c, d):
    """Solve tridiagonal system A x = d (subdiag a, diag b, superdiag c)."""
    n = len(b)
    cp = [0.0] * n
    dp = [0.0] * n
    inv = 1.0 / b[0]
    cp[0] = c[0] * inv
    dp[0] = d[0] * inv
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        inv = 1.0 / m
        cp[i] = c[i] * inv if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) * inv
    x = [0.0] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def interp_linear(xs, ys, xq):
    if xq <= xs[0]:
        return ys[0]
    if xq >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= xq:
            lo = mid
        else:
            hi = mid
    t = (xq - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


def build_grid(N, R_m, a_m, kappa, rho_min=0.0):
    """Cell-centered uniform grid on [rho_min, 1.0] with exact shell volumes."""
    drho = (1.0 - rho_min) / N
    rho_f = [rho_min + i * drho for i in range(N + 1)]
    rho_c = [rho_min + (i + 0.5) * drho for i in range(N)]
    geom = 2.0 * (math.pi ** 2) * R_m * (a_m ** 2) * kappa
    dV = [geom * (rho_f[i + 1] ** 2 - rho_f[i] ** 2) for i in range(N)]
    S_f = [4.0 * (math.pi ** 2) * R_m * a_m * kappa * rf for rf in rho_f]
    return {
        "N": N, "drho": drho, "dr_m": drho * a_m,
        "rho_f": rho_f, "rho_c": rho_c, "dV": dV, "S_f": S_f,
        "R_m": R_m, "a_m": a_m, "kappa": kappa,
    }


def assemble_step(grid, D_f, V_f, n_sep, sg=True, ghost_bc=False):
    """Assemble linear operator L such that (dn/dt)_i = sum_j L_ij n_j + b_bc,i.

    sg=True  : Scharfetter-Gummel exponential fitting (O(dr^2), M-matrix for all Pe).
    sg=False : first-order upwind (O(dr), matching solve.cpp).
    ghost_bc=False: exact outer Dirichlet BC at rho=1 (half-cell distance dr/2).
    ghost_bc=True : ghost-cell Robin BC at rho=1+drho/2 (matching solve.cpp).
    """
    N = grid["N"]
    dr = grid["dr_m"]
    dV = grid["dV"]
    S_f = grid["S_f"]

    low = [0.0] * N
    diag = [0.0] * N
    up = [0.0] * N
    rhs_bc = [0.0] * N
    face_c = [(0.0, 0.0)] * (N + 1)

    for i in range(1, N + 1):
        h = dr if (i < N or ghost_bc) else 0.5 * dr
        D = D_f[i]
        V = V_f[i]
        if sg and D > 0.0:
            pe = V * h / D
            cL = (D / h) * bernoulli(-pe)
            cR = -(D / h) * bernoulli(pe)
        else:
            cL = D / h + (V if V >= 0.0 else 0.0)
            cR = -D / h + (V if V < 0.0 else 0.0)
        face_c[i] = (cL, cR)
        Sf = S_f[i]
        inv_l = Sf / dV[i - 1]
        diag[i - 1] -= inv_l * cL
        if i < N:
            up[i - 1] -= inv_l * cR
            inv_r = Sf / dV[i]
            low[i] += inv_r * cL
            diag[i] += inv_r * cR
        else:
            rhs_bc[i - 1] -= inv_l * cR * n_sep
    return low, diag, up, rhs_bc, face_c


def step_be(n, dt, low, diag, up, rhs_bc, s_vec):
    N = len(n)
    a = [-dt * low[i] for i in range(N)]
    b = [1.0 - dt * diag[i] for i in range(N)]
    c = [-dt * up[i] for i in range(N)]
    d = [n[i] + dt * (rhs_bc[i] + s_vec[i]) for i in range(N)]
    return thomas_solve(a, b, c, d)


def step_cn(n, dt, low, diag, up, rhs_bc, s_vec):
    N = len(n)
    a = [-0.5 * dt * low[i] for i in range(N)]
    b = [1.0 - 0.5 * dt * diag[i] for i in range(N)]
    c = [-0.5 * dt * up[i] for i in range(N)]
    d = [0.0] * N
    for i in range(N):
        lf = low[i] * n[i - 1] if i > 0 else 0.0
        uf = up[i] * n[i + 1] if i < N - 1 else 0.0
        d[i] = n[i] + 0.5 * dt * (lf + diag[i] * n[i] + uf) + dt * (rhs_bc[i] + s_vec[i])
    return thomas_solve(a, b, c, d)


def compute_face_fluxes(face_c, n, n_sep):
    N = len(n)
    g = [0.0] * (N + 1)
    for i in range(1, N):
        cL, cR = face_c[i]
        g[i] = cL * n[i - 1] + cR * n[i]
    cL, cR = face_c[N]
    g[N] = cL * n[N - 1] + cR * n_sep
    return g


def eval_D_V_tem_rmp(grid, n, n_sep, params):
    """Evaluate physical D(rho) and V(rho) on faces i=1..N."""
    N = grid["N"]
    dr = grid["dr_m"]
    R = grid["R_m"]
    a = grid["a_m"]
    rho_f = grid["rho_f"]

    D_f = [0.0] * (N + 1)
    V_f = [0.0] * (N + 1)
    rln_f = [0.0] * (N + 1)

    D_neo = params.get("D_neo", 0.02)
    D_0 = params.get("D_0", 0.0)
    D_tem0 = params.get("D_tem0", 0.0)
    RLn_crit = params.get("RLn_crit", 2.0)
    gamma_s = params.get("gamma_stiff", 1.5)
    phi_in = params.get("phi_inner", 0.0)
    c_nu_tem = params.get("c_nu_tem", 0.0)
    tem_cap = params.get("tem_cap", None)
    nu0 = params.get("nu0_tem", 0.0)
    n_ref = params.get("n_ref", 1.0e19)
    D_top = params.get("D_rmp_top", 0.0)
    rho_top = params.get("rho_top", 0.93)
    w_top = params.get("w_top", 0.015)
    D_foot = params.get("D_rmp_foot", 0.0)
    rho_foot = params.get("rho_foot", 0.99)
    w_foot = params.get("w_foot", 0.015)
    nu_foot_ratio = params.get("nu_foot_ratio", 0.0)
    nu_top_ratio = params.get("nu_top_ratio", 0.0)
    v_pinch = params.get("V_edge", 0.0)
    rho_dep_cut = params.get("rho_tem_min", 0.0)

    for i in range(1, N + 1):
        rho = rho_f[i]
        h = dr if i < N else 0.5 * dr
        nL = max(1.0e15, n[i - 1])
        nR = max(1.0e15, n[i] if i < N else n_sep)
        n_avg = 0.5 * (nL + nR)
        dn_dr = (nR - nL) / h
        rln = -R * dn_dr / n_avg
        rln_f[i] = rln

        eps = rho * a / R
        f_t = math.sqrt(2.0 * eps / (1.0 + eps)) if eps > 0.0 else 0.0
        nu_loc = nu0 * (n_avg / n_ref)
        coll_damp = 1.0 / (1.0 + c_nu_tem * nu_loc)

        d_tem = 0.0
        if D_tem0 > 0.0 and rho >= rho_dep_cut:
            if rln > RLn_crit:
                excess = (rln - RLn_crit) ** gamma_s
                if tem_cap is not None:
                    excess = min(tem_cap, excess)
                d_tem = D_tem0 * f_t * coll_damp * excess
            elif rln < -RLn_crit and phi_in > 0.0:
                excess = (-rln - RLn_crit) ** gamma_s
                if tem_cap is not None:
                    excess = min(tem_cap, excess)
                d_tem = D_tem0 * phi_in * f_t * coll_damp * excess

        d_rmp = 0.0
        if D_top > 0.0:
            d_rmp += (D_top / (1.0 + nu_top_ratio)) * math.exp(-0.5 * ((rho - rho_top) / w_top) ** 2)
        if D_foot > 0.0:
            d_rmp += (D_foot / (1.0 + nu_foot_ratio)) * math.exp(-0.5 * ((rho - rho_foot) / w_foot) ** 2)

        D_f[i] = D_neo + D_0 + d_tem + d_rmp
        V_f[i] = v_pinch * rho
    return D_f, V_f, rln_f


def eval_D_V_and_deriv(grid, n, n_sep, params):
    """Evaluate D(rho), V(rho), R/L_n, and exact (dD/dnL, dD/dnR) on faces i=1..N."""
    N = grid["N"]
    dr = grid["dr_m"]
    R = grid["R_m"]
    a = grid["a_m"]
    rho_f = grid["rho_f"]

    D_f = [0.0] * (N + 1)
    V_f = [0.0] * (N + 1)
    rln_f = [0.0] * (N + 1)
    dD_dL = [0.0] * (N + 1)
    dD_dR = [0.0] * (N + 1)

    D_neo = params.get("D_neo", 0.02)
    D_0 = params.get("D_0", 0.0)
    D_tem0 = params.get("D_tem0", 0.0)
    RLn_crit = params.get("RLn_crit", 2.0)
    gamma_s = params.get("gamma_stiff", 1.5)
    phi_in = params.get("phi_inner", 0.0)
    c_nu_tem = params.get("c_nu_tem", 0.0)
    tem_cap = params.get("tem_cap", None)
    nu0 = params.get("nu0_tem", 0.0)
    n_ref = params.get("n_ref", 1.0e19)
    D_top = params.get("D_rmp_top", 0.0)
    rho_top = params.get("rho_top", 0.93)
    w_top = params.get("w_top", 0.015)
    D_foot = params.get("D_rmp_foot", 0.0)
    rho_foot = params.get("rho_foot", 0.99)
    w_foot = params.get("w_foot", 0.015)
    nu_foot_ratio = params.get("nu_foot_ratio", 0.0)
    nu_top_ratio = params.get("nu_top_ratio", 0.0)
    v_pinch = params.get("V_edge", 0.0)
    rho_dep_cut = params.get("rho_tem_min", 0.0)

    for i in range(1, N + 1):
        rho = rho_f[i]
        h = dr if i < N else 0.5 * dr
        rawL = n[i - 1]
        rawR = n[i] if i < N else n_sep
        nL = rawL if rawL > 1.0e15 else 1.0e15
        nR = rawR if rawR > 1.0e15 else 1.0e15
        actL = 1.0 if rawL > 1.0e15 else 0.0
        actR = 1.0 if (i < N and rawR > 1.0e15) else 0.0

        n_avg = 0.5 * (nL + nR)
        inv_avg = 1.0 / n_avg
        rln = -R * ((nR - nL) / h) * inv_avg
        rln_f[i] = rln

        d_tem = 0.0
        dd_drln = 0.0
        dd_dnavg = 0.0
        if D_tem0 > 0.0 and rho >= rho_dep_cut:
            eps = rho * a / R
            f_t = math.sqrt(2.0 * eps / (1.0 + eps)) if eps > 0.0 else 0.0
            nu_loc = nu0 * (n_avg / n_ref)
            coll_damp = 1.0 / (1.0 + c_nu_tem * nu_loc)
            dcd_dnavg = -coll_damp * coll_damp * c_nu_tem * (nu0 / n_ref)
            if rln > RLn_crit:
                u = rln - RLn_crit
                excess = u ** gamma_s
                if tem_cap is not None and excess >= tem_cap:
                    excess = tem_cap
                    dex_du = 0.0
                else:
                    dex_du = gamma_s * (u ** (gamma_s - 1.0))
                d_tem = D_tem0 * f_t * coll_damp * excess
                dd_drln = D_tem0 * f_t * coll_damp * dex_du
                dd_dnavg = D_tem0 * f_t * dcd_dnavg * excess
            elif rln < -RLn_crit and phi_in > 0.0:
                u = -rln - RLn_crit
                excess = u ** gamma_s
                if tem_cap is not None and excess >= tem_cap:
                    excess = tem_cap
                    dex_du = 0.0
                else:
                    dex_du = -gamma_s * (u ** (gamma_s - 1.0))
                d_tem = D_tem0 * phi_in * f_t * coll_damp * excess
                dd_drln = D_tem0 * phi_in * f_t * coll_damp * dex_du
                dd_dnavg = D_tem0 * phi_in * f_t * dcd_dnavg * excess

            if dd_drln != 0.0 or dd_dnavg != 0.0:
                coef = (R / h) * inv_avg * inv_avg
                dD_dL[i] = (dd_drln * (coef * nR) + dd_dnavg * 0.5) * actL
                dD_dR[i] = (dd_drln * (-coef * nL) + dd_dnavg * 0.5) * actR

        d_rmp = 0.0
        if D_top > 0.0:
            d_rmp += (D_top / (1.0 + nu_top_ratio)) * math.exp(-0.5 * ((rho - rho_top) / w_top) ** 2)
        if D_foot > 0.0:
            d_rmp += (D_foot / (1.0 + nu_foot_ratio)) * math.exp(-0.5 * ((rho - rho_foot) / w_foot) ** 2)

        D_f[i] = D_neo + D_0 + d_tem + d_rmp
        V_f[i] = v_pinch * rho
    return D_f, V_f, rln_f, dD_dL, dD_dR


def newton_be_step(grid, n_old, dt, n_sep, sv, params, tol=1.0e-12, max_it=40):
    """Solve nonlinear Backward-Euler step to ||R||_inf / scale < tol via damped tridiagonal Newton."""
    N = grid["N"]
    dr = grid["dr_m"]
    dV = grid["dV"]
    S_f = grid["S_f"]
    inv_l = [S_f[i] / dV[i - 1] if i >= 1 else 0.0 for i in range(N + 1)]
    inv_r = [S_f[i] / dV[i] if 1 <= i < N else 0.0 for i in range(N + 1)]
    hs = [dr if i < N else 0.5 * dr for i in range(N + 1)]
    pure_diff = params.get("V_edge", 0.0) == 0.0

    def res_and_jac(n_vec, need_jac=True):
        Df, Vf, rln_f, dDL, dDR = eval_D_V_and_deriv(grid, n_vec, n_sep, params)
        res = [(n_vec[i] - n_old[i]) - dt * sv[i] for i in range(N)]
        if need_jac:
            j_lo = [0.0] * N
            j_di = [1.0] * N
            j_up = [0.0] * N
        for i in range(1, N + 1):
            h = hs[i]
            D = Df[i]
            nL = n_vec[i - 1]
            nR = n_vec[i] if i < N else n_sep
            if pure_diff:
                dn = (nL - nR) / h
                cL = D / h
                cR = -cL
                gi = D * dn
                dgi_dD = dn
            else:
                V = Vf[i]
                pe = V * h / D
                cL = (D / h) * bernoulli(-pe)
                cR = -(D / h) * bernoulli(pe)
                gi = cL * nL + cR * nR
                if need_jac:
                    ep = D * 1.0e-7
                    p1 = V * h / (D + ep)
                    dcL = (((D + ep) / h) * bernoulli(-p1) - cL) / ep
                    dcR = (-((D + ep) / h) * bernoulli(p1) - cR) / ep
                    dgi_dD = dcL * nL + dcR * nR
            il = inv_l[i]
            res[i - 1] += dt * il * gi
            if i < N:
                ir = inv_r[i]
                res[i] -= dt * ir * gi
            if need_jac:
                dg_dL = cL + dgi_dD * dDL[i]
                dg_dR = cR + dgi_dD * dDR[i]
                j_di[i - 1] += dt * il * dg_dL
                if i < N:
                    j_up[i - 1] += dt * il * dg_dR
                    j_lo[i] -= dt * ir * dg_dL
                    j_di[i] -= dt * ir * dg_dR
        if need_jac:
            return res, Df, rln_f, j_lo, j_di, j_up
        return res, Df, rln_f

    n = list(n_old)
    scale = max(1.0e15, max(n_old))
    for it in range(max_it):
        res, Df, rln_f, j_lo, j_di, j_up = res_and_jac(n, True)
        nr = max(abs(x) for x in res) / scale
        if nr < tol:
            return n, Df, rln_f, it, nr
        dn = thomas_solve(j_lo, j_di, j_up, [-x for x in res])
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 256.0:
            nt = [n[i] + alpha * dn[i] for i in range(N)]
            if min(nt) > 1.0e15:
                rt, Dft, rlnt = res_and_jac(nt, False)
                nrt = max(abs(x) for x in rt) / scale
                if nrt < (1.0 - 1.0e-4 * alpha) * nr or nrt < tol:
                    n, Df, rln_f, nr = nt, Dft, rlnt, nrt
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            Df_p, Vf_p, _ = eval_D_V_tem_rmp(grid, n, n_sep, params)
            lo_p, di_p, up_p, rb_p, _ = assemble_step(grid, Df_p, Vf_p, n_sep, sg=True)
            npic = step_be(n_old, dt, lo_p, di_p, up_p, rb_p, sv)
            n = [0.7 * n[i] + 0.3 * npic[i] for i in range(N)]
    res, Df, rln_f = res_and_jac(n, False)
    return n, Df, rln_f, max_it, max(abs(x) for x in res) / scale


def solve_steady_state(grid, n_sep, s_vec, params, tol=1.0e-11, max_iter=60):
    N = grid["N"]
    n = [n_sep * (1.5 - 0.5 * r) for r in grid["rho_c"]]
    if params.get("D_tem0", 0.0) == 0.0:
        D_f, V_f, rln_f = eval_D_V_tem_rmp(grid, n, n_sep, params)
        low, diag, up, rhs_bc, face_c = assemble_step(grid, D_f, V_f, n_sep, sg=True)
        n = thomas_solve([-x for x in low], [-x for x in diag], [-x for x in up], [rhs_bc[i] + s_vec[i] for i in range(N)])
        g = compute_face_fluxes(face_c, n, n_sep)
        return n, g, D_f, rln_f, 1
    for it in range(max_iter):
        D_f, V_f, rln_f = eval_D_V_tem_rmp(grid, n, n_sep, params)
        low, diag, up, rhs_bc, face_c = assemble_step(grid, D_f, V_f, n_sep, sg=True)
        n_new = thomas_solve([-x for x in low], [-x for x in diag], [-x for x in up], [rhs_bc[i] + s_vec[i] for i in range(N)])
        rel = max(abs(n_new[i] - n[i]) / max(1.0e15, n_new[i]) for i in range(N))
        alpha = 0.5 if rel > 1.0e-3 else 0.8
        n = [(1.0 - alpha) * n[i] + alpha * n_new[i] for i in range(N)]
        if rel < tol:
            break
    D_f, V_f, rln_f = eval_D_V_tem_rmp(grid, n, n_sep, params)
    _, _, _, _, face_c = assemble_step(grid, D_f, V_f, n_sep, sg=True)
    g = compute_face_fluxes(face_c, n, n_sep)
    return n, g, D_f, rln_f, it + 1


# ==============================================================================
# Validation 1: MAST #24743 post-pellet relaxation (Garzotti et al. 2014)
# ==============================================================================
def run_mast_validation(data_dir):
    with open(os.path.join(data_dir, "mast_24743_garzotti2014.json")) as f:
        md = json.load(f)
    gp = md["geometry_and_plasma"]

    def bin_profile(tkey):
        pts = md["thomson_profiles_fig2ter"][tkey]["ne_1e20_m3"]
        all_p = sorted(pts["HFS"] + pts["LFS"])
        edges = [0.50 + 0.05 * k for k in range(10)]
        centers, vals = [], []
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            sub = [v * 1.0e20 for r, v in all_p if lo <= r < hi]
            if sub:
                centers.append(0.5 * (lo + hi))
                vals.append(sum(sub) / len(sub))
        sub_e = [v * 1.0e20 for r, v in all_p if 0.95 <= r <= 0.995]
        if sub_e:
            centers.append(0.9725)
            vals.append(sum(sub_e) / len(sub_e))
        return centers, vals

    c1, v1 = bin_profile("t0_tabl")
    c2, v2 = bin_profile("t0_10ms")

    N = 80
    grid = build_grid(N, gp["R_m"], gp["a_m"], gp["kappa"])
    n_init = [interp_linear(c1, v1, r) if r >= 0.5 else v1[0] for r in grid["rho_c"]]
    target_pts = [(r, v) for r, v in zip(c2, v2) if 0.55 <= r <= 0.96]
    outer_pts = [(r, v) for r, v in zip(c2, v2) if 0.77 <= r <= 0.96]
    inner_pts = [(r, v) for r, v in zip(c2, v2) if 0.55 <= r <= 0.77]

    V_tot = sum(grid["dV"])
    s_nbi = (gp["N_NBI_315_322ms"] / 0.007) / V_tot
    s_vec = [s_nbi if r <= 0.7 else 0.0 for r in grid["rho_c"]]

    def run_case(label, D_fn, dt_tot=0.006, nsteps=120, nonlinear=False):
        dt = dt_tot / nsteps
        n = list(n_init)
        s0 = sum(n[i] * grid["dV"][i] for i in range(N))
        src_k = src_c = sink_k = sink_c = 0.0
        V_f = [0.0] * (N + 1)
        i_core = max(i for i, r in enumerate(grid["rho_f"]) if r <= 0.69)
        core_init = sum(n[i] * grid["dV"][i] for i in range(i_core))
        max_pic_rel = 0.0
        max_pic_it = 0
        nonconv = 0
        for step in range(nsteps):
            frac = (step + 1) / nsteps
            # Linearly interpolated outer boundary value between measured t0_tabl & t0_10ms
            n_sep_t = v1[-1] + frac * (v2[-1] - v1[-1])
            n_old = list(n)
            if not nonlinear:
                D_f = [D_fn(r, n_old, n_sep_t, i) for i, r in enumerate(grid["rho_f"])]
                low, diag, up, rhs_bc, face_c = assemble_step(grid, D_f, V_f, n_sep_t, sg=True)
                n = step_be(n_old, dt, low, diag, up, rhs_bc, s_vec)
                it_u = 1
                rel = 0.0
            else:
                n_it = list(n_old)
                rel = 1.0
                it_u = 0
                for pic in range(160):
                    D_f = [D_fn(r, n_it, n_sep_t, i) for i, r in enumerate(grid["rho_f"])]
                    low, diag, up, rhs_bc, face_c = assemble_step(grid, D_f, V_f, n_sep_t, sg=True)
                    n_new = step_be(n_old, dt, low, diag, up, rhs_bc, s_vec)
                    rel = max(abs(n_new[i] - n_it[i]) / max(1.0e15, n_new[i]) for i in range(N))
                    it_u = pic + 1
                    if rel < 1.0e-10:
                        n_it = n_new
                        break
                    n_it = [0.5 * n_it[i] + 0.5 * n_new[i] for i in range(N)]
                if rel >= 1.0e-10:
                    nonconv += 1
                n = n_it
                D_f = [D_fn(r, n, n_sep_t, i) for i, r in enumerate(grid["rho_f"])]
                _, _, _, _, face_c = assemble_step(grid, D_f, V_f, n_sep_t, sg=True)
            max_pic_rel = max(max_pic_rel, rel)
            max_pic_it = max(max_pic_it, it_u)
            g = compute_face_fluxes(face_c, n, n_sep_t)
            for i in range(N):
                src_k, src_c = kahan_add(src_k, src_c, dt * s_vec[i] * grid["dV"][i])
            sink_k, sink_c = kahan_add(sink_k, sink_c, dt * g[N] * grid["S_f"][N])
        s_end = sum(n[i] * grid["dV"][i] for i in range(N))
        bal_rel = (s_end - s0 - src_k + sink_k) / max(1.0, s0)
        core_end = sum(n[i] * grid["dV"][i] for i in range(i_core))
        dN_core = core_end - core_init

        def rmse(pts):
            return math.sqrt(sum((interp_linear(grid["rho_c"], n, r) - v) ** 2 for r, v in pts) / len(pts)) / 1.0e19

        return {
            "model": label,
            "rmse_all_1e19": round(rmse(target_pts), 3),
            "rmse_outer_1e19": round(rmse(outer_pts), 3),
            "rmse_inner_1e19": round(rmse(inner_pts), 3),
            "core_gain_317_323ms_1e19": round(dN_core / 1.0e19, 3),
            "core_fuel_frac_pct": round(100.0 * (dN_core - sum(s_vec[i] * grid["dV"][i] for i in range(i_core)) * dt_tot) / gp["N_pel_atoms"], 2),
            "edge_lost_particles_1e19": round(sink_k / 1.0e19, 3),
            "rel_balance_err": float(f"{bal_rel:.3e}"),
            "max_pic_rel": float(f"{max_pic_rel:.3e}"),
            "max_pic_it": max_pic_it,
            "nonconverged_steps": nonconv,
            "peak_rho": round(grid["rho_c"][max(range(N), key=lambda i: n[i])], 4),
            "peak_ne_1e19": round(max(n) / 1.0e19, 3),
        }

    def make_asym(D_out, D_in=0.0175):
        def fn(r, n, n_sep_t, i):
            if i == 0:
                return D_in
            nL = n[i - 1]
            nR = n[i] if i < N else n_sep_t
            h = grid["dr_m"] if i < N else 0.5 * grid["dr_m"]
            rln = -gp["R_m"] * ((nR - nL) / h) / max(1.0e15, 0.5 * (nL + nR))
            w = 0.5 * (1.0 + math.tanh(rln / 0.5))
            return D_in + (D_out - D_in) * w
        return fn

    D_asym_tem = make_asym(2.0, 0.0175)

    uniform_vals = [0.0175, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
    asym_vals = [0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0]
    uniform_scan = []
    for Dv in uniform_vals:
        r = run_case(f"uniform_{Dv}", lambda r, n, ns, i, D=Dv: D)
        r["D_m2_s"] = Dv
        uniform_scan.append(r)
    asym_scan = []
    for Do in asym_vals:
        r = run_case(f"asym_Dout_{Do}", make_asym(Do, 0.0175), nonlinear=True)
        r["D_out_m2_s"] = Do
        r["D_in_m2_s"] = 0.0175
        asym_scan.append(r)

    rmse_static_all = math.sqrt(sum((interp_linear(c1, v1, r) - v) ** 2 for r, v in target_pts) / len(target_pts)) / 1.0e19
    rmse_static_out = math.sqrt(sum((interp_linear(c1, v1, r) - v) ** 2 for r, v in outer_pts) / len(outer_pts)) / 1.0e19
    rmse_static_in = math.sqrt(sum((interp_linear(c1, v1, r) - v) ** 2 for r, v in inner_pts) / len(inner_pts)) / 1.0e19

    ne_t = md["core_integrals_sqrt_psi_le_069"]["Ne_t"]
    dNe_int_6ms = (ne_t[6]["Ne_1e20"] - ne_t[2]["Ne_1e20"]) * 1.0e20
    # Note linear interp between 0.3150 and 0.3220
    ne_3150 = ne_t[0]["Ne_1e20"] + (0.3150 - ne_t[0]["t_s"]) / (ne_t[1]["t_s"] - ne_t[0]["t_s"]) * (ne_t[1]["Ne_1e20"] - ne_t[0]["Ne_1e20"])
    ne_3220 = ne_t[4]["Ne_1e20"] + (0.3220 - ne_t[4]["t_s"]) / (ne_t[5]["t_s"] - ne_t[4]["t_s"]) * (ne_t[5]["Ne_1e20"] - ne_t[4]["Ne_1e20"])
    dNe_vec_315_322 = (ne_3220 - ne_3150) * 1.0e20

    return {
        "dt_window_ms": 6.0,
        "t_start_s": 0.31783,
        "t_end_s": 0.32383,
        "n_sep_start_1e19": round(v1[-1] / 1.0e19, 3),
        "n_sep_end_1e19": round(v2[-1] / 1.0e19, 3),
        "exp_dNe_core_3178_3238_1e19": round(dNe_int_6ms / 1.0e19, 3),
        "exp_dNe_core_3150_3220_vec_1e19": round(dNe_vec_315_322 / 1.0e19, 3),
        "exp_dNe_core_3150_3220_paper_1e19": 1.45,
        "exp_core_fuel_frac_paper_pct": gp["core_fueling_pct_paper"],
        "binned_t0_tabl_peak_1e19": round(max(v1) / 1.0e19, 3),
        "binned_t0_10ms_peak_1e19": round(max(v2) / 1.0e19, 3),
        "models": [
            {"model": "no_evolution_t0_tabl", "rmse_all_1e19": round(rmse_static_all, 3), "rmse_outer_1e19": round(rmse_static_out, 3), "rmse_inner_1e19": round(rmse_static_in, 3)},
            run_case("neoclassical_0.0175", lambda r, n, ns, i: 0.0175),
            run_case("symmetric_1.5_Valovic2013", lambda r, n, ns, i: 1.5),
            run_case("asymmetric_TEM_2.0_Garzotti2014", D_asym_tem, nonlinear=True),
        ],
        "uniform_D_scan": uniform_scan,
        "asymmetric_D_out_scan": asym_scan,
    }


# ==============================================================================
# Validation 2: DIII-D n=2 RMP density pump-out scan (Hu et al. 2019)
# ==============================================================================
def run_diiid_rmp_validation(data_dir):
    with open(os.path.join(data_dir, "diiid_rmp_hu2019.json")) as f:
        hd = json.load(f)
    shots = hd["fig5a_pumpout_vs_ne_q4"]
    p = hd["parameters_iss"]

    # Pedestal region psi_N in [0.80, 1.00], fixed D_perp = 1.0 m^2/s from TRANSP/Porter (Hu 2019)
    grid = build_grid(120, 1.67, 0.60, 1.8, rho_min=0.80)
    N = grid["N"]
    s_vec = [0.0] * N
    s_vec[0] = 1.0e20 / grid["dV"][0]
    D_base = {"D_neo": 0.0, "D_0": p["D_perp_m2_s"]}
    n0, _, _, _, _ = solve_steady_state(grid, 0.0, s_vec, D_base, max_iter=60)
    n0_q4 = interp_linear(grid["rho_c"], n0, 0.93)
    f_sep = 0.28  # Fig. 4 DIII-D separatrix-to-pedestal density ratio (~0.7/2.5)

    def pumpout_pct(ne_q4, D_foot0):
        # Pure semi-collisional 1/nu_star scaling (nu_star ~ ne_q4 at fixed Te_ped~1 keV, Z_eff~2.5)
        scale = 2.8 / ne_q4
        params = {
            "D_neo": 0.0, "D_0": p["D_perp_m2_s"],
            "D_rmp_top": 0.25 * D_foot0 * scale, "rho_top": 0.93, "w_top": 0.010,
            "D_rmp_foot": D_foot0 * scale, "rho_foot": 0.99, "w_foot": 0.010,
        }
        n1, _, _, _, _ = solve_steady_state(grid, 0.0, s_vec, params, max_iter=60)
        n1_q4 = interp_linear(grid["rho_c"], n1, 0.93)
        return 100.0 * (1.0 - f_sep) * (n0_q4 - n1_q4) / n0_q4

    def fit_d_foot0(subset):
        # Golden-section search on [0.1, 6.0] m^2/s (1 scalar parameter, fast & exact!)
        lo, hi = 0.1, 6.0
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        def sse(df):
            return sum((pumpout_pct(sh["ne_q4_1e19_m3"], df) - sh["pumpout_exp_pct"]) ** 2 for sh in subset)
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc, fd = sse(c), sse(d)
        for _ in range(28):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = sse(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = sse(d)
        best = 0.5 * (lo + hi)
        return best, math.sqrt(sse(best) / len(subset))

    d_fit, rmse_in = fit_d_foot0(shots)
    preds = []
    loso_sq = tm1_sq = 0.0
    for i, sh in enumerate(shots):
        p_in = pumpout_pct(sh["ne_q4_1e19_m3"], d_fit)
        d_lo, _ = fit_d_foot0([s for j, s in enumerate(shots) if j != i])
        p_lo = pumpout_pct(sh["ne_q4_1e19_m3"], d_lo)
        loso_sq += (p_lo - sh["pumpout_exp_pct"]) ** 2
        tm1_sq += (sh["pumpout_tm1_pct"] - sh["pumpout_exp_pct"]) ** 2
        preds.append({
            "shot": sh["shot"],
            "ne_q4_1e19_m3": sh["ne_q4_1e19_m3"],
            "exp_pct": sh["pumpout_exp_pct"],
            "exp_err_pct": sh["pumpout_exp_err_pct"],
            "tm1_pct": sh["pumpout_tm1_pct"],
            "model_in_pct": round(p_in, 2),
            "model_loso_pct": round(p_lo, 2),
            "D_foot_eff_m2_s": round(d_fit * (2.8 / sh["ne_q4_1e19_m3"]), 3),
        })

    return {
        "n_shots": len(shots),
        "scaling_law": "D_RMP(ne) = D_foot0 * (2.8 / ne_q4) (1 fitted scalar; D_perp=1.0 m^2/s fixed from TRANSP)",
        "fitted_D_foot0_m2_s": round(d_fit, 4),
        "D_perp_fixed_m2_s": p["D_perp_m2_s"],
        "rmse_in_sample_pct": round(rmse_in, 2),
        "rmse_loso_cv_pct": round(math.sqrt(loso_sq / len(shots)), 2),
        "rmse_tm1_vs_exp_pct": round(math.sqrt(tm1_sq / len(shots)), 2),
        "shots": preds,
    }


# ==============================================================================
# Prediction 3: ITER 15 MA / 5.3 T / Q=10 periodic steady-state pellet cycle
# ==============================================================================
def _setup_iter_inputs(data_dir, N, steps):
    with open(os.path.join(data_dir, "iter_polevoi2018_fig5.json")) as f:
        itd = json.load(f)
    sc = itd["scenario"]
    pre_x = [p[0] for p in itd["pre_pellet_ne_1e19_m3"]]
    pre_y = [p[1] * 1.0e19 for p in itd["pre_pellet_ne_1e19_m3"]]
    post_x = [p[0] for p in itd["post_pellet_ne_1e19_m3"]]
    post_y = [p[1] * 1.0e19 for p in itd["post_pellet_ne_1e19_m3"]]

    grid = build_grid(N, sc["R_m"], sc["a_m"], sc["kappa"], rho_min=0.0)
    n_sep = 4.6e19
    n_pre = [interp_linear(pre_x, pre_y, r) if r >= pre_x[0] else pre_y[0] + 0.8e19 * (1.0 - (r / pre_x[0]) ** 2) for r in grid["rho_c"]]

    delta_raw = []
    for r in grid["rho_c"]:
        if post_x[0] <= r <= post_x[-1]:
            dn = max(0.0, interp_linear(post_x, post_y, r) - interp_linear(pre_x, pre_y, r))
        elif post_x[-1] < r < 1.0:
            dn_last = max(0.0, post_y[-1] - interp_linear(pre_x, pre_y, post_x[-1]))
            dn = dn_last * (1.0 - r) / (1.0 - post_x[-1])
        else:
            dn = 0.0
        delta_raw.append(dn)
    pel_particles = sum(delta_raw[i] * grid["dV"][i] for i in range(N))

    T_cyc = 0.5
    sigma_t = 0.012
    dt = T_cyc / steps
    pv = [math.exp(-0.5 * (((k + 0.5) * dt - 0.05) / sigma_t) ** 2) for k in range(steps)]
    p_norm = sum(pv) * dt
    pv = [v / p_norm for v in pv]
    return grid, n_sep, n_pre, delta_raw, pel_particles, T_cyc, sigma_t, dt, pv


def run_iter_picard3_audit(data_dir):
    """Reproduce the unconverged 3-pass Picard residual from the initial submission."""
    N, steps, n_cycles = 64, 100, 20
    grid, n_sep, n_pre, delta_raw, _, _, _, dt, pv = _setup_iter_inputs(data_dir, N, steps)
    out = {}
    for name, Dt, Rt, Rf in [("TEM_only", 0.35, 0.0, 0.0), ("coupled_TEM_plus_RMP", 0.35, 0.5, 2.0)]:
        params = {
            "D_neo": 0.02, "D_0": 0.25,
            "D_tem0": Dt, "RLn_crit": 4.0, "gamma_stiff": 1.5,
            "phi_inner": 0.05, "rho_tem_min": 0.70,
            "D_rmp_top": Rt, "rho_top": 0.93, "w_top": 0.015,
            "D_rmp_foot": Rf, "rho_foot": 0.985, "w_foot": 0.012,
        }
        n = list(n_pre)
        max_all = max_c19 = 0.0
        for cyc in range(n_cycles):
            for k in range(steps):
                sv = [delta_raw[i] * pv[k] for i in range(N)]
                n_old = list(n)
                for _ in range(3):
                    n_prev = list(n)
                    Df, Vf, _ = eval_D_V_tem_rmp(grid, n, n_sep, params)
                    lo, di, up, rb, _ = assemble_step(grid, Df, Vf, n_sep, sg=True)
                    n = step_be(n_old, dt, lo, di, up, rb, sv)
                rel = max(abs(n[i] - n_prev[i]) / max(1.0e15, n[i]) for i in range(N))
                if rel > max_all:
                    max_all = rel
                if cyc == n_cycles - 1 and rel > max_c19:
                    max_c19 = rel
        out[name] = {
            "max_last_pass_rel_all": round(max_all, 4),
            "max_last_pass_rel_cyc19": round(max_c19, 4),
        }
    return out


def run_iter_prediction(data_dir, N=64, steps=100, n_cycles=60, tol=1.0e-12, case_names=None):
    grid, n_sep, n_pre, delta_raw, pel_particles, T_cyc, sigma_t, dt, pv = _setup_iter_inputs(data_dir, N, steps)
    dr = grid["dr_m"]
    hs = [dr if i < N else 0.5 * dr for i in range(N + 1)]
    p_cont = 1.0 / T_cyc

    def run_mode(mode, D_tem0, D_rmp_top, D_rmp_foot):
        params = {
            "D_neo": 0.02, "D_0": 0.25,
            "D_tem0": D_tem0, "RLn_crit": 4.0, "gamma_stiff": 1.5,
            "phi_inner": 0.05, "rho_tem_min": 0.70,
            "D_rmp_top": D_rmp_top, "rho_top": 0.93, "w_top": 0.015,
            "D_rmp_foot": D_rmp_foot, "rho_foot": 0.985, "w_foot": 0.012,
        }
        n = list(n_pre)
        i_082 = min(i for i, r in enumerate(grid["rho_f"]) if r >= 0.82)
        i_093 = min(i for i, r in enumerate(grid["rho_f"]) if r >= 0.93)
        is_linear = (D_tem0 == 0.0)
        if is_linear:
            Df_lin, Vf_lin, _ = eval_D_V_tem_rmp(grid, n, n_sep, params)
            lo_l, di_l, up_l, rb_l, fc_l = assemble_step(grid, Df_lin, Vf_lin, n_sep, sg=True)
        max_res = 0.0
        max_it = 0
        nonconv = 0
        for cyc in range(n_cycles):
            if cyc == n_cycles - 1:
                s0_cyc = sum(n[i] * grid["dV"][i] for i in range(N))
                src_k = src_c = sink_k = sink_c = 0.0
                g_sum = [0.0] * (N + 1)
                n_sum = [0.0] * N
                g_alias_4 = [0.0] * (N + 1)
                g_sep_t = []
                g_093_t = []
                bal_max = 0.0
                max_rln_out = 0.0
                mean_rln_093 = 0.0
                mean_dtem_093 = 0.0
                max_dtem_093 = 0.0
                mean_dtem_frac_093 = 0.0
                max_dtem_frac_093 = 0.0
            for k in range(steps):
                pt = pv[k] if mode == "pulsed" else p_cont
                sv = [delta_raw[i] * pt for i in range(N)]
                n_old = list(n)
                if is_linear:
                    n = step_be(n_old, dt, lo_l, di_l, up_l, rb_l, sv)
                    Df = Df_lin
                    it_u, rn = 1, 0.0
                    g = compute_face_fluxes(fc_l, n, n_sep)
                else:
                    n, Df, rln_f, it_u, rn = newton_be_step(grid, n_old, dt, n_sep, sv, params, tol=tol)
                    if rn >= tol:
                        nonconv += 1
                    g = [0.0] * (N + 1)
                    for i in range(1, N):
                        g[i] = (Df[i] / hs[i]) * (n[i - 1] - n[i])
                    g[N] = (Df[N] / hs[N]) * (n[N - 1] - n_sep)
                if rn > max_res:
                    max_res = rn
                if it_u > max_it:
                    max_it = it_u
                if cyc == n_cycles - 1:
                    for i in range(N + 1):
                        g_sum[i] += g[i] / steps
                    for i in range(N):
                        n_sum[i] += n[i] / steps
                        src_k, src_c = kahan_add(src_k, src_c, dt * sv[i] * grid["dV"][i])
                    sink_k, sink_c = kahan_add(sink_k, sink_c, dt * g[N] * grid["S_f"][N])
                    if steps % 4 == 0 and (k + 1) % (steps // 4) == 0:
                        for i in range(N + 1):
                            g_alias_4[i] += g[i] / 4.0
                    lhs_b = sum(((n[i] - n_old[i]) / dt - sv[i]) * grid["dV"][i] for i in range(i_093))
                    rhs_b = -g[i_093] * grid["S_f"][i_093]
                    bal_max = max(bal_max, abs(lhs_b - rhs_b) / max(1.0, abs(rhs_b) + 1.0e18))
                    g_sep_t.append(g[N])
                    g_093_t.append(g[i_093])
                    if not is_linear:
                        for i in range(i_082, N + 1):
                            if rln_f[i] > max_rln_out:
                                max_rln_out = rln_f[i]
                        rho = grid["rho_f"][i_093]
                        drmp = D_rmp_top * math.exp(-0.5 * ((rho - 0.93) / 0.015) ** 2) + D_rmp_foot * math.exp(-0.5 * ((rho - 0.985) / 0.012) ** 2)
                        dtem = max(0.0, Df[i_093] - 0.27 - drmp)
                        mean_rln_093 += rln_f[i_093] / steps
                        mean_dtem_093 += dtem / steps
                        if dtem > max_dtem_093:
                            max_dtem_093 = dtem
                        frac_t = dtem / Df[i_093]
                        mean_dtem_frac_093 += frac_t / steps
                        if frac_t > max_dtem_frac_093:
                            max_dtem_frac_093 = frac_t
        s_end = sum(n[i] * grid["dV"][i] for i in range(N))
        cyc_bal_rel = (s_end - s0_cyc - src_k + sink_k) / max(1.0, src_k)
        out_over_pel = sink_k / src_k
        rec = {
            "n_ped_090_1e19": round(interp_linear(grid["rho_c"], n_sum, 0.90) / 1.0e19, 4),
            "n_core_1e19": round(n_sum[0] / 1.0e19, 4),
            "mean_Gamma_082_1e20": round(g_sum[i_082] / 1.0e20, 4),
            "mean_Gamma_093_1e20": round(g_sum[i_093] / 1.0e20, 4),
            "mean_Gamma_sep_1e20": round(g_sum[N] / 1.0e20, 4),
            "peak_Gamma_sep_1e20": round(max(g_sep_t) / 1.0e20, 4),
            "min_Gamma_sep_1e20": round(min(g_sep_t) / 1.0e20, 4),
            "peak_Gamma_093_1e20": round(max(g_093_t) / 1.0e20, 4),
            "alias_M4_Gamma_sep_1e20": round(g_alias_4[N] / 1.0e20, 4),
            "alias_M4_bias_pct": round(100.0 * (g_alias_4[N] - g_sum[N]) / max(1.0e10, g_sum[N]), 2),
            "out_over_pel_cyc": round(out_over_pel, 4),
            "cyc_bal_rel": float(f"{cyc_bal_rel:.3e}"),
            "inst_bal_rel_max": float(f"{bal_max:.3e}"),
            "max_newton_res": float(f"{max_res:.3e}"),
            "max_newton_it": max_it,
            "nonconverged_steps": nonconv,
        }
        if not is_linear:
            rec.update({
                "max_rln_out": round(max_rln_out, 3),
                "mean_rln_093": round(mean_rln_093, 3),
                "mean_dtem_093": round(mean_dtem_093, 3),
                "max_dtem_093": round(max_dtem_093, 3),
                "mean_dtem_frac_093": round(mean_dtem_frac_093, 3),
                "max_dtem_frac_093": round(max_dtem_frac_093, 3),
            })
        return rec

    specs = [
        ("baseline_D0", 0.0, 0.0, 0.0),
        ("TEM_only", 0.35, 0.0, 0.0),
        ("RMP_only", 0.0, 0.5, 2.0),
        ("coupled_TEM_plus_RMP", 0.35, 0.5, 2.0),
    ]
    if case_names is not None:
        specs = [s for s in specs if s[0] in case_names]
    rows = []
    for name, Dt, Rt, Rf in specs:
        p_res = run_mode("pulsed", Dt, Rt, Rf)
        c_res = run_mode("cont", Dt, Rt, Rf)
        rows.append({
            "case": name,
            "pulsed": p_res,
            "continuous": c_res,
            "pulsing_nped_penalty_pct": round(100.0 * (p_res["n_ped_090_1e19"] - c_res["n_ped_090_1e19"]) / c_res["n_ped_090_1e19"], 3),
            "pulsing_ncore_penalty_pct": round(100.0 * (p_res["n_core_1e19"] - c_res["n_core_1e19"]) / c_res["n_core_1e19"], 3),
        })
    return {
        "N": N,
        "steps_per_cycle": steps,
        "nonlinear_solver": f"analytic_tridiagonal_newton_tol_{tol:.0e}",
        "pellet_particles_per_pulse_1e21": round(pel_particles / 1.0e21, 3),
        "pellet_freq_Hz": 1.0 / T_cyc,
        "cycle_s": T_cyc,
        "n_cycles_spinup": n_cycles,
        "pulse_sigma_ms": sigma_t * 1000.0,
        "cases": rows,
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "data")
    res = {
        "mast_24743_validation": run_mast_validation(data_dir),
        "diiid_rmp_validation": run_diiid_rmp_validation(data_dir),
        "iter_15ma_prediction": run_iter_prediction(data_dir),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
