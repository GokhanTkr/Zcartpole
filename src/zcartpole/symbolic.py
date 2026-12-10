"""CasADi dynamics shared by the angle and complex-z collocation methods."""


def _link_rhs(model, cs, ss, ws):
    """Return symbolic gravity, link-link Coriolis, and joint damping terms."""
    n, A, l = model.n, model.A, model.l
    out = []
    for i in range(1, n + 1):
        Fi = A[i - 1] * model.g * l[i - 1] * ss[i - 1]
        for j in range(i + 1, n + 1):
            rs = ss[i - 1] * cs[j - 1] - cs[i - 1] * ss[j - 1]
            Fi -= A[j - 1] * l[i - 1] * l[j - 1] * ws[j - 1] ** 2 * rs
        for j in range(1, i):
            rs = ss[j - 1] * cs[i - 1] - cs[j - 1] * ss[i - 1]
            Fi += A[i - 1] * l[j - 1] * l[i - 1] * ws[j - 1] ** 2 * rs
        Fi -= model.joint_damping[i - 1] * (ws[i - 1] - (ws[i - 2] if i > 1 else 0))
        if i < n:
            Fi += model.joint_damping[i] * (ws[i] - ws[i - 1])
        out.append(Fi)
    return out


def symbolic_accel(model, cs, ss, ws, u, v):
    """Return [cart acceleration, absolute link angular accelerations]."""
    import casadi as ca

    n, A, D, l = model.n, model.A, model.D, model.l
    Mrows = [[0] * (n + 1) for _ in range(n + 1)]
    Mrows[0][0] = model.M + model.S_total[0]
    for i in range(1, n + 1):
        Mrows[0][i] = Mrows[i][0] = A[i - 1] * l[i - 1] * cs[i - 1]
        Mrows[i][i] = D[i - 1] * l[i - 1] ** 2 + model.rod_inertia[i - 1]
        for j in range(i + 1, n + 1):
            rc = cs[i - 1] * cs[j - 1] + ss[i - 1] * ss[j - 1]
            Mrows[i][j] = Mrows[j][i] = A[j - 1] * l[i - 1] * l[j - 1] * rc
    Mm = ca.vertcat(*[ca.horzcat(*row) for row in Mrows])

    F0 = (u - model.cart_damping * v
          - model.cart_coulomb * ca.tanh(v / model.coulomb_velocity)) + sum(
        A[i] * l[i] * ws[i] ** 2 * ss[i] for i in range(n))
    F = [F0] + _link_rhs(model, cs, ss, ws)
    return ca.solve(Mm, ca.vertcat(*F))


def symbolic_furuta_accel(model, cs, ss, ws, u, phi_dot):
    """Return [arm angular acceleration, absolute link angular accelerations]."""
    import casadi as ca

    n, A, D, l, L0 = model.n, model.A, model.D, model.l, model.arm_length
    C = model.C_mat
    Mrows = [[0] * (n + 1) for _ in range(n + 1)]
    m00 = model._base_arm_inertia
    for i in range(n):
        for j in range(n):
            m00 = m00 + C[i, j] * ss[i] * ss[j]
    Mrows[0][0] = m00
    for i in range(1, n + 1):
        Mrows[0][i] = Mrows[i][0] = A[i - 1] * L0 * l[i - 1] * cs[i - 1]
        Mrows[i][i] = D[i - 1] * l[i - 1] ** 2 + model.rod_inertia[i - 1]
        for j in range(i + 1, n + 1):
            rc = cs[i - 1] * cs[j - 1] + ss[i - 1] * ss[j - 1]
            Mrows[i][j] = Mrows[j][i] = A[j - 1] * l[i - 1] * l[j - 1] * rc
    Mm = ca.vertcat(*[ca.horzcat(*row) for row in Mrows])

    s_vec = [sum(C[i, j] * ss[j] for j in range(n)) for i in range(n)]
    F0 = (u - model.arm_damping * phi_dot
          - model.arm_coulomb * ca.tanh(phi_dot / model.coulomb_velocity)
          + sum(A[i] * L0 * l[i] * ws[i] ** 2 * ss[i] for i in range(n))
          - 2 * phi_dot * sum(s_vec[i] * cs[i] * ws[i] for i in range(n)))
    link_f = _link_rhs(model, cs, ss, ws)
    for i in range(n):
        link_f[i] = link_f[i] + phi_dot ** 2 * cs[i] * s_vec[i]
    return ca.solve(Mm, ca.vertcat(F0, *link_f))
