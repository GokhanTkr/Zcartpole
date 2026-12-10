"""Check 3D Furuta pendulum dynamics, conservation, LQR, and swing-up."""
import numpy as np
import pytest

from zcartpole import (DCMotor, RobustScenario, SystemConfig, ZNCartPole,
                       ZNFuruta, plan_swingup, run_system, save_animation,
                       select_robust_swingup, simulate)


def make_furuta(n, **kwargs):
    m = 0.1 * np.ones(n)
    l = 0.3 * np.ones(n)
    return ZNFuruta(m, l, arm_length=0.2, arm_inertia=0.015, u_max=15.0, **kwargs)


def _lagrangian_3d(model, phi, th, phi_dot, w):
    """Evaluate L = T - V directly from 3D arm + link kinematics."""
    L0 = model.arm_length
    er = np.array([np.cos(phi), np.sin(phi), 0.0])
    et = np.array([-np.sin(phi), np.cos(phi), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    er_dot = phi_dot * et
    et_dot = -phi_dot * er

    T = 0.5 * model.arm_inertia * phi_dot ** 2
    V = 0.0
    y_hinge = 0.0
    z_hinge = 0.0
    yd_hinge = 0.0
    zd_hinge = 0.0
    for i in range(model.n):
        s, c = np.sin(th[i]), np.cos(th[i])
        li = model.l[i]

        # Tip point mass
        y_tip = y_hinge + li * s
        z_tip = z_hinge + li * c
        yd_tip = yd_hinge + li * w[i] * c
        zd_tip = zd_hinge - li * w[i] * s
        v_tip = y_tip * et_dot + (L0 + 0.0) * er_dot + yd_tip * et + zd_tip * ez
        T += 0.5 * model.m[i] * float(v_tip @ v_tip)
        V += model.m[i] * model.g * z_tip

        # Rigid rod mass + transverse inertia
        rc = model.rod_com[i] * li
        y_rod = y_hinge + rc * s
        z_rod = z_hinge + rc * c
        yd_rod = yd_hinge + rc * w[i] * c
        zd_rod = zd_hinge - rc * w[i] * s
        v_rod = y_rod * et_dot + L0 * er_dot + yd_rod * et + zd_rod * ez
        T += 0.5 * model.rod_mass[i] * float(v_rod @ v_rod)
        T += 0.5 * model.rod_inertia[i] * (w[i] ** 2 + (phi_dot * s) ** 2)
        T += 0.5 * model.rod_axial_inertia[i] * (phi_dot * c) ** 2
        V += model.rod_mass[i] * model.g * z_rod

        y_hinge, z_hinge = y_tip, z_tip
        yd_hinge, zd_hinge = yd_tip, zd_tip
    return T - V


@pytest.mark.parametrize("n", [1, 2, 3])
def test_furuta_matches_3d_euler_lagrange(n):
    model = ZNFuruta(
        m=np.linspace(0.08, 0.12, n),
        l=np.linspace(0.25, 0.35, n),
        arm_length=0.22,
        arm_inertia=0.02,
        rod_mass=0.05,
        rod_com=0.45,
        rod_inertia=0.001,
        rod_axial_inertia=0.0004,
    )
    rng = np.random.default_rng(100 + n)
    for _ in range(5):
        phi = rng.uniform(-1.5, 1.5)
        th = rng.uniform(-np.pi, np.pi, n)
        phi_dot = rng.uniform(-3.0, 3.0)
        w = rng.uniform(-3.0, 3.0, n)
        zs = np.exp(1j * th)
        q_ddot = model.accel(zs, w, 0.0, phi_dot)

        eps = 1e-4

        def dL_dqdot(q, qd):
            out = np.empty(n + 1)
            for k in range(n + 1):
                dp = np.zeros(n + 1)
                dp[k] = eps
                out[k] = (_lagrangian_3d(model, q[0], q[1:], (qd + dp)[0], (qd + dp)[1:])
                          - _lagrangian_3d(model, q[0], q[1:], (qd - dp)[0], (qd - dp)[1:])) / (2 * eps)
            return out

        def dL_dq(q, qd):
            out = np.empty(n + 1)
            for k in range(n + 1):
                dq = np.zeros(n + 1)
                dq[k] = eps
                out[k] = (_lagrangian_3d(model, (q + dq)[0], (q + dq)[1:], qd[0], qd[1:])
                          - _lagrangian_3d(model, (q - dq)[0], (q - dq)[1:], qd[0], qd[1:])) / (2 * eps)
            return out

        q = np.r_[phi, th]
        qd = np.r_[phi_dot, w]
        lhs = (dL_dqdot(q + eps * qd, qd + eps * q_ddot)
               - dL_dqdot(q - eps * qd, qd - eps * q_ddot)) / (2 * eps)
        np.testing.assert_allclose(lhs - dL_dq(q, qd), 0.0, atol=1e-7)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_furuta_conservation_unit_modulus_and_rk4_order(n):
    m = make_furuta(n, rod_mass=0.04)
    rng = np.random.default_rng(20 + n)
    th0, w0 = rng.uniform(-2, 2, n), rng.uniform(-2, 2, n)
    sol = simulate(m, lambda t, s: 0.0, th0=th0, v0=1.2, w0=w0, t_max=2.0, dt=1e-3)
    E = np.array([m.total_energy(sol.y[:, i]) for i in range(sol.y.shape[1])])
    p = np.array([m.momentum(sol.y[:, i]) for i in range(sol.y.shape[1])])
    assert np.ptp(E) < 1e-5
    assert np.ptp(p) < 1e-5
    for i in range(n):
        mag = np.hypot(sol.y[2 + 3 * i], sol.y[3 + 3 * i])
        assert np.max(np.abs(mag - 1)) < 1e-12

    def drift(dt):
        s_dt = simulate(m, lambda t, s: 0.0, th0=th0, v0=1.2, w0=w0, t_max=1.0, dt=dt)
        return np.ptp([m.total_energy(s_dt.y[:, i]) for i in range(s_dt.y.shape[1])])

    assert drift(4e-3) / drift(2e-3) > 10


def test_furuta_symbolic_matches_numeric():
    ca = pytest.importorskip('casadi')
    from zcartpole.symbolic import symbolic_furuta_accel

    model = make_furuta(2, rod_mass=0.05, rod_inertia=0.002,
                        rod_axial_inertia=0.0006, arm_damping=0.02,
                        joint_damping=0.005, arm_coulomb=0.1,
                        coulomb_velocity=0.03)
    th = np.array([0.4, -0.7])
    w = np.array([1.1, -0.8])
    phi_dot, u = 1.5, 2.3
    actual = model.accel(np.exp(1j * th), w, u, phi_dot)
    sym = ca.Function('f', [], [symbolic_furuta_accel(
        model,
        [ca.DM(np.cos(a)) for a in th],
        [ca.DM(np.sin(a)) for a in th],
        [ca.DM(wi) for wi in w],
        ca.DM(u), ca.DM(phi_dot),
    )])
    np.testing.assert_allclose(np.asarray(sym()['o0']).ravel(), actual, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2])
def test_furuta_lqr_stabilizes_upright(n):
    m = make_furuta(n)
    A, B = m.linearize(m.top_state(), 0.0)
    dim = 2 + 2 * n
    assert np.all(np.linalg.eigvals(A - B @ m.K.reshape(1, dim)).real < 0)
    th0 = (0.05,) if n == 1 else (0.04, -0.03)
    sol = simulate(m, lambda t, s: m.lqr_control(s), th0=th0, t_max=5.0)
    for i in range(n):
        z_final = sol.y[2 + 3 * i, -1] + 1j * sol.y[3 + 3 * i, -1]
        assert abs(np.angle(z_final)) < 1e-2


def test_furuta_swingup_unlimited_and_cable_limited():
    pytest.importorskip('casadi')
    unlimited = make_furuta(1)
    plan_free = plan_swingup(unlimited, T=2.5, N=30, th0=(np.pi + 0.05,), seeds=(0,))
    assert plan_free.success, plan_free.attempts
    assert plan_free.x_max is None
    sol_free = plan_free.simulate_catch(unlimited, t_extra=2.0, dt=0.002)
    assert plan_free.evaluate_catch(unlimited, sol_free).success

    limited = make_furuta(1, phi_max=2.5)
    plan_lim = plan_swingup(limited, T=2.5, N=30, th0=(np.pi + 0.05,), seeds=(0,))
    assert plan_lim.success, plan_lim.attempts
    assert plan_lim.x_max == pytest.approx(2.5)
    assert np.max(np.abs(plan_lim.X[0])) <= 2.5 - 0.005 + 1e-5
    sol_lim = plan_lim.simulate_catch(limited, t_extra=2.0, dt=0.002)
    assert plan_lim.evaluate_catch(limited, sol_lim).success


def test_furuta_phi_max_validation():
    for bad in (0.0, -1.0, np.nan, True):
        with pytest.raises(ValueError, match='phi_max'):
            ZNFuruta([0.1], [0.3], phi_max=bad)
    for bad_ax in (-0.01, 0.005):
        with pytest.raises(ValueError, match='rod_axial_inertia'):
            ZNFuruta([0.1], [0.3], rod_mass=0.05, rod_inertia=0.001,
                     rod_axial_inertia=bad_ax)
    cart = ZNCartPole([0.1], [0.4])
    with pytest.raises(ValueError):
        plan_swingup(cart, x_max=None)


def test_dc_motor_rotary_mode_and_furuta_configs(tmp_path):
    rotary = DCMotor(0.4, 0.01, 0.05, 0.05, 5.0, None, 0.9, 24.0, 10.0,
                     rotor_inertia_kg_m2=1e-5)
    assert rotary.torque_per_amp == pytest.approx(0.9 * 5.0 * 0.05)
    assert rotary.max_torque_nm == pytest.approx(rotary.torque_per_amp * 10.0)
    assert rotary.reflected_inertia_kg_m2 == pytest.approx(1e-5 * 25.0)

    tf_cfg = {
        'schema_version': 1,
        'system_type': 'furuta',
        'name': 'furuta_tf',
        'arm': {
            'length_m': 0.2,
            'inertia_kg_m2': 0.015,
            'viscous_friction_nms_rad': 0.01,
            'coulomb_friction_nm': 0.0,
            'max_angle_rad': None,
        },
        'links': [
            {'length_m': 0.3, 'tip_mass_kg': 0.1, 'rod_mass_kg': 0.05,
             'rod_axial_inertia_kg_m2': 0.0002, 'joint_damping_nms_rad': 0.002},
        ],
        'motor': {
            'type': 'transfer_function',
            'command_to_torque': {'numerator': [5.0], 'denominator': [0.02, 1.0]},
            'command_unit': 'V',
            'command_min': -4.0,
            'command_max': 4.0,
            'torque_limit_nm': 15.0,
            'command_delay_s': 0.004,
        },
        'initial': {'angles_rad': [0.05], 'arm_angle_rad': 0.02},
        'simulation': {'mode': 'balance', 'dt_s': 0.002, 'duration_s': 1.5},
    }
    res_tf = run_system(SystemConfig.from_dict(tf_cfg), tmp_path / 'tf')
    assert res_tf.status == 'caught'
    assert res_tf.summary['system_type'] == 'furuta'
    assert 'peak_applied_torque_nm' in res_tf.summary['simulation']
    import csv
    with (tmp_path / 'tf' / 'trajectory.csv').open(newline='', encoding='utf-8') as f:
        header = next(csv.reader(f))
    assert {'arm_angle_rad', 'link_1_tip_z_m', 'applied_torque_nm',
            'requested_torque_nm', 'arm_friction_torque_nm'} <= set(header)

    dc_cfg = {
        'schema_version': 1,
        'system_type': 'furuta',
        'arm': {'length_m': 0.2, 'inertia_kg_m2': 0.015, 'max_angle_rad': 2.5},
        'links': [{'length_m': 0.3, 'tip_mass_kg': 0.1}],
        'motor': {
            'type': 'dc',
            'resistance_ohm': 0.4,
            'inductance_h': 0.01,
            'torque_constant_nm_a': 0.05,
            'back_emf_constant_vs_rad': 0.05,
            'gear_ratio': 5.0,
            'efficiency': 0.9,
            'voltage_limit_v': 24.0,
            'current_limit_a': 10.0,
            'rotor_inertia_kg_m2': 1e-5,
            'command_delay_s': 0.002,
        },
        'initial': {'angles_rad': [0.04]},
        'simulation': {'mode': 'balance', 'dt_s': 0.002, 'duration_s': 0.8},
    }
    cfg_dc = SystemConfig.from_dict(dc_cfg)
    assert cfg_dc.build_model().arm_inertia == pytest.approx(0.015 + 1e-5 * 25.0)
    res_dc = run_system(cfg_dc, tmp_path / 'dc')
    assert res_dc.status in ('caught', 'missed_catch')
    assert res_dc.summary['motor_model'] == 'dc_electrical_with_gearing'

    lim_cfg = dict(tf_cfg)
    lim_cfg['arm'] = {'length_m': 0.2, 'inertia_kg_m2': 0.015, 'max_angle_rad': 0.03}
    lim_cfg['initial'] = {'angles_rad': [0.2], 'arm_angle_rad': 0.025}
    lim_cfg['simulation'] = {'mode': 'balance', 'dt_s': 0.002, 'duration_s': 1.0}
    res_lim = run_system(SystemConfig.from_dict(lim_cfg), tmp_path / 'lim')
    assert res_lim.status == 'limit_violation'
    assert res_lim.summary['simulation']['first_limit_violation_s'] is not None


def test_furuta_3d_animation_and_robustness(tmp_path):
    pytest.importorskip('matplotlib')
    pillow = pytest.importorskip('PIL.Image')
    model = make_furuta(1, phi_max=2.5)
    sol = simulate(model, lambda t, s: model.lqr_control(s),
                   th0=(0.06,), t_max=0.3, dt=0.01)
    gif = save_animation(model, sol, tmp_path / 'furuta.gif', fps=10, x_limit=2.5)
    with pillow.open(gif) as im:
        assert im.n_frames >= 2

    ca = pytest.importorskip('casadi')
    assert ca is not None
    chosen = select_robust_swingup(
        model, [RobustScenario('nominal', model)],
        [{'T': 2.5, 'cart_margin': 0.01, 'seeds': (0,)}],
        N=30, th0=(np.pi + 0.05,), dt=0.002, t_extra=2.0,
    )
    assert chosen.success and chosen.plan is not None
    assert chosen.plan.x_max == pytest.approx(2.5)
