"""Mechanical model for a rotary arm and any number of serial pendulum links.

Link angles use unit complex states in the vertical plane perpendicular to the
arm. The stepper updates them on the circle."""
import numpy as np

from .core import _SerialPendulum, _load_backend, _per_link


class ZNFuruta(_SerialPendulum):
    def __init__(self, m, l, arm_length=0.2, arm_inertia=0.01, g=9.81,
                 u_max=10.0, Q=None, R=None,
                 rod_mass=None, rod_com=0.5, rod_inertia=None,
                 rod_axial_inertia=0.0, arm_damping=0.0, joint_damping=0.0,
                 arm_coulomb=0.0, coulomb_velocity=0.01,
                 phi_max=None, backend='auto'):
        """Serial 3D Furuta pendulum with endpoint masses and optional rigid rods.

        The rotary arm rotates horizontally through ``phi`` with optional
        cable/stop bound ``phi_max``. Link angles ``theta_i`` are absolute
        from upward vertical in the plane perpendicular to the arm.
        ``rod_axial_inertia`` is each link's spin inertia about its own axis
        (bounded by ``2 * rod_inertia`` for any physical rigid body).
        """
        if (isinstance(arm_length, bool) or isinstance(arm_inertia, bool)
            or isinstance(arm_damping, bool) or isinstance(arm_coulomb, bool)
            or not np.isfinite(arm_length) or arm_length <= 0
            or not np.isfinite(arm_inertia) or arm_inertia <= 0
            or not np.isfinite(arm_damping) or arm_damping < 0
            or not np.isfinite(arm_coulomb) or arm_coulomb < 0):
            raise ValueError('Arm length, inertia and damping must be physical')
        if phi_max is not None:
            if isinstance(phi_max, bool) or not np.isfinite(phi_max) or phi_max <= 0:
                raise ValueError('phi_max must be None or a finite positive angle')
            phi_max = float(phi_max)
        self.arm_length = float(arm_length)
        self.arm_inertia = float(arm_inertia)
        self.arm_damping = float(arm_damping)
        self.arm_coulomb = float(arm_coulomb)
        self.phi_max = phi_max
        self._fast_core, self.backend = _load_backend(backend)
        self._init_pendulum(m, l, g, u_max, Q, R,
                            rod_mass, rod_com, rod_inertia,
                            joint_damping, coulomb_velocity)
        axial = _per_link(rod_axial_inertia, self.n, 'rod_axial_inertia')
        if np.any(axial < 0) or np.any(axial > 2.0 * self.rod_inertia + 1e-12):
            raise ValueError('rod_axial_inertia must lie in [0, 2*rod_inertia]')
        self.rod_axial_inertia = axial
        self._base_arm_inertia = (
            self.arm_inertia
            + float(self.S_total[0]) * self.arm_length ** 2
            + float(np.sum(axial))
        )
        n = self.n
        C = np.zeros((n, n))
        for i in range(n):
            C[i, i] = self.D[i] * self.l[i] ** 2 + self.rod_inertia[i] - axial[i]
            for j in range(i + 1, n):
                C[i, j] = C[j, i] = self.A[j] * self.l[i] * self.l[j]
        self.C_mat = C
        self._fast_scalars = np.array([
            self.arm_length, self._base_arm_inertia, self.g,
            self.arm_damping, self.arm_coulomb, self.coulomb_velocity,
        ], dtype=float)
        self.K, self.P = self.design_lqr()

    def mass_matrix(self, zs):
        n, A, D, l, L0 = self.n, self.A, self.D, self.l, self.arm_length
        ss = zs.imag
        Mm = np.zeros((n + 1, n + 1))
        Mm[0, 0] = self._base_arm_inertia + float(ss @ self.C_mat @ ss)
        for i in range(1, n + 1):
            Mm[0, i] = Mm[i, 0] = A[i - 1] * L0 * l[i - 1] * zs[i - 1].real
            Mm[i, i] = D[i - 1] * l[i - 1] ** 2 + self.rod_inertia[i - 1]
            for j in range(i + 1, n + 1):
                r = zs[i - 1] * np.conj(zs[j - 1])
                Mm[i, j] = Mm[j, i] = A[j - 1] * l[i - 1] * l[j - 1] * r.real
        return Mm

    def rhs_forces(self, zs, ws, u, v=0.0):
        n, A, l = self.n, self.A, self.l
        cs, ss = zs.real, zs.imag
        s_vec = self.C_mat @ ss
        F = np.zeros(n + 1)
        F[0] = (u - self.arm_damping * v
                - self.arm_coulomb * np.tanh(v / self.coulomb_velocity)
                + float(np.sum(A * self.arm_length * l * ws ** 2 * ss))
                - 2.0 * v * float(np.sum(s_vec * cs * ws)))
        self._link_rhs_terms(zs, ws, F)
        F[1:] += (v ** 2) * cs * s_vec
        return F

    def accel(self, zs, ws, u, v=0.0):
        """[phi_ddot, w1_dot, ..., wn_dot]"""
        if self._fast_core is not None:
            return self._fast_core.furuta_accel(
                np.asarray(zs, dtype=np.complex128),
                np.asarray(ws, dtype=float), float(u), float(v),
                self._fast_scalars, self.A, self.D, self.l,
                self.rod_inertia, self.joint_damping, self.C_mat)
        return super().accel(zs, ws, u, v)

    def step(self, s, u, h):
        """Advance one zero-order-held torque step with exponential-map RK4."""
        if self._fast_core is not None:
            return self._fast_core.furuta_step(
                np.asarray(s, dtype=float), float(u), float(h),
                self._fast_scalars, self.A, self.D, self.l,
                self.rod_inertia, self.joint_damping, self.C_mat)
        return super().step(s, u, h)
