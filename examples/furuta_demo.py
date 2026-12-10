"""Furuta pendulum swing-up, DC motor simulation, and 3D GIF demo.

Run from the repository root even without installing the package:
  python examples/furuta_demo.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zcartpole import (SystemConfig, ZNFuruta, plan_swingup, run_system,
                       save_animation)


def _next_output_dir(base_name):
    candidate = ROOT / base_name
    if not candidate.exists():
        return candidate
    index = 2
    while (ROOT / f'{base_name}_{index}').exists():
        index += 1
    return ROOT / f'{base_name}_{index}'


def main():
    # 1) Python API: ideal-torque swing-up + TVLQR catch + 3D GIF
    model = ZNFuruta(
        m=[0.08],
        l=[0.30],
        arm_length=0.20,
        arm_inertia=0.015,
        rod_mass=[0.04],
        rod_axial_inertia=[0.0001],
        arm_damping=0.01,
        joint_damping=[0.002],
        u_max=15.0,
        phi_max=2.5,
    )
    plan = plan_swingup(model, T=2.5, N=50, th0=[np.pi + 0.05], seeds=(0, 1))
    print('Plan:', plan.success, '| J:', plan.J, '| windings:', plan.windings)
    if not plan.success:
        raise SystemExit(plan.message)

    sol = plan.simulate_catch(model, t_extra=2.0, dt=0.002)
    report = plan.evaluate_catch(model, sol)
    print('Catch:', report.success, '| max |phi|:', round(report.max_cart, 4),
          'rad | max |tau|:', round(report.max_force, 4), 'Nm')

    gif_path = save_animation(model, sol, ROOT / 'furuta_swingup.gif',
                              fps=20, x_limit=model.phi_max)
    print('3D GIF saved:', gif_path)

    # 2) Configured engineering run: DC motor + gearing + rotor inertia + delay
    config = SystemConfig.from_dict({
        'schema_version': 1,
        'system_type': 'furuta',
        'name': 'furuta_dc_swingup',
        'arm': {
            'length_m': 0.20,
            'inertia_kg_m2': 0.015,
            'viscous_friction_nms_rad': 0.01,
            'max_angle_rad': 2.5,
        },
        'links': [
            {
                'length_m': 0.30,
                'tip_mass_kg': 0.08,
                'rod_mass_kg': 0.04,
                'rod_axial_inertia_kg_m2': 0.0001,
                'joint_damping_nms_rad': 0.002,
            }
        ],
        'motor': {
            'type': 'dc',
            'resistance_ohm': 0.4,
            'inductance_h': 0.01,
            'torque_constant_nm_a': 0.05,
            'back_emf_constant_vs_rad': 0.05,
            'gear_ratio': 6.0,
            'efficiency': 0.9,
            'voltage_limit_v': 24.0,
            'current_limit_a': 12.0,
            'rotor_inertia_kg_m2': 1e-5,
            'command_delay_s': 0.004,
        },
        'initial': {'angles_rad': [np.pi + 0.05]},
        'simulation': {
            'mode': 'swingup',
            'dt_s': 0.002,
            'plan_duration_s': 2.5,
            'plan_nodes': 50,
            'catch_extra_s': 2.0,
            'animation': True,
        },
    })
    out_dir = _next_output_dir('furuta_dc_run')
    result = run_system(config, out_dir)
    print('Runner status:', result.status)
    print('Output dir:', result.output_dir)
    print('Simulation summary:', result.summary['simulation'])


if __name__ == '__main__':
    main()
