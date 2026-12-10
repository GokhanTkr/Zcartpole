"""Validated, versioned JSON description of a cart or Furuta serial pendulum."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from .core import ZNCartPole
from .dc_motor import DCMotor
from .furuta import ZNFuruta
from .linear_actuator import LinearActuator


def _object(value, path, allowed, required=()):
    if not isinstance(value, dict):
        raise ValueError(f'{path} must be an object')
    unknown, missing = set(value)-set(allowed), set(required)-set(value)
    if unknown or missing:
        raise ValueError(f'{path}: unknown {sorted(unknown)}, missing {sorted(missing)}')
    return value


def _number(value, path, *, lower=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
        not np.isfinite(value) or (lower is not None and
        (value <= lower if strict else value < lower))
    ):
        raise ValueError(f'{path} must be finite and '
                         f'{">" if strict else ">="} {lower}' if lower is not None
                         else f'{path} must be a finite number')
    return float(value)


def _array(values, path, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f'{path} must be an array of length {count}')
    return tuple(_number(x, f'{path}[{i}]') for i, x in enumerate(values))


def _coefficients(values, path):
    if not isinstance(values, list) or not values:
        raise ValueError(f'{path} must be a nonempty coefficient array')
    return [_number(x, f'{path}[{i}]') for i, x in enumerate(values)]


def _tf_object(value, path):
    d = _object(value, path, ('numerator', 'denominator'),
                ('numerator', 'denominator'))
    return dict(numerator=_coefficients(d['numerator'], path+'.numerator'),
                denominator=_coefficients(d['denominator'], path+'.denominator'))


def _parse_links(links, *, allow_axial=False):
    if not isinstance(links, list) or not links:
        raise ValueError('links must be a nonempty array')
    allowed = ('length_m', 'tip_mass_kg', 'rod_mass_kg',
               'rod_com_fraction', 'rod_inertia_kg_m2',
               'joint_damping_nms_rad')
    if allow_axial:
        allowed += ('rod_axial_inertia_kg_m2',)
    clean_links = []
    for i, link in enumerate(links):
        label = f'links[{i}]'
        _object(link, label, allowed, ('length_m', 'tip_mass_kg'))
        length = _number(link['length_m'], f'{label}.length_m', lower=0, strict=True)
        tip = _number(link['tip_mass_kg'], f'{label}.tip_mass_kg', lower=0)
        rod = _number(link.get('rod_mass_kg', 0), f'{label}.rod_mass_kg', lower=0)
        if tip + rod <= 0:
            raise ValueError(f'{label} requires positive total mass')
        com = _number(link.get('rod_com_fraction', .5),
                      f'{label}.rod_com_fraction', lower=0)
        if com > 1:
            raise ValueError(f'{label}.rod_com_fraction must be <= 1')
        inertia = _number(link.get('rod_inertia_kg_m2', rod*length**2/12),
                          f'{label}.rod_inertia_kg_m2', lower=0)
        damping = _number(link.get('joint_damping_nms_rad', 0),
                          f'{label}.joint_damping_nms_rad', lower=0)
        entry = dict(length_m=length, tip_mass_kg=tip,
                     rod_mass_kg=rod, rod_com_fraction=com,
                     rod_inertia_kg_m2=inertia,
                     joint_damping_nms_rad=damping)
        if allow_axial:
            axial = _number(link.get('rod_axial_inertia_kg_m2', 0),
                            f'{label}.rod_axial_inertia_kg_m2', lower=0)
            if axial > 2.0 * inertia + 1e-12:
                raise ValueError(
                    f'{label}.rod_axial_inertia_kg_m2 must be <= 2*rod_inertia_kg_m2'
                )
            entry['rod_axial_inertia_kg_m2'] = axial
        clean_links.append(entry)
    return clean_links


def _pick_alias(mapping, primary, alias, path):
    if primary in mapping and alias in mapping:
        raise ValueError(f'{path}: specify either {primary} or {alias}, not both')
    if primary in mapping:
        return primary, mapping[primary]
    if alias in mapping:
        return alias, mapping[alias]
    return None, None


@dataclass(frozen=True)
class SystemConfig:
    """Physical model, actuator, initial state and run settings in SI units."""
    data: dict

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    @classmethod
    def from_dict(cls, source):
        if not isinstance(source, dict):
            raise ValueError('config must be an object')
        system_type = source.get('system_type', 'cartpole')
        if system_type not in ('cartpole', 'furuta'):
            raise ValueError('system_type must be cartpole or furuta')
        is_furuta = system_type == 'furuta'
        if is_furuta:
            root = _object(source, 'config',
                           ('schema_version', 'system_type', 'name', 'arm',
                            'links', 'motor', 'initial', 'simulation',
                            'gravity_m_s2', 'lqr'),
                           ('schema_version', 'system_type', 'arm', 'links',
                            'motor', 'initial', 'simulation'))
        else:
            root = _object(source, 'config',
                           ('schema_version', 'system_type', 'name', 'rail',
                            'cart', 'links', 'motor', 'initial', 'simulation',
                            'gravity_m_s2', 'lqr'),
                           ('schema_version', 'rail', 'cart', 'links', 'motor',
                            'initial', 'simulation'))
        if type(root['schema_version']) is not int or root['schema_version'] != 1:
            raise ValueError('schema_version must be 1')
        name = root.get('name', 'furuta' if is_furuta else 'cartpole')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('name must be nonempty text')

        if is_furuta:
            arm = _object(root['arm'], 'arm',
                          ('length_m', 'inertia_kg_m2',
                           'viscous_friction_nms_rad', 'coulomb_friction_nm',
                           'coulomb_smoothing_speed_rad_s', 'max_angle_rad'),
                          ('length_m', 'inertia_kg_m2'))
            arm_length = _number(arm['length_m'], 'arm.length_m', lower=0, strict=True)
            arm_inertia = _number(arm['inertia_kg_m2'], 'arm.inertia_kg_m2', lower=0, strict=True)
            viscous = _number(arm.get('viscous_friction_nms_rad', 0),
                              'arm.viscous_friction_nms_rad', lower=0)
            coulomb = _number(arm.get('coulomb_friction_nm', 0),
                              'arm.coulomb_friction_nm', lower=0)
            smoothing = _number(arm.get('coulomb_smoothing_speed_rad_s', .01),
                                'arm.coulomb_smoothing_speed_rad_s', lower=0, strict=True)
            raw_limit = arm.get('max_angle_rad')
            half = (_number(raw_limit, 'arm.max_angle_rad', lower=0, strict=True)
                    if raw_limit is not None else None)
        else:
            rail = _object(root['rail'], 'rail', ('half_travel_m',), ('half_travel_m',))
            half = _number(rail['half_travel_m'], 'rail.half_travel_m', lower=0, strict=True)
            cart = _object(root['cart'], 'cart',
                           ('mass_kg', 'viscous_friction_ns_m', 'coulomb_friction_n',
                            'coulomb_smoothing_speed_m_s'), ('mass_kg',))
            mass = _number(cart['mass_kg'], 'cart.mass_kg', lower=0, strict=True)
            viscous = _number(cart.get('viscous_friction_ns_m', 0),
                              'cart.viscous_friction_ns_m', lower=0)
            coulomb = _number(cart.get('coulomb_friction_n', 0),
                              'cart.coulomb_friction_n', lower=0)
            smoothing = _number(cart.get('coulomb_smoothing_speed_m_s', .01),
                                'cart.coulomb_smoothing_speed_m_s', lower=0,
                                strict=True)

        clean_links = _parse_links(root['links'], allow_axial=is_furuta)
        n = len(clean_links)

        motor = root['motor']
        if not isinstance(motor, dict):
            raise ValueError('motor must be an object')
        default_lag = 'torque_lag' if is_furuta else 'force_lag'
        motor_type = motor.get('type', default_lag)
        if motor_type in ('force_lag', 'torque_lag'):
            if motor_type == 'torque_lag' and not is_furuta:
                raise ValueError('torque_lag requires system_type=furuta')
            limit_key = 'max_torque_nm' if (is_furuta and motor_type == 'torque_lag') else 'max_force_n'
            allowed_lag = ('type', limit_key, 'time_constant_s', 'command_delay_s')
            if is_furuta and motor_type == 'force_lag':
                allowed_lag = ('type', 'max_force_n', 'max_torque_nm',
                               'time_constant_s', 'command_delay_s')
                used_key, raw_max = _pick_alias(motor, 'max_torque_nm', 'max_force_n', 'motor')
                if used_key is None:
                    raise ValueError('motor: missing [\'max_torque_nm\']')
                _object(motor, 'motor', allowed_lag)
            else:
                _object(motor, 'motor', allowed_lag, (limit_key,))
                used_key, raw_max = limit_key, motor[limit_key]
            max_effort = _number(raw_max, f'motor.{used_key}', lower=0, strict=True)
            tau = _number(motor.get('time_constant_s', 0),
                          'motor.time_constant_s', lower=0)
            delay = _number(motor.get('command_delay_s', 0),
                            'motor.command_delay_s', lower=0)
            clean_motor = dict(type=motor_type, **{used_key: max_effort},
                               time_constant_s=tau, command_delay_s=delay)
        elif motor_type == 'dc':
            req_fields = ('resistance_ohm', 'inductance_h',
                          'torque_constant_nm_a', 'back_emf_constant_vs_rad',
                          'gear_ratio', 'efficiency',
                          'voltage_limit_v', 'current_limit_a')
            if not is_furuta:
                req_fields = req_fields + ('wheel_radius_m',)
            opt_fields = ('command_delay_s', 'current_loop_gain_ohm',
                          'rotor_inertia_kg_m2') + (('wheel_radius_m',) if is_furuta else ())
            _object(motor, 'motor', ('type', *opt_fields, *req_fields), req_fields)
            clean_motor = dict(type='dc')
            for field in req_fields:
                clean_motor[field] = _number(motor[field], f'motor.{field}',
                                             lower=0, strict=True)
            if is_furuta:
                wr = motor.get('wheel_radius_m')
                clean_motor['wheel_radius_m'] = (
                    _number(wr, 'motor.wheel_radius_m', lower=0, strict=True)
                    if wr is not None else None
                )
            for field in ('current_loop_gain_ohm', 'rotor_inertia_kg_m2',
                          'command_delay_s'):
                clean_motor[field] = _number(motor.get(field, 0),
                                             f'motor.{field}', lower=0)
            DCMotor(**{k: v for k, v in clean_motor.items()
                       if k not in ('type', 'command_delay_s')})
            delay = clean_motor['command_delay_s']
        elif motor_type in ('transfer_function', 'identified_first_order',
                            'state_space'):
            limit_keys = ('torque_limit_nm', 'force_limit_n') if is_furuta else ('force_limit_n',)
            common = ('type', 'command_unit', 'command_min', 'command_max',
                      'command_delay_s', 'tracking_horizon_s', *limit_keys)
            if motor_type == 'transfer_function':
                tf_keys = (('command_to_torque', 'velocity_to_torque',
                            'command_to_force', 'velocity_to_force')
                           if is_furuta else ('command_to_force', 'velocity_to_force'))
                fields = tf_keys
            elif motor_type == 'identified_first_order':
                fields = (('gain_nm_per_command', 'velocity_gain_nms_rad',
                           'gain_n_per_command', 'velocity_gain_ns_m',
                           'time_constant_s')
                          if is_furuta else
                          ('gain_n_per_command', 'time_constant_s', 'velocity_gain_ns_m'))
            else:
                fields = (('A', 'B_command', 'B_velocity', 'C_torque', 'C_force',
                           'D_command', 'D_velocity')
                          if is_furuta else
                          ('A', 'B_command', 'B_velocity', 'C_force',
                           'D_command', 'D_velocity'))
            _object(motor, 'motor', common + fields, ('command_min', 'command_max'))
            unit = motor.get('command_unit', 'command')
            if not isinstance(unit, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', unit):
                raise ValueError('motor.command_unit must be a simple unit label')
            clean_motor = dict(type=motor_type, command_unit=unit)
            if is_furuta:
                lim_key, lim_val = _pick_alias(motor, 'torque_limit_nm', 'force_limit_n', 'motor')
                if lim_key is None:
                    raise ValueError('motor: missing torque_limit_nm')
                clean_motor[lim_key] = _number(lim_val, 'motor.'+lim_key)
            else:
                if 'force_limit_n' not in motor:
                    raise ValueError("motor: missing ['force_limit_n']")
                clean_motor['force_limit_n'] = _number(motor['force_limit_n'], 'motor.force_limit_n')
            for key in ('command_min', 'command_max', 'command_delay_s', 'tracking_horizon_s'):
                clean_motor[key] = _number(
                    motor.get(key, 0 if key == 'command_delay_s'
                              else .002 if key == 'tracking_horizon_s'
                              else motor[key]), 'motor.'+key)
            delay = clean_motor['command_delay_s']
            if motor_type == 'transfer_function':
                if is_furuta:
                    ck, cv = _pick_alias(motor, 'command_to_torque', 'command_to_force', 'motor')
                    if ck is None:
                        raise ValueError('motor: missing command_to_torque')
                    vk, vv = _pick_alias(motor, 'velocity_to_torque', 'velocity_to_force', 'motor')
                    vk = vk or 'velocity_to_torque'
                    vv = {'numerator': [0], 'denominator': [1]} if vv is None else vv
                else:
                    if 'command_to_force' not in motor:
                        raise ValueError("motor: missing ['command_to_force']")
                    ck, cv = 'command_to_force', motor['command_to_force']
                    vk, vv = 'velocity_to_force', motor.get('velocity_to_force',
                                                            {'numerator': [0], 'denominator': [1]})
                clean_motor[ck] = _tf_object(cv, f'motor.{ck}')
                clean_motor[vk] = _tf_object(vv, f'motor.{vk}')
            elif motor_type == 'identified_first_order':
                if is_furuta:
                    gk, gv = _pick_alias(motor, 'gain_nm_per_command', 'gain_n_per_command', 'motor')
                    if gk is None or 'time_constant_s' not in motor:
                        raise ValueError('motor: missing gain_nm_per_command or time_constant_s')
                    vgk, vgv = _pick_alias(motor, 'velocity_gain_nms_rad', 'velocity_gain_ns_m', 'motor')
                    vgk = vgk or 'velocity_gain_nms_rad'
                    vgv = 0 if vgv is None else vgv
                else:
                    if 'gain_n_per_command' not in motor or 'time_constant_s' not in motor:
                        raise ValueError("motor: missing gain_n_per_command or time_constant_s")
                    gk, gv = 'gain_n_per_command', motor['gain_n_per_command']
                    vgk, vgv = 'velocity_gain_ns_m', motor.get('velocity_gain_ns_m', 0)
                clean_motor[gk] = _number(gv, f'motor.{gk}')
                clean_motor['time_constant_s'] = _number(
                    motor['time_constant_s'], 'motor.time_constant_s',
                    lower=0, strict=True)
                clean_motor[vgk] = _number(vgv, f'motor.{vgk}')
            else:
                if 'A' not in motor or 'B_command' not in motor:
                    raise ValueError('motor: missing A or B_command')
                if is_furuta:
                    ck, cv = _pick_alias(motor, 'C_torque', 'C_force', 'motor')
                    if ck is None:
                        raise ValueError('motor: missing C_torque')
                else:
                    if 'C_force' not in motor:
                        raise ValueError("motor: missing ['C_force']")
                    ck, cv = 'C_force', motor['C_force']
                clean_motor['A'] = motor['A']
                clean_motor['B_command'] = motor['B_command']
                if 'B_velocity' in motor:
                    clean_motor['B_velocity'] = motor['B_velocity']
                else:
                    n_state = len(motor['A']) if isinstance(motor['A'], list) else 0
                    clean_motor['B_velocity'] = [0.0] * n_state
                clean_motor[ck] = cv
                for key in ('D_command', 'D_velocity'):
                    clean_motor[key] = _number(motor.get(key, 0), 'motor.'+key)
            # Build once here to reject improper transfers or invalid matrices.
            temporary = cls.__new__(cls)
            object.__setattr__(temporary, 'data', {'motor': clean_motor})
            temporary.build_motor()
        else:
            raise ValueError('motor.type must be force_lag, torque_lag, dc, '
                             'transfer_function, identified_first_order or state_space')

        if is_furuta:
            init_allowed = ('angles_rad', 'angular_velocities_rad_s',
                            'arm_angle_rad', 'arm_velocity_rad_s',
                            'motor_current_a', 'actuator_state')
            pos_key, vel_key = 'arm_angle_rad', 'arm_velocity_rad_s'
        else:
            init_allowed = ('angles_rad', 'angular_velocities_rad_s',
                            'cart_position_m', 'cart_velocity_m_s',
                            'motor_current_a', 'actuator_state')
            pos_key, vel_key = 'cart_position_m', 'cart_velocity_m_s'
        initial = _object(root['initial'], 'initial', init_allowed, ('angles_rad',))
        angles = _array(initial['angles_rad'], 'initial.angles_rad', n)
        omegas = _array(initial.get('angular_velocities_rad_s', [0]*n),
                        'initial.angular_velocities_rad_s', n)
        x0 = _number(initial.get(pos_key, 0), f'initial.{pos_key}')
        v0 = _number(initial.get(vel_key, 0), f'initial.{vel_key}')
        current0 = _number(initial.get('motor_current_a', 0),
                           'initial.motor_current_a')
        if motor_type == 'dc':
            if abs(current0) > clean_motor['current_limit_a']:
                raise ValueError('initial.motor_current_a exceeds current limit')
        elif current0 != 0:
            raise ValueError('initial.motor_current_a requires a DC motor')
        actuator_state = initial.get('actuator_state')
        if actuator_state is not None:
            if motor_type not in ('transfer_function', 'identified_first_order',
                                  'state_space'):
                raise ValueError('initial.actuator_state requires a linear actuator')
            temporary = cls.__new__(cls)
            object.__setattr__(temporary, 'data', {'motor': clean_motor})
            actuator_state = list(_array(actuator_state, 'initial.actuator_state',
                                         len(temporary.build_motor().A)))
        if half is not None and abs(x0) >= half:
            raise ValueError(
                f'initial.{pos_key} must be inside '
                + ('arm.max_angle_rad' if is_furuta else 'rail')
            )

        margin_key = 'arm_margin_rad' if is_furuta else 'cart_margin_m'
        sim = _object(root['simulation'], 'simulation',
                      ('mode', 'dt_s', 'plan_duration_s', 'plan_nodes',
                       'catch_extra_s', 'duration_s', margin_key,
                       'seeds', 'predict_delay', 'animation', 'math_backend'),
                      ('mode', 'dt_s'))
        mode = sim['mode']
        if mode not in ('swingup', 'balance'):
            raise ValueError('simulation.mode must be swingup or balance')
        dt = _number(sim['dt_s'], 'simulation.dt_s', lower=0, strict=True)
        if delay and abs(round(delay/dt)*dt-delay) > 1e-9:
            raise ValueError('motor.command_delay_s must be a multiple of dt_s')
        duration = _number(sim.get('duration_s', 6), 'simulation.duration_s',
                           lower=0, strict=True)
        plan_T = _number(sim.get('plan_duration_s', 3*max(n-1, 1)),
                         'simulation.plan_duration_s', lower=0, strict=True)
        extra = _number(sim.get('catch_extra_s', 3),
                        'simulation.catch_extra_s', lower=0)
        margin = _number(sim.get(margin_key, .005),
                         f'simulation.{margin_key}', lower=0)
        if half is not None:
            if margin >= half:
                raise ValueError(
                    f'simulation.{margin_key} must be smaller than '
                    + ('arm.max_angle_rad' if is_furuta else 'rail')
                )
            if mode == 'swingup' and abs(x0) >= half - margin:
                raise ValueError(
                    f'initial.{pos_key} must be inside '
                    + ('arm.max_angle_rad' if is_furuta else 'rail')
                    + f' minus simulation.{margin_key} for swingup'
                )
        nodes = sim.get('plan_nodes', 100)
        if type(nodes) is not int or nodes < 2:
            raise ValueError('simulation.plan_nodes must be an integer >= 2')
        seeds = sim.get('seeds', [0, 1])
        if not isinstance(seeds, list) or not seeds or any(
            type(k) is not int or k < 0 for k in seeds
        ):
            raise ValueError('simulation.seeds must be nonnegative integers')
        predict = sim.get('predict_delay', bool(delay))
        animate = sim.get('animation', False)
        if type(predict) is not bool or type(animate) is not bool:
            raise ValueError('simulation.predict_delay/animation must be booleans')
        math_backend = sim.get('math_backend', 'auto')
        if math_backend not in ('auto', 'python', 'numba'):
            raise ValueError('simulation.math_backend must be auto, python or numba')
        gravity = _number(root.get('gravity_m_s2', 9.81),
                          'gravity_m_s2', lower=0, strict=True)

        if is_furuta:
            lqr_allowed = ('arm_angle_weight', 'angle_weights',
                           'arm_velocity_weight', 'angular_velocity_weights',
                           'torque_weight', 'actuator_torque_weight')
            q_pos_key, q_vel_key = 'arm_angle_weight', 'arm_velocity_weight'
            r_key, act_r_key = 'torque_weight', 'actuator_torque_weight'
        else:
            lqr_allowed = ('position_weight', 'angle_weights',
                           'cart_velocity_weight', 'angular_velocity_weights',
                           'force_weight', 'actuator_force_weight')
            q_pos_key, q_vel_key = 'position_weight', 'cart_velocity_weight'
            r_key, act_r_key = 'force_weight', 'actuator_force_weight'
        lqr = _object(root.get('lqr', {}), 'lqr', lqr_allowed)

        def weights(key, default):
            values = _array(lqr.get(key, [default]*n), f'lqr.{key}', n)
            if any(v <= 0 for v in values):
                raise ValueError(f'lqr.{key} entries must be positive')
            return list(values)

        clean_lqr = {
            q_pos_key: _number(lqr.get(q_pos_key, 10), f'lqr.{q_pos_key}', lower=0, strict=True),
            'angle_weights': weights('angle_weights', 100*n),
            q_vel_key: _number(lqr.get(q_vel_key, 1), f'lqr.{q_vel_key}', lower=0, strict=True),
            'angular_velocity_weights': weights('angular_velocity_weights', 10),
            r_key: _number(lqr.get(r_key, .1), f'lqr.{r_key}', lower=0, strict=True),
            act_r_key: _number(lqr.get(act_r_key, .1), f'lqr.{act_r_key}', lower=0, strict=True),
        }
        clean_sim = dict(mode=mode, dt_s=dt, duration_s=duration,
                         plan_duration_s=plan_T, catch_extra_s=extra,
                         **{margin_key: margin}, plan_nodes=nodes,
                         seeds=seeds, predict_delay=predict,
                         animation=animate, math_backend=math_backend)
        clean_init = dict(angles_rad=list(angles),
                          angular_velocities_rad_s=list(omegas),
                          **{pos_key: x0, vel_key: v0},
                          motor_current_a=current0,
                          actuator_state=actuator_state)
        if is_furuta:
            return cls(dict(schema_version=1, system_type='furuta', name=name,
                            gravity_m_s2=gravity,
                            arm=dict(length_m=arm_length, inertia_kg_m2=arm_inertia,
                                     viscous_friction_nms_rad=viscous,
                                     coulomb_friction_nm=coulomb,
                                     coulomb_smoothing_speed_rad_s=smoothing,
                                     max_angle_rad=half),
                            links=clean_links,
                            motor=clean_motor, lqr=clean_lqr,
                            initial=clean_init, simulation=clean_sim))
        return cls(dict(schema_version=1, name=name, gravity_m_s2=gravity,
                        rail=dict(half_travel_m=half),
                        cart=dict(mass_kg=mass, viscous_friction_ns_m=viscous,
                                  coulomb_friction_n=coulomb,
                                  coulomb_smoothing_speed_m_s=smoothing),
                        links=clean_links,
                        motor=clean_motor, lqr=clean_lqr,
                        initial=clean_init, simulation=clean_sim))

    def build_model(self):
        d = self.data
        motor = self.build_motor()
        tuning = d['lqr']
        if d.get('system_type') == 'furuta':
            arm = d['arm']
            Q = np.diag([tuning['arm_angle_weight'],
                         *tuning['angle_weights'], tuning['arm_velocity_weight'],
                         *tuning['angular_velocity_weights']])
            u_max = (getattr(motor, 'max_torque_nm',
                             getattr(motor, 'force_limit_n', None)) if motor else
                     d['motor'].get('max_torque_nm', d['motor'].get('max_force_n')))
            return ZNFuruta(
                m=[link['tip_mass_kg'] for link in d['links']],
                l=[link['length_m'] for link in d['links']],
                arm_length=arm['length_m'],
                arm_inertia=arm['inertia_kg_m2']+(getattr(motor, 'reflected_inertia_kg_m2', 0)
                                                  if motor else 0),
                g=d['gravity_m_s2'],
                u_max=u_max,
                Q=Q, R=np.array([[tuning['torque_weight']]]),
                rod_mass=[link['rod_mass_kg'] for link in d['links']],
                rod_com=[link['rod_com_fraction'] for link in d['links']],
                rod_inertia=[link['rod_inertia_kg_m2'] for link in d['links']],
                rod_axial_inertia=[link['rod_axial_inertia_kg_m2'] for link in d['links']],
                joint_damping=[link['joint_damping_nms_rad'] for link in d['links']],
                arm_damping=arm['viscous_friction_nms_rad'],
                arm_coulomb=arm['coulomb_friction_nm'],
                coulomb_velocity=arm['coulomb_smoothing_speed_rad_s'],
                phi_max=arm['max_angle_rad'],
                backend=d['simulation']['math_backend'])
        Q = np.diag([tuning['position_weight'],
                     *tuning['angle_weights'], tuning['cart_velocity_weight'],
                     *tuning['angular_velocity_weights']])
        return ZNCartPole(
            m=[link['tip_mass_kg'] for link in d['links']],
            l=[link['length_m'] for link in d['links']],
            M=d['cart']['mass_kg']+(getattr(motor, 'reflected_mass_kg', 0)
                                   if motor else 0),
            g=d['gravity_m_s2'],
            u_max=(getattr(motor, 'max_force_n',
                           getattr(motor, 'force_limit_n', None)) if motor else
                   d['motor']['max_force_n']),
            Q=Q, R=np.array([[tuning['force_weight']]]),
            rod_mass=[link['rod_mass_kg'] for link in d['links']],
            rod_com=[link['rod_com_fraction'] for link in d['links']],
            rod_inertia=[link['rod_inertia_kg_m2'] for link in d['links']],
            joint_damping=[link['joint_damping_nms_rad'] for link in d['links']],
            cart_damping=d['cart']['viscous_friction_ns_m'],
            cart_coulomb=d['cart']['coulomb_friction_n'],
            coulomb_velocity=d['cart']['coulomb_smoothing_speed_m_s'],
            backend=d['simulation']['math_backend'])

    def build_motor(self):
        motor = self.data['motor']
        if motor['type'] in ('force_lag', 'torque_lag'):
            return None
        limit = motor.get('torque_limit_nm', motor.get('force_limit_n'))
        if motor['type'] == 'transfer_function':
            command = motor.get('command_to_torque', motor.get('command_to_force'))
            velocity = motor.get('velocity_to_torque', motor.get('velocity_to_force'))
            return LinearActuator.from_transfer_functions(
                command['numerator'], command['denominator'],
                velocity_num=velocity['numerator'],
                velocity_den=velocity['denominator'],
                command_min=motor['command_min'],
                command_max=motor['command_max'],
                force_limit_n=limit,
                delay_s=motor['command_delay_s'],
                tracking_horizon_s=motor['tracking_horizon_s'],
                command_unit=motor['command_unit'])
        if motor['type'] == 'identified_first_order':
            gain = motor.get('gain_nm_per_command', motor.get('gain_n_per_command'))
            vel_gain = motor.get('velocity_gain_nms_rad', motor.get('velocity_gain_ns_m'))
            return LinearActuator.from_transfer_functions(
                [gain], [motor['time_constant_s'], 1],
                velocity_num=[vel_gain],
                velocity_den=[1],
                command_min=motor['command_min'],
                command_max=motor['command_max'],
                force_limit_n=limit,
                delay_s=motor['command_delay_s'],
                tracking_horizon_s=motor['tracking_horizon_s'],
                command_unit=motor['command_unit'])
        if motor['type'] == 'state_space':
            C = motor.get('C_torque', motor.get('C_force'))
            return LinearActuator(
                motor['A'], motor['B_command'], motor['B_velocity'],
                C, motor['D_command'], motor['D_velocity'],
                motor['command_min'], motor['command_max'],
                limit, motor['command_delay_s'],
                motor['tracking_horizon_s'], motor['command_unit'])
        return DCMotor(**{k: v for k, v in motor.items()
                          if k not in ('type', 'command_delay_s')})
