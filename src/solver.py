from __future__ import annotations

from typing import Callable

import numpy as np

from src.physics import wrap_lees_edwards

ForceFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, float, float],
    tuple[np.ndarray, float, set[tuple[int, int]]],
]


def semi_implicit_euler_step(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    radii: np.ndarray,
    L: float,
    dt: float,
    shear_rate: float,
    gamma_shift: float,
    force_fn: ForceFn,
    drag: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float, float, set[tuple[int, int]]]:
    """خطوة تكامل Semi-Implicit Euler مناسبة للأنظمة اللزجة الكثيفة."""
    gamma_shift_next = gamma_shift + shear_rate * dt
    shift = gamma_shift_next % L

    forces, sigma_xy, contacts = force_fn(pos, vel, radii, L, shift)
    # فرض ملف قص خطي مرجعي في الاتجاه x (SLLOD-like damping)
    target_vx = shear_rate * (pos[:, 1] - 0.5 * L)
    damping = -drag * (vel[:, 0] - target_vx)
    acc_x = forces[:, 0] / masses + damping
    acc_y = forces[:, 1] / masses - drag * vel[:, 1]

    vel_next = vel.copy()
    vel_next[:, 0] += acc_x * dt
    vel_next[:, 1] += acc_y * dt

    pos_next = pos + vel_next * dt
    pos_next, vel_next, shift = wrap_lees_edwards(
        pos_next, vel_next, L=L, gamma_shift=gamma_shift_next, shear_rate=shear_rate
    )
    return pos_next, vel_next, gamma_shift_next, sigma_xy, contacts


def velocity_verlet_step(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    masses: np.ndarray,
    radii: np.ndarray,
    L: float,
    dt: float,
    shear_rate: float,
    gamma_shift: float,
    force_fn: ForceFn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, set[tuple[int, int]]]:
    """خطوة Velocity Verlet للتحقق من الدقة وحفظ الطاقة في الأنظمة منخفضة اللزوجة."""
    inv_m = (1.0 / masses)[:, None]
    pos_half = pos + vel * dt + 0.5 * acc * (dt * dt)
    vel_half = vel + 0.5 * acc * dt

    gamma_shift_next = gamma_shift + shear_rate * dt
    pos_next, vel_half, shift = wrap_lees_edwards(
        pos_half, vel_half, L=L, gamma_shift=gamma_shift_next, shear_rate=shear_rate
    )

    forces_next, sigma_xy, contacts = force_fn(pos_next, vel_half, radii, L, shift)
    acc_next = forces_next * inv_m
    vel_next = vel_half + 0.5 * acc_next * dt
    return pos_next, vel_next, acc_next, gamma_shift_next, sigma_xy, contacts
