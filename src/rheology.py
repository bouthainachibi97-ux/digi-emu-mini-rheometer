from __future__ import annotations

import numpy as np

from src.physics import compute_forces_and_virial, minimum_image_delta
from src.solver import semi_implicit_euler_step


def compute_d2_min(
    pos_prev: np.ndarray,
    pos_curr: np.ndarray,
    radii: np.ndarray,
    L: float,
    shift: float,
    cutoff_scale: float = 2.6,
) -> np.ndarray:
    """حساب الإزاحة غير الأفينية المحلية D^2_min (Falk-Langer) لكل قطيرة."""
    n = len(pos_prev)
    d2 = np.zeros(n, dtype=float)

    for i in range(n):
        nbrs: list[int] = []
        r_cut = cutoff_scale * float(radii[i])
        for j in range(n):
            if i == j:
                continue
            dx0, dy0 = minimum_image_delta(
                float(pos_prev[j, 0] - pos_prev[i, 0]),
                float(pos_prev[j, 1] - pos_prev[i, 1]),
                L=L,
                shift=0.0,
            )
            if dx0 * dx0 + dy0 * dy0 <= r_cut * r_cut:
                nbrs.append(j)

        if len(nbrs) < 2:
            continue

        x_mat = np.zeros((len(nbrs), 2), dtype=float)
        y_mat = np.zeros((len(nbrs), 2), dtype=float)
        for k, j in enumerate(nbrs):
            dx0, dy0 = minimum_image_delta(
                float(pos_prev[j, 0] - pos_prev[i, 0]),
                float(pos_prev[j, 1] - pos_prev[i, 1]),
                L=L,
                shift=0.0,
            )
            dx1, dy1 = minimum_image_delta(
                float(pos_curr[j, 0] - pos_curr[i, 0]),
                float(pos_curr[j, 1] - pos_curr[i, 1]),
                L=L,
                shift=shift,
            )
            x_mat[k] = (dx0, dy0)
            y_mat[k] = (dx1, dy1)

        # إيجاد أفضل موتر تشوّه أفيني F بحيث Y ≈ X @ F.T
        gram = x_mat.T @ x_mat + 1e-8 * np.eye(2)
        f_mat = (np.linalg.inv(gram) @ (x_mat.T @ y_mat)).T
        residuals = y_mat - (x_mat @ f_mat.T)
        d2[i] = float(np.mean(np.sum(residuals * residuals, axis=1)))

    return d2


def detect_t1_events(
    prev_contacts: set[tuple[int, int]],
    curr_contacts: set[tuple[int, int]],
) -> int:
    """تقدير عدد أحداث إعادة الترتيب T1 عبر تغيّر أزواج التلامس."""
    lost = len(prev_contacts - curr_contacts)
    gained = len(curr_contacts - prev_contacts)
    return min(lost, gained)


class DenseEmulsion2D:
    """نموذج مرجعي لمستحلب كثيف ثنائي الأبعاد تحت قص Lees-Edwards."""

    def __init__(
        self,
        N: int = 250,
        phi: float = 0.88,
        L: float = 26.0,
        seed: int = 42,
        integrator: str = "euler",
    ):
        self.N = int(N)
        self.phi = float(phi)
        self.L = float(L)
        self.integrator = integrator

        rng = np.random.default_rng(seed)
        # توزيع أحجام قطيرات ثنائي التشتت (polydispersity ~15%) لتأخير التبلور
        base_r = np.sqrt((self.phi * self.L * self.L) / (np.pi * self.N))
        self.radii = np.clip(rng.normal(loc=base_r, scale=0.15 * base_r, size=self.N), 0.5 * base_r, 1.6 * base_r)
        self.masses = np.pi * (self.radii ** 2)

        self.pos = rng.uniform(0.0, self.L, size=(self.N, 2))
        self.vel = np.zeros((self.N, 2), dtype=float)
        self.acc = np.zeros((self.N, 2), dtype=float)
        self.gamma_shift = 0.0

        self.prev_contacts: set[tuple[int, int]] = set()
        self.d2_min = np.zeros(self.N, dtype=float)
        self.t1_count = 0

    def step(self, dt: float = 0.05, shear_rate: float = 0.02) -> float:
        pos_prev = self.pos.copy()
        pos_next, vel_next, gamma_next, sigma_xy, contacts = semi_implicit_euler_step(
            pos=self.pos,
            vel=self.vel,
            masses=self.masses,
            radii=self.radii,
            L=self.L,
            dt=dt,
            shear_rate=shear_rate,
            gamma_shift=self.gamma_shift,
            force_fn=compute_forces_and_virial,
        )

        shift = gamma_next % self.L
        self.d2_min = compute_d2_min(pos_prev, pos_next, self.radii, self.L, shift)
        if self.prev_contacts:
            self.t1_count += detect_t1_events(self.prev_contacts, contacts)

        self.pos = pos_next
        self.vel = vel_next
        self.gamma_shift = gamma_next
        self.prev_contacts = contacts
        return float(sigma_xy)
