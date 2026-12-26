import numpy as np
from collections import defaultdict

class DenseEmulsion2D:
    def __init__(self, N=400, phi=0.88, L=32.0, k_rep=1.0, b_visc=1.0, seed=42):
        """
        محاكاة مستحلب كثيف ثنائي الأبعاد بنموذج Durian المطور:
        - تعقيد زمني O(N) عبر Cell-Linked Lists
        - شروط حدودية دورية للقص البسيط Lees-Edwards
        - توزيع ثنائي الحجم (Bidisperse) لمنع التبلور وإظهار السلوك الزجاجي
        """
        self.N = N
        self.L = L
        self.k_rep = k_rep
        self.b_visc = b_visc
        rng = np.random.default_rng(seed)

        # توزيع ثنائي الحجم (50% صغيرة، 50% كبيرة بنسبة 1:1.4)
        r_small = np.ones(N // 2)
        r_large = 1.4 * np.ones(N - N // 2)
        radii = np.concatenate([r_small, r_large])
        rng.shuffle(radii)

        # معايرة أنصاف الأقطار لتحقيق كسر التعبئة phi
        target_area = phi * (L ** 2)
        current_area = np.sum(np.pi * radii ** 2)
        self.R = radii * np.sqrt(target_area / current_area)

        # تحديد حجم الخلية بحيث تكون أكبر من قطر أكبر قطيرة (لضمان التقاط كل التداخلات)
        self.max_diam = 2.0 * np.max(self.R)
        self.n_cells = max(3, int(np.floor(L / self.max_diam)))
        self.cell_size = L / self.n_cells

        self.pos = rng.uniform(0, L, size=(N, 2))
        self.vel = np.zeros((N, 2))
        self.shear_strain = 0.0

    def _build_cell_list(self):
        """بناء قائمة الخلايا المرتبطة لتقليص البحث عن الجيران إلى O(N)"""
        cells = defaultdict(list)
        ix = np.floor(self.pos[:, 0] / self.cell_size).astype(int) % self.n_cells
        iy = np.floor(self.pos[:, 1] / self.cell_size).astype(int) % self.n_cells
        for i in range(self.N):
            cells[(ix[i], iy[i])].append(i)
        return cells, ix, iy

    def compute_forces_and_stress(self):
        """حساب القوى وإجهاد القص (sigma_xy) بتعقيد O(N)"""
        forces = np.zeros((self.N, 2))
        stress_xy = 0.0
        cells, ix, iy = self._build_cell_list()

        # فحص الخلايا المجاورة (9 خلايا فقط لكل قطيرة)
        neighbor_offsets = [(-1, -1), (-1, 0), (-1, 1),
                            (0, -1),  (0, 0),  (0, 1),
                            (1, -1),  (1, 0),  (1, 1)]

        for i in range(self.N):
            cx, cy = ix[i], iy[i]
            ri = self.R[i]
            xi, yi = self.pos[i]

            for dx_c, dy_c in neighbor_offsets:
                nx_c = (cx + dx_c) % self.n_cells
                ny_c = (cy + dy_c) % self.n_cells
                for j in cells.get((nx_c, ny_c), ()):
                    if j <= i:
                        continue  # تجنب الحساب المزدوج

                    dx = xi - self.pos[j, 0]
                    dy = yi - self.pos[j, 1]

                    # شروط Lees-Edwards الدورية للقص البسيط
                    shift_y = np.round(dy / self.L)
                    dy -= shift_y * self.L
                    dx -= shift_y * (self.shear_strain * self.L)
                    dx -= np.round(dx / self.L) * self.L

                    dist_sq = dx * dx + dy * dy
                    r_sum = ri + self.R[j]

                    if dist_sq < r_sum * r_sum and dist_sq > 1e-12:
                        dist = np.sqrt(dist_sq)
                        overlap = r_sum - dist
                        f_mag = self.k_rep * overlap
                        fx = f_mag * (dx / dist)
                        fy = f_mag * (dy / dist)

                        # قانون نيوتن الثالث (حفظ القوة بدقة)
                        forces[i, 0] += fx
                        forces[i, 1] += fy
                        forces[j, 0] -= fx
                        forces[j, 1] -= fy

                        # إجهاد القص (Virial stress tensor: sigma_xy)
                        stress_xy -= (dx * fy) / (self.L ** 2)

        return forces, stress_xy

    def step(self, dt=0.05, shear_rate=0.01):
        """خطوة زمنية واحدة (Overdamped dynamics)"""
        forces, stress_xy = self.compute_forces_and_stress()
        shear_flow_vx = shear_rate * (self.pos[:, 1] - self.L / 2.0)

        self.vel[:, 0] = forces[:, 0] / self.b_visc + shear_flow_vx
        self.vel[:, 1] = forces[:, 1] / self.b_visc

        self.pos += self.vel * dt
        self.shear_strain = (self.shear_strain + shear_rate * dt) % 1.0

        # تطبيق الحدود الدورية Lees-Edwards
        shift_y = np.floor(self.pos[:, 1] / self.L)
        self.pos[:, 1] -= shift_y * self.L
        self.pos[:, 0] -= shift_y * (self.shear_strain * self.L)
        self.pos[:, 0] %= self.L

        return stress_xy
