from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.physics import DenseEmulsion2D


def herschel_bulkley(gamma_dot: np.ndarray, sigma_y: float, k: float, n: float) -> np.ndarray:
    return sigma_y + k * np.power(np.maximum(gamma_dot, 1e-12), n)


def fit_herschel_bulkley(gamma_dot: np.ndarray, stress: np.ndarray) -> tuple[float, float, float]:
    try:
        from scipy.optimize import curve_fit

        popt, _ = curve_fit(
            herschel_bulkley,
            gamma_dot,
            stress,
            p0=[max(0.0, float(stress[0]) * 0.5), 1.0, 0.5],
            bounds=([0.0, 1e-6, 0.1], [max(float(np.max(stress)) * 1.5, 1.0), 1e3, 2.0]),
            maxfev=10000,
        )
        return tuple(float(v) for v in popt)
    except Exception:
        sigma_y_grid = np.linspace(0.0, max(float(np.max(stress)) * 0.9, 1e-3), 30)
        k_grid = np.geomspace(1e-2, 50.0, 30)
        n_grid = np.linspace(0.2, 1.2, 20)

        best_err = np.inf
        best_params = (0.0, 1.0, 0.5)
        for sy in sigma_y_grid:
            for k in k_grid:
                for n in n_grid:
                    err = float(np.mean((herschel_bulkley(gamma_dot, sy, k, n) - stress) ** 2))
                    if err < best_err:
                        best_err = err
                        best_params = (float(sy), float(k), float(n))
        return best_params


def measure_flow_curve(
    shear_rates: np.ndarray,
    N: int = 120,
    phi: float = 0.88,
    L: float = 20.0,
    dt: float = 0.05,
    total_steps: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    means, stds = [], []
    burn_in = total_steps // 3
    for idx, gamma_dot in enumerate(shear_rates):
        sim = DenseEmulsion2D(N=N, phi=phi, L=L, seed=seed + idx)
        series = [float(sim.step(dt=dt, shear_rate=float(gamma_dot))) for _ in range(total_steps)]
        steady = np.asarray(series[burn_in:], dtype=float)
        means.append(float(np.mean(steady)))
        stds.append(float(np.std(steady)))
    return np.asarray(means, dtype=float), np.asarray(stds, dtype=float)


def test_smoke_physics_and_benchmark() -> None:
    """اختبار مدمج يعمل عند استدعاء pytest run_benchmark.py."""
    sim = DenseEmulsion2D(N=50, phi=0.88, L=14.0, seed=42)
    sigma = sim.step(dt=0.05, shear_rate=0.02)
    assert np.isfinite(sigma)
    assert sim.pos.shape == (50, 2)
    assert np.all(np.isfinite(sim.pos))

    rates = np.geomspace(0.01, 0.08, 3)
    means, stds = measure_flow_curve(rates, N=50, phi=0.88, L=14.0, total_steps=20, seed=42)
    assert means.shape == rates.shape == stds.shape
    assert np.all(np.isfinite(means)) and np.all(np.isfinite(stds))


def main() -> None:
    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(exist_ok=True)

    shear_rates = np.geomspace(0.002, 0.12, 8)
    stress_jammed, std_jammed = measure_flow_curve(shear_rates, phi=0.88, seed=42)
    stress_dilute, _ = measure_flow_curve(shear_rates, phi=0.65, seed=142)

    sigma_y, k_hb, n_hb = fit_herschel_bulkley(shear_rates, stress_jammed)
    gamma_fine = np.geomspace(shear_rates.min(), shear_rates.max(), 150)
    hb_curve = herschel_bulkley(gamma_fine, sigma_y, k_hb, n_hb)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    ax.errorbar(shear_rates, np.abs(stress_jammed), yerr=std_jammed, fmt="o", capsize=3, label=r"Jammed ($\phi=0.88$)")
    ax.plot(gamma_fine, hb_curve, "-", lw=2.0, label=rf"HB fit ($\sigma_y={sigma_y:.3f}, k={k_hb:.2f}, n={n_hb:.2f}$)")
    ax.plot(shear_rates, np.abs(stress_dilute), "s--", alpha=0.75, label=r"Dilute ($\phi=0.65$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Shear rate $\dot{\gamma}$")
    ax.set_ylabel(r"Shear stress $|\sigma_{xy}|$")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "flow_curve_hb.png")


if __name__ == "__main__":
    main()
