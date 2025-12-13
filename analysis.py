import os
import numpy as np
import scipy
from scipy import fft, stats
import matplotlib.pyplot as plt
import argparse

# Check deps version
print("numpy:", np.__version__)
print("scipy:", scipy.__version__)
print("fft2 available (numpy):", hasattr(np.fft, "fft2"))
print("fft.fft2 available (scipy.fft):", hasattr(fft, "fft2"))


def _fade(t):
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def perlin2d(shape, res, seed=None):
    H, W = shape
    resx, resy = res
    srng = np.random.default_rng(seed)

    # gradients
    angles = srng.random((resx + 1, resy + 1)) * 2 * np.pi
    grads = np.dstack([np.cos(angles), np.sin(angles)])

    # local coords
    xl = np.linspace(0, resx, W, endpoint=False)
    yl = np.linspace(0, resy, H, endpoint=False)
    xi = xl.astype(int)
    yi = yl.astype(int)
    xf = xl - xi
    yf = yl - yi  # normalize

    # grid for dot product
    xf_full, yf_full = np.meshgrid(xf, yf)
    X, Y = np.meshgrid(xi, yi)
    X1 = (X + 1) % resx
    Y1 = (Y + 1) % resy

    # corner gradients
    g00 = grads[X, Y]
    g10 = grads[X1, Y]
    g01 = grads[X, Y1]
    g11 = grads[X1, Y1]

    # dot products
    s00 = g00[..., 0] * xf_full + g00[..., 1] * yf_full
    s10 = g10[..., 0] * (xf_full - 1) + g10[..., 1] * yf_full
    s01 = g01[..., 0] * xf_full + g01[..., 1] * (yf_full - 1)
    s11 = g11[..., 0] * (xf_full - 1) + g11[..., 1] * (yf_full - 1)

    # interpolation
    u = _fade(xf_full)
    v = _fade(yf_full)
    nx0 = s00 * (1 - u) + s10 * u
    nx1 = s01 * (1 - u) + s11 * u
    nxy = nx0 * (1 - v) + nx1 * v
    return nxy


def fractal_perlin(
    shape, base_res=(8, 8), octaves=5, persistence=0.5, lacunarity=2.0, seed=None
):
    out = np.zeros(shape, dtype=float)
    amp = 1.0
    freq = 1.0
    total_amp = 0.0
    rng = np.random.default_rng(seed)
    for _ in range(octaves):
        resx = max(1, int(base_res[0] * freq))
        resy = max(1, int(base_res[1] * freq))
        octave_seed = int(rng.integers(0, 2**31))
        h = perlin2d(shape, (resx, resy), seed=octave_seed)
        out += amp * h
        total_amp += amp
        amp *= persistence
        freq *= lacunarity
    out /= total_amp
    return out


def radial_profile(psd2d):
    N, M = psd2d.shape
    if N != M:
        raise ValueError("psd2d must be square!")
    center = N // 2
    y, x = np.indices((N, N))
    r = np.sqrt((x - center) ** 2 + (y - center) ** 2)
    r_int = r.astype(int)

    r_max = center
    num = np.bincount(r_int.ravel(), weights=psd2d.ravel())
    den = np.bincount(r_int.ravel())
    radial_mean = num[:r_max] / np.maximum(den[:r_max], 1)
    freqs = np.arange(r_max) / float(N)
    return freqs[1:], radial_mean[1:]


def run_radial(
    size,
    save_prefix,
    octaves=5,
    persistence=0.5,
    lacunarity=2.0,
    base_res=(8, 8),
    seed=None,
):
    os.makedirs(os.path.dirname(save_prefix) or ".", exist_ok=True)

    fractal_noise = fractal_perlin(
        (size, size),
        base_res,
        octaves,
        persistence,
        lacunarity,
        seed,
    )

    F = fft.fftshift(fft.fft2(fractal_noise))
    psd2d = np.abs(F) ** 2

    freqs, radial = radial_profile(psd2d)

    mask = freqs > 0
    logf = np.log10(freqs[mask])
    logpsd = np.log10(radial[mask])
    slope, intercept, r_val, p_val, std_err = stats.linregress(logf, logpsd)
    beta = -slope
    dfractal = (8 - beta) / 2

    print(
        f"radial test size={size}: slope={slope:.4f}, β={beta:.4f}, D={dfractal:.4f}, R²={r_val:.4f}"
    )

    plt.figure()
    plt.loglog(freqs, radial, ".", label="Radial PSD")
    fit = 10 ** (intercept + slope * np.log10(freqs[mask]))
    plt.loglog(freqs[mask], fit, "-", label=f"fit slope={slope:.3f}")
    plt.xlabel("Frequency (cycles/pixel)")
    plt.ylabel("PSD")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_plot.png", dpi=150)
    plt.close()
    print(f"Saved {save_prefix}_plot.png")

    fractal_noise = (fractal_noise - fractal_noise.min()) / (
        fractal_noise.max() - fractal_noise.min()
    )
    plt.imshow(fractal_noise, cmap="gray", vmin=0, vmax=1)
    plt.colorbar()
    plt.title("fractal test")
    plt.savefig(f"{save_prefix}", dpi=150)
    print(f"Saved {save_prefix}")


if __name__ == "__main__":
    

    run_radial(
        octaves=3,
        persistence=0.3,
        lacunarity=2.0,
        seed=18,
        size=512,
        save_prefix="out/fractalA"
    )
