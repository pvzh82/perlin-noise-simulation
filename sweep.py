import os
import csv
import numpy as np

from scipy import fft, stats
from analysis import fractal_perlin, radial_profile


def compute_beta_from_hmap(hmap):
    F = fft.fftshift(fft.fft(hmap))
    psd2d = np.abs(F) ** 2
    freqs, radial = radial_profile(psd2d)
    mask = freqs > 0
    if np.sum(mask) < 2:
        return None, None
    logf = np.log10(freqs[mask])
    logpsd = np.log10(radial[mask])
    slope, intercept, r_val, p_val, std_err = stats.linregress(logf, logpsd)
    beta = -slope
    return beta, r_val


def run_sweep(size, octaves_list, persistence_list, lacunarity_list, output_csv):
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    results = []
    total = len(octaves_list) * len(persistence_list) * len(lacunarity_list)
    count = 0

    for octaves in octaves_list:
        for persistence in persistence_list:
            for lacunarity in lacunarity_list:
                count += 1
                print(
                    f"[{count}/{total}] oct={octaves}, pers={persistence:.1f}, lac={lacunarity:1f}"
                )

                hmap = fractal_perlin(
                    (size, size),
                    base_res=(4, 4),
                    octaves=octaves,
                    persistence=persistence,
                    lacunarity=lacunarity,
                    seed=18,
                )
                beta, r_val = compute_beta_from_hmap(hmap)

                if beta is not None:
                    D = (5 - beta) / 2
                    results.append(
                        {
                            "octaves": octaves,
                            "persistence": persistence,
                            "lacunarity": lacunarity,
                            "beta": beta,
                            "r_value": r_val,
                            "D": D,
                        }
                    )

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["octaves", "persistence", "lacunarity", "beta", "r_value", "D"],
        )
        writer.writeheader()
        writer.writerows(results)
        print(f"\nSaved {output_csv}")
        return results


if __name__ == "__main__":
    run_sweep(
        size=512,
        octaves_list=[1, 2, 3, 4, 5, 6, 7, 8],
        persistence_list=[0.3, 0.4, 0.5, 0.6, 0.7],
        lacunarity_list=[1.8, 2.0, 2.2, 2.5],
        output_csv="out/results.csv",
    )
