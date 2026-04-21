from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt


def centered_fourier_spectrum(image_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return centered DFT and log-magnitude spectrum for display."""
    dft = np.fft.fft2(image_array)
    dft_centered = np.fft.fftshift(dft)
    magnitude_spectrum = np.log1p(np.abs(dft_centered))
    return dft_centered, magnitude_spectrum


def average_from_centered_spectrum(dft_centered: np.ndarray) -> float:
    """Compute average from centered spectrum using MATLAB-equivalent DC index."""
    m, n = dft_centered.shape

    # MATLAB after fftshift uses center index floor(size/2)+1 (1-based).
    # The equivalent 0-based Python index is floor(size/2), i.e., size//2.
    center_row = m // 2
    center_col = n // 2
    dc_value = dft_centered[center_row, center_col]
    return float(np.real(dc_value) / (m * n))


def main() -> None:
    image_path = Path("Fig5.26a.jpg")
    if not image_path.exists():
        raise FileNotFoundError(f"Cannot find input image: {image_path}")

    image = Image.open(image_path).convert("L")
    # MATLAB im2double-equivalent grayscale intensity in [0, 1].
    img = np.array(image, dtype=np.float64) / 255.0

    dft_centered, spectrum = centered_fourier_spectrum(img)

    avg_from_spectrum = average_from_centered_spectrum(dft_centered)
    avg_direct = float(np.mean(img))
    avg_255 = avg_from_spectrum * 255.0

    print("Part (b): Centered Fourier spectrum computed with fft2 + fftshift.")
    print("Part (d): Average from centered spectrum (MATLAB im2double scale [0,1]):", avg_from_spectrum)
    print("Check with direct spatial average [0,1]:", avg_direct)
    print("Equivalent average on 8-bit grayscale scale [0,255]:", avg_255)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Input image: Fig5.26(a) (scaled to [0,1])")
    axes[0].axis("off")

    axes[1].imshow(spectrum, cmap="gray")
    axes[1].set_title("Centered Fourier spectrum (log magnitude)")
    axes[1].axis("off")

    plt.tight_layout()
    output_path = Path("q10_bcd_spectrum.png")
    plt.savefig(output_path, dpi=200)
    print(f"Part (c): Spectrum display saved to: {output_path.resolve()}")

    # Show only when using an interactive backend.
    if matplotlib.get_backend().lower() not in {"agg", "pdf", "ps", "svg", "cairo", "template"}:
        plt.show()


if __name__ == "__main__":
    main()
