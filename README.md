# Image Processing — SVD & FFT (Linear Algebra Final Project)

**Notebook:** `Image Processing.ipynb`

**Student:** Mohammad Sina Beyrami — 400105433

## Overview

This project explores two classic **basis transforms** for images:

* **SVD (Singular Value Decomposition)** for low-rank approximation (compression/denoising)
* **2D FFT (Fast Fourier Transform)** for frequency-domain masking (compression/denoising)

We treat a grayscale image as a matrix $X\in\mathbb{R}^{H\times W}$.

* With **SVD**, we keep the top-$r$ singular values/vectors: $X_r = U_r\Sigma_r V_r^\top$.
* With **FFT**, we keep low-frequency coefficients and zero out high-frequency ones (low-pass filtering).

You will:

1. compress an image at several rates using SVD and FFT,
2. denoise an image using both SVD (rank truncation) and FFT (low-pass mask),
3. visually compare results.

## Folder layout

```
.
├── Image Processing.ipynb
├── images/
│   ├── original.jpg
│   └── svdd.jpg
└── samples/
    ├── 2dfft.png
    ├── compression.jpg
    └── (generated) denoised_image_*.jpg
```

> Note: The notebook initially reads `./images/original_image.jpg` in one cell and `./images/original.jpg` later. Use **one** name (e.g., `original.jpg`) consistently.

## Requirements

* Python ≥ 3.8
* numpy, matplotlib, pillow (PIL), opencv-python (cv2)

Install:

```bash
pip install numpy matplotlib pillow opencv-python
```

## Quickstart

1. Place your test images in `./images/`:

   * `original.jpg` (grayscale or color; the code uses grayscale)
   * `svdd.jpg` (noisy image for denoising section)

2. Open and run the notebook top-to-bottom.

## 1) Image Compression

### SVD compression

1. Compute `U, s, Vt = np.linalg.svd(image, full_matrices=False)`.
2. Choose rank $r=\lfloor \rho \cdot \min(H,W)\rfloor$ where $\rho$ is the **percentage** (e.g., 0.1% = 0.001, 10% = 0.10).
3. Reconstruct $X_r = U[:, :r] @ diag(s[:r]) @ Vt[:r, :]$.

**Corrected snippet (percentage → rank & reconstruction):**

```python
rates_pct = [0.1, 0.5, 1, 5, 10]  # percent
rates = [r/100.0 for r in rates_pct]

U, s, Vt = np.linalg.svd(original_image, full_matrices=False)
H, W = original_image.shape

for rho in rates:
    r = max(1, int(rho * min(H, W)))
    Xr = U[:, :r] @ np.diag(s[:r]) @ Vt[:r, :]
    svd_img = np.clip(Xr, 0, 255).astype(np.uint8)
```

### FFT compression (low-pass)

1. Take `F = fftshift(fft2(image))`.
2. Keep only a centered **disk/square** of low frequencies; zero the rest.
3. Invert with `ifft2(ifftshift(F_kept))` and take magnitude.

**Corrected snippet (keep low-freq, zero high-freq):**

```python
F = np.fft.fftshift(np.fft.fft2(original_image))
H, W = F.shape
cy, cx = H//2, W//2

for rho in rates:
    R = max(1, int(rho * min(cy, cx)))  # radius in frequency space
    Y, X = np.ogrid[:H, :W]
    mask = (X - cx)**2 + (Y - cy)**2 <= R*R  # keep inside the circle
    F_low = F * mask
    fft_img = np.abs(np.fft.ifft2(np.fft.ifftshift(F_low))).astype(np.uint8)
```

### What to expect

* **SVD** tends to preserve large-scale, correlated structures with very few components; it’s data-adaptive and often remarkably effective for natural images.
* **FFT** low-pass keeps smooth content but may blur edges/textures; performance depends on how energy is distributed in frequency.

## 2) Image Denoising

### SVD denoising (rank truncation)

* For images with strong low-rank structure (e.g., simple scenes), keeping top $r$ singulars removes small-energy components (often noise).
* Try ranks such as `[10, 30, 50]` and visually inspect results.

```python
U, s, Vt = np.linalg.svd(noisy_array, full_matrices=False)

def svd_denoise(U, s, Vt, r):
    Xr = U[:, :r] @ np.diag(s[:r]) @ Vt[:r, :]
    return np.clip(Xr, 0, 255).astype(np.uint8)

for r in [10, 30, 50]:
    denoised = svd_denoise(U, s, Vt, r)
    ...
```

### FFT denoising (low-pass filtering)

* Many noise types have higher-frequency content; a **circular low-pass** can suppress them.
* Tune the radius empirically (e.g., `[10, 30, 50]`); larger radius keeps more detail but less denoising.

```python
F = np.fft.fftshift(np.fft.fft2(noisy_array))
H, W = F.shape
cy, cx = H//2, W//2

def lowpass(F, R):
    Y, X = np.ogrid[:H, :W]
    mask = (X - cx)**2 + (Y - cy)**2 <= R*R
    return F * mask

for R in [10, 30, 50]:
    Fr = lowpass(F, R)
    img = np.abs(np.fft.ifft2(np.fft.ifftshift(Fr)))
    denoised = np.clip(img, 0, 255).astype(np.uint8)
    ...
```

### Observations

* **SVD denoising** works best when the clean image is close to low rank; for complex natural images it can oversmooth or leave artifacts.
* **FFT denoising** (low-pass) effectively removes high-frequency noise but may blur edges; choose radius by visual/metric tradeoff.

## (Optional) Evaluation

If you have a clean reference image $X$, you can quantify:

* **PSNR**, **SSIM** vs. rank/radius to choose operating points.

## Known pitfalls & fixes

1. **Compression rates as percentages**
   If you pass `rates = [0.1, 0.5, 1, 5, 10]` and interpret them as **percent**, convert with `/100.0` before computing rank/radius.

2. **FFT mask direction**
   For compression/denoising, you typically **keep** low frequencies and **zero** high frequencies (not the other way). Use a mask that is `1` **inside** the radius and `0` outside.

3. **SVD reconstruction**
   No pseudo-inverse is needed. The rank-$r$ reconstruction is `U[:, :r] @ diag(s[:r]) @ Vt[:r, :]`. Then clip/cast to `uint8`.

4. **File names**
   Use a single consistent input name (e.g., `./images/original.jpg`). Remove the stray `original_image.jpg` reference or make both files identical.

## References

* Eckart–Young–Mirsky theorem (optimal low-rank approximation by SVD)
* Parseval’s identity & Fourier transforms (energy in frequency domain)

---

## License

MIT © Sina Beyrami
