"""Image descriptors (56 for the EDA, 17 spectral for the detector) and test-time perturbations."""
import io
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage, stats
from skimage.color import rgb2hsv
from skimage.feature import canny, graycomatrix, graycoprops, local_binary_pattern

N = 256
YY, XX = np.mgrid[0:N, 0:N]
RADIUS = np.hypot(YY - N // 2, XX - N // 2).astype(int)
RMAX = N // 2
R_COUNTS = np.bincount(RADIUS.ravel())
# N/2 and N/4 positions of the residual spectrum (multiples of 64), the first three are the Nyquist ones
PEAKS = [(0, 128), (128, 0), (128, 128), (0, 64), (64, 0), (64, 64), (64, 128), (128, 64),
         (0, 192), (192, 0), (192, 192), (64, 192), (192, 64)]
# the 9 positions that are not the origin nor a Hermitian duplicate
LATTICE = [(u, v) for u in (0, 64, 128, 192) for v in (0, 64, 128, 192)
           if (u, v) != (0, 0) and (u, v) <= ((N - u) % N, (N - v) % N)]
RADIAL = ["fq_spectral_slope", "fq_hf_ratio", "fq_mf_ratio", "fq_lf_ratio", "fq_spectral_flatness", "fq_tail_energy"]
SPEC17 = [f"lat_{u}_{v}" for u, v in LATTICE] + RADIAL + ["fq_periodic_peak", "fq_nyquist_peak"]


def load_rgb(path):
    """Homogenise the format: RGBA / RGB -> RGB, 8 bits per channel."""
    return Image.open(path).convert("RGB")


def eda_from_file(path):
    return eda_descriptors(load_rgb(path))


def to_gray(rgb):
    return np.asarray(rgb, dtype=np.float64) @ np.array([0.299, 0.587, 0.114])


def noise_residual(gray):
    return gray - ndimage.median_filter(gray, size=3)


def radial_descriptors(gray):
    """Six descriptors of the power spectrum of the grey image."""
    P = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    prof = (np.bincount(RADIUS.ravel(), P.ravel()) / R_COUNTS)[:RMAX]
    r = np.arange(RMAX); m = (r >= 4) & (r <= 100); tot = P.sum() + 1e-12
    lp = np.log(P[RADIUS > 0] + 1e-12)
    return [np.polyfit(np.log(r[m]), np.log(prof[m] + 1e-12), 1)[0],          # slope, r 4-100
            P[RADIUS > RMAX // 2].sum() / tot,                                # high, r > 64
            P[(RADIUS > RMAX // 8) & (RADIUS <= RMAX // 2)].sum() / tot,      # mid, 16 < r <= 64
            P[(RADIUS > 0) & (RADIUS <= RMAX // 8)].sum() / tot,              # low, r <= 16
            np.exp(lp.mean()) / P[RADIUS > 0].mean(),                         # flatness
            np.log10(prof[96:].mean() + 1e-12)]                               # tail, r 96-127


def peak_descriptors(Fr):
    """Mean magnitude at the 13 N/2-N/4 positions and at the 3 Nyquist ones, relative to the spectrum median."""
    med = np.median(Fr)
    return [np.log(np.mean([Fr[a, b] for a, b in PEAKS]) / med),
            np.log(np.mean([Fr[a, b] for a, b in PEAKS[:3]]) / med)]


def spectral_descriptors(img):
    """The 17 detector inputs. Images of another size are resized to 256 x 256 first."""
    if img.size != (N, N):
        img = img.resize((N, N), Image.BICUBIC)
    gray = to_gray(img)
    Fr = np.abs(np.fft.fft2(noise_residual(gray)))
    S = np.roll(Fr, (4, 4), axis=(0, 1))
    out = []
    for u, v in LATTICE:  # magnitude of the point vs median of its 80 neighbours in a 9 x 9 window
        w = np.take(np.take(S, range(u, u + 9), axis=0, mode="wrap"), range(v, v + 9), axis=1, mode="wrap").copy()
        c = w[4, 4]; w[4, 4] = np.nan
        out.append(np.log(c / np.nanmedian(w) + 1e-9))
    return np.nan_to_num(np.array(out + radial_descriptors(gray) + peak_descriptors(Fr)),
                         nan=0.0, posinf=20.0, neginf=-20.0)


def eda_descriptors(img):
    """The 56 descriptors of the exploratory analysis: colour (col), texture (sp), frequency (fq), compression (cmp)."""
    a = np.asarray(img); f = a.astype(np.float64)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    gray = to_gray(img); g8 = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    d = {}
    # colour
    for name, ch in zip("RGB", (R, G, B)):
        v = ch.ravel()
        d.update({f"col_mean_{name}": v.mean(), f"col_std_{name}": v.std(),
                  f"col_skew_{name}": stats.skew(v), f"col_kurt_{name}": stats.kurtosis(v)})
    rg = np.abs(R - G); yb = np.abs(0.5 * (R + G) - B)
    d["col_colorfulness"] = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    hsv = rgb2hsv(a)
    d["col_sat_mean"], d["col_sat_std"] = hsv[..., 1].mean(), hsv[..., 1].std()
    hh = np.histogram(hsv[..., 0], bins=36, range=(0, 1), weights=hsv[..., 1])[0]
    d["col_hue_entropy"] = stats.entropy(hh + 1e-12, base=2)
    d.update({"col_gray_mean": gray.mean(), "col_gray_std": gray.std(), "col_gray_skew": stats.skew(gray.ravel()),
              "col_gray_kurt": stats.kurtosis(gray.ravel()),
              "col_gray_entropy": stats.entropy(np.bincount(g8.ravel(), minlength=256), base=2)})
    packed = (a[..., 0].astype(np.int32) << 16) | (a[..., 1].astype(np.int32) << 8) | a[..., 2]
    d["col_unique_ratio"] = np.unique(packed).size / packed.size
    d["col_rg_corr"] = np.corrcoef(R.ravel(), G.ravel())[0, 1]
    d["col_gb_corr"] = np.corrcoef(G.ravel(), B.ravel())[0, 1]
    # texture
    d["sp_laplacian_var"] = ndimage.laplace(gray).var()
    d["sp_sobel_mean"] = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)).mean()
    d["sp_brenner"] = np.mean((gray[2:, :] - gray[:-2, :]) ** 2)
    d["sp_edge_density"] = canny(gray / 255.0, sigma=1.5).mean()
    gl = graycomatrix(g8 // 4, distances=[1, 4], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                      levels=64, symmetric=True, normed=True)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        v = graycoprops(gl, prop)
        d[f"sp_glcm_{prop}_d1"], d[f"sp_glcm_{prop}_d4"] = v[0].mean(), v[1].mean()
    p1 = gl[:, :, 0, :].mean(-1)
    d["sp_glcm_entropy_d1"] = -np.sum(p1[p1 > 0] * np.log2(p1[p1 > 0]))
    lbp = local_binary_pattern(g8, P=8, R=1, method="uniform")
    lh = np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size
    d["sp_lbp_entropy"] = stats.entropy(lh + 1e-12, base=2)
    d["sp_lbp_flat_frac"], d["sp_lbp_nonuniform_frac"] = lh[0] + lh[8], lh[9]
    res = noise_residual(gray)
    d["sp_noise_std"], d["sp_noise_kurt"] = res.std(), stats.kurtosis(res.ravel())
    d["sp_neighbor_corr_h"] = np.corrcoef(gray[:, :-1].ravel(), gray[:, 1:].ravel())[0, 1]
    d["sp_neighbor_corr_v"] = np.corrcoef(gray[:-1, :].ravel(), gray[1:, :].ravel())[0, 1]
    ls = np.sqrt(np.clip(ndimage.uniform_filter(gray ** 2, 8) - ndimage.uniform_filter(gray, 8) ** 2, 0, None))
    d["sp_local_var_cv"] = ls.std() / (ls.mean() + 1e-9)
    # frequency
    d.update(zip(RADIAL, radial_descriptors(gray)))
    d["fq_periodic_peak"], d["fq_nyquist_peak"] = peak_descriptors(np.abs(np.fft.fft2(res)))
    # compression: blockiness on the 8 x 8 JPEG grid
    dh, dv = np.abs(np.diff(gray, axis=1)), np.abs(np.diff(gray, axis=0))
    bh = dh[:, 7::8].mean() / (np.delete(dh, np.s_[7::8], axis=1).mean() + 1e-9)
    bv = dv[7::8, :].mean() / (np.delete(dv, np.s_[7::8], axis=0).mean() + 1e-9)
    d["cmp_blockiness"] = 0.5 * (bh + bv)
    return d


# ------------------------------------------------------------------ perturbations
# 12 perturbations brought back to 256 x 256, and 2 kept at their native size (the detector resizes them)
RESIZED = ["jpeg95", "jpeg85", "jpeg75", "jpeg50", "resize0.5", "resize0.75", "resize1.5",
           "blur0.5", "blur1.0", "noise2", "noise5", "crop224"]
NATIVE = ["natcrop224", "nat0.75_jpeg85"]
PERTURBATIONS = ["clean"] + RESIZED + NATIVE


def _jpeg(img, q):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def perturb(img, name, rng):
    if name == "clean":
        return img
    if name.startswith("jpeg"):
        return _jpeg(img, int(name[4:]))
    if name.startswith("resize"):
        k = int(round(N * float(name[6:])))
        return img.resize((k, k), Image.BICUBIC).resize((N, N), Image.BICUBIC)
    if name.startswith("blur"):
        return img.filter(ImageFilter.GaussianBlur(float(name[4:])))
    if name.startswith("noise"):
        a = np.asarray(img, dtype=np.float64) + rng.normal(0, float(name[5:]), (N, N, 3))
        return Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8))
    if name in ("crop224", "natcrop224"):
        x, y = rng.integers(0, 33, 2); c = img.crop((x, y, x + 224, y + 224))
        return c.resize((N, N), Image.BICUBIC) if name == "crop224" else c
    if name == "nat0.75_jpeg85":
        return _jpeg(img.resize((192, 192), Image.BICUBIC), 85)
    raise ValueError(name)


def spectral_all_perturbations(path, i):
    """17 descriptors of image i for every entry of PERTURBATIONS (random streams fixed per image)."""
    img = load_rgb(path)
    rng, rng_nat = np.random.default_rng(1000 + i), np.random.default_rng(5000 + i)
    return [spectral_descriptors(perturb(img, p, rng_nat if p in NATIVE else rng)) for p in PERTURBATIONS]
