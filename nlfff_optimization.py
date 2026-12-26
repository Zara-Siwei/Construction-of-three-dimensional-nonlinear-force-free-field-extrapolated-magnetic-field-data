"""Single-frame NLFFF extrapolation from HMI SHARP CEA vector maps."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from tqdm import trange


# The sample is NOAA AR 11158, HARP 377, 2011 February 14 at 00:00 TAI.
HERE = Path(__file__).resolve().parent
BR_FILE = HERE / "data" / "sharp_cea" / "hmi.sharp_cea_720s.377.20110214_000000_TAI.Br.fits"
OUTPUT_DIR = HERE / "output"

DOWNSAMPLE = 10
INTERPOLATION = "linear"  # linear or area
WEIGHT = "uniform"        # uniform or cosine
TAPER_CELLS = 5           # sides and top, in coarse grid cells
MAX_STEPS = 10000
INITIAL_STEP = 1e-5
TOLERANCE = 1e-6


def read_map(path):
    with fits.open(path, memmap=False) as hdus:
        image = next(hdu for hdu in hdus if hdu.data is not None)
        data = np.nan_to_num(np.asarray(image.data, dtype=np.float64))
        return data, image.header.copy()


def read_boundary(br_path, factor, interpolation):
    """Return the lower boundary in gauss, indexed by component, x, y."""
    if not br_path.name.endswith(".Br.fits"):
        raise ValueError("Expected a SHARP filename ending in .Br.fits")
    stem = br_path.name.removesuffix(".Br.fits")
    br, header = read_map(br_path)
    bp, hp = read_map(br_path.with_name(stem + ".Bp.fits"))
    bt, ht = read_map(br_path.with_name(stem + ".Bt.fits"))
    for data, meta in ((bp, hp), (bt, ht)):
        if data.shape != br.shape or any(meta[k] != header[k] for k in ("HARPNUM", "T_REC")):
            raise ValueError("Bp, Bt and Br must describe the same SHARP record.")
    # Round down to a whole number of pixels at the requested CEA scale.
    scale = factor * 0.03
    width = int(br.shape[1] * header["CDELT1"] // scale)
    height = int(br.shape[0] * header["CDELT1"] // scale)
    if min(width, height) < 3:
        raise ValueError("Choose a smaller downsampling factor.")
    method = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}[interpolation]
    # Bt is positive southward. The local y axis points north.
    boundary = np.stack([
        cv2.resize(a, (width, height), interpolation=method).T
        for a in (bp, -bt, br)
    ])
    return boundary, header


def grid(shape):
    """Set the longest side to two units and use the same spacing on all axes."""
    step = 2.0 / (max(shape) - 1)
    x, y, z = (step * np.arange(n) for n in shape)
    return x - step * (len(x) / 2), y - step * (len(y) / 2), z


def cell_widths(axis):
    """Trapezoidal integration weights, including half cells at the ends."""
    delta = np.diff(axis)
    return np.concatenate(([delta[0]], delta[:-1] + delta[1:], [delta[-1]])) * 0.5


def estimate_alpha(bottom, x, y):
    """Average the local vertical current-to-field ratio with |Bz| weights."""
    bx, by, bz = bottom
    jz = np.gradient(by, x, axis=0) - np.gradient(bx, y, axis=1)
    local = np.divide(jz, bz, out=np.zeros_like(bz), where=np.abs(bz) >= 1e-10)
    return np.sum(local * np.abs(bz)) / np.sum(np.abs(bz))


def initial_field(bottom, axes, alpha):
    """Integrate the linear force-free Green function over the lower boundary."""
    x, y, z = axes
    nx, ny, nz = map(len, axes)
    field = np.empty((3, nx, ny, nz))
    field[:, :, :, 0] = bottom
    area = cell_widths(x)[:, None, None] * cell_widths(y)[None, :, None]
    source = bottom[2, :, :, None]
    cos_z, sin_z = np.cos(alpha * z), np.sin(alpha * z)
    for j in trange(ny, desc="LFFF initialization"):
        for i in range(nx):
            dx = (x[i] - x)[:, None, None]
            dy = (y[j] - y)[None, :, None]
            radial = np.maximum(np.sqrt(dx**2 + dy**2), 1e-20)
            r = np.sqrt(radial**2 + z**2)
            c, s = np.cos(alpha * r), np.sin(alpha * r)
            gamma = z * c / (radial * r) - cos_z / radial
            dg_dz = (c * (1.0 / (radial * r) - z**2 / (radial * r**3))
                     - alpha * z**2 * s / (radial * r**2) + alpha * sin_z / radial)
            gx = source * (dx * dg_dz / radial + alpha * gamma * dy / radial)
            gy = source * (dy * dg_dz / radial - alpha * gamma * dx / radial)
            gz = source * (z * c / r**3 + alpha * z * s / r**2)
            for k, component in enumerate((gx, gy, gz)):
                # Omit the coincident source, as in the original solver.
                component[i, j, :] = 0.0
                profile = np.sum(np.sum(area * component, axis=1), axis=0) / np.pi / 2
                field[k, i, j, 1:] = profile[1:]
    return field


def boundary_weight(shape, mode, cells):
    if mode == "uniform":
        return np.ones(shape)
    if not 1 <= cells <= (min(shape) - 1) // 2:
        raise ValueError("The cosine taper must fit inside the box.")
    nx, ny, nz = shape
    x, y, z = np.ogrid[:nx, :ny, :nz]
    side = np.minimum(np.minimum(x, nx - 1 - x), np.minimum(y, ny - 1 - y))
    distance = np.minimum(side, nz - 1 - z)
    return 0.5 * (1 - np.cos(np.pi * np.minimum(distance, cells) / cells))


def derivative(f, axis, coordinates):
    """Use centered differences inside the box and one-sided differences at the faces."""
    x = coordinates[axis]
    a = x[1:-1] - x[2:]
    b = x[:-2] - x[1:-1]
    c = x[:-2] - x[2:]
    v = np.moveaxis(f, axis, 0)
    out = np.empty_like(v)
    left = (a / (b * c))[:, None, None]
    center = (1.0 / a - 1.0 / b)[:, None, None]
    right = (b / (c * a))[:, None, None]
    out[1:-1] = v[:-2] * left + v[1:-1] * center - v[2:] * right
    out[0] = (v[0] * ((b[0] + c[0]) / (b[0] * c[0]))
              - v[1] * (c[0] / (b[0] * a[0])) + v[2] * right[0])
    out[-1] = (-v[-3] * left[-1] + v[-2] * (c[-1] / (b[-1] * a[-1]))
               - v[-1] * ((c[-1] + a[-1]) / (c[-1] * a[-1])))
    return np.moveaxis(out, 0, axis)


def curl(vector, axes):
    x, y, z = vector
    return (
        derivative(z, 1, axes) - derivative(y, 2, axes),
        derivative(x, 2, axes) - derivative(z, 0, axes),
        derivative(y, 0, axes) - derivative(x, 1, axes),
    )


def cross(a, b):
    return tuple(a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1)))


def evaluate(field, axes, weight, volume):
    """Evaluate L and the relaxation direction for the same field."""
    current = curl(field, axes)
    div = sum(derivative(f, i, axes) for i, f in enumerate(field))
    b2 = sum(f**2 for f in field)
    lorentz = cross(current, field)
    omega = tuple(np.divide(q - div * f, b2, out=np.zeros_like(f), where=b2 > 0)
                  for q, f in zip(lorentz, field))
    omega2 = sum(q**2 for q in omega) * weight
    objective = np.sum(volume * b2 * omega2)
    weighted = tuple(q * weight for q in omega)
    first = curl(cross(weighted, field), axes)
    second = cross(weighted, current)
    dot = sum(q * f for q, f in zip(weighted, field))
    force = np.stack([
        first[i] - second[i] - derivative(dot, i, axes)
        + weighted[i] * div + omega2 * field[i]
        for i in range(3)
    ])
    return objective, force


def relax(field, axes, weight, max_steps):
    """Keep all six faces fixed and halve the step when L increases."""
    vx, vy, vz = (cell_widths(axis) for axis in axes)
    volume = vx[:, None, None] * vy[None, :, None] * vz[None, None, :]
    interior = np.s_[:, 1:-1, 1:-1, 1:-1]
    value, force = evaluate(field, axes, weight, volume)
    step = INITIAL_STEP
    for iteration in trange(1, max_steps + 1, desc="NLFFF optimization"):
        if value == 0:
            return field, iteration - 1, value, "zero_objective"
        trial = field.copy()
        dt = step
        while dt > step / 10000:
            trial[interior] = field[interior] + force[interior] * dt
            new_value, new_force = evaluate(trial, axes, weight, volume)
            if not np.isfinite(new_value):
                raise FloatingPointError("Nonfinite optimization objective.")
            if abs((new_value - value) / value) < TOLERANCE:
                return trial, iteration, new_value, "tolerance"
            if new_value < value:
                field, value, force = trial, new_value, new_force
                step = dt * 1.01
                break
            dt *= 0.5
        else:
            return field, iteration, value, "step_limit"
    return field, max_steps, value, "iteration_limit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--br", type=Path, default=BR_FILE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--factor", type=int, default=DOWNSAMPLE)
    parser.add_argument("--interpolation", choices=["linear", "area"], default=INTERPOLATION)
    parser.add_argument("--weight", choices=["uniform", "cosine"], default=WEIGHT)
    parser.add_argument("--taper", type=int, default=TAPER_CELLS)
    parser.add_argument("--iterations", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    if args.factor < 1 or args.iterations < 1:
        parser.error("The factor and iteration count must be positive.")
    name = args.br.name.removesuffix(".Br.fits")
    output = args.output or OUTPUT_DIR / f"{name}_{args.factor}x_{args.interpolation}_{args.weight}.fits"
    if output.exists():
        raise FileExistsError(f"Choose a different output path: {output}")

    bottom, source = read_boundary(args.br, args.factor, args.interpolation)
    nx, ny = bottom.shape[1:]
    axes = grid((nx, ny, min(nx, ny)))
    weight = boundary_weight((nx, ny, min(nx, ny)), args.weight, args.taper)
    scale = bottom[2].max()
    if scale <= 0:
        raise ValueError("The lower boundary must contain a positive Br pixel.")
    normalized = bottom / scale
    alpha = estimate_alpha(normalized, *axes[:2])
    field = initial_field(normalized, axes, alpha)
    field, steps, objective, reason = relax(field, axes, weight, args.iterations)
    cube = field * scale
    if not np.isfinite(cube).all() or not np.allclose(cube[..., 0], bottom):
        raise ValueError("Invalid field or changed lower boundary.")

    header = fits.Header()
    header["BUNIT"] = "G"
    header["AXORDER"] = ("CXYZ", "NumPy array: component, x, y, z")
    header["BCOMP"] = ("Bx,By,Bz", "West, north, outward")
    header["BYSIGN"] = (-1, "By = -HMI Bt")
    header["HARPNUM"] = source["HARPNUM"]
    header["T_REC"] = source["T_REC"]
    header["DOWNSAMP"] = args.factor
    header["INTERP"] = args.interpolation
    header["WEIGHT"] = args.weight
    header["TAPER"] = args.taper if args.weight == "cosine" else 0
    header["INIT_ALP"] = (alpha, "Initial alpha in solver coordinates")
    header["NITER"] = steps
    header["STOP"] = reason
    header["OBJFINAL"] = objective
    output.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(cube, header).writeto(output, checksum=True)
    print(f"{output}\n{cube.shape}, alpha={alpha:.8g}, {steps} steps, {reason}, L={objective:.8g}")


if __name__ == "__main__":
    main()
