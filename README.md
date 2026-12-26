# NLFFF extrapolation from SHARP CEA maps

The example uses NOAA AR 11158 (HARP 377), 2011 February 14 at 00:00 TAI.
The three magnetograms are in `data/sharp_cea/`.

![Selected field lines above AR 11158](output/ar11158.png)

The bottom plane shows the radial field. The line colors give the local
field strength on a logarithmic scale. The tubes widen with height for
visibility.

## Run the example

From the repository root, with Python 3.9 or later:

```sh
python -m pip install numpy astropy opencv-python tqdm
python nlfff_optimization.py
```

The example produces a 74 × 37 × 37 field in `output/`. Use `--output` to
choose a different file for a repeat run. The script will not overwrite
an existing cube. To use another record,
pass the path to its `.Br.fits` file with `--br`. Keep `.Bp.fits` and `.Bt.fits`
beside it with the same prefix. The script checks the HARP number and record time.

## Settings

| Option | Default | Meaning |
| --- | --- | --- |
| `--factor` | 10 | Target pixel width in multiples of 0.03 CEA degrees |
| `--interpolation` | linear | Bilinear sampling; use `area` for area averaging |
| `--weight` | uniform | Unit weight throughout the box; `cosine` tapers the sides and top |
| `--taper` | 5 | Width of the cosine taper in grid cells |
| `--iterations` | 10000 | Maximum number of relaxation steps |

For example, to change only the boundary weighting:

```sh
python nlfff_optimization.py --weight cosine --taper 5
```

Area averaging combines all pixels covered by a coarse cell. Opposite
polarities can cancel within that cell. Bilinear interpolation uses a
smaller neighborhood. Both choices affect the resolved field gradients.
The cosine taper changes the weight of the force and divergence terms
near the sides and top, leaving the prescribed boundary values fixed.

## Field and coordinates

The local axes point west, north and outward. The input is `(Bp, -Bt, Br)`
because the HMI theta component points south.
Missing values are replaced by zero. The height in grid cells equals the
shorter horizontal dimension. The solver divides the field by the maximum
positive bottom Bz and restores gauss before writing. It estimates a single
alpha from the lower boundary and integrates the linear force-free Green
function to initialize the volume. The six faces stay fixed during relaxation.
The solver adjusts the interior to reduce the Lorentz force and divergence.
It halves the step if the objective increases and stops when the relative
change falls below 1e-6 or a step or iteration limit is reached.

The primary FITS array is **(component, x, y, z)** in NumPy. No further sign change
or array flip is needed.

```python
from astropy.io import fits

path = "output/hmi.sharp_cea_720s.377.20110214_000000_TAI_10x_linear_uniform.fits"
bx, by, bz = fits.getdata(path)
bottom_by = by[:, :, 0]
```

The FITS header records the settings, initial alpha
in solver coordinates, number of steps and stopping reason. `OBJFINAL` is
evaluated on the field actually written. A small relative change in the
objective alone does not measure the residual force or divergence.

## References

- [Bobra et al. (2014), SHARP data products](https://arxiv.org/abs/1404.1879)
- [Wiegelmann, optimization with a weighting function](https://arxiv.org/abs/0802.0124)
