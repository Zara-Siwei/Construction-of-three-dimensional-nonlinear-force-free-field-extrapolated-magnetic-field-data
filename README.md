# NLFFF extrapolation from HMI vector magnetograms

`nlfff_optimization.py` reconstructs the magnetic field above one SHARP CEA
patch. The example uses HARP 377 (NOAA 11158) at 2011-02-15 00:00:00 TAI.
The three input maps are included in `data/sharp_cea/`.

## Run

```sh
python -m pip install numpy scipy astropy opencv-python pyvista tqdm
python nlfff_optimization.py
```

The script writes the potential field, the NLFFF field, a diagnostic log and
two field-line plots to `output/harp377_20110215_000000/`. Close the interactive
window to finish. To run without a display, set `PYVISTA_OFF_SCREEN = True` and
`SHOW_INTERACTIVE_WINDOWS = False`.

For another observation, change `HARPNUM` and `T_REC` at the top of the script.
Use the record time in TAI. Place the three files in `data/sharp_cea/`, for example:

```text
hmi.sharp_cea_720s.377.20110215_000000_TAI.Bp.fits
hmi.sharp_cea_720s.377.20110215_000000_TAI.Bt.fits
hmi.sharp_cea_720s.377.20110215_000000_TAI.Br.fits
```

For optional JSOC downloads, install `drms`, set the environment variable
`JSOC_EMAIL` to your registered address and enable `DOWNLOAD_IF_MISSING`.

## Coordinates and output

The local axes point east, north and outward. HMI's theta component points
south, so the input is **(Bp, -Bt, Br)**. The solver uses arrays indexed by
`[x, y, z]`. The FITS primary array is indexed by `[component, z, y, x]`
in Python, in gauss. For example:

```python
from astropy.io import fits

field = fits.getdata("output/harp377_20110215_000000/nlfff_field.fits")
bx, by, bz = field
bottom_by = by[0]  # rows y, columns x
```

The NLFFF bottom plane is the processed boundary, not the native magnetogram.
The script replaces nonfinite input values with zero, crops around strong
radial flux, resizes by area averaging, smooths the maps and subtracts the
mean of the radial component. These choices are configurable. `DXDEG` and
`DYDEG` record the resized horizontal sampling in CEA degrees. The solver
assumes equal unit grid steps; the output is a local box, not a sky WCS.

## Method

The starting field is a horizontally periodic FFT potential field. The
observed vector boundary replaces its bottom plane. The sides and top stay
fixed while the interior relaxes. A cosine taper reduces the contribution of
the sides and top to the objective. Each accepted step reduces the weighted
sum of the squared Lorentz-force proxy divided by field strength squared
and the squared divergence.

The run stops at the iteration limit or when the step search fails.
`diagnostics.csv` records the objective, current-weighted sine of the
field-current angle, relative mean absolute divergence and step length.
Derivatives use grid-cell units. A lower objective alone does not establish
a force-free solution.

This single-frame example uses an FFT initial field and a tapered objective.
It is distinct from the batch solver with tenfold bilinear resampling.

## References

- [Bobra et al. (2014), SHARP data products](https://arxiv.org/abs/1404.1879)
- [Wiegelmann, optimization with a weighting function](https://arxiv.org/abs/0802.0124)
