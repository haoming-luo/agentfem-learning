# Fixed four-tip review

For the paired core and Learning builds install the XDEM extra. The
optional inspection script below also uses PyVista; no rendering window or
network is needed. From this directory run one training at a time, e.g.:

```sh
python case.py --case two --elastic-sheet --sheet-order 2 --mirror-y \
  --crack-face-penalty .01 --domain-samples 16384 --seed 2026 \
  --left-half-length 1 --right-half-length .75 --output long-left
python four_tip_review.py long-left/two/result.json --seal "$SOURCE_PIN" --output check-left
```

Keep the original seal separately in a trusted record. Use fresh output
directories. Repeat with lengths (1, 1) and (.75, 1); on the CLI each
unnamed side defaults to one. In the Python factory an omitted
`right_half_crack_length` still means “same as the first”. Run the paired
orientation check separately:

```sh
python reflection_audit.py long-left/two/result.json long-right/two/result.json \
  --output reflection.json
```

Use the reviewer on trusted local data only. The new review manifest seals
the derived VTU and relates it to the source. No optimizer runs in review.
Neither this manifest nor a successful export is a solver authorization.

## What to inspect

- The four persistent tip IDs, orientation, applied load and physical units
  must survive CSV export. Read normalized comparisons separately. For
  equal cracks compare to [Denda 1999, Table 3, column 27](https://msvlab.ntou.edu.tw/journal/22-6/EJ061199900677.pdf#page=11);
  for unequal cracks use the opening limit of
  [Journal of Mechanics (2021), Eqs. 25, 27 and 29](https://doi.org/10.1093/jom/ufab023).
  Both references are infinite-domain limits for a finite plate study.
- Check original and shifted rings, full area-weighted equilibrium, face
  and edge tractions, refinement and work. The additional
  `xdem.traction_balance(problem, field, order=32)` accepts a planar stress
  sampler in global coordinates. It uses independent
  [Gauss–Legendre rules](https://numpy.org/doc/stable/reference/generated/numpy.polynomial.legendre.leggauss.html)
  on **exterior** edges. It checks prescribed and observed net force and
  moment separately. A zero resultant can hide an unbalanced couple or a
  zero field. This check assumes no body forces, only three gauge
  components, and free crack faces. It cannot establish local equilibrium.
- Verify positive opening and opposing samples, in-plane stress, area,
  surface connectivity and [Warp by Vector](https://docs.pyvista.org/api/core/_autosummary/pyvista.DataSetFilters.warp_by_vector.html).
  Examine `split.vtu` directly, without merging coincident points.
- Compare inner minus outer opening on each slit. Differences of close
  quantities amplify error; individual tip acceptance does not certify
  their difference. Reflection across the crack line is imposed, so zero
  shear is not mixed-mode validation. No active-tip selection or propagation.
