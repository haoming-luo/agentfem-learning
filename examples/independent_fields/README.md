# Can two solvers reproduce the same field?

Start with **where to measure**, not how either solver stores its nodes.
An author may use any simulator or import archived results. No live
plugin, model loader or installation of that simulator is needed to
check a submission. The worked exercise uses [scikit-fem](https://scikit-fem.readthedocs.io/en/latest/gettingstarted.html)
and AgentFEM/DOLFINx. Neither is a learned model.

## Exchange boundary

Use the paired AgentFEM development wheel with
`learning.FieldSignature.submit_samples` on both sides. The review
needs only the core and NumPy. Use a separate author environment with
SciPy and [scikit-fem 12.0.1](https://pypi.org/project/scikit-fem/12.0.1/)
for the external runs. Use the normal DOLFINx installation for the
AgentFEM writer. Run once in serial. These are examples in this source
checkout, not mandatory dependencies of either package.

```python
from question import POINTS, PUBLIC, SPEC, inputs

request = inputs(PUBLIC)
# Replace this with your own extraction at the supplied ordered physical points.
samples = sample_my_results(request["b"], POINTS)  # (15 cases, 323 probes), K
data = SPEC.submit_samples(request, {"rise": samples}, revision="my-mesh-4:v1")
data.write("answers")
print(data.fingerprint)
```

Use a fresh directory. Keep the printed pin separately. Revisions
are public labels; do not put credentials or private paths in them.
Inspect the two files before any transfer. The reviewer owns the
question, inputs and reference. Their side reads:

```python
from agentfem import datasets
from question import SPEC, inputs

data = datasets.ScientificFieldDataset.read("answers")
replay = SPEC.bind_submission(data, expected_fingerprint=recorded_pin)
observed = replay(inputs(("12", "28")))["rise"]  # validation rows, exact input only
```

This is the entire generic adaptation. It never calls an inference engine,
pretends to have tested one, or interpolates missing inputs. It checks
names, shape, unit contract, physical bounds, ordering identity and content;
it cannot detect an author **mislabeling** compatible numbers by inspection.
The reviewer below additionally requires the specified solver and refinement
sequence; edit the study design *before* collecting data for another source.

## 1. Replace the model, keep the reviewer

From this directory, generate a 1 m conductivity-gradient rod and an
intentionally constant-conductivity control:

```sh
python rod.py rod
python rod.py wrong-rod --constant
```

Use the unchanged [starter reviewer](../field_review_kit) with each
printed fingerprint. Set the shell variables to independently saved values.

```sh
python ../field_review_kit/review.py freeze rod "$rod_pin" rod-plan
python ../field_review_kit/review.py confirm rod "$rod_pin" rod-check --plan "$plan"
python ../field_review_kit/review.py freeze wrong-rod "$wrong_pin" rejected
```

The last command is expected to exit 2 with `no_candidate`.
The 127 linear elements do not align with the 63 interior probes.

## 2. Cross-check nonmatching meshes

Run each writer in the matching environment. In the reviewer directory
keep the subdirectories `agentfem`, `external`, `swapped` under one root.

```sh
python solve.py agentfem run/agentfem
python solve.py external run/external
python solve.py external run/swapped --swap
```

The first two commands print three pins each, **coarse to fine**.
The deliberately misregistered control prints one. Supply them in
that order with the logs from the authors. Keep the frozen seal separately.

```sh
python compare.py run plan --agentfem "$a0" "$a1" "$a2" --external "$e0" "$e1" "$e2" --swapped "$s2"
python compare.py run checked --agentfem "$a0" "$a1" "$a2" --external "$e0" "$e1" "$e2" --swapped "$s2" --frozen plan --seal "$plan_seal"
```

Require two `frozen` reviews and a `no_candidate` for the swapped control.
Confirmation reads the pinned plan and rechecks all sources **before**
scoring test cases. Exit 3 means a completed decision failed its gate.
The local `checked/result.json` contains each field evaluation and a
separate `metadata.diagnostics` mesh study. Read `metadata.accepted`
for the joint decision; a single passing field summary is insufficient.
Optional [minimal summaries](../../docs/review_summary.md) can be read
with entries `agentfem` and `external`. No upload occurs.

### What is measured

Unit square in metres, steady scalar conduction, conductivity
10 W/(m K), zero rise on the entire perimeter. The source in W/m³ is

$$
q=100\pi^2[2\sin(\pi x)+5b\sin(2\pi x)]\sin(\pi y).
$$

Each author solves the weak form independently. The reviewer uses
$T=10\sin(\pi x)[1+2b\cos(\pi x)]\sin(\pi y)$ K.
Geometry is fixed, the load varies. Ordered interior probes, **not** mesh
nodes: $(x_i,y_j)=((i+\sqrt{2}/3)/17,(j+\sqrt{3}/4)/19)$, x fast.
All points must be in [0,14] K. Three nested grids per code double both
subdivisions starting at 12 × 10 Q1 rectangles and 13 × 11 bisected
cells with P1 triangles. Each level has the same 15 load cases.

The finest-mesh checks reserve 2 validation, 9 calibration and 4 test
cases; see [question.py](question.py). Require relative sampled L² and
relative sampled peak discrepancy each ≤0.5%, with at least 90% observed
test coverage of the calibrated bound. Four cases do not establish a
population guarantee. The analytical answer is public, not blind.
After confirmation, independently require those two errors on **all**
15 cases for both codes and external vs AgentFEM, and last observed
L² order ≥1.7 against the exact solution for each code. These are local
acceptance choices, not universal accuracy thresholds. Peaks alone can
miss a transposition. There is no FE norm, field extrapolation or
cross-machine validation claim.

For a local acceptance run with **both** author environments' dependencies:
`AGENTFEM_REQUIRE_SAMPLES=1 python -m pytest tests/test_independent_fields.py`
from the companion repository root. The [scikit-fem API](https://scikit-fem.readthedocs.io/en/latest/api.html)
documents the assembly, condensation and physical probe operators.
