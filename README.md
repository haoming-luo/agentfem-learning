# AgentFEM-Learning

[AgentFEM Website](https://agentfem.com/) · [中文官网](https://agentfem.com/zh/)

Train a model on finite-element results, check it on new cases and decide
when to run the solver again. AgentFEM-Learning is the optional companion
to [AgentFEM](https://github.com/haoming-luo/agentfem). You can use your
own models with the core alone.

## Start with a released core

In an existing AgentFEM environment (Python 3.11 or 3.12), add the companion:

```bash
python -m pip install "agentfem-learning==0.1.0"
python -m agentfem.cli extensions --json
```

The base install does not require PyTorch. Add `[xdem]`, `[neuraloperator]`
or `[constitutive]` to the companion package name for the corresponding runtime.
For a **new** full environment with the released core and all three extras,
use [environment-ai.yml](environment-ai.yml): `conda env create -f environment-ai.yml`.
It requests PyTorch separately from AgentFEM. Conda is not required for
data-only work. A Python-only install does not supply the finite-element backend.

From the [source tree](https://github.com/haoming-luo/agentfem-learning/tree/v0.1.0),
compare a fitted elastic law with a nominal one. Specimen A supplies the fit,
B selects the law, and C tests the frozen choice. These are synthetic histories.

```bash
python examples/history_selection.py
```

The wheel installs the providers; examples ship in the source archive.
This branch targets AgentFEM 0.6.2 and main, with a compatibility job for
0.5.2. The [field workbench](docs/workbench.md) and the environment doctor below
are development features, not commands in Learning 0.1.0.

## Preview: route a prediction to a solver

With the [paired development build](#installation-during-development),
run this from the source directory. No weights, GPU or training required.

```sh
python examples/structural_transfer/quickstart.py
```

A 1 kN load stretches a tapered bar. The same program gives two answers:

| Taper | Tip displacement | Source |
| ---: | ---: | --- |
| 0.24 | 44.91 μm | Interpolation, checked against force balance |
| 0.65 | 38.52 μm | Outside the sampled range: analytical solution |

Look at `selection.accepted` and each query’s `source`. The second answer
does not count as a successful prediction. [Read the model](examples/structural_transfer/quickstart.py)
or try a [two-hole plate with finite-element references](examples/structural_transfer/README.md).

## Choose a workflow

| I want to… | Start here |
| --- | --- |
| Fit, buy more reference cases and review a model | [Field workbench](docs/workbench.md) · [Runnable study](examples/model_releases/active.py) |
| Check a private model without sharing weights | [Author and reviewer kit](examples/field_review_kit/README.md) · [Offline summary](docs/review_summary.md) |
| Compare fields from different meshes or solvers | [Common probes](examples/independent_fields/README.md) |
| Learn a field across loads or geometries | [FNO and GINO](docs/neural_operators.md) · [Sampling budget](examples/budgeted_fields/README.md) |
| Test a material with memory | [DENIM laboratory](docs/material_memory_and_denim_lab.md) |
| Check stresses at crack tips | [Experimental XDEM](docs/xdem_fracture_contract.md) |
| Switch models or limit fallback solves | [Releases and reference calls](examples/model_releases/README.md) |
| Use predictions only as solver initial guesses | [Checked starts](examples/checked_starts/README.md) · [New grids](examples/checked_starts/transfer.md) |

## Installation during development

For the workbench, install this checkout with `python -m pip install .`
in your AgentFEM 0.6.2 environment. Run `python -m agentfem_learning doctor`
for a metadata-only check. After installing optional providers, test their
imports with `python -m agentfem_learning doctor --probe --require xdem neuraloperator constitutive`.
Request only the providers you need. Run `agentfem doctor` separately to
check the actual solver. Neither diagnostic certifies a trained model.

For joint development, use matching AgentFEM and Learning checkouts in one
isolated environment. See [trusted field inference](docs/deployment.md) for
the additional core capability required for guarded deployment.

For the bar and the [answer-only kit](examples/field_review_kit/README.md),
use an environment with the matching AgentFEM core and NumPy. These examples
need the new field APIs, not just a particular version number. They do not
import this companion. Use the **source archive or checkout** for the examples;
the wheel installs the runtime.

<details>
<summary>Install optional providers for training and simulation</summary>

For a conda-forge FEniCSx environment, install PyTorch from conda-forge so it
shares the environment's OpenMP runtime:

```bash
mamba install -n fenicsx-env -c conda-forge pytorch
conda activate fenicsx-env
python -m pip install -e ../agentfem
python -m pip install -e '.[xdem,neuraloperator,constitutive]'
python -m pip check
```

Run these commands from this repository root with the AgentFEM source tree in
the sibling `../agentfem` directory. Select only the extras you need.

Do not use `KMP_DUPLICATE_LIB_OK` to conceal duplicate OpenMP runtimes. On
Apple Silicon the conda-forge build also exposes the PyTorch MPS device. The
reference case defaults to reproducible CPU `float64`; use
`--device mps --dtype float32` when faster exploratory training is preferred.

</details>

## Why a companion project

Use AgentFEM core directly when a laboratory already owns a model:

```python
step = model.step(target=spec, executor=my_solver)
```

Use AgentFEM-Learning when a maintained method binding, dependency policy,
standard artifacts, readable example, and independent benchmark are valuable.
The repository is broad; its scientific subdomains remain narrow:

```text
agentfem_learning
  neural_fields
    xdem
  neural_operators
    neuraloperator       # FNO/TFNO grids + GINO registered geometries
  learned_constitutive   # PyTorch runtime + registered material architectures
```

See the [development roadmap](docs/roadmap.md) for the evidence required before
new providers or maturity claims are added. The method-neutral fracture/XDEM
boundary is specified in the
[fracture-field contract](docs/xdem_fracture_contract.md).

Three provider families share the AgentFEM workflow:

```text
NeuralFieldSpec -> AgentFEM Step Provider -> PyTorch energy optimization
                -> SimulationResult -> field artifact + verification evidence

NeuralOperatorSpec + ScientificFieldDataset -> official NeuralOperator FNO/TFNO/GINO
                -> held-out field evidence + reloadable model artifact

LearnedConstitutiveSpec -> verified local bundle -> batched material update
                -> state + energy + diagnostics + consistent tangent
```

## Run the reference cases

<details>
<summary>Material selection, neural operators and fracture: commands and examples</summary>

Select a material model offline, without weights or a training run:

```bash
python examples/history_selection.py
```

The [material comparison](examples/history_selection.py) fits an elastic
modulus on one synthetic specimen and holds back another for confirmation.
The tapered bar requires `select_field_model` and `predict_fields` in the core.

```bash
python examples/mode_iii_tip/case.py --output outputs/mode_iii_tip
python examples/vector_mixed_mode_tip/case.py
python examples/finite_domain_benchmarks/case.py --case xvem
python examples/finite_domain_benchmarks/case.py --case center_exact
python examples/finite_domain_benchmarks/case.py --case center
python examples/finite_domain_benchmarks/case.py --case two
python examples/fno_heat_operator/case.py --output outputs/fno_heat_operator
python examples/gino_geometry_operator/case.py --output outputs/gino_geometry_operator --smoke
python examples/learned_constitutive_denim/case.py --bundle models/denim-expanded
```

The heat example is a real FEM-to-operator path: AgentFEM solves a family of
steady conduction cases, samples source and temperature fields on a declared
observation grid, fingerprints the resulting `ScientificFieldDataset`, and
trains an official NeuralOperator FNO through `model.step(...)`. A second set
of FEM cases uses independent parameter values and a finer observation grid.
The returned `SimulationResult` contains held-out and resolution-transfer
physical-field errors, bounded training history, exact dataset identities,
model state, and any unresolved scientific checks.

```python
extensions.load_extension("agentfem-learning.neuraloperator")

result = model.step(
    target=operator_spec,
    dataset=field_dataset,
    n_modes=(8, 8),
    hidden_channels=32,
    output="outputs/heat_operator",
).solve_result()
```

See [neural operators](docs/neural_operators.md) for the capability boundary,
artifacts, reload API, and the distinct structured-grid and geometry-aware paths.
For a limited simulation budget, [compare fixed and adaptive sampling](examples/budgeted_fields/README.md)
on the same unseen plates, including a shape change the predictor can fail.
See the [material-memory and DENIM laboratory](docs/material_memory_and_denim_lab.md)
for the learned-constitutive workflow and its verification boundary.

The `xvem` and `center_exact` commands are public extended patch tests and
should be accepted. The latter supplies the exact Westergaard field throughout
the domain and is therefore not a predictive center-crack solve. The `center`
and `two` commands remain predictive promotion candidates: they may finish
successfully while `published_benchmark.json` correctly says `failed`.
Promotion requires the full convergence ledger in the roadmap.

The four required numerical axes use one bounded-memory entry point:

```python
report = xdem.run_finite_domain_convergence(
    specification,
    training_options,
    network_layers=((32, 32), (48, 48, 48)),
    integration_counts=(2048, 4096),
    seeds=(2026, 2027),
    ring_resolutions=((20, 80), (32, 128)),
    output="outputs/xdem_convergence.json",
)
```

Cases run sequentially by design. Each trained network is reduced to metrics
and per-tip evidence and then released before the next case starts; parallel
campaign execution is deferred until it has an explicit device-memory budget.

The installed-package acceptance gate consumes that ordinary result rather
than running a private test path:

```bash
python acceptance_gate.py outputs/mode_iii_tip/result.json \
  --core-wheel "$CORE_WHEEL" --extension-wheel "$COMPANION_WHEEL" \
  --core-commit "$CORE_SHA" --companion-commit "$COMPANION_SHA" \
  --report outputs/extension-acceptance.json
```

Supply the exact local wheels used by pip and the full source commit IDs
recorded at build time. The gate compares installer hashes and installed
package contents against the wheels (excluding bytecode caches), checks extension
discovery and provider registration, and verifies result integrity. Source
IDs are build metadata, not a signed attestation. For local development only,
`--runtime-only` (alias `--allow-source-install`) exercises the result contract without certifying a
wheel installation. Without a matching wheel receipt, `core_modified` is
unknown, not false. This post-run check alone cannot establish that core
files remained unchanged throughout execution. For promotion use the core
isolated-project gate with before/after installation digests.

The [XDEM project](examples/xdem_project/agentfem.toml) declares the extension
in its project file. With both wheels installed, run
`agentfem check --project examples/xdem_project` followed by
`agentfem run --project examples/xdem_project`. The main-core CI job also
executes this project through AgentFEM's isolated extension gate. This
checks a Mode III reference workflow, not arbitrary crack growth.

The vector-elastic model is equally short:

```python
from math import pi

from agentfem_learning.neural_fields.xdem import vector_tip_spec

result = model.step(
    target=vector_tip_spec(
        assumption="plane_stress",
        k_i=1.0,
        k_ii=0.5,
        crack_angle=pi / 6,
    ),
    epochs=500,
    output="outputs/vector_mixed_mode_tip",
).solve_result()
```

Its result contains `U` and `S` field records, paired crack-face traces, and a
`stress_intensity.json` artifact generated through AgentFEM's common LEFM
interaction-integral contract.

The finite-domain public language remains problem-oriented:

```python
from agentfem import fracture
from agentfem_learning.neural_fields import xdem

cracks = fracture.crack_set(
    fracture.segment("lower", start=(-1.0, -0.5), end=(1.0, -0.5)),
    fracture.segment("upper", start=(-1.0, 0.5), end=(1.0, 0.5)),
)
problem = xdem.static_crack_problem(
    domain=xdem.rectangular_domain((-3.0, 3.0, -2.0, 2.0)),
    material=material,
    cracks=cracks,
    conditions=(
        xdem.displacement_bc("fixed_bottom", "bottom", (0.0, 0.0)),
        xdem.traction_bc("pull_top", "top", (0.0, 1.0e6)),
    ),
)
result = model.step(
    target=xdem.finite_domain_spec(problem),
    output="outputs/two_cracks",
).solve_result()
```

For remote-traction benchmarks, use `xdem.point_displacement(...)` only as a
minimal rigid-body gauge, or start from
`xdem.center_crack_domain_problem(...)` and
`xdem.two_collinear_cracks_domain_problem(...)`. These factories embed the
published normalization and make the provider write
`published_benchmark.json`; they do not pre-approve the numerical result.

The result keeps four stable tip identities and four independent
`K_I/K_II/J` ring reports. It also writes one ParaView VTU with duplicated
coincident crack faces, preserving both one-sided displacement values through
explicit `CrackSide` and `CrackId` arrays. `experimental_solver` means that the
workflow is executable; it is not promoted to an externally validated
interacting-crack solver until the public benchmark and multi-axis convergence
gates in the roadmap pass.

The user-facing model remains short:

```python
from agentfem import extensions, models, studies
from agentfem_learning.neural_fields.xdem import mode_iii_tip_spec

extensions.load_extension("agentfem-learning.xdem")

model = models.create(
    study=studies.static_solid(
        dimension=2,
        assumption="plane_strain",
        name="mode_iii_neural_field",
    ),
    name="williams_mode_iii_tip",
)

step = model.step(
    target=mode_iii_tip_spec(),
    epochs=500,
    output="outputs/mode_iii_tip",
)
result = step.solve_result()
```

The output directory contains:

- `result.json`: portable AgentFEM result and verification manifest;
- `mode_iii_field.npz`: coordinates, prediction, and analytical reference;
- `crack_geometry.json`: stable crack and crack-tip identity;
- `integration_evidence.json`: training, held-out, and refined integration;
- `model_state.pt`: PyTorch state dictionary and scientific specification.

</details>

## What the first reference proves

<details>
<summary>XDEM: what passed and what remains experimental</summary>

The XDEM providers are experimental. The packaging regression is a normalized
Williams Mode-III field. The first vector-elastic reference adds plane stress,
plane strain, Mode I/II mixtures, arbitrary crack-tip translation and
orientation, two-sided displacement output, and common ring-resolved SIF/J
evidence on the same slit annulus. An experimental finite-domain XDEM-D
provider additionally accepts rectangular domains, constant displacement and
traction boundaries, spatial hard Dirichlet data, multiple separated straight
cracks, and an inactive boundary crack mouth with explicit active-tip identity.
Its area-conserving cut-domain quadrature records the side of every straight
crack at every integration point and keeps training, validation, and refinement
rules independently fingerprinted.
The public mixed-mode X-VEM and two-tip Westergaard extended patch tests are
accepted; they verify exact boundary enforcement, enrichment reproduction,
two-sheet kinematics, and independent SIF/J extraction, not predictive crack
interaction. A separate [traction-driven sensitivity study](docs/xdem_fracture_contract.md#separating-approximation-and-extraction-errors)
checks four tips against a published collinear reference at fixed domain
size, including the difference between inner and outer tips. The
[unequal-length example](docs/xdem_fracture_contract.md#unequal-cracks-a-four-tip-check-without-leftright-symmetry)
also checks what changes when the longer crack switches sides. It does not claim
curved or intersecting cracks, crack growth, phase-field fracture, or external
multi-crack validation.

- residual-only PINN vocabulary is not required for an energy method;
- the physical energy, conditions, sampling, and Williams enrichment remain
  visible in an AgentFEM `NeuralFieldSpec`;
- the executable trainer is selected through AgentFEM's ordinary
  `model.step(...)` provider mechanism;
- loss history, predicted field, model state, software identity, and
  independent analytical checks return in one `SimulationResult`;
- the crack jump exists only on the declared branch cut—feature engineering is
  not allowed to introduce autograd-invisible internal discontinuities.

The accepted reference checks cover displacement, prescribed boundaries,
strain energy, crack opening jump, independent integration consistency, and,
for vector elasticity, (K_I), (K_{II}), (J), and extraction-domain
variation. The field artifact preserves paired one-sided crack-face samples
instead of averaging the discontinuity away.

</details>

## Architectural boundary

AgentFEM owns scientific meaning, the user-executor boundary, provider
discovery, result evidence, and the human/agent workflow. This companion's
XDEM subdomain owns PyTorch training and XDEM-style representations. The public
XDEM research repository is not copied or vendored into this package.

A later provider may bind reviewed upstream implementations for general-domain
discrete fracture, phase-field fracture, and crack propagation. Each
capability must receive its own benchmark and maturity label before being
advertised.

## Upstream method and attribution

The Extended Deep Energy Method repository describes discontinuity and
Williams crack-tip enrichments for discrete fracture as well as continuous
phase-field variants:

- [Yizheng Wang et al., XDEM repository](https://github.com/yizheng-wang/XDEM)
- *Towards Unified AI-Driven Fracture Mechanics: The Extended Deep Energy
  Method (XDEM)*, arXiv:2511.05888 (2025)

This provider is an independent AgentFEM integration and is not presented as an
official upstream distribution.
