# A field model in two rooms

Can a reviewer check your predictions without your weights? Yes, for the
**exact answers submitted**. No training, server, GPU or remote model.
Use trusted copies of this kit, Python 3.11+ with NumPy and the paired
AgentFEM core wheel. The original 0.5.6 and unmodified development base
lack this feature. A version number alone is not a compatibility test.
Run the commands below from the kit directory, in a fresh workspace.

## The question

A 1 m rod conducts heat. With x in m, k(x) = 10(1 + a x) W/(m K),
the left end has zero temperature rise, and k dT/dx = 100 W/m².
Predict temperature **rise**, K, at 65 increasing, equally spaced points
including both ends. The reference integrates the 1D conduction equation:
T(x) = 10 log(1 + a x)/a. No FE solve is claimed.

Development reserves two cases (the example fits nothing), validation
has two, calibration nine, confirmation four. Reject worst-case sampled
relative L2 **or** relative absolute peak error over 2%. The 90% marginal
calibration rank is 9 of 9. The four confirmation rows are a public wiring
test, not an estimate of real-world accuracy or coverage. In a study,
retire used tests and split by independent specimen, not by probe.

## Author · problem.py and author.py only

```sh
python author.py answers
```

Keep the printed fingerprint. Give the reviewer only `answers/manifest.json`
and `answers/arrays.npz`, plus that fingerprint via a trusted record.
Inspect them first: all challenge inputs and outputs are visible as are
the model revision, field conventions and check results. No weights are
required. Do not put private paths or tokens into your revision.

To substitute your model, change **only your copy of author.py**.
`predict(request)` receives a read-only mapping from `a` to a (batch,)
array. Return `{"rise": values}` with shape (batch,65). Process any batch
size, including one. Check geometry, location, units and probe order;
supply your own matching signature and a revision covering code and
weights. Do not use the evaluator or send your executable. The second
order polynomial is an approximation, not a trained model.

## Reviewer · your own problem.py and review.py only

Use your trusted copy, not a script inside someone's answers. Replace
placeholders below with the printed strings (no angle brackets).
Save the first plan ID separately. A frozen plan is **not** an acceptance.

```sh
python review.py check answers FINGERPRINT
python review.py freeze answers FINGERPRINT frozen
python review.py confirm answers FINGERPRINT confirmed --plan PLAN_ID
python review.py inspect confirmed CONFIRMED_SEAL
```

`check` reads the two data files only. It requires exactly the 15 public
requests, in any order, and the question's units and layout. It does not
load labels, score a model or create a result. `ready_for_review` means
that intake succeeded, **not** that the answers were correct. The kit
allows at most 1 MiB for the manifest plus the larger of the stored and
expanded array archive. Use a dedicated directory with only the two
regular files, not links. Keep the files unchanged during review.

`freeze` validates answer coverage and conventions, selects on validation
and calibrates. `confirm` reproduces that decision **before** test reference
access. A mismatched plan is refused. `inspect` checks an existing local
result against a separately recorded seal without the arrays or author.
Use fresh output directories: existing runs are never overwritten.
`result.json` is the reviewer's local SimulationResult, **not** a file
to publish blindly. It includes runtime details such as paths. See
`metadata.field_evaluation` for gates, error drivers, request partitions
and identities. Preserve the input dataset separately to re-score later.
Failure to read an input is not an accuracy measurement.

## Negative control

```sh
python author.py weak --negative
python review.py freeze weak WEAK_FINGERPRINT rejected
```

The second command must exit 2 with `no_candidate`, a local failure
record and **no plan**. An invalid fingerprint or changed protocol exits
nonzero without confirmation. Do not relax the threshold or turn answers
into a live surrogate. For a new challenge, replace both the physical
definition and the independent reference, freeze the checks and control
access to the labels. Do not tune on prospective cases.

## Scope and prior art

This is a public, deterministic rehearsal. In a real review the model
owner sees requests, not references. The reviewer cannot audit omitted
training data, certify inference timing, or rule out a table lookup from
answers alone. Files are for known partners; limit archive sizes locally.
No external services are called. A digest identifies content, not authorship.

- The separation of answers from scoring follows the
  [Codabench result-submission pattern](https://docs.codabench.org/v1.36/Organizers/Benchmark_Creation/Competition-Design/).
- [Grouped splits](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
  and [data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
  inform the protocol; input equality checks are not a substitute for grouping.
- The array reader uses [NumPy without pickle](https://numpy.org/doc/stable/reference/generated/numpy.load.html).
  The kit keeps the existing ScientificFieldDataset format.
