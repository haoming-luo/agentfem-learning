# First-use rehearsal · human or AI agent

Use a fresh directory and the supplied Python environment. Work offline.
Do not install software, modify AgentFEM, change thresholds or fetch data.
If the installed core lacks this feature, stop and report feature_missing.
Separate setup time from work time.

1. In an author folder with only problem.py and author.py, generate the
   given approximation and the negative control. Record both fingerprints.
2. In a different folder with trusted problem.py and review.py, accept
   only the two answer folders and the two recorded pins. Do not import
   or call the author's script. Run the read-only answer check. Show that
   a stale fingerprint fails without creating a run. Freeze and record
   the resulting plan.
3. Confirm the viable submission with that plan, record its seal, then
   inspect the saved local result without needing a model or answer files.
   Keep the negative result and explain its status and exit code.
4. Deliver the local records, timings, core wheel identity, number of core
   files changed, blockers and a short account of the physical quantity,
   limits, observed coverage, and why this is not deployment approval.
   No external upload. Do not count a maintainer's rehearsal as a field trial.

Independent model owners: replace the callable and revision with your
own before step 1. Keep all code, weights and training material local.
