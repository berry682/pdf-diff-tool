"""Stage-2 evaluation harness.

Two pieces:

* :mod:`stage2_scoring.eval.synth` — turn an original chunk list into a *synthetic*
  revision by applying known operations (insert / delete / modify / move) and
  emit the ground-truth labels for the transformation.
* :mod:`stage2_scoring.eval.evaluate` — run the full scoring pipeline on the
  ``(original, synthetic revision)`` pair and score the result against the ground
  truth: precision/recall for unchanged / added / removed / changed, plus the
  count of true changes that the floor pushed into add/remove (the calibration
  signal).

The harness is deliberately self-contained and deterministic so it can drive
threshold calibration in the final step.
"""
