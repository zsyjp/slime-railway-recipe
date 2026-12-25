# Slime-mould railway recipe

Practice score 66.5 (real railway beaten in 5/5 cities; slime mould 129.5, official best recipe 55.6).
Berlin 47.3, Madrid 71.0, Seoul 60.0, Vienna 66.9, Warsaw 87.3.

Method: calibrated cov/detour/cut-off targets predicted from population density,
spread and peak geometry; peak-MST skeleton + greedy prize chords + cycle-swap
construction (tube-flow growth for dense megacities), then exact-metric local
search (prune / augment / swap / node relocation / Steiner insertion /
perturbation restarts) inside a 540s budget.
