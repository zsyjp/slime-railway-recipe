# Slime-mould railway recipe

Practice score 66.5 (real railway beaten in 5/5 cities; slime mould 129.5, official best recipe 55.6).
Berlin 47.3, Madrid 71.0, Seoul 60.0, Vienna 66.9, Warsaw 87.3.

Method: calibrated cov/detour/cut-off targets predicted from population density,
spread and peak geometry; peak-MST skeleton + greedy prize chords + cycle-swap
construction (tube-flow growth for dense megacities), then exact-metric local
search (prune / augment / swap / node relocation / Steiner insertion /
perturbation restarts) inside a 540s budget.
66.5
Calibrated cov/detour/cut-off targets predicted from population density, spread and peak geometry, then a peak-MST skeleton with greedy prize chords and cycle-swap construction (tube-flow growth for dense megacities). Exact-metric local search (prune/augment/swap/node relocation/Steiner insertion/perturbation restarts) then trades track length against the three tests inside a 540s budget.
The change that saved the most track: replacing the uniform tube-flow grid with the MST-skeleton + long-chord construction on sprawling cities, plus per-city target calibration instead of one dense-share formula.
Where it will fail: a city whose real railway is far better than its density predicts (exceptional metro coverage/directness), or a very sprawling low-density city where the coverage target is unreachable at reasonable length.
https://github.com/zsyjp/slime-railway-recipe/tree/012fbe02c0c964f6dd7287d9ec42f6d3bcd3a8c7
