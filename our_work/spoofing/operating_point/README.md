# operating_point/ - threshold by false-alarm rate, and burst onset

Pre-registered (Part A) and post-hoc (Part B, labelled) follow-up to `../followup/`. `PREREGISTRATION.md` came first; `scores.py` re-runs the follow-up DP-step jobs for `net` and `net+W10` and stores the probabilities (it must reproduce `../followup/results/dp.jsonl` exactly: it does, 36/36); `analysis.py` makes `results/summary.md`; `check_operating_point.py` checks the analysis code.

Run from `our_work/`: `python -m spoofing.operating_point.scores`, `python -m spoofing.operating_point.analysis`, `python -m spoofing.operating_point.check_operating_point`.
