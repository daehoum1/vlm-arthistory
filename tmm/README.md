# One Painting, Separate Routes: experiments on probing and steering art-historical time

All paths are relative to this folder (`tmm/`). It reads the earlier project one level up (`../data`, `../results`, `../scripts`) and never writes there.

| Step | Script | Output |
|---|---|---|
| Artist-overlap audit by Wikidata labels and aliases | `scripts/00_artist_audit.py` | `data/wd_creators.csv`, `data/wd_artist_audit.csv` |
| Engine checks against `generate` and the earlier hooks | `scripts/01_smoke.py`, `scripts/01b_multi_test.py` | console |
| Last-token states for every question (WikiArt) | `scripts/02_states.py <tag>` | `results/states/` (large, not for release) |
| Directions, centers, subspaces | `scripts/03_directions.py`, `03b_directions_style.py`, `03c_directions_own.py` | `results/directions/` |
| Condition matrix (Wikidata `wd`, WikiArt `wa`) | `scripts/04_run.py <tag> <wd|wa> <tasks> <set>` | `results/raw/*.jsonl`, one line per condition and painting |
| Offline probes, states after removal | `scripts/05_offline_probes.py`, `06_poststates.py` | `results/agg/` |
| Axes across questions | `scripts/07_crossq.py`, `08_axes.py`, `09_transfer.py`, `15_letter_axis.py` | `results/agg/` |
| Refilling of the axis | `scripts/13_refill.py` | `results/agg/` |
| Year probes at the tokens that write the digits | `scripts/19_digit_states.py <tag>` (GPU, 2 min for Qwen3-VL-8B, 14 min for InternVL3-8B) | `results/agg/digit_probes__<tag>.csv` |
| Statistics, format control, cross-removal matrix | `scripts/10_stats.py`, `12_format.py`, `14_matrix.py <xm|xw>` | `results/agg/*.csv` |
| Style contrasts, spread along the axis, window contrasts | `scripts/16_style_contrasts.py`, `17_axis_spread.py`, `18_window_contrasts.py` | `results/agg/*.csv` |
| Confirmation of the window analysis on held-out paintings (v10) | `scripts/04_run.py <tag> wd year:held confirm` (GPU, 1 min for Qwen3-VL-8B, 7 min for InternVL3-8B), `scripts/22_confirm.py` | `results/agg/confirm.csv` |
| Independent check of the printed numbers | `scripts/21_verify_paper.py` | console |
| Figures, tables, in-text numbers | `scripts/20_assets.py` | `paper/figures`, `paper/tables` |
| Papers | `paper/build.sh` | `paper/main.pdf`, `paper/supp.pdf` |

Condition sets of `04_run.py`: `main` (planned, config v2), `yearonly` (year extension), `lite` (other model sizes), `xq` (v3), `mx` (v4), `mat` (v5), `win` (v6), `matw` (v7), `win2`, `win3` (v8), `confirm` (v10). Versions v3 to v9 are exploratory; v10 was fixed before its runs (`config/experiments_v10_confirm.yaml`, hashes in `config/`);
reasons and dates are in `docs/DEVIATIONS.md`. Settings fixed before the first new output: `config/experiments_v2.yaml` (hash in `config/`).

Recompute everything from the raw outputs (CPU, about 5 minutes; the raw outputs may stay gzipped):

```bash
python scripts/10_stats.py && python scripts/12_format.py
python scripts/14_matrix.py xm; python scripts/14_matrix.py xw
python scripts/16_style_contrasts.py; python scripts/17_axis_spread.py; python scripts/18_window_contrasts.py; python scripts/22_confirm.py
python scripts/20_assets.py && python -m pytest -q tests
paper/build.sh && python scripts/21_verify_paper.py      # needs the LaTeX sources of the paper
```

The CSV files of the probes, axes, refilling and digit tokens come from GPU runs on hidden states, which are not released.

Resume interrupted runs with the same `04_run.py` command: finished (condition, painting) pairs are skipped. `TMM_BS` and `TMM_MAXC` reduce the batch size
and the number of conditions per batch if memory is short. Queues used for the paper: `scripts/queue_core.sh`, `queue_extra.sh`, `chain_internvl.sh`, `queue_secondary.sh`, `queue_32b.sh`, `run_matw.sh`, `run_win_wa.sh`, `run_v8.sh`.

Condition names: `rm|<direction>|<layers>|<beta>` removal, `mt|…` control with the displacement of the time removal at every layer, `mi|…@i|…` control with the same total displacement,
`add|<direction>|mid|<alpha>`, `ko|<img|post>|<window>` attention knockout, `kr|img|time` knockout plus removal, `rmc|…` directions of the style question with its own center,
`rmo|…` own principal components of a threshold question, `xm|<question>|three|1` and `xw|<question>|w2|1` leading axis of `<question>` at three layers or in the window, `pl|…` and `pg|…` removal at the last prompt token or the generated tokens only.
