# Evaluating FoundationStereo on Unseen Driving Domains

ROB 535 (Fall 2026) course project. Zero-shot evaluation of the released
[FoundationStereo](https://github.com/NVlabs/FoundationStereo) checkpoints (Wen et al.,
CVPR 2025) on DSEC (day / dusk / night) and Argoverse 1.1 Stereo (error vs. distance up
to 200 m), with KITTI 2015 as a check against the published numbers. The final report is
in `report/` (`report/main.pdf`).

## Layout

```
fseval/                 Python package
  datasets.py           KITTI 2015, DSEC, Argoverse loaders (read from zips)
  model.py              checkpoint loading + inference at native resolution
  metrics.py            per-frame disparity / depth error sums and counts
  io.py                 zip member decoding
scripts/
  run_eval.py           inference + per-frame metrics -> CSV (sharded)
  run_sgm.py            classical baseline (OpenCV SGBM, CPU), same output layout as run_eval.py
  gt_shift.py           ground-truth registration check: shift the labels against saved predictions
  summarize.py          aggregate CSVs into tables (pooled and per-frame mean)
  visualize.py          image / prediction / ground truth / error figures for chosen frames
  make_subset.py        fixed, evenly spaced frame subset -> --frames-file (configs/subsets/)
  efficiency_table.py   speed / accuracy table over a grid of runs (ViT size x scale x iterations)
  rescore.py            recompute a run's metrics from its saved predictions (after metric changes)
  bootstrap_ci.py       sequence-level bootstrap 95% CIs, paired differences, group contrasts
  select_cases.py       worst / best / typical frames for case studies -> --frames-file
  plot_results.py       overview figures from the summary CSVs (plot functions reused by the report and poster)
  label_coverage.py     DSEC label coverage: where ground truth is missing and what it may hide
  collapse_stats.py     collapsed frames (D1 > 20%) and whether other settings fix them
  frame_groups.py       per-frame comparisons across settings / frame ranks quoted in the text
  failure_taxonomy.py   per-frame outlier attributes and category counts for the failure taxonomy
  report_assets.py      figures and LaTeX tables of the report, generated from the results
  poster_assets.py      figures and LaTeX tables of the poster (poster/)
  gt_stats.py           ground-truth statistics (density, disparity range, depth histogram)
  label_dsec_conditions.py  day / dusk / night label per DSEC sequence -> configs/dsec_conditions.csv
configs/
  dsec_conditions.csv   label per DSEC sequence (read at run time and re-read by every summary)
  dsec_conditions_overrides.csv  manual labels (the dusk sequences), applied by label_dsec_conditions.py
  subsets/              frame lists for the speed / accuracy study and the case studies
slurm/                  Slurm job scripts (one NVIDIA A40 per GPU job)
results/summaries/      copy of the summary CSV / TXT files behind every number in the report
report/                 final report (LaTeX, IEEE conference template): main.tex, refs.bib,
                        generated figures/ and tables/
poster/                 poster (LaTeX): main.tex, generated figures/ and tables/
tools/
  remote_zip.py         list / partially extract remote zips via HTTP range requests
  pack_dirs.py          pack folders into verified, uncompressed zips
```

Large files are kept outside git, under `$TEAM_DIR` (see `slurm/common.sh`): `envs/`,
`pretrained_models/`, `third_party/FoundationStereo/`, `data/`, `outputs/`, `logs/`.

## Setup

The job scripts are written for a Slurm cluster and are submitted from the repository root.
Before the first job:

- export `TEAM_DIR` (the folder for data, weights, environment and outputs) before sourcing
  `slurm/common.sh`, and adapt the line in that file that loads `conda`;
- adapt the `PY=` line (any Python 3, standard library only) in `download_data`,
  `download_dsec_images`, `download_kitti` and `pack_data.sbatch`;
- adapt the `--account`, `--partition` and `--output` lines of the `#SBATCH` headers to your
  cluster (they cannot use `$TEAM_DIR`), or override them on the `sbatch` command line.

Wait for each job before the step that reads its output (or chain them with
`sbatch --dependency=afterok:<job id>`). `setup_env.sbatch` builds the environment from
FoundationStereo's `environment.yml`; `configs/environment.yml` is a `conda env export` of
the result, with the exact versions used.

```bash
export TEAM_DIR=/path/to/work/folder
source slurm/common.sh                 # TEAM_DIR, DATA_DIR, OUTPUT_DIR, WEIGHTS_DIR, conda
mkdir -p $TEAM_DIR/logs $OUTPUT_DIR/summaries
git clone https://github.com/NVlabs/FoundationStereo.git $TEAM_DIR/third_party/FoundationStereo
git -C $TEAM_DIR/third_party/FoundationStereo checkout 6e8806816b533e4d13ddbb95ffa907b797060a62  # version used
sbatch slurm/setup_env.sbatch            # conda env + ViT-L / ViT-S weights (CPU job)
sbatch slurm/run_demo.sbatch             # smoke test: official demo with both checkpoints
sbatch slurm/download_data.sbatch        # Argoverse train+val, DSEC ground truth
sbatch slurm/pack_data.sbatch            # loose files -> zips
sbatch --export=ALL,STRIDE=2 slurm/download_dsec_images.sbatch   # DSEC images at 5 Hz
# KITTI needs a (free) registration at cvlibs.net; pass your two download links:
sbatch --export=ALL,KITTI_DATA_URL=...,KITTI_CALIB_URL=... slurm/download_kitti.sbatch
```

To use the environment interactively:

```bash
source slurm/common.sh && conda activate "$ENV_PREFIX"
```

## Running evaluations

The three main runs of the report (reference configuration: ViT-L, full resolution, 32
iterations, no hierarchical inference) and their summaries:

```bash
sbatch slurm/run_eval.sbatch --dataset kitti2015 --save-pred                            # kitti2015_train/vitl_s1_h0_it32
sbatch --array=0-3 --time=05:00:00 slurm/run_eval.sbatch --dataset dsec                 # dsec_train/vitl_s1_h0_it32
sbatch --array=0-2 --time=04:00:00 slurm/run_eval.sbatch --dataset argoverse --stride 2 # argoverse_trainval/vitl_s1_h0_it32_stride2
S=$OUTPUT_DIR/summaries
python scripts/summarize.py $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32 $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 \
    $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --csv $S/domain_gap_all.csv > $S/domain_gap_all.txt
python scripts/summarize.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --by condition --csv $S/dsec_main_by_condition.csv > $S/dsec_main_by_condition.txt
python scripts/summarize.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --csv $S/argoverse_main.csv > $S/argoverse_main.txt
python scripts/visualize.py $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32 --worst 8 --metric d1
```

Shard counts (`--array`) and `--time` values are sized for one A40; adjust them for other
GPUs or time limits.

Other configurations use `--ckpt 11-33-40` (ViT-S), `--scale`, `--iters` or `--hiera 1`
(hierarchical inference, which the FoundationStereo authors suggest for images over
1000 px); see `python scripts/run_eval.py --help`. Results go to
`$OUTPUT_DIR/<dataset>_<split>/<run name>/`; a `--frames-file` run is named after the file
(e.g. `..._dsec_eff200`), so it never mixes with the full run. `visualize.py` needs a run
made with `--save-pred`; figures go to `<run dir>/vis/`.

### Speed / accuracy study

ViT-S and ViT-L x input scale {0.5, 0.75, 1} x GRU iterations {8, 16, 32}, plus ViT-L with
hierarchical inference and the SGM baseline (Table II of the report), on fixed frame
subsets (DSEC: 62 day, 38 dusk, 100 night frames; Argoverse: 150 frames of the stride-2
main run). The grid runs as one GPU job per dataset, so its runtimes come from one GPU; the
hierarchical and SGM rows come from separate jobs.

```bash
# how the committed lists were made (see "DSEC conditions" before redrawing them):
# python scripts/make_subset.py --dataset dsec --per-condition 100 --out configs/subsets/dsec_eff200.txt
# python scripts/make_subset.py --dataset argoverse --stride 2 --count 150 --out configs/subsets/argoverse_eff150.txt
bash slurm/submit_efficiency.sh dsec configs/subsets/dsec_eff200.txt --time=04:00:00
bash slurm/submit_efficiency.sh argoverse configs/subsets/argoverse_eff150.txt
# hierarchical inference on the same subsets and on the frames of the collapse / blob analyses
sbatch --job-name=fs_hiera --time=04:00:00 slurm/run_eval_multi.sbatch \
    "--dataset dsec --frames-file configs/subsets/dsec_eff200.txt --hiera 1" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_eff150.txt --hiera 1" \
    "--dataset dsec --frames-file configs/subsets/dsec_worst45.txt --hiera 1" \
    "--dataset dsec --frames-file configs/subsets/dsec_cases.txt --hiera 1" \
    "--dataset dsec --frames-file configs/subsets/dsec_cov300.txt --hiera 1" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_worst20.txt --hiera 1"
# SGM rows (CPU jobs)
sbatch slurm/run_sgm.sbatch --dataset dsec --frames-file configs/subsets/dsec_eff200.txt
sbatch slurm/run_sgm.sbatch --dataset argoverse --frames-file configs/subsets/argoverse_eff150.txt --save-pred
S=$OUTPUT_DIR/summaries
python scripts/efficiency_table.py $OUTPUT_DIR/dsec_train/*_dsec_eff200 --by condition \
    --csv $S/efficiency_dsec.csv > $S/efficiency_dsec.txt
python scripts/efficiency_table.py $OUTPUT_DIR/argoverse_trainval/*_argoverse_eff150 \
    --csv $S/efficiency_argoverse.csv > $S/efficiency_argoverse.txt
python scripts/bootstrap_ci.py $OUTPUT_DIR/dsec_train/*_dsec_eff200 --by condition --metrics D1 BAD10R10 --absrel --csv $S/ci_efficiency_dsec.csv \
    > $S/ci_efficiency_dsec.txt
python scripts/bootstrap_ci.py $OUTPUT_DIR/argoverse_trainval/*_argoverse_eff150 --metrics D1 BAD10R10 --absrel --csv $S/ci_efficiency_argoverse.csv \
    > $S/ci_efficiency_argoverse.txt
```

### Uncertainty and case studies

```bash
S=$OUTPUT_DIR/summaries
# 95% CIs: resample whole sequences (frames of a sequence are correlated); KITTI scenes are independent
python scripts/bootstrap_ci.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --by condition --absrel \
    --contrast night day --contrast dusk day --contrast night dusk --csv $S/ci_dsec_main.csv \
    > $S/ci_dsec_main.txt   # + ci_dsec_main_contrasts.csv
python scripts/bootstrap_ci.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --absrel --csv $S/ci_argoverse_main.csv \
    > $S/ci_argoverse_main.txt
python scripts/bootstrap_ci.py $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32 --cluster frame --absrel --csv $S/ci_kitti_main.csv \
    > $S/ci_kitti_main.txt
python scripts/bootstrap_ci.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --metrics D1 BAD10R10 EPE --csv $S/ci_dsec_all.csv \
    > $S/ci_dsec_all.txt

# Case studies: pick frames from the main runs, rerun them with --save-pred, render.
# how the committed lists were made (see "DSEC conditions" before redrawing them):
# python scripts/select_cases.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --by condition --metric d1 \
#     --worst 8 --best 4 --typical 4 --min-density 0.5 --out configs/subsets/dsec_cases
# python scripts/select_cases.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --metric bad10r10 \
#     --worst 10 --best 5 --typical 5 --min-density 0.5 --out configs/subsets/argoverse_cases
sbatch --job-name=fs_cases --time=01:30:00 slurm/run_eval_multi.sbatch \
    "--dataset dsec --frames-file configs/subsets/dsec_cases.txt --save-pred" \
    "--dataset dsec --frames-file configs/subsets/dsec_cases.txt --scale 0.75 --iters 16 --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_cases.txt --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_cases.txt --scale 0.75 --iters 16 --save-pred"
python scripts/visualize.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32_dsec_cases --frames-file configs/subsets/dsec_cases.txt
```

### Label coverage and failure taxonomy

DSEC keeps only LiDAR points that agree with SGM, so hard pixels may be unlabelled. On a
balanced subset (100 frames per condition) three configurations are run with saved
predictions; their disagreement is a label-free difficulty proxy (validated on labelled
pixels) used to compare labelled and unlabelled pixels. The failure taxonomy labels the
15 worst DSEC frames per condition (D1) and the 20 worst Argoverse frames (BAD10R10) by eye,
supported by measured outlier attributes.

```bash
# how the committed lists were made (rerunning reproduces them):
# python scripts/make_subset.py --dataset dsec --per-condition 100 --out configs/subsets/dsec_cov300.txt
# python scripts/select_cases.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --by condition --metric d1 \
#     --worst 15 --best 0 --typical 0 --min-density 0.5 --out configs/subsets/dsec_worst45
# python scripts/select_cases.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --metric bad10r10 \
#     --worst 20 --best 0 --typical 0 --min-density 0.5 --out configs/subsets/argoverse_worst20
sbatch --job-name=fs_analysis --time=02:00:00 slurm/run_eval_multi.sbatch \
    "--dataset dsec --frames-file configs/subsets/dsec_cov300.txt --save-pred" \
    "--dataset dsec --frames-file configs/subsets/dsec_cov300.txt --scale 0.75 --iters 16 --save-pred" \
    "--dataset dsec --frames-file configs/subsets/dsec_cov300.txt --ckpt 11-33-40 --save-pred" \
    "--dataset dsec --frames-file configs/subsets/dsec_worst45.txt --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_worst20.txt --save-pred"
D=$OUTPUT_DIR/dsec_train; S=$OUTPUT_DIR/summaries
python scripts/label_coverage.py $D/vitl_s1_h0_it32_dsec_cov300 \
    --alt $D/vitl_s0.75_h0_it16_dsec_cov300 $D/vits_s1_h0_it32_dsec_cov300 --out $S/coverage > $S/coverage.txt
python scripts/visualize.py $D/vitl_s1_h0_it32_dsec_worst45 --frames-file configs/subsets/dsec_worst45.txt
# the same worst frames with ViT-S and with scale 0.75 / 16 iterations: do the models agree?
sbatch --job-name=fs_tax_alt --time=01:00:00 slurm/run_eval_multi.sbatch \
    "--dataset dsec --frames-file configs/subsets/dsec_worst45.txt --ckpt 11-33-40 --save-pred" \
    "--dataset dsec --frames-file configs/subsets/dsec_worst45.txt --scale 0.75 --iters 16 --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_worst20.txt --ckpt 11-33-40 --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_worst20.txt --scale 0.75 --iters 16 --save-pred"
python scripts/failure_taxonomy.py attributes $D/vitl_s1_h0_it32_dsec_worst45 \
    --alt $D/vits_s1_h0_it32_dsec_worst45 $D/vitl_s0.75_h0_it16_dsec_worst45 --out $S/taxonomy_attributes_dsec.csv
A=$OUTPUT_DIR/argoverse_trainval
python scripts/visualize.py $A/vitl_s1_h0_it32_argoverse_worst20 --frames-file configs/subsets/argoverse_worst20.txt
python scripts/failure_taxonomy.py attributes $A/vitl_s1_h0_it32_argoverse_worst20 \
    --alt $A/vits_s1_h0_it32_argoverse_worst20 $A/vitl_s0.75_h0_it16_argoverse_worst20 \
    --out $S/taxonomy_attributes_argoverse.csv
python scripts/failure_taxonomy.py summarize configs/failure_taxonomy_labels.csv \
    --attributes $S/taxonomy_attributes_*.csv --out $S/taxonomy > $S/taxonomy.txt
```

Category definitions are in the `failure_taxonomy.py` docstring; the labels are in
`configs/failure_taxonomy_labels.csv`.

### Classical baseline and label registration

SGM (OpenCV SGBM, CPU) also runs on KITTI and on the DSEC coverage subset. Together with
the Argoverse speed subset above, these runs feed the registration check, which moves the
ground truth by -30..30 px against saved predictions; KITTI and DSEC are the controls.

```bash
S=$OUTPUT_DIR/summaries; A=$OUTPUT_DIR/argoverse_trainval
sbatch slurm/run_sgm.sbatch --dataset kitti2015 --save-pred
sbatch slurm/run_sgm.sbatch --dataset dsec --frames-file configs/subsets/dsec_cov300.txt --save-pred
python scripts/bootstrap_ci.py $OUTPUT_DIR/kitti2015_train/sgm_b5_nd256 $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32 \
    --cluster frame --metrics D1 BAD10R10 EPE --csv $S/ci_kitti_sgm.csv \
    > $S/ci_kitti_sgm.txt
# reference on the Argoverse speed subset with saved predictions (the grid run above saves none)
sbatch --time=01:30:00 slurm/run_eval.sbatch --dataset argoverse --frames-file configs/subsets/argoverse_eff150.txt \
    --save-pred --run-name vitl_s1_h0_it32_argoverse_eff150_pred
sbatch slurm/gt_shift.sbatch argoverse_trainval/vitl_s1_h0_it32_argoverse_eff150_pred:gtshift_argoverse_vitl \
    argoverse_trainval/sgm_b5_nd256_argoverse_eff150:gtshift_argoverse_sgm \
    kitti2015_train/vitl_s1_h0_it32:gtshift_kitti_vitl kitti2015_train/sgm_b5_nd256:gtshift_kitti_sgm \
    dsec_train/vitl_s1_h0_it32_dsec_cov300:gtshift_dsec_vitl dsec_train/sgm_b5_nd256_dsec_cov300:gtshift_dsec_sgm
# rescore at the D1-best shift (best_by_D1 in gtshift_argoverse_*_summary.csv: +7 ViT-L, +9 SGM),
# then paired intervals
python scripts/gt_shift.py $A/vitl_s1_h0_it32_argoverse_eff150_pred --shifts 7 7 --write-run 7
python scripts/bootstrap_ci.py $A/vitl_s1_h0_it32_argoverse_eff150_pred $A/vitl_s1_h0_it32_argoverse_eff150_pred_gtshift_y+7 \
    --metrics D1 BAD10R10 EPE --absrel --csv $S/ci_gtshift_argoverse_vitl.csv \
    > $S/ci_gtshift_argoverse_vitl.txt
python scripts/gt_shift.py $A/sgm_b5_nd256_argoverse_eff150 --shifts 9 9 --write-run 9
python scripts/bootstrap_ci.py $A/sgm_b5_nd256_argoverse_eff150 $A/sgm_b5_nd256_argoverse_eff150_gtshift_y+9 \
    --ref sgm:1:0:0 --metrics D1 BAD10R10 EPE --csv $S/ci_gtshift_argoverse_sgm.csv \
    > $S/ci_gtshift_argoverse_sgm.txt
```

### Numbers quoted in the text

Collapsed frames (frame D1 above 20%) in the full DSEC run, and what happens to them when
the same frames are rerun at scale 0.75 / 16 iterations or with hierarchical inference;
ViT-L vs. ViT-S on the 100 night frames of the speed subset (BP-{1,2,3}, EPE):

```bash
D=$OUTPUT_DIR/dsec_train; S=$OUTPUT_DIR/summaries
for alt in vitl_s0.75_h0_it16 vitl_s1_h1_it32; do
  pairs=""
  for sub in dsec_eff200 dsec_cov300 dsec_worst45 dsec_cases; do
    pairs="$pairs $D/vitl_s1_h0_it32_$sub:$D/${alt}_$sub"
  done
  python scripts/collapse_stats.py $D/vitl_s1_h0_it32 --pairs $pairs --out $S/collapse_${alt}
done
python scripts/summarize.py $D/vitl_s1_h0_it32_dsec_eff200 $D/vits_s1_h0_it32_dsec_eff200 --by condition \
    > $S/night_subset_vitl_vits.txt
# Argoverse worst frames per setting (spurious blobs, low light) and the rank of the Fig. 1a frame (DSEC)
A=$OUTPUT_DIR/argoverse_trainval
python scripts/frame_groups.py compare $A/vitl_s1_h0_it32_argoverse_worst20 $A/vits_s1_h0_it32_argoverse_worst20 \
    $A/vitl_s0.75_h0_it16_argoverse_worst20 $A/vitl_s1_h1_it32_argoverse_worst20 --metric bad10r10 \
    --out $S/argoverse_worst20_by_setting
python scripts/frame_groups.py percentile $D/vitl_s1_h0_it32 --keys zurich_city_11_b/001876 --metric d1 \
    --out $S/fig1_typical_frame.txt
```

### Report

```bash
python scripts/plot_results.py    # overview figures -> $OUTPUT_DIR/figures/
python scripts/report_assets.py   # report/figures/*, report/tables/* from the summaries and saved predictions
make -C report                    # pdflatex + bibtex -> report/main.pdf
make -C report dist               # the PDF and its LaTeX sources -> report/report_sources.zip
```

Every number in the tables is generated; numbers quoted in the text come from the
summary files listed above. A copy of them is in `results/summaries/`, so they can be
checked without rerunning anything. Regenerating the figures and tables also needs the run
directories under `$OUTPUT_DIR`.

### Poster

```bash
python scripts/poster_assets.py   # poster/figures/*, poster/tables/* from the same summaries and runs
make -C poster                    # pdflatex (two passes) -> poster/main.pdf
```

The poster is 30 x 18 in; to resize it, change `\posterwidth` / `\posterheight` at the top
of `poster/main.tex` (positions and font sizes scale with the page). After editing,
`grep Overfull poster/main.log` should print nothing; otherwise a column runs into the
bottom margin.

## Data conventions

| Dataset | Frames | Resolution | GT | f (px) | B (m) |
|---|---|---|---|---|---|
| KITTI 2015 train | 200 | ~1242x375 | `disp_occ_0` (+ `noc`, fg/bg masks) | ~721 | ~0.53 |
| DSEC train (5 Hz) | ~13.2k | 1440x1080 | `disparity/image`, <= ~50 m | ~1165 | ~0.51 |
| Argoverse 1.1 train+val | 5,530 (2,765 evaluated, stride 2) | 2464x2056 | sparse LiDAR, <= ~200 m (+ object mask) | ~3771 | 0.2986 |

- All disparity PNGs are uint16 / 256, with 0 = invalid.
- DSEC ground-truth file names equal the image indices (checked against timestamps).
- Argoverse right images are matched by nearest timestamp (max gap 0.27 ms).
- Metrics: EPE, BP-{1,2,3}, D1 (> 3 px and > 5 % of GT), BAD{3,5,10}R10 (the official
  Argoverse metric, computed for every dataset: > T px and > 10 % of max(GT, 1)); depth
  AbsRel and RMSE per distance bin (`range_m` tables of the `summarize.py` output), with
  predicted depth clamped to [0.1 m, last bin edge].

### DSEC conditions

| Condition | Sequences | Frames (5 Hz) | Rule |
|---|---|---|---|
| day | 22 | 6,444 | mean luma above the largest gap (> 53.5) |
| dusk | 11 | 3,849 | `zurich_city_01_*`, `02_*`: twilight with street lights on; luma overlaps day, so set in `configs/dsec_conditions_overrides.csv` after a visual check |
| night | 8 | 2,909 | mean luma below the largest gap (`zurich_city_03_a`, `09_*`, `10_*`) |

Summary scripts take the label from `configs/dsec_conditions.csv` (via `summarize.load_run`),
not from the per-frame CSVs, so relabelling needs no rerun. `dsec_eff200` and `dsec_cases`
were drawn before dusk was split from day; redrawing them now gives 300 and 48 frames
instead of 200 and 32, so use the committed lists (the `condition` column of
`dsec_cases.csv` keeps the old labels).

## Storage

Datasets are stored as uncompressed zips, one per sequence or log (`tools/remote_zip.py`,
`tools/pack_dirs.py`), which the loaders read directly. Predictions are saved only with
`--save-pred`, as one zip per shard.
