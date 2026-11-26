# Evaluating FoundationStereo on Unseen Driving Domains

ROB 535 (Fall 2026) final project, Team 15. Zero-shot evaluation of the released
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
  plot_results.py       poster / report figures from the summary CSVs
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
slurm/                  Great Lakes job scripts (account rob535_navarch565_f26_class)
results/summaries/      copy of the summary CSV / TXT files behind every number in the report
report/                 final report (LaTeX): main.tex, refs.bib, generated figures/ and tables/,
                        IEEE RAS conference template from ras.papercept.net (ieeeconf.cls,
                        IEEEtran.bst; template_root.tex is the unmodified sample)
tools/
  remote_zip.py         list / partially extract remote zips via HTTP range requests
  pack_dirs.py          pack folders into verified, uncompressed zips
```

Large files live in the shared team folder on scratch (`$TEAM_DIR`, see `slurm/common.sh`),
never in git: `envs/`, `pretrained_models/`, `third_party/FoundationStereo/`, `data/`,
`outputs/`, `logs/`.

## Setup (once per team; already done on Great Lakes)

All jobs are submitted from the repository root. Elsewhere than Great Lakes: set `TEAM_DIR`
before sourcing `slurm/common.sh` (and edit its conda line), and pass your own
`--account=... --output=$TEAM_DIR/logs/%x_%j.out` to `sbatch`, since the `#SBATCH` lines use
the class account and our log folder. Wait for each job before the step that reads its
output (or chain them with `sbatch --dependency=afterok:<job id>`). The exact Python
environment is in `configs/environment.yml` (`conda env export`).

```bash
export TEAM_DIR=/path/to/team/folder   # optional on Great Lakes (default set in slurm/common.sh)
source slurm/common.sh                 # TEAM_DIR, DATA_DIR, OUTPUT_DIR, WEIGHTS_DIR, conda
mkdir -p $TEAM_DIR/logs $OUTPUT_DIR/summaries
git clone https://github.com/NVlabs/FoundationStereo.git $TEAM_DIR/third_party/FoundationStereo
git -C $TEAM_DIR/third_party/FoundationStereo checkout 6e8806816b533e4d13ddbb95ffa907b797060a62  # version used
sbatch slurm/setup_env.sbatch            # conda env + ViT-L / ViT-S weights (CPU job)
sbatch slurm/run_demo.sbatch             # smoke test on an A40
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

Other configurations use `--scale`, `--iters`, `--ckpt 11-33-40` (ViT-S) or `--hiera 1`
(hierarchical inference, which the FoundationStereo authors suggest for images over
1000 px; one row of the speed / accuracy table).

`visualize.py` needs a run made with `--save-pred`; figures go to `<run dir>/vis/`.

### Speed / accuracy study

ViT-S and ViT-L x input scale {0.5, 0.75, 1} x GRU iterations {8, 16, 32}, plus ViT-L with
hierarchical inference, on fixed frame subsets (DSEC: 100 night + 100 daytime frames, the
latter drawn before dusk was split off, so 62 day + 38 dusk; Argoverse: 150 frames of the
stride-2 main run), one GPU job per dataset so that runtimes are measured on the same GPU.
The frame lists are committed; do not redraw them (with three DSEC conditions,
`--per-condition 100` would now give 300 frames):

```bash
# done once, lists committed:
# python scripts/make_subset.py --dataset dsec --per-condition 100 --out configs/subsets/dsec_eff200.txt   (day/night labels then)
# python scripts/make_subset.py --dataset argoverse --stride 2 --count 150 --out configs/subsets/argoverse_eff150.txt
bash slurm/submit_efficiency.sh dsec configs/subsets/dsec_eff200.txt --time=04:00:00
bash slurm/submit_efficiency.sh argoverse configs/subsets/argoverse_eff150.txt
# hierarchical inference (Table II) on the same subsets and on the frames of the collapse / blob analyses
sbatch --job-name=fs_hiera --time=04:00:00 slurm/run_eval_multi.sbatch \
    "--dataset dsec --frames-file configs/subsets/dsec_eff200.txt --hiera 1" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_eff150.txt --hiera 1" \
    "--dataset dsec --frames-file configs/subsets/dsec_worst45.txt --hiera 1" \
    "--dataset dsec --frames-file configs/subsets/dsec_cases.txt --hiera 1" \
    "--dataset dsec --frames-file configs/subsets/dsec_cov300.txt --hiera 1" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_worst20.txt --hiera 1"
# summaries: run after the SGM runs of "Classical baseline" below, so that Table II has its SGM row
S=$OUTPUT_DIR/summaries
python scripts/efficiency_table.py $OUTPUT_DIR/dsec_train/*_dsec_eff200 --by condition \
    --csv $S/efficiency_dsec.csv > $S/efficiency_dsec.txt
python scripts/efficiency_table.py $OUTPUT_DIR/argoverse_trainval/*_argoverse_eff150 \
    --csv $S/efficiency_argoverse.csv > $S/efficiency_argoverse.txt
```

A run on a `--frames-file` subset is named after the file (`..._dsec_eff200`), so it never
mixes with the full run of the same configuration.

### Uncertainty, case studies, figures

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
python scripts/bootstrap_ci.py $OUTPUT_DIR/dsec_train/*_dsec_eff200 --by condition --metrics D1 BAD10R10 --absrel --csv $S/ci_efficiency_dsec.csv \
    > $S/ci_efficiency_dsec.txt
python scripts/bootstrap_ci.py $OUTPUT_DIR/argoverse_trainval/*_argoverse_eff150 --metrics D1 BAD10R10 --absrel --csv $S/ci_efficiency_argoverse.csv \
    > $S/ci_efficiency_argoverse.txt
python scripts/plot_results.py                      # -> $OUTPUT_DIR/figures/*.png|pdf

# Case studies: pick frames from the main runs, rerun them with --save-pred, render.
# dsec_cases was drawn once with the earlier day / night labels and is committed; rerunning
# this line now would draw 48 frames instead of 32:
# python scripts/select_cases.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --by condition --metric d1 \
#     --worst 8 --best 4 --typical 4 --min-density 0.5 --out configs/subsets/dsec_cases
# done once, committed (rerunning reproduces it):
# python scripts/select_cases.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --metric bad10r10 \
#     --worst 10 --best 5 --typical 5 --min-density 0.5 --out configs/subsets/argoverse_cases
sbatch --job-name=fs_cases --time=01:30:00 slurm/run_eval_multi.sbatch \
    "--dataset dsec --frames-file configs/subsets/dsec_cases.txt --save-pred" \
    "--dataset dsec --frames-file configs/subsets/dsec_cases.txt --scale 0.75 --iters 16 --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_cases.txt --save-pred" \
    "--dataset argoverse --frames-file configs/subsets/argoverse_cases.txt --scale 0.75 --iters 16 --save-pred"
python scripts/visualize.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32_dsec_cases --frames-file configs/subsets/dsec_cases.txt
```

Class account limits per user: 8 h per job, 2 running jobs, 1 GPU at a time. A job
array therefore runs its shards one after another; size shards to finish within 8 h.

Main options of `run_eval.py`: `--ckpt 23-51-11|11-33-40` (ViT-L / ViT-S), `--scale`,
`--hiera 0|1`, `--iters`, `--stride`, `--limit`, `--frames-file`, `--save-pred`.
Results go to `$OUTPUT_DIR/<dataset>_<split>/<run-name>/`.

### Label coverage and failure taxonomy

DSEC keeps only LiDAR points that agree with SGM, so hard pixels may be unlabelled. On a
balanced subset (100 frames per condition) three configurations are run with saved
predictions; their disagreement is a label-free difficulty proxy (validated on labelled
pixels) used to compare labelled and unlabelled pixels. The failure taxonomy labels the
15 worst DSEC frames per condition (D1) and the 20 worst Argoverse frames (BAD10R10) by eye,
supported by measured outlier attributes.

```bash
# done once, committed (rerunning reproduces the same lists):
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
python scripts/failure_taxonomy.py attributes $A/vitl_s1_h0_it32_argoverse_worst20 \
    --alt $A/vits_s1_h0_it32_argoverse_worst20 $A/vitl_s0.75_h0_it16_argoverse_worst20 \
    --out $S/taxonomy_attributes_argoverse.csv
python scripts/failure_taxonomy.py summarize configs/failure_taxonomy_labels.csv \
    --attributes $S/taxonomy_attributes_*.csv --out $S/taxonomy > $S/taxonomy.txt
```

Category definitions are in the `failure_taxonomy.py` docstring; the labels are in
`configs/failure_taxonomy_labels.csv`.

### Classical baseline and label registration

SGM (OpenCV SGBM, CPU) on the frames of the GPU runs; the `*_dsec_eff200` /
`*_argoverse_eff150` globs of the speed / accuracy commands above then include it as one
more run (Table II of the report). The registration check moves the ground truth by
-30..30 px against saved predictions; KITTI and DSEC are the controls.

```bash
S=$OUTPUT_DIR/summaries; A=$OUTPUT_DIR/argoverse_trainval
sbatch slurm/run_sgm.sbatch --dataset kitti2015 --save-pred
sbatch slurm/run_sgm.sbatch --dataset dsec --frames-file configs/subsets/dsec_eff200.txt
sbatch slurm/run_sgm.sbatch --dataset dsec --frames-file configs/subsets/dsec_cov300.txt --save-pred
sbatch slurm/run_sgm.sbatch --dataset argoverse --frames-file configs/subsets/argoverse_eff150.txt --save-pred
python scripts/bootstrap_ci.py $OUTPUT_DIR/kitti2015_train/sgm_b5_nd256 $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32 \
    --cluster frame --metrics D1 BAD10R10 EPE --csv $S/ci_kitti_sgm.csv \
    > $S/ci_kitti_sgm.txt
# the reference on the Argoverse subset again, now with saved predictions (same metrics as before)
sbatch --time=01:30:00 slurm/run_eval.sbatch --dataset argoverse --frames-file configs/subsets/argoverse_eff150.txt \
    --save-pred --run-name vitl_s1_h0_it32_argoverse_eff150_pred
sbatch slurm/gt_shift.sbatch argoverse_trainval/vitl_s1_h0_it32_argoverse_eff150_pred:gtshift_argoverse_vitl \
    argoverse_trainval/sgm_b5_nd256_argoverse_eff150:gtshift_argoverse_sgm \
    kitti2015_train/vitl_s1_h0_it32:gtshift_kitti_vitl kitti2015_train/sgm_b5_nd256:gtshift_kitti_sgm \
    dsec_train/vitl_s1_h0_it32_dsec_cov300:gtshift_dsec_vitl dsec_train/sgm_b5_nd256_dsec_cov300:gtshift_dsec_sgm
# rescore at the chosen shift (new run directory) and get paired intervals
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
ViT-L vs. ViT-S on the 100 night frames of the speed subset (nPE, EPE):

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
# Argoverse worst frames per setting (spurious blobs, low light) and the rank of the Fig. 1a frame
A=$OUTPUT_DIR/argoverse_trainval
python scripts/frame_groups.py compare $A/vitl_s1_h0_it32_argoverse_worst20 $A/vits_s1_h0_it32_argoverse_worst20 \
    $A/vitl_s0.75_h0_it16_argoverse_worst20 $A/vitl_s1_h1_it32_argoverse_worst20 --metric bad10r10 \
    --out $S/argoverse_worst20_by_setting
python scripts/frame_groups.py percentile $D/vitl_s1_h0_it32 --keys zurich_city_11_b/001876 --metric d1 \
    --out $S/fig1_typical_frame.txt
```

### Report

```bash
python scripts/report_assets.py   # report/figures/*, report/tables/* from the summaries and saved predictions
cd report && make                 # pdflatex + bibtex -> report/main.pdf (4 pages + references)
```

Every number in the tables is generated; numbers quoted in the text come from the
summary files listed above, copied to `results/summaries/` so that they can be checked
without the cluster (`rsync -r --checksum --exclude 'gtshift_*_frames.csv' --exclude '*.png'
$OUTPUT_DIR/summaries/ results/summaries/`) (regenerating the figures and tables also needs the run directories
under `$OUTPUT_DIR`). Depth RMSE per distance bin is in the `range_m` tables of
`domain_gap_all.txt` and `dsec_main_by_condition.txt`. For submission, upload the PDF and
the source zip built by `cd report && make dist` (`report/report_sources.zip`).

### Poster

```bash
python scripts/poster_assets.py   # poster/figures/*, poster/tables/* from the same summaries and runs
cd poster && make                 # pdflatex (two passes) -> poster/main.pdf
```

The layout is loosely based on the University of Michigan ICRA poster template
(Michigan-blue header band, three columns, a lightly tinted centre column with the main
message). It is designed at 30 x 18 in; to resize, change `\posterwidth` /
`\posterheight` (inches) at the top of `poster/main.tex`: positions are fractions of the
page and font sizes scale with the height. Each column has a fixed height that ends 0.45 in
above the paper edge (printer margin); after editing text, `grep Overfull poster/main.log`
must print nothing, otherwise a column runs into that margin.

## Data conventions

| Dataset | Frames | Resolution | GT | f (px) | B (m) |
|---|---|---|---|---|---|
| KITTI 2015 train | 200 | ~1242x375 | `disp_occ_0` (+ `noc`, fg/bg masks) | ~721 | ~0.53 |
| DSEC train (5 Hz) | ~13.2k | 1440x1080 | `disparity/image`, <= ~50 m | ~1165 | ~0.51 |
| Argoverse 1.1 train+val | 5,530 | 2464x2056 | sparse LiDAR, <= ~200 m (+ object mask) | ~3771 | 0.2986 |

- All disparity PNGs are uint16 / 256, with 0 = invalid.
- DSEC ground-truth file names equal the image indices (checked against timestamps).
- Argoverse right images are matched by nearest timestamp (max gap 0.27 ms).
- Metrics: EPE, BP-{1,2,3}, D1 (> 3 px and > 5 % of GT), BAD{3,5,10}R10 (Argoverse:
  > T px and > 10 % of max(GT, 1)); depth AbsRel and RMSE per distance bin, with predicted
  depth clamped to [0.1 m, last bin edge].

### DSEC conditions

| Condition | Sequences | Frames (5 Hz) | Rule |
|---|---|---|---|
| day | 22 | 6,444 | mean luma above the largest gap (> 53.5) |
| dusk | 11 | 3,849 | `zurich_city_01_*`, `02_*`: twilight with street lights on; luma overlaps day, so set in `configs/dsec_conditions_overrides.csv` after a visual check |
| night | 8 | 2,909 | mean luma below the largest gap (`zurich_city_03_a`, `09_*`, `10_*`) |

The evaluation stores the label in each per-frame CSV, but `summarize.load_run` (used by all
summary scripts) replaces it with the current label from `configs/dsec_conditions.csv`, so a
relabelling needs no rerun. The case-study frames in `configs/subsets/dsec_cases.*` were
selected with the earlier day / night labels (dusk counted as day); their `condition`
column keeps those labels.

## Storage notes

The class scratch quota (10 TB, ~1M files) is shared by the whole class. Datasets are
therefore stored as uncompressed zips (identical bytes, random access), and predictions
are only saved on request. Files created with mode 0600 (e.g. by `gdown`) hide them from
teammates under the folder's ACL; fix with `chmod g+rw <file>`.
