# MEGEYEHS Project

Co-registered MEG (CTF 275), eye-tracking (EyeLink 1000 Plus) and MRI study of **hybrid visual search**
(memory search + visual search). The pipeline goes from raw CTF/EyeLink/PsychoPy recordings to
eye-movement-annotated MEG, ICA cleaning, sensor-level evoked responses and mTRFs, and LCMV source
localisation.

The core of the repository is the set of scripts shared in `Python/Share Scripts` (identical copies of the
files listed in [Core modules](#core-modules)). Everything else in this folder is exploratory analysis built
on top of them; see [Other scripts](#other-scripts) for the few that are worth knowing.

All paths are defined **authoritatively** in `paths.py`. If a path here disagrees with that file, the file wins.

## Python Environment

Python 3.10 virtual environment (MNE 1.7), works with a plain `venv` or a conda env:

```powershell
python -m venv D:\venvs\MEGEYEHS
D:\venvs\MEGEYEHS\Scripts\python.exe -m pip install -r requirements.txt
```

`paths.py` picks the project root from the output of `whoami`. On a new computer, add an `elif` branch with
your `whoami` string and the absolute path to the `MEGEYEHS/` folder, otherwise every script raises
`ValueError: No paths set for pc`.

Scripts are plain top-level scripts (no CLI). Edit the parameters block at the top and run them from this
folder, e.g. `python preprocessing.py`. Each one loops over `exp_info.subjects_ids`.

## Experiment

Each trial is a sequence of screens; each screen is annotated in the MEG data with its trial number:

| Screen   | Annotation      | Duration                                         |
|----------|-----------------|--------------------------------------------------|
| Cross 1  | `cross1_t{n}`   | 0.75 s                                           |
| Memory set (MS) | `ms_t{n}` | 2 / 3.5 / 5 s for memory set size (MSS) 1 / 2 / 4 |
| Cross 2  | `cross2_t{n}`   | 1 s                                              |
| Visual search (VS) | `vs_t{n}` | until response                               |
| VS end   | `vsend_t{n}`    | response / timeout                               |

The participant reports target presence with the response box; presses are annotated as `blue` / `red`
(`green` marks block start/end).
Behavioural variables per trial (`subject.bh_data`): `Nstim` (MSS), `Tpres` (target present), plus
`subject.corr_ans` and `subject.rt`. Each block also contains an **eye-map** (emap) calibration sequence
(`hl_start`, `vl_start`, `hs_start`, `vs_start`, `bl_start`, `bl_end`: horizontal/vertical long/short saccades
and blinks), used by ICA to identify ocular components.

The durations above are in `functions_general.get_duration()`. Default epoch windows and baselines per
event type are in `functions_general.get_time_lims()` and `get_baseline_duration()`.

## Project Structure:

```text
MEGEYEHS
│
├── DATA                                       # raw inputs, never written to (see DATA/Readme.txt)
│   ├── CTF_DATA
│   │   ├── {subject_id}                       # {subject_id}_{operator}_{date}_{session}.ds (one or more sessions)
│   │   └── BACK_NOISE                         # empty-room recordings, QA_{operator}_{date_id}_01.ds
│   ├── ET_DATA\{subject_id}                   # et_data_{subject_id}.edf / .asc, log{subject_id}.log
│   ├── BH_DATA\{subject_id}                   # PsychoPy .csv / .xlsx / .log / .psydat
│   ├── MRI_DATA
│   │   ├── {subject_id}                       # DICOM + .nii/.json
│   │   └── FreeSurfer_out                     # SUBJECTS_DIR: {subject_id}\, fsaverage\ (bem\{subject}-trans.fif)
│   ├── OPT_DATA\{subject_id}                  # optical head digitisation, Model_Mesh_5m_headers.pos
│   └── pos_items_210_target.csv               # item positions of every search display
│
├── Psychopy_Experiment                        # experiment code and stimuli
│
└── Python
    ├── Config                                 # config.pkl (written by preprocessing)
    │
    ├── Save                                   # everything the pipeline produces
    │   ├── Preprocessed_Data
    │   │   ├── {subject_id}                   # Subject_{id}_meg.fif, Subject_data.pkl, clean_annotations.csv,
    │   │   │                                  # fixations.csv, saccades.csv, et_data.pkl, events, down-filt(200_1_40)_meg.fif
    │   │   └── BACK_NOISE                     # {date_id}_meg.fif
    │   ├── ICA_Data\{subject_id}              # Subject_{id}_ICA.fif, ICA.pkl, Subject_data.pkl
    │   ├── Filtered_Data_ICA\{band}\{subject_id}       # band-filtered caches (also Filtered_Data_RAW)
    │   ├── Downsampled_Data_ICA\Band_{band}\{subject_id}
    │   ├── Epochs_{ICA|RAW}\{run_path}        # Subject_{id}_epo.fif
    │   ├── Evoked_{ICA|RAW}\{run_path}        # Subject_{id}_ave.fif, Grand_average_ave.fif
    │   ├── Cov_Epochs_{ICA|RAW}\{run_path}
    │   ├── TRF\{subject_id}                   # mTRF input arrays and bad-annotation masks (cache)
    │   ├── TRF_{ICA|RAW}[_ENV]\{trf_path}     # TRF_{subject_id}.pkl
    │   └── Source_Data
    │       ├── {subject_id}                   # bem / src / fwd / lcmv per subject
    │       └── fsaverage                      # template bem / src (needed for morphing)
    │
    ├── Plots                                  # figures only (.png + svg\ copy)
    │   ├── Preprocessing\{subject_id}         # PSDs, eye-movement and scanpath figures
    │   ├── ICA\{subject_id}                   # components, IC properties, Excluded\
    │   ├── Evoked_{ICA|RAW}\{run_path}\{chs_id}
    │   ├── TRF_{ICA|RAW}[_ENV]\{trf_path}
    │   └── Source_Space_{ICA|RAW}\{run_path}\{source_model}
    │
    ├── Scripts                                # this repository
    └── Share Scripts                          # copy of the core modules
```

## Core modules:

### 1. GENERAL
- `paths.py`
  Single source of truth for every path. One method per folder (`ctf_path`, `et_path`, `preproc_path`,
  `ica_path`, `save_path`, `plots_path`, `sources_path`, ...); output folders are created on call.

- `setup.py`
  `exp_info`: subject ids, bad channels, screen distance/size, groups, special-case subject lists
  (`no_trig_subjects`, `missing_bh_subjects`, `no_pupil_subjects`, ...), ET/trigger/button channel names and
  the empty-room recording assigned to each subject (`subjects_noise`) with its line-noise frequencies.
  `config`: per-subject preprocessing parameters (pupil blink threshold, ET sample shifts, line-noise
  frequencies, rejection amplitude, best head-localisation session).
  `raw_subject`: loads raw MEG (concatenating sessions), ET (.asc parser) and behavioural data.
  `noise`: loads raw / preprocessed empty-room recordings.

- `load.py`
  Loads pickled subject objects (`preproc_subject`, `ica_subject`), ICA data, band-filtered and downsampled
  data (computed and cached on first use), forward and source models. `load.meg(subject, meg_params)` is the
  one-call entry point used by the analysis scripts. Includes a pickle shim for subject objects saved with
  MNE < 1.6.

- `save.py`
  Saves the preprocessed subject, pickled variables, and figures (`.png` plus an `svg\` copy).

- `functions_general.py`
  Shared helpers: channel selection by region (`pick_chs`), frequency bands (`get_freq_band`), epoch time
  windows and baselines, trial selection by condition (`get_condition_trials`), channel adjacency,
  Butterworth filters, MNI region lookup.

- `functions_analysis.py`
  Analysis core: `define_events` / `epoch_data` (event-id-based epoching, see
  [Conventions](#conventions)), time-frequency, Ploch's ocular ICA component detection
  (`ocular_components_ploch`), mTRF input building/fitting/parsing (`compute_trf`, `parse_trf_to_evoked`,
  `trf_grand_average`), empty-room noise covariance (`noise_cov`), covariance-based source estimation, and
  sensor/source cluster permutation tests.

- `plot_general.py`
  Evoked, TRF, time-frequency, source and MRI/MEG alignment plots.

### 2. PREPROCESSING
- `functions_preproc.py`
  Eye-tracking-in-MEG preprocessing: DAC delay removal, ET channel rescaling, blink removal, trial/screen
  annotation (from triggers or, for `no_trig_subjects`, by aligning the ET with the MEG), fixation/saccade
  detection and classification, item/target assignment, line-noise filtering.

- `plot_preproc.py`
  Preprocessing figures: line-noise PSD, performance, pupil size, fixation duration, saccade amplitude and
  direction, main sequence, scanpaths, trial gaze and eye-map gaze.

- `preprocessing.py` → `artifact_annot.py` → `clean_ica.py`, and `back_noise_preproc.py`
  Entry-point scripts, described [below](#brief-explanation-of-what-is-used-in-each-script).

### 3. ANALYSIS
- `evoked.py` – sensor-level evoked responses and grand average for one event id.
- `mtrf.py` – multivariate TRF (ridge, `mne.decoding.ReceptiveField`) per channel region, grand average and
  cluster permutation test.
- `coreg-headmodel_setup.py` – coregistration, BEM, source space, forward model and LCMV filters.
- `source_estimation_evt.py` – LCMV source estimates of evoked / epochs / covariance / TRF, morphed to
  fsaverage, grand average, condition differences and cluster permutation tests.


## Conventions

### Event ids
`preprocessing.py` writes every screen, fixation and saccade as an MEG annotation. Epochs are selected
by **substring match** on these names (`functions_analysis.define_events`):

| Event            | Annotation                                  | Notes |
|------------------|---------------------------------------------|-------|
| Fixation (MS/VS) | `{tgt\|it\|none}_fix_{ms\|vs}_t{trial}_{n}` | `tgt`: on the target, `it`: on another item, `none`: on no item (70 px threshold) |
| Fixation (other) | `fix_{cross1\|cross2}_t{trial}_{n}`, `fix_emap_{hl\|vl\|hs\|vs\|bl}{block}_{n}` | |
| Saccade          | `{r\|l\|u\|d}_sac_{screen}_t{trial}_{n}`, `{dir}_sac_emap_{...}{block}_{n}` | direction prefix |
| Screens / buttons | `cross1_t{n}`, `ms_t{n}`, `cross2_t{n}`, `vs_t{n}`, `vsend_t{n}`, `blue`, `red` | |

So `epoch_id='tgt_fix_vs'` takes every target fixation during visual search, `'l_sac'` every leftward
saccade, `'sac_emap'` every eye-map saccade. `+` combines ids (`'it_fix_vs+tgt_fix_vs'`). Fixation and
saccade epochs get the matching rows of `subject.fixations` / `subject.saccades` as metadata. Ids ending in
`_sub` are the subsampled epochs written by `subsample_epochs.py`.

### Trial and data parameters
Analysis scripts are driven by three dicts at the top of the script:

- `trial_params`: `epoch_id`, `corrans` (correct answers), `tgtpres` (target present), `mss`, `trialdur`
  (VS duration range), `evtdur` (minimum fixation/saccade duration; negative for maximum), `reject`
  (`None` = 5e-12 T, `False` = none, `'subject'` = per-subject value). `None` means "do not filter".
  **Any field given as a list is run once per value and the pairwise differences are computed** (e.g.
  `'mss': [1, 2, 4]`, or `'epoch_id': ['tgt_fix_vs', 'it_fix_vs']`).
- `meg_params`: `chs_id` (`'mag'`, a region or combination such as `'parietal_occipital_L'`, `'sac_chs'`),
  `band_id` (`None`, `'Delta'` 1-4, `'Theta'` 4-8, `'Alpha'` 8-12, `'Beta'` 12-30, `'Gamma'` 30-45,
  `'HGamma'` 45-100, `'Broad'`, combinations like `'Theta_Alpha'`, or an `(l_freq, h_freq)` tuple),
  `filter_sensors`, `filter_method`, `data_type` (`'ICA'` or `'RAW'`), `downsample`.
- `trf_params` (TRF only): `input_features` (event ids, optionally with sub-features such as
  `{'it_fix_ms+tgt_fix_ms': ['correct', 'mss2', 'mss4']}`), `standarize`, `fit_power` (Hilbert envelope),
  `alpha`, `tmin`, `tmax`, `baseline`.

### Run paths
Epochs, evoked data and figures are cached in a folder that encodes the parameters:

```text
{run_path} = Band_{band_id}\{epoch_id}_mss{mss}_corrans{corrans}_tgtpres{tgtpres}_trialdur{trialdur}_evtdur{evtdur}_{tmin}_{tmax}_bline{baseline}\
```

Scripts first try to load existing epochs/evoked from that folder and only re-epoch if missing. Delete the
folder (or change a parameter) to recompute.

**Note:** `evoked.py` (and `clean_ica.py`, which reads its output) use the older short names
`..._Corr{}_tgt{}_tdur{}_...` instead of `corrans/tgtpres/trialdur`, so their caches are not shared with
`source_estimation_evt.py` / `mtrf.py`.

### Source models
Files under `Save\Source_Data\` use `{model} = surface_ico{ico}`, `volume_ico{ico}_{spacing}` or
`mixed_ico{ico}_{spacing}`. `{subject_code}` is the subject id when the subject has a FreeSurfer
reconstruction in `MRI_DATA\FreeSurfer_out\`, and `fsaverage` otherwise (or with `force_fsaverage=True`).


## BRIEF EXPLANATION OF WHAT IS USED IN EACH SCRIPT:

Paths are relative to the `MEGEYEHS` root. The `paths()` method that resolves each one is in brackets.

### 1. preprocessing.py:

**NEEDED:**
- Raw MEG: ...\DATA\CTF_DATA\{subject_id}\*{subject_id}*.ds  [`ctf_path`]
- Raw ET: ...\DATA\ET_DATA\{subject_id}\*{subject_id}*.asc  [`et_path`]
- Behavioural data: ...\DATA\BH_DATA\{subject_id}\*.csv  [`bh_path`]
- Item positions: ...\DATA\pos_items_210_target.csv  [`item_pos_path`]
- Subject parameters in `setup.exp_info` / `setup.config`
- Manual annotations, if a previous pass exists: ...\Python\Save\Preprocessed_Data\{subject_id}\clean_annotations.csv

**OUTPUT:**  [`preproc_path`]
- Preprocessed MEG: ...\Python\Save\Preprocessed_Data\{subject_id}\Subject_{subject_id}_meg.fif
- Subject object (behaviour, fixations, saccades, config): ...\Subject_data.pkl
- Fixations / saccades tables: ...\fixations.csv, saccades.csv
- Scaled ET channels: ...\et_data.pkl
- Events and event-id map: ...\Subject_{subject_id}_eve.fif, Subject_{subject_id}_eve_map.csv
- Run configuration: ...\Python\Config\config.pkl  [`config_path`]
- PSD figures: ...\Python\Plots\Preprocessing\{subject_id}\  (`plot = True` adds performance, pupil,
  fixation/saccade and per-trial scanpath figures)

**Note:** The ET is read from the MEG ADC channels (`exp_info.et_channel_names`), not from the .asc file:
the DAC delay is removed, gaze is rescaled to pixels, blinks are set to NaN, screens are annotated from the
trigger channel (or by aligning the .asc data with the MEG for `no_trig_subjects`), fixations/saccades are
detected and classified, fixations are assigned to the nearest item, and the scaled ET channels are written
back into the MEG data. Line noise is notch-filtered and bad channels are interpolated.

**Note:** Re-running from raw re-applies `clean_annotations.csv`, so the visual pass of
`artifact_annot.py` does not need to be repeated.

### 2. artifact_annot.py:

**NEEDED:**
- Preprocessed MEG and subject: ...\Python\Save\Preprocessed_Data\{subject_id}\  [`preproc_path`]

**OUTPUT:**
- MEG with new annotations (overwrites): ...\Preprocessed_Data\{subject_id}\Subject_{subject_id}_meg.fif
- Annotations for reuse: ...\Preprocessed_Data\{subject_id}\clean_annotations.csv
- Annotated PSD: ...\Python\Plots\Preprocessing\{subject_id}\Annot_PSD.png

**Note:** Interactive. A browser opens in annotation mode; mark segments as `bad` and bad channels, then
close it. Muscle artifacts are then detected automatically (z-score > 5 on 110-140 Hz).

### 3. clean_ica.py:

**NEEDED:**
- Preprocessed MEG and subject: ...\Python\Save\Preprocessed_Data\{subject_id}\  [`preproc_path`]
- Left-saccade RAW epochs and evoked, used to plot component properties and the before/after overlay:
  ...\Python\Save\Epochs_RAW\Band_None\l_sac_mssNone_CorrNone_tgtNone_tdurNone_evtdurNone_-0.05_0.1_bline(-0.05, 0)\Subject_{subject_id}_epo.fif
  (and the same path under `Evoked_RAW`, `_ave.fif`)

**OUTPUT:**
- Downsampled/filtered data (200 Hz, 1-40 Hz): ...\Preprocessed_Data\{subject_id}\down-filt(200_1_40)_meg.fif
- ICA object (64 components, infomax): ...\Python\Save\ICA_Data\{subject_id}\ICA.pkl  [`ica_path`]
- ICA-cleaned MEG: ...\ICA_Data\{subject_id}\Subject_{subject_id}_ICA.fif
- Subject object with `ex_components`: ...\ICA_Data\{subject_id}\Subject_data.pkl
- Figures: ...\Python\Plots\ICA\{subject_id}\ (components and properties if `plot_components=True`;
  `Excluded\Raw_ICA.png` and properties of the excluded components)

**Note:** The saccade epochs must exist first: run `evoked.py` with `use_ica_data=False`, `epoch_id='l_sac'`
and `map = dict(l_sac={'tmin': -0.05, 'tmax': 0.1, 'plot_xlim': (-0.05, 0.1)})`.

**Note:** Interactive. `ica.plot_sources` blocks until closed, then enter the components to exclude separated
by dashes (e.g. `0-1-5`). Ocular components found by Ploch's algorithm (saccade vs fixation variance ratio
> 1.1 on the eye-map epochs) are added to the manual selection.

**Note:** Existing downsampled data and `ICA.pkl` are reused; the ICA is refitted only if the downsampled
file had to be recomputed.

### 4. back_noise_preproc.py:

**NEEDED:**
- Empty-room recordings: ...\DATA\CTF_DATA\BACK_NOISE\QA_*_{date_id}_01.ds  [`ctf_path`]
  (dates in `exp_info.noise_recordings`, line-noise frequencies in `exp_info.background_line_noise_freqs`)

**OUTPUT:**
- Preprocessed noise: ...\Python\Save\Preprocessed_Data\BACK_NOISE\{date_id}_meg.fif  [`preproc_path`]
- PSD before/after notch: ...\Python\Plots\Preprocessing\BACK_NOISE\{date_id}RAW-Filtered_PSD.png

**Note:** Applies 3rd-order gradient compensation. Required for the noise covariance of the LCMV filters.

### 5. evoked.py:

**NEEDED:**
- ICA (or preprocessed, `use_ica_data=False`) MEG and subject  [`ica_path` / `preproc_path`]
- Cached epochs/evoked in the run path, if they exist

**OUTPUT:**
- Epochs: ...\Python\Save\Epochs_{ICA|RAW}\{run_path}\Subject_{subject_id}_epo.fif  [`save_path`]
- Evoked: ...\Python\Save\Evoked_{ICA|RAW}\{run_path}\Subject_{subject_id}_ave.fif and Grand_average_ave.fif
- Figures: ...\Python\Plots\Evoked_{ICA|RAW}\{run_path}\{chs_id}\ (per subject, grand average, topomap at
  peak; frontal channels for saccade ids)  [`plots_path`]

**Note:** Uses module-level variables (`epoch_id`, `mss`, `corr_ans`, `tgt_pres`, ...) instead of the
`trial_params` dict, and the short run-path names (see [Run paths](#run-paths)). Epoch windows can be
overridden with the local `map` dict.

### 6. mtrf.py:

**NEEDED:**
- ICA (or preprocessed) MEG and subject, filtered/downsampled according to `meg_params` (cached by `load.meg`)

**OUTPUT:**
- Input arrays and bad-annotation masks: ...\Python\Save\TRF\{subject_id}\*.pkl
- Fitted models: ...\Python\Save\TRF_{ICA|RAW}[_ENV]\Band_{band}[_down{sfreq}]\{trf_path}\{chs_id}\TRF_{subject_id}.pkl
- Feature responses, grand averages and permutation-test figure (`GA_features_*`): same path under ...\Python\Plots\

**Note:** One model is fitted per region (frontal, temporal, central, parietal, occipital) when
`chs_id='mag'`. Each input feature is an impulse train at the event onsets (or the sub-feature value),
zeroed in bad annotations. `fit_power=True` fits the Hilbert envelope and adds `_ENV` to the paths.
`alpha='best'` reads per-subject alphas from `Best_alphas.pkl` (see `mtrf_val.py`).

### 7. coreg-headmodel_setup.py:

**NEEDED:**
- ICA (or preprocessed) MEG and subject  [`ica_path` / `preproc_path`]
- FreeSurfer reconstruction: ...\DATA\MRI_DATA\FreeSurfer_out\{subject_id}, or fsaverage  [`mri_path`]
- Head digitisation: ...\DATA\OPT_DATA\{subject_id}\Model_Mesh_5m_headers.pos  [`opt_path`]
- Preprocessed empty-room noise for the subject (`exp_info.subjects_noise`)

**OUTPUT:**  [`sources_path`]
- Transform (saved from the coregistration GUI): ...\DATA\MRI_DATA\FreeSurfer_out\{subject_code}\bem\{subject_code}-trans.fif
- Digitisation as MNE info: ...\DATA\OPT_DATA\{subject_id}\info_raw.fif
- BEM solution: ...\Python\Save\Source_Data\{subject_code}\{subject_code}_bem_ico{ico}-sol.fif
- Source space: ...\Python\Save\Source_Data\{subject_code}\{subject_code}_{model}-src.fif
- Forward model: ...\Python\Save\Source_Data\{subject_id}\{subject_code}_{model}-fwd.fif
- LCMV filters: ...\Python\Save\Source_Data\{subject_id}\{subject_code}_{model}_{pick_ori}-lcmv.fif
  (`-hfreq-lcmv.fif` with `high_freq=True`, built on 45-100 Hz data and noise)

**Note:** Interactive only the first time for each subject with MRI: `mne.gui.coregistration` opens, fit the
fiducials/head shape and save the transform to the path above. Subjects without MRI use
`fsaverage-trans.fif`.

**Note:** Data covariance uses the whole recording; noise covariance uses the subject's empty-room recording
with the same bad channels and, for ICA data, the same excluded ICA components. The LCMV rank is the number
of good magnetometers minus the excluded ICA components.

**Note:** `source_estimation_evt.py` morphs every subject to the fsaverage source space
`Source_Data\fsaverage\fsaverage_{model}-src.fif`, so that file must exist for the chosen `surf_vol`/`ico`
(it is created when this script runs for a subject without MRI, or with `force_fsaverage=True`).

**Note:** The parameters (`surf_vol`, `ico`, `spacing`, `pick_ori`, `use_ica_data`, `high_freq`) must match
those used in `source_estimation_evt.py`.

### 8. source_estimation_evt.py:

**NEEDED:**
- Forward model and LCMV filters from `coreg-headmodel_setup.py`
- fsaverage source space: ...\Python\Save\Source_Data\fsaverage\fsaverage_{model}-src.fif
- Epochs/evoked in the run path, or the MEG data to compute them; TRF models for `source_estimation='trf'`

**OUTPUT:**
- Epochs / evoked / covariance caches: ...\Python\Save\{Epochs|Evoked|Cov_Epochs}_{data_type}\{run_path}\
- Source figures (individuals, grand average, differences, significant clusters and their regions):
  ...\Python\Plots\Source_Space_{data_type}\{run_path}\{lcmv}_{surf_vol}_ico{ico}[_{spacing}]_{pick_ori}_{bline_mode}_{source_estimation}\

**Note:** `source_estimation` selects the input: `'evk'` (evoked), `'epo'` (mean over single-epoch
estimates), `'cov'` (active vs baseline covariance power, `active_times`) or `'trf'` (TRF responses).
`source_power=True` uses the Hilbert envelope in source space. Every subject is morphed to fsaverage before
averaging; differences are computed for each list-valued `trial_params` field.


## Other scripts

Not part of the core, but useful and actively used. They all rely on the conventions above.

- `subsample_epochs.py` – equalises the number of distractor (`it_fix_vs`) and target (`tgt_fix_vs`) fixation
  epochs per subject by subsampling the larger set (longest fixations by default); writes the `*_sub` epoch ids.
- `it_vs_tgt_evoked.py` – sensor-level comparison of target vs distractor fixations (`*_sub`) with cluster
  permutation tests.
- `time_frequency.py` – sensor-level time-frequency power/ITC per region, grand average, condition
  differences and permutation tests.
- `surface_sources_tfr.py` – source time-frequency on a surface source space, averaged per
  `aparc.a2009s` label, with permutation tests and region clustering.
- `surface_sources_tfr_regions.py` – same, with `aparc` labels grouped into lobes (`regions_id`), TF per
  region and cluster permutation tests.
- `surface_sources_TRF.py` – mTRF fitted on source-space label time courses (`aparc.a2009s`, `pca_flip`).
- `connectivity.py` – source-space connectivity between labels (envelope correlation or spectral
  connectivity, `mne_connectivity`), per subject, grand average and condition differences.
- `mtrf_val.py` – per-subject ridge alpha selection for `mtrf.py` (`Best_alphas.pkl`).

Anything else in the folder is one-off testing or plotting and is not maintained.
