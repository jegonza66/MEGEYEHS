import os.path
import functions_analysis
import functions_general
import plot_general
import load
import setup
from paths import paths
import matplotlib.pyplot as plt
import scipy
import numpy as np


#----- Path -----#
exp_info = setup.exp_info()

#----- Save data and display figures -----#
use_saved_data = True
save_data = True
save_fig = True
display_figs = True
plot_individuals = False
if display_figs:
    plt.ion()
else:
    plt.ioff()

#-----  Parameters -----#
trial_params = {'corrans': None,
                'tgtpres': True,
                'mss': None,
                'evtdur': None,
                }

meg_params = {'chs_id': 'mag',
              'band_id': (0.1, 40),
              'data_type': 'ICA',
              'downsample': 300
              }

# TRF parameters
trf_params = {'input_features': {'it_fix_vs+tgt_fix_vs': ['correct'],
                                 'tgt_fix_vs': ['correct'], # 'n_fix', 'duration', {'fix_vs': ['item', 'fix_target']} 'pupil'? 'distance'?, 'mss'?,
                                 'sac_vs': None, # duration , avg_vel
                                 'blue': None,
                                 'red': None  # Select features (events)
                                 },
              'add_features': None,
              'standarize': True,
              'fit_power': False,
              'alphas': [1, 10, 50, 100, 500, 1000, 2000],
              'tmin': -0.2,
              'tmax': 0.5,
              }
trf_params['baseline'] = (trf_params['tmin'], -0.05)

# Window durations
cross1_dur, cross2_dur, mss_duration, vs_dur = functions_general.get_duration()
if 'vs' in trf_params['input_features']:
    trial_params['trialdur'] = vs_dur[trial_params['mss']]  # Edit this to determine the minimum visual search duration for the trial selection (this will only affect vs epoching)
else:
    trial_params['trialdur'] = None

# Figure path
fig_path = paths().plots_path() + (f"TRF_{meg_params['data_type']}/Band_{meg_params['band_id']}/{trf_params['input_features']}_mss{trial_params['mss']}_corrans{trial_params['corrans']}_"
                                   f"tgtpres{trial_params['tgtpres']}_trialdur{trial_params['trialdur']}_evtdur{trial_params['evtdur']}_{trf_params['tmin']}_{trf_params['tmax']}_"
                                   f"bline{trf_params['baseline']}_std{trf_params['standarize']}/{meg_params['chs_id']}/").replace(":", "")

# Change path to include downsampled data
if meg_params['downsample'] is not None:
    fig_path = fig_path.replace(f"Band_{meg_params['band_id']}", f"Band_{meg_params['band_id']}_down{meg_params['downsample']}")

# Change path to include envelope power
if trf_params['fit_power']:
    fig_path = fig_path.replace(f"TRF_{meg_params['data_type']}", f"TRF_{meg_params['data_type']}_ENV")

# if trf_params['add_features']:
#     fig_path = fig_path.replace(f"{trf_params['input_features']}".replace(":", ""), f"{trf_params['input_features']}_add{trf_params['add_features']}").replace(":", "")

# Save path
trf_path = fig_path.replace(paths().plots_path(), paths().save_path())

# Define Grand average variables
feature_evokeds = {}
if isinstance(trf_params['input_features'], dict):
    elements = trf_params['input_features'].keys()
elif isinstance(trf_params['input_features'], list):
    elements = trf_params['input_features']
for feature in elements:
    feature_evokeds[feature] = []
    if isinstance(trf_params['input_features'], dict):
        try:
            for value in trf_params['input_features'][feature]:
                feature_value = f'{feature}-{value}'
                feature_evokeds[feature_value] = []
        except:
            pass

# Iterate over subjects
alphas = {}
for sub_idx, subject_code in enumerate(exp_info.subjects_ids):
    trf_fname = f'TRF_{subject_code}.pkl'

    if meg_params['data_type'] == 'ICA':
        # Load subject object
        subject = load.ica_subject(exp_info=exp_info, subject_code=subject_code)
    else:
        # Load subject object
        subject = load.preproc_subject(exp_info=exp_info, subject_code=subject_code)
    # Load MEG data
    meg_data = load.meg(subject=subject, meg_params=meg_params)

    picks = functions_general.pick_chs(chs_id=meg_params['chs_id'], info=meg_data.info)
    meg_sub = meg_data.copy().pick(picks)

    # Compute TRF for defined features
    best_alpha = functions_analysis.run_validation(subject=subject, meg_data=meg_data, trial_params=trial_params, trf_params=trf_params, meg_params=meg_params,
                                        use_saved_data=use_saved_data)

    alphas[subject_code] = best_alpha

print(alphas)

if save_data:
    import save
    save_fname = f'Best_alphas.pkl'
    save.var(alphas, path=trf_path, fname=save_fname)
    print(f'Saved optimal alphas at {save_fname}')


