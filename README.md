# Modelling multi-modal migratory navigation in greater white-fronted geese using inverse reinforcement learning

This repository provides the computational workflow accompanying the paper "Modelling multi-modal migratory navigation in greater white-fronted geese using inverse reinforcement learning". The workflow comprises tracking-data preprocessing, environmental alignment, model-variable creation, reward estimation, policy generation, trajectory simulation, and evaluation. Interactive notebooks support configuration and analysis; JSON-driven Python entry points support batch execution.

## Repository organisation

| Location | Purpose |
| --- | --- |
| `dataPreprocess/` | Notebook for cleaning trajectories and preprocessing environmental layers. |
| `dataPreprocess/support_package_data/` | Functions for tracking and environmental processing. |
| `modelRunning/` | Main notebook and batch entry points for variable creation, IRL training, policy generation, and track annotation. |
| `modelRunning/support_package_data/` | Functions for variable creation, IRL training, policy generation, simulation, and model evaluation. |
| `modelRunning/hpc_config/` | JSON configurations for the main model, the feature-subset baselines, and track annotation. |

## Data requirements

Tracking records and environmental datasets are not included. Replace the `set_...` placeholders in the notebooks and JSON configurations with your own paths before execution.

| Input | Content |
| --- | --- |
| Tracking CSV files | Timestamps, longitude/latitude, tag and individual identifiers, satellite count, speed, heading, and height. |
| Environmental data | Wind, elevation, distance to coastline, distance to water (and water body IDs), covering the study area and period. |
| Geomagnetic data | Annotated with [MagGeo](https://github.com/MagGeo/MagGeo), which requires a separate installation and your own Swarm token. |

## Notebook workflow

Run each notebook from its own directory, since local imports use `./support_package_data`.

### 1. Preprocess data

`dataPreprocess/projectCode_dataPreprocess.ipynb`:

1. Clean the tracks, separate flight from stopover points, and split flight segments.
2. Resample the tracks in time and assign them to grid cells.
3. Create the modelling buffer around the tracks.
4. Resample the wind, geomagnetic, and landmark layers, then align them to the reference grid and clip them to the buffer.

The outputs are `spatialDiscrete_<dataset>` and `buffer.nc` in the track directory, and the aligned NetCDF layers in the environmental directory.

### 2. Train and evaluate the model

`modelRunning/projectCode_modelRunning.ipynb`:

1. Set the configuration directory and select a configuration.
2. Create variables, train the reward model, and save the policy.
3. Inspect the reward weights, reward maps, and track-level rewards.
4. Simulate trajectories from the saved policy.
5. Evaluate feature matching, geometric similarity, and simulation consistency.

The feature-subset baselines (magnetic, landmark, wind) reuse the variables and data of the main model, so create variables with the main configuration only. Simulate the main model and all three baselines before comparing their geometric similarity.

In the configurations, keep the leading `/` in `task_name`, `data_name`, `irl_methodName`, and `sub_task_name`, because paths are formed by concatenation.

## Track annotation

`run_annotate.py` adds feature values or rewards to each track point and saves the result beside the input CSV. Set `csv_path` to one CSV or a list of CSVs.

| Configuration | Output |
| --- | --- |
| `config_static_feature.json` | Model feature values. |
| `config_static_reward.json` | Total reward. |
| `config_static_featureReward.json` | Reward of each feature and total reward. |

## Batch execution on HPC

The notebook calls Python entry points as examples. Users can decide whether to run them in the notebook or on an HPC system, depending on the computing resources. 

Each Python entry point takes one JSON configuration. Run the commands from `modelRunning/` using the job system of your own HPC:

```bash
python run_createVariables.py hpc_config/config_geeseAutumnMigration.json
python run_modelRunning.py hpc_config/config_geeseAutumnMigration.json
python run_savePolicy.py hpc_config/config_geeseAutumnMigration.json
python run_annotate.py hpc_config/config_static_feature.json
```

For a baseline, run only `run_modelRunning.py` and `run_savePolicy.py` with its configuration, such as `config_geeseAutumnMigration_wind.json`.

## Outputs

```text
<modelOutput_root_dir>/<task_name>/
    log/
    maxEnt/                      # Shared features, masks, and transition blocks
        model/                   # Main model
            train/               # Training tracks, reward, and weights
            test/                # Test tracks, policies, simulations, and evaluation
            plot/
            baseline_<name>/     # Feature-subset baselines
```
