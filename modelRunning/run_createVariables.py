# External libraries
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')
import pickle
import datetime
import json

# Local files (import all external files to reload at the same time)
import sys
sys.path.append(os.path.abspath(os.path.join('./support_package_data'))) # Use local external files
import irlVariables
import irlStatic

# Load log recording
class NotebookLogger:
    def __init__(self):
        self.original_stdout = sys.stdout
        self.log_file = None

    def start(self, log_path, filename=None):
        if self.log_file is not None:
            print("Log has started. Please stop first.")
            return

        if filename is None:
            filename = log_path + f"/log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.log_file = open(filename, 'w', encoding='utf-8')

        class Tee:
            def __init__(self, *files):
                self.files = files
            def write(self, obj):
                for f in self.files:
                    f.write(obj)
                    f.flush()
            def flush(self):
                for f in self.files:
                    f.flush()

        sys.stdout = Tee(self.original_stdout, self.log_file)
        print(f"Log starting")

    def stop(self):
        if self.log_file:
            sys.stdout = self.original_stdout
            self.log_file.close()
            self.log_file = None
            print("Log saved")
        else:
            print("No log to record")

# Load json config
def load_config(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Can not find json: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config

# Main function
def createVariables(config):

    # ---Config basic parameters---
    # Config root dir
    track_root_dir = config.get("track_root_dir")
    env_root_dir = config.get("env_root_dir")
    modelOutput_root_dir = config.get("modelOutput_root_dir")

    # Config current task and its spatial-temporal range
    task_name = config.get("task_name")
    sub_task_name = config.get("sub_task_name")
    if sub_task_name is None:
        sub_task_name = ''
    # track and env data name (one data can serve multi tasks)
    data_name = config.get("data_name")
    # y, x, time, season as state space
    areaInfo = config.get("areaInfo")
    # First dimension: Season; Second dimension: Specific time
    time_str = config.get("time_str")

    # Config the combined path based on task
    dataset = config.get("dataset")
    csv_path = track_root_dir + data_name + "/spatialDiscrete_" + dataset  # Tracks file path
    nc_dir = env_root_dir + data_name  # Env features path
    log_path =  modelOutput_root_dir + task_name + "/log"
    os.makedirs(log_path, exist_ok=True)

    # Config involved features in current task
    feature_list = config.get("feature_list")

    # ---Create a global logger---
    notebook_logger = NotebookLogger()

    # ---Config IRL parameters---
    # Define IRL method
    irl_methodName = config.get("irl_methodName")

    # Define action space
    actions = config.get("actions")

    # Define angle num (Include stay angle)
    angleNum = config.get("angleNum")

    # Define state transition parameters
    stateTrans_block = config.get("stateTrans_block") # block size (For large mode only)

    # Define size of test set
    testSize = config.get("testSize")

    # Define size of validation set (fraction of training individuals; None = no val set)
    valSize = config.get("valSize")

    # Rebuild the shared variables even if they already exist
    rebuild_shared = config.get("rebuild_shared")

    # Output folders: shared variables in <task>/maxEnt, train / test / val / plot in <task>/maxEnt/model
    shared_dir, method_dir, output_dir = irlVariables.get_output_dirs(modelOutput_root_dir, task_name, irl_methodName,
                                                                      sub_task_name, allow_legacy = False)

    # Create task / sub-task files
    os.makedirs(output_dir + "/train", exist_ok=True)
    os.makedirs(output_dir + "/test", exist_ok=True)
    os.makedirs(output_dir + "/plot", exist_ok=True)

    if sub_task_name != "":
        print("Sub task does not need to create model variables.")
        sys.exit(1)

    # ---Start creating variables---
    notebook_logger.start(log_path)
    print(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))

    # --For shared global variables (built once per task)--
    if rebuild_shared or not irlVariables.shared_variables_ready(shared_dir, config):
        os.makedirs(shared_dir, exist_ok=True)
        features, invalid_mask, feature_minmax\
        = irlStatic.create_variables_IRL_global(csv_path, nc_dir, shared_dir,
                                                time_str, areaInfo, feature_list, actions, angleNum, stateTrans_block)

        with open(shared_dir + '/dict_features', 'wb') as f:
            pickle.dump(features, f)
        np.save(shared_dir + "/invalid_mask.npy", invalid_mask)
        np.save(shared_dir + "/feature_minmax.npy", feature_minmax)
        # Record the config last, so an interrupted build is redone next time
        irlVariables.save_shared_config(shared_dir, config)

    else:
        print(f"Shared variables found in {shared_dir}, skip building them.")
        invalid_mask = np.load(shared_dir + "/invalid_mask.npy")
        features = None # Loaded below

    # Split training set and test set (fixed seed -> same split)
    irlVariables.split_trainingSet_testSet(csv_path, method_dir, testSize)
    # Split validation set out of training set (must happen before the training variables are built from train.csv;
    # with valSize None it removes a stale val.csv)
    irlVariables.split_trainingSet_validationSet(method_dir, valSize)

    # --Linear IRL--
    if features is None:
        with open(shared_dir + '/dict_features', 'rb') as f:
            features = pickle.load(f)

    # --For training set--
    e_features_arr_eachSet,\
    p_initial_maxent, start_maxent, terminal_maxent \
    = irlStatic.create_variables_IRL_localSet(method_dir + "/train/train.csv",
                                            areaInfo, invalid_mask, features)
    np.save(method_dir + "/train/e_features.npy", e_features_arr_eachSet)
    np.save(method_dir + "/train/initial.npy", p_initial_maxent)
    np.save(method_dir + "/train/start.npy", start_maxent)
    np.save(method_dir + "/train/terminal.npy", terminal_maxent)

    # --For test set--
    _,\
    p_initial_maxent, start_maxent, terminal_maxent \
    = irlStatic.create_variables_IRL_localSet(method_dir + "/test/test.csv",
                                            areaInfo, invalid_mask, features)
    np.save(method_dir + "/test/initial.npy", p_initial_maxent)
    np.save(method_dir + "/test/start.npy", start_maxent)
    np.save(method_dir + "/test/terminal.npy", terminal_maxent)

    print(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    notebook_logger.stop()

if __name__ == "__main__":

    # Load json config
    if len(sys.argv) != 2:
        print("Need json config")
        sys.exit(1)
    json_path = sys.argv[1]
    config = load_config(json_path)

    # Run the function based on the config
    createVariables(config)
