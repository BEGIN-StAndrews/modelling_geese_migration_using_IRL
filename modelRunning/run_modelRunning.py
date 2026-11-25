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
def modelRunning(config):

    # ---Config basic parameters---
    # Config root dir
    modelOutput_root_dir = config.get("modelOutput_root_dir")

    # Config current task and its spatial-temporal range
    task_name = config.get("task_name")
    sub_task_name = config.get("sub_task_name")
    if sub_task_name is None:
        sub_task_name = ''
    # y, x, time, season as state space
    areaInfo = config.get("areaInfo")

    # Config the combined path based on task
    log_path =  modelOutput_root_dir + task_name + "/log" + sub_task_name
    os.makedirs(log_path, exist_ok=True)

    # Config involved features in current task
    feature_list = config.get("feature_list")
    sub_feature_list = config.get("sub_feature_list")
    train_feature_list = []
    if sub_feature_list is None:
        sub_feature_list = []
        train_feature_list = feature_list
    else:
        train_feature_list = sub_feature_list

    # ---Create a global logger---
    notebook_logger = NotebookLogger()

    # ---Config IRL parameters---
    # Define IRL method
    irl_methodName = config.get("irl_methodName")

    # Define gradient optimization parameters
    opt_eps = config.get("opt_eps")
    opt_maxIter = config.get("opt_maxIter") # Training round
    opt_lr = config.get("opt_lr")

    # Define SVF calculation parameters
    svf_gamma = config.get("svf_gamma") # Discount of reward, agent nearsighted 0 or farsighted 1
    svf_eps = config.get("svf_eps")

    # Define action space
    actions = config.get("actions")

    # Define max time step (related to the global longest track)
    timeStep_max = config.get("timeStep_max")

    # Define state transition parameters
    stateTrans_block = config.get("stateTrans_block") # block size (For large mode only)

    # Need checkpoint file for back-up (Mainly for HPC)
    checkpoint_require = config.get("checkpoint_require")

    # L2 strength per track, a value or a list (grid selected by validation NLL)
    reg_lambda = config.get("reg_lambda")
    # Stay weight in R(s,h) at heading 0 (intercept of the no-displacement outcome)
    add_stay_indicator = bool(config.get("add_stay_indicator", False))

    # Output folders: shared variables in <task>/maxEnt, train / test / val / plot in <task>/maxEnt/model,
    # sub task results in <task>/maxEnt/model/<sub task> (old layout with everything in the method folder still works)
    shared_dir, method_dir, output_dir = irlVariables.get_output_dirs(modelOutput_root_dir, task_name, irl_methodName, sub_task_name)

    # Create task / sub-task files
    os.makedirs(output_dir + "/train", exist_ok=True)
    os.makedirs(output_dir + "/test", exist_ok=True)
    os.makedirs(output_dir + "/plot", exist_ok=True)

    # Validation set (created by run_createVariables when "valSize" is set)
    val_csv_path = method_dir + "/val/val.csv"
    if not os.path.exists(val_csv_path):
        val_csv_path = None

    # ---Run model---
    notebook_logger.start(log_path)
    print(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))

    # --Read global variables--
    with open(shared_dir + '/dict_features', 'rb') as f:
        features_maxent = pickle.load(f)
    invalid_mask_maxent = np.load(shared_dir + "/invalid_mask.npy")

    # --Read training set variables--
    p_initial_maxent = np.load(method_dir + "/train/initial.npy")
    e_features_arr_eachSet_main = np.load(method_dir + "/train/e_features.npy")

    # --Config sub task--
    if sub_task_name != "":
        # Config e_features in sub_task
        e_features_arr_eachSet = np.zeros(len(sub_feature_list))
        for i in range(len(sub_feature_list)):
            for j in range(len(feature_list)):
                if sub_feature_list[i] == feature_list[j]:
                    e_features_arr_eachSet[i] = e_features_arr_eachSet_main[j]
        # Save e_features in sub_task
        np.save(output_dir + "/train/e_features.npy", e_features_arr_eachSet)
    else:
        e_features_arr_eachSet = e_features_arr_eachSet_main

    # --Main processing (linear IRL)--
    reward_maxent, \
    omega_ori_maxent \
    = irlStatic.train_maxEnt_IRL(method_dir + "/train/train.csv", areaInfo,
                                features_maxent, train_feature_list,
                                invalid_mask_maxent, e_features_arr_eachSet,
                                p_initial_maxent, actions,
                                opt_eps, opt_maxIter, opt_lr,
                                svf_gamma, svf_eps,
                                timeStep_max,
                                shared_dir, output_dir,
                                stateTrans_block,
                                omega_init = [0] * len(train_feature_list), checkpoint_require = checkpoint_require,
                                val_csv_path = val_csv_path, reg_lambda = reg_lambda,
                                add_stay_indicator = add_stay_indicator)

    np.save(output_dir + "/train/reward.npy", reward_maxent)
    np.save(output_dir + "/train/omega.npy", omega_ori_maxent)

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
    modelRunning(config)
