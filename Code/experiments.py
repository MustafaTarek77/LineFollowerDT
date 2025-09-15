# experiments.py
import subprocess, time, os, json
import numpy as np
import matplotlib.pyplot as plt

gain_sets = [
    {"Kp": 1.0, "Ki": 0.0, "Kd": 0.05},
    {"Kp": 2.0, "Ki": 0.0, "Kd": 0.1},
    {"Kp": 3.0, "Ki": 0.1, "Kd": 0.2},
]
noise_levels = [
    {"noise_pos": 0.01, "noise_theta": 0.01},
]

def run_single(x0, y0, th0, gains, run_time=15.0, path="straight", noise=None):
    # start simulator, controller, visualizer as subprocesses
    sim_cmd = ["python", "simulator.py", "--x0", str(x0), "--y0", str(y0), "--th0", str(th0), "--path", path, "--run_time", str(run_time)]
    if noise:
        sim_cmd += ["--noise_pos", str(noise["noise_pos"]), "--noise_theta", str(noise["noise_theta"])]
    ctrl_cmd = ["python", "controller.py", "--Kp", str(gains["Kp"]), "--Ki", str(gains["Ki"]), "--Kd", str(gains["Kd"])]
    viz_cmd = ["python", "visualizer.py", "--run_time", str(run_time)]
    # launch processes
    sim = subprocess.Popen(sim_cmd)
    time.sleep(0.2)  # small stagger
    ctrl = subprocess.Popen(ctrl_cmd)
    time.sleep(0.2)
    viz = subprocess.Popen(viz_cmd)
    viz.wait()
    # ensure others terminated
    sim.terminate(); ctrl.terminate()

def sweep_experiments():
    random_spawns = [(-0.5, 0.4, 0.2), (-0.5, -0.4, -0.1)]
    results = []
    run_idx = 0
    for gains in gain_sets:
        for noise in noise_levels:
            for spawn in random_spawns:
                print("Running:", gains, spawn, noise)
                run_single(*spawn, gains, run_time=15.0, path="straight", noise=noise)
                if os.path.exists("run_data.npz"):
                    data = np.load("run_data.npz")
                    times = data["times"]
                    poses = data["poses"]
                    lateral = data["lateral"]
                    overshoot = float(np.max(np.abs(lateral)))
                    steady = float(np.mean(np.abs(lateral[-max(1,int(len(lateral)*0.1)):])))

                    # Save plot for this run
                    plt.figure()
                    plt.plot(times, lateral)
                    plt.xlabel("Time [s]")
                    plt.ylabel("Lateral error [m]")
                    plt.title(f"Lateral Error (Gains: {gains}, Spawn: {spawn}, Noise: {noise})")
                    plt.grid(True)
                    plot_filename = f"./outputs/lateral_error_run{run_idx}.png"
                    plt.savefig(plot_filename)
                    plt.close()
                    print(f"Saved plot: {plot_filename}")

                    # Save trajectory plot for this run
                    with open("path.json", "r") as f:
                        path_points = np.array(json.load(f))
                    plt.figure()
                    plt.plot(path_points[:,0], path_points[:,1], 'k--', label='path')
                    ps = np.array(poses)
                    plt.plot(ps[:,0], ps[:,1], '-b', label='robot')
                    plt.axis('equal')
                    plt.title(f"Trajectory (Gains: {gains}, Spawn: {spawn}, Noise: {noise})")
                    plt.legend()
                    traj_filename = f"./outputs/trajectory_run{run_idx}.png"
                    plt.savefig(traj_filename)
                    plt.close()
                    print(f"Saved plot: {traj_filename}")

                    run_info = {
                        "gains": gains,
                        "spawn": spawn,
                        "noise": noise,
                        "overshoot": overshoot,
                        "steady": steady,
                        "plot": plot_filename,
                        "trajectory_plot": traj_filename
                    }
                    results.append(run_info)
                    run_idx += 1

    # Save all info as JSON
    with open("./outputs/all_run_data.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    sweep_experiments()
