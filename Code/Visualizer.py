# visualizer.py
import zmq, time, argparse, json
import numpy as np
import matplotlib.pyplot as plt
from common import deserialize, closest_point_on_path, compute_kpis

def run_visualizer(args):
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect("tcp://localhost:5556")
    print("Visualizer SUB socket connected to tcp://localhost:5556")
    sub.setsockopt_string(zmq.SUBSCRIBE, "pose")
    sub.setsockopt_string(zmq.SUBSCRIBE, "done")
    print("Visualizer subscribed to 'pose', 'path', and 'events'")
    path = None
    poses = []
    times = []
    lateral_errors = []
    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)
    start_t = None
    with open("path.json", "r") as f:
        path = np.array(json.load(f))
    print("Visualizer loaded path from path.json")
    while True:
        socks = dict(poller.poll(timeout=100))
        
        if sub in socks and socks[sub] == zmq.POLLIN:
            raw = sub.recv()
            topic, msg = deserialize(raw)
            print(f"Visualizer received message on topic '{topic}'")
            if topic == "done":
                print("Visualizer finished run, computing KPIs and saving results")
                kpis = compute_kpis(times, lateral_errors, arrived=True, end_time=times[-1])
                print("KPIs:", kpis)
                # Save lateral error plot
                plt.figure()
                plt.plot(times, lateral_errors)
                plt.xlabel("t [s]"); plt.ylabel("lateral error [m]")
                plt.title("Lateral error over time")
                plt.grid(True)
                plt.savefig("lateral_error.png")
                # Save final trajectory plot
                plt.figure()
                plt.plot(path[:,0], path[:,1], 'k--', label='path')
                ps = np.array(poses)
                plt.plot(ps[:,0], ps[:,1], '-b', label='robot')
                plt.axis('equal')
                plt.title("Robot Trajectory vs Path")
                plt.legend()
                plt.savefig("trajectory.png")
                np.savez("run_data.npz", times=np.array(times), poses=np.array(poses), lateral=np.array(lateral_errors))
                print("Visualizer saved plots and data to disk")
                return
            if path is not None:
                t = msg["t"]
                if start_t is None: start_t = t
                p = np.array(msg["pose"])
                poses.append(p)
                times.append(t)
                _, _, dist, _ = closest_point_on_path(p[:2], path)
                lateral_errors.append(dist)
                print(f"Visualizer received pose at t={t:.2f}: {p}, lateral error={dist:.4f}")
        
        if args.live_plot and len(poses) > 0:
            print("Visualizer updating live plot")
            plt.clf()
            plt.plot(path[:,0], path[:,1], 'k--', label='path')
            ps = np.array(poses)
            plt.plot(ps[:,0], ps[:,1], '-b', label='robot')
            plt.axis('equal'); plt.pause(0.001)
        
        #if start_t is not None and  times and (times[-1] >= args.run_time - 1):


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live_plot", action='store_true', default=True)
    parser.add_argument("--run_time", type=float, default=15.0)
    args = parser.parse_args()
    run_visualizer(args)
