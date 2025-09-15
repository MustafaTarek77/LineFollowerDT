# simulator.py
import zmq, time, json, argparse
import numpy as np
from common import wrap_angle, serialize, deserialize, closest_point_on_path, bezier_chain
import json
import random

def make_path(path_type):
    if path_type == "straight":
        # straight line along x from (0,0) to (10,0)
        pts = np.stack([np.linspace(0, 10, 201), np.zeros(201)], axis=1)
        return pts.tolist()
    else:
        # simple bezier chain (two cubic segments)
        seg1 = [[0,0],[2,1],[4,-1],[6,0]]
        seg2 = [[6,0],[8,1],[9,-1],[10,0]]
        pts = bezier_chain([seg1, seg2], n_per_seg=200)
        return pts.tolist()

class Simulator:
    def __init__(self, args):
        self.dt = args.dt
        self.pose = np.array([args.x0, args.y0, args.th0], dtype=float)
        self.true_pose = self.pose.copy()
        self.noise_pos = args.noise_pos
        self.noise_theta = args.noise_theta
        self.v = 0.0
        self.omega = 0.0
        self.context = zmq.Context()
        # PUB for pose and path
        self.pub = self.context.socket(zmq.PUB)
        self.pub.bind("tcp://*:5556")
        print("Simulator PUB socket bound to tcp://*:5556")
        # SUB for commands
        self.sub = self.context.socket(zmq.SUB)
        self.sub.connect("tcp://localhost:5557")  # controller publishes commands
        print("Simulator SUB socket connected to tcp://localhost:5557")
        self.sub.setsockopt_string(zmq.SUBSCRIBE, "cmd")
        self.path = make_path(args.path)
        with open("path.json", "w") as f:
            json.dump(self.path, f)
        print("Simulator saved path to path.json")
        self.time = 0.0
        self.run_time = args.run_time
        self.disturbance_active = False
        self.disturbance_time = random.uniform(2.0, self.run_time - 2.0)  # random time in the run
        self.disturbance_duration = random.uniform(0.2, 1.0)  # random duration
        self.disturbance_magnitude = random.uniform(-1.0, 1.0)  # random angular velocity disturbance


    def step_dynamics(self, v_cmd, omega_cmd):
        # apply commands; simple first-order sim: immediate for now
        v = v_cmd
        omega = omega_cmd
        # integrate unicycle
        theta = self.true_pose[2]
        self.true_pose[0] += v * np.cos(theta) * self.dt
        self.true_pose[1] += v * np.sin(theta) * self.dt
        self.true_pose[2] = wrap_angle(self.true_pose[2] + omega*self.dt)

    def sensor_reading(self):
        x = self.true_pose[0] + np.random.normal(scale=self.noise_pos)
        y = self.true_pose[1] + np.random.normal(scale=self.noise_pos)
        th = wrap_angle(self.true_pose[2] + np.random.normal(scale=self.noise_theta))
        return [float(x), float(y), float(th)]

    def has_arrived(self, threshold=0.1):
        end_pt = np.array(self.path[-1])
        pos = self.true_pose[:2]
        return np.linalg.norm(pos - end_pt) < threshold

    def run(self):
        # Give subscribers time to connect
        print("Waiting for subscribers to connect...")
        time.sleep(1)
        # publish path once
        poller = zmq.Poller()
        poller.register(self.sub, zmq.POLLIN)
        last_cmd = {"v": 0.0, "omega": 0.0}
        t0 = time.time()
        while self.time < self.run_time and not self.has_arrived():
            print(f"Sim time: {self.time:.2f}")
            socks = dict(poller.poll(timeout=0))
            if self.sub in socks and socks[self.sub] == zmq.POLLIN:
                data = self.sub.recv()
                topic, msg = deserialize(data)
                print(f"Received message on topic '{topic}': {msg}")
                if topic == "cmd":
                    last_cmd = msg
            # Random disturbance injection
            if (self.disturbance_time <= self.time < self.disturbance_time + self.disturbance_duration):
                disturbance = {"dv": 0.0, "domega": self.disturbance_magnitude}
                self.disturbance_active = True
                print(f"Disturbance injected at t={self.time:.2f}: {disturbance}")
            else:
                disturbance = {"dv": 0.0, "domega": 0.0}
                if self.disturbance_active:
                    print(f"Disturbance ended at t={self.time:.2f}")
                    self.disturbance_active = False

            # Apply disturbance in dynamics step
            v_cmd = last_cmd["v"] + disturbance["dv"]
            omega_cmd = last_cmd["omega"] + disturbance["domega"]
            self.step_dynamics(v_cmd, omega_cmd)
            # publish noisy pose
            pose = self.sensor_reading()
            print(f"Publishing pose: {pose}")
            self.pub.send(serialize("pose", {"t": self.time, "pose": pose}))
            # sleep dt
            time.sleep(self.dt)
            self.time += self.dt

        print("Simulator finished, sending 'done' message.")
        self.pub.send(serialize("done", {}))
        # sleep dt
        time.sleep(self.dt)
        self.time += self.dt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x0", type=float, default=-0.5)
    parser.add_argument("--y0", type=float, default=0.5)
    parser.add_argument("--th0", type=float, default=0.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--noise_pos", type=float, default=0.01)
    parser.add_argument("--noise_theta", type=float, default=0.01)
    parser.add_argument("--path", type=str, default="curved")
    parser.add_argument("--run_time", type=float, default=30.0)
    args = parser.parse_args()
    sim = Simulator(args)
    sim.run()