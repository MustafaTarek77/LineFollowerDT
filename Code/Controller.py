# controller.py
import zmq, time, argparse
import numpy as np
from common import deserialize, serialize, closest_point_on_path, wrap_angle
import json

class PIDController:
    def __init__(self, Kp, Ki, Kd, dt, v_nom=0.8, ke=1.0):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.dt = dt
        self.integral = 0.0
        self.prev_err = 0.0
        self.v_nom = v_nom
        self.ke = ke

    def step(self, heading_err):
        self.integral += heading_err * self.dt
        derivative = (heading_err - self.prev_err) / self.dt
        self.prev_err = heading_err
        omega = self.Kp*heading_err + self.Ki*self.integral + self.Kd*derivative
        # linear velocity scaling
        v = self.v_nom * max(0.2, 1.0 - 0.4*abs(heading_err))
        return v, omega

def run_controller(args):
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect("tcp://localhost:5556")
    print("Controller SUB socket connected to tcp://localhost:5556")
    sub.setsockopt_string(zmq.SUBSCRIBE, "pose")
    sub.setsockopt_string(zmq.SUBSCRIBE, "done")
    pub = ctx.socket(zmq.PUB)
    pub.bind("tcp://*:5557")
    print("Controller PUB socket bound to tcp://*:5557")
    path_points = None
    pid = PIDController(args.Kp, args.Ki, args.Kd, args.dt, v_nom=args.v_nom, ke=args.ke)
    t = 0.0
    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)
    with open("path.json", "r") as f:
        path_points = np.array(json.load(f))
    print("Controller loaded path from path.json")
    while True:
        socks = dict(poller.poll(timeout=100))
        if sub in socks and socks[sub] == zmq.POLLIN:
            raw = sub.recv()
            topic, msg = deserialize(raw)
            print(f"Controller received message on topic '{topic}': {msg}")
            if topic == "done":
                print("Controller received 'done' message. Exiting.")
                break
            if path_points is not None:
                p = np.array(msg["pose"])
                pos = p[:2]
                theta = p[2]
                close_pt, tangent, dist, idx = closest_point_on_path(pos, path_points)
                # lateral error: compute signed distance using normal
                # normal = tangent + pi/2
                normal = tangent + np.pi/2
                rel = pos - close_pt
                e = -np.dot(rel, [np.cos(normal), np.sin(normal)])
                # desired heading with small lateral correction
                theta_d = tangent + np.arctan2(args.ke * e, pid.v_nom)
                heading_err = wrap_angle(theta_d - theta)
                v_cmd, omega_cmd = pid.step(heading_err)
                print(f"Controller sending cmd: v={v_cmd:.3f}, omega={omega_cmd:.3f}")
                pub.send(serialize("cmd", {"v": float(v_cmd), "omega": float(omega_cmd)}))
        time.sleep(args.dt)
        t += args.dt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--Kp", type=float, default=5)
    parser.add_argument("--Ki", type=float, default=0.0)
    parser.add_argument("--Kd", type=float, default=0.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--v_nom", type=float, default=0.8)
    parser.add_argument("--ke", type=float, default=1.0)
    args = parser.parse_args()
    run_controller(args)
