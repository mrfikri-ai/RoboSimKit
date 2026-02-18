import os
import sys

# Ensure repo root is on path so imports work when running this file directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt

from visualization.plotter2d import MobileRobotPlotter2D

from controllers import plot_standard_results
from controllers.trajectory_generator import figure8_goal
from controllers.lqr_tracking import unicycle_lqr_tracking_step
from models.unicycle import step as unicycle_step
from utils.angles import wrap_angle


SHOW_2D = True

# Simulation settings
Ts = 0.01
t_max = 20.0

# Initial state (state = [px, py, theta])
init_state = np.array([0.0, 0.0, 0.0], dtype=float)

# Trajectory settings (figure-8 / lemniscate-like)
A = 1.5  # x amplitude [m]
B = 1.0  # y amplitude [m]
w = 0.6  # rad/s

# LQR weights (error-state is [e_x, e_y, e_theta] in reference frame)
Q = np.diag([18.0, 18.0, 8.0])
R = np.diag([0.9, 0.7])

# Control saturation
V_MAX = 2.0
OMEGA_MAX = 6.0

# Visualization field limits
field_x = (-2.5, 2.5)
field_y = (-2.0, 2.0)


def run():
    sim_iter = int(t_max / Ts) + 1

    state = init_state.copy()
    state_hist = np.zeros((sim_iter, 3), dtype=float)
    ref_hist = np.zeros((sim_iter, 3), dtype=float)
    u_hist = np.zeros((sim_iter, 2), dtype=float)

    if SHOW_2D:
        vis = MobileRobotPlotter2D(mode="unicycle", use_icon=True)
        vis.set_field(field_x, field_y)

        # Draw the full reference path so tracking is easy to see.
        t_grid = np.arange(sim_iter) * Ts
        ref_xy = np.array([figure8_goal(float(ti), A=A, B=B, w=w)[:2] for ti in t_grid], dtype=float)
        vis.ax.plot(ref_xy[:, 0], ref_xy[:, 1], ":", color="r", label="reference")
        vis.ax.legend(loc="upper right")

    for it in range(sim_iter):
        t = it * Ts

        ref_state, u, _, _ = unicycle_lqr_tracking_step(
            state,
            float(t),
            float(Ts),
            A=A,
            B=B,
            w=w,
            Q=Q,
            R=R,
            v_max=V_MAX,
            omega_max=OMEGA_MAX,
        )

        state_hist[it] = state
        ref_hist[it] = ref_state
        u_hist[it] = u

        state = unicycle_step(state, u, Ts)
        state[2] = wrap_angle(state[2])

        if SHOW_2D:
            vis.update_time_stamp(t)
            vis.update_goal(ref_state)
            vis.update_trajectory(state_hist[: it + 1], control=u)
            plt.pause(1e-3)

    return state_hist, ref_hist, u_hist


if __name__ == "__main__":
    state_hist, ref_hist, u_hist = run()
    plot_standard_results(
        mode="unicycle",
        Ts=Ts,
        state_hist=state_hist,
        goal_hist=ref_hist,
        u_hist=u_hist,
        goal_label="ref",
    )
    plt.show()
