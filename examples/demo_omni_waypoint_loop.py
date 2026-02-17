import os
import sys

# This setting is to allow imports from the parent directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt

from visualization.plotter2d import MobileRobotPlotter2D
from controllers import controller_pose_p, plot_standard_results, select_model


# Omniwheel go-to-goal scenario: A -> B -> C -> A
MODE = "omnidirectional"
SHOW_2D = True

Ts = 0.01
t_max = 24.0

# State = [px, py, theta]
init_state = np.array([-1.5, -1.0, 0.0], dtype=float)

# Waypoints with labels (A -> B -> C -> A)
WAYPOINT_LABELS = ["A", "B", "C", "A"]
WAYPOINTS = np.array(
    [
        [-1.5, -1.0, 0.0],  # A
        [1.4, -0.8, 0.0],   # B
        [0.2, 1.2, 0.0],    # C
        [-1.5, -1.0, 0.0],  # A (return)
    ],
    dtype=float,
)

# Switch to next waypoint when close enough
GOAL_TOL = 0.08

# Ackermann wheelbase placeholder for API compatibility
L_ACK = 0.3

# Visualization field limits
field_x = (-2.2, 2.2)
field_y = (-1.8, 1.8)


def run():
    sim_iter = int(t_max / Ts) + 1
    u_dim, step_fn, wrap_fn = select_model(MODE, L_ack=L_ACK)

    state = init_state.copy()
    state_hist = np.zeros((sim_iter, 3), dtype=float)
    goal_hist = np.zeros((sim_iter, 3), dtype=float)
    u_hist = np.zeros((sim_iter, u_dim), dtype=float)

    goal_idx = 1  # Start by going from A to B

    if SHOW_2D:
        vis = MobileRobotPlotter2D(mode=MODE, use_icon=True)
        vis.set_field(field_x, field_y)

        # Draw waypoint markers and labels
        vis.ax.scatter(WAYPOINTS[:, 0], WAYPOINTS[:, 1], c="tab:red", marker="x", s=70, label="waypoints")
        for label, wp in zip(WAYPOINT_LABELS, WAYPOINTS):
            vis.ax.text(wp[0] + 0.05, wp[1] + 0.05, label, fontsize=10, color="tab:red")

        vis.show_goal(WAYPOINTS[goal_idx])
        vis.ax.legend(loc="upper right")

    for it in range(sim_iter):
        t = it * Ts
        goal_state = WAYPOINTS[goal_idx]

        state_hist[it] = state
        goal_hist[it] = goal_state

        # Go-to-goal control for omniwheel robot
        u = controller_pose_p(MODE, goal_state, state)
        u_hist[it] = u

        # Advance robot state
        state = step_fn(state, u, Ts)
        state[2] = wrap_fn(state[2])

        # Switch to next waypoint when current one is reached
        pos_err = np.linalg.norm(goal_state[:2] - state[:2])
        if pos_err < GOAL_TOL and goal_idx < len(WAYPOINTS) - 1:
            goal_idx += 1

        if SHOW_2D:
            vis.update_time_stamp(t)
            vis.update_goal(WAYPOINTS[goal_idx])
            vis.update_trajectory(state_hist[: it + 1], control=u)
            plt.pause(1e-3)

    return state_hist, goal_hist, u_hist


if __name__ == "__main__":
    state_hist, goal_hist, u_hist = run()
    plot_standard_results(mode=MODE, Ts=Ts, state_hist=state_hist, goal_hist=goal_hist, u_hist=u_hist)
    plt.show()
