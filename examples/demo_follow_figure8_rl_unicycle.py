import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure repo root is on path so imports work when running this file directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from visualization.plotter2d import MobileRobotPlotter2D
from controllers import plot_standard_results
from controllers.lqr_tracking import (
    figure8_unicycle_reference_control,
    unicycle_tracking_error_ref_frame,
)
from controllers.trajectory_generator import figure8_goal
from models.unicycle import step as unicycle_step
from utils.angles import wrap_angle

# -------------------------
# Problem setup
# -------------------------
SHOW_2D = True

A = 1.5
B = 1.0
w = 0.6

Ts = 0.02 
t_max_train = 10.0
t_max_eval = 20.0

init_state = np.array([0.0, 0.0, 0.0], dtype=float)

Q_cost = np.diag([18.0, 18.0, 8.0])
R_cost = np.diag([0.9, 0.7])

# Physical Limits (untuk penalty dan safety model)
V_MAX = 2.0
OMEGA_MAX = 6.0

# --- CORRECTION: Penalty Coefficient ---
# Hukuman besar jika melanggar batas. 
# Agent akan belajar menghindari wilayah ini.
PENALTY_COEFF = 100.0 

field_x = (-2.5, 2.5)
field_y = (-2.0, 2.0)

# -------------------------
# RL: State discretization
# -------------------------
class Discretizer:
    def __init__(self):
        self.ex_min, self.ex_max = -2.0, 2.0
        self.ey_min, self.ey_max = -2.0, 2.0
        self.eth_min, self.eth_max = -np.pi, np.pi
        self.vr_min, self.vr_max = 0.0, V_MAX
        self.wr_min, self.wr_max = -OMEGA_MAX, OMEGA_MAX

        self.n_ex = 9
        self.n_ey = 9
        self.n_eth = 9
        self.n_vr = 4
        self.n_wr = 5

        self.ex_edges = np.linspace(self.ex_min, self.ex_max, self.n_ex - 1)
        self.ey_edges = np.linspace(self.ey_min, self.ey_max, self.n_ey - 1)
        self.eth_edges = np.linspace(self.eth_min, self.eth_max, self.n_eth - 1)
        self.vr_edges = np.linspace(self.vr_min, self.vr_max, self.n_vr - 1)
        self.wr_edges = np.linspace(self.wr_min, self.wr_max, self.n_wr - 1)

        self.shape = (self.n_ex, self.n_ey, self.n_eth, self.n_vr, self.n_wr)
        self.n_states = int(np.prod(self.shape))

    def _bin(self, x, edges, n):
        idx = int(np.digitize([x], edges)[0])
        return int(np.clip(idx, 0, n - 1))

    def state_id(self, e, u_ref):
        e = np.asarray(e, dtype=float).reshape(3)
        u_ref = np.asarray(u_ref, dtype=float).reshape(2)
        ex, ey, eth = float(e[0]), float(e[1]), float(e[2])
        vr, wr = float(u_ref[0]), float(u_ref[1])

        i_ex = self._bin(ex, self.ex_edges, self.n_ex)
        i_ey = self._bin(ey, self.ey_edges, self.n_ey)
        i_eth = self._bin(eth, self.eth_edges, self.n_eth)
        i_vr = self._bin(vr, self.vr_edges, self.n_vr)
        i_wr = self._bin(wr, self.wr_edges, self.n_wr)

        return int(np.ravel_multi_index((i_ex, i_ey, i_eth, i_vr, i_wr), self.shape))

# -------------------------
# RL: Discrete action set
# -------------------------
def make_action_table():
    # Action delta dibuat tidak terlalu agresif agar tidak sering melanggar batas
    dv_set = [-0.2, 0.0, 0.2]
    dw_set = [-0.5, 0.0, 0.5]
    actions = []
    for dv in dv_set:
        for dw in dw_set:
            actions.append([dv, dw])
    return np.array(actions, dtype=float)

ACTIONS = make_action_table()
N_ACTIONS = ACTIONS.shape[0]

# -------------------------
# RL: Q-learning training
# -------------------------
def train_q_learning(
    *,
    seed=0,
    episodes=15000,
    gamma=0.95,
    alpha=0.15,
    eps_start=1.0,
    eps_end=0.01,
    eps_decay_episodes=12000,
):
    rng = np.random.default_rng(int(seed))
    disc = Discretizer()
    Q = np.zeros((disc.n_states, N_ACTIONS), dtype=np.float32)

    sim_iter = int(t_max_train / Ts) + 1

    def epsilon(ep):
        frac = min(1.0, ep / float(eps_decay_episodes))
        return eps_start + frac * (eps_end - eps_start)

    print(f"Training (No Clip Policy): {disc.n_states} states, {episodes} episodes...")
    
    for ep in range(1, int(episodes) + 1):
        state = init_state.copy()
        state[:2] += rng.normal(scale=0.1, size=2)
        state[2] = wrap_angle(state[2] + float(rng.normal(scale=0.1)))

        total_return = 0.0
        eps = float(epsilon(ep))

        for it in range(sim_iter):
            t = it * Ts

            ref_state, u_ref = figure8_unicycle_reference_control(float(t), A=A, B=B, w=w)
            e = unicycle_tracking_error_ref_frame(state, ref_state)
            s = disc.state_id(e, u_ref)

            if rng.random() < eps:
                a = int(rng.integers(N_ACTIONS))
            else:
                a = int(np.argmax(Q[s]))

            du = ACTIONS[a]
            
            # --- CORRECTION: NO CLIP HERE ---
            # Biarkan agent memerintahkan nilai berapapun
            u_command = u_ref + du 

            # Simulate step
            # Catatan: unicycle_step DI DALAMNYA harus tetap memiliki safety limit
            # agar simulasi tidak error, tapi policy kita tidak melakukan clip.
            next_state = unicycle_step(state, u_command, Ts)
            next_state[2] = wrap_angle(next_state[2])

            ref_state2, _ = figure8_unicycle_reference_control(float(t + Ts), A=A, B=B, w=w)
            e2 = unicycle_tracking_error_ref_frame(next_state, ref_state2)
            s2 = disc.state_id(e2, u_ref)

            # --- CORRECTION: REWARD WITH PENALTY ---
            # 1. Cost normal (tracking error + control effort)
            cost = float(e.T @ Q_cost @ e + du.T @ R_cost @ du) * Ts
            
            # 2. Constraint Penalty (Soft Constraint)
            # Hukuman kuadratik jika melebihi batas
            v_violation = max(0.0, abs(u_command[0]) - V_MAX)
            w_violation = max(0.0, abs(u_command[1]) - OMEGA_MAX)
            penalty = PENALTY_COEFF * (v_violation**2 + w_violation**2)

            r = -cost - penalty
            
            # Bonus kecil jika tracking bagus
            if (abs(e[0]) < 0.1) and (abs(e[1]) < 0.1) and (abs(e[2]) < 0.1):
                r += 0.1

            td_target = r + gamma * float(np.max(Q[s2]))
            Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * td_target

            total_return += r
            state = next_state

        if ep % 500 == 0:
            print(f"[Q-learning] ep={ep:5d} return={total_return:8.3f} eps={eps:.3f}")

    return Q, disc

# -------------------------
# Evaluation
# -------------------------
def run_policy(Q, disc: Discretizer):
    sim_iter = int(t_max_eval / Ts) + 1
    state = init_state.copy()
    
    state_hist = np.zeros((sim_iter, 3), dtype=float)
    ref_hist = np.zeros((sim_iter, 3), dtype=float)
    u_hist = np.zeros((sim_iter, 2), dtype=float)

    if SHOW_2D:
        vis = MobileRobotPlotter2D(mode="unicycle", use_icon=True)
        vis.set_field(field_x, field_y)
        t_grid = np.arange(sim_iter) * Ts
        ref_xy = np.array([figure8_goal(float(ti), A=A, B=B, w=w)[:2] for ti in t_grid], dtype=float)
        vis.ax.plot(ref_xy[:, 0], ref_xy[:, 1], ":", color="r", label="reference")
        vis.ax.legend(loc="upper right")

    for it in range(sim_iter):
        t = it * Ts
        ref_state, u_ref = figure8_unicycle_reference_control(float(t), A=A, B=B, w=w)
        e = unicycle_tracking_error_ref_frame(state, ref_state)
        s = disc.state_id(e, u_ref)

        a = int(np.argmax(Q[s]))
        du = ACTIONS[a]
        
        # --- NO CLIP ---
        u = u_ref + du 

        state_hist[it] = state
        ref_hist[it] = ref_state
        u_hist[it] = u # Catat perintah asli (bisa > MAX)

        state = unicycle_step(state, u, Ts)
        state[2] = wrap_angle(state[2])

        if SHOW_2D:
            vis.update_time_stamp(t)
            vis.update_goal(ref_state)
            vis.update_trajectory(state_hist[: it + 1], control=u)
            plt.pause(1e-3)

    return state_hist, ref_hist, u_hist

if __name__ == "__main__":
    try:
        Q, disc = train_q_learning(seed=0, episodes=5000)
        state_hist, ref_hist, u_hist = run_policy(Q, disc)

        plot_standard_results(
            mode="unicycle",
            Ts=Ts,
            state_hist=state_hist,
            goal_hist=ref_hist,
            u_hist=u_hist,
            goal_label="ref",
        )
        plt.show()
    except ImportError as e:
        print(f"Missing dependency: {e}")