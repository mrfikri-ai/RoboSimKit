from __future__ import annotations

import numpy as np
from utils.angles import wrap_angle
# Ensure these imports match your actual project structure
from .trajectory_generator import figure8_goal, figure8_twist 

def _dlqr_iterative(
    Ad: np.ndarray,
    Bd: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    *,
    max_iter: int = 60,
    tol: float = 1e-9,
) -> np.ndarray:
    """Solve the discrete-time LQR problem via iterative Riccati recursion."""
    Ad = np.asarray(Ad, dtype=float)
    Bd = np.asarray(Bd, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)

    n = Ad.shape[0]
    m = Bd.shape[1]

    # Basic validation
    if Ad.shape != (n, n) or Bd.shape[0] != n or Q.shape != (n, n) or R.shape != (m, m):
        raise ValueError("Matrix dimension mismatch in LQR solver")

    P = Q.copy()

    for _ in range(int(max_iter)):
        BtPB = Bd.T @ P @ Bd
        S = R + BtPB
        
        # Solve for K: S * K = Bd.T @ P @ Ad  => K = S^-1 * (Bd.T @ P @ Ad)
        try:
            K = np.linalg.solve(S, Bd.T @ P @ Ad)
        except np.linalg.LinAlgError:
            # Fallback if S is singular (should not happen if R > 0)
            K = np.linalg.lstsq(S, Bd.T @ P @ Ad, rcond=None)[0]

        P_next = Ad.T @ P @ Ad - Ad.T @ P @ Bd @ K + Q
        
        if float(np.max(np.abs(P_next - P))) < float(tol):
            P = P_next
            break
        P = P_next

    # Final K calculation with converged P
    BtPB = Bd.T @ P @ Bd
    S = R + BtPB
    try:
        K = np.linalg.solve(S, Bd.T @ P @ Ad)
    except np.linalg.LinAlgError:
        K = np.linalg.lstsq(S, Bd.T @ P @ Ad, rcond=None)[0]
        
    return K

def unicycle_tracking_error_ref_frame(state: np.ndarray, ref_state: np.ndarray) -> np.ndarray:
    """Tracking error in reference frame."""
    state = np.asarray(state, dtype=float).reshape(3)
    ref_state = np.asarray(ref_state, dtype=float).reshape(3)

    x, y, th = state
    xr, yr, thr = ref_state

    dx = x - xr
    dy = y - yr

    c = float(np.cos(thr))
    s = float(np.sin(thr))

    e_x = c * dx + s * dy
    e_y = -s * dx + c * dy
    e_th = float(wrap_angle(th - thr))

    return np.array([e_x, e_y, e_th], dtype=float)

def figure8_unicycle_reference_control(t: float, *, A: float, B: float, w: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (ref_state, u_ref) for unicycle along the figure-8 reference."""
    ref_state = figure8_goal(t, A=A, B=B, w=w)
    twist = figure8_twist(t, A=A, B=B, w=w)

    vx, vy, omega_ref = twist
    v_ref = float(np.hypot(vx, vy))

    u_ref = np.array([v_ref, float(omega_ref)], dtype=float)
    return ref_state, u_ref

def unicycle_lqr_tracking_step(
    state: np.ndarray,
    t: float,
    Ts: float,
    *,
    A: float,
    B: float,
    w: float,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    v_max: float = 2.0,
    omega_max: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One tracking step for unicycle using time-varying (gain-scheduled) LQR."""

    ref_state, u_ref = figure8_unicycle_reference_control(t, A=A, B=B, w=w)
    e = unicycle_tracking_error_ref_frame(state, ref_state)

    v_ref, omega_ref = float(u_ref[0]), float(u_ref[1])

    # --- CORRECTION: Regularization for Controllability ---
    # If v_ref is 0, the system loses controllability in e_y direction.
    # We use a regularized velocity for the LQR matrix calculation only.
    v_lqr = v_ref
    if np.abs(v_lqr) < 0.1:
        v_lqr = 0.1 * np.sign(v_ref + 1e-5) # Keep sign, ensure min magnitude
    
    # Linearized error dynamics matrices
    A_ct = np.array(
        [
            [0.0, omega_ref, 0.0],
            [-omega_ref, 0.0, v_lqr], # Use regularized v_lqr here
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    B_ct = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )

    # Euler Discretization
    Ad = np.eye(3) + float(Ts) * A_ct
    Bd = float(Ts) * B_ct

    if Q is None:
        Q = np.diag([15.0, 15.0, 6.0])
    if R is None:
        R = np.diag([0.8, 0.6])

    # Calculate Gain
    K = _dlqr_iterative(Ad, Bd, Q, R, max_iter=50, tol=1e-9)

    # Control Law
    du = -K @ e
    u = u_ref + du

    # Saturation
    u = np.asarray(u, dtype=float)
    u[0] = float(np.clip(u[0], -v_max, v_max))
    u[1] = float(np.clip(u[1], -omega_max, omega_max))

    return ref_state, u, e, K

__all__ = [
    "unicycle_lqr_tracking_step",
    "unicycle_tracking_error_ref_frame",
    "figure8_unicycle_reference_control",
]