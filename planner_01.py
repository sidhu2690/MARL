
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

GRID = 30
N_ROBOTS = 6
N_ADV = 1
STEPS = 500

EPSILON = 1e-6
CONTRA_THRESH = 0.2
SEED = 40

SIGMA0_SQ = 0.05
SIGMA_F = 1.0
LENGTH_SCALE = 3.0

LAMBDA_F = 1.0
LAMBDA_E = 1.0
LAMBDA_D = 0.05
U_MIN = 0.5

LAMBDA_R_MIN = 0.5
LAMBDA_R_MAX = 2.0
SIGMA_R = 2.5

POLICY = "repulsion"
assert POLICY in ("random", "planner", "repulsion"), POLICY
rng = np.random.default_rng(SEED)
     

class AlphaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_true_map(grid):
    xs, ys = np.meshgrid(np.arange(grid), np.arange(grid))
    field = np.zeros((grid, grid))
    for _ in range(5):
        cx, cy = rng.uniform(0, grid, 2)
        amp = rng.uniform(0.5, 1.0)
        sigma = rng.uniform(1.5, 3.5)
        field += amp * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2))
    return (field - field.min()) / (field.max() - field.min() + 1e-8)


def random_walk(grid, steps):
    pos = rng.integers(0, grid, size=2)
    cells = []
    for _ in range(steps):
        while True:
            move = rng.choice([-1, 0, 1], size=2)
            new_pos = np.clip(pos + move, 0, grid - 1)
            if not np.array_equal(new_pos, pos):
                break
        pos = new_pos
        cells.append(tuple(int(v) for v in pos))
    return np.array(cells, dtype=int)


def report_value(true_val, adversarial, cell, agent_id):
    if adversarial:
        seed = abs(hash((agent_id, cell))) % (2**32)
        local_rng = np.random.default_rng(seed)
        bias_sign = 1 if (hash(cell) % 2 == 0) else -1
        bias_mag = local_rng.uniform(0.15, 0.3)
        noise = local_rng.normal(0, 0.05)
        val = true_val + bias_sign * bias_mag + noise
    else:
        val = true_val + rng.normal(0, 0.02)
    return float(np.clip(val, 0, 1))


def rbf_kernel(X1, X2, length_scale=1.0, sigma_f=1.0):
    sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * X1 @ X2.T
    return sigma_f**2 * np.exp(-0.5 / length_scale**2 * sqdist)


def gp_predict(prior, U, M):
    cells = np.flatnonzero(U > 0)
    if not cells.size:
        return np.zeros_like(U), prior
    K = prior[np.ix_(cells, cells)] + np.diag(SIGMA0_SQ / U[cells])
    K_s = prior[cells]
    weights = np.linalg.solve(K, K_s)
    mu = M[cells] @ weights
    cov = prior - K_s.T @ weights
    return mu, cov
     

def next_positions(positions, grid_coords, cov, counts, alpha, U, t):
    variance = np.diag(cov)
    column_energy = np.sum(cov**2, axis=0)
    A = np.divide(alpha**2 @ counts, U, out=np.zeros_like(U), where=U > 0)

    lambda_R = LAMBDA_R_MIN + (LAMBDA_R_MAX - LAMBDA_R_MIN) * t / max(STEPS - 1, 1)
    if POLICY == "planner":
        lambda_R = 0.0

    def gaussian(center):
        dist_sq = np.sum((grid_coords - center) ** 2, axis=1)
        return np.exp(-dist_sq / (2 * SIGMA_R**2))

    position_penalties = np.array([gaussian(pos) for pos in positions])
    total_position_penalty = position_penalties.sum(axis=0)
    target_penalty = np.zeros(len(grid_coords))
    claimed = set()
    targets = np.empty_like(positions)

    for k in range(N_ROBOTS):
        i = (t + k) % N_ROBOTS

        F = alpha[i] * column_energy / (alpha[i] * variance + SIGMA0_SQ)
        E = np.where((U >= U_MIN) & (counts[i] == 0), 1.0 - A, 0.0)
        d = np.max(np.abs(grid_coords - positions[i]), axis=1)
        R = total_position_penalty - position_penalties[i] + target_penalty

        score = LAMBDA_F * F + LAMBDA_E * E - LAMBDA_D * d - lambda_R * R
        score[d == 0] = -np.inf
        x = int(np.argmax(score))
        targets[i] = grid_coords[x].astype(int)

        if x not in claimed:
            target_penalty += gaussian(targets[i])
            claimed.add(x)

    return (positions + np.sign(targets - positions)).astype(int), lambda_R
     

net = AlphaNet()
net.load_state_dict(torch.load("alpha_net.pt", map_location="cpu", weights_only=True))
net.eval()

true_map = make_true_map(GRID)
is_adv = np.array([True] * N_ADV + [False] * (N_ROBOTS - N_ADV))
rng.shuffle(is_adv)

coords = np.array([[r, c] for r in range(GRID) for c in range(GRID)], dtype=float)
prior = rbf_kernel(coords, coords, LENGTH_SCALE, SIGMA_F)

walks = np.zeros((STEPS, N_ROBOTS, 2), dtype=int)
if POLICY == "random":
    for i in range(N_ROBOTS):
        walks[:, i, :] = random_walk(GRID, STEPS)
else:
    positions = rng.integers(0, GRID, size=(N_ROBOTS, 2))
    walks[0] = positions

counts = np.zeros((N_ROBOTS, GRID * GRID), dtype=int)
report_sums = np.zeros((N_ROBOTS, GRID * GRID))

contradictions = np.zeros(N_ROBOTS)
D_sum = np.zeros(N_ROBOTS)
D_n = np.zeros(N_ROBOTS)
cell_data = {}

U_hist = np.zeros((STEPS, GRID, GRID))
M_hist = np.zeros((STEPS, GRID, GRID))
sd_hist = np.zeros((STEPS, GRID, GRID))
mu_hist = np.zeros((STEPS, GRID, GRID))
alpha_hist = np.zeros((STEPS, N_ROBOTS))
lambda_hist = np.zeros(STEPS)
walks_hist = walks.copy()

for t in range(STEPS):
    pos = walks[t]
    for i in range(N_ROBOTS):
        cell = (int(pos[i, 0]), int(pos[i, 1]))
        r = report_value(true_map[cell], is_adv[i], cell, i)

        others = [(j, r_j) for j, r_j in cell_data.get(cell, []) if j != i]
        if others:
            D_sum[i] += np.mean([abs(r - r_j) for _, r_j in others])
            D_n[i] += 1
            for j, r_j in others:
                if abs(r - r_j) > CONTRA_THRESH:
                    contradictions[i] += 1
                    contradictions[j] += 1

        cell_data.setdefault(cell, []).append((i, r))
        x = cell[0] * GRID + cell[1]
        counts[i, x] += 1
        report_sums[i, x] += r

    z = (contradictions - contradictions.mean()) / (contradictions.std() + EPSILON)
    D = np.divide(D_sum, D_n, out=np.zeros_like(D_sum), where=D_n > 0)
    c_norm = contradictions / (t + 1)

    feats = torch.tensor(np.stack([c_norm, z, D], axis=1), dtype=torch.float32)
    with torch.no_grad():
        alpha = net(feats).numpy().astype(float)
    alpha_hist[t] = alpha

    U = alpha @ counts
    M = np.divide(alpha @ report_sums, U, out=np.zeros_like(U), where=U > 0)
    U_hist[t] = U.reshape(GRID, GRID)
    M_hist[t] = M.reshape(GRID, GRID)

    mu, cov = gp_predict(prior, U, M)
    sd_hist[t] = np.sqrt(np.maximum(np.diag(cov), 1e-8)).reshape(GRID, GRID)
    mu_hist[t] = mu.reshape(GRID, GRID)

    if POLICY != "random" and t + 1 < STEPS:
        new_pos, lam = next_positions(walks[t], coords, cov, counts, alpha, U, t)
        walks[t + 1] = new_pos
        lambda_hist[t] = lam

out = Path(f"out_{POLICY}")
out.mkdir(exist_ok=True)
for name, arr in dict(U_hist=U_hist, M_hist=M_hist, sigma_hist=sd_hist,
                      alpha_hist=alpha_hist, is_adv=is_adv, true_map=true_map,
                      mu_hist=mu_hist, walks=walks, lambda_hist=lambda_hist).items():
    np.save(out / f"{name}.npy", arr)

print(f"{POLICY}: saved to {out}/  walks {walks.shape}")
