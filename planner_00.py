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

# Planner defaults. Planner.tex leaves these values open.
LAMBDA_F = 1.0
LAMBDA_E = 1.0
LAMBDA_D = 0.05
U_MIN = 0.5


class AlphaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_true_map(grid, rng):
    xs, ys = np.meshgrid(np.arange(grid), np.arange(grid))
    field = np.zeros((grid, grid))

    for _ in range(5):
        cx, cy = rng.uniform(0, grid, 2)
        amp = rng.uniform(0.5, 1.0)
        sigma = rng.uniform(1.5, 3.5)
        field += amp * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))

    field = (field - field.min()) / (field.max() - field.min() + 1e-8)
    return field


def report_value(true_val, adversarial, cell, agent_id, rng):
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
    return sigma_f ** 2 * np.exp(-0.5 / length_scale ** 2 * sqdist)


def gp_predict(prior, U, M):
    """Condition the cached grid kernel on cells with positive trust mass."""
    cells = np.flatnonzero(U > 0)
    if not cells.size:
        return np.zeros_like(U), prior

    K = prior[np.ix_(cells, cells)] + np.diag(SIGMA0_SQ / U[cells])
    K_s = prior[cells]
    weights = np.linalg.solve(K, K_s)
    mu = M[cells] @ weights
    cov = prior - K_s.T @ weights
    return mu, cov


def exploration_scores(coords, positions, cov, counts, alpha, U):
    """Return one score per robot and grid cell. counts[i, x] is n_i(x)."""
    # Multiply through by alpha so a robot with zero trust has zero field gain.
    column_energy = np.sum(cov ** 2, axis=0)
    a = alpha[:, None]
    F = a * column_energy / (a * np.diag(cov) + SIGMA0_SQ)

    A = np.divide(alpha ** 2 @ counts, U, out=np.zeros_like(U), where=U > 0)
    E = np.where((U >= U_MIN) & (counts == 0), 1.0 - A, 0.0)

    d = np.abs(positions[:, None, :] - coords).max(axis=2)
    return LAMBDA_F * F + LAMBDA_E * E - LAMBDA_D * d


def next_positions(coords, positions, scores):
    # Allow every other cell as a target. As in the original walk, always move.
    here = positions[:, 0] * GRID + positions[:, 1]
    scores[np.arange(len(positions)), here] = -np.inf
    targets = coords[np.argmax(scores, axis=1)]
    return positions + np.sign(targets - positions)


def simulate(net):
    rng = np.random.default_rng(SEED)
    true_map = make_true_map(GRID, rng)
    is_adv = np.arange(N_ROBOTS) < N_ADV
    rng.shuffle(is_adv)

    coords = np.indices((GRID, GRID)).reshape(2, -1).T
    prior = rbf_kernel(coords, coords, LENGTH_SCALE, SIGMA_F)
    positions = rng.integers(0, GRID, size=(N_ROBOTS, 2))

    contradictions = np.zeros(N_ROBOTS)
    D_sum = np.zeros(N_ROBOTS)
    D_n = np.zeros(N_ROBOTS)
    cell_data = {}
    counts = np.zeros((N_ROBOTS, len(coords)), dtype=int)
    report_sums = np.zeros_like(counts, dtype=float)

    U_hist = np.zeros((STEPS, GRID, GRID))
    M_hist = np.zeros_like(U_hist)
    sd_hist = np.zeros_like(U_hist)
    alpha_hist = np.zeros((STEPS, N_ROBOTS))
    walks = np.empty((STEPS, N_ROBOTS, 2), dtype=int)

    for t in range(STEPS):
        walks[t] = positions
        for i, pos in enumerate(positions):
            cell = tuple(pos)
            r = report_value(true_map[cell], is_adv[i], cell, i, rng)
            entries = cell_data.setdefault(cell, [])
            others = [(j, value) for j, value in entries if j != i]
            if others:
                D_sum[i] += np.mean([abs(r - value) for _, value in others])
                D_n[i] += 1
                for j, value in others:
                    if abs(r - value) > CONTRA_THRESH:
                        contradictions[i] += 1
                        contradictions[j] += 1

            entries.append((i, r))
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

        # Reweight all past reports with the current AlphaNet estimates.
        U = alpha @ counts
        M = np.divide(alpha @ report_sums, U, out=np.zeros_like(U), where=U > 0)
        U_hist[t] = U.reshape(GRID, GRID)
        M_hist[t] = M.reshape(GRID, GRID)

        mu, cov = gp_predict(prior, U, M)
        sd_hist[t] = np.sqrt(np.maximum(np.diag(cov), 0)).reshape(GRID, GRID)

        if t + 1 < STEPS:
            scores = exploration_scores(coords, positions, cov, counts, alpha, U)
            positions = next_positions(coords, positions, scores)

    return {
        "U_hist": U_hist,
        "M_hist": M_hist,
        "sigma_hist": sd_hist,
        "alpha_hist": alpha_hist,
        "is_adv": is_adv,
        "true_map": true_map,
        "walks": walks,
        "mu": mu.reshape(GRID, GRID),
    }


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    checkpoint = folder / "alpha_net.pt"
    if not checkpoint.exists():
        checkpoint = folder / "alpha_net_demo.pt"
    net = AlphaNet()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.eval()

    output = Path("planner_results")
    output.mkdir(exist_ok=True)
    for name, array in simulate(net).items():
        np.save(output / f"{name}.npy", array)
    print(f"Used {checkpoint.name}. Saved results in {output}.")

