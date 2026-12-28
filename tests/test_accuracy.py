"""The simulator against recordings of the real game, see docs/accuracy.md."""
import os

import numpy as np
import pytest
import torch

from eclipse_rl import Sim

EVERY = 10          # ticks between the recorded positions


def play_back(meshes):
    """Starts every recording from its first tick and only feeds in the controls from there on.

    Returns the names, how many of the recorded positions the simulator is known to reach, and the distances to them."""
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "real_game.npz"))
    ends = np.cumsum(d["ticks"].astype(int))
    rows = np.cumsum(d["ticks"].astype(int) // EVERY + 1)
    distance = [None] * len(ends)
    for body in np.unique(d["body"]):
        which = np.nonzero(d["body"] == body)[0]
        n, ticks = len(which), int(d["ticks"][which].max())
        start = torch.ones(n, 87)
        start[:, :53] = torch.from_numpy(d["start"][which])
        controls = torch.zeros(ticks, n, 16)
        for k, i in enumerate(which):
            controls[:d["ticks"][i], k] = torch.from_numpy(d["controls"][ends[i] - d["ticks"][i]:ends[i]])
        controls = controls.view(ticks, n, 2, 8).cuda()
        sim = Sim(meshes, n, 2, tick_skip=1)
        sim.set_body(int(body))
        sim.set_state(start.cuda())
        columns = [0, 1, 2, 9, 10, 11, 31, 32, 33]                    # positions of the ball and both cars
        seen = [start[:, columns].cuda()]
        for t in range(ticks):
            sim.step(controls[t])
            if (t + 1) % EVERY == 0:
                sim.export()
                seen.append(sim.state[:, columns].clone())
        sim.close()
        seen = torch.stack(seen).cpu().numpy()
        for k, i in enumerate(which):
            m = d["ticks"][i] // EVERY + 1
            off = seen[:m, k] - d["positions"][rows[i] - m:rows[i]]
            distance[i] = np.linalg.norm(off.reshape(m, 3, 3), axis=2).max(1)
    return d["name"], d["agrees"], distance


def test_follows_the_real_game(meshes):
    names, agrees, distance = play_back(meshes)
    # `agrees` positions were less than 2 uu off when the recording was added. The last tenth is left out, because
    # rounding on another GPU can move the moment at which a match drifts away.
    worse = [f"{n}: {x[:int(0.9 * a)].max():.1f} uu" for n, a, x in zip(names, agrees, distance)
             if a >= 2 and x[:int(0.9 * a)].max() > 3.0]
    assert len(worse) <= len(names) // 50, worse
    second = [x[min(120 // EVERY, len(x) - 1)] for x in distance]
    assert np.median(second) < 0.4 and np.quantile(second, 0.75) < 1.5


def test_demolitions_as_in_the_real_game(meshes):
    """Cars crashing at about supersonic speed: who is demolished, when, and when the car is back."""
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "real_demos.npz"))
    n, ticks = len(d["name"]), int(d["ticks"].max())
    start, controls = torch.ones(n, 87), torch.zeros(ticks, n, 16)
    start[:, :53] = torch.from_numpy(d["start"])
    for i, part in enumerate(np.split(d["controls"], np.cumsum(d["ticks"].astype(int))[:-1])):
        controls[:len(part), i] = torch.from_numpy(part)
    controls = controls.view(ticks, n, 2, 8).cuda()
    sim = Sim(meshes, n, 2, tick_skip=1)
    sim.set_state(start.cuda())
    demoed = [torch.zeros(n, 2, device="cuda")]
    for t in range(ticks):
        sim.step(controls[t])
        sim.export()
        demoed.append(sim.view().is_demoed.clone())
    sim.close()
    demoed = torch.stack(demoed).cpu().numpy() > 0.5                     # [ticks + 1, n, 2]
    wrong = []
    for i in range(n):
        now = demoed[:d["ticks"][i] + 1, i]
        for car in range(2):
            changes = np.nonzero(np.diff(now[:, car].astype(int)))[0] + 1
            want = [t for t in (d["gone"][i, car], d["back"][i, car]) if t >= 0]
            if len(changes) != len(want) or any(abs(a - b) > 2 for a, b in zip(changes, want)):     # recorded every 2 ticks
                wrong.append(str(d["name"][i]))
    # Three grazing hits only bump in the game
    assert set(wrong) <= {"both11", "dir10", "dir43"}, wrong


def test_supersonic_ends_a_second_after_the_drop(meshes):
    """The second begins when a car falls below 2200, however long it was faster than that before."""
    s = torch.ones(3, 87)
    s[:, :53] = 0
    s[:, 2] = 93.15
    s[:, 0] = 3000
    for car in (0, 1):
        k = 9 + 22 * car
        s[:, k:k + 3] = torch.tensor([-2000.0 + 4000 * car, -4500.0, 17.01])
        s[:, k + 9 + 1] = s[:, k + 14] = 1                               # facing along y, upright
        s[:, k + 16] = s[:, k + 17] = 1
        s[:, k + 19] = car
        s[:, k + 21] = 1
    s[:, 9 + 4], s[:, 31 + 4] = 2150.0, 2090.0                           # full throttle holds a speed above 1410
    sim = Sim(meshes, 3, 2, tick_skip=1)
    sim.set_state(s.cuda())
    drive = torch.zeros(3, 2, 8, device="cuda")
    drive[..., 0] = 1
    seen = []
    for _ in range(130):
        sim.step(drive)
        sim.export()
        seen.append(sim.view().supersonic[0].clone())
    sim.close()
    seen = torch.stack(seen).cpu()
    assert abs(int(seen[:, 0].sum()) - 120) <= 1 and seen[0, 0] == 1 and seen[-1, 0] == 0
    assert seen[:, 1].sum() == 0
