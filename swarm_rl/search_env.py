"""
SwarmSearch: a fast 2D search-and-rescue world for training a drone swarm.

A hiker is lost somewhere on a grid. Like real search and rescue teams, we
don't know where, but we have a "probability map": the hiker is most likely
near their last known position (e.g. where their phone last pinged), and
less likely the farther away you go.

Each step, every drone moves one cell (or stays). A drone's camera sees the
3x3 square below it. Searching a cell removes its probability from the map.
The mission ends when a drone spots the hiker or time runs out.

How the AI is set up (decentralized, shared brain):
  * Every drone sees the map from its own point of view (the map is shifted
    so the drone is always in the center), plus where its teammates are.
  * All drones use the SAME neural network. Because nothing in the network
    is tied to "drone 2" or "a 3-drone team", the trained brain works for
    any number of drones.
  * Each drone is rewarded for the probability it personally searches, so
    overlapping a teammate is pointless and the swarm learns to spread out.
"""
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

# Moves: stay, north, south, east, west   (row, col) offsets
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, 1], [0, -1]])
FIND_BONUS = 1.0
STEP_COST = 0.01
COVER_SCALE = 10.0


class SearchWorld:
    """One search mission. Plain Python, no AI inside."""

    def __init__(self, size=20, num_drones=3, max_steps=120, view_radius=1,
                 rng=None):
        self.size, self.n = size, num_drones
        self.max_steps, self.r = max_steps, view_radius
        self.rng = rng if rng is not None else np.random.default_rng()
        self.win = 2 * size - 1          # egocentric window (sees whole map)

    # ---------- world generation ----------
    def _make_prob_map(self):
        """Hiker likely near a random last-known point, with some spread."""
        s = self.size
        cy, cx = self.rng.uniform(2, s - 3, size=2)
        sigma = self.rng.uniform(2.0, 4.5)
        yy, xx = np.mgrid[0:s, 0:s]
        p = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
        p += 0.02  # small chance they're anywhere
        return p / p.sum()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.prob = self._make_prob_map()
        flat = self.rng.choice(self.size ** 2, p=self.prob.ravel())
        self.target = np.array(divmod(flat, self.size))
        # Drones start side by side on the bottom edge (like the Gazebo line)
        c0 = self.size // 2 - self.n // 2
        self.pos = np.array([[self.size - 1, c0 + i] for i in range(self.n)])
        self.steps, self.found = 0, False
        self._search()

    # ---------- core mechanics ----------
    def _footprint(self, p):
        r0, r1 = max(p[0] - self.r, 0), min(p[0] + self.r + 1, self.size)
        c0, c1 = max(p[1] - self.r, 0), min(p[1] + self.r + 1, self.size)
        return r0, r1, c0, c1

    def _search(self):
        """Clear what every camera sees. Returns probability each drone found."""
        covered = np.zeros(self.n)
        for i, p in enumerate(self.pos):
            r0, r1, c0, c1 = self._footprint(p)
            covered[i] = self.prob[r0:r1, c0:c1].sum()
            self.prob[r0:r1, c0:c1] = 0.0
            if r0 <= self.target[0] < r1 and c0 <= self.target[1] < c1:
                self.found = True
        return covered

    def step(self, actions):
        """Move every drone. Returns per-drone rewards and whether it's over."""
        self.pos = np.clip(self.pos + MOVES[np.asarray(actions)], 0,
                           self.size - 1)
        self.steps += 1
        covered = self._search()
        rewards = COVER_SCALE * covered - STEP_COST
        if self.found:
            rewards += FIND_BONUS
        done = self.found or self.steps >= self.max_steps
        return rewards, done

    def searched_fraction(self):
        return 1.0 - self.prob.sum()

    # ---------- what each drone sees ----------
    def agent_obs(self, i):
        """3 layers, centered on drone i: probability left, teammates, map edge."""
        s, w = self.size, self.win
        pad = s - 1
        prob = np.zeros((s + 2 * pad, s + 2 * pad), np.float32)
        mates = np.zeros_like(prob)
        inside = np.zeros_like(prob)
        prob[pad:pad + s, pad:pad + s] = self.prob / (self.prob.max() + 1e-9)
        inside[pad:pad + s, pad:pad + s] = 1.0
        for j, p in enumerate(self.pos):
            if j != i:
                mates[pad + p[0], pad + p[1]] = 1.0
        r, c = self.pos[i]
        crop = np.s_[r:r + w, c:c + w]
        return np.stack([prob[crop], mates[crop], inside[crop]]).ravel()

    def all_obs(self):
        return np.stack([self.agent_obs(i) for i in range(self.n)])


def obs_space(world):
    return spaces.Box(0.0, 1.0, shape=(3 * world.win * world.win,),
                      dtype=np.float32)


def ai_actions(model, world):
    """Ask the shared brain what each drone should do."""
    actions, _ = model.predict(world.all_obs(), deterministic=True)
    return np.asarray(actions)


# ---------- training adapter ----------
class SwarmVecEnv(VecEnv):
    """Runs many worlds at once and presents every drone in every world as
    its own 'player' to Stable-Baselines3, so one network learns from all
    of them."""

    def __init__(self, num_worlds=8, seed=0, **world_kwargs):
        self.worlds = [SearchWorld(rng=np.random.default_rng(seed + k),
                                   **world_kwargs) for k in range(num_worlds)]
        self.n = self.worlds[0].n
        super().__init__(num_worlds * self.n, obs_space(self.worlds[0]),
                         spaces.Discrete(len(MOVES)))
        self._actions = None
        self.ep_returns = np.zeros(self.num_envs)
        self.ep_lens = np.zeros(self.num_envs, dtype=int)

    def reset(self):
        for w in self.worlds:
            w.reset()
        return np.concatenate([w.all_obs() for w in self.worlds])

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        obs, rews, dones, infos = [], [], [], []
        for k, w in enumerate(self.worlds):
            a = self._actions[k * self.n:(k + 1) * self.n]
            r, done = w.step(a)
            o = w.all_obs()
            sl = slice(k * self.n, (k + 1) * self.n)
            self.ep_returns[sl] += r
            self.ep_lens[sl] += 1
            for i in range(self.n):
                info = {}
                if done:
                    info["terminal_observation"] = o[i]
                    info["TimeLimit.truncated"] = not w.found
                    info["episode"] = {"r": float(self.ep_returns[k * self.n + i]),
                                       "l": int(self.ep_lens[k * self.n + i])}
                infos.append(info)
            if done:
                self.ep_returns[sl] = 0
                self.ep_lens[sl] = 0
                w.reset()
                o = w.all_obs()
            obs.append(o)
            rews.append(r)
            dones += [done] * self.n
        return (np.concatenate(obs), np.concatenate(rews).astype(np.float32),
                np.array(dones), infos)

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def _get_indices(self, indices):
        if indices is None:
            return range(self.num_envs)
        if isinstance(indices, int):
            return [indices]
        return indices


# ---------- the non-learning baseline ----------
class LawnmowerPolicy:
    """Classic search: split the area into vertical strips, one per drone,
    and sweep each strip back and forth. Ignores the probability map."""

    def __init__(self, world):
        self.world = world
        self.plans = None

    def reset(self):
        self.plans = None

    def _build_plans(self):
        s, n, r = self.world.size, self.world.n, self.world.r
        lane = 2 * r + 1
        strip = int(np.ceil(s / n))
        plans = []
        for i in range(n):
            c_start = i * strip
            c_end = min(c_start + strip, s) - 1          # last column of strip
            cols = list(range(min(c_start + r, s - 1), c_end + 1, lane))
            if cols and cols[-1] + r < c_end:            # don't leave a gap
                cols.append(max(c_end - r, 0))
            path, down = [], False
            for c in cols:
                rows = range(s - 1, -1, -1) if not down else range(s)
                path += [(row, c) for row in rows]
                down = not down
            plans.append(path)
        self.plans, self.idx = plans, [0] * n

    def act(self):
        if self.plans is None:
            self._build_plans()
        actions = []
        for i, p in enumerate(self.world.pos):
            plan = self.plans[i]
            while self.idx[i] < len(plan) and tuple(p) == plan[self.idx[i]]:
                self.idx[i] += 1
            goal = plan[min(self.idx[i], len(plan) - 1)]
            dr, dc = goal[0] - p[0], goal[1] - p[1]
            actions.append(1 if dr < 0 else 2 if dr > 0 else
                           3 if dc > 0 else 4 if dc < 0 else 0)
        return np.array(actions)


# ---------- shared scoring ----------
def run_missions(policy, episodes=500, start_seed=10_000, model=None,
                 num_drones=3):
    """Fly the same missions with a policy. Returns step found (inf = missed)."""
    world = SearchWorld(num_drones=num_drones)
    mower = LawnmowerPolicy(world)
    found_at = []
    for ep in range(episodes):
        world.reset(seed=start_seed + ep)
        mower.reset()
        done = False
        while not done:
            a = ai_actions(model, world) if policy == "ai" else mower.act()
            _, done = world.step(a)
        found_at.append(world.steps if world.found else np.inf)
    return np.array(found_at), world.max_steps
