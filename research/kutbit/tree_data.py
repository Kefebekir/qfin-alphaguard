"""The KUTBIT tree's feed: each row's inputs, and at each horizon the targets its specialists learn.

The tree (the architecture page of 30 November 2026) has a horizon KUTBIT for each minute ahead,
up to the close, each with six specialists, and a market expert for QQQ. At a row and a horizon
h they learn, in usual moves so that a minute and a whole afternoon are alike:
- the direction specialist: `up`, 1 where the hedged move to minute h is above zero;
- the rise and fall specialists (step 1 of the direction study, 2 December 2026): `rise`, 1 where
  the hedged move to minute h, in bps, is above the row's own round trip, and `fall`, 1 where it
  is below minus that round trip. Neither is 1 where the move does not pay its cost: it is flat;
- the return specialist: `z`, the hedged move over the usual move of the minutes held, clipped at
  ±5 (the skill test's target);
- the size specialist: `size`, |z|;
- the worst- and best-moment specialists: `worst` and `best`, the hedged position's lowest and
  highest value on the way (curve_data.curve_paths), over the same usual move, clipped at ±5;
- the range specialist: `z` again, at its 10% and 90% quantiles, so it needs no target of its own;
- the market expert: `market_move`, QQQ's move to minute h over QQQ's usual move for the minutes
  held (`unit`, the spread of its one-minute moves on the learning rows, times the root of the
  minutes held), clipped at ±5; `market_up` and `market_size` from it; and `market_worst`, QQQ's
  worst moment on the way in the same units. Its direction is for information only: KUTBIT never
  bets on QQQ.
- `awake`: 1 where the KUTBIT has a minute h before the close. Elsewhere it learns nothing.

Beside them ride, unlearned, for the screen and the layers above: `apart`, the hedged move
itself (CARRIED), so a forecast can be traded in bps; and each row's own round trip in bps
(net_harness.signal_costs).

`tree_targets` reckons the targets with curve_data's functions, in numpy. `TreeRows` holds the
rows on a device and gathers a batch's inputs and targets there with the same float64
arithmetic, so its targets equal tree_targets bit for bit. PyTorch's square root on the CPU
misses the last bit on about one value in a hundred, so there it is taken by numpy (`root`);
CUDA's is exact.
"""

import curve_data
import net_data
import net_harness
import numpy as np
import skill

MOST = curve_data.MOST  # the longest horizon, 389 minutes
CLIP = skill.CLIP_TARGET  # ±5 usual moves
NAMES = (
    "awake",
    "up",
    "rise",
    "fall",
    "z",
    "size",
    "worst",
    "best",
    "market_up",
    "market_move",
    "market_size",
    "market_worst",
)
# beside the targets, never learned: the hedged move, as a fraction
CARRIED = ("apart",)


def root(x):
    """The square root of a float64 tensor, correctly rounded on every device: on the CPU by
    numpy, since PyTorch's there misses the last bit on about one value in a hundred; on CUDA by
    PyTorch, whose is exact."""
    import torch

    if x.device.type == "cpu":
        return torch.from_numpy(np.sqrt(x.contiguous().numpy()))
    return torch.sqrt(x)


def market_unit(curve: dict, rows: np.ndarray) -> float:
    """The spread of QQQ's one-minute moves on `rows`: from each entry to the next close."""
    return float((curve["qc"][rows] / curve["qo"][rows] - 1).std())


def tree_targets(
    curve: dict, rows: np.ndarray, horizons, unit: float, cost: np.ndarray
) -> dict:
    """Every target of `rows` at each of `horizons`, and what is CARRIED beside them, [rows,
    horizons], as float64. `cost` holds each of the curve's rows' round trip in bps; it is
    read as TreeRows keeps it, in float32."""
    horizons = tuple(int(h) for h in horizons)
    if min(horizons) < 1:
        raise ValueError("a horizon is at least one minute")
    paths = curve_data.curve_paths(curve, rows, horizons)
    left = curve["left"][rows].astype(np.int64)
    paid = np.asarray(cost, dtype=np.float32)[rows].astype(np.float64)
    out = {name: np.empty((len(rows), len(horizons))) for name in NAMES + CARRIED}
    for col, h in enumerate(horizons):
        mine = curve_data.curve_targets(curve, rows, h)
        exit_row = rows + np.minimum(h - 1, left)
        market = curve["qc"][exit_row] / curve["qo"][rows] - 1
        usual = unit * np.sqrt(np.minimum(h, left + 1))
        move = np.clip(market / usual, -CLIP, CLIP)
        out["awake"][:, col] = ~mine["cut"]
        out["up"][:, col] = mine["apart"] > 0
        out["rise"][:, col] = mine["apart"] * 1e4 > paid
        out["fall"][:, col] = mine["apart"] * 1e4 < -paid
        out["apart"][:, col] = mine["apart"]
        out["z"][:, col] = mine["z"]
        out["size"][:, col] = np.abs(mine["z"])
        out["worst"][:, col] = np.clip(
            paths["hedged_worst"][:, col] / mine["scale"], -CLIP, CLIP
        )
        out["best"][:, col] = np.clip(
            paths["hedged_best"][:, col] / mine["scale"], -CLIP, CLIP
        )
        out["market_up"][:, col] = market > 0
        out["market_move"][:, col] = move
        out["market_size"][:, col] = np.abs(move)
        out["market_worst"][:, col] = np.clip(
            paths["market_worst"][:, col] / usual, -CLIP, CLIP
        )
    return out


def load(data, source: str, years) -> tuple[dict, dict, np.ndarray]:
    """The network's rows of `years`, their curve and each row's round trip in bps."""
    net = net_data.load(data, source, years)
    curve = curve_data.load(data, source, years)
    if len(curve["o"]) != len(net["day"]):
        raise ValueError(
            f"{len(curve['o'])} rows of the curve against the network's {len(net['day'])}"
        )
    return net, curve, net_harness.signal_costs(data, net)


class TreeRows:
    """Rows on a device for the tree. `batch(index, horizons)` gives, for a tensor of row
    positions, their 971 inputs standardised by `mean` and `scale`, their targets and what is
    CARRIED at each of `horizons` (float32, `awake` boolean) and their round trips in bps."""

    def __init__(self, net, curve, mean, scale, cost, unit: float, device):
        import torch

        self.inputs = net_harness.Rows(net, mean, scale, device)
        self.count = self.inputs.count
        self.device = device
        self.unit = float(unit)
        self.prices = {
            k: torch.from_numpy(np.ascontiguousarray(curve[k], dtype=np.float64)).to(
                device
            )
            for k in curve_data.FIELDS
            if k != "left"
        }
        self.left = torch.from_numpy(curve["left"].astype(np.int64)).to(device)
        self.cost = torch.from_numpy(np.asarray(cost, dtype=np.float32)).to(device)

    def targets(self, index, horizons) -> dict:
        """The targets of `index` at each of `horizons`, and what is CARRIED, [rows,
        horizons], in float64, reckoned as tree_targets reckons them."""
        import torch

        h = torch.as_tensor(tuple(int(v) for v in horizons), device=self.device)
        if int(h.min()) < 1:
            raise ValueError("a horizon is at least one minute")
        p, left = self.prices, self.left[index]
        o, qo = p["o"][index][:, None], p["qo"][index][:, None]
        beta = p["beta"][index][:, None]
        last = torch.minimum(
            h[None, :] - 1, left[:, None]
        )  # the exit, minutes after entry
        exit_row = index[:, None] + last
        apart = (p["c"][exit_row] / o - 1) - beta * (p["qc"][exit_row] / qo - 1)
        scale = root(p["b"][exit_row] - p["a"][index][:, None])
        z = torch.clamp(apart / scale, -CLIP, CLIP)
        market = p["qc"][exit_row] / qo - 1
        usual = self.unit * root((last + 1).to(torch.float64))
        move = torch.clamp(market / usual, -CLIP, CLIP)
        # the way to each exit: every minute up to the longest horizon, then each one's extreme
        minutes = torch.arange(int(h.max()), device=self.device)
        inside = minutes[None, :] <= left[:, None]
        at = torch.clamp(index[:, None] + minutes[None, :], max=self.count - 1)
        hedged = (p["c"][at] / o - 1) - beta * (p["qc"][at] / qo - 1)
        up_to = (h - 1)[None, :].expand(len(index), -1)
        inf = torch.tensor(float("inf"), dtype=torch.float64, device=self.device)

        def extreme(values, past, running):
            return running(torch.where(inside, values, past), dim=1).values.gather(
                1, up_to
            )

        worst = extreme(hedged, inf, torch.cummin)
        best = extreme(hedged, -inf, torch.cummax)
        market_worst = extreme(p["qlo"][at], inf, torch.cummin) / qo - 1
        awake = (h[None, :] - 1) <= left[:, None]
        paid = self.cost[index].double()[:, None]
        return {
            "awake": awake.to(torch.float64),
            "up": (apart > 0).to(torch.float64),
            "rise": (apart * 1e4 > paid).to(torch.float64),
            "fall": (apart * 1e4 < -paid).to(torch.float64),
            "z": z,
            "size": z.abs(),
            "worst": torch.clamp(worst / scale, -CLIP, CLIP),
            "best": torch.clamp(best / scale, -CLIP, CLIP),
            "market_up": (market > 0).to(torch.float64),
            "market_move": move,
            "market_size": move.abs(),
            "market_worst": torch.clamp(market_worst / usual, -CLIP, CLIP),
            "apart": apart,
        }

    def batch(self, index, horizons):
        """The inputs of `index` [rows, 971], their targets at `horizons` and their costs."""
        import torch

        x, _ = self.inputs.batch(index)
        found = self.targets(index, horizons)
        out = {k: v.to(torch.float32) for k, v in found.items() if k != "awake"}
        out["awake"] = found["awake"] > 0
        return x, out, self.cost[index]
