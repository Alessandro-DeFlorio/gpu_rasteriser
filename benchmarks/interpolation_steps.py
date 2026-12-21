"""Run the Phase 2D disk and full adult template pilots on detached CUDA tensors.

From the checkout: python benchmarks/interpolation_steps.py [disk|adult|audit|sample]
The atlas is optional. No measurements or tensors are written to disk.
"""

import argparse
import resource
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

import tetvox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/python"))
sys.path.insert(0, str(ROOT / "tests"))
import _common  # noqa: E402
import interpolation_reference as ref  # noqa: E402
from _costs import SamsegDataTerm, SquaredError  # noqa: E402
from _cuda_costs import samseg, squared_error  # noqa: E402

ATLAS = ROOT / "atlases/adult_template/atlas_adult.npz"
# Match the float64 example and the Phase 2D optimisation pilot.
CELLS, SIDE, JITTER, SEED = 8, 8, 1.0, 0
SHAPE = (CELLS * SIDE,) * 2
SHIFT = (-5.0, 9.0)
RADIUS, WIDTH = 15.0, 2.5
STEPS, RATE, SPRING = 100, 0.1, 0.5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8  # Phase 2D Adam parameters.
SCALE = 2**tetvox.DEFAULT_SNAP_BITS
REPEATS, ATLAS_RATE = 10, 1e-5  # Phase 2D, after one untimed update.
LAUNCHES = 20  # ADR 0017 concurrency spread on unchanged inputs.
SAMPLE_SIZE, SAMPLE_SEED = 8192, 20261215  # Same draw as the atlas regression tests.
MIB = 2**20
Real = npt.NDArray[np.float64]


def array(tensor: Tensor) -> npt.NDArray[Any]:
    """Describe a DLPack tensor to the NumPy-typed wrappers (ADR 0009), without copying."""
    return cast(npt.NDArray[Any], tensor)


def validate(setup: tetvox.SimplexSetup[Any], shape: tuple[int, ...], claims: Tensor) -> None:
    """Check unique ownership after the caller has ruled out skipped simplices."""
    tetvox.count_claims(setup, shape, out=array(claims))
    if claims.max().item() > 1:
        raise ValueError("trial has multiple claims")


def disk(points: Real, centre: Real) -> Real:
    """Two-class probabilities (..., 2)."""
    distance = np.linalg.norm(points - centre, axis=-1)
    foreground = 1 / (1 + np.exp((distance - RADIUS) / WIDTH))
    return np.stack((foreground, 1 - foreground), axis=-1)


def register(likelihood: bool, adam: bool, spring: float) -> None:
    """Fit the disk by moving only the interior vertices (N, 2)."""
    points, cells = _common.kuhn_grid(CELLS, 2, scale=SIDE, jitter=JITTER, seed=SEED)
    pixels = np.moveaxis(np.indices(SHAPE, dtype=np.float64), 0, -1)
    centre = np.asarray(SHAPE) / 2
    edges = np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
    a, b = torch.as_tensor(np.unique(np.sort(edges, axis=1), axis=0), device="cuda").T
    origin = torch.as_tensor(points, device="cuda")
    s = torch.as_tensor(cells, device="cuda")
    fixed = torch.as_tensor(np.any((points == 0) | (points == SHAPE), axis=1), device="cuda")
    values = torch.as_tensor(disk(points, centre), device="cuda")
    target = torch.as_tensor(disk(pixels, centre + SHIFT), device="cuda")
    p = origin.clone()
    setup = tetvox.setup_simplices(array(p), array(s))
    if tetvox.count_skipped(setup) != (0, 0):
        raise ValueError("invalid initial disk")
    claims = torch.empty(SHAPE, device="cuda", dtype=torch.int32)
    validate(setup, SHAPE, claims)
    ids, bary = tetvox.rasterize(setup, SHAPE)
    field = torch.empty_like(target)
    upstream = torch.empty_like(field)
    gb = torch.empty_like(torch.as_tensor(bary))
    moments = torch.empty_like(torch.as_tensor(setup.normals), dtype=p.dtype)
    grad = torch.empty_like(p)
    first, second = torch.zeros_like(p), torch.zeros_like(p)
    rejected = stationary = flips = 0
    losses, totals, times = [], [], []
    cost = samseg if likelihood else squared_error
    for step in range(STEPS + 1):
        start = perf_counter_ns()
        assert (ids >= 0).all()
        tetvox.interpolate(ids, bary, array(s), array(values), out=array(field))
        loss = cost(field, target, torch.as_tensor(ids) >= 0, -1, upstream)
        assert loss is not None
        losses.append(loss.item())
        if spring:
            displacement = p - origin
            delta = displacement[a] - displacement[b]
            totals.append(losses[-1] + 0.5 * spring * delta.square().sum().item())
        else:
            totals.append(losses[-1])
        if step == STEPS:
            break
        tetvox.interpolate_vjp_bary(ids, array(s), array(values), array(upstream), out=array(gb))
        tetvox.simplex_moments(setup, ids, bary, array(gb), out=array(moments))
        tetvox.vertex_grad(setup, array(s), array(moments), num_vertices=len(p), out=array(grad))
        if spring:
            grad.index_add_(0, a, spring * delta)
            grad.index_add_(0, b, -spring * delta)
        grad.masked_fill_(fixed[:, None], 0)
        if adam:
            first = BETA1 * first + (1 - BETA1) * grad
            second = BETA2 * second + (1 - BETA2) * grad.square()
            direction = first / (1 - BETA1 ** (step + 1))
            direction /= (second / (1 - BETA2 ** (step + 1))).sqrt() + EPS
        else:
            direction = grad
        update = RATE * direction
        # Retry the same direction. Do not advance Adam when halving a trial.
        while True:
            trial = p - update
            tetvox.setup_simplices(array(trial), array(s), out=setup)
            if tetvox.count_skipped(setup) == (0, 0):
                break
            rejected += 1
            update *= 0.5
        validate(setup, SHAPE, claims)
        stationary += torch.equal((SCALE * p).round(), (SCALE * trial).round())
        p = trial
        previous = torch.as_tensor(ids).clone()
        tetvox.rasterize(setup, SHAPE, out=(ids, bary))
        flips += int((ids != previous).sum().item())
        times.append((perf_counter_ns() - start) / 1e6)
    assert torch.equal(p[fixed], origin[fixed])
    assert np.isfinite(totals).all() and losses[-1] < losses[0]
    print(
        f"{cost.__name__} {'Adam' if adam else 'GD'} spring={spring:g}",
        f"data 0/25/100={losses[0]:.6f}/{losses[25]:.6f}/{losses[-1]:.6f}",
        f"total={totals[-1]:.6f} {rejected=} {stationary=} {flips=}",
        f"increases={np.count_nonzero(np.diff(totals) > 0)} mean={np.mean(times):.3f} ms",
    )


class Timer:
    """Consecutive event intervals and host call times with one final wait."""

    def __init__(self) -> None:
        self.events: dict[str, torch.cuda.Event] = {}
        self.samples: dict[str, list[tuple[float, float]]] = defaultdict(list)

    def start(self) -> None:
        self.begin = self.last = perf_counter_ns()
        self.mark("start")

    def mark(self, name: str) -> None:
        now = perf_counter_ns()
        if name not in self.events:
            self.events[name] = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        self.events[name].record()
        if name != "start":
            self.host[name] = (now - self.last) / 1e6
        else:
            self.host: dict[str, float] = {}
        self.last = perf_counter_ns()

    def finish(self, timed: bool) -> None:
        torch.cuda.current_stream().synchronize()
        end = perf_counter_ns()
        if timed:
            first = previous = self.events["start"]
            for name, elapsed in self.host.items():
                current = self.events[name]
                self.samples[name].append((elapsed, previous.elapsed_time(current)))
                previous = current
            self.samples["final wait"].append(((end - self.last) / 1e6, 0))
            self.samples["whole step"].append(
                ((end - self.begin) / 1e6, first.elapsed_time(previous))
            )

    def report(self) -> None:
        print("                       host median / p95   event median / p95 (ms)")
        for name, samples in self.samples.items():
            (h, e), (hp, ep) = np.percentile(samples, (50, 95), axis=0)
            print(f"{name:20s} {h:8.3f} / {hp:7.3f} {e:8.3f} / {ep:7.3f}")


class Atlas:
    """Reusable channels-last float32 storage for a single derivative branch."""

    def __init__(self, moving: bool) -> None:
        mesh = tetvox.load_atlas_npz(ATLAS, dtype=np.float32).mesh
        self.shape = _common.template_shape(mesh.positions)
        self.moving = moving
        self.p = torch.as_tensor(mesh.positions, device="cuda")
        self.v = torch.as_tensor(mesh.values, device="cuda")
        self.s = torch.as_tensor(mesh.simplices, device="cuda")
        top = np.asarray(self.shape) - 1
        fixed = np.any((mesh.positions == 0) | (mesh.positions == top), axis=1)
        self.fixed = torch.as_tensor(fixed, device="cuda")
        self.setup = tetvox.setup_simplices(array(self.p), array(self.s))
        self.claims = torch.empty(self.shape, device="cuda", dtype=torch.int32)
        self.check()
        validate(self.setup, self.shape, self.claims)
        self.ids, self.bary = tetvox.rasterize(self.setup, self.shape)
        self.target = 1 / self.v.shape[1]
        self.field = torch.empty((*self.shape, self.v.shape[1]), device="cuda", dtype=self.v.dtype)
        self.u = torch.empty_like(self.field)
        self.grad = torch.empty_like(self.p if moving else self.v)
        if moving:
            self.gb = torch.empty_like(torch.as_tensor(self.bary))
            self.moments = torch.empty_like(torch.as_tensor(self.setup.normals), dtype=self.p.dtype)
        self.timer = Timer()

    def check(self) -> None:
        skipped = tetvox.count_skipped(self.setup)
        if skipped != (0, 0):
            raise ValueError(f"invalid trial {skipped}")

    def evaluate(self) -> Tensor:
        mark = self.timer.mark
        if self.moving:
            tetvox.setup_simplices(array(self.p), array(self.s), out=self.setup)
            mark("setup")
            self.check()
            mark("skips")
            validate(self.setup, self.shape, self.claims)
            mark("claims + max")
            tetvox.rasterize(self.setup, self.shape, out=(self.ids, self.bary))
            mark("rasterize")
        tetvox.interpolate(self.ids, self.bary, array(self.s), array(self.v), out=array(self.field))
        mark("field")
        loss = squared_error(self.field, self.target, torch.as_tensor(self.ids) >= 0, -1, self.u)
        mark("cost + upstream")
        if self.moving:
            tetvox.interpolate_vjp_bary(
                self.ids, array(self.s), array(self.v), array(self.u), out=array(self.gb)
            )
            mark("vjp_bary")
            tetvox.simplex_moments(
                self.setup, self.ids, self.bary, array(self.gb), out=array(self.moments)
            )
            mark("simplex_moments")
            tetvox.vertex_grad(
                self.setup,
                array(self.s),
                array(self.moments),
                num_vertices=len(self.p),
                out=array(self.grad),
            )
            mark("vertex_grad")
        else:
            tetvox.interpolate_vjp_values(
                self.ids,
                self.bary,
                array(self.s),
                array(self.u),
                num_vertices=len(self.p),
                out=array(self.grad),
            )
            mark("vjp_values")
        return loss

    def fit(self) -> None:
        print(
            "moving" if self.moving else "fixed", self.shape, "owned", (self.ids >= 0).sum().item()
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        losses = []
        for i in range(REPEATS + 1):
            self.timer.start()
            loss = self.evaluate()
            if self.moving:
                self.grad.masked_fill_(self.fixed[:, None], 0)
            self.grad.mul_(ATLAS_RATE)
            (self.p if self.moving else self.v).sub_(self.grad)
            self.timer.mark("GD update")
            self.timer.finish(i > 0)
            losses.append(loss.item())
        peak = torch.cuda.max_memory_allocated()
        if self.moving:
            tetvox.setup_simplices(array(self.p), array(self.s), out=self.setup)
            self.check()
            validate(self.setup, self.shape, self.claims)
        assert np.isfinite(losses).all() and losses[-1] < losses[0]
        self.timer.report()
        print(
            f"loss warmup/last={losses[0]:.8f}/{losses[-1]:.8f}",
            f"torch allocated/peak={allocated / MIB:.2f}/{peak / MIB:.2f} MiB",
            f"process peak RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.2f} MiB",
        )

    def audit(self) -> None:
        """Hold inputs fixed across launches, then compare complete gradients with CPU."""
        print("moving" if self.moving else "fixed", "audit", LAUNCHES)
        for i in range(LAUNCHES):
            self.timer.start()
            loss = self.evaluate()
            self.timer.finish(False)
            if i == 0:
                low, high = self.grad.clone(), self.grad.clone()
            else:
                torch.minimum(low, self.grad, out=low)
                torch.maximum(high, self.grad, out=high)
        print("max spread", (high.double() - low).max().item())
        if self.moving:
            print(
                "updates 10/11",
                12 * self.gb.any(dim=-1).sum().item(),
                3 * self.moments.any(dim=-1).sum().item(),
            )
        else:
            print("updates 8", 4 * torch.count_nonzero(self.u).item())
        p, s, v = (a.cpu().numpy() for a in (self.p, self.s, self.v))
        setup = tetvox.setup_simplices(p, s)
        ids, bary = tetvox.rasterize(setup, self.shape)
        np.testing.assert_array_equal(ids, torch.as_tensor(self.ids).cpu().numpy())
        np.testing.assert_array_equal(bary, torch.as_tensor(self.bary).cpu().numpy())
        u = tetvox.interpolate(ids, bary, s, v)
        u -= self.target
        u[ids < 0] = 0
        residual = u.reshape(-1, v.shape[1])
        cpu_loss = 0.5 * np.einsum("ij,ij->", residual, residual, dtype=np.float64)
        print(
            f"cost CUDA/CPU={loss.item():.12g}/{cpu_loss:.12g}, delta={loss.item() - cpu_loss:.4e}"
        )
        if self.moving:
            gb = tetvox.interpolate_vjp_bary(ids, s, v, u)
            moments = tetvox.simplex_moments(setup, ids, bary, gb)
            expected = tetvox.vertex_grad(setup, s, moments, num_vertices=len(p))
            error("gb", self.gb, gb)
            error("moments", self.moments, moments)
        else:
            expected = tetvox.interpolate_vjp_values(ids, bary, s, u, num_vertices=len(p))
        error("gradient", self.grad, expected)


def error(label: str, actual: Tensor, expected: npt.NDArray[Any]) -> None:
    wide = expected.astype(np.float64)
    diff = actual.cpu().numpy() - wide
    assert np.isfinite(diff).all()
    relative = np.linalg.norm(diff) / np.linalg.norm(wide)
    print(f"{label} max={np.max(np.abs(diff)):.4e} rel_l2={relative:.4e}")


def sample(dtype: type[np.floating]) -> None:
    """Compare both complete gradients on a bounded, unordered adult template sample."""
    mesh = tetvox.load_atlas_npz(ATLAS, dtype=dtype).mesh
    p, s, v = mesh.positions, mesh.simplices, mesh.values
    setup = tetvox.setup_simplices(p, s)
    if tetvox.count_skipped(setup) != (0, 0):
        raise ValueError("invalid atlas")
    ids, bary = tetvox.rasterize(setup, tuple(int(x) for x in p.max(axis=0)))
    rng = np.random.default_rng(SAMPLE_SEED)
    take = rng.choice(ids.size, SAMPLE_SIZE, replace=False)
    ids, bary = ids.ravel()[take], bary.reshape(-1, 3)[take]
    data = rng.uniform(0.25, 1.25, (SAMPLE_SIZE, v.shape[1])).astype(dtype)
    mask = (ids >= 0) & (rng.random(ids.shape) > 0.2)
    # Keep stored weights, including pi_0 reconstruction, in their original dtype.
    # The independent reference widens the field, cost and all subsequent arithmetic.
    wide = v.astype(np.float64)
    field = ref.interpolate(wide, s, ids, bary)
    gid, pi, cells, values = (array(torch.as_tensor(x, device="cuda")) for x in (ids, bary, s, v))
    record = tetvox.setup_simplices(array(torch.as_tensor(p, device="cuda")), cells)
    if tetvox.count_skipped(record) != (0, 0):
        raise ValueError("invalid CUDA setup")
    active = torch.as_tensor(mask, device="cuda")
    for axis in (-1, 0):
        obs = torch.as_tensor(np.moveaxis(data, -1, axis), device="cuda").contiguous()
        f = torch.as_tensor(tetvox.interpolate(gid, pi, cells, values, channel_axis=axis))
        for cost, fn in ((SquaredError, squared_error), (SamsegDataTerm, samseg)):
            expected, u = cost(data.astype(np.float64)).value_and_grad(field, mask)
            assert u is not None
            df = ref.interpolate_vjp_values(ids, bary, s, u, len(p))
            gb = ref.interpolate_vjp_bary(ids, s, wide, u)
            dv = ref.vertex_grad(setup, s, ref.simplex_moments(setup, ids, bary, gb), len(p))
            grad = torch.empty_like(f)
            loss = fn(f, obs, active, axis, grad)
            assert loss is not None
            print(dtype.__name__, axis, fn.__name__, f"cost delta={loss.item() - expected:.4e}")
            gv = tetvox.interpolate_vjp_values(
                gid, pi, cells, array(grad), num_vertices=len(p), channel_axis=axis
            )
            g = tetvox.interpolate_vjp_bary(gid, cells, values, array(grad), channel_axis=axis)
            moments = tetvox.simplex_moments(record, gid, pi, g)
            gp = tetvox.vertex_grad(record, cells, moments, num_vertices=len(p))
            error("values", torch.as_tensor(gv), df)
            error("positions", torch.as_tensor(gp), dv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=["disk", "adult", "audit", "sample", "all"], default="all", nargs="?"
    )
    case = parser.parse_args().case
    print(torch.cuda.get_device_name())
    if case in ("all", "disk"):
        for spring in (0.0, SPRING):
            for likelihood in (False, True):
                for adam in (False, True):
                    register(likelihood, adam, spring)
    if case == "disk":
        return
    if not ATLAS.exists():
        print("skipped: adult atlas missing")
        return
    for moving in (False, True):
        if case in ("all", "adult"):
            Atlas(moving).fit()
        if case in ("all", "audit"):
            Atlas(moving).audit()
    if case in ("all", "sample"):
        for dtype in (np.float32, np.float64):
            sample(dtype)


if __name__ == "__main__":
    main()
