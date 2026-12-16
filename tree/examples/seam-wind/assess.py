"""Apply the prespecified wind-fit decision to physical forecasts and PyTorch results."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def relative(a, b):
    if not math.isfinite(a) or not math.isfinite(b) or b == 0:
        raise ValueError(f"nonfinite or zero comparison: {a}, {b}")
    return abs(a - b) / abs(b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--fit1", required=True)
    parser.add_argument("--fit2", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    forward = args.run / "forward-work"
    reverse = args.run / "reverse-work" / "runs"
    fit = {1: read(reverse / args.fit1 / "result.json"), 2: read(reverse / args.fit2 / "result.json")}
    with np.load(forward / "input/objective.npz") as mask:
        index = np.ix_(mask["edge"], mask["level"])
    if (forward / "target.npz").is_file():
        with np.load(forward / "target.npz") as truth:
            target = truth["u_target"][index]
    else:
        target = np.load(forward / "input/verification-wind.npy", allow_pickle=False)

    def score(folder):
        if (folder / "endpoint.npz").is_file():
            with np.load(folder / "endpoint.npz") as output:
                wind = output["u"][index]
        else:
            wind = np.load(folder / "scored_wind.npy", allow_pickle=False).T
        if wind.shape != target.shape:
            raise ValueError(f"scored wind shape mismatch: {wind.shape}, {target.shape}")
        loss = 0.5 * np.mean((wind.astype(np.float64) - target)**2, dtype=np.float64)
        logged = read(folder / "objective.json")
        if not np.isclose(loss, logged["loss"], rtol=1e-13, atol=0):
            raise ValueError(f"recomputed endpoint objective differs for {folder}")
        return float(loss), wind, logged["weight"]

    values, ranks, samples = {}, {}, {}
    for count in (1, 2):
        grad = fit[count]["torch_gradient"]
        slopes, losses = {}, {}
        for key, width in (("020", .2), ("010", .1), ("005", .05)):
            sides = {}
            for prefix, sign in (("m", -1), ("p", 1)):
                tag = f"fd_r{count}_{prefix}{key}"
                loss, winds, weight = score(forward / "arms" / tag)
                assert math.isclose(weight, .2 + sign*width, abs_tol=1e-14)
                sides[prefix] = loss
                samples[count, prefix+key] = winds
            slopes[key] = (sides["p"] - sides["m"]) / (2*width)
            losses[key] = sides
        base_loss, winds, weight = score(forward / "arms" / Path(fit[count]["arm"]).name)
        assert math.isclose(weight, .2, rel_tol=1e-6)
        assert math.isclose(base_loss, fit[count]["loss"], rel_tol=1e-12)
        samples[count, "base"] = winds
        stability = relative(slopes["010"], slopes["005"])
        fd_error = relative(grad, slopes["005"])
        values[count] = grad
        ranks[count] = {"base_loss":base_loss, "torch_gradient":grad, "loss_by_bump":losses,
                        "centered_differences":slopes, "fd_stability_relative":stability,
                        "adjoint_vs_finest_relative":fd_error,
                        "stable_and_accurate":stability <= .01 and fd_error <= .01}
    gdiff = relative(values[2], values[1])
    after, _, new_weight = score(forward / "arms" / Path(fit[2]["updated_arm"]).name)
    expected = .2 - math.copysign(min(.05, abs(values[2])), values[2])
    assert math.isclose(new_weight, expected, abs_tol=2e-7)
    assert math.isclose(after, fit[2]["updated_loss"], rel_tol=1e-12)
    old = ranks[2]["base_loss"]
    passes = {"layout_relative_le_1e-4":gdiff <= 1e-4,
              "both_finite_differences_stable_and_within_1pct":all(x["stable_and_accurate"] for x in ranks.values()),
              "fresh_downhill_forecast_loss_decreased":after < old}
    facts = {"rank_results":ranks, "layout_relative":gdiff,
             "cross_layout_max_abs_scored_wind_mps":{tag:float(np.max(np.abs(v-samples[2,tag])))
                                                      for (r,tag),v in samples.items() if r == 1},
             "weight_after":new_weight, "loss_before":old,"loss_after":after,
             "mean_squared_loss_reduction_pct":100*(old-after)/old,
             "scored_edge_level_pairs":target.size, "gates":passes,
             "verdict":"KEEP" if all(passes.values()) else "EXPLORE"}
    args.out.write_text(json.dumps(facts, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
