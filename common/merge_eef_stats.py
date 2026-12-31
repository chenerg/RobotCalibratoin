"""Merge unified55 JSON statistics for both TCP poses and grippers only."""

import argparse
import json
from pathlib import Path

if __package__:
    from .merge_action_stats import CONTRACT, COUNTERS, ChannelStats, compute
else:
    from merge_action_stats import CONTRACT, COUNTERS, ChannelStats, compute


def project(values, fill=0):
    """Preserve the unified55 offsets expected by ActionProcessor."""
    if not isinstance(values, list) or len(values) != 55:
        raise ValueError("Expected a unified55 vector")
    return [fill] * 14 + values[14:30] + [fill] * 25


def selected_stats(stats):
    return dict(
        count=stats["count"],
        valid=project(stats["valid"], False),
        **{key: project(stats[key]) for key in ("valid_counts", "mean", "std", "min", "max", "q01", "q99")},
    )


def merge(inputs):
    accumulators = {"state": ChannelStats(), "action": ChannelStats()}
    roots = {}
    sources = []
    manifests = set()
    paths = []
    for path in map(Path, inputs):
        try:
            data = json.loads(path.read_text())
            meta = data["provenance"]
            if any(meta[k] != v for k, v in CONTRACT.items()):
                raise ValueError("Incompatible unified55 statistics")
            if meta["method"] not in ("exact", "root_quantile_envelope"):
                raise ValueError("Unsupported aggregation method")
            if not paths:
                geometry, index = meta["geometry"], meta["episode_window_index"]
                block = geometry["actions_per_block"]
                if type(block) is not int or block <= 0:
                    raise ValueError("Invalid block size")
            if geometry != meta["geometry"] or index != meta["episode_window_index"]:
                raise ValueError("Incompatible geometry or episode window index")
            for row in meta["roots"]:
                root = row["root"]
                if root in roots:
                    raise ValueError(f"Duplicate root: {root}")
                if any(type(row[k]) is not int or row[k] < 0 for k in COUNTERS):
                    raise ValueError("Invalid root counters")
                roots[root] = row
            if any(sum(row[k] for row in meta["roots"]) != meta[k] for k in COUNTERS):
                raise ValueError("Inconsistent root totals")
            if meta["method"] == "exact":
                compute.validate_sources(data)
            for name, acc in accumulators.items():
                count = meta["blocks"] * (block if name == "action" else 1)
                stats = selected_stats(data[name])
                if stats["count"] != [count]:
                    raise ValueError(f"Invalid {name} sample count")
                if any(stats["valid_counts"]) or any(stats["valid"]):
                    acc.update(stats, count)
                else:
                    # count tracks all samples; valid_counts weights each channel independently.
                    acc.count += count
            if sources is not None:
                if "sources" not in meta:
                    sources = None  # Some pretraining summaries omit mask groups.
                else:
                    for source in meta["sources"]:
                        sources.append(dict(source, state_mask=project(source["state_mask"], False),
                                            action_mask=project(source["action_mask"], False)))
            manifests.update(meta.get("manifests", []))
            paths.append(str(path))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    result = {name: acc.finish() for name, acc in accumulators.items()}
    if not any(any(part["valid"]) for part in result.values()):
        raise ValueError("No valid EEF or gripper samples")
    result["provenance"] = dict(
        **CONTRACT, geometry=geometry, episode_window_index=index,
        method="root_quantile_envelope", quantile_aggregation="min_q01_max_q99",
        gripper_bounds_policy="quantile", channels={"eef": [14, 28], "gripper": [28, 30]},
        inputs=paths, manifests=sorted(manifests), roots=list(roots.values()), discovered_roots=len(roots),
        **{k: sum(row[k] for row in roots.values()) for k in COUNTERS},
    )
    if sources is not None:
        result["provenance"]["sources"] = sources
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Per-root or merged action statistics JSON files")
    parser.add_argument("-o", "--output", type=Path, default=Path("merged_eef_stats.json"))
    args = parser.parse_args()
    try:
        if any(args.output.resolve() == p.resolve() or (args.output.exists() and args.output.samefile(p))
               for p in args.inputs):
            parser.error("Output must be separate from inputs")
        result = merge(args.inputs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        compute.save_json(args.output, result)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    meta = result["provenance"]
    print(f"{args.output}: {meta['discovered_roots']} roots, {meta['blocks']} blocks")


if __name__ == "__main__":
    main()
