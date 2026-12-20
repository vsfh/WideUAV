"""Deterministic single-positive sampled galleries; full galleries stay intact."""

from functools import lru_cache
import hashlib
import json
import random


FILTERED_POLICY = "exclude_included_v1"
LEGACY_POLICY = "legacy_random_v1"


def normalize_label(label):
    """Normalize a satellite target ID while preserving leading zeros."""
    return str(label).strip().split(".")[0]


def legacy_nested_candidates(gallery_size, gt_index, query_index, seed, sizes):
    """Generate nested random candidate sets matching the inclusion-aware protocol."""
    negatives = [index for index in range(gallery_size) if index != gt_index]
    rng = random.Random(seed + query_index)
    sampled_sizes = sorted(size for size in set(sizes) if size < gallery_size)
    result = {gallery_size: list(range(gallery_size))}
    if not sampled_sizes:
        return result
    first = rng.sample(negatives, sampled_sizes[0] - 1)
    used = set(first)
    remaining = [index for index in negatives if index not in used]
    extra = rng.sample(remaining, sampled_sizes[-1] - sampled_sizes[0])
    for size in sampled_sizes:
        result[size] = first + [gt_index] + extra[: size - sampled_sizes[0]]
    return result


class FilteredCandidateSampler:
    """Exclude alternate included positives, then refill uniformly without replacement.

    Relations are directed: a tile containing target A does not imply the
    inverse. Randomness depends on seed and (target, height, heading), so
    dataset ordering and the requested set of gallery sizes cannot alter the
    candidates sampled for a given query.
    """

    def __init__(self, gallery_labels, include_map):
        self.labels = tuple(normalize_label(x) for x in gallery_labels)
        self.lookup = {label: i for i, label in enumerate(self.labels)}
        if len(self.lookup) != len(self.labels):
            raise ValueError("Gallery IDs must be unique after label normalization.")
        self.include_map = {}
        for key, values in include_map.items():
            if isinstance(values, (str, bytes)) or not isinstance(
                values, (list, tuple, set, frozenset)
            ):
                raise ValueError(
                    f"include_map[{key!r}] must contain a list/set of tile IDs."
                )
            self.include_map.setdefault(normalize_label(key), set()).update(
                normalize_label(value) for value in values
            )
        self.canonical_indices = tuple(
            sorted(range(len(self.labels)), key=self.labels.__getitem__)
        )

    def validate(self, query_labels, sizes):
        sizes = list(sizes)
        if not sizes or any(
            isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(self.labels)
            for n in sizes
        ):
            raise ValueError(
                f"Candidate sizes must be integers between 1 and {len(self.labels)}."
            )
        sizes = sorted(set(sizes))
        labels = {normalize_label(x) for x in query_labels}
        unknown = labels - self.lookup.keys()
        if unknown:
            raise ValueError(
                f"Paired target IDs missing from gallery: {sorted(unknown)[:10]}"
            )
        sampled = [n for n in sizes if n < len(self.labels)]
        if not sampled:
            return
        missing = labels - self.include_map.keys()
        if missing:
            raise ValueError(
                f"Include map is missing {len(missing)} query target IDs, e.g. "
                f"{sorted(missing)[:10]}. Provide the complete inclusion map."
            )
        for label in labels:
            available = len(self.eligible_negatives(label))
            if available < sampled[-1] - 1:
                raise ValueError(
                    f"Target {label}: need {sampled[-1] - 1} distinct negatives, "
                    f"but only {available} remain after excluding alternate positives."
                )

    def excluded_indices(self, target):
        target = normalize_label(target)
        return frozenset(
            self.lookup[label]
            for label in self.include_map.get(target, ())
            if label != target and label in self.lookup
        )

    @lru_cache(maxsize=256)
    def eligible_negatives(self, target):
        target = normalize_label(target)
        excluded = self.excluded_indices(target) | {self.lookup[target]}
        return tuple(i for i in self.canonical_indices if i not in excluded)

    def candidates(self, target, height, angle, seed, sizes):
        sizes = list(sizes)
        if not sizes or any(
            isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(self.labels)
            for n in sizes
        ):
            raise ValueError(
                f"Candidate sizes must be integers between 1 and {len(self.labels)}."
            )
        target = normalize_label(target)
        gt = self.lookup[target]
        result = {}
        if len(self.labels) in sizes:
            result[len(self.labels)] = list(range(len(self.labels)))
        sampled_sizes = sorted({n for n in sizes if n < len(self.labels)})
        if not sampled_sizes:
            return result
        if target not in self.include_map:
            raise ValueError(f"Target {target} is missing from the inclusion map.")
        pool = list(self.eligible_negatives(target))
        count = sampled_sizes[-1] - 1
        if count > len(pool):
            raise ValueError(
                f"Target {target}: requested {count} negatives, only {len(pool)} available."
            )
        identity = json.dumps(
            [FILTERED_POLICY, int(seed), target, int(height), int(angle)],
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf8")
        rng = random.Random(int.from_bytes(hashlib.sha256(identity).digest(), "big"))
        for i in range(count):
            j = rng.randrange(i, len(pool))
            pool[i], pool[j] = pool[j], pool[i]
        for size in sampled_sizes:
            result[size] = sorted(pool[: size - 1] + [gt], key=self.labels.__getitem__)
        return result

    def audit(self, query_labels):
        labels = sorted({normalize_label(x) for x in query_labels})
        excluded = [len(self.excluded_indices(label)) for label in labels]
        return {
            "query_targets": len(labels),
            "gallery_tiles": len(self.labels),
            "include_entries": len(self.include_map),
            "targets_with_alternate_positives": sum(n > 0 for n in excluded),
            "excluded_negatives_min": min(excluded, default=0),
            "excluded_negatives_max": max(excluded, default=0),
            "excluded_negatives_mean": sum(excluded) / len(excluded) if excluded else 0,
            "eligible_negatives_min": min(
                (len(self.labels) - 1 - n for n in excluded), default=0
            ),
            "missing_query_targets": [
                label for label in labels if label not in self.include_map
            ],
        }
