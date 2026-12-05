import difflib
import json
import math
import re
import threading
import weakref
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .artist_library_updates import (
    _prepare_comfy_baseline, commit_additions, commit_main_file, library_write_lock, recover_main_update,
)


FORMAT_NAME = "sdxl_clip_artist_conditioning"
FORMAT_VERSION = 1
EMBEDDING_DIM = 2048
DEFAULT_LOOKUP_CACHE_MAX_ENTRIES = 128
DEFAULT_LOOKUP_CACHE_MAX_BYTES = 16 * 1024 * 1024
_CACHE_MISS = object()
_LIVE_LIBRARIES = weakref.WeakSet()


def _all_finite_rows(tensor, rows_per_chunk=4096):
    return all(bool(torch.isfinite(tensor[start : start + rows_per_chunk]).all()) for start in range(0, tensor.shape[0], rows_per_chunk))


def normalize_artist_name(name):
    return re.sub(r"\s+", " ", str(name).strip()).lower()


def manifest_path_for_library(path):
    checkpoint = Path(path)
    return checkpoint.with_suffix(".json") if checkpoint.suffix.lower() == ".safetensors" else checkpoint.with_name(checkpoint.name + ".json")


def _validate_layout(embedding_shape, embedding_dtype, offsets, lengths_l, lengths_g, artist_count):
    if len(embedding_shape) != 2 or embedding_shape[1] != EMBEDDING_DIM:
        raise ValueError(f"embeddings must have shape [tokens, {EMBEDDING_DIM}], got {tuple(embedding_shape)}.")
    if not embedding_dtype.is_floating_point:
        raise ValueError("embeddings must use a floating-point dtype.")
    if offsets.ndim != 1 or offsets.numel() != artist_count + 1:
        raise ValueError("offsets must contain exactly one more value than the number of artists.")
    if offsets[0].item() != 0 or offsets[-1].item() != embedding_shape[0]:
        raise ValueError("offsets must begin at zero and end at the number of embedding rows.")
    if bool((offsets[1:] <= offsets[:-1]).any()):
        raise ValueError("Artist-conditioning offsets must be strictly increasing.")
    if lengths_l.shape != (artist_count,) or lengths_g.shape != (artist_count,):
        raise ValueError("CLIP-L/G length tensors must contain one value per artist.")
    if bool(((lengths_l < 0) | (lengths_l > 75) | (lengths_g < 0) | (lengths_g > 75)).any()):
        raise ValueError("CLIP-L/G content lengths must be between 0 and 75.")
    if not torch.equal(offsets[1:] - offsets[:-1], torch.maximum(lengths_l, lengths_g)):
        raise ValueError("Stored ranges do not match the union of CLIP-L and CLIP-G content lengths.")


def _validate_tensors(tensors, artist_count):
    required = {"embeddings", "offsets", "clip_l_lengths", "clip_g_lengths"}
    missing = sorted(required - tensors.keys())
    if missing:
        raise ValueError(f"Artist-conditioning tensor file is missing: {', '.join(missing)}.")
    embeddings = tensors["embeddings"]
    offsets = tensors["offsets"].to(dtype=torch.int64)
    lengths_l = tensors["clip_l_lengths"].to(dtype=torch.int64)
    lengths_g = tensors["clip_g_lengths"].to(dtype=torch.int64)
    _validate_layout(embeddings.shape, embeddings.dtype, offsets, lengths_l, lengths_g, artist_count)
    if not _all_finite_rows(embeddings):
        raise ValueError("embeddings must contain only finite values.")


def _materialize_cpu_tensor(source, dtype=None):
    target_dtype = source.dtype if dtype is None else dtype
    output = torch.empty(tuple(source.shape), dtype=target_dtype, device="cpu")
    output.copy_(source)
    return output


class SDXLArtistConditioningLibrary:
    """Artist index with full-map or on-demand embedding storage and a bounded cache."""

    def __init__(
        self,
        checkpoint_path,
        lookup_cache_max_entries=DEFAULT_LOOKUP_CACHE_MAX_ENTRIES,
        lookup_cache_max_bytes=DEFAULT_LOOKUP_CACHE_MAX_BYTES,
        low_ram=False,
    ):
        self.path = str(Path(checkpoint_path).resolve())
        self.manifest_path = str(manifest_path_for_library(self.path).resolve())
        recover_main_update(self.path, self.manifest_path, self._release_live_base_mappings)
        self._base_signature = self._base_stat()
        if not Path(self.manifest_path).is_file():
            raise FileNotFoundError(f"Missing artist-conditioning manifest: {self.manifest_path}")
        initial_manifest_signature = self._manifest_stat()
        manifest = json.loads(Path(self.manifest_path).read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT_NAME or int(manifest.get("version", -1)) != FORMAT_VERSION:
            raise ValueError("Unsupported artist-conditioning manifest format or version.")
        if int(manifest.get("embedding_dim", -1)) != EMBEDDING_DIM:
            raise ValueError(f"Artist-conditioning manifest must declare embedding_dim={EMBEDDING_DIM}.")
        entries = manifest.get("artists")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Artist-conditioning manifest contains no artists.")

        self.low_ram = bool(low_ram)
        self._update_lock = threading.RLock()
        required_tensors = {"embeddings", "offsets", "clip_l_lengths", "clip_g_lengths"}
        with safe_open(self.path, framework="pt", device="cpu") as handle:
            tensor_metadata = handle.metadata() or {}
            missing = sorted(required_tensors - set(handle.keys()))
            if missing:
                raise ValueError(f"Artist-conditioning tensor file is missing: {', '.join(missing)}.")
            self.clip_comfy_baseline = (
                _prepare_comfy_baseline(handle.get_tensor("clip_comfy_baseline"))
                if "clip_comfy_baseline" in handle.keys() else None
            )
            if manifest.get("clip_comfy_baseline") and self.clip_comfy_baseline is None:
                raise ValueError("Artist manifest declares a CLIP ComfyUI baseline, but its tensor is missing.")
            if self.low_ram:
                embedding_slice = handle.get_slice("embeddings")
                self.embedding_shape = tuple(embedding_slice.get_shape())
                # An empty slice discovers dtype without reading embedding rows.
                self.embedding_dtype = embedding_slice[0:0].dtype
                offsets = _materialize_cpu_tensor(handle.get_tensor("offsets"), torch.int64)
                lengths_l = _materialize_cpu_tensor(handle.get_tensor("clip_l_lengths"), torch.int64)
                lengths_g = _materialize_cpu_tensor(handle.get_tensor("clip_g_lengths"), torch.int64)
        if tensor_metadata.get("format") != FORMAT_NAME or int(tensor_metadata.get("version", -1)) != FORMAT_VERSION:
            raise ValueError("Unsupported artist-conditioning safetensors format or version.")
        if self.low_ram:
            _validate_layout(
                self.embedding_shape,
                self.embedding_dtype,
                offsets,
                lengths_l,
                lengths_g,
                len(entries),
            )
            self.embeddings = None
            self.offsets = offsets
            self.clip_l_lengths = lengths_l
            self.clip_g_lengths = lengths_g
        else:
            tensors = load_file(self.path, device="cpu")
            _validate_tensors(tensors, len(entries))
            self.embeddings = tensors["embeddings"]
            self.embedding_shape = tuple(self.embeddings.shape)
            self.embedding_dtype = self.embeddings.dtype
            self.offsets = tensors["offsets"].to(dtype=torch.int64)
            self.clip_l_lengths = tensors["clip_l_lengths"].to(dtype=torch.int64)
            self.clip_g_lengths = tensors["clip_g_lengths"].to(dtype=torch.int64)
        self.entries = entries
        self.by_name = {}
        self._lookup_cache_max_entries = max(0, int(lookup_cache_max_entries))
        self._lookup_cache_max_bytes = max(0, int(lookup_cache_max_bytes))
        self._lookup_cache = OrderedDict()
        self._lookup_cache_bytes = 0
        self._lookup_cache_hits = 0
        self._lookup_cache_misses = 0
        self._lookup_cache_evictions = 0
        self._lookup_cache_lock = threading.RLock()
        offsets = self.offsets.tolist()
        for index, entry in enumerate(entries):
            normalized = entry.get("normalized_name")
            if not isinstance(normalized, str) or not normalized:
                raise ValueError(f"Artist entry {index} has no normalized_name.")
            if normalized in self.by_name:
                raise ValueError(f"Duplicate normalized artist name in manifest: {normalized!r}.")
            if entry.get("id") != index:
                raise ValueError("Manifest artist IDs must be contiguous and ordered from zero.")
            if normalize_artist_name(entry.get("name", "")) != normalized:
                raise ValueError(f"Manifest normalized_name is invalid for artist ID {index}.")
            if entry.get("offset_start") != offsets[index] or entry.get("offset_end") != offsets[index + 1]:
                raise ValueError(f"Manifest offsets disagree with tensor offsets for artist ID {index}.")
            if entry.get("clip_l_content_tokens") != int(self.clip_l_lengths[index].item()):
                raise ValueError(f"Manifest CLIP-L length disagrees with tensors for artist ID {index}.")
            if entry.get("clip_g_content_tokens") != int(self.clip_g_lengths[index].item()):
                raise ValueError(f"Manifest CLIP-G length disagrees with tensors for artist ID {index}.")
            self.by_name[normalized] = index

        self._base_entries = entries
        self._base_shape = self.embedding_shape
        self._base_offsets = self.offsets
        self._base_lengths_l = self.clip_l_lengths
        self._base_lengths_g = self.clip_g_lengths
        self._load_additions(manifest)
        # If another writer publishes during initialization, refresh() must
        # notice it instead of stamping an older parsed index as current.
        self._manifest_signature = initial_manifest_signature
        self._mapping_released = False
        _LIVE_LIBRARIES.add(self)

    def _base_stat(self):
        stat = Path(self.path).stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    def _release_live_base_mappings(self):
        for instance in list(_LIVE_LIBRARIES):
            if instance.path == self.path:
                instance._base_offsets = _materialize_cpu_tensor(instance._base_offsets)
                instance._base_lengths_l = _materialize_cpu_tensor(instance._base_lengths_l)
                instance._base_lengths_g = _materialize_cpu_tensor(instance._base_lengths_g)
                instance.embeddings = None
                instance._mapping_released = True

    def _reload_base(self):
        previous_entries, low_ram = self.entries, self.low_ram
        previous_signature = self._base_signature
        previous_revision = self.manifest.get("conditioning_revision")
        loaded = type(self)(self.path, low_ram=True)
        if not low_ram:
            loaded.embeddings = load_file(self.path, device="cpu")["embeddings"]
        preserved = {"_update_lock", "_lookup_cache_lock", "low_ram"}
        preserved.update(key for key in self.__dict__ if key.startswith("_lookup_cache"))
        self.__dict__.update({key: value for key, value in loaded.__dict__.items() if key not in preserved})
        if (loaded._base_signature != previous_signature
                or self.entries[:len(previous_entries)] != previous_entries
                or self.manifest.get("conditioning_revision") != previous_revision):
            self.clear_lookup_cache()

    def _refresh_live_libraries(self):
        # Other instances reload on their next refresh. Acquiring their Python
        # locks while holding the file writer lock could deadlock a second writer.
        self._reload_base()

    def _manifest_stat(self):
        stat = Path(self.manifest_path).stat()
        return stat.st_mtime_ns, stat.st_size

    def _load_additions(self, manifest):
        """Index immutable sidecar shards without retaining their tensor mappings."""
        descriptors = manifest.get("comfyui_additions", [])
        if not isinstance(descriptors, list):
            raise ValueError("Artist-library comfyui_additions must be a list.")
        if descriptors and manifest.get("comfyui_additions_version") != 1:
            raise ValueError("Unsupported artist-library additions version.")
        entries = list(self._base_entries)
        by_name = {entry["normalized_name"]: index for index, entry in enumerate(entries)}
        offsets = self._base_offsets.tolist()
        lengths_l = self._base_lengths_l.tolist()
        lengths_g = self._base_lengths_g.tolist()
        sources = [(self.path, offsets[i], offsets[i + 1]) for i in range(len(entries))]
        root = Path(self.manifest_path).parent
        for descriptor in descriptors:
            relative_path = descriptor.get("file")
            if not isinstance(relative_path, str) or Path(relative_path).is_absolute():
                raise ValueError("Artist addition files must use paths relative to the library manifest.")
            shard_path = (root / relative_path).resolve()
            if not shard_path.is_relative_to(root.resolve()):
                raise ValueError("Artist addition file is outside the library directory.")
            shard_entries = descriptor.get("artists")
            if not isinstance(shard_entries, list) or not shard_entries:
                raise ValueError("Artist addition shard has no artist entries.")
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
                if metadata.get("format") != FORMAT_NAME or metadata.get("version") != str(FORMAT_VERSION):
                    raise ValueError(f"Invalid artist addition format: {shard_path}")
                sliced = handle.get_slice("embeddings")
                shape = sliced.get_shape()
                dtype = sliced[0:0].dtype
                shard_offsets = _materialize_cpu_tensor(handle.get_tensor("offsets"), torch.int64)
                shard_l = _materialize_cpu_tensor(handle.get_tensor("clip_l_lengths"), torch.int64)
                shard_g = _materialize_cpu_tensor(handle.get_tensor("clip_g_lengths"), torch.int64)
            _validate_layout(shape, dtype, shard_offsets, shard_l, shard_g, len(shard_entries))
            if dtype != self.embedding_dtype:
                raise ValueError(f"Artist addition dtype differs from base library: {shard_path}")
            for local_index, entry in enumerate(shard_entries):
                normalized = normalize_artist_name(entry.get("name", ""))
                start, end = int(shard_offsets[local_index]), int(shard_offsets[local_index + 1])
                length_l, length_g = int(shard_l[local_index]), int(shard_g[local_index])
                if (
                    not normalized or normalized in by_name or entry.get("normalized_name") != normalized
                    or entry.get("id") != local_index
                    or entry.get("offset_start") != start or entry.get("offset_end") != end
                    or entry.get("clip_l_content_tokens") != length_l
                    or entry.get("clip_g_content_tokens") != length_g
                ):
                    raise ValueError(f"Invalid or duplicate artist addition entry in {shard_path}: {entry.get('name')!r}")
                global_entry = dict(entry, id=len(entries), offset_start=offsets[-1], offset_end=offsets[-1] + end - start)
                by_name[normalized] = len(entries)
                entries.append(global_entry)
                offsets.append(global_entry["offset_end"])
                lengths_l.append(length_l)
                lengths_g.append(length_g)
                sources.append((str(shard_path), start, end))
        self.entries, self.by_name, self._artist_sources = entries, by_name, sources
        self.offsets = torch.tensor(offsets, dtype=torch.int64)
        self.clip_l_lengths = torch.tensor(lengths_l, dtype=torch.int64)
        self.clip_g_lengths = torch.tensor(lengths_g, dtype=torch.int64)
        self.embedding_shape = (offsets[-1], EMBEDDING_DIM)
        self.manifest = manifest

    def refresh(self):
        """Pick up additions from another node/process while preserving the base map."""
        with self._update_lock:
            recover_main_update(self.path, self.manifest_path, self._release_live_base_mappings)
            try:
                base_signature = self._base_stat()
            except FileNotFoundError:
                # Already materialized cache entries remain usable if the
                # source is temporarily moved; a cache miss still needs the file.
                base_signature = self._base_signature
            if self._mapping_released or base_signature != self._base_signature:
                self._reload_base()
                return
            signature = self._manifest_stat()
            if signature != self._manifest_signature:
                manifest = json.loads(Path(self.manifest_path).read_text(encoding="utf-8"))
                if manifest.get("artists") != self._base_entries:
                    raise RuntimeError("The base artist library was replaced; reload its library loader.")
                previous_entries = self.entries
                self._load_additions(manifest)
                # An append preserves every old ID/range and therefore every
                # old selection cache entry. Invalidate only on index changes.
                if self.entries[:len(previous_entries)] != previous_entries:
                    self.clear_lookup_cache()
                self._manifest_signature = signature

    def missing_names(self, requested_names):
        self.refresh()
        missing = {}
        for name in requested_names:
            normalized = normalize_artist_name(name)
            if not normalized:
                raise ValueError("Artist name cannot be empty.")
            if normalized not in self.by_name:
                missing.setdefault(normalized, str(name).strip())
        return list(missing.values())

    def ensure_artists(self, requested_names, encode_missing, storage_mode="sidecar", artists_per_commit=128,
                       comfy_baseline_factory=None, force_recalculate=False):
        """Create missing unit-weight rows, then publish a shard or rewrite the main pair.

        The callback is invoked only after rechecking names under a cross-process
        writer lock, so positive/negative branches cannot append duplicate artists.
        """
        requested_names = list(requested_names)
        if storage_mode not in {"sidecar", "main file"}:
            raise ValueError(f"Unknown artist-library storage mode: {storage_mode!r}.")
        if int(artists_per_commit) < 1:
            raise ValueError("Artists per commit must be positive.")
        def names_to_encode():
            if not force_recalculate:
                return self.missing_names(requested_names)
            self.refresh()
            unique = {}
            for name in requested_names:
                normalized = normalize_artist_name(name)
                if not normalized:
                    raise ValueError("Artist name cannot be empty.")
                index = self.by_name.get(normalized)
                unique.setdefault(normalized, self.entries[index]["name"] if index is not None else name)
            return list(unique.values())
        missing = names_to_encode()
        consolidate = storage_mode == "main file" and bool(self.manifest.get("comfyui_additions"))
        needs_baseline = comfy_baseline_factory is not None and (force_recalculate or self.clip_comfy_baseline is None)
        if not missing and not consolidate and not needs_baseline:
            return []
        with self._update_lock, library_write_lock(self.manifest_path):
            missing = names_to_encode()
            consolidate = storage_mode == "main file" and bool(self.manifest.get("comfyui_additions"))
            needs_baseline = comfy_baseline_factory is not None and (force_recalculate or self.clip_comfy_baseline is None)
            if not missing and not consolidate and not needs_baseline:
                return []
            if storage_mode == "main file" or needs_baseline or force_recalculate:
                baseline = _prepare_comfy_baseline(comfy_baseline_factory()) if needs_baseline else None
                commit_main_file(self, missing, encode_missing, artists_per_commit=int(artists_per_commit),
                                 comfy_baseline=baseline, replace_existing=force_recalculate)
                return missing
            additions = list(encode_missing(missing, self.manifest.get("artist_format", "{name}")))
            if [normalize_artist_name(item[0]) for item in additions] != [normalize_artist_name(name) for name in missing]:
                raise ValueError("CLIP fallback returned inconsistent artist names or order.")
            commit_additions(self.path, self.manifest_path, self.manifest, additions, self.embedding_dtype)
            self.refresh()
            return missing

    def _rows_for_artists(self, indexes, dtype=None):
        """Group disk access by source shard and preserve artist order/repeats."""
        groups = {}
        for position, index in enumerate(indexes):
            path, start, end = self._artist_sources[index]
            groups.setdefault(path, []).append((position, start, end))
        result = [None] * len(indexes)
        for path, ranges in groups.items():
            if path == self.path:
                rows = self._embedding_ranges([(start, end) for _, start, end in ranges], dtype)
                for (position, _, _), row in zip(ranges, rows):
                    result[position] = row
            else:
                with safe_open(path, framework="pt", device="cpu") as handle:
                    sliced = handle.get_slice("embeddings")
                    for position, start, end in ranges:
                        row = _materialize_cpu_tensor(sliced[start:end], dtype)
                        if not bool(torch.isfinite(row).all()):
                            raise ValueError(f"Non-finite artist conditioning in {path}, rows {start}:{end}.")
                        result[position] = row
        return result

    def _embedding_ranges(self, ranges, dtype=None):
        """Materialize only requested row ranges as independent CPU tensors."""
        ranges = [(int(start), int(end)) for start, end in ranges]
        if not ranges:
            return []
        if not self.low_ram and self.embeddings is not None:
            rows = [self.embeddings[start:end] for start, end in ranges]
            return [row if dtype is None else row.to(dtype=dtype) for row in rows]

        materialized = []
        with safe_open(self.path, framework="pt", device="cpu") as handle:
            embedding_slice = handle.get_slice("embeddings")
            for start, end in ranges:
                if start < 0 or end < start or end > self.embedding_shape[0]:
                    raise IndexError(f"Artist-conditioning row range [{start}, {end}) is outside the library.")
                # Copy before closing safe_open so cached outputs retain neither
                # the file mapping nor a handle to the complete library.
                rows = _materialize_cpu_tensor(embedding_slice[start:end], dtype)
                if not bool(torch.isfinite(rows).all()):
                    raise ValueError(
                        f"Artist-conditioning embedding rows [{start}, {end}) contain non-finite values."
                    )
                materialized.append(rows)
        return materialized

    def _resolve_indexes(self, requested_names):
        indexes = []
        missing = []
        for requested in requested_names:
            normalized = normalize_artist_name(requested)
            index = self.by_name.get(normalized)
            if index is None:
                missing.append(requested)
            else:
                indexes.append(index)
        if missing:
            hints = []
            choices = list(self.by_name)
            for name in missing:
                matches = difflib.get_close_matches(normalize_artist_name(name), choices, n=3, cutoff=0.55)
                if matches:
                    hints.append(f"{name!r}: {', '.join(matches)}")
            message = f"Artists not found: {', '.join(repr(name) for name in missing)}."
            if hints:
                message += " Closest matches: " + "; ".join(hints) + "."
            raise KeyError(message)
        return indexes

    @staticmethod
    def _cache_value_bytes(value):
        sequence = value[0]
        return 0 if sequence is None else sequence.numel() * sequence.element_size()

    def _cache_get(self, key):
        with self._lookup_cache_lock:
            value = self._lookup_cache.get(key, _CACHE_MISS)
            if value is _CACHE_MISS:
                self._lookup_cache_misses += 1
                return _CACHE_MISS
            self._lookup_cache.move_to_end(key)
            self._lookup_cache_hits += 1
            return value

    def _cache_put(self, key, value):
        value_bytes = self._cache_value_bytes(value)
        if (
            self._lookup_cache_max_entries == 0
            or self._lookup_cache_max_bytes == 0
            or value_bytes > self._lookup_cache_max_bytes
        ):
            return
        with self._lookup_cache_lock:
            previous = self._lookup_cache.pop(key, None)
            if previous is not None:
                self._lookup_cache_bytes -= self._cache_value_bytes(previous)
            self._lookup_cache[key] = value
            self._lookup_cache_bytes += value_bytes
            while (
                len(self._lookup_cache) > self._lookup_cache_max_entries
                or self._lookup_cache_bytes > self._lookup_cache_max_bytes
            ):
                _old_key, old_value = self._lookup_cache.popitem(last=False)
                self._lookup_cache_bytes -= self._cache_value_bytes(old_value)
                self._lookup_cache_evictions += 1

    def clear_lookup_cache(self):
        with self._lookup_cache_lock:
            self._lookup_cache.clear()
            self._lookup_cache_bytes = 0

    def lookup_cache_info(self):
        with self._lookup_cache_lock:
            return {
                "entries": len(self._lookup_cache),
                "bytes": self._lookup_cache_bytes,
                "max_entries": self._lookup_cache_max_entries,
                "max_bytes": self._lookup_cache_max_bytes,
                "hits": self._lookup_cache_hits,
                "misses": self._lookup_cache_misses,
                "evictions": self._lookup_cache_evictions,
            }

    def lookup(self, requested_names):
        self.refresh()
        requested_names = list(requested_names)
        if not requested_names:
            raise ValueError("Lookup requires at least one artist name.")
        normalized_names = tuple(normalize_artist_name(name) for name in requested_names)
        key = ("unweighted", normalized_names)
        cached = self._cache_get(key)
        if cached is _CACHE_MISS:
            indexes = self._resolve_indexes(requested_names)
            sequences = self._rows_for_artists(indexes)
            sequence = torch.cat(sequences, dim=0).unsqueeze(0).contiguous()
            cached = (sequence, tuple(indexes))
            self._cache_put(key, cached)
        sequence, indexes = cached
        return sequence, [self.entries[index] for index in indexes]

    def lookup_weighted(self, references, weighting_mode="a111", baseline_for_entry=None, baseline_cache_key=None):
        """Return only requested rows as CPU fp32, cached by normalized names/weights."""
        self.refresh()
        references = list(references)
        if not references:
            return None, [], False
        if weighting_mode not in {"a111", "comfy"}:
            raise ValueError(f"Unknown artist-conditioning weighting mode: {weighting_mode!r}.")
        requested_names = []
        weights = []
        for reference in references:
            if not isinstance(reference, (tuple, list)) or len(reference) != 2:
                raise TypeError("Weighted artist references must be (name, weight) pairs.")
            name, weight = reference
            weight = float(weight)
            if not math.isfinite(weight):
                raise ValueError(f"Artist-library weight for {name!r} must be finite.")
            requested_names.append(str(name))
            weights.append(weight)

        normalized_names = tuple(normalize_artist_name(name) for name in requested_names)
        key = ("weighted", tuple(zip(normalized_names, weights)))
        if weighting_mode != "a111":
            key += (weighting_mode, baseline_cache_key)
        cached = self._cache_get(key)
        cache_hit = cached is not _CACHE_MISS
        if not cache_hit:
            indexes = self._resolve_indexes(requested_names)
            nonzero_indexes = [index for index, weight in zip(indexes, weights)
                               if weight != 0.0 or weighting_mode != "a111"]
            streamed_contexts = iter(self._rows_for_artists(nonzero_indexes, dtype=torch.float32))
            contexts = []
            appended_counts = []
            for index, weight in zip(indexes, weights):
                start = int(self.offsets[index].item())
                end = int(self.offsets[index + 1].item())
                stored_count = end - start
                if weight == 0.0 and weighting_mode == "a111":
                    appended_counts.append(0)
                    continue
                context = next(streamed_contexts)
                if weight != 1.0:
                    if weighting_mode == "a111":
                        context = context * weight
                    else:
                        if baseline_for_entry is None:
                            raise RuntimeError("ComfyUI artist weighting requires a CLIP baseline provider.")
                        baseline = baseline_for_entry(self.entries[index])
                        if baseline.shape != context.shape:
                            raise ValueError("Artist CLIP baseline shape does not match the stored content rows.")
                        context = baseline + (context - baseline) * weight
                contexts.append(context)
                appended_counts.append(stored_count)
            sequence = torch.cat(contexts, dim=0).unsqueeze(0).contiguous() if contexts else None
            cached = (sequence, tuple(indexes), tuple(appended_counts))
            self._cache_put(key, cached)

        sequence, indexes, appended_counts = cached
        details = []
        for requested, weight, index, appended_count in zip(
            requested_names,
            weights,
            indexes,
            appended_counts,
        ):
            entry = self.entries[index]
            details.append(
                {
                    "requested": requested,
                    "resolved": entry["name"],
                    "weight": weight,
                    "stored_count": int(entry["offset_end"] - entry["offset_start"]),
                    "appended_count": appended_count,
                }
            )
        return sequence, details, cache_hit


def parse_artist_request(text):
    names = [line.strip() for line in str(text).splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not names:
        raise ValueError("Enter at least one artist name, with one artist per line.")
    return names


__all__ = [
    "SDXLArtistConditioningLibrary",
    "DEFAULT_LOOKUP_CACHE_MAX_BYTES",
    "DEFAULT_LOOKUP_CACHE_MAX_ENTRIES",
    "manifest_path_for_library",
    "normalize_artist_name",
    "parse_artist_request",
]

