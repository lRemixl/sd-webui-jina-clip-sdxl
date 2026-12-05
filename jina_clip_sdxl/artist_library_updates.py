"""Bounded-memory creation, sidecar additions, and recoverable main-file updates."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file


@contextmanager
def library_write_lock(manifest_path, timeout=120):
    """An OS lock released on process exit, including after an interrupted write."""
    lock_path = Path(str(manifest_path) + ".lock")
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting to update artist library {manifest_path}.")
                time.sleep(0.05)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _public_manifest(value):
    """Remove machine-local provenance when publishing, including legacy fields.

    Relative shard 'file' references are required for lookup and stay intact.
    Return a copy so read-only/in-memory source metadata is not mutated.
    """
    if isinstance(value, dict):
        return {key: _public_manifest(item) for key, item in value.items()
                if key not in {"path", "comfy_root"}}
    if isinstance(value, list):
        return [_public_manifest(item) for item in value]
    return value


def _prepare_additions(additions, dtype):
    from .artist_conditioning import normalize_artist_name

    entries, rows, lengths_l, lengths_g = [], [], [], []
    offset = 0
    for index, (name, prompt, sequence, length_l, length_g) in enumerate(additions):
        sequence = sequence.detach().to(device="cpu", dtype=dtype).contiguous()
        length_l, length_g = int(length_l), int(length_g)
        if sequence.shape != (max(length_l, length_g), 2048) or not (0 < sequence.shape[0] <= 75):
            raise ValueError(f"Invalid content shape or CLIP lengths for artist {name!r}.")
        if not (0 <= length_l <= 75 and 0 <= length_g <= 75):
            raise ValueError(f"Invalid CLIP content lengths for artist {name!r}.")
        if not bool(torch.isfinite(sequence).all()):
            raise ValueError(f"Non-finite stored conditioning for artist {name!r}.")
        end = offset + sequence.shape[0]
        entries.append({
            "id": index, "name": name, "normalized_name": normalize_artist_name(name),
            "prompt": prompt, "offset_start": offset, "offset_end": end,
            "clip_l_content_tokens": length_l, "clip_g_content_tokens": length_g,
        })
        rows.append(sequence)
        lengths_l.append(length_l)
        lengths_g.append(length_g)
        offset = end
    tensors = {
        "embeddings": torch.cat(rows),
        "offsets": torch.tensor([0] + [entry["offset_end"] for entry in entries], dtype=torch.int64),
        "clip_l_lengths": torch.tensor(lengths_l, dtype=torch.int32),
        "clip_g_lengths": torch.tensor(lengths_g, dtype=torch.int32),
    }
    return tensors, entries


def _prepare_comfy_baseline(baseline):
    baseline = baseline.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
    if baseline.shape != (77, 2048) or not bool(torch.isfinite(baseline).all()):
        raise ValueError("CLIP ComfyUI baseline must be a finite [77, 2048] sequence tensor.")
    return baseline


def _baseline_manifest():
    return {"tensor": "clip_comfy_baseline", "version": 1, "prompt": "", "layer_idx": -2,
            "cache_id": uuid.uuid4().hex}


def create_library(checkpoint_path, additions, dtype, artist_format, comfy_baseline=None):
    """Create a standard single-file base library; caller holds its writer lock."""
    from .artist_conditioning import FORMAT_NAME, FORMAT_VERSION, manifest_path_for_library

    checkpoint_path = Path(checkpoint_path)
    manifest_path = manifest_path_for_library(checkpoint_path)
    if checkpoint_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Artist library already exists: {checkpoint_path}")
    tensors, entries = _prepare_additions(additions, dtype)
    manifest = {
        "format": FORMAT_NAME, "version": FORMAT_VERSION, "embedding_dim": 2048,
        "dtype": str(dtype).replace("torch.", ""), "artist_format": artist_format,
        "source": {"producer": "Forge Classic SDXL CLIP-L/G, penultimate layers, unit token weights"},
        "artists": entries,
    }
    if comfy_baseline is not None:
        tensors["clip_comfy_baseline"] = _prepare_comfy_baseline(comfy_baseline)
        manifest["clip_comfy_baseline"] = _baseline_manifest()
    nonce = uuid.uuid4().hex
    tensor_temp = checkpoint_path.with_name("." + checkpoint_path.name + "." + nonce + ".tmp")
    manifest_temp = manifest_path.with_name("." + manifest_path.name + "." + nonce + ".tmp")
    tensor_published = False
    published = False
    try:
        save_file(tensors, str(tensor_temp), metadata={"format": FORMAT_NAME, "version": str(FORMAT_VERSION)})
        with tensor_temp.open("r+b") as handle:
            os.fsync(handle.fileno())
        with manifest_temp.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tensor_temp, checkpoint_path)
        tensor_published = True
        os.replace(manifest_temp, manifest_path)
        published = True
    finally:
        tensor_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)
        if tensor_published and not published:
            checkpoint_path.unlink(missing_ok=True)
    return manifest


def commit_additions(checkpoint_path, manifest_path, manifest, additions, dtype):
    """Commit a shard first, then publish it through one atomic JSON replacement.

    Caller holds library_write_lock. Existing shards and the base tensor file are
    immutable, so readers see either the complete old index or the complete new
    index. A process interruption before JSON publication can only leave an
    unreferenced shard; it cannot expose half-written conditioning.
    """
    from .artist_conditioning import FORMAT_NAME, FORMAT_VERSION

    checkpoint_path, manifest_path = Path(checkpoint_path), Path(manifest_path)
    shard_directory = checkpoint_path.with_name(checkpoint_path.stem + ".additions")
    shard_directory.mkdir(exist_ok=True)
    nonce = uuid.uuid4().hex
    shard_path = shard_directory / (nonce + ".safetensors")
    tensor_temp = shard_directory / (nonce + ".tmp")
    manifest_temp = manifest_path.with_name("." + manifest_path.name + "." + nonce + ".tmp")
    tensors, entries = _prepare_additions(additions, dtype)
    updated = _public_manifest(manifest)
    updated["comfyui_additions_version"] = 1
    updated["comfyui_additions"] = list(manifest.get("comfyui_additions", [])) + [{
        "file": shard_path.relative_to(manifest_path.parent).as_posix(),
        "artists": entries,
        "source": "ComfyUI SDXL CLIP input, penultimate layers, unit token weights",
    }]
    published = False
    try:
        save_file(tensors, str(tensor_temp), metadata={"format": FORMAT_NAME, "version": str(FORMAT_VERSION)})
        with tensor_temp.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(tensor_temp, shard_path)
        with manifest_temp.open("w", encoding="utf-8") as handle:
            json.dump(updated, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(manifest_temp, manifest_path)
        published = True
    finally:
        tensor_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)
        if not published:
            shard_path.unlink(missing_ok=True)
    return updated


def _tensor_region(path, name):
    """Locate a tensor's raw bytes without mapping its payload into RAM."""
    with Path(path).open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    entry = header[name]
    start, end = entry["data_offsets"]
    return 8 + header_length + start, end - start, entry, header.get("__metadata__", {})


def _copy_tensor_region(output, path, offset, length):
    with Path(path).open("rb") as source:
        source.seek(offset)
        remaining = length
        while remaining:
            block = source.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise ValueError(f"Truncated artist-conditioning tensor data: {path}")
            output.write(block)
            remaining -= len(block)


def _merge_journal_path(manifest_path):
    return Path(str(manifest_path) + ".merge-journal.json")


def recover_main_update(checkpoint_path, manifest_path, release_mappings=None):
    """Recover the old pair or finalize a fully published pair after interruption."""
    checkpoint_path, manifest_path = Path(checkpoint_path), Path(manifest_path)
    journal_path = _merge_journal_path(manifest_path)
    if not journal_path.exists():
        return
    with library_write_lock(manifest_path):
        if not journal_path.exists():
            return
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        backup_name = journal["backup"]
        if Path(backup_name).name != backup_name or not backup_name.startswith(".artist-merge-backup-"):
            raise ValueError("Invalid artist-library recovery backup path.")
        backup = checkpoint_path.parent / backup_name
        published = (
            checkpoint_path.is_file() and manifest_path.is_file()
            and hashlib.sha256(manifest_path.read_bytes()).hexdigest() == journal["new_manifest_sha256"]
        )
        if not published and backup.exists():
            if release_mappings is not None:
                release_mappings()
            os.replace(backup, checkpoint_path)
        elif published:
            backup.unlink(missing_ok=True)
        elif not checkpoint_path.is_file():
            raise RuntimeError(f"Cannot recover artist library; its main file and backup are missing: {checkpoint_path}")
        journal_path.unlink(missing_ok=True)


def commit_main_file(library, missing, encode_missing, artists_per_commit=128, comfy_baseline=None,
                     replace_existing=False):
    """Stream base, sidecars and bounded batches of new rows into one main file.

    Caller holds the library's writer lock. New rows are staged in a temporary
    directory, never published as sidecar additions. The main payload is copied
    once regardless of the number of new encoding batches.
    """
    path, manifest_path = Path(library.path), Path(library.manifest_path)
    dtype = library.embedding_dtype
    entries = [dict(entry) for entry in library.entries]
    artist_sources = list(library._artist_sources)
    indexes = dict(library.by_name)
    with tempfile.TemporaryDirectory(prefix=".artist-merge-", dir=path.parent) as work:
        work = Path(work)
        for start in range(0, len(missing), artists_per_commit):
            names = missing[start:start + artists_per_commit]
            additions = list(encode_missing(names, library.manifest.get("artist_format", "{name}")))
            from .artist_conditioning import normalize_artist_name
            if [normalize_artist_name(item[0]) for item in additions] != [normalize_artist_name(name) for name in names]:
                raise ValueError("CLIP fallback returned inconsistent artist names or order.")
            tensors, batch_entries = _prepare_additions(additions, dtype)
            staged = work / f"batch-{start}.safetensors"
            save_file(tensors, str(staged))
            for entry in batch_entries:
                normalized = entry["normalized_name"]
                source = (str(staged), entry["offset_start"], entry["offset_end"])
                if normalized in indexes:
                    if not replace_existing:
                        raise ValueError(f"Artist already exists during main-file append: {entry['name']!r}.")
                    index = indexes[normalized]
                    entries[index] = dict(entry, id=index, name=entries[index]["name"])
                    artist_sources[index] = source
                else:
                    indexes[normalized] = len(entries)
                    entries.append(dict(entry, id=len(entries)))
                    artist_sources.append(source)
            del tensors, additions

        sources, row_count = [], 0
        for index, (entry, (source_path, start, end)) in enumerate(zip(entries, artist_sources)):
            entries[index] = dict(entry, id=index, offset_start=row_count, offset_end=row_count + end - start)
            row_count += end - start
            if sources and sources[-1][0] == source_path and sources[-1][2] == start:
                sources[-1] = (source_path, sources[-1][1], end)
            else:
                sources.append((source_path, start, end))
        small = {
            "offsets": torch.tensor([0] + [entry["offset_end"] for entry in entries], dtype=torch.int64),
            "clip_l_lengths": torch.tensor([entry["clip_l_content_tokens"] for entry in entries], dtype=torch.int32),
            "clip_g_lengths": torch.tensor([entry["clip_g_content_tokens"] for entry in entries], dtype=torch.int32),
        }
        baseline = library.clip_comfy_baseline if comfy_baseline is None else _prepare_comfy_baseline(comfy_baseline)
        if baseline is not None:
            small["clip_comfy_baseline"] = baseline
        _offset, _length, original_embedding, metadata = _tensor_region(path, "embeddings")
        element_size = torch.empty((), dtype=dtype).element_size()
        embedding_bytes = row_count * 2048 * element_size
        header = {"__metadata__": metadata, "embeddings": {
            "dtype": original_embedding["dtype"], "shape": [row_count, 2048], "data_offsets": [0, embedding_bytes],
        }}
        offset = embedding_bytes
        for name, tensor in small.items():
            size = tensor.numel() * tensor.element_size()
            header[name] = {"dtype": {torch.int64: "I64", torch.int32: "I32", torch.float32: "F32"}[tensor.dtype],
                            "shape": list(tensor.shape), "data_offsets": [offset, offset + size]}
            offset += size
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        header_bytes += b" " * (-len(header_bytes) % 8)
        merged = work / "merged.safetensors"
        with merged.open("wb") as output:
            output.write(struct.pack("<Q", len(header_bytes)))
            output.write(header_bytes)
            for source_path, start, end in sources:
                byte_offset, byte_length, source_entry, _metadata = _tensor_region(source_path, "embeddings")
                if source_entry["dtype"] != original_embedding["dtype"]:
                    raise ValueError(f"Artist-conditioning dtype changed in {source_path}.")
                begin = start * 2048 * element_size
                size = (end - start) * 2048 * element_size
                if begin + size > byte_length:
                    raise ValueError(f"Artist-conditioning range is outside {source_path}.")
                _copy_tensor_region(output, source_path, byte_offset + begin, size)
            for tensor in small.values():
                output.write(tensor.view(torch.uint8).numpy().tobytes())
            output.flush()
            os.fsync(output.fileno())
        with safe_open(str(merged), framework="pt", device="cpu") as handle:
            if handle.get_slice("embeddings").get_shape() != [row_count, 2048]:
                raise ValueError("Merged artist library has an invalid embedding shape.")

        manifest = _public_manifest(dict(library.manifest, artists=entries))
        if replace_existing:
            manifest["conditioning_revision"] = uuid.uuid4().hex
        if comfy_baseline is not None:
            manifest["clip_comfy_baseline"] = _baseline_manifest()
        manifest.pop("comfyui_additions", None)
        manifest.pop("comfyui_additions_version", None)
        merged_manifest = work / "merged.json"
        with merged_manifest.open("w", encoding="utf-8") as output:
            json.dump(manifest, output, ensure_ascii=False, indent=2)
            output.flush()
            os.fsync(output.fileno())

        # Release CPU mappings from every live library object in this process;
        # Windows cannot replace a safetensors file while a tensor maps it.
        library._release_live_base_mappings()
        backup = path.with_name(".artist-merge-backup-" + uuid.uuid4().hex + ".safetensors")
        journal_path = _merge_journal_path(manifest_path)
        journal_temp = work / "journal.json"
        with journal_temp.open("w", encoding="utf-8") as output:
            json.dump({"checkpoint": path.name, "backup": backup.name,
                       "new_manifest_sha256": hashlib.sha256(merged_manifest.read_bytes()).hexdigest()}, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(journal_temp, journal_path)
        moved_original = False
        try:
            os.replace(path, backup)
            moved_original = True
            os.replace(merged, path)
            os.replace(merged_manifest, manifest_path)
        except BaseException:
            if moved_original:
                os.replace(backup, path)
            journal_path.unlink(missing_ok=True)
            raise
        else:
            backup.unlink(missing_ok=True)
            journal_path.unlink(missing_ok=True)
        finally:
            if not journal_path.exists():
                library._refresh_live_libraries()
    # Referenced sidecars are deliberately retained on disk for recoverability;
    # the merged JSON no longer depends on any of them.
    return manifest

