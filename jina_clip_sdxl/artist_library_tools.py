"""Artist-list extraction and bounded-memory library creation for Forge."""

import csv
import hashlib
import io
import os
from pathlib import Path
import re
from string import Formatter

import torch

from .artist_conditioning import SDXLArtistConditioningLibrary, manifest_path_for_library, normalize_artist_name
from .artist_library_updates import create_library, library_write_lock, recover_main_update
from .paths import artist_library_roots


ARTIST_CATEGORY = "Mugen Jina/Artist conditioning"


def canonical_artist_format(template):
    """Accept either user-facing {artist} or the exporter's {name} placeholder."""
    try:
        parts = list(Formatter().parse(template))
        fields = [(field, spec, conversion) for _text, field, spec, conversion in parts
                  if field is not None]
    except ValueError as error:
        raise ValueError(f"Invalid artist format: {error}") from error
    if len(fields) != 1 or fields[0][0] not in {"artist", "name"} or fields[0][1] or fields[0][2]:
        raise ValueError("Artist format must contain exactly one plain {artist} or {name} placeholder.")
    return "".join(literal.replace("{", "{{").replace("}", "}}") + ("{name}" if field is not None else "")
                   for literal, field, _spec, _conversion in parts)


def unique_artists(names):
    result, seen = [], set()
    for name in names:
        name = re.sub(r"\s+", " ", str(name).strip().lstrip("\ufeff")).strip()
        normalized = normalize_artist_name(name)
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(name)
    return result


def parse_artist_list(text):
    """Comma/newline list with CSV quoting for names containing a comma."""
    lines = (line for line in str(text).lstrip("\ufeff").splitlines()
             if line.strip() and not line.lstrip().startswith("#"))
    try:
        return unique_artists(name for row in csv.reader(lines, skipinitialspace=True, strict=True) for name in row)
    except csv.Error as error:
        raise ValueError(f"Invalid artist list quoting: {error}") from error


def extraction_pattern(mode, marker_format, regex):
    if mode == "plain artist list":
        return None
    if mode == "marker format":
        canonical = canonical_artist_format(marker_format)
        prefix, suffix, after_field = "", "", False
        for literal, field, _spec, _conversion in Formatter().parse(canonical):
            if after_field:
                suffix += literal
            else:
                prefix += literal
            if field is not None:
                after_field = True
        if not prefix and not suffix:
            raise ValueError("Marker extraction needs a prefix or suffix, for example '@ {artist}'.")
        # Whitespace in a marker accepts spaces/tabs without crossing captions.
        def escaped(text):
            return "".join("[ \\t]+" if part.isspace() else re.escape(part)
                           for part in re.split(r"([ \t]+)", text) if part)
        if suffix:
            pattern = escaped(prefix) + r"(?P<artist>[^\r\n]+?)" + escaped(suffix)
        else:
            # Comma/newline caption fields delimit a prefix-only marker.
            pattern = escaped(prefix) + r"(?P<artist>[^,\r\n]+)"
    elif mode == "regex":
        pattern = regex
        if not pattern:
            raise ValueError("Enter a regex with an artist capture group.")
    else:
        raise ValueError(f"Unknown extraction mode: {mode!r}.")
    try:
        return re.compile(pattern, re.MULTILINE)
    except re.error as error:
        raise ValueError(f"Invalid artist regex: {error}") from error


def extract_artists(text, pattern):
    if pattern is None:
        return parse_artist_list(text)
    group = "artist" if "artist" in pattern.groupindex else (1 if pattern.groups else 0)
    return unique_artists(match.group(group) for match in pattern.finditer(text) if match.group(group))


def caption_files(path, recursive):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Caption directory does not exist: {path}")
    def on_error(error):
        raise error
    for directory, subdirectories, filenames in os.walk(path, followlinks=False, onerror=on_error):
        subdirectories.sort()
        for filename in sorted(filenames):
            if filename.lower().endswith(".txt"):
                yield Path(directory) / filename
        if not recursive:
            break


def source_paths(source, path, recursive):
    if source == "text / upload":
        return
    if not str(path).strip():
        raise ValueError("Enter a text-file or caption-directory path on the Forge server.")
    if source == "caption directory":
        yield from caption_files(path, recursive)
    elif source == "text file path":
        target = Path(path).expanduser().resolve()
        if not target.is_file() or target.suffix.lower() != ".txt":
            raise ValueError(f"Text file does not exist or is not a .txt file: {target}")
        yield target
    else:
        raise ValueError(f"Unknown artist source: {source!r}.")


class SDXLArtistNamesFromText:
    CATEGORY = ARTIST_CATEGORY
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("artists", "count", "info")
    FUNCTION = "extract"
    DESCRIPTION = (
        "Extract a deduplicated artist list from pasted/uploaded text, one text file, "
        "or a directory of caption .txt files. Marker/regex extraction ignores other caption fields. "
        "Preview the list before connecting it to Build / Extend Artist Conditioning Library."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": (["text / upload", "text file path", "caption directory"],),
            "text": ("STRING", {"multiline": True, "default": "", "tooltip": "Paste artists or use Upload .txt."}),
            "path": ("STRING", {"default": "", "tooltip": "File/directory path on the ComfyUI server."}),
            "recursive": ("BOOLEAN", {"default": True}),
            "extraction": (["plain artist list", "marker format", "regex"],),
            "artist_marker": ("STRING", {"default": "@ {artist}", "tooltip": "Extraction marker, e.g. @ {artist}."}),
            "artist_regex": ("STRING", {"default": r"@\s*(?P<artist>[^,\r\n]+)",
                                        "tooltip": "Uses named group 'artist', otherwise first group, otherwise the whole match."}),
        }}

    @classmethod
    def IS_CHANGED(cls, source="text / upload", path="", recursive=True, **_kwargs):
        if source == "text / upload":
            return "inline"
        digest = hashlib.sha256()
        for filename in source_paths(source, path, recursive):
            stat = filename.stat()
            digest.update(str(filename).encode("utf-8"))
            digest.update(f"\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode())
        return digest.hexdigest()

    def extract(self, source="text / upload", text="", path="", recursive=True,
                extraction="plain artist list", artist_marker="@ {artist}",
                artist_regex=r"@\s*(?P<artist>[^,\r\n]+)"):
        pattern = extraction_pattern(extraction, artist_marker, artist_regex)
        names, seen, file_count = [], set(), 0
        def collect(content):
            for name in extract_artists(content, pattern):
                normalized = normalize_artist_name(name)
                if normalized not in seen:
                    seen.add(normalized)
                    names.append(name)
        if source == "text / upload":
            collect(text)
        else:
            for filename in source_paths(source, path, recursive):
                try:
                    content = filename.read_text(encoding="utf-8-sig")
                except (OSError, UnicodeError) as error:
                    raise ValueError(f"Cannot read UTF-8 caption file {filename}: {error}") from error
                collect(content)
                file_count += 1
        # CSV quoting round-trips names with literal commas through the builder.
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows([name] for name in names)
        report = f"Unique artists: {len(names)}\nText files read: {file_count}\nExtraction: {extraction}"
        if names:
            report += "\n\nArtist preview:\n" + "\n".join(names[:50])
            if len(names) > 50:
                report += f"\n... and {len(names) - 50} more"
        return {"ui": {"text": [report]}, "result": (output.getvalue().rstrip("\n"), len(names), report)}


def library_target(library_name):
    """Resolve an existing registered name or a new path under the library root."""
    name = str(library_name).strip()
    if not name:
        raise ValueError("Enter a library filename, for example my_artists.safetensors.")
    candidate = Path(name).expanduser()
    if candidate.suffix.lower() != ".safetensors":
        candidate = candidate.with_name(candidate.name + ".safetensors")
    if candidate.is_absolute():
        return candidate.resolve()
    roots = [Path(root).resolve() for root in artist_library_roots()]
    for root in roots:
        existing = (root / candidate).resolve()
        if existing.is_relative_to(root) and (existing.is_file() or manifest_path_for_library(existing).is_file()):
            return existing
    root = roots[0]
    target = (root / candidate).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Relative library filenames must stay inside the artist-conditioning models directory.")
    return target


class SDXLArtistConditioningLibraryBuild:
    CATEGORY = ARTIST_CATEGORY
    RETURN_TYPES = ("SDXL_ARTIST_CONDITIONING_LIBRARY", "STRING")
    RETURN_NAMES = ("artist_library", "info")
    FUNCTION = "build"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Create a library or append only missing artists to an existing one. Connect an artist list "
        "from Extract Artist Names or paste comma/newline names. CLIP is lazy and runs only for missing "
        "names or a requested missing ComfyUI baseline. An optional artist_library socket selects an existing library; otherwise library_name "
        "selects/creates a file in models/sdxl_artist_conditioning. Existing libraries keep their stored "
        "prompt format and dtype. New libraries use artist_prompt_format and storage_dtype. "
        "force_recalculate replaces requested artist rows and, when selected, the saved ComfyUI baseline."
    )

    def __init__(self):
        self._library = None
        self._base_signature = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "artists": ("STRING", {"multiline": True, "default": ""}),
            "library_name": ("STRING", {"default": "my_artists.safetensors"}),
            "artist_prompt_format": ("STRING", {"default": "{artist}",
                                               "tooltip": "What CLIP encodes, e.g. {artist}, by {artist}, or @ {artist}. New libraries only."}),
            "storage_dtype": (["fp16", "bf16", "fp32"],),
            "clip_batch_size": ("INT", {"default": 16, "min": 1, "max": 128}),
            "artists_per_commit": ("INT", {"default": 128, "min": 1, "max": 4096}),
            "clip": ("CLIP", {"lazy": True}),
        }, "optional": {
            "artist_library": ("SDXL_ARTIST_CONDITIONING_LIBRARY",),
            "library_storage": (["sidecar", "main file"], {"default": "sidecar",
                "tooltip": "Main file merges all artists into the base safetensors/JSON; rewrites the payload once per build using bounded RAM."}),
            "save_comfyui_baseline": ("BOOLEAN", {"default": False,
                "tooltip": "Store a shared empty CLIP baseline inside the main safetensors file. Existing libraries can leave artists empty to update only the baseline. Existing baselines are reused unless force_recalculate is enabled."}),
            "force_recalculate": ("BOOLEAN", {"default": False,
                "tooltip": "Re-encode every requested artist, replacing existing rows. Also regenerate the baseline if save_comfyui_baseline is enabled. Executes on every queue and publishes one main-file rewrite."}),
        }}

    @classmethod
    def IS_CHANGED(cls, library_name="my_artists.safetensors", artist_library=None, force_recalculate=False, **_kwargs):
        if force_recalculate:
            return float("nan")
        path = Path(artist_library.path) if artist_library is not None else library_target(library_name)
        result = []
        for filename in (path, manifest_path_for_library(path)):
            stat = filename.stat() if filename.exists() else None
            result.append((str(filename), stat.st_size, stat.st_mtime_ns) if stat else (str(filename), None))
        return tuple(result)

    def _existing_library(self, library_name, artist_library):
        if artist_library is not None:
            artist_library.refresh()
            return artist_library
        path = library_target(library_name)
        manifest = manifest_path_for_library(path)
        recover_main_update(path, manifest)
        if path.exists() != manifest.exists():
            raise ValueError(f"Incomplete library: both {path} and {manifest} must exist, or neither.")
        if not path.exists():
            return None
        stat = path.stat()
        signature = (str(path), stat.st_size, stat.st_mtime_ns)
        if self._library is None or signature != self._base_signature:
            self._library = SDXLArtistConditioningLibrary(path, low_ram=True)
            self._base_signature = signature
        self._library.refresh()
        return self._library

    def check_lazy_status(self, artists, library_name="my_artists.safetensors", artist_library=None,
                          artist_prompt_format="{artist}", clip=None, save_comfyui_baseline=False,
                          force_recalculate=False, **_kwargs):
        names = parse_artist_list(artists)
        library = self._existing_library(library_name, artist_library)
        if not names and (library is None or not save_comfyui_baseline):
            raise ValueError("No artists found. Connect a nonempty extracted artist list or paste names.")
        if library is None:
            canonical_artist_format(artist_prompt_format)
        missing = names if library is None or force_recalculate else library.missing_names(names)
        needs_baseline = save_comfyui_baseline and (force_recalculate or library is None or library.clip_comfy_baseline is None)
        return ["clip"] if (missing or needs_baseline) and clip is None else []

    def build(self, artists, library_name="my_artists.safetensors", artist_prompt_format="{artist}",
              storage_dtype="fp16", clip_batch_size=16, artists_per_commit=128, clip=None, artist_library=None,
              library_storage="sidecar", save_comfyui_baseline=False, force_recalculate=False):
        from .conditioning_core import JinaSDXLArtistLibraryAutoExtendTextEncode

        names = parse_artist_list(artists)
        library = self._existing_library(library_name, artist_library)
        if not names and (library is None or not save_comfyui_baseline):
            raise ValueError("No artists found. Connect a nonempty extracted artist list or paste names.")
        if not 1 <= int(clip_batch_size) <= 128 or not 1 <= int(artists_per_commit) <= 4096:
            raise ValueError("CLIP batch size must be 1..128 and artists per commit must be 1..4096.")
        if library_storage not in {"sidecar", "main file"}:
            raise ValueError(f"Unknown artist-library storage mode: {library_storage!r}.")
        def encode(missing, template):
            return JinaSDXLArtistLibraryAutoExtendTextEncode._create_artist_rows(
                clip, missing, template, batch_size=int(clip_batch_size))
        added = []
        recalculated = []
        originally_present = set(library.by_name) if library is not None else set()
        baseline_created = False
        if library is None:
            path = library_target(library_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            template = canonical_artist_format(artist_prompt_format)
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[storage_dtype]
            with library_write_lock(manifest_path_for_library(path)):
                # Another builder may have created this target after lazy evaluation.
                library = self._existing_library(library_name, None)
                if library is None:
                    initial = names[:int(artists_per_commit)]
                    baseline = (JinaSDXLArtistLibraryAutoExtendTextEncode._encode_comfy_baseline(clip)
                                if save_comfyui_baseline else None)
                    create_library(path, encode(initial, template), dtype, template, comfy_baseline=baseline)
                    baseline_created = baseline is not None
                    added.extend(initial)
                    library = self._existing_library(library_name, None)
        needs_baseline = save_comfyui_baseline and (
            library.clip_comfy_baseline is None or (force_recalculate and not baseline_created))
        if library_storage == "main file" or needs_baseline or force_recalculate:
            initial_names = {normalize_artist_name(name) for name in added}
            pending = [name for name in names if normalize_artist_name(name) not in initial_names]
            encoded_names = library.ensure_artists(pending, encode, storage_mode="main file",
                artists_per_commit=int(artists_per_commit),
                comfy_baseline_factory=(lambda: JinaSDXLArtistLibraryAutoExtendTextEncode._encode_comfy_baseline(clip))
                if needs_baseline else None, force_recalculate=force_recalculate)
            for name in encoded_names:
                (recalculated if normalize_artist_name(name) in originally_present else added).append(name)
            baseline_created = baseline_created or needs_baseline
        else:
            missing = library.missing_names(names)
            for start in range(0, len(missing), int(artists_per_commit)):
                added.extend(library.ensure_artists(missing[start:start + int(artists_per_commit)], encode))
        report = (
            f"Library: {library.path}\nRequested unique artists: {len(names)}\nNew artists saved: {len(added)}\n"
            f"Artist entries recalculated: {len(recalculated)}\n"
            f"Already present: {len(names) - len(added)}\nTotal library artists: {len(library.entries)}\n"
            f"CLIP prompt format: {library.manifest.get('artist_format', '{name}')}\nStorage dtype: {library.embedding_dtype}\n"
            f"Library storage: {'main file (force recalculation)' if force_recalculate else library_storage}\n"
            f"ComfyUI baseline: {'stored in main safetensors' if library.clip_comfy_baseline is not None else 'not stored'}\n"
            f"CLIP {'used for new/recalculated artists or baseline' if added or recalculated or baseline_created else 'not needed'}; "
            "artists outside the requested list are preserved."
        )
        return {"ui": {"text": [report]}, "result": (library, report)}

