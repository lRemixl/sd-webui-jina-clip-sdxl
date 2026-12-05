import os
import json
import re
from pathlib import Path
from safetensors import safe_open, SafetensorError

from modules import paths


_known_paths = {kind: set() for kind in ('model', 'adapter', 'library', 'clip')}
_path_labels = {'model': 'Jina model', 'adapter': 'Adapter .safetensors',
                'library': 'Artist library .safetensors (keep its JSON and additions beside it)',
                'clip': 'Optional source SDXL .safetensors checkpoint for CLIP-L/G'}


def _clean(value):
    return str(value or '').strip().strip('"')


def _basename(value):
    # Metadata can come from a different OS or an older absolute-path PNG.
    return _clean(value).replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]


def _remember(path, kind):
    value = str(path.resolve())
    _known_paths[kind].add(value)
    return value


def metadata_name(value, kind):
    """Save a portable name, never a local directory, in shared image metadata."""
    value = _clean(value)
    if not value:
        return ''
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if kind == 'model' and re.fullmatch(r'[\w.-]+/[\w.-]+', value):
        return value  # Hugging Face organization/repository ID.
    # Serializing metadata must not access a drive or network share.
    _known_paths[kind].add(str(expanded))
    return _basename(value)


def _saved_paths(kind):
    """Include custom locations saved as UI defaults, even after a restart."""
    try:
        from modules import shared
        filename = shared.cmd_opts.ui_config_file
        settings = json.loads(Path(filename).read_text(encoding='utf-8-sig'))
        suffix = f'/{_path_labels[kind]}/value'
        return [value for key, value in settings.items() if key.endswith(suffix) and value]
    except (OSError, ValueError, TypeError, AttributeError, ImportError):
        return []


def _resolve_local(value, kind, roots, discover):
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    def exists(path):
        try:
            return path.is_dir() if kind == 'model' else path.is_file()
        except OSError:
            return False
    if exists(expanded):
        return _remember(expanded, kind)
    rooted = [root / expanded for root in roots]
    if '/' in value or '\\' in value:
        for candidate in rooted:
            if exists(candidate):
                return _remember(candidate, kind)
    if kind == 'model' and re.fullmatch(r'[\w.-]+/[\w.-]+', value):
        return None  # Do not substitute an unrelated folder for a remote ID.
    candidates = set(discover()) | _known_paths[kind] | set(_saved_paths(kind))
    candidates.update(str(candidate) for candidate in rooted if exists(candidate))
    matches = {str(Path(path).resolve()) for path in candidates
               if _basename(path).casefold() == _basename(value).casefold() and exists(Path(path))}
    if len(matches) > 1:
        raise ValueError(f'Ambiguous Jina {kind} name {_basename(value)!r}; select its full local path.')
    if matches:
        return _remember(Path(matches.pop()), kind)
    return None


def _models_dir():
    return Path(paths.models_path)


def _extension_dir():
    return Path(__file__).resolve().parents[1]


def _relative_or_absolute(path, root):
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def default_jina_model_path():
    models = find_jina_models()
    if models:
        return models[0]
    return "jinaai/jina-clip-v2"


def adapter_roots():
    return [
        _models_dir() / "llm_adapter",
        _models_dir() / "llm_adapters",
        _models_dir() / "LLM_Adapters",
        _models_dir() / "Jina_Adapters",
        _extension_dir() / "models" / "llm_adapter",
    ]


def jina_model_roots():
    return [
        _models_dir() / "text_encoder",
        _models_dir() / "llm",
        _models_dir() / "LLM",
        _models_dir() / "Jina",
        _extension_dir() / "models" / "LLM",
    ]


def find_adapters():
    found = []
    for root in adapter_roots():
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.safetensors")):
            try:
                with safe_open(str(path), framework='pt', device='cpu') as handle:
                    keys = handle.keys()
                    if any(key.startswith('layer_fusion.') for key in keys) and any(
                            key.startswith('mean_pooled_projection.') for key in keys):
                        found.append(str(path.resolve()))
            except (OSError, ValueError, SafetensorError):
                continue
    return sorted(set(found))


def _looks_like_hf_text_encoder(path):
    if not path.is_dir():
        return False
    markers = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors",
        "pytorch_model.bin",
    )
    return any((path / marker).exists() for marker in markers)


def find_jina_models():
    found = []
    seen = set()
    for root in jina_model_roots():
        if not root.exists():
            continue

        candidates = [root] if _looks_like_hf_text_encoder(root) else []
        candidates.extend(path for path in sorted(root.rglob("*")) if _looks_like_hf_text_encoder(path))

        for path in candidates:
            value = str(path.resolve())
            if value in seen:
                continue
            seen.add(value)
            found.append(value)

    return found


def default_adapter_path():
    adapters = find_adapters()
    return adapters[0] if adapters else ""


def resolve_jina_model_path(value):
    value = _clean(value)
    if not value:
        raise ValueError("Select or enter a Jina model folder or Hugging Face id.")

    return _resolve_local(value, 'model', jina_model_roots(), find_jina_models) or value


def resolve_adapter_path(value):
    value = _clean(value)
    if not value:
        raise ValueError("Select or enter a Jina adapter .safetensors path.")

    resolved = _resolve_local(value, 'adapter', adapter_roots(), find_adapters)
    if resolved:
        return resolved
    raise FileNotFoundError(f"Jina adapter not found: {value}")


def artist_library_roots():
    return [_models_dir() / "sdxl_artist_conditioning",
            _extension_dir() / "models" / "sdxl_artist_conditioning"]


def find_artist_libraries():
    found = set()
    for root in artist_library_roots():
        if root.exists():
            for path in sorted(root.rglob("*.safetensors")):
                if path.with_suffix(".json").is_file() and not any(part.endswith('.additions') for part in path.parts):
                    found.add(str(path.resolve()))
    return sorted(found)


def resolve_artist_library_path(value):
    value = _clean(value)
    if not value:
        raise ValueError('Select an artist conditioning library.')
    resolved = _resolve_local(value, 'library', artist_library_roots(), find_artist_libraries)
    if resolved:
        return resolved
    raise FileNotFoundError(f"Artist library not found: {value}")


def resolve_clip_source_path(value):
    value = _clean(value)
    if not value:
        return ''
    from modules import sd_models
    discover = lambda: [info.filename for info in sd_models.checkpoints_list.values()]
    resolved = _resolve_local(value, 'clip', [], discover)
    if resolved:
        return resolved
    info = sd_models.get_closet_checkpoint_match(value)
    if info is not None:
        return _remember(Path(info.filename), 'clip')
    raise FileNotFoundError(f'CLIP source checkpoint not found: {value}')
