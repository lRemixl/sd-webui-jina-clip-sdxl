import logging
import math
import json
import importlib
from pathlib import Path

import gradio as gr

from modules import scripts, shared

# Forge's Reload UI keeps imported extension packages in sys.modules. Migrate
# the encoder manager when its defaults or path handling change.
from jina_clip_sdxl import encoder as _loaded_encoder
if getattr(_loaded_encoder, 'ENCODER_REVISION', None) != 5:
    _loaded_encoder.manager.unload()
    for _module in ('adapter', 'conditioning_core', 'paths', 'encoder'):
        importlib.reload(importlib.import_module('jina_clip_sdxl.' + _module))

from jina_clip_sdxl.attention_override import apply_sage_override, restore_sage_override
from jina_clip_sdxl.encoder import JinaConfig, manager
from jina_clip_sdxl import runtime_audit
from jina_clip_sdxl import tdm
tdm = importlib.reload(tdm)
runtime_audit = importlib.reload(runtime_audit)
from jina_clip_sdxl import forge_patches as _forge_patches
importlib.reload(_forge_patches)
from jina_clip_sdxl.forge_patches import (
    install_global_patches,
    install_unet_mask_wrapper,
    patch_model_conditioning,
    patch_model_conditioning_error,
    restore_model_conditioning,
)
from jina_clip_sdxl.mugen_loader_patch import install_mugen_loader_patch
from jina_clip_sdxl.paths import (
    default_adapter_path,
    default_jina_model_path,
    find_adapters,
    find_jina_models,
    resolve_adapter_path,
    resolve_jina_model_path,
    find_artist_libraries,
    resolve_artist_library_path,
    resolve_clip_source_path,
    metadata_name,
)

logger = logging.getLogger("JinaCLIP-SDXL")

install_mugen_loader_patch()
runtime_audit.register_option()

WEIGHTING_CHOICES = ["Jina context-aware", "ComfyUI", "A111", "ComfyUI++", "skip"]


def _metadata_bool(value):
    if value is None or isinstance(value, bool):
        return value
    if str(value).casefold() in {'true', 'enabled', '1'}:
        return True
    if str(value).casefold() in {'false', 'disabled', '0'}:
        return False
    raise ValueError(f'Invalid Jina boolean setting: {value!r}')


def _paste_path(params, key, resolver, discover=None):
    value = params.get(key)
    if value is None:
        return None
    if value:
        try:
            value = resolver(value)
        except (OSError, ValueError):
            logger.warning('Could not resolve %s from image metadata: %s. Select the local file.', key, value)
    # Forge casts plain return values to the control's initial value type. A
    # cleared dropdown can be None, so that cast silently drops a new filename.
    # Update choices and value together, bypassing that cast. generic_update is
    # understood by both Forge's API infotext reader and Gradio's UI reader.
    update = {'__type__': 'generic_update', 'value': value}
    if discover is not None:
        choices = discover()
        if value and value not in choices:
            choices = [value] + choices
        update.update(choices=choices, value=value or None)
    return update


def _clear_conditioning_caches(p):
    p.clear_prompt_cache()
    for name in ('cached_hr_c', 'cached_hr_uc'):
        if hasattr(p, name):
            setattr(p, name, [None, None, None])
            setattr(type(p), name, [None, None, None])


def _canonical_weighting_mode(value):
    return {'comfy': 'ComfyUI', 'A1111': 'A111', 'comfy++': 'ComfyUI++',
            'jina_context': 'Jina context-aware'}.get(value, value)


def _default_weighting_mode(is_img2img):
    default = 'Jina context-aware'
    filename = getattr(getattr(shared, 'cmd_opts', None), 'ui_config_file', None)
    if filename:
        try:
            settings = json.loads(Path(filename).read_text(encoding='utf-8-sig'))
            tab = 'img2img' if is_img2img else 'txt2img'
            value = _canonical_weighting_mode(settings.get(
                f'customscript/jina_clip_sdxl.py/{tab}/Prompt weighting/value', default))
            if value in WEIGHTING_CHOICES:
                return value
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    return default


def _feature_args(args):
    names = ('conditioning_mode', 'artist_library_path', 'artist_low_ram', 'clip_weighting_mode',
             'auto_add_artists', 'library_storage', 'clip_source', 'prompt_normalization',
             'original_width', 'original_height', 'crop_left', 'crop_top', 'target_width', 'target_height',
             'original_size_scale')
    features = dict(zip(names, args[17:]))
    if features.get('conditioning_mode') == 'Artist library':
        features['artist_library_path'] = resolve_artist_library_path(features.get('artist_library_path'))
        if features.get('clip_weighting_mode') == 'ComfyUI++':
            raise ValueError('Artist libraries support A111 or ComfyUI weighting; ComfyUI++ requires Live CLIP spans.')
    else:
        features['artist_library_path'] = ''
    for name in names[8:14]:
        if name in features:
            features[name] = int(features[name])
    if 'original_size_scale' in features:
        scale = float(features['original_size_scale'])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Original size multiplier must be a finite number greater than zero.')
        features['original_size_scale'] = scale
    return features


def _refresh_icon(selector, discover, tooltip):
    button = gr.Button('\U0001f504', size='sm', scale=0, min_width=32, elem_classes=['tool'])
    button.webui_tooltip = tooltip
    button.click(lambda: gr.update(choices=discover()), outputs=[selector])
    return button


def _extract_artists(source, text, path, recursive, extraction, marker, regex):
    from jina_clip_sdxl.artist_library_tools import SDXLArtistNamesFromText
    try:
        result = SDXLArtistNamesFromText().extract(source, text, path, recursive, extraction, marker, regex)['result']
        return result[0], result[2]
    except Exception as error:
        logger.exception('Artist extraction failed')
        return text, f'Extraction failed: {error}'


def _build_library(artists, name, template, dtype, batch_size, commit_size, clip_source,
                   storage, save_baseline, recalculate):
    from modules.call_queue import queue_lock
    from jina_clip_sdxl.artist_library_tools import SDXLArtistConditioningLibraryBuild
    try:
        with queue_lock:
            builder = SDXLArtistConditioningLibraryBuild()
            kwargs = dict(artists=artists, library_name=name, artist_prompt_format=template,
                          storage_dtype=dtype, clip_batch_size=int(batch_size), artists_per_commit=int(commit_size),
                          library_storage=storage, save_comfyui_baseline=save_baseline,
                          force_recalculate=recalculate)
            clip = manager.get_clip(shared.sd_model, resolve_clip_source_path(clip_source)) if builder.check_lazy_status(**kwargs) else None
            library, report = builder.build(clip=clip, **kwargs)['result']
            return gr.update(choices=find_artist_libraries(), value=library.path), report
    except Exception as error:
        logger.exception('Artist library build failed')
        return gr.update(), f'Build failed: {error}'


def _unload_models():
    from modules.call_queue import queue_lock
    with queue_lock:
        manager.unload()
    return 'Encoder references and conditioning caches cleared. Models reload on the next generation.'


def _is_mugen_like(model):
    if model is None:
        return False
    if model.__class__.__name__.lower() == "mugen":
        return True
    return bool(getattr(model, "is_sdxl", False) and hasattr(model, "embedder"))


def _build_config(
    model_id,
    adapter_path,
    adapter_version,
    device_name,
    dtype_name,
    max_length,
    padding_mode,
    weighting_mode,
    adapter_seq_len,
    attn_pooling,
    use_positional,
    format_tags,
    cross_attention_mask,
    local_files_only,
    convert_legacy_mha,
    **features,
):
    return JinaConfig(
        model_id=resolve_jina_model_path(model_id),
        adapter_path=resolve_adapter_path(adapter_path),
        adapter_version="v3",
        device_name=device_name,
        dtype_name=dtype_name,
        max_length=int(max_length),
        padding_mode=padding_mode,
        weighting_mode=_canonical_weighting_mode(weighting_mode),
        format_tags=bool(format_tags),
        cross_attention_mask=bool(cross_attention_mask),
        local_files_only=bool(local_files_only),
        **dict(features, clip_source=resolve_clip_source_path(features.get('clip_source', ''))),
    )


class JinaClipSDXLScript(scripts.Script):
    sorting_priority = 20

    def title(self):
        return "Jina CLIP v2 SDXL Adapter (V3)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion("Jina CLIP v2 SDXL Adapter (V3)", open=False):
            enabled = gr.Checkbox(False, label="Enabled")
            sampling_preset = gr.Dropdown(choices=tdm.PRESETS, value=tdm.STANDARD,
                label="Sampling preset",
                info="TDM applies the fixed 6-step sigma schedule, bypassing Shift. Load your turbo LoRA normally in Forge and set Euler / CFG 1 yourself, including hires CFG when used. img2img/hires use a schedule suffix for partial denoising.")
            # Retain the retired selector's API position; ignore stale saved values.
            tdm_lora = gr.State(None)
            model_choices = find_jina_models()
            model_default = default_jina_model_path()
            if model_default and model_default not in model_choices:
                model_choices = [model_default] + model_choices
            adapter_choices = find_adapters()
            adapter_default = default_adapter_path()
            if adapter_default and adapter_default not in adapter_choices:
                adapter_choices = [adapter_default] + adapter_choices

            with gr.Row():
                model_id = gr.Dropdown(
                    label="Jina model", choices=model_choices, value=model_default, allow_custom_value=True)
                _refresh_icon(model_id, find_jina_models, 'Refresh Jina model folders')
            with gr.Row():
                adapter_path = gr.Dropdown(
                    label="Adapter .safetensors", choices=adapter_choices, value=adapter_default,
                    allow_custom_value=True)
                _refresh_icon(adapter_path, find_adapters, 'Refresh adapter files')
            # Keep old script argument positions without exposing obsolete controls.
            adapter_version = gr.State("v3")
            adapter_seq_len = gr.State(1078)
            attn_pooling = gr.State(True)
            use_positional = gr.State(False)
            convert_legacy_mha = gr.State(False)
            with gr.Row():
                device_name = gr.Dropdown(
                    label="Device",
                    choices=["auto", "cuda:0", "cuda:1", "cpu"],
                    value="auto",
                )
                dtype_name = gr.Dropdown(
                    label="Jina CLIP v2 dtype",
                    info="Precision of the Jina text model. The SDXL adapter always runs in FP32.",
                    choices=["auto", "bf16", "fp16", "fp32"],
                    value="auto",
                )
                max_length = gr.Dropdown(
                    label="Tokenizer max length",
                    choices=["512", "1024"],
                    value="1024",
                )
            with gr.Row():
                padding_mode = gr.Dropdown(
                    label="Padding",
                    choices=["none", "Nearest-77", "539", "1078"],
                    value="Nearest-77",
                )
                weighting_mode = gr.Dropdown(
                    label="Prompt weighting",
                    choices=WEIGHTING_CHOICES,
                    value=_default_weighting_mode(is_img2img),
                )
            with gr.Row():
                format_tags = gr.Checkbox(True, label="Format @ tags")
            with gr.Row():
                cross_attention_mask = gr.Checkbox(True, label="Cross-attention padding mask")
                sage_attention_override = gr.Dropdown(
                    label="SageAttention override",
                    choices=["off", "fp16_triton"],
                    value="off",
                )
                local_files_only = gr.Checkbox(False, label="Local files only")

            with gr.Accordion("Artist library / selective CLIP", open=False):
                conditioning_mode = gr.Dropdown(
                    choices=["Jina only", "Artist library", "Live CLIP spans"], value="Jina only",
                    label="Conditioning mode")
                with gr.Row():
                    artist_library_path = gr.Dropdown(
                        choices=find_artist_libraries(), value="", allow_custom_value=True,
                        label="Artist library .safetensors (keep its JSON and additions beside it)")
                    _refresh_icon(artist_library_path, find_artist_libraries, 'Refresh artist libraries')
                with gr.Row():
                    unload = gr.Button("Unload encoders / clear caches")
                    artist_low_ram = gr.Checkbox(False, label="Stream artist rows (low RAM)")
                    auto_add_artists = gr.Checkbox(False, label="Auto-add missing artists")
                with gr.Row():
                    clip_weighting_mode = gr.Dropdown(choices=["A111", "ComfyUI", "ComfyUI++"],
                                                     value="A111", label="Artist / live CLIP weighting")
                    library_storage = gr.Dropdown(choices=["sidecar", "main file"], value="main file",
                                                  label="Save artist additions to")
                clip_source = gr.Textbox(value="", label="Optional source SDXL .safetensors checkpoint for CLIP-L/G",
                    info="Blank uses the loaded checkpoint's CLIP. Existing library artists need no CLIP; a stored baseline supports ComfyUI artist weights.")
                gr.Markdown("Library: `a portrait, <(artist one:1.2), artist two>`. With auto-add, `<,>` inserts literal CLIP comma rows. "
                            "Live CLIP: `a portrait, <(Claude Monet:1.2)>`; `()` uses the selected Jina mode and `[]` uses context-aware weights. "
                            "Choose ComfyUI, A111 or ComfyUI++ for live CLIP's Jina weighting. Jina always supplies pooled conditioning.")

            with gr.Accordion("Prompt normalization / SDXL size conditioning", open=False):
                prompt_normalization = gr.Dropdown(choices=["training-compatible edges", "literal"],
                    value="training-compatible edges", label="Prompt normalization")
                original_size_scale = gr.Number(value=2.0, precision=2, minimum=0.01,
                    label="Original size multiplier (x)",
                    info="x2.0 passes original width/height = target width/height × 2.0. Target follows generation size.")
                with gr.Accordion("Manual size / crop overrides", open=False):
                    with gr.Row():
                        original_width = gr.Number(value=0, precision=0, minimum=0, label="Original width (0 = target width × multiplier)")
                        original_height = gr.Number(value=0, precision=0, minimum=0, label="Original height (0 = target height × multiplier)")
                    with gr.Row():
                        crop_left = gr.Number(value=-1, precision=0, minimum=-1, label="Crop left (-1 = Forge setting)")
                        crop_top = gr.Number(value=-1, precision=0, minimum=-1, label="Crop top (-1 = Forge setting)")
                    with gr.Row():
                        target_width = gr.Number(value=0, precision=0, minimum=0, label="Target width (0 = generation width)")
                        target_height = gr.Number(value=0, precision=0, minimum=0, label="Target height (0 = generation height)")

            with gr.Accordion("Build / extend artist library", open=False):
                gr.Markdown("Uses the CLIP source above. Existing libraries retain their prompt format and dtype. "
                            "Use the same source CLIP weights as the original exporter.")
                artist_list = gr.Textbox(value="", lines=4, label="Artist names (comma/newline list; quote names containing commas)")
                with gr.Row():
                    extraction_source = gr.Dropdown(choices=["text / upload", "text file path", "caption directory"],
                        value="text / upload", label="Extract from")
                    extraction_path = gr.Textbox(value="", label="Server text file / caption directory")
                    recursive = gr.Checkbox(True, label="Include subdirectories")
                with gr.Row():
                    extraction = gr.Dropdown(choices=["plain artist list", "marker format", "regex"],
                        value="plain artist list", label="Extraction rule")
                    artist_marker = gr.Textbox(value="@ {artist}", label="Caption marker")
                    artist_regex = gr.Textbox(value=r"@\s*(?P<artist>[^,\r\n]+)", label="Artist regex")
                extract = gr.Button("Extract artist names")
                with gr.Row():
                    library_name = gr.Textbox(value="my_artists.safetensors", label="Build target (filename or absolute path)")
                    artist_prompt_format = gr.Textbox(value="{artist}", label="CLIP artist prompt format (new library)")
                    storage_dtype = gr.Dropdown(choices=["fp16", "bf16", "fp32"], value="fp16", label="Storage dtype")
                with gr.Row():
                    clip_batch_size = gr.Number(value=16, precision=0, minimum=1, maximum=128, label="CLIP batch size")
                    artists_per_commit = gr.Number(value=128, precision=0, minimum=1, maximum=4096, label="Artists per commit")
                    save_baseline = gr.Checkbox(False, label="Save ComfyUI baseline")
                    force_recalculate = gr.Checkbox(False, label="Recalculate requested artists / baseline")
                build = gr.Button("Build / extend library")
                report = gr.Textbox(value="", lines=8, label="Library report", interactive=False)
                unload.click(_unload_models, outputs=[report])
                extract.click(_extract_artists,
                    inputs=[extraction_source, artist_list, extraction_path, recursive, extraction, artist_marker, artist_regex],
                    outputs=[artist_list, report])
                build.click(_build_library,
                    inputs=[artist_list, library_name, artist_prompt_format, storage_dtype, clip_batch_size,
                            artists_per_commit, clip_source, library_storage, save_baseline, force_recalculate],
                    outputs=[artist_library_path, report])

        self.infotext_fields = [
            (enabled, lambda params: _metadata_bool(params.get("Jina CLIP v2", "disabled"))),
            (model_id, lambda params: _paste_path(params, "Jina model", resolve_jina_model_path, find_jina_models)),
            (adapter_path, lambda params: _paste_path(params, "Jina adapter", resolve_adapter_path, find_adapters)),
            (padding_mode, "Jina padding"),
            (weighting_mode, lambda params: _canonical_weighting_mode(params.get("Jina weighting"))),
            (sage_attention_override, lambda params: params.get("Jina SageAttention override", "off")),
            (conditioning_mode, "Jina conditioning mode"),
            (artist_library_path, lambda params: _paste_path(params, "Jina artist library", resolve_artist_library_path, find_artist_libraries)),
            (clip_weighting_mode, "Jina CLIP weighting"),
            (auto_add_artists, lambda params: _metadata_bool(params.get("Jina auto-add artists"))),
            (artist_low_ram, lambda params: _metadata_bool(params.get("Jina artist low RAM"))),
            (library_storage, "Jina library storage"),
            (clip_source, lambda params: _paste_path(params, "Jina CLIP source", resolve_clip_source_path)),
            (prompt_normalization, "Jina normalization"),
            (format_tags, lambda params: _metadata_bool(params.get("Jina format tags"))),
            (cross_attention_mask, lambda params: _metadata_bool(params.get("Jina padding mask"))),
            (max_length, "Jina max length"),
            (device_name, "Jina device"),
            (dtype_name, "Jina dtype"),
            (local_files_only, lambda params: _metadata_bool(params.get("Jina local files only"))),
            (original_width, "Jina original width"),
            (original_height, "Jina original height"),
            (crop_left, "Jina crop left"),
            (crop_top, "Jina crop top"),
            (target_width, "Jina target width"),
            (target_height, "Jina target height"),
            (original_size_scale, "Jina original size multiplier"),
            (sampling_preset, lambda params: params.get("Jina sampling preset", tdm.STANDARD)),
        ]

        return [
            enabled,
            model_id,
            adapter_path,
            adapter_version,
            device_name,
            dtype_name,
            max_length,
            padding_mode,
            weighting_mode,
            adapter_seq_len,
            attn_pooling,
            use_positional,
            format_tags,
            cross_attention_mask,
            sage_attention_override,
            local_files_only,
            convert_legacy_mha,
            conditioning_mode, artist_library_path, artist_low_ram, clip_weighting_mode,
            auto_add_artists, library_storage, clip_source, prompt_normalization,
            original_width, original_height, crop_left, crop_top, target_width, target_height,
            original_size_scale,
            sampling_preset,
            tdm_lora,
        ]

    def _activate(self, p, *args):
        try:
            return self._activate_impl(p, *args)
        except Exception as error:
            if args and bool(args[0]):
                _clear_conditioning_caches(p)
                patch_model_conditioning_error(shared.sd_model, error)
            raise

    def _activate_impl(self, p, *args):
        enabled = bool(args[0])
        model = shared.sd_model

        if not enabled:
            restore_model_conditioning(model)
            restore_sage_override()
            return None

        if not _is_mugen_like(model):
            raise RuntimeError("Jina CLIP v2 SDXL Adapter expects a loaded Mugen/SDXL-like checkpoint.")

        cfg = _build_config(
            model_id=args[1],
            adapter_path=args[2],
            adapter_version=args[3],
            device_name=args[4],
            dtype_name=args[5],
            max_length=args[6],
            padding_mode=args[7],
            weighting_mode=args[8],
            adapter_seq_len=args[9],
            attn_pooling=args[10],
            use_positional=args[11],
            format_tags=args[12],
            cross_attention_mask=args[13],
            local_files_only=args[15],
            convert_legacy_mha=args[16],
            **_feature_args(args),
        )
        if not cfg.model_id:
            raise ValueError("Enter a Jina model path or Hugging Face id.")
        runtime_audit.begin(p, cfg)

        sage_attention_override = args[14]
        apply_sage_override(sage_attention_override)
        install_global_patches()
        patch_model_conditioning(model, cfg, manager)
        install_unet_mask_wrapper(getattr(model.forge_objects, "unet", None))
        install_unet_mask_wrapper(getattr(model.forge_objects_after_applying_lora, "unet", None))

        # Forge clears only first-pass caches here. Its persistent hires caches
        # otherwise survive changes to Jina weights, libraries, and size controls.
        _clear_conditioning_caches(p)
        p.extra_generation_params["Jina CLIP v2"] = "enabled"
        p.extra_generation_params["Jina model"] = metadata_name(cfg.model_id, 'model')
        p.extra_generation_params["Jina adapter"] = metadata_name(cfg.adapter_path, 'adapter')
        p.extra_generation_params["Jina adapter version"] = cfg.adapter_version.upper()
        p.extra_generation_params["Jina padding"] = cfg.padding_mode
        p.extra_generation_params["Jina weighting"] = cfg.weighting_mode
        p.extra_generation_params['Jina sampling preset'] = tdm.TDM_PRESET if tdm.selected(args) else tdm.STANDARD
        p.extra_generation_params.update({
            "Jina conditioning mode": cfg.conditioning_mode,
            "Jina artist library": metadata_name(cfg.artist_library_path, 'library'),
            "Jina CLIP weighting": cfg.clip_weighting_mode,
            "Jina auto-add artists": cfg.auto_add_artists,
            "Jina artist low RAM": cfg.artist_low_ram,
            "Jina library storage": cfg.library_storage,
            "Jina CLIP source": metadata_name(cfg.clip_source, 'clip'),
            "Jina normalization": cfg.prompt_normalization,
            "Jina format tags": cfg.format_tags,
            "Jina padding mask": cfg.cross_attention_mask,
            "Jina max length": cfg.max_length,
            "Jina device": cfg.device_name,
            "Jina dtype": cfg.dtype_name,
            "Jina local files only": cfg.local_files_only,
            "Jina original width": cfg.original_width, "Jina original height": cfg.original_height,
            "Jina crop left": cfg.crop_left, "Jina crop top": cfg.crop_top,
            "Jina target width": cfg.target_width, "Jina target height": cfg.target_height,
            "Jina original size multiplier": cfg.original_size_scale,
        })
        p.extra_generation_params["Jina SageAttention override"] = sage_attention_override
        return cfg

    def before_process(self, p, *args):
        if tdm.selected(args):
            tdm.prepare(p)
        # The API defaults this to None; Forge's hires module switcher expects
        # a list. Match the UI's default and keep Mugen's selected FLUX.2 VAE.
        if args and bool(args[0]) and getattr(p, 'enable_hr', False) and getattr(p, 'hr_additional_modules', None) is None:
            p.hr_additional_modules = ['Use same choices']

    def process(self, p, *args):
        self._activate(p, *args)

    def process_batch(self, p, *args, **kwargs):
        cfg = self._activate(p, *args)
        if cfg is not None:
            setattr(p, "_jina_clip_sdxl_cfg", cfg)

    def process_before_every_sampling(self, p, *args, **kwargs):
        if not bool(args[0]):
            return
        model = shared.sd_model
        if model is None:
            return
        install_unet_mask_wrapper(getattr(model.forge_objects, "unet", None))
        install_unet_mask_wrapper(getattr(model.forge_objects_after_applying_lora, "unet", None))

    def postprocess(self, p, processed, *args):
        runtime_audit.finish(p, processed)
        model = shared.sd_model
        restore_model_conditioning(model)
        restore_sage_override()
