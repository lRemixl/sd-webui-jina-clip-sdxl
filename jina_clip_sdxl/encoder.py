import gc
import logging
import math
import os
import re
from contextlib import ExitStack
from collections import OrderedDict
from types import SimpleNamespace
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from backend import memory_management
from modules.shared import opts

from .conditioning_core import (
    JinaSDXLTextEncode, JinaSDXLHybridClipTextEncode,
    JinaSDXLArtistLibraryTextEncode, JinaSDXLArtistLibraryAutoExtendTextEncode,
)
from .artist_conditioning import SDXLArtistConditioningLibrary
from .forge_clip import from_engine, from_sdxl_checkpoint
from .paths import metadata_name
from . import runtime_audit
from .adapter import JinaToSDXLAdapterV3, build_adapter
from .compat import (
    ensure_flash_attn_bypass,
    ensure_legacy_clip_symbols,
    force_local_files_only_for_transformers,
    ignore_none_code_revision_for_auto_model_from_config,
    pretrained_dtype_kwargs,
    repair_jina_clip_nonpersistent_buffers,
    validate_jina_tokenizer,
)

logger = logging.getLogger("JinaCLIP-SDXL")
ENCODER_REVISION = 5


def dtype_from_name(name, device=None):
    name = (name or "auto").lower()
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if device is None:
        device = memory_management.text_encoder_device()
    if torch.device(device).type == "cpu":
        return torch.float32
    dtype = memory_management.text_encoder_dtype(device)
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return dtype
    return torch.bfloat16


def device_from_name(name):
    name = (name or "auto").lower()
    if name == "auto":
        return memory_management.text_encoder_device()
    return torch.device(name)


def _sequence_tensor(output):
    if hasattr(output, "last_hidden_state"):
        output = output.last_hidden_state
    elif isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise RuntimeError("Jina's text transformer did not return a tensor sequence.")
    return output


def _restore_sequence(state, attention_mask, label):
    """Restore Jina implementations that emit only valid tokens to [B, L, D]."""
    while state.ndim > 3 and state.shape[0] == 1:
        state = state.squeeze(0)
    batch, sequence = attention_mask.shape
    if state.ndim == 3:
        if tuple(state.shape[:2]) != (batch, sequence):
            raise RuntimeError(f"{label} has shape {tuple(state.shape)}, expected [{batch}, {sequence}, D].")
        return state
    if state.ndim != 2:
        raise RuntimeError(f"{label} must be [B, L, D] or [valid_tokens, D], got {tuple(state.shape)}.")
    if state.shape[0] == batch * sequence:
        return state.reshape(batch, sequence, state.shape[-1])
    valid = attention_mask.to(device=state.device, dtype=torch.bool)
    if state.shape[0] != int(valid.sum().item()):
        raise RuntimeError(f"{label} cannot be restored from the supplied attention mask.")
    restored = state.new_zeros(batch, sequence, state.shape[-1])
    restored[valid] = state
    return restored


class JinaStates:
    selected_layers = JinaToSDXLAdapterV3.required_hidden_state_layers

    def __init__(self, model_id, device, dtype, max_length=1024, local_files_only=False):
        from transformers import AutoModel, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_length = int(max_length)

        with ExitStack() as load_context:
            load_context.enter_context(ignore_none_code_revision_for_auto_model_from_config())
            if local_files_only:
                load_context.enter_context(force_local_files_only_for_transformers())

            logger.info("Loading Jina tokenizer from %s", model_id)
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=local_files_only,
                # V2 and V3 adapters were trained with the original Jina
                # XLM-R token boundaries, not Transformers' Mistral repair.
                fix_mistral_regex=False,
            )
            validate_jina_tokenizer(self.tokenizer)

            logger.info("Loading Jina CLIP v2 from %s", model_id)
            ensure_flash_attn_bypass()
            ensure_legacy_clip_symbols()
            self.model = AutoModel.from_pretrained(
                model_id,
                low_cpu_mem_usage=False,
                trust_remote_code=True,
                local_files_only=local_files_only,
                **pretrained_dtype_kwargs(dtype),
            )
        buffer_repairs = repair_jina_clip_nonpersistent_buffers(self.model)
        if buffer_repairs["repaired"]:
            logger.info("Repaired %d Jina non-persistent buffers after loading", buffer_repairs["repaired"])
        self.model.to(self.device)

        if hasattr(self.model, "vision_model"):
            del self.model.vision_model
            memory_management.soft_empty_cache()

        self.model.eval()
        self.model.requires_grad_(False)

        self.hidden_states_cache = None
        self.selected_state_cache = [None] * len(self.selected_layers)
        self.encoder_module, self.layer_list = self._find_text_encoder_module()
        self.encoder_module.register_forward_hook(self._forward_hook)
        for cache_index, layer_number in enumerate(self.selected_layers):
            def layer_hook(_module, _args, output, cache_index=cache_index):
                self.selected_state_cache[cache_index] = _sequence_tensor(output)

            self.layer_list[layer_number - 1].register_forward_hook(layer_hook)
        logger.info("Attached Jina hidden-state hook to %s", self.encoder_module.__class__.__name__)

    def _find_text_encoder_module(self):
        for name, module in self.model.named_modules():
            if "vision" in name.lower():
                continue

            for attr in ("layer", "layers", "block", "blocks"):
                layer_list = getattr(module, attr, None)
                if isinstance(layer_list, torch.nn.ModuleList) and len(layer_list) >= self.selected_layers[-1]:
                    return module, layer_list

        raise RuntimeError("Could not locate Jina CLIP v2's 24-layer text transformer.")

    def _forward_hook(self, module, args, output):
        self.hidden_states_cache = _sequence_tensor(output)

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        self.model.to(device=self.device, dtype=self.dtype)
        return self

    def mean_pooling(self, hidden_states, attention_mask):
        hidden_states_f32 = hidden_states.to(torch.float32)
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states_f32.size()).float()
        sum_embeddings = torch.sum(hidden_states_f32 * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return (sum_embeddings / sum_mask).to(self.dtype)

    @torch.inference_mode()
    def run(self, input_ids, attention_mask, output_dtype=torch.float32):
        self.hidden_states_cache = None
        self.selected_state_cache = [None] * len(self.selected_layers)
        try:
            if hasattr(self.model, "get_text_features"):
                pooled = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            else:
                out = self.model.text_model(input_ids=input_ids, attention_mask=attention_mask)
                if hasattr(out, "text_embeds"):
                    pooled = out.text_embeds
                elif hasattr(out, "pooler_output"):
                    pooled = out.pooler_output
                elif isinstance(out, tuple):
                    pooled = out[1] if len(out) > 1 else out[0]
                else:
                    pooled = out

            if self.hidden_states_cache is None or any(state is None for state in self.selected_state_cache):
                raise RuntimeError("Jina hooks did not capture h8, h16, h24, and the final text state.")

            final_state = _restore_sequence(
                self.hidden_states_cache,
                attention_mask,
                "Jina final text state",
            )
            selected = torch.stack(
                [
                    _restore_sequence(state, attention_mask, f"Jina text layer h{layer}")
                    for layer, state in zip(self.selected_layers, self.selected_state_cache)
                ],
                dim=1,
            )
            # Training uses the encoder's final normalized state for h24.
            selected = torch.cat([selected[:, :-1], final_state.unsqueeze(1)], dim=1)
            if not isinstance(pooled, torch.Tensor) or pooled.ndim != 2:
                pooled = self.mean_pooling(final_state, attention_mask)

            return (
                final_state.clone().to(output_dtype),
                selected.clone().to(output_dtype),
                pooled.clone().to(output_dtype),
            )
        finally:
            self.hidden_states_cache = None
            self.selected_state_cache = [None] * len(self.selected_layers)


    def _reset_state_cache(self):
        self.hidden_states_cache = None
        self.selected_state_cache = [None] * len(self.selected_layers)

    def _collect_state_cache(self, attention_mask, pooled):
        if self.hidden_states_cache is None or any(s is None for s in self.selected_state_cache):
            raise RuntimeError("Jina hooks did not capture h8, h16, h24, and the final text state.")
        final = _restore_sequence(self.hidden_states_cache, attention_mask, "Jina final text state")
        selected = torch.stack([_restore_sequence(s, attention_mask, f"Jina h{layer}")
                                for layer, s in zip(self.selected_layers, self.selected_state_cache)], dim=1)
        selected = torch.cat([selected[:, :-1], final.unsqueeze(1)], dim=1)
        return final, selected, pooled

    def encode(self, input_ids, attention_mask):
        return self.run(input_ids, attention_mask)

    def make_position_ids(self, input_ids):
        """Reproduce Jina XLM-R's positions before counterfactual masking."""
        text_encoder = getattr(self.model, "text_model", None)
        transformer = getattr(text_encoder, "transformer", None)
        embeddings = getattr(transformer, "embeddings", None)
        word_embeddings = getattr(embeddings, "word_embeddings", None)
        padding_idx = getattr(word_embeddings, "padding_idx", None)
        if padding_idx is None:
            padding_idx = getattr(self.tokenizer, "pad_token_id", None)
        if padding_idx is None:
            raise RuntimeError("Cannot preserve Jina positions because its padding token is unknown.")
        non_padding = input_ids.ne(int(padding_idx)).to(dtype=torch.long)
        positions = torch.cumsum(non_padding, dim=1) * non_padding
        return positions + int(padding_idx)

    def encode_position_preserving(self, input_ids, attention_mask, position_ids):
        """Encode a token-masked counterfactual without moving later tokens.

        jina-clip-v2's public get_text_features method derives its mask and its
        XLM-R position IDs from input_ids. Calling the inner text transformer is
        necessary when an internal span is replaced by padding: the span must be
        excluded from attention while every later token retains its original
        position ID.
        """
        parameter = next(self.model.parameters())
        input_ids = input_ids.to(parameter.device)
        attention_mask = attention_mask.to(parameter.device)
        position_ids = position_ids.to(device=parameter.device, dtype=torch.long)
        if position_ids.shape != input_ids.shape:
            raise ValueError(
                f"Jina position IDs have shape {tuple(position_ids.shape)}, expected {tuple(input_ids.shape)}."
            )

        text_encoder = getattr(self.model, "text_model", None)
        transformer = getattr(text_encoder, "transformer", None)
        pooler = getattr(text_encoder, "pooler", None)
        projection = getattr(text_encoder, "proj", None)
        text_projection = getattr(self.model, "text_projection", None)
        if transformer is None or pooler is None or projection is None or text_projection is None:
            raise RuntimeError(
                "This jina-clip-v2 implementation does not expose the inner text transformer, "
                "pooler, and projections needed for position-preserving prompt weighting."
            )

        self._reset_state_cache()
        try:
            output = transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
            )
            pooled = text_projection(projection(pooler(output, attention_mask)))
            return self._collect_state_cache(attention_mask, pooled)
        finally:
            self._reset_state_cache()

def format_artist_tags(text):
    pattern = r"(^|,|\n)\s*(@[^,\.\n]+)"
    extracted_tags = []

    def extract_tag(match):
        prefix = match.group(1)
        tag_content = re.sub(r"\s+", " ", match.group(2).strip())
        extracted_tags.append(re.sub(r"^@\s*", "@ ", tag_content))
        return "\n" if prefix == "\n" else ""

    clean_string = re.sub(pattern, extract_tag, text)
    clean_string = re.sub(r"(,\s*){2,}", ", ", clean_string)
    clean_string = re.sub(r"(^|\n)[ \t,]+", r"\1", clean_string)
    clean_string = re.sub(r"[ \t,]+($|\n)", r"\1", clean_string)

    if not extracted_tags:
        return text
    prefix = ", ".join(extracted_tags)
    return prefix + (", " + clean_string if clean_string else "")


def file_signature(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True)
class JinaConfig:
    model_id: str
    adapter_path: str
    adapter_version: str = "v3"
    device_name: str = "auto"
    dtype_name: str = "auto"
    max_length: int = 1024
    padding_mode: str = "Nearest-77"
    weighting_mode: str = "Jina context-aware"
    format_tags: bool = True
    cross_attention_mask: bool = False
    local_files_only: bool = False
    prompt_normalization: str = "training-compatible edges"
    conditioning_mode: str = "Jina only"
    artist_library_path: str = ""
    artist_low_ram: bool = False
    clip_weighting_mode: str = "A111"
    auto_add_artists: bool = False
    library_storage: str = "main file"
    clip_source: str = ""
    original_width: int = 0
    original_height: int = 0
    crop_left: int = -1
    crop_top: int = -1
    target_width: int = 0
    target_height: int = 0
    original_size_scale: float = 2.0


class JinaConditioningManager:
    def __init__(self):
        self.jina = None
        self.jina_key = None
        self.adapter = None
        self.adapter_key = None
        self.library = None
        self.library_key = None
        self.clip = None
        self.clip_key = None
        self._encoders = {
            "Jina only": JinaSDXLTextEncode(),
            "Live CLIP spans": JinaSDXLHybridClipTextEncode(),
            "Artist library": JinaSDXLArtistLibraryTextEncode(),
            "Auto-add": JinaSDXLArtistLibraryAutoExtendTextEncode(),
        }
        self._cache = OrderedDict()
        self._cache_bytes = 0

    def unload(self):
        unload_model = getattr(memory_management, 'unload_model', None)
        if callable(unload_model):
            for model in (self.jina, self.adapter):
                patcher = getattr(model, 'patcher', None)
                if patcher is not None:
                    unload_model(patcher)
            if self.clip is not None and self.clip_key and self.clip_key[0] != 'native':
                unload_model(self.clip.patcher)
        self.jina = None
        self.jina_key = None
        self.adapter = None
        self.adapter_key = None
        self.library = self.library_key = None
        self.clip = self.clip_key = None
        self._cache.clear()
        self._cache_bytes = 0
        for encoder in self._encoders.values():
            if hasattr(encoder, '_comma_context_cache'):
                del encoder._comma_context_cache
        gc.collect()
        memory_management.soft_empty_cache()

    def _load_jina(self, cfg):
        device = device_from_name(cfg.device_name)
        dtype = dtype_from_name(cfg.dtype_name, device)
        model_id = os.path.expandvars(os.path.expanduser(cfg.model_id))
        key = (model_id, str(device), str(dtype), int(cfg.max_length), bool(cfg.local_files_only))

        if self.jina is None or self.jina_key != key:
            self.jina = None
            gc.collect()
            memory_management.soft_empty_cache()
            self.jina = JinaStates(
                model_id=model_id,
                device=memory_management.cpu,
                dtype=dtype,
                max_length=cfg.max_length,
                local_files_only=cfg.local_files_only,
            )
            from backend.patcher.base import ModelPatcher
            self.jina.patcher = ModelPatcher(self.jina.model, load_device=device,
                                            offload_device=memory_management.cpu)
            self.jina_key = key

        return self.jina

    def _load_adapter(self, cfg):
        adapter_path = str(Path(os.path.expandvars(os.path.expanduser(cfg.adapter_path))))
        device = device_from_name(cfg.device_name)
        key = (adapter_path, file_signature(adapter_path), str(device), "v3")

        if self.adapter is not None and self.adapter_key == key:
            return self.adapter

        logger.info("Loading Jina SDXL adapter from %s", adapter_path)
        checkpoint = load_file(adapter_path, device="cpu")
        adapter, detected_version, _, _ = build_adapter(checkpoint, requested_version="v3")
        adapter.to(dtype=torch.float32)
        adapter.eval()
        adapter.requires_grad_(False)
        logger.info("Loaded Jina SDXL adapter architecture %s", detected_version.upper())

        from backend.patcher.base import ModelPatcher
        adapter.patcher = ModelPatcher(adapter, load_device=device, offload_device=memory_management.cpu)
        self.adapter = adapter
        self.adapter_key = key
        return self.adapter

    def _load_library(self, cfg):
        if cfg.conditioning_mode != "Artist library":
            return None
        # The library refreshes its own manifest, sidecars, and mapped base file.
        key = (cfg.artist_library_path, cfg.artist_low_ram)
        if self.library is None or self.library_key != key:
            self.library = SDXLArtistConditioningLibrary(cfg.artist_library_path, low_ram=cfg.artist_low_ram)
            self.library_key = key
        self.library.refresh()
        return self.library

    def get_clip(self, engine, source=""):
        if source:
            source = os.path.expandvars(os.path.expanduser(source.strip().strip('"')))
            key = (source, file_signature(source))
        else:
            native = from_engine(engine) if engine is not None else None
            key = ("native", id(native.clip), str(native.patcher.patches_uuid)) if native else None
        if key != self.clip_key:
            self.clip = from_sdxl_checkpoint(source) if source else native
            self.clip_key = key
        return self.clip

    @torch.inference_mode()
    def encode_text(self, text, cfg, engine=None):
        if cfg.format_tags:
            text = format_artist_tags(text)
        library = self._load_library(cfg)
        needs_clip = cfg.conditioning_mode == "Live CLIP spans" or (
            library is not None and (cfg.auto_add_artists or cfg.clip_weighting_mode == "ComfyUI"))
        # Obtaining the facade is cheap for native CLIP and never loads it onto GPU.
        # External CLIP is only materialized if the selected algorithm needs it.
        clip = None
        if needs_clip:
            if cfg.clip_source:
                probe = self._encoders["Auto-add" if cfg.auto_add_artists else "Artist library"]
                need_source = cfg.conditioning_mode == "Live CLIP spans"
                if library is not None:
                    _, spans = probe._extract_artist_spans(text)
                    references = probe._parse_artist_spans(spans)
                    need_source = (cfg.auto_add_artists and (library.missing_names(n for n, _ in references if n is not None)
                                   or any(n is None for n, _ in references))) or (
                        cfg.clip_weighting_mode == "ComfyUI" and library.clip_comfy_baseline is None
                        and any(w != 1 for n, w in references if n is not None))
                if need_source:
                    clip = self.get_clip(engine, cfg.clip_source)
            else:
                clip = self.get_clip(engine)
        library_signature = None if library is None else (
            file_signature(library.path), file_signature(library.manifest_path))
        clip_signature = None if clip is None else (id(clip.clip), str(clip.patcher.patches_uuid))
        key = (text, cfg, file_signature(cfg.adapter_path), library_signature, clip_signature)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            runtime_audit.conditioning(text, cached, True)
            return cached

        jina = self._load_jina(cfg)
        adapter = self._load_adapter(cfg)
        handle = SimpleNamespace(model=adapter, version=adapter.adapter_version, patcher=adapter.patcher)
        kwargs = dict(jina_model=jina, jina_adapter=handle, text=text,
                      padding_mode=cfg.padding_mode, cross_attention_mask=cfg.cross_attention_mask,
                      prompt_normalization=cfg.prompt_normalization, weighting_mode=cfg.weighting_mode)
        if cfg.conditioning_mode == "Artist library":
            if cfg.clip_weighting_mode not in {"A111", "ComfyUI"}:
                raise ValueError("Stored artist weighting supports A111 or ComfyUI. ComfyUI++ requires live CLIP spans.")
            encoder = self._encoders["Auto-add" if cfg.auto_add_artists else "Artist library"]
            kwargs.update(artist_library=library, clip_weighting_mode=cfg.clip_weighting_mode, clip=clip)
            if cfg.auto_add_artists:
                kwargs["library_storage"] = cfg.library_storage
            conditioning, info = encoder.encode(**kwargs)
        elif cfg.conditioning_mode == "Live CLIP spans":
            if cfg.weighting_mode in {"Jina context-aware", "jina_context"}:
                raise ValueError("Live CLIP spans uses [] for context-aware Jina weights; choose ComfyUI, A111 or ComfyUI++ for ().")
            conditioning, info = self._encoders["Live CLIP spans"].encode(
                clip=clip, clip_weighting_mode=cfg.clip_weighting_mode, **kwargs)
        elif cfg.conditioning_mode == "Jina only":
            conditioning, info = self._encoders["Jina only"]._encode(**kwargs)
        else:
            raise ValueError(f"Unknown conditioning mode: {cfg.conditioning_mode!r}")
        context, metadata = conditioning[0]
        mask = context[..., -1] if cfg.cross_attention_mask else context.new_ones(context.shape[:2])
        prompt = context[..., :-1] if cfg.cross_attention_mask else context
        result = (prompt.contiguous(), metadata["pooled_output"].contiguous(), mask.contiguous(), info)
        # Auto-add may have published a new manifest during this call.
        if library is not None:
            key = (text, cfg, file_signature(cfg.adapter_path),
                   (file_signature(library.path), file_signature(library.manifest_path)), clip_signature)
        size = sum(t.numel() * t.element_size() for t in result[:3])
        if size <= 32 * 1024 * 1024:
            self._cache[key] = result
            self._cache_bytes += size
            while len(self._cache) > 128 or self._cache_bytes > 32 * 1024 * 1024:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= sum(t.numel() * t.element_size() for t in old[:3])
        runtime_audit.conditioning(text, result, False)
        return result

    @torch.inference_mode()
    def get_conditioning(self, engine, prompts, cfg):
        prompt_embeds_list = []
        pooled_list = []
        masks = []
        infos = []

        for text in prompts:
            prompt_embeds, pooled, attention_mask, info = self.encode_text(str(text), cfg, engine=engine)
            prompt_embeds_list.append(prompt_embeds[0])
            pooled_list.append(pooled[0])
            masks.append(attention_mask[0])
            infos.append(info)

        max_len = max(t.shape[0] for t in prompt_embeds_list)
        for index, tensor in enumerate(prompt_embeds_list):
            if tensor.shape[0] < max_len:
                pad = tensor.new_zeros(max_len - tensor.shape[0], tensor.shape[1])
                prompt_embeds_list[index] = torch.cat([tensor, pad], dim=0)
        for index, tensor in enumerate(masks):
            if tensor.shape[0] < max_len:
                masks[index] = torch.cat([tensor, tensor.new_zeros(max_len - tensor.shape[0])], dim=0)

        crossattn = torch.stack(prompt_embeds_list, dim=0)
        pooled = torch.stack(pooled_list, dim=0)
        attention_mask = torch.stack(masks, dim=0)

        width = getattr(prompts, "width", 1024) or 1024
        height = getattr(prompts, "height", 1024) or 1024
        target_width = cfg.target_width or width
        target_height = cfg.target_height or height
        scale = float(cfg.original_size_scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Original size multiplier must be a finite number greater than zero.')
        width = cfg.original_width or max(1, round(target_width * scale))
        height = cfg.original_height or max(1, round(target_height * scale))
        crop_w = opts.sdxl_crop_left if cfg.crop_left < 0 else cfg.crop_left
        crop_h = opts.sdxl_crop_top if cfg.crop_top < 0 else cfg.crop_top
        runtime_audit.micro_conditioning([height, width, crop_h, crop_w, target_height, target_width])

        out = [
            engine.embedder(torch.Tensor([height])),
            engine.embedder(torch.Tensor([width])),
            engine.embedder(torch.Tensor([crop_h])),
            engine.embedder(torch.Tensor([crop_w])),
            engine.embedder(torch.Tensor([target_height])),
            engine.embedder(torch.Tensor([target_width])),
        ]
        flat = torch.flatten(torch.cat(out)).unsqueeze(dim=0).repeat(pooled.shape[0], 1).to(pooled)

        if opts.sdxl_zero_neg and getattr(prompts, "is_negative_prompt", False) and all(x == "" for x in prompts):
            pooled = torch.zeros_like(pooled)
            crossattn = torch.zeros_like(crossattn)

        if cfg.cross_attention_mask:
            crossattn = torch.cat([crossattn, attention_mask.to(dtype=crossattn.dtype).unsqueeze(-1)], dim=-1)

        cond = dict(
            crossattn=crossattn,
            vector=torch.cat([pooled, flat], dim=1),
        )

        detected_version = getattr(self.adapter, "adapter_version", "v3").upper()
        engine.extra_generation_params["Jina CLIP v2"] = "enabled"
        engine.extra_generation_params["Jina adapter"] = metadata_name(cfg.adapter_path, 'adapter')
        engine.extra_generation_params["Jina adapter version"] = detected_version
        engine.extra_generation_params["Jina tokens"] = "; ".join(infos[:2])
        return cond


manager = JinaConditioningManager()
