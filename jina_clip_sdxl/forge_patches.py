import math

import torch


_patch_state = globals().get('_patch_state', {
    "installed": False,
    "orig_compile_conditions": None,
    "orig_sampling_compile_conditions": None,
    "orig_cross_attention_forward": None,
    "orig_basic_transformer_forward": None,
})


def _run_masked_attention(attn, x, context, value, mask):
    # Some Sage CUDA dispatchers silently discard attn_mask and return NaNs for
    # short K/V sequences. Native SDPA supports compact masks and short context.
    from backend import attention
    from . import runtime_audit
    runtime_audit.note_attention_backend('PyTorch SDPA')
    q, k = attn.to_q(x), attn.to_k(context)
    v = attn.to_v(context if value is None else value)
    return attn.to_out(attention.attention_pytorch(q, k, v, attn.heads, mask=mask))


def _repeat_to_batch_size(tensor, batch_size):
    if tensor.shape[0] > batch_size:
        return tensor[:batch_size]
    if tensor.shape[0] < batch_size:
        return tensor.repeat([math.ceil(batch_size / tensor.shape[0])] + [1] * (len(tensor.shape) - 1))[:batch_size]
    return tensor


def _mask_to_additive(mask, x, context):
    if mask is None or context is None:
        return None

    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if mask.ndim != 2:
        return None
    if mask.shape[-1] != context.shape[1]:
        return None

    batch_size = x.shape[0]
    if mask.shape[0] != batch_size and mask.shape[0] > 0:
        mask = mask.repeat(math.ceil(batch_size / mask.shape[0]), 1)[:batch_size]

    mask = mask.to(device=x.device, dtype=x.dtype)
    additive = torch.zeros_like(mask).masked_fill_(mask <= 0, float('-inf'))
    return additive.view(mask.shape[0], 1, 1, mask.shape[1])


def _combine_masks(first, second):
    if first is None:
        return second
    if second is None:
        return first
    if first.dtype == torch.bool:
        first = torch.zeros_like(first, dtype=second.dtype).masked_fill_(~first, float('-inf'))
    if second.dtype == torch.bool:
        second = torch.zeros_like(second, dtype=first.dtype).masked_fill_(~second, float('-inf'))
    return first + second


def _split_context_mask(x, context, attn):
    if context is None or attn is None or not hasattr(attn, "to_k"):
        return context, None

    expected_dim = getattr(attn.to_k, "in_features", None)
    if expected_dim is None or context.shape[-1] != expected_dim + 1:
        return context, None

    mask = context[..., -1]
    context = context[..., :-1]
    return context, _mask_to_additive(mask, x, context)


def _merge_attention_mask(args, kwargs, additive_mask):
    if len(args) > 3:
        new_args = list(args)
        new_args[3] = additive_mask if new_args[3] is None else new_args[3] + additive_mask
        return tuple(new_args), kwargs

    new_kwargs = dict(kwargs)
    existing_mask = new_kwargs.get("mask", None)
    new_kwargs["mask"] = additive_mask if existing_mask is None else existing_mask + additive_mask
    return args, new_kwargs


class ConditionJinaMask:
    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return ConditionJinaMask(cond)

    def process_cond(self, batch_size, device, **kwargs):
        return self._copy_with(_repeat_to_batch_size(self.cond, batch_size).to(device))

    def can_concat(self, other):
        s1 = self.cond.shape
        s2 = other.cond.shape
        if s1 == s2:
            return True
        if len(s1) != len(s2) or len(s1) < 2:
            return False
        if s1[0] != s2[0] or s1[-1] != s2[-1]:
            return False
        return math.lcm(s1[1], s2[1]) // min(s1[1], s2[1]) <= 4

    def concat(self, others):
        conds = [self.cond] + [x.cond for x in others]
        max_len = conds[0].shape[1]
        for cond in conds[1:]:
            max_len = math.lcm(max_len, cond.shape[1])

        out = []
        for cond in conds:
            if cond.shape[1] < max_len:
                cond = cond.repeat(1, max_len // cond.shape[1], 1)
            out.append(cond)
        return torch.cat(out)


class ConditionJinaCrossAttn(ConditionJinaMask):
    """Pad Jina CFG rows with masked zeros, rather than repeating context."""

    def _copy_with(self, cond):
        return ConditionJinaCrossAttn(cond)

    def can_concat(self, other):
        return (isinstance(other, ConditionJinaCrossAttn)
                and self.cond.ndim == other.cond.ndim == 3
                and self.cond.shape[0] == other.cond.shape[0]
                and self.cond.shape[-1] == other.cond.shape[-1] == 2049)

    def concat(self, others):
        contexts = []
        for item in [self] + list(others):
            cond = item.cond
            occupied = (cond[..., -1] > 0).any(dim=0).nonzero(as_tuple=False)
            length = int(occupied[-1, 0]) + 1 if occupied.numel() else 1
            contexts.append(cond[:, :length])
        target = max(c.shape[1] for c in contexts)
        return torch.cat([torch.nn.functional.pad(c, (0, 0, 0, target - c.shape[1])) for c in contexts])


def install_global_patches():
    if _patch_state["installed"] and _patch_state.get('revision') == 2:
        return

    from backend.nn import unet as unet_module
    from backend.sampling import condition as condition_module
    from backend.sampling import sampling_function as sampling_module

    orig_compile_conditions = _patch_state['orig_compile_conditions'] or condition_module.compile_conditions
    orig_sampling_compile_conditions = _patch_state['orig_sampling_compile_conditions'] or sampling_module.compile_conditions
    orig_cross_attention_forward = _patch_state['orig_cross_attention_forward'] or unet_module.CrossAttention.forward
    orig_basic_transformer_forward = _patch_state['orig_basic_transformer_forward'] or unet_module.BasicTransformerBlock.forward

    def compile_conditions_with_jina_mask(cond):
        result = orig_compile_conditions(cond)
        if result is None:
            return None
        for entry in result:
            cross = entry['model_conds'].get('c_crossattn')
            if cross is not None and cross.cond.ndim == 3 and cross.cond.shape[-1] == 2049:
                entry['model_conds']['c_crossattn'] = ConditionJinaCrossAttn(cross.cond)
        if isinstance(cond, dict) and "jina_attention_mask" in cond:
            for entry in result:
                entry["model_conds"]["jina_attention_mask"] = ConditionJinaMask(cond["jina_attention_mask"])
        return result

    def cross_attention_forward_with_jina_mask(self, x, context=None, value=None, mask=None, transformer_options={}):
        context, inline_additive = _split_context_mask(x, context, self)
        if context is not None and value is not None and value.shape[-1] == context.shape[-1] + 1:
            value = value[..., :-1]
        if inline_additive is not None:
            mask = _combine_masks(mask, inline_additive)

        jina_mask = None
        if isinstance(transformer_options, dict):
            jina_mask = transformer_options.get("jina_cross_attention_mask", None)
        additive = _mask_to_additive(jina_mask, x, context)
        if additive is not None:
            mask = _combine_masks(mask, additive)
        is_jina = inline_additive is not None or (
            isinstance(transformer_options, dict) and transformer_options.get('jina_conditioning', False))
        is_sage = getattr(unet_module.attention_function, '__name__', '') == 'attention_sage'
        if context is not None and is_jina and (mask is not None or (is_sage and context.shape[1] < 64)):
            return _run_masked_attention(self, x, context, value, mask)
        return orig_cross_attention_forward(self, x, context=context, value=value, mask=mask, transformer_options=transformer_options)

    def basic_transformer_forward_with_jina_mask(self, x, context=None, transformer_options={}):
        attn = getattr(self, 'attn2', None)
        expected = getattr(getattr(attn, 'to_k', None), 'in_features', None)
        if context is not None and expected is not None and context.shape[-1] == expected + 1:
            transformer_options = dict(transformer_options)
            transformer_options['jina_conditioning'] = True
            transformer_options['jina_cross_attention_mask'] = context[..., -1]
            context = context[..., :-1]
        return orig_basic_transformer_forward(self, x, context=context, transformer_options=transformer_options)

    condition_module.compile_conditions = compile_conditions_with_jina_mask
    sampling_module.compile_conditions = compile_conditions_with_jina_mask
    unet_module.BasicTransformerBlock.forward = basic_transformer_forward_with_jina_mask
    unet_module.CrossAttention.forward = cross_attention_forward_with_jina_mask

    _patch_state.update(
        installed=True,
        revision=2,
        orig_compile_conditions=orig_compile_conditions,
        orig_sampling_compile_conditions=orig_sampling_compile_conditions,
        orig_cross_attention_forward=orig_cross_attention_forward,
        orig_basic_transformer_forward=orig_basic_transformer_forward,
    )


def install_unet_mask_wrapper(unet):
    if unet is None:
        return

    model_options = getattr(unet, "model_options", None)
    if model_options is None:
        return

    existing = model_options.get("model_function_wrapper", None)
    if getattr(existing, "_jina_mask_wrapper", False):
        return

    def wrapper(apply_model, params):
        c = params.get("c", {})
        mask = c.get("jina_attention_mask", None) if isinstance(c, dict) else None
        context = c.get('c_crossattn') if isinstance(c, dict) else None
        if isinstance(context, torch.Tensor) and context.ndim == 3 and context.shape[-1] == 2049:
            c = c.copy()
            valid = context[..., -1] > 0
            occupied = valid.any(dim=0).nonzero(as_tuple=False)
            length = int(occupied[-1, 0]) + 1 if occupied.numel() else 1
            c['c_crossattn'] = context[:, :length, :-1]
            mask = None if bool(valid[:, :length].all()) else valid[:, :length]
            params = dict(params, c=c)
        if mask is not None:
            c = c.copy()
            c.pop("jina_attention_mask", None)
            transformer_options = c.get("transformer_options", {})
            transformer_options = transformer_options.copy() if isinstance(transformer_options, dict) else {}
            transformer_options["jina_cross_attention_mask"] = mask
            c["transformer_options"] = transformer_options
            params = params.copy()
            params["c"] = c

        if existing is not None:
            return existing(apply_model, params)

        return apply_model(params["input"], params["timestep"], **params["c"])

    wrapper._jina_mask_wrapper = True
    wrapper._jina_previous_wrapper = existing
    unet.set_model_unet_function_wrapper(wrapper)


def patch_model_conditioning(engine, cfg, manager):
    from .prompt_syntax import install_prompt_patches, set_active_config
    install_prompt_patches()
    set_active_config(cfg)
    for objects in (engine.forge_objects, engine.forge_objects_after_applying_lora):
        objects.unet.model_options.setdefault('transformer_options', {})['jina_conditioning'] = True
    if getattr(engine, "_jina_original_get_learned_conditioning", None) is None:
        engine._jina_original_get_learned_conditioning = engine.get_learned_conditioning

    def patched_get_learned_conditioning(prompts):
        return manager.get_conditioning(engine, prompts, cfg)

    engine.get_learned_conditioning = patched_get_learned_conditioning


def patch_model_conditioning_error(engine, error):
    """Forge swallows script-hook errors; surface the cause at conditioning time."""
    if engine is None or not callable(getattr(engine, 'get_learned_conditioning', None)):
        return
    if getattr(engine, '_jina_original_get_learned_conditioning', None) is None:
        engine._jina_original_get_learned_conditioning = engine.get_learned_conditioning

    def failed_conditioning(prompts):
        raise RuntimeError(f'Jina conditioning setup failed: {error}') from error

    engine.get_learned_conditioning = failed_conditioning


def restore_model_conditioning(engine):
    from .prompt_syntax import set_active_config
    set_active_config(None)
    if engine is not None:
        for name in ('forge_objects', 'forge_objects_after_applying_lora'):
            objects = getattr(engine, name, None)
            unet = getattr(objects, 'unet', None)
            if unet is not None:
                unet.model_options.get('transformer_options', {}).pop('jina_conditioning', None)
    original = getattr(engine, "_jina_original_get_learned_conditioning", None)
    if original is not None:
        engine.get_learned_conditioning = original
        engine._jina_original_get_learned_conditioning = None
        params = getattr(engine, 'extra_generation_params', {})
        for key in list(params):
            if key.startswith('Jina '):
                params.pop(key, None)
