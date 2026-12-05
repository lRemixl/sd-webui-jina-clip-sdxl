"""Opt-in, bounded CPU-only traces of real Forge generation calls."""
from dataclasses import asdict
from functools import wraps
import json
from pathlib import Path
import time
import uuid
import weakref

import torch

_active = None


def register_option():
    from modules import shared
    if not hasattr(shared.opts, 'add_option'):
        return
    if 'jina_runtime_audit' not in shared.opts.data_labels:
        from modules.options import OptionInfo
        shared.opts.add_option('jina_runtime_audit', OptionInfo(False,
            'Record Jina/Mugen sampling diagnostics', section=('jina_diagnostics', 'Jina diagnostics'))
            .info('Writes bounded CPU-only JSON traces under this extension/runtime-audits. Adds synchronization overhead; leave off normally.'))
    # Forge's API restores absent override keys as None. Give this new option
    # an explicit false value so one-request overrides restore a real boolean.
    if shared.opts.data.get('jina_runtime_audit') is None:
        shared.opts.data['jina_runtime_audit'] = False


def _values(tensor):
    return tensor.detach().float().cpu().reshape(-1).tolist()


def _summary(tensor):
    if not isinstance(tensor, torch.Tensor):
        return None
    value = tensor.detach().float()
    finite = bool(torch.isfinite(value).all())
    return dict(shape=list(value.shape), dtype=str(tensor.dtype), device=str(tensor.device),
                finite=finite, mean=float(value.mean()) if finite else None,
                std=(float(value.std()) if value.numel() > 1 else 0.0) if finite else None,
                absmax=float(value.abs().max()) if finite else None)


def begin(p, config):
    global _active
    from modules import shared
    if not getattr(shared.opts, 'jina_runtime_audit', False):
        _active = None
        return
    if _active is not None and _active['owner']() is p:
        return
    _install()
    _active = dict(owner=weakref.ref(p), started=time.time(), id=uuid.uuid4().hex,
                   config=asdict(config), sampler=p.sampler_name, scheduler=p.scheduler,
                   steps=p.steps, cfg_scale=p.cfg_scale, shift=p.distilled_cfg_scale,
                   width=p.width, height=p.height, calls=[], conditioning=[])


def conditioning(text, result, cache_hit):
    if _active is None or len(_active['conditioning']) >= 64:
        return
    prompt, pooled, mask, info = result
    _active['conditioning'].append(dict(text=text, cache_hit=cache_hit, sequence=_summary(prompt),
        pooled=_summary(pooled), valid_tokens=_values(mask.sum(dim=1)), mask_shape=list(mask.shape), info=info))


def micro_conditioning(values):
    if _active is not None:
        _active.setdefault('micro_conditioning', []).append(list(values))


def note_attention_backend(name):
    if _active is not None and '_current_call' in _active:
        counts = _active['_current_call'].setdefault('jina_attention_backends', {})
        counts[name] = counts.get(name, 0) + 1


def _install():
    from backend.modules.k_model import KModel
    if getattr(KModel.apply_model, '_jina_audit_revision', None) == 3:
        return
    current = KModel.apply_model
    original = getattr(current, '__wrapped__', current) if getattr(current, '_jina_audit', False) else current

    @wraps(original)
    def audited(self, x, t, *args, **kwargs):
        from modules import shared
        audit = _active
        if audit is None or not getattr(shared.opts, 'jina_runtime_audit', False) or len(audit['calls']) >= 256:
            return original(self, x, t, *args, **kwargs)
        options = kwargs.get('transformer_options', {})
        row = dict(sigma=_values(t), predictor=type(self.predictor).__name__,
                   shift=float(getattr(self.predictor, 'shift', 0)),
                   multiplier=float(getattr(self.predictor, 'multiplier', 1)),
                   prediction_type=getattr(self.predictor, 'prediction_type', None),
                   lora_targets=getattr(shared.sd_model, 'current_lora_hash', None),
                   input=_summary(x), context=_summary(kwargs.get('c_crossattn')),
                   vector=_summary(kwargs.get('y')), branches=options.get('cond_or_uncond'))
        audit['_current_call'] = row
        from backend.nn import unet as unet_module
        row['attention_backend'] = unet_module.attention_function.__name__
        schedule = options.get('sampling_sigmas')
        if isinstance(schedule, torch.Tensor):
            row['schedule'] = _values(schedule)
        mask = options.get('jina_cross_attention_mask')
        if isinstance(mask, torch.Tensor):
            row['attention_mask_shape'] = list(mask.shape)
            row['attention_valid_tokens'] = _values(mask.sum(dim=1))

        def before(module, model_args, model_kwargs):
            timestep = model_args[1] if len(model_args) > 1 else model_kwargs.get('timesteps')
            row['unet_timestep'] = _values(timestep)
            row['unet_input'] = _summary(model_args[0])
        def after(module, model_args, output):
            row['unet_output'] = _summary(output)
        pre = self.diffusion_model.register_forward_pre_hook(before, with_kwargs=True)
        post = self.diffusion_model.register_forward_hook(after)
        layer_hooks = []
        if not audit['calls']:
            def attention_output(name):
                def check(module, layer_args, layer_kwargs, output):
                    if 'first_nonfinite_attention' in row or bool(torch.isfinite(output).all()):
                        return
                    query = layer_args[0]
                    context = layer_kwargs.get('context')
                    context = query if context is None else context
                    row['first_nonfinite_attention'] = dict(name=name, input=_summary(query),
                        context=_summary(context), q=_summary(module.to_q(query)),
                        k=_summary(module.to_k(context)), v=_summary(module.to_v(context)))
                return check
            for name, module in self.diffusion_model.named_modules():
                if type(module).__name__ == 'CrossAttention':
                    layer_hooks.append(module.register_forward_hook(attention_output(name), with_kwargs=True))
        try:
            result = original(self, x, t, *args, **kwargs)
            row['denoised'] = _summary(result)
            return result
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            pre.remove()
            post.remove()
            for handle in layer_hooks:
                handle.remove()
            audit['calls'].append(row)
            audit.pop('_current_call', None)

    audited._jina_audit = True
    audited._jina_audit_revision = 3
    KModel.apply_model = audited


def finish(p, processed=None):
    global _active
    audit = _active
    if audit is None or audit['owner']() is not p:
        return
    _active = None
    audit = dict(audit)
    audit.pop('owner')
    audit['elapsed_seconds'] = time.time() - audit['started']
    if processed is not None:
        audit['images'] = [dict(width=image.width, height=image.height) for image in processed.images]
    output = Path(__file__).resolve().parents[1] / 'runtime-audits'
    output.mkdir(parents=True, exist_ok=True)
    path = output / (audit['id'] + '.json')
    path.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
    p.extra_generation_params['Jina runtime audit'] = path.name
