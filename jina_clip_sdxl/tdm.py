"""Request-scoped TDM sigma schedule; Forge controls models, LoRAs and CFG."""
from functools import wraps
import math

STANDARD = 'Standard'
TDM_PRESET = 'TDM turbo (6 steps)'
PRESETS = [STANDARD, TDM_PRESET]
SIGMAS = (1.0, 0.975, 0.90, 0.75, 0.50, 0.25, 0.0)


def selected(args):
    value = args[32] if len(args) > 32 else STANDARD
    if value not in PRESETS:
        raise ValueError(f'Unknown Jina sampling preset: {value!r}.')
    return bool(args and args[0]) and value == TDM_PRESET


def img2img_steps(p):
    strength = float(p.denoising_strength)
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('TDM denoising strength must be between 0 and 1.')
    # Preserve Forge's usual suffix selection, without synthesizing off-grid
    # timesteps to meet an arbitrary requested step count. Zero is a no-op.
    return 6, (int(min(strength, .999) * 6) if strength > 0 else -1)


def _install_img2img_steps():
    from modules import sd_samplers_common
    current = sd_samplers_common.setup_img2img_steps
    if getattr(current, '_jina_tdm_steps', False):
        return
    @wraps(current)
    def setup(p, steps=None):
        if getattr(p, '_jina_tdm', False):
            return img2img_steps(p)
        return current(p, steps)
    setup._jina_tdm_steps = True
    sd_samplers_common.setup_img2img_steps = setup


def prepare(p):
    """Apply the six-level schedule without changing user model/LoRA/CFG choices."""
    p._jina_tdm = True
    p.steps = p.hr_second_pass_steps = 6
    # The literal ladder replaces sigma construction; Shift is deliberately not applied.
    p.override_settings['always_discard_next_to_last_sigma'] = False

    def schedule(steps):
        import torch
        if int(steps) != 6:
            raise ValueError(f'TDM requires exactly six sigma levels, but the sampler requested {steps}.')
        return torch.tensor(SIGMAS, dtype=torch.float32, device='cpu')
    p.sampler_noise_scheduler_override = schedule
    _install_img2img_steps()
    p.extra_generation_params.update({
        'Jina sampling preset': TDM_PRESET,
        'Jina fixed sigmas': '[1, 0.975, 0.90, 0.75, 0.50, 0.25, 0]',
    })
