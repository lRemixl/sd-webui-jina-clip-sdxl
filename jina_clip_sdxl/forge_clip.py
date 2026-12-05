"""Small SDXL CLIP facade for the portable conditioning algorithms."""
import copy
from pathlib import Path

import torch


class ForgeClip:
    def __init__(self, clip):
        self.clip = clip
        self.patcher = clip.patcher
        self.layer = -2

    def clone(self):
        return copy.copy(self)

    def clip_layer(self, layer):
        self.layer = int(layer)

    def tokenize(self, text, disable_weights=False):
        from backend.text_processing.parsing import parse_prompt_attention

        segments = [(text, 1.0)] if disable_weights else parse_prompt_attention(text)
        result = {}
        for tower in ('l', 'g'):
            tokenizer = getattr(self.clip.tokenizer, 'clip_' + tower)
            chunks, content = [], []

            def flush():
                chunks.append([(tokenizer.bos_token_id, 1.0)] + content[:]
                              + [(tokenizer.eos_token_id, 1.0)]
                              + [(tokenizer.pad_token_id, 1.0)] * (75 - len(content)))
                content.clear()

            for segment, weight in segments:
                if segment == 'BREAK' and weight == -1:
                    flush()
                    continue
                ids = tokenizer(segment, add_special_tokens=False, truncation=False)['input_ids']
                for token in ids:
                    if len(content) == 75:
                        flush()
                    content.append((int(token), float(weight)))
            if content or not chunks:
                flush()
            result[tower] = chunks
        count = max(map(len, result.values()))
        for tower in ('l', 'g'):
            tokenizer = getattr(self.clip.tokenizer, 'clip_' + tower)
            empty = [(tokenizer.bos_token_id, 1.0), (tokenizer.eos_token_id, 1.0)]
            empty += [(tokenizer.pad_token_id, 1.0)] * 75
            result[tower].extend([empty[:] for _ in range(count - len(result[tower]))])
        return result

    @torch.inference_mode()
    def encode_from_tokens(self, tokens, return_pooled=True):
        from backend import memory_management

        memory_management.load_model_gpu(self.patcher)
        sequences = []
        for tower in ('l', 'g'):
            model = getattr(self.clip.cond_stage_model, 'clip_' + tower).transformer
            parameter = next(model.parameters())
            chunks = tokens[tower]
            ids = torch.tensor([[int(pair[0]) for pair in chunk] for chunk in chunks],
                               device=parameter.device, dtype=torch.long)
            weights = torch.tensor([[pair[1] for pair in chunk] for chunk in chunks],
                                   device=parameter.device, dtype=torch.float32).unsqueeze(-1)
            embeddings = model.text_model.embeddings
            if hasattr(embeddings, 'position_ids'):
                embeddings.position_ids = embeddings.position_ids.to(parameter.device)
            # A source taken from Forge may have its textual-inversion wrapper.
            database = getattr(embeddings.token_embedding, 'embeddings', None)
            if database is not None:
                database.fixes = None
            sequence = model(ids, output_hidden_states=True).hidden_states[self.layer].float()
            if not bool(weights.eq(1).all()):
                tokenizer = getattr(self.clip.tokenizer, 'clip_' + tower)
                empty = [tokenizer.bos_token_id, tokenizer.eos_token_id] + [tokenizer.pad_token_id] * 75
                baseline_ids = torch.tensor([empty], device=parameter.device, dtype=torch.long)
                baseline = model(baseline_ids, output_hidden_states=True).hidden_states[self.layer].float()
                sequence = baseline + (sequence - baseline) * weights
            sequences.append(sequence.reshape(1, -1, sequence.shape[-1]).cpu())
        # Pooled conditioning always comes from the Jina adapter.
        return torch.cat(sequences, dim=-1).contiguous(), None


def from_engine(engine):
    clip = getattr(getattr(engine, 'forge_objects', None), 'clip', None)
    if clip is None or not all(hasattr(clip.cond_stage_model, 'clip_' + tower) for tower in ('l', 'g')):
        return None
    return ForgeClip(clip)


def from_sdxl_checkpoint(filename):
    """Read just CLIP tensors, without loading the source checkpoint's U-Net/VAE."""
    from safetensors import safe_open
    from backend import loader
    from backend.patcher.clip import CLIP
    from huggingface_guess.model_list import SDXL

    filename = Path(filename).expanduser().resolve()
    if filename.suffix.lower() != '.safetensors' or not filename.is_file():
        raise ValueError('CLIP source must be an existing SDXL .safetensors checkpoint containing CLIP-L and CLIP-G.')
    with safe_open(str(filename), framework='pt', device='cpu') as handle:
        state = {key: handle.get_tensor(key) for key in handle.keys()
                 if key.startswith(('conditioner.embedders.0.', 'conditioner.embedders.1.'))}
    if not state:
        raise ValueError('The CLIP source has no SDXL conditioner tensors. Choose the source SDXL checkpoint used for your artist library.')
    guess = SDXL({})
    state = guess.process_clip_state_dict(state)
    repo = str(Path(loader.HF) / guess.huggingface_repo)
    models, tokenizers = {}, {}
    for tower, component, tokenizer_component in (('l', 'text_encoder', 'tokenizer'), ('g', 'text_encoder_2', 'tokenizer_2')):
        prefix = 'clip_' + tower + '.'
        tower_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        if len(tower_state) <= 16:
            raise ValueError(f'The CLIP source is missing CLIP-{tower.upper()} weights.')
        models['clip_' + tower] = loader.load_huggingface_component(
            guess, component, 'transformers', 'CLIPTextModel', repo, tower_state)
        tokenizers['clip_' + tower] = loader.load_huggingface_component(
            guess, tokenizer_component, 'transformers', 'CLIPTokenizer', repo, None)
    return ForgeClip(CLIP(model_dict=models, tokenizer_dict=tokenizers))
