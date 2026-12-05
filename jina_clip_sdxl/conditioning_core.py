"""Conditioning algorithms ported from ComfyUI_Mugen_Jina (Apache-2.0).

Only model loading and the conditioning container are framework-specific here.
The tokenization, weighting, artist parsing and output packing match the nodes.
"""
import math
import numbers
import re
import weakref
import torch
from .artist_conditioning import SDXLArtistConditioningLibrary

_ARTIST_CLIP_CACHE_IDS = weakref.WeakKeyDictionary()


def _load_models_gpu(models, **kwargs):
    from backend import memory_management
    memory_management.load_models_gpu(models, **kwargs)


def _first_parameter(module):
    return next(module.parameters())


def build_conditioning(prompt, pooled, mask, use_cross_attention_mask, adapter_version):
    metadata = {"pooled_output": pooled, "jina_adapter_version": adapter_version}
    if not use_cross_attention_mask:
        return [[prompt, metadata]], ""
    mask_channel = mask.to(device=prompt.device, dtype=prompt.dtype).unsqueeze(-1)
    return [[torch.cat([prompt, mask_channel], dim=-1), metadata]], " (+1D cross-attention mask)"



class JinaSDXLTextEncode:
    WEIGHTING_MODE_ALIASES = {
        "Jina context-aware": "jina_context",
        "jina_context": "jina_context",
        "ComfyUI": "comfy",
        "comfy": "comfy",
        "A111": "a111",
        "A1111": "a111",
        "ComfyUI++": "comfy++",
        "comfy++": "comfy++",
        "skip": "skip",
    }

    @staticmethod
    def parse_weights(text):
        clean, selected, context = JinaSDXLHybridClipTextEncode._parse_mixed_jina_weights(text)
        return clean, [first * second for first, second in zip(selected, context)]


    @staticmethod
    def normalize_prompt(text, mode="training-compatible edges"):
        """Remove separator artifacts that tag-caption training canonicalizes away.

        Internal commas remain untouched because they are real training-time tag
        separators and may also be grammatical punctuation in natural language.
        """
        if mode == "literal":
            return text
        if mode != "training-compatible edges":
            raise ValueError(f"Unknown prompt normalization mode: {mode!r}.")

        # Empty fields are discarded by train_util's comma-split/tag-join path.
        # Preserve surrounding whitespace/newlines so this does not rewrite NLP
        # paragraph structure.
        normalized = re.sub(r"\A([ \t\r\n]*),+[ \t]*", r"\1", text)
        normalized = re.sub(r",[ \t]*(?:,[ \t]*)+", ", ", normalized)
        normalized = re.sub(r",+([ \t\r\n]*)\Z", r"\1", normalized)
        return normalized

    @staticmethod
    def _padding_target(sequence, mode):
        if mode == "none":
            return sequence
        if mode in {"539", "1078"}:
            return max(sequence, int(mode))
        return math.ceil(sequence / 77) * 77

    @classmethod
    def _insert_auxiliary_before_output_padding(
        cls,
        prompt,
        mask,
        auxiliary,
        jina_content_length,
        padding_mode,
    ):
        """Place auxiliary SDXL rows after real Jina tokens, then pad once."""
        if prompt.ndim != 3 or auxiliary.ndim != 3 or mask.ndim != 2:
            raise ValueError("Jina prompt, mask, and auxiliary context must be batched tensors.")
        if prompt.shape[0] != auxiliary.shape[0] or prompt.shape[0] != mask.shape[0]:
            raise ValueError("Jina prompt, mask, and auxiliary context batches must match.")
        if prompt.shape[-1] != auxiliary.shape[-1]:
            raise ValueError("Jina and auxiliary SDXL conditioning channel counts must match.")
        jina_content_length = int(jina_content_length)
        if jina_content_length < 0 or jina_content_length > prompt.shape[1]:
            raise ValueError(
                f"Jina content length {jina_content_length} is outside prompt length {prompt.shape[1]}."
            )

        auxiliary_length = auxiliary.shape[1]
        combined_length = jina_content_length + auxiliary_length
        output_length = cls._padding_target(combined_length, padding_mode)
        output_length = max(combined_length, output_length)
        packed_prompt = prompt.new_zeros(prompt.shape[0], output_length, prompt.shape[2])
        packed_mask = mask.new_zeros(mask.shape[0], output_length)
        packed_prompt[:, :jina_content_length] = prompt[:, :jina_content_length]
        packed_mask[:, :jina_content_length] = mask[:, :jina_content_length]
        packed_prompt[:, jina_content_length:combined_length] = auxiliary
        packed_mask[:, jina_content_length:combined_length] = 1
        reused_padding = min(auxiliary_length, max(0, prompt.shape[1] - jina_content_length))
        output_padding = output_length - combined_length
        return packed_prompt, packed_mask, reused_padding, output_padding

    @staticmethod
    def _pad_model_inputs(tokenizer, input_ids, attention_mask, token_weights, target):
        """Pad IDs before Jina, matching JinaStates.prepare_text_inputs in training."""
        sequence = input_ids.shape[1]
        if sequence >= target:
            return (
                input_ids[:, :target],
                attention_mask[:, :target],
                token_weights[:target],
            )
        amount = target - sequence
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "eos_token_id", None) or 0
        input_ids = torch.cat(
            [
                input_ids,
                torch.full(
                    (input_ids.shape[0], amount),
                    pad_token_id,
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                ),
            ],
            dim=1,
        )
        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_zeros(attention_mask.shape[0], amount)],
            dim=1,
        )
        token_weights = torch.cat([token_weights, token_weights.new_ones(amount)])
        return input_ids, attention_mask, token_weights

    @staticmethod
    def _weight_runs(character_weights):
        runs = []
        start = 0
        while start < len(character_weights):
            weight = character_weights[start]
            end = start + 1
            while end < len(character_weights) and character_weights[end] == weight:
                end += 1
            if weight != 1.0:
                runs.append((start, end, weight))
            start = end
        return runs

    @classmethod
    def _tokenize(cls, tokenizer, text, character_weights, max_length):
        if any(not math.isfinite(float(weight)) for weight in character_weights):
            raise ValueError("Prompt weights must be finite numbers.")
        kwargs = {
            "return_tensors": "pt",
            "padding": False,
            "truncation": True,
            "max_length": max_length,
            "return_offsets_mapping": True,
        }
        try:
            encoded = tokenizer(text, **kwargs)
            offsets = encoded.get("offset_mapping")
        except (TypeError, NotImplementedError):
            kwargs.pop("return_offsets_mapping")
            encoded = tokenizer(text, **kwargs)
            offsets = None

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        token_weights = torch.ones(input_ids.shape[1], dtype=torch.float32)
        if offsets is not None:
            for token_index, (start, end) in enumerate(offsets[0].tolist()):
                if end > start and end <= len(character_weights):
                    values = character_weights[start:end]
                    if values:
                        token_weights[token_index] = sum(values) / len(values)
        else:
            plain = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
            if plain and isinstance(plain[0], list):
                plain = plain[0]
            full = input_ids[0].tolist()
            content_start = 0
            if plain:
                for position in range(max(1, len(full) - len(plain) + 1)):
                    if full[position:position + len(plain)] == plain:
                        content_start = position
                        break
            for start, end, weight in cls._weight_runs(character_weights):
                before = tokenizer(text[:start], add_special_tokens=False)["input_ids"]
                through = tokenizer(text[:end], add_special_tokens=False)["input_ids"]
                if before and isinstance(before[0], list):
                    before = before[0]
                    through = through[0]
                first = min(content_start + len(before), len(token_weights))
                last = min(content_start + len(through), len(token_weights))
                token_weights[first:last] = weight
        return input_ids, attention_mask, token_weights

    @staticmethod
    def _pad(final_state, selected, mask, token_weights, target):
        sequence = final_state.shape[1]
        if sequence >= target:
            return final_state[:, :target], selected[:, :, :target], mask[:, :target], token_weights[:target]
        amount = target - sequence
        final_state = torch.cat([final_state, final_state.new_zeros(final_state.shape[0], amount, final_state.shape[2])], dim=1)
        selected = torch.cat(
            [selected, selected.new_zeros(selected.shape[0], selected.shape[1], amount, selected.shape[3])],
            dim=2,
        )
        mask = torch.cat([mask, mask.new_zeros(mask.shape[0], amount)], dim=1)
        token_weights = torch.cat([token_weights, token_weights.new_ones(amount)])
        return final_state, selected, mask, token_weights

    @staticmethod
    def _run_adapter(adapter, final_state, selected, pooled, mask):
        if adapter.version != "v3":
            raise ValueError("Only redesigned Jina V3 adapters are supported.")
        parameter = _first_parameter(adapter.model)
        pooled = pooled.to(device=parameter.device, dtype=parameter.dtype)
        mask = mask.to(parameter.device)
        return adapter.model(selected.to(device=parameter.device, dtype=parameter.dtype), pooled, mask)


    @classmethod
    def _normalize_weighting_mode(cls, weighting_mode):
        try:
            return cls.WEIGHTING_MODE_ALIASES[weighting_mode]
        except KeyError as error:
            choices = ", ".join(("Jina context-aware", "ComfyUI", "A111", "ComfyUI++"))
            raise ValueError(f"Unknown weighting mode {weighting_mode!r}; expected one of: {choices}.") from error

    @staticmethod
    def _weighted_token_spans(token_weights, tolerance=1e-5):
        """Return contiguous [start, end, weight] runs whose weight is not one."""
        values = token_weights.detach().float().cpu().tolist()
        spans = []
        start = 0
        while start < len(values):
            weight = values[start]
            end = start + 1
            while end < len(values) and abs(values[end] - weight) <= tolerance:
                end += 1
            if abs(weight - 1.0) > tolerance:
                spans.append((start, end, weight))
            start = end
        return spans

    @classmethod
    def _apply_prompt_weighting(
        cls,
        prompt,
        token_weights,
        weighting_mode,
        empty_prompt=None,
        masked_prompt_for_span=None,
    ):
        """Apply the three sequence-only weighting algorithms.

        ComfyUI++ uses each span-absent conditioning as a counterfactual for the
        complete contextual sequence. Multiple spans are combined as independent
        first-order deltas from the same unweighted prompt, avoiding order-dependent
        in-place interpolation.
        """
        mode = cls._normalize_weighting_mode(weighting_mode)
        if mode == "skip":
            return prompt
        weights = token_weights.to(device=prompt.device, dtype=prompt.dtype).view(1, -1, 1)
        if mode == "a111":
            return prompt * weights
        if mode == "comfy":
            if empty_prompt is None:
                raise RuntimeError("ComfyUI weighting requires an empty-prompt adapter baseline.")
            return empty_prompt + (prompt - empty_prompt) * weights
        if masked_prompt_for_span is None:
            raise RuntimeError("ComfyUI++ weighting requires a masked-prompt callback.")

        weighted = prompt.clone()
        for start, end, weight in cls._weighted_token_spans(token_weights):
            masked_prompt = masked_prompt_for_span(start, end)
            weighted = weighted + (float(weight) - 1.0) * (prompt - masked_prompt)
        return weighted

    @classmethod
    def _apply_context_aware_weighting(
        cls,
        prompt,
        pooled,
        token_weights,
        conditioning_without_span,
    ):
        """Weight each semantic span across the complete contextual output.

        For one span this is the exact line through the prompt-present and
        prompt-absent conditionings. With several spans it is a first-order
        additive decomposition, requiring one counterfactual encode per span.
        Unlike the legacy modes, both sequence and pooled conditioning change.
        """
        full_prompt = prompt
        full_pooled = pooled
        weighted_prompt = full_prompt.clone()
        weighted_pooled = full_pooled.clone()
        spans = cls._weighted_token_spans(token_weights)
        for start, end, weight in spans:
            without_prompt, without_pooled = conditioning_without_span(start, end)
            scale = float(weight) - 1.0
            weighted_prompt = weighted_prompt + scale * (full_prompt - without_prompt)
            weighted_pooled = weighted_pooled + scale * (full_pooled - without_pooled)
        return weighted_prompt, weighted_pooled, spans

    @staticmethod
    def _mask_input_span(tokenizer, input_ids, attention_mask, start, end):
        """Replace a span with true pad IDs, not only an ignored mask argument.

        Jina CLIP v2's public get_text_features API derives its transformer mask
        from pad-token IDs inside HFTextEncoder; it does not consume the external
        attention_mask keyword passed to get_text_features.
        """
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "eos_token_id", None) or 0
        masked_ids = input_ids.clone()
        masked_mask = attention_mask.clone()
        masked_ids[:, start:end] = int(pad_token_id)
        masked_mask[:, start:end] = 0
        return masked_ids, masked_mask

    @staticmethod
    def _neutral_token_id(tokenizer):
        """Choose a trained non-padding token for position-aligned null content."""
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        for attribute in ("mask_token_id", "unk_token_id", "eos_token_id", "sep_token_id"):
            token_id = getattr(tokenizer, attribute, None)
            if token_id is not None and token_id != pad_token_id:
                return int(token_id), attribute
        raise RuntimeError(
            "ComfyUI weighting needs a non-padding mask, unknown, EOS, or separator token "
            "to construct a position-aligned neutral baseline."
        )

    @classmethod
    def _neutral_prompt_inputs(cls, tokenizer, input_ids, attention_mask):
        """Replace content with neutral tokens while retaining length and positions.

        A native Jina empty string has only BOS/EOS states, so its padded adapter
        rows are zero and collapse ComfyUI weighting into A111. XLM-R's mask token
        is a better position-aligned null: it is a trained token representing
        missing content, while BOS, EOS, and the real padding mask remain intact.
        """
        neutral_token_id, source = cls._neutral_token_id(tokenizer)
        neutral_ids = input_ids.clone()
        replace = attention_mask.to(dtype=torch.bool).clone()
        preserved_special_ids = set()
        for attribute in ("bos_token_id", "cls_token_id", "eos_token_id", "sep_token_id", "pad_token_id"):
            token_id = getattr(tokenizer, attribute, None)
            if token_id is not None:
                preserved_special_ids.add(int(token_id))
        for token_id in preserved_special_ids:
            replace &= input_ids.ne(token_id)
        neutral_ids[replace] = neutral_token_id
        return neutral_ids, attention_mask.clone(), source

    @staticmethod
    def _original_position_ids(jina_model, tokenizer, input_ids, attention_mask=None):
        make_position_ids = getattr(jina_model, "make_position_ids", None)
        if callable(make_position_ids):
            return make_position_ids(input_ids)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            if attention_mask is None:
                raise RuntimeError("Cannot preserve token positions because the Jina padding token is unknown.")
            valid = attention_mask.to(dtype=torch.long)
            return torch.cumsum(valid, dim=1) * valid
        non_padding = input_ids.ne(int(pad_token_id)).to(dtype=torch.long)
        return torch.cumsum(non_padding, dim=1) * non_padding + int(pad_token_id)

    @staticmethod
    def _encode_position_preserving(jina_model, input_ids, attention_mask, position_ids):
        encode = getattr(jina_model, "encode_position_preserving", None)
        if callable(encode):
            return encode(input_ids, attention_mask, position_ids)
        # Lightweight third-party wrappers and the test doubles may expose only
        # encode(). The bundled JinaTextModel always takes the preserving path.
        return jina_model.encode(input_ids, attention_mask)

    def _encode(
        self,
        jina_model,
        jina_adapter,
        text,
        padding_mode,
        cross_attention_mask,
        weighting_mode,
        report_weighting_mode=False,
        prompt_normalization="training-compatible edges",
        return_tensors=False,
    ):
        _load_models_gpu(
            [jina_model.patcher, jina_adapter.patcher],
            force_full_load=True,
        )
        normalized_text = self.normalize_prompt(text, prompt_normalization)
        clean_text, character_weights = self.parse_weights(normalized_text)
        if weighting_mode == "skip":
            character_weights = [1.0] * len(character_weights)
        input_ids, attention_mask, token_weights = self._tokenize(
            jina_model.tokenizer,
            clean_text,
            character_weights,
            jina_model.max_length,
        )
        text_token_count = input_ids.shape[1]
        target = self._padding_target(text_token_count, padding_mode)
        input_ids, attention_mask, token_weights = self._pad_model_inputs(
            jina_model.tokenizer,
            input_ids,
            attention_mask,
            token_weights,
            target,
        )
        parameter = _first_parameter(jina_model.model)
        input_ids = input_ids.to(parameter.device)
        attention_mask = attention_mask.to(parameter.device)
        final_state, selected, pooled = jina_model.encode(input_ids, attention_mask)
        adapter_mask = attention_mask
        prompt, final_pooled = self._run_adapter(
            jina_adapter,
            final_state,
            selected,
            pooled,
            adapter_mask,
        )

        weighting_details = "none"
        if not bool(torch.eq(token_weights, 1).all()):
            normalized_mode = self._normalize_weighting_mode(weighting_mode)
            empty_prompt = None
            neutral_source = None
            if normalized_mode == "comfy":
                empty_ids, empty_mask, neutral_source = self._neutral_prompt_inputs(
                    jina_model.tokenizer,
                    input_ids,
                    attention_mask,
                )
                empty_ids = empty_ids.to(parameter.device)
                empty_mask = empty_mask.to(parameter.device)
                empty_final, empty_selected, empty_pooled = jina_model.encode(empty_ids, empty_mask)
                empty_prompt, _ = self._run_adapter(
                    jina_adapter,
                    empty_final,
                    empty_selected,
                    empty_pooled,
                    empty_mask,
                )

            original_position_ids = None

            def conditioning_without_span(start, end):
                nonlocal original_position_ids
                masked_ids, span_mask = self._mask_input_span(
                    jina_model.tokenizer,
                    input_ids,
                    attention_mask,
                    start,
                    end,
                )
                if original_position_ids is None:
                    original_position_ids = self._original_position_ids(
                        jina_model,
                        jina_model.tokenizer,
                        input_ids,
                        attention_mask,
                    )
                masked_final, masked_selected, masked_pooled = self._encode_position_preserving(
                    jina_model,
                    masked_ids,
                    span_mask,
                    original_position_ids,
                )
                return self._run_adapter(
                    jina_adapter,
                    masked_final,
                    masked_selected,
                    masked_pooled,
                    span_mask,
                )

            if normalized_mode == "jina_context":
                prompt, final_pooled, spans = self._apply_context_aware_weighting(
                    prompt,
                    final_pooled,
                    token_weights,
                    conditioning_without_span,
                )
                adapter_mask = adapter_mask.clone()
                for start, end, weight in spans:
                    if abs(float(weight)) <= 1e-5:
                        adapter_mask[:, start:end] = 0
                weighting_details = (
                    f"context-aware ({len(spans)} counterfactual span"
                    f"{'s' if len(spans) != 1 else ''})"
                )
                if len(spans) > 1:
                    weighting_details += "; multi-span first-order approximation"
            else:
                prompt = self._apply_prompt_weighting(
                    prompt,
                    token_weights,
                    weighting_mode,
                    empty_prompt=empty_prompt,
                    masked_prompt_for_span=lambda start, end: conditioning_without_span(start, end)[0],
                )
                if normalized_mode == "comfy++":
                    spans = self._weighted_token_spans(token_weights)
                    adapter_mask = adapter_mask.clone()
                    for start, end, weight in spans:
                        if abs(float(weight)) <= 1e-5:
                            adapter_mask[:, start:end] = 0
                    weighting_details = (
                        f"sequence-only ComfyUI++ ({len(spans)} position-preserving counterfactual span"
                        f"{'s' if len(spans) != 1 else ''})"
                    )
                    if len(spans) > 1:
                        weighting_details += "; multi-span first-order approximation"
                elif normalized_mode == "comfy":
                    weighting_details = (
                        f"sequence-only ComfyUI; position-aligned neutral baseline via {neutral_source}"
                    )
                else:
                    weighting_details = "sequence-only A111; zero-vector baseline"

        if return_tensors:
            return {
                "prompt": prompt.float().cpu().contiguous(),
                "pooled": final_pooled.float().cpu().contiguous(),
                "mask": adapter_mask.float().cpu().contiguous(),
                "jina_sequence": final_state.float().cpu().contiguous(),
                "jina_pooled": pooled.float().cpu().contiguous(),
                "text_token_count": text_token_count,
                "target": target,
                "clean_text": clean_text,
                "normalized_text": normalized_text,
                "normalization_changed": normalized_text != text,
                "weighting_details": weighting_details,
            }

        prompt = prompt.float().cpu().contiguous()
        final_pooled = final_pooled.float().cpu().contiguous()
        adapter_mask = adapter_mask.float().cpu().contiguous()
        conditioning, mask_info = build_conditioning(
            prompt,
            final_pooled,
            adapter_mask,
            cross_attention_mask,
            jina_adapter.version,
        )
        info = (
            f"Adapter: {jina_adapter.version.upper()}\nText tokens: {text_token_count} -> {target}\n"
            f"SDXL conditioning: {tuple(prompt.shape)}{mask_info}\n"
            "Tokenizer: training-compatible Jina XLM-R\n"
            "Conditioning output: CPU fp32 (Forge cache)"
        )
        info += (
            f"\nPrompt normalization: {prompt_normalization}"
            f"{' (changed input)' if normalized_text != text else ''}"
        )
        if weighting_details != "none":
            info += f"\nWeighting: {weighting_details}; sequence + pooled" if normalized_mode == "jina_context" else f"\nWeighting: {weighting_details}"
        if report_weighting_mode:
            info += f"\nWeighting mode: {weighting_mode}"
        return conditioning, info

    def encode(
        self,
        jina_model,
        jina_adapter,
        text,
        padding_mode="Nearest-77",
        cross_attention_mask=True,
        prompt_normalization="training-compatible edges",
    ):
        return self._encode(
            jina_model,
            jina_adapter,
            text,
            padding_mode,
            cross_attention_mask,
            weighting_mode="Jina context-aware",
            prompt_normalization=prompt_normalization,
        )


class JinaSDXLHybridClipTextEncode(JinaSDXLTextEncode):
    """Encode the main prompt with Jina and angle-delimited spans with SDXL CLIP."""

    @staticmethod
    def _extract_clip_spans(text):
        """Remove unescaped <...> regions and return their inner CLIP prompts."""
        jina = []
        clip_spans = []
        current = []
        in_clip = False
        index = 0
        while index < len(text):
            character = text[index]
            if character == "\\" and index + 1 < len(text):
                target = current if in_clip else jina
                target.extend((character, text[index + 1]))
                index += 2
                continue
            if character == "<":
                if in_clip:
                    raise ValueError("Nested <...> CLIP spans are not supported; escape a literal '<' as \\<.")
                in_clip = True
                current = []
                index += 1
                continue
            if character == ">":
                if not in_clip:
                    jina.append(character)
                else:
                    span = "".join(current).strip()
                    if span:
                        clip_spans.append(span)
                    in_clip = False
                    current = []
                index += 1
                continue
            (current if in_clip else jina).append(character)
            index += 1
        if in_clip:
            raise ValueError("Unclosed <...> CLIP span in prompt.")
        return "".join(jina), clip_spans

    @staticmethod
    def _parse_mixed_jina_weights(text):
        """Parse () into selected-mode weights and [] into context-aware weights."""
        output = []
        selected_weights = []
        context_weights = []
        stack = []
        index = 0
        matching = {")": "(", "]": "["}
        while index < len(text):
            character = text[index]
            if character == "\\" and index + 1 < len(text):
                output.append(text[index + 1])
                selected_weights.append(1.0)
                context_weights.append(1.0)
                index += 2
                continue
            if character in "([":
                stack.append((character, len(output)))
                index += 1
                continue
            if character in matching and stack and stack[-1][0] == matching[character]:
                opener, start = stack.pop()
                explicit = None
                colon = -1
                for position in range(len(output) - 1, start - 1, -1):
                    if output[position] == ":":
                        try:
                            explicit = float("".join(output[position + 1:]))
                            colon = position
                        except ValueError:
                            pass
                        break
                    if output[position] not in "0123456789.+-eE ":
                        break
                if explicit is not None:
                    del output[colon:]
                    del selected_weights[colon:]
                    del context_weights[colon:]
                if opener == "(":
                    multiplier = explicit if explicit is not None else 1.1
                    for position in range(start, len(selected_weights)):
                        selected_weights[position] *= multiplier
                else:
                    multiplier = explicit if explicit is not None else 1.0 / 1.1
                    for position in range(start, len(context_weights)):
                        context_weights[position] *= multiplier
                index += 1
                continue
            output.append(character)
            selected_weights.append(1.0)
            context_weights.append(1.0)
            index += 1
        if stack:
            opener, _start = stack[-1]
            name = "parenthesis" if opener == "(" else "square-bracket"
            raise ValueError(f"Unclosed {name} weighting group in Jina prompt.")
        return "".join(output), selected_weights, context_weights

    @staticmethod
    def _clip_eos_index(chunk, label):
        if len(chunk) < 2:
            raise ValueError(f"{label} produced no content-token region.")
        for index, token_weight in enumerate(chunk[1:], start=1):
            token = token_weight[0]
            if isinstance(token, numbers.Integral) and int(token) == 49407:
                return index
            if isinstance(token, torch.Tensor):
                raise ValueError(
                    "Textual-inversion embedding tokens inside <...> are not supported because "
                    "their expanded row count cannot be recovered from CONDITIONING metadata."
                )
        raise ValueError(
            f"Could not find SDXL CLIP EOS token 49407 in {label}; make sure the input is "
            "ComfyUI's standard SDXL CLIP-L + CLIP-G object."
        )

    @classmethod
    def _clip_content_indices(cls, tokens, encoded_length):
        if not isinstance(tokens, dict) or "l" not in tokens or "g" not in tokens:
            raise ValueError(
                "The CLIP input must tokenize as SDXL CLIP-L + CLIP-G ('l' and 'g' token streams)."
            )
        l_chunks = tokens["l"]
        g_chunks = tokens["g"]
        if len(l_chunks) != len(g_chunks):
            raise ValueError(
                f"SDXL CLIP-L and CLIP-G produced different chunk counts: {len(l_chunks)} and {len(g_chunks)}."
            )
        indices = []
        offset = 0
        for chunk_index, (l_chunk, g_chunk) in enumerate(zip(l_chunks, g_chunks)):
            if len(l_chunk) != len(g_chunk):
                raise ValueError(
                    f"SDXL CLIP chunk {chunk_index} has different L/G lengths: "
                    f"{len(l_chunk)} and {len(g_chunk)}."
                )
            l_eos = cls._clip_eos_index(l_chunk, f"CLIP-L chunk {chunk_index}")
            g_eos = cls._clip_eos_index(g_chunk, f"CLIP-G chunk {chunk_index}")
            # Match the artist exporter: retain a position if either tower has
            # content there. The shorter tower's channel half stays unchanged.
            indices.extend(range(offset + 1, offset + max(l_eos, g_eos)))
            offset += len(l_chunk)
        if offset != encoded_length:
            raise ValueError(
                f"CLIP token chunks describe {offset} rows but encoding returned {encoded_length}; "
                "expanded/custom CLIP tokens are not supported in <...> spans."
            )
        return indices

    @classmethod
    def _clip_unit_weight_tokens(cls, tokens):
        unit = {}
        for name, chunks in tokens.items():
            if name not in {"l", "g"}:
                unit[name] = chunks
                continue
            unit[name] = [
                [(token_weight[0], 1.0) for token_weight in chunk]
                for chunk in chunks
            ]
        return unit

    @classmethod
    def _clip_flat_weights(cls, tokens, encoded_length, tower=None):
        l_chunks = tokens["l"]
        g_chunks = tokens["g"]
        weights = []
        for chunk_index, (l_chunk, g_chunk) in enumerate(zip(l_chunks, g_chunks)):
            if len(l_chunk) != len(g_chunk):
                raise ValueError(
                    f"SDXL CLIP chunk {chunk_index} has different L/G lengths: "
                    f"{len(l_chunk)} and {len(g_chunk)}."
                )
            for token_index, (l_token, g_token) in enumerate(zip(l_chunk, g_chunk)):
                l_weight = float(l_token[1])
                g_weight = float(g_token[1])
                if not math.isfinite(l_weight) or not math.isfinite(g_weight):
                    raise ValueError("CLIP token weights must be finite.")
                weights.append(g_weight if tower == "g" else l_weight)
        if len(weights) != encoded_length:
            raise ValueError(
                f"CLIP token weights describe {len(weights)} rows but encoding returned {encoded_length}."
            )
        return torch.tensor(weights, dtype=torch.float32)

    @classmethod
    def _clip_mask_span_tokens(cls, unit_tokens, empty_tokens, start, end, towers=("l", "g")):
        masked = cls._clip_unit_weight_tokens(unit_tokens)
        for name in towers:
            empty_chunks = empty_tokens.get(name)
            if not empty_chunks:
                raise ValueError(f"The SDXL CLIP empty prompt did not provide a {name!r} token stream.")
            template = empty_chunks[0]
            offset = 0
            for chunk_index, chunk in enumerate(masked[name]):
                if len(template) != len(chunk):
                    raise ValueError(
                        f"The empty CLIP-{name.upper()} chunk has {len(template)} tokens but "
                        f"prompt chunk {chunk_index} has {len(chunk)}."
                    )
                for token_index in range(len(chunk)):
                    flat_index = offset + token_index
                    if start <= flat_index < end:
                        chunk[token_index] = (template[token_index][0], 1.0)
                offset += len(chunk)
        return masked

    @staticmethod
    def _encode_clip_tokens(clip, tokens, label):
        encoded, _pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        if not isinstance(encoded, torch.Tensor) or encoded.ndim != 3 or encoded.shape[-1] != 2048:
            shape = tuple(encoded.shape) if isinstance(encoded, torch.Tensor) else type(encoded)
            raise ValueError(f"{label} must encode to [batch, tokens, 2048] SDXL context, got {shape}.")
        return encoded

    @classmethod
    def _encode_clip_span(cls, clip, span, weighting_mode, index):
        mode = cls._normalize_weighting_mode(weighting_mode)
        if mode == "jina_context":
            raise ValueError("Jina context-aware weighting is not a valid SDXL CLIP weighting mode.")
        tokens = clip.tokenize(span)
        if mode == "comfy":
            return tokens, cls._encode_clip_tokens(clip, tokens, f"CLIP span {index}")

        unit_tokens = cls._clip_unit_weight_tokens(tokens)
        full = cls._encode_clip_tokens(clip, unit_tokens, f"CLIP span {index}")
        token_weights = {tower: cls._clip_flat_weights(tokens, full.shape[1], tower) for tower in ("l", "g")}
        if mode == "a111":
            weights = torch.cat([
                token_weights[tower].view(1, -1, 1).expand(1, -1, width)
                for tower, width in (("l", 768), ("g", 1280))
            ], dim=-1).to(device=full.device, dtype=full.dtype)
            return tokens, full * weights

        weighted = full.clone()
        # Match counterfactual positions independently in each tokenizer. Share
        # an encode when both streams happen to use the same weighted span.
        spans = {}
        for tower in ("l", "g"):
            for start, end, weight in cls._weighted_token_spans(token_weights[tower]):
                spans.setdefault((start, end, weight), []).append(tower)
        if spans:
            empty_tokens = cls._clip_unit_weight_tokens(clip.tokenize(""))
            for (start, end, weight), towers in spans.items():
                masked_tokens = cls._clip_mask_span_tokens(unit_tokens, empty_tokens, start, end, towers)
                masked = cls._encode_clip_tokens(
                    clip,
                    masked_tokens,
                    f"masked CLIP span {index} tokens {start}:{end}",
                )
                for tower in towers:
                    channels = slice(0, 768) if tower == "l" else slice(768, 2048)
                    weighted[..., channels] = weighted[..., channels] + (float(weight) - 1.0) * (full[..., channels] - masked[..., channels])
        return tokens, weighted

    @classmethod
    def _encode_clip_spans(cls, clip, clip_spans, weighting_mode="ComfyUI"):
        contexts = []
        details = []
        for index, span in enumerate(clip_spans):
            tokens, encoded = cls._encode_clip_span(clip, span, weighting_mode, index)
            content_indices = cls._clip_content_indices(tokens, encoded.shape[1])
            if content_indices:
                contexts.append(encoded[:, content_indices, :])
            details.append((span, len(content_indices)))
        if not contexts:
            return None, details
        batch_size = max(context.shape[0] for context in contexts)
        broadcast = []
        for index, context in enumerate(contexts):
            if context.shape[0] == batch_size:
                broadcast.append(context)
            elif context.shape[0] == 1:
                broadcast.append(context.expand(batch_size, -1, -1))
            else:
                raise ValueError(
                    f"CLIP span {index} has batch {context.shape[0]}; expected 1 or {batch_size}."
                )
        return torch.cat(broadcast, dim=1), details

    def encode(
        self,
        clip,
        jina_model,
        jina_adapter,
        text,
        padding_mode="Nearest-77",
        cross_attention_mask=True,
        weighting_mode="ComfyUI",
        prompt_normalization="training-compatible edges",
        clip_weighting_mode="ComfyUI",
    ):
        _load_models_gpu(
            [jina_model.patcher, jina_adapter.patcher],
            force_full_load=True,
        )
        jina_markup, clip_spans = self._extract_clip_spans(text)
        normalized_markup = self.normalize_prompt(jina_markup, prompt_normalization)
        clean_text, selected_character_weights, context_character_weights = self._parse_mixed_jina_weights(
            normalized_markup
        )

        input_ids, attention_mask, selected_token_weights = self._tokenize(
            jina_model.tokenizer,
            clean_text,
            selected_character_weights,
            jina_model.max_length,
        )
        context_ids, context_mask, context_token_weights = self._tokenize(
            jina_model.tokenizer,
            clean_text,
            context_character_weights,
            jina_model.max_length,
        )
        if not torch.equal(input_ids, context_ids) or not torch.equal(attention_mask, context_mask):
            raise RuntimeError("Internal mixed-weight tokenization produced inconsistent Jina token IDs.")
        text_token_count = input_ids.shape[1]
        target = self._padding_target(text_token_count, padding_mode)
        input_ids, attention_mask, selected_token_weights = self._pad_model_inputs(
            jina_model.tokenizer,
            input_ids,
            attention_mask,
            selected_token_weights,
            target,
        )
        _context_ids, _context_mask, context_token_weights = self._pad_model_inputs(
            jina_model.tokenizer,
            context_ids,
            context_mask,
            context_token_weights,
            target,
        )

        parameter = _first_parameter(jina_model.model)
        input_ids = input_ids.to(parameter.device)
        attention_mask = attention_mask.to(parameter.device)
        final_state, selected, pooled = jina_model.encode(input_ids, attention_mask)
        adapter_mask = attention_mask
        prompt, final_pooled = self._run_adapter(
            jina_adapter,
            final_state,
            selected,
            pooled,
            adapter_mask,
        )

        masked_cache = {}
        original_position_ids = None

        def conditioning_without_span(start, end):
            nonlocal original_position_ids
            key = (int(start), int(end))
            if key not in masked_cache:
                masked_ids, span_mask = self._mask_input_span(
                    jina_model.tokenizer,
                    input_ids,
                    attention_mask,
                    start,
                    end,
                )
                if original_position_ids is None:
                    original_position_ids = self._original_position_ids(
                        jina_model,
                        jina_model.tokenizer,
                        input_ids,
                        attention_mask,
                    )
                masked_final, masked_selected, masked_pooled = self._encode_position_preserving(
                    jina_model,
                    masked_ids,
                    span_mask,
                    original_position_ids,
                )
                masked_cache[key] = self._run_adapter(
                    jina_adapter,
                    masked_final,
                    masked_selected,
                    masked_pooled,
                    span_mask,
                )
            return masked_cache[key]

        context_spans = []
        if not bool(torch.eq(context_token_weights, 1).all()):
            prompt, final_pooled, context_spans = self._apply_context_aware_weighting(
                prompt,
                final_pooled,
                context_token_weights,
                conditioning_without_span,
            )
            adapter_mask = adapter_mask.clone()
            for start, end, weight in context_spans:
                if abs(float(weight)) <= 1e-5:
                    adapter_mask[:, start:end] = 0

        selected_spans = self._weighted_token_spans(selected_token_weights)
        if selected_spans:
            normalized_mode = self._normalize_weighting_mode(weighting_mode)
            if normalized_mode == "jina_context":
                raise ValueError("Jina context-aware is selected with [...] in this hybrid node, not by weighting_mode.")
            empty_prompt = None
            if normalized_mode == "comfy":
                empty_ids, empty_mask, _neutral_source = self._neutral_prompt_inputs(
                    jina_model.tokenizer,
                    input_ids,
                    attention_mask,
                )
                empty_ids = empty_ids.to(parameter.device)
                empty_mask = empty_mask.to(parameter.device)
                empty_final, empty_selected, empty_pooled = jina_model.encode(empty_ids, empty_mask)
                empty_prompt, _ = self._run_adapter(
                    jina_adapter,
                    empty_final,
                    empty_selected,
                    empty_pooled,
                    empty_mask,
                )
            prompt = self._apply_prompt_weighting(
                prompt,
                selected_token_weights,
                weighting_mode,
                empty_prompt=empty_prompt,
                masked_prompt_for_span=lambda start, end: conditioning_without_span(start, end)[0],
            )
            if normalized_mode == "comfy++":
                adapter_mask = adapter_mask.clone()
                for start, end, weight in selected_spans:
                    if abs(float(weight)) <= 1e-5:
                        adapter_mask[:, start:end] = 0

        clip_context, clip_details = self._encode_clip_spans(
            clip,
            clip_spans,
            weighting_mode=clip_weighting_mode,
        )
        prompt = prompt.float().cpu().contiguous()
        final_pooled = final_pooled.float().cpu().contiguous()
        adapter_mask = adapter_mask.float().cpu().contiguous()
        clip_token_count = 0
        reused_padding_tokens = 0
        output_padding_tokens = max(0, prompt.shape[1] - text_token_count)
        if clip_context is not None:
            clip_context = clip_context.float().cpu().contiguous()
            if prompt.shape[-1] != 2048:
                raise ValueError(
                    f"Jina adapter returned {prompt.shape[-1]} sequence channels; hybrid SDXL context requires 2048."
                )
            batch_size = max(prompt.shape[0], clip_context.shape[0])
            if prompt.shape[0] == 1 and batch_size > 1:
                prompt = prompt.expand(batch_size, -1, -1).contiguous()
                final_pooled = final_pooled.expand(batch_size, -1).contiguous()
                adapter_mask = adapter_mask.expand(batch_size, -1).contiguous()
            elif prompt.shape[0] != batch_size:
                raise ValueError(f"Jina conditioning batch {prompt.shape[0]} cannot match CLIP batch {batch_size}.")
            if clip_context.shape[0] == 1 and batch_size > 1:
                clip_context = clip_context.expand(batch_size, -1, -1).contiguous()
            elif clip_context.shape[0] != batch_size:
                raise ValueError(f"CLIP conditioning batch {clip_context.shape[0]} cannot match Jina batch {batch_size}.")
            clip_token_count = clip_context.shape[1]
            if cross_attention_mask:
                prompt, adapter_mask, reused_padding_tokens, output_padding_tokens = (
                    self._insert_auxiliary_before_output_padding(
                        prompt,
                        adapter_mask,
                        clip_context,
                        text_token_count,
                        padding_mode,
                    )
                )
            else:
                prompt = torch.cat([prompt, clip_context], dim=1)
                adapter_mask = torch.cat(
                    [adapter_mask, adapter_mask.new_ones(batch_size, clip_token_count)],
                    dim=1,
                )

        conditioning, mask_info = build_conditioning(
            prompt,
            final_pooled,
            adapter_mask,
            cross_attention_mask,
            jina_adapter.version,
        )
        conditioning[0][1].update(
            {
                "jina_hybrid_clip_spans": tuple(span for span, _count in clip_details),
                "jina_hybrid_clip_token_count": clip_token_count,
                "jina_hybrid_clean_text": clean_text,
                "jina_auxiliary_insert_index": text_token_count,
                "jina_auxiliary_reused_padding_tokens": reused_padding_tokens,
                "jina_auxiliary_output_padding_tokens": output_padding_tokens,
            }
        )
        info = (
            f"Adapter: {jina_adapter.version.upper()}\n"
            f"Jina text: {clean_text!r}\n"
            f"Jina tokens: {text_token_count} -> {target}\n"
            f"CLIP spans: {len(clip_details)}; content tokens appended: {clip_token_count}\n"
            f"Jina padding slots reused: {reused_padding_tokens}; final padding: {output_padding_tokens}\n"
            f"Jina weighting mode for (...): {weighting_mode}\n"
            f"CLIP weighting mode inside <...>: {clip_weighting_mode}\n"
            f"Jina context-aware [...] spans: {len(context_spans)}\n"
            f"SDXL conditioning: {tuple(prompt.shape)}{mask_info}\n"
            "CLIP BOS/EOS/padding: excluded\n"
            "Conditioning output: CPU fp32 (Forge cache)"
        )
        for index, (span, count) in enumerate(clip_details, start=1):
            info += f"\nCLIP span {index}: {span!r} -> {count} content tokens"
        return conditioning, info


class JinaSDXLArtistLibraryTextEncode(JinaSDXLTextEncode):
    """Encode normal text with Jina and append referenced artist-library rows."""

    @classmethod
    def _artist_weighting_mode(cls, mode):
        normalized = cls._normalize_weighting_mode(mode)
        if normalized not in {"a111", "comfy"}:
            raise ValueError("Artist-library clip_weighting_mode supports only A111 and ComfyUI.")
        return normalized

    @staticmethod
    def _cached_artist_clip_key(library):
        library.refresh()
        if library.clip_comfy_baseline is not None:
            metadata = library.manifest.get("clip_comfy_baseline", {})
            return ("stored", metadata.get("cache_id", library._base_signature))
        with library._lookup_cache_lock:
            keys = {key[2] for key in library._lookup_cache
                    if len(key) == 4 and key[:2] == ("artist_clip_baseline", "comfy")}
        if len(keys) > 1:
            raise RuntimeError(
                "Multiple CLIP baselines are cached for this library. Use Auto-Add Missing with the intended "
                "CLIP input to select its source explicitly, or use A111 artist weighting."
            )
        return next(iter(keys), None)

    @staticmethod
    def _artist_clip_cache_key(clip):
        if clip is None:
            return None
        # Retain only a lightweight identity token in the CPU result cache;
        # never keep a CLIP model alive through an artist-conditioning cache key.
        token = _ARTIST_CLIP_CACHE_IDS.setdefault(clip, object())
        patcher = getattr(clip, "patcher", None)
        return token, str(getattr(patcher, "patches_uuid", ""))

    @torch.inference_mode()
    def _artist_clip_baseline(self, library, entry, mode, clip, cache_key):
        length_l = int(entry["clip_l_content_tokens"])
        length_g = int(entry["clip_g_content_tokens"])
        count = max(length_l, length_g)
        if library.clip_comfy_baseline is not None:
            return library.clip_comfy_baseline[1:1 + count]
        # All entries share the same empty 77-position ComfyUI baseline.
        key = ("artist_clip_baseline", mode, cache_key, None)
        with library._lookup_cache_lock:
            cached = library._lookup_cache.get(key)
            if cached is not None:
                library._lookup_cache.move_to_end(key)
                return cached[0][1:1 + count]
        if clip is None:
            raise RuntimeError(
                "No empty CLIP baseline is cached or stored for ComfyUI artist weighting. Enable "
                "save_comfyui_baseline in Build / Extend Library using the source SDXL CLIP model, or choose A111."
            )
        baseline = self._encode_comfy_baseline(clip)
        library._cache_put(key, (baseline,))
        return baseline[1:1 + count]

    @staticmethod
    @torch.inference_mode()
    def _encode_comfy_baseline(clip):
        if clip is None:
            raise RuntimeError("Connect the library's source SDXL CLIP model to create its ComfyUI baseline.")
        encoder = clip.clone()
        encoder.clip_layer(-2)
        tokens = JinaSDXLHybridClipTextEncode._clip_unit_weight_tokens(encoder.tokenize(""))
        for tower in ("l", "g"):
            if tower not in tokens or len(tokens[tower]) != 1 or len(tokens[tower][0]) != 77:
                raise ValueError("Artist weighting requires standard 77-position SDXL CLIP-L/G chunks.")
        baseline = JinaSDXLHybridClipTextEncode._encode_clip_tokens(encoder, tokens, "artist weighting baseline")
        if baseline.shape[:2] != (1, 77):
            raise ValueError("Artist weighting CLIP baseline must have shape [1, 77, 2048].")
        baseline = baseline[0].detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        if not bool(torch.isfinite(baseline).all()):
            raise ValueError("CLIP returned non-finite artist-weighting baseline values.")
        return baseline

    def _lookup_artist_context(self, library, references, mode, clip):
        library.refresh()
        normalized = self._artist_weighting_mode(mode)
        if normalized == "a111":
            return self._lookup_weighted_artist_context(library, references)
        key = self._cached_artist_clip_key(library) if library.clip_comfy_baseline is not None else (
            self._artist_clip_cache_key(clip) if clip is not None else (
            self._cached_artist_clip_key(library) if any(weight != 1.0 for _name, weight in references) else None)
        )
        return library.lookup_weighted(
            references, weighting_mode=normalized, baseline_cache_key=key,
            baseline_for_entry=lambda entry: self._artist_clip_baseline(library, entry, normalized, clip, key),
        )

    @staticmethod
    def _extract_artist_spans(text):
        """Remove unescaped <...> regions without exposing them to Jina."""
        jina = []
        artist_spans = []
        current = []
        in_artist_span = False
        index = 0
        while index < len(text):
            character = text[index]
            if character == "\\" and index + 1 < len(text):
                target = current if in_artist_span else jina
                target.extend((character, text[index + 1]))
                index += 2
                continue
            if character == "<":
                if in_artist_span:
                    raise ValueError(
                        "Nested <...> artist-library spans are not supported; "
                        "escape a literal '<' as \\<."
                    )
                in_artist_span = True
                current = []
                index += 1
                continue
            if character == ">":
                if not in_artist_span:
                    jina.append(character)
                else:
                    span = "".join(current).strip()
                    if not span:
                        raise ValueError("Empty <...> artist-library span in prompt.")
                    artist_spans.append(span)
                    in_artist_span = False
                    current = []
                index += 1
                continue
            (current if in_artist_span else jina).append(character)
            index += 1
        if in_artist_span:
            raise ValueError("Unclosed <...> artist-library span in prompt.")
        return "".join(jina), artist_spans

    @staticmethod
    def _split_artist_span(span):
        """Split a span on top-level commas, with quotes and escapes available."""
        parts = []
        current = []
        stack = []
        quote = None
        matching = {")": "(", "]": "["}
        index = 0
        while index < len(span):
            character = span[index]
            if character == "\\" and index + 1 < len(span):
                current.append(span[index + 1])
                index += 2
                continue
            if quote is not None:
                if character == quote:
                    quote = None
                else:
                    current.append(character)
                index += 1
                continue
            if character == '"':
                quote = character
                index += 1
                continue
            if character in "([":
                stack.append(character)
                current.append(character)
                index += 1
                continue
            if character in matching:
                if not stack or stack[-1] != matching[character]:
                    raise ValueError(f"Unmatched {character!r} in artist-library span <{span}>.")
                stack.pop()
                current.append(character)
                index += 1
                continue
            if character == "," and not stack:
                part = "".join(current).strip()
                if not part:
                    raise ValueError(f"Empty artist name in artist-library span <{span}>.")
                parts.append(part)
                current = []
                index += 1
                continue
            current.append(character)
            index += 1

        if quote is not None:
            raise ValueError(f"Unclosed quote in artist-library span <{span}>.")
        if stack:
            raise ValueError(f"Unclosed weighting group in artist-library span <{span}>.")
        part = "".join(current).strip()
        if not part:
            raise ValueError(f"Empty artist name in artist-library span <{span}>.")
        parts.append(part)
        return parts

    @staticmethod
    def _outer_weighting_wrapper(value):
        if len(value) < 2 or value[0] not in "([":
            return None
        closing = ")" if value[0] == "(" else "]"
        if value[-1] != closing:
            return None
        depth = 0
        for index, character in enumerate(value):
            if character == value[0]:
                depth += 1
            elif character == closing:
                depth -= 1
                if depth == 0 and index != len(value) - 1:
                    return None
        return value[0] if depth == 0 else None

    @classmethod
    def _parse_artist_reference(cls, value):
        value = value.strip()
        wrapper = cls._outer_weighting_wrapper(value)
        weight = 1.0
        if wrapper is not None:
            inner = value[1:-1].strip()
            default_weight = 1.1 if wrapper == "(" else 1.0 / 1.1
            explicit = re.fullmatch(
                r"(?s)(.*?):\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*",
                inner,
            )
            if explicit is None:
                value = inner
                weight = default_weight
            else:
                value = explicit.group(1).strip()
                weight = float(explicit.group(2))
        if not value:
            raise ValueError("Artist-library weighting contains an empty artist name.")
        if not math.isfinite(weight):
            raise ValueError(f"Artist-library weight for {value!r} must be finite.")
        return value, weight

    @classmethod
    def _parse_artist_spans(cls, spans):
        references = []
        for span in spans:
            for value in cls._split_artist_span(span):
                references.append(cls._parse_artist_reference(value))
        return references

    @staticmethod
    def _lookup_weighted_artist_context(artist_library, references):
        if not references:
            return None, [], False
        if not isinstance(artist_library, SDXLArtistConditioningLibrary):
            raise TypeError("artist_library must come from Load SDXL Artist Conditioning Library.")
        sequence, details, cache_hit = artist_library.lookup_weighted(references)
        if sequence is not None:
            if sequence.device.type != "cpu":
                raise RuntimeError("Artist-library cache must remain on CPU for ComfyUI VRAM management.")
            if sequence.ndim != 3 or sequence.shape[0] != 1 or sequence.shape[-1] != 2048:
                raise RuntimeError(
                    f"Artist-library cache returned {tuple(sequence.shape)}; expected [1, tokens, 2048]."
                )
        return sequence, details, cache_hit

    def encode(
        self,
        jina_model,
        jina_adapter,
        artist_library,
        text,
        padding_mode="Nearest-77",
        cross_attention_mask=True,
        prompt_normalization="training-compatible edges",
        weighting_mode="Jina context-aware",
        clip_weighting_mode="A111",
        clip=None,
    ):
        jina_markup, artist_spans = self._extract_artist_spans(text)
        references = self._parse_artist_spans(artist_spans)
        # Resolve names before the expensive Jina forward so typos fail quickly.
        artist_context, artist_details, artist_cache_hit = self._lookup_artist_context(
            artist_library,
            references,
            clip_weighting_mode,
            clip,
        )
        encoded = self._encode(
            jina_model,
            jina_adapter,
            jina_markup,
            padding_mode,
            cross_attention_mask,
            weighting_mode=weighting_mode,
            prompt_normalization=prompt_normalization,
            return_tensors=True,
        )

        prompt = encoded["prompt"]
        final_pooled = encoded["pooled"]
        adapter_mask = encoded["mask"]
        artist_token_count = 0
        reused_padding_tokens = 0
        output_padding_tokens = max(0, prompt.shape[1] - encoded["text_token_count"])
        if artist_context is not None:
            artist_context = artist_context.float().cpu().contiguous()
            if prompt.shape[-1] != 2048:
                raise ValueError(
                    f"Jina adapter returned {prompt.shape[-1]} sequence channels; "
                    "artist-library SDXL context requires 2048."
                )
            if artist_context.shape[0] == 1 and prompt.shape[0] > 1:
                artist_context = artist_context.expand(prompt.shape[0], -1, -1).contiguous()
            elif artist_context.shape[0] != prompt.shape[0]:
                raise ValueError(
                    f"Artist-library batch {artist_context.shape[0]} cannot match Jina batch {prompt.shape[0]}."
                )
            artist_token_count = artist_context.shape[1]
            if cross_attention_mask:
                prompt, adapter_mask, reused_padding_tokens, output_padding_tokens = (
                    self._insert_auxiliary_before_output_padding(
                        prompt,
                        adapter_mask,
                        artist_context,
                        encoded["text_token_count"],
                        padding_mode,
                    )
                )
            else:
                prompt = torch.cat([prompt, artist_context], dim=1)
                adapter_mask = torch.cat(
                    [adapter_mask, adapter_mask.new_ones(prompt.shape[0], artist_token_count)],
                    dim=1,
                )

        conditioning, mask_info = build_conditioning(
            prompt,
            final_pooled,
            adapter_mask,
            cross_attention_mask,
            jina_adapter.version,
        )
        library_details = [detail for detail in artist_details if detail.get("kind") != "punctuation"]
        resolved_names = tuple(detail["resolved"] for detail in library_details)
        metadata = conditioning[0][1]
        metadata.update(
            {
                "sdxl_artist_conditioning_names": resolved_names,
                "jina_artist_library_spans": tuple(artist_spans),
                "jina_artist_library_requests": tuple(detail["requested"] for detail in library_details),
                "jina_artist_library_weights": tuple(detail["weight"] for detail in library_details),
                "jina_artist_library_stored_token_counts": tuple(
                    detail["stored_count"] for detail in library_details
                ),
                "jina_artist_library_appended_token_counts": tuple(
                    detail["appended_count"] for detail in library_details
                ),
                "jina_artist_library_token_count": artist_token_count,
                "jina_artist_library_cache_hit": artist_cache_hit,
                "jina_artist_library_clean_text": encoded["clean_text"],
                "jina_artist_library_content_only": True,
                "jina_artist_library_clip_weighting_mode": clip_weighting_mode,
                "jina_artist_library_jina_weighting_mode": weighting_mode,
                "jina_auxiliary_insert_index": encoded["text_token_count"],
                "jina_auxiliary_reused_padding_tokens": reused_padding_tokens,
                "jina_auxiliary_output_padding_tokens": output_padding_tokens,
            }
        )

        info = (
            f"Adapter: {jina_adapter.version.upper()}\n"
            f"Jina text: {encoded['clean_text']!r}\n"
            f"Jina tokens: {encoded['text_token_count']} -> {encoded['target']}\n"
            f"Artist spans: {len(artist_spans)}; lookups: {len(library_details)}; "
            f"content tokens appended: {artist_token_count}\n"
            f"Jina padding slots reused: {reused_padding_tokens}; final padding: {output_padding_tokens}\n"
            f"Artist row cache: {'hit' if artist_cache_hit else 'miss'} (bounded CPU LRU)\n"
            f"SDXL conditioning: {tuple(prompt.shape)}{mask_info}\n"
            "Artist BOS/EOS/padding: excluded by the exported library\n"
            f"Jina weighting mode: {weighting_mode}\n"
            f"Artist CLIP weighting mode: {clip_weighting_mode}\n"
            "Pooled conditioning: Jina adapter\n"
            "Conditioning output: CPU fp32 (Forge cache)"
        )
        if encoded["weighting_details"] != "none":
            info += f"\nJina weighting: {encoded['weighting_details']}"
        for index, detail in enumerate(artist_details, start=1):
            label = "CLIP punctuation" if detail.get("kind") == "punctuation" else "Artist"
            info += (
                f"\n{label} {index}: {detail['requested']!r} -> {detail['resolved']!r}, "
                f"weight={detail['weight']:g}, content tokens={detail['appended_count']}"
            )
        return conditioning, info


class JinaSDXLArtistLibraryAutoExtendTextEncode(JinaSDXLArtistLibraryTextEncode):
    """Use cached artist rows, lazily encode and persist missing names with SDXL CLIP."""

    @classmethod
    def _parse_artist_spans(cls, spans):
        # None is an internal punctuation sentinel, never an artist name. Only
        # the exact standalone <,> syntax is special; ordinary list splitting,
        # quoting and artist weights still use the existing parser unchanged.
        references = []
        for span in spans:
            references.extend([(None, 1.0)] if span.strip() == "," else super()._parse_artist_spans([span]))
        return references

    def _cached_comma(self, clip=None):
        cached = getattr(self, "_comma_context_cache", None)
        if cached is not None and (clip is None or cached[0] == self._artist_clip_cache_key(clip)):
            return cached
        return None

    def _comma_context(self, clip):
        cached = self._cached_comma(clip)
        cache_hit = cached is not None
        if cached is None:
            if clip is None:
                raise RuntimeError("Connect an SDXL CLIP model to encode <,> punctuation for the first time.")
            # A literal comma, without the library's artist prefix/format. Reuse
            # the standard penultimate, unit-weight, content-only L/G encoder.
            _name, _prompt, rows, _length_l, _length_g = self._create_artist_rows(clip, [","], "{name}")[0]
            cached = (self._artist_clip_cache_key(clip), rows.unsqueeze(0).contiguous())
            # One small CPU fp32 tensor per node. The key contains no model
            # reference, so this cache cannot keep the CLIP model loaded.
            self._comma_context_cache = cached
        return cached[1], cache_hit

    def _lookup_artist_context(self, library, references, mode, clip):
        if not any(name is None for name, _weight in references):
            return super()._lookup_artist_context(library, references, mode, clip)
        self._artist_weighting_mode(mode)
        # Resolve all artist rows in one lookup/read, then splice punctuation
        # into the requested positions. No per-boundary safetensors reads.
        artists = [(name, weight) for name, weight in references if name is not None]
        context, details, artist_hit = super()._lookup_artist_context(library, artists, mode, clip)
        comma, comma_hit = self._comma_context(clip)
        contexts, ordered_details = [], []
        artist_index, offset = 0, 0
        for name, _weight in references:
            if name is None:
                contexts.append(comma)
                ordered_details.append({
                    "requested": "<,>", "resolved": ",", "weight": 1.0,
                    "stored_count": 0, "appended_count": comma.shape[1], "kind": "punctuation",
                })
            else:
                detail = details[artist_index]
                count = detail["appended_count"]
                if count:
                    contexts.append(context[:, offset:offset + count])
                ordered_details.append(detail)
                artist_index += 1
                offset += count
        return torch.cat(contexts, dim=1).contiguous(), ordered_details, comma_hit and (artist_hit or not artists)

    @staticmethod
    @torch.inference_mode()
    def _create_artist_rows(clip, names, artist_format, batch_size=16):
        if clip is None:
            raise RuntimeError("Connect an SDXL CLIP-L + CLIP-G model to create missing artist conditioning.")
        # Match the standalone exporter: unnormalized penultimate L/G sequence
        # states. Clone only options, sharing model storage under ComfyUI's manager.
        encoder = clip.clone()
        encoder.clip_layer(-2)
        prepared = []
        for name in names:
            prompt = artist_format.format(name=name)
            if not prompt.strip():
                raise ValueError(f"The library's artist_format produces an empty prompt for {name!r}.")
            tokens = encoder.tokenize(prompt, disable_weights=True)
            if not isinstance(tokens, dict) or "l" not in tokens or "g" not in tokens:
                raise ValueError("Artist fallback requires an SDXL CLIP-L + CLIP-G model.")
            lengths = []
            for tower in ("l", "g"):
                chunks = tokens[tower]
                if len(chunks) != 1 or len(chunks[0]) != 77:
                    raise ValueError(f"Artist {name!r} must fit in one 77-position CLIP-{tower.upper()} chunk.")
                if any(not isinstance(pair[0], numbers.Integral) for pair in chunks[0]):
                    raise ValueError("Textual-inversion embeddings are not supported in persisted artist entries.")
                if int(chunks[0][0][0]) != 49406:
                    raise ValueError("Artist fallback requires standard SDXL CLIP BOS/EOS tokens.")
                lengths.append(JinaSDXLHybridClipTextEncode._clip_eos_index(chunks[0], f"artist {name!r} CLIP-{tower}") - 1)
            if max(lengths) == 0:
                raise ValueError(f"Artist {name!r} tokenizes to no CLIP content.")
            # Disable every parsed scalar explicitly so one stored entry can be
            # reused with any inference weight, including names containing ().
            tokens = JinaSDXLHybridClipTextEncode._clip_unit_weight_tokens(tokens)
            prepared.append((name, prompt, tokens, lengths))

        additions = []
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start:start + batch_size]
            tokens = {tower: [item[2][tower][0] for item in batch] for tower in ("l", "g")}
            # ComfyUI treats token chunks as independent batch rows, then
            # concatenates their sequence outputs. This batches all missing
            # artists without allowing attention between artist prompts.
            encoded = JinaSDXLHybridClipTextEncode._encode_clip_tokens(encoder, tokens, "new artist batch")
            if encoded.shape[:2] != (1, 77 * len(batch)):
                raise ValueError(f"Unexpected artist CLIP batch shape: {tuple(encoded.shape)}.")
            for index, (name, prompt, _tokens, (length_l, length_g)) in enumerate(batch):
                offset = 77 * index + 1
                sequence = encoded[0, offset:offset + max(length_l, length_g)]
                sequence = sequence.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
                additions.append((name, prompt, sequence, length_l, length_g))
        return additions

    def encode(
        self, jina_model, jina_adapter, artist_library, text,
        padding_mode="Nearest-77", cross_attention_mask=True,
        prompt_normalization="training-compatible edges", clip=None, library_storage="sidecar",
        weighting_mode="Jina context-aware", clip_weighting_mode="A111",
    ):
        _markup, spans = self._extract_artist_spans(text)
        references = self._parse_artist_spans(spans)
        self._artist_weighting_mode(clip_weighting_mode)
        added = artist_library.ensure_artists(
            (name for name, _weight in references if name is not None),
            lambda names, template: self._create_artist_rows(clip, names, template),
            storage_mode=library_storage,
        )
        conditioning, info = super().encode(
            jina_model, jina_adapter, artist_library, text,
            padding_mode=padding_mode, cross_attention_mask=cross_attention_mask,
            prompt_normalization=prompt_normalization,
            weighting_mode=weighting_mode, clip_weighting_mode=clip_weighting_mode, clip=clip,
        )
        conditioning[0][1]["jina_artist_library_added_names"] = tuple(added)
        comma_count = sum(name is None for name, _weight in references)
        if comma_count:
            conditioning[0][1]["jina_artist_library_comma_spans"] = comma_count
            conditioning[0][1]["jina_artist_library_comma_tokens_per_span"] = self._comma_context_cache[1].shape[1]
            info += (
                f"\nCLIP comma spans: {comma_count} (node-local CPU cache; no library writes)"
                "\nComma rows are independently encoded, not joint artist/punctuation contextualization."
            )
        info += f"\nNew artist entries saved: {len(added)}"
        info += f"\nLibrary storage: {library_storage}"
        return conditioning, info
