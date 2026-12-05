"""Keep Jina/artist syntax intact through Forge's upstream prompt parsers."""
import re
import uuid

_active_config = None
_installed = False


def set_active_config(config):
    global _active_config
    _active_config = config


def _shield(text, *, angles=False, weights=False, network_names=()):
    replacements = {}
    prefix = '\ue000' + uuid.uuid4().hex
    output = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == '\\' and index + 1 < len(text):
            # Hide escaped angle delimiters too: Forge's extra-network regex
            # itself does not honor escaping.
            if angles and text[index + 1] == '<':
                end = text.find(r'\>', index + 2)
                if end >= 0:
                    literal = text[index:end + 2]
                    token = prefix + str(len(replacements)) + '\ue001'
                    replacements[token] = literal
                    output.append(token)
                    index = end + 2
                    continue
            output.append(text[index:index + 2])
            index += 2
            continue
        if (angles and char == '<') or (weights and char == '['):
            closer = '>' if char == '<' else ']'
            depth, end, colons, has_pipe = 1, index + 1, 0, False
            while end < len(text):
                if text[end] == '\\':
                    end += 2
                    continue
                if text[end] == char:
                    depth += 1
                elif text[end] == closer:
                    depth -= 1
                    if depth == 0:
                        break
                elif depth == 1 and text[end] == ':':
                    colons += 1
                elif depth == 1 and text[end] == '|':
                    has_pipe = True
                end += 1
            if depth == 0:
                literal = text[index:end + 1]
                network = re.match(r'<(\w+):', literal) if char == '<' else None
                is_network = network is not None and network.group(1) in network_names
                # Two-colon before/after schedules and alternation keep Forge
                # semantics. A one-colon square span belongs to Jina weighting.
                protect = not is_network and (char == '<' or (colons <= 1 and not has_pipe))
                if protect:
                    token = prefix + str(len(replacements)) + '\ue001'
                    replacements[token] = literal
                    output.append(token)
                    index = end + 1
                    continue
        output.append(char)
        index += 1
    return ''.join(output), replacements


def _restore(text, replacements):
    for token, original in replacements.items():
        text = text.replace(token, original)
    return text


def install_prompt_patches():
    global _installed
    if _installed:
        return
    from modules import extra_networks, prompt_parser

    original_schedules = prompt_parser.get_learned_conditioning_prompt_schedules
    original_multicond = prompt_parser.get_multicond_prompt_list
    original_extra = extra_networks.parse_prompt

    def schedules(prompts, *args, **kwargs):
        if _active_config is None:
            return original_schedules(prompts, *args, **kwargs)
        protected, mappings = [], {}
        for prompt in prompts:
            value, mapping = _shield(prompt, weights=True,
                angles=_active_config.conditioning_mode != 'Jina only')
            protected.append(value)
            mappings.update(mapping)
        result = original_schedules(protected, *args, **kwargs)
        return [[[step, _restore(text, mappings)] for step, text in schedule] for schedule in result]

    def multicond(prompts):
        if _active_config is None or _active_config.conditioning_mode == 'Jina only':
            return original_multicond(prompts)
        protected = prompt_parser.SdConditioning([], copy_from=prompts)
        mappings = {}
        for prompt in prompts:
            value, mapping = _shield(prompt, angles=True)
            protected.append(value)
            mappings.update(mapping)
        indices, flat, lookup = original_multicond(protected)
        flat[:] = [_restore(prompt, mappings) for prompt in flat]
        return indices, flat, {_restore(prompt, mappings): index for prompt, index in lookup.items()}

    def extra(prompt):
        if _active_config is None or _active_config.conditioning_mode == 'Jina only':
            return original_extra(prompt)
        names = set(extra_networks.extra_network_registry) | set(getattr(extra_networks, 'extra_network_aliases', {}))
        protected, mapping = _shield(prompt, angles=True, network_names=names)
        clean, networks = original_extra(protected)
        return _restore(clean, mapping), networks

    prompt_parser.get_learned_conditioning_prompt_schedules = schedules
    prompt_parser.get_multicond_prompt_list = multicond
    extra_networks.parse_prompt = extra
    _installed = True
