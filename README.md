# Jina CLIP v2 SDXL Adapter V2/V3 for Forge Neo
## Fully vibecoded

Replaces SDXL CLIP-L/G conditioning with Jina CLIP v2 + adapter.
The conditioning and artist-library code is ported from the ComfyUI custom node code.

- [jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2)
- [Adapter+UNet](https://huggingface.co/TheRemixer/Mugen-Jina-V2.0)

## Installation

- Install this repo under Forge Neo's `extensions/` directory
- Disable "Remove Comments from Prompts" in sd-webui's settings tab. 

- MugenJinaV2 should be installed in your checkpoint location.
- Jina-Clip-V2 should be installed in **one** of the following places `models/text_encoder`, `models/llm`, `models/LLM`, `models/Jina`.
- Adapter should be installed in **one** of the following places `models/llm_adapter`, `models/llm_adapters`, `models/LLM_Adapters`, `models/Jina_Adapters`.
- Artist libraries installed into `models/sdxl_artist_conditioning` with the .json too.


## Usage

Scroll Down in the `txt2img` section to `Jina CLIP v2 SDXL Adapter (V3)` and enable it. Select the Jina model, adapter, and if using the artist library scroll down to the `Artist library / selective CLIP` tab, **set the conditioning mode to Artist library** and select the artist library to use. Then make sure that MugenJina is loaded as the checkpoint. Then use as normal.

## TDM turbo LoRA

Load the turbo LoRA normally (for example
`<lora:MugenJina_TDM_6step:1>`), set **Euler** and **CFG 1**, then in the Jina extension settings enable
Jina and select **Sampling preset → TDM turbo (6 steps)**. The preset applies
the fixed six-step schedule. Your selected UNet, LoRAs, LoRA strengths, sampler,
and CFG remain under Forge's normal controls.

### Conditioning modes

| Conditioning mode | Meaning of `<...>` | CLIP requirement |
| --- | --- | --- |
| Jina only | Ordinary Jina text | None |
| Artist library | Stored names, e.g. `<(Alice:1.2), Bob>` | Artist Library |
| Live CLIP spans | Text encoded with CLIP-L/G, e.g. `<(Claude Monet:1.2)>` | Loaded SDXL CLIP or optional source checkpoint |

Jina always supplies pooled conditioning. Artist/live CLIP content rows are
inserted after real Jina tokens and before masked padding. CLIP BOS/EOS/padding
are excluded, retaining the union of both towers' content positions.

## Weighting and prompt syntax

| Jina weighting | Behavior |
| --- | --- |
| Jina context-aware | Re-encodes absent spans with later position IDs retained; affects sequence and pooled output |
| ComfyUI | Interpolates token rows from a position-aligned XLM-R mask-token baseline; pooled stays unweighted |
| A111 | Directly scales token rows; pooled stays unweighted |
| ComfyUI++ | Applies counterfactual differences across the whole contextual sequence; pooled stays unweighted |

`(text)` defaults to 1.1; `(text:weight)` sets an explicit weight. In Jina-only
and library modes, `[text]` defaults to 1/1.1 and `[text:weight]` uses the selected
Jina algorithm. Live CLIP mode matches the hybrid node: `()` uses the selected
Jina mode (ComfyUI, A111 or ComfyUI++), while `[]` independently selects
context-aware Jina weighting. They can nest: `([phrase:1.3]:0.5)`.
Unclosed groups and nonfinite weights raise errors. Counterfactual modes add
an encode per weighted span; multiple spans use a first-order approximation.

Artist/live CLIP weights use an independent selector. **A111** computes `w*H`;
**ComfyUI** computes `E+w*(H-E)` from aligned empty CLIP rows.
**ComfyUI++** re-encodes counterfactual CLIP spans independently per tower and
is available for live spans only. Stored artists are weighted as whole entries,
including exported prefixes/suffixes; changing a weight does not re-encode them.
A111 weight zero omits an entry; ComfyUI weight zero retains baseline rows.

While enabled, the extension protects its syntax from Forge's upstream parsers.
`[text:0.5]` means a Jina weight. For Forge schedules use explicit before/after
syntax: `[day:night:0.5]` or `[:text:0.5]`. Alternation `[red|blue]`, `AND`
outside angle spans, and registered `<lora:filename:1>` tags retain Forge behavior.
Escape literal delimiters with backslashes: `\<`, `\>`, `\(`, `\)`, `\[` and `\]`.

## Artist libraries

Select an exported `.safetensors` library in **Artist library / selective CLIP**.
Keep its same-stem `.json` and any `.additions` directory beside it.

```text
a woman on a beach, <(artist one:1.25), artist two>, sunset, <artist three>
```

Quote names containing commas (`<"Artist, Jr.">`) or escape the comma
(`<Artist\, Jr.>`). Unknown artists fail unless **Auto-add missing artists** is
enabled. Auto-add encodes unit-weight, unnormalized penultimate CLIP-L/G states
with the saved artist prompt format. Each artist must fit one 77-position chunk.
Additions use the source nodes' locked atomic sidecar/recoverable main-file writer.


**Build / extend artist library** creates libraries, adds names, saves ComfyUI
baselines, consolidates sidecars, and recalculates requested artists/baselines.
Paste an artist list or extract it from a server `.txt` file/caption directory
using a marker or regex. Check the list, then click **Build / extend library**.
Existing libraries retain their saved format/dtype and preserve unrequested artists.

Blank **CLIP source** uses CLIP-L/G from the loaded model. For CLIP-less Mugen,
enter an absolute **source SDXL .safetensors checkpoint** path. Only its CLIP
tensors are read; its U-Net/VAE are not instantiated. Use the same CLIP weights
that encoded the library. CLIP is loaded through Forge's model manager only when
needed; stored baselines avoid needing it for existing ComfyUI-weighted artists.

## Locations, memory, and compatibility

- Jina: `models/text_encoder`, `models/llm`, `models/LLM`, `models/Jina`.
- Adapters: `models/llm_adapter`, `models/llm_adapters`, `models/LLM_Adapters`, `models/Jina_Adapters`.
- Artist libraries: `models/sdxl_artist_conditioning`.
- Absolute paths can also be entered in the selectors.

Jina and the adapter use Forge patchers and can be offloaded by its model manager.
CPU-fp32 conditioning is cached independently of seed/steps/CFG, bounded to
128 entries/32 MiB. The artist-row LRU is separately bounded to 128 entries/16 MiB.
Changed adapter/library files invalidate conditioning. **Unload encoders / clear
caches** releases extension references and reloads a replaced Jina model next time.

Padding is applied to token IDs before Jina runs. Masked CFG branches use their
maximum useful length without repeating context/LCM expansion. Attention uses
compact broadcast masks. Masked Jina cross-attention uses native PyTorch SDPA:
some Sage CUDA dispatchers ignore masks and produce NaNs with short K/V context.
Short Jina contexts also use SDPA when Sage is active, even if every token is valid.
Other attention calls retain Forge's selected backend. 