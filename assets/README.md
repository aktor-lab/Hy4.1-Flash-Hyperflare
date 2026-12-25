# Offline banner artwork

**Option B · Astra Max** by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)

Option A (Nano Banana) candidates are pending until upstream capacity returns for `gemini-nano-banana-3` (HTTP 503). Option B (Astra Max) remains pre-populated as the default pair.

- [Social preview](social-preview.png) · [Option B candidate](candidates/option_b_astra_max_social_preview.png)
- [README hero](preview-banner.png) · [Option B candidate](candidates/option_b_astra_max_hero_banner.png)

## Render from the repository root

Use Node 24 and a local Chromium executable. Set `CHROME_BIN` to select a specific build for pixel-stable comparisons. The [renderer](../scripts/render_banners.mjs) also searches the local Playwright cache and PATH. It uses Node built-ins, Chromium's loopback DevTools connection and local data URLs. No npm install, CDN or remote asset requests are needed. On hosts that explicitly reject the Chromium sandbox the script retries without it for this trusted, self-contained page.

```bash
CUDA_VISIBLE_DEVICES="" node scripts/render_banners.mjs --check
CUDA_VISIBLE_DEVICES="" node scripts/render_banners.mjs
```

`--check` validates both layouts and the embedded fonts in a temporary browser profile without replacing any PNGs. Rendering writes four 1280x640 PNGs, replacing both default images and both Option B candidates. Keep backups of other candidates in `assets/candidates/`.

Edit [banner_data.json](banner_data.json) to change copy. A qualified speed tile can replace a hero metric by editing its `eyebrow`, `title`, `meta` and `detail` together. Check the underlying receipt, then run both commands and inspect the output at full size. The current KL tile combines a reused-split relative improvement and a separate fresh FP8 result, explained in [BENCHMARKS.md](../BENCHMARKS.md).

[glass.mjs](../scripts/glass.mjs) defines the Hy mark with circular arcs, extrudes the ribbons and traces the bevels, internal reflections and transmitted light on the CPU. The page adds rim bloom, a blurred floor reflection and deterministic grain. Space Grotesk and JetBrains Mono are vendored with their [Space Grotesk OFL](fonts/SpaceGrotesk-OFL.txt) and [JetBrains Mono OFL](fonts/JetBrainsMono-OFL.txt) notices.

## Switch the default pair

From the repository root set `pick=option_b_astra_max` or substitute the matching Option A prefix once that pair is present. Both files must use the suffixes below.

```bash
pick=option_b_astra_max; cp "assets/candidates/${pick}_social_preview.png" assets/social-preview.png && cp "assets/candidates/${pick}_hero_banner.png" assets/preview-banner.png
```
