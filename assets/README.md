# Offline banner artwork

**Option B · Astra Max** (final selected banner pair) by Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai)

- [Social preview](social-preview.png) · [Option B candidate](candidates/option_b_astra_max_social_preview.png)
- [README hero](preview-banner.png) · [Option B candidate](candidates/option_b_astra_max_hero_banner.png)

## Render from the repository root

Use Node 24 and a local Chromium executable. Set `CHROME_BIN` to select a specific build for pixel-stable comparisons. The [renderer](../scripts/render_banners.mjs) also searches the local Playwright cache and PATH. It uses Node built-ins, Chromium's loopback DevTools connection and local data URLs. No npm install, CDN or remote asset requests are needed. On hosts that explicitly reject the Chromium sandbox the script retries without it for this trusted, self-contained page.

```bash
CUDA_VISIBLE_DEVICES="" node scripts/render_banners.mjs --check
CUDA_VISIBLE_DEVICES="" node scripts/render_banners.mjs
```

`--check` validates all three layouts (`social`, default `devices` hero and parameterized `release-speeds` hero) and the embedded fonts in a temporary browser profile without replacing any PNGs. The default render (`--hero-mode devices`) writes four 1280x640 PNGs, updating both default images and both Option B files under `assets/candidates/`.

## Release-speeds hero mode

Once final qualified receipts replace the `[PENDING]` placeholders in `hero_release_speeds` inside [banner_data.json](banner_data.json) and match [BENCHMARKS.md](../BENCHMARKS.md) and [ENGINE_PIN.json](../ENGINE_PIN.json), render the release-speeds hero banner with:

```bash
CUDA_VISIBLE_DEVICES="" node scripts/render_banners.mjs --hero-mode release-speeds
```

While any `[PENDING]` placeholder remains in `hero_release_speeds`, `--hero-mode release-speeds` fails closed and refuses to write PNGs.

Edit [banner_data.json](banner_data.json) to update copy, run `--check`, render and inspect both 1280x640 PNGs at full size. [glass.mjs](../scripts/glass.mjs) defines the Hy mark with circular arcs, extrudes the ribbons and traces the bevels, internal reflections and transmitted light on the CPU. The page adds rim bloom, a blurred floor reflection and deterministic grain. Space Grotesk and JetBrains Mono are vendored with their [Space Grotesk OFL](fonts/SpaceGrotesk-OFL.txt) and [JetBrains Mono OFL](fonts/JetBrainsMono-OFL.txt) notices.
