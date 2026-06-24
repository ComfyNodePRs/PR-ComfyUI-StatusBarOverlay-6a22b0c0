# ComfyUI Status Bar Overlay

A ComfyUI custom node that draws a status bar over the top of each image in an input batch.

## Node

- Name: `Status Bar Overlay`
- Category: `image/overlay`
- Output: `IMAGE`

## Inputs

- `image`: input `IMAGE` batch
- `status`: text to draw
- `bar_height`: top bar height in pixels, default `30`
- `bar_color`: bar color, default `#FFFFFF`
- `text_color`: text color, default `#000000`
- `font_size`: text size, default `18`
- `x`: text x position, default `8`
- `y`: text y position, default `5`
- `align`: text alignment, `left`, `center`, or `right`, default `left`
- `font_path`: optional path to a TrueType/OpenType font file

## Behavior

For each image in the batch, the node fills the top `bar_height` pixels with `bar_color`, draws `status` using the selected alignment, and returns the result as a ComfyUI `IMAGE`.

## KSampler Multi Run

- Name: `KSampler Multi Run`
- Category: `sampling`
- Outputs: `LATENT`, `STRING`, `INT`, `INT`, `INT`

Runs ComfyUI's sampler multiple times for a random seed x CFG grid. The node is limited to `5 x 5`, or 25 runs maximum.

Inputs:

- `seed_count`: number of seed values, max `5`
- `seed_min`, `seed_max`: random seed range
- `cfg_count`: number of CFG values, max `5`
- `cfg_min`, `cfg_max`: CFG range
- `cfg_decimals`: decimal places for generated CFG values
- `steps_values`: comma-separated step values. Use one value for all runs, or one value per run.
- `denoise_values`: comma-separated denoise values. Use one value for all runs, or one value per run.

Outputs:

- `samples`: latent batch from all runs
- `run_info`: readable summary of each run
- `columns`: seed count, useful for `Batch Image Grid`
- `rows`: CFG count, useful for `Batch Image Grid`
- `batch_size`: total run count

Example:

- `seed_count = 3`
- `seed_min = 100000000`
- `seed_max = 999999999`
- `cfg_count = 3`
- `cfg_min = 4.0`
- `cfg_max = 8.0`
- `steps_values = 20`
- `denoise_values = 1.0`

This creates 9 latent samples. Connect `columns` and `rows` to `Batch Image Grid` after `VAEDecode`.
Seeds are placed on the horizontal axis, and CFG values are placed on the vertical axis.

## Batch Image Grid

- Name: `Batch Image Grid`
- Category: `image/grid`
- Output: `IMAGE`

Merges an `IMAGE` batch into one larger grid image.

Example workflow:

1. Add status text to each image first with `Status Bar Overlay`.
2. Send the resulting batch images into `Batch Image Grid`.
3. For 3 seeds x 3 CFG values, set:
   - `columns = 3`
   - `rows = 3`
   - `order = row_major`

With 9 input images at `1024x1024`, the output becomes one `3072x3072` image when `gap = 0`.
