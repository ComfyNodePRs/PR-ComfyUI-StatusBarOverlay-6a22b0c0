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

## Multi Value Generator

- Name: `Multi Value Generator`
- Category: `utils/value`
- Outputs: `VALUE_LIST`, `STRING`, `INT`

Generates `batch_size` values for `seed`, `int`, or `float`.
The third output returns the current `batch_size` as an `INT`, useful for later grid width or height inputs.

Inputs:

- `value_type`: `seed`, `int`, or `float`
- `batch_size`: number of values to generate
- `min_value`, `max_value`: range for `int` and `float`
- `seed_min`, `seed_max`: range for `seed`
- `float_decimals`: decimal places for `float`

### Seed Example

Input:

- `value_type = seed`
- `batch_size = 3`
- `seed_min = 100000000`
- `seed_max = 999999999`

Example output:

```text
202301931, 819203774, 551920384
```

### Float Example

Input:

- `value_type = float`
- `batch_size = 3`
- `min_value = 4.0`
- `max_value = 8.0`
- `float_decimals = 2`

Output:

```text
4.0, 6.0, 8.0
```

### Int Example

Input:

- `value_type = int`
- `batch_size = 4`
- `min_value = 10`
- `max_value = 30`

Output:

```text
10, 17, 23, 30
```

### Current Limits

- This node only generates a value list.
- KSampler repeated execution and image grid merge should be handled by separate nodes.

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
