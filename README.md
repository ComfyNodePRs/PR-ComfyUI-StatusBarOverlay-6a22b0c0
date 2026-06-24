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
