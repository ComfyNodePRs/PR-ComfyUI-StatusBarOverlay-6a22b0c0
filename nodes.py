import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def hex_to_rgb(hex_color: str):
    hex_color = hex_color.strip().lstrip("#")

    if len(hex_color) != 6:
        raise ValueError("Color must be a hex string like #FFFFFF")

    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def tensor_to_pil(image_tensor):
    """
    ComfyUI IMAGE tensor: [H, W, C], range 0~1
    """
    image_np = image_tensor.cpu().numpy()
    image_np = np.clip(image_np * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(image_np)


def pil_to_tensor(image):
    """
    Return ComfyUI IMAGE tensor: [H, W, C], range 0~1
    """
    image_np = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(image_np)


def get_text_size(draw, text, font):
    if hasattr(draw, "textbbox"):
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        return right - left, bottom - top

    return draw.textsize(text, font=font)


def calculate_text_x(align, image_width, text_width, x):
    if align == "center":
        return int((image_width - text_width) / 2) + int(x)
    if align == "right":
        return int(image_width) - int(text_width) - int(x)
    return int(x)


class StatusBarOverlay:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "status": (
                    "STRING",
                    {
                        "default": "status",
                        "multiline": False,
                    },
                ),
                "bar_height": (
                    "INT",
                    {
                        "default": 30,
                        "min": 1,
                        "max": 512,
                        "step": 1,
                    },
                ),
                "bar_color": (
                    "STRING",
                    {
                        "default": "#FFFFFF",
                    },
                ),
                "text_color": (
                    "STRING",
                    {
                        "default": "#000000",
                    },
                ),
                "font_size": (
                    "INT",
                    {
                        "default": 18,
                        "min": 1,
                        "max": 256,
                        "step": 1,
                    },
                ),
                "x": (
                    "INT",
                    {
                        "default": 8,
                        "min": 0,
                        "max": 4096,
                        "step": 1,
                    },
                ),
                "y": (
                    "INT",
                    {
                        "default": 5,
                        "min": 0,
                        "max": 4096,
                        "step": 1,
                    },
                ),
                "align": (
                    ["left", "center", "right"],
                    {
                        "default": "left",
                    },
                ),
            },
            "optional": {
                "font_path": (
                    "STRING",
                    {
                        "default": "",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "overlay_status_bar"
    CATEGORY = "image/overlay"

    def overlay_status_bar(
        self,
        image,
        status,
        bar_height,
        bar_color,
        text_color,
        font_size,
        x,
        y,
        align,
        font_path="",
    ):
        bar_rgb = hex_to_rgb(bar_color)
        text_rgb = hex_to_rgb(text_color)

        output_images = []

        for img in image:
            pil_img = tensor_to_pil(img).convert("RGB")
            draw = ImageDraw.Draw(pil_img)

            width, height = pil_img.size
            safe_bar_height = min(int(bar_height), height)

            draw.rectangle(
                [(0, 0), (width - 1, safe_bar_height - 1)],
                fill=bar_rgb,
            )

            if font_path and os.path.exists(font_path):
                try:
                    font = ImageFont.truetype(font_path, font_size)
                except Exception:
                    font = ImageFont.load_default()
            else:
                try:
                    font = ImageFont.truetype("arial.ttf", font_size)
                except Exception:
                    font = ImageFont.load_default()

            text_width, _ = get_text_size(draw, status, font)
            text_x = calculate_text_x(align, width, text_width, x)

            draw.text(
                (text_x, y),
                status,
                fill=text_rgb,
                font=font,
            )

            output_images.append(pil_to_tensor(pil_img))

        return (torch.stack(output_images, dim=0),)


class MultiValueGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value_type": (
                    ["seed", "int", "float"],
                    {
                        "default": "seed",
                    },
                ),
                "batch_size": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 1024,
                        "step": 1,
                    },
                ),
                "min_value": (
                    "FLOAT",
                    {
                        "default": 4.0,
                        "min": -999999.0,
                        "max": 999999.0,
                        "step": 0.01,
                    },
                ),
                "max_value": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": -999999.0,
                        "max": 999999.0,
                        "step": 0.01,
                    },
                ),
                "seed_min": (
                    "INT",
                    {
                        "default": 100000000,
                        "min": 0,
                        "max": 2147483647,
                        "step": 1,
                    },
                ),
                "seed_max": (
                    "INT",
                    {
                        "default": 999999999,
                        "min": 0,
                        "max": 2147483647,
                        "step": 1,
                    },
                ),
                "float_decimals": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 8,
                        "step": 1,
                    },
                ),
            },
        }

    RETURN_TYPES = ("VALUE_LIST", "STRING", "INT")
    RETURN_NAMES = ("values", "values_text", "batch_size")
    FUNCTION = "generate"
    CATEGORY = "utils/value"

    def generate(self, value_type, batch_size, min_value, max_value, seed_min, seed_max, float_decimals):
        count = int(batch_size)

        if value_type == "seed":
            start = int(seed_min)
            end = int(seed_max)
            if start > end:
                raise ValueError("seed_min must be less than or equal to seed_max")

            values = [random.randint(start, end) for _ in range(count)]
        elif value_type == "int":
            if float(min_value) > float(max_value):
                raise ValueError("min_value must be less than or equal to max_value")

            start = float(min_value)
            end = float(max_value)
            values = self._generate_int_values(count, start, end)
        else:
            start = float(min_value)
            end = float(max_value)
            if start > end:
                raise ValueError("min_value must be less than or equal to max_value")

            values = self._generate_float_values(count, start, end, int(float_decimals))

        values_text = ", ".join(str(value) for value in values)
        return (values, values_text, count)

    def _generate_int_values(self, count, start, end):
        if count == 1:
            return [int(round(start))]

        step = (end - start) / (count - 1)
        return [int(round(start + (index * step))) for index in range(count)]

    def _generate_float_values(self, count, start, end, decimals):
        if count == 1:
            return [round(start, decimals)]

        step = (end - start) / (count - 1)
        return [round(start + (index * step), decimals) for index in range(count)]


def hex_to_rgb_float(hex_color: str):
    hex_color = hex_color.strip().lstrip("#")

    if len(hex_color) != 6:
        raise ValueError("background_color must be a hex string like #000000")

    try:
        rgb = tuple(int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError as exc:
        raise ValueError("background_color must be a hex string like #000000") from exc

    return rgb


class BatchImageGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "columns": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                    },
                ),
                "rows": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                    },
                ),
                "order": (
                    ["row_major", "column_major"],
                    {
                        "default": "row_major",
                    },
                ),
                "gap": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 256,
                        "step": 1,
                    },
                ),
                "background_color": (
                    "STRING",
                    {
                        "default": "#000000",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "make_grid"
    CATEGORY = "image/grid"

    def make_grid(self, images, columns, rows, order, gap, background_color):
        if len(images.shape) != 4:
            raise ValueError("images must be an IMAGE tensor with shape [B, H, W, C]")

        batch_size, height, width, channels = images.shape
        columns = int(columns)
        rows = int(rows)
        gap = int(gap)
        required_count = rows * columns

        if batch_size < required_count:
            raise ValueError(
                f"Batch Image Grid requires {required_count} images, but received {batch_size}."
            )

        output_width = (columns * width) + (gap * (columns - 1))
        output_height = (rows * height) + (gap * (rows - 1))
        output = images.new_zeros((1, output_height, output_width, channels))

        if channels >= 3:
            background = torch.tensor(
                hex_to_rgb_float(background_color),
                dtype=images.dtype,
                device=images.device,
            )
            output[..., :3] = background.view(1, 1, 1, 3)
        else:
            hex_to_rgb_float(background_color)

        for row in range(rows):
            for col in range(columns):
                if order == "column_major":
                    index = (col * rows) + row
                else:
                    index = (row * columns) + col

                y = row * (height + gap)
                x = col * (width + gap)
                output[0, y : y + height, x : x + width, :] = images[index]

        return (output,)


NODE_CLASS_MAPPINGS = {
    "StatusBarOverlay": StatusBarOverlay,
    "MultiValueGenerator": MultiValueGenerator,
    "BatchImageGrid": BatchImageGrid,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StatusBarOverlay": "Status Bar Overlay",
    "MultiValueGenerator": "Multi Value Generator",
    "BatchImageGrid": "Batch Image Grid",
}
