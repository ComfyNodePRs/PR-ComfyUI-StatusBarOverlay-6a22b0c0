import os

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


NODE_CLASS_MAPPINGS = {
    "StatusBarOverlay": StatusBarOverlay,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StatusBarOverlay": "Status Bar Overlay",
}
