import os
import random
import importlib

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

try:
    import comfy.samplers
except ImportError:
    comfy = None


_COMMON_KSAMPLER_OVERRIDE = None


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


def _sampler_names():
    if comfy is not None:
        return comfy.samplers.KSampler.SAMPLERS
    return ["euler"]


def _scheduler_names():
    if comfy is not None:
        return comfy.samplers.KSampler.SCHEDULERS
    return ["normal"]


def _get_common_ksampler():
    if _COMMON_KSAMPLER_OVERRIDE is not None:
        return _COMMON_KSAMPLER_OVERRIDE

    comfy_nodes = importlib.import_module("nodes")
    if not hasattr(comfy_nodes, "common_ksampler"):
        raise RuntimeError("ComfyUI common_ksampler was not found.")
    return comfy_nodes.common_ksampler


def _random_seeds(start, end, count):
    if start > end:
        raise ValueError("seed_min must be less than or equal to seed_max")
    return [random.randint(start, end) for _ in range(count)]


def _linspace_float(start, end, count, decimals):
    if start > end:
        raise ValueError("cfg_min must be less than or equal to cfg_max")
    if count == 1:
        return [round(float(start), decimals)]

    step = (end - start) / (count - 1)
    return [round(start + (index * step), decimals) for index in range(count)]


def _parse_int_sequence(value, name, expected_count):
    values = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"{name} must contain at least one integer.")
    if len(values) not in (1, expected_count):
        raise ValueError(f"{name} must contain either 1 value or {expected_count} values.")
    return values


def _parse_float_sequence(value, name, expected_count):
    values = [float(part.strip()) for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"{name} must contain at least one float.")
    if len(values) not in (1, expected_count):
        raise ValueError(f"{name} must contain either 1 value or {expected_count} values.")
    return values


class KSamplerMultiRun:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed_count": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 5,
                        "step": 1,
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
                "cfg_count": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 5,
                        "step": 1,
                    },
                ),
                "cfg_min": (
                    "FLOAT",
                    {
                        "default": 4.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.01,
                        "round": 0.01,
                    },
                ),
                "cfg_max": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.01,
                        "round": 0.01,
                    },
                ),
                "cfg_decimals": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 8,
                        "step": 1,
                    },
                ),
                "steps_values": (
                    "STRING",
                    {
                        "default": "20",
                        "multiline": False,
                    },
                ),
                "denoise_values": (
                    "STRING",
                    {
                        "default": "1.0",
                        "multiline": False,
                    },
                ),
                "sampler_name": (_sampler_names(),),
                "scheduler": (_scheduler_names(),),
            },
        }

    RETURN_TYPES = ("LATENT", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("samples", "run_info", "columns", "rows", "batch_size")
    FUNCTION = "sample_multi"
    CATEGORY = "sampling"

    def sample_multi(
        self,
        model,
        positive,
        negative,
        latent_image,
        seed_count,
        seed_min,
        seed_max,
        cfg_count,
        cfg_min,
        cfg_max,
        cfg_decimals,
        steps_values,
        denoise_values,
        sampler_name,
        scheduler,
    ):
        seed_count = int(seed_count)
        cfg_count = int(cfg_count)
        run_count = seed_count * cfg_count

        if seed_count > 5 or cfg_count > 5 or run_count > 25:
            raise ValueError("KSampler Multi Run is limited to 5 seeds x 5 cfg values, max 25 runs.")

        seeds = _random_seeds(int(seed_min), int(seed_max), seed_count)
        cfgs = _linspace_float(float(cfg_min), float(cfg_max), cfg_count, int(cfg_decimals))
        steps = _parse_int_sequence(steps_values, "steps_values", run_count)
        denoises = _parse_float_sequence(denoise_values, "denoise_values", run_count)
        common_ksampler = _get_common_ksampler()

        output_samples = []
        run_lines = []

        for cfg_index, cfg in enumerate(cfgs):
            for seed_index, seed in enumerate(seeds):
                run_index = (cfg_index * seed_count) + seed_index
                steps_value = steps[0] if len(steps) == 1 else steps[run_index]
                denoise_value = denoises[0] if len(denoises) == 1 else denoises[run_index]

                sampled = common_ksampler(
                    model,
                    seed,
                    steps_value,
                    cfg,
                    sampler_name,
                    scheduler,
                    positive,
                    negative,
                    latent_image,
                    denoise=denoise_value,
                )[0]
                output_samples.append(sampled["samples"])
                run_lines.append(
                    f"{run_index}: seed={seed}, cfg={cfg}, steps={steps_value}, denoise={denoise_value}"
                )

        samples = torch.cat(output_samples, dim=0)
        output_latent = dict(latent_image)
        output_latent["samples"] = samples
        output_latent.pop("batch_index", None)
        run_info = f"runs={run_count}, columns={seed_count}, rows={cfg_count}\n" + "\n".join(run_lines)

        return (output_latent, run_info, seed_count, cfg_count, run_count)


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
    "KSamplerMultiRun": KSamplerMultiRun,
    "BatchImageGrid": BatchImageGrid,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StatusBarOverlay": "Status Bar Overlay",
    "KSamplerMultiRun": "KSampler Multi Run",
    "BatchImageGrid": "Batch Image Grid",
}
