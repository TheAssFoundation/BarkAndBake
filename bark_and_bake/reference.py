# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Image admission, the shared exact key, and an original barking animation."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw

from scripts.prepare_reference_key import prepare


UPLOAD_LIMIT = 192 * 1024**2


def check_image(image: Image.Image) -> None:
    if not isinstance(image, Image.Image):
        raise ValueError("Supply a readable image.")
    if not (0 < image.width <= 8192 and 0 < image.height <= 8192 and image.width * image.height <= 32_000_000):
        raise ValueError("Images may be at most 8192 pixels per axis and 32 megapixels.")


def key_image(image: Image.Image) -> Image.Image:
    check_image(image)
    if getattr(image, "n_frames", 1) > 1:
        raise ValueError("Choose a still from the animation first.")
    return prepare(image)


def example_reference() -> Image.Image:
    """Draw an original workshop robot still on transparent backing."""
    image = Image.new("RGBA", (512, 512))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((155, 284, 199, 426), radius=19, fill="#656077")
    draw.rounded_rectangle((283, 282, 327, 426), radius=19, fill="#51495d")
    draw.rounded_rectangle((132, 403, 204, 451), radius=14, fill="#40334b")
    draw.rounded_rectangle((280, 403, 350, 451), radius=14, fill="#362d40")
    draw.polygon(((161, 184), (328, 184), (374, 218), (368, 329), (322, 360), (157, 352), (131, 313), (131, 216)),
                 fill="#8c542d")
    draw.rounded_rectangle((124, 179, 324, 350), radius=38, fill="#e68134")
    draw.polygon(((324, 185), (371, 222), (367, 319), (331, 346)), fill="#9e4f29")
    draw.rounded_rectangle((154, 225, 285, 306), radius=23, fill="#523952")
    draw.ellipse((173, 246, 211, 284), fill="#ffd070")
    draw.ellipse((225, 246, 263, 284), fill="#ffd070")
    draw.polygon(((136, 225), (103, 243), (96, 335), (116, 353), (130, 317)), fill="#493d62")
    draw.polygon(((372, 228), (396, 243), (422, 297), (402, 316), (373, 284)), fill="#634a6f")
    draw.line((220, 180, 216, 112), width=13, fill="#614463")
    draw.ellipse((198, 83, 232, 117), fill="#f6c25f")
    return image


def bark_animation(directory: Path) -> None:
    """Create an original, procedural dog loop; no legacy GIF is used."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = directory / "chihuahua-angry.gif"
    frames = []
    for index, opening in enumerate((5, 10, 28, 43, 28, 10, 5, 5)):
        frame = Image.new("RGB", (480, 300), "#17141c")
        draw = ImageDraw.Draw(frame)
        draw.ellipse((114, 246, 366, 275), fill="#0d0a11")
        for vertices in (((141, 98), (112, 27), (207, 92)), ((337, 98), (368, 27), (273, 92))):
            draw.polygon(vertices, fill="#cd834e")
        draw.polygon(((139, 81), (124, 44), (177, 82)), fill="#efab91")
        draw.polygon(((341, 81), (356, 44), (303, 82)), fill="#efab91")
        draw.ellipse((134, 73, 346, 252), fill="#e9a86a")
        draw.ellipse((175, 142, 305, 235), fill="#f9c991")
        for eye in (187, 293):
            draw.ellipse((eye - 16, 113, eye + 16, 150), fill="#292333")
            draw.ellipse((eye - 7, 119, eye, 126), fill="#ffefd7")
        draw.ellipse((222, 141, 258, 162), fill="#292333")
        draw.rounded_rectangle((207, 172, 273, 172 + opening), radius=opening // 2, fill="#5a263c")
        if opening > 16:
            draw.polygon(((214, 174), (229, 174), (218, 184)), fill="#ffefd7")
            draw.polygon(((250, 174), (266, 174), (262, 184)), fill="#ffefd7")
            draw.line((356, 169, 390 + index * 3, 155), fill="#ff8b36", width=4)
            draw.line((356, 188, 387 + index * 3, 202), fill="#ff8b36", width=4)
        frames.append(frame)
    with NamedTemporaryFile(dir=directory, suffix=".gif", delete=False) as temporary:
        path = Path(temporary.name)
        try:
            frames[0].save(temporary, format="GIF", save_all=True, append_images=frames[1:], duration=85, loop=0)
            temporary.flush()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)
