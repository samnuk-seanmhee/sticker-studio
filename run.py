from pathlib import Path
import argparse
from collections import deque
from io import BytesIO
from statistics import median

from PIL import Image, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ====== ปรับค่าตรงนี้ได้ ======
BORDER_WIDTH = 5              # ความหนาเส้นขอบดำ (พิกเซล)
WHITE_MARGIN = 4              # ความหนาพื้นสีขาวด้านในเส้นขอบดำ (พิกเซล)
BORDER_COLOR = (0, 0, 0, 255) # สีดำทึบ
OUTPUT_SIZE = 512             # ขนาดผืนภาพผลลัพธ์ (พิกเซล)
MAX_SIZE = OUTPUT_SIZE - 2 * (BORDER_WIDTH + WHITE_MARGIN)
OUTPUT_FORMAT = "WEBP"
WEBP_QUALITY = 100            # ใช้ร่วมกับ lossless เพื่อรักษาขอบและความโปร่งใส
WHITE_THRESHOLD = 248         # เกณฑ์สีขาวพื้นหลัง
TELEGRAM_MAX_BYTES = 512 * 1024
# =============================


def fill_mask_holes(mask: Image.Image) -> Image.Image:
    """Fill transparent regions that are not connected to the image edge."""
    width, height = mask.size
    pixels = bytearray(mask.convert("L").tobytes())
    outside = bytearray(width * height)
    queue: deque[int] = deque()

    def add_if_outside(x: int, y: int) -> None:
        index = y * width + x
        if pixels[index] == 0 and not outside[index]:
            outside[index] = 1
            queue.append(index)

    for x in range(width):
        add_if_outside(x, 0)
        add_if_outside(x, height - 1)
    for y in range(height):
        add_if_outside(0, y)
        add_if_outside(width - 1, y)

    while queue:
        index = queue.popleft()
        x, y = index % width, index // width
        if x > 0:
            add_if_outside(x - 1, y)
        if x + 1 < width:
            add_if_outside(x + 1, y)
        if y > 0:
            add_if_outside(x, y - 1)
        if y + 1 < height:
            add_if_outside(x, y + 1)

    for index, is_outside in enumerate(outside):
        if not is_outside:
            pixels[index] = 255
    return Image.frombytes("L", (width, height), bytes(pixels))


def remove_border_connected_white(image: Image.Image) -> Image.Image | None:
    """Remove only near-white pixels connected to the outer image border."""
    rgba = image.convert("RGBA")
    if rgba.getchannel("A").getextrema()[0] < 255:
        return None if rgba.getchannel("A").getbbox() is None else rgba

    rgb = rgba.convert("RGB")
    width, height = rgb.size
    source = list(rgb.getdata())
    background = bytearray(width * height)

    def is_white(index: int) -> bool:
        red, green, blue = source[index]
        return red >= WHITE_THRESHOLD and green >= WHITE_THRESHOLD and blue >= WHITE_THRESHOLD

    queue: deque[int] = deque()

    def add_white(x: int, y: int) -> None:
        index = y * width + x
        if not background[index] and is_white(index):
            background[index] = 1
            queue.append(index)

    for x in range(width):
        add_white(x, 0)
        add_white(x, height - 1)
    for y in range(height):
        add_white(0, y)
        add_white(width - 1, y)

    while queue:
        index = queue.popleft()
        x, y = index % width, index // width
        if x > 0:
            add_white(x - 1, y)
        if x + 1 < width:
            add_white(x + 1, y)
        if y > 0:
            add_white(x, y - 1)
        if y + 1 < height:
            add_white(x, y + 1)

    if all(background):
        return None

    alpha = Image.new("L", (width, height), 255)
    alpha.putdata([0 if is_background else 255 for is_background in background])
    rgba.putalpha(alpha)
    return rgba


def remove_cell_background(image: Image.Image) -> Image.Image:
    """Separate one sticker from the opaque or textured background around it."""
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] < 255:
        result = remove_border_connected_white(rgba)
        return result if result is not None else rgba

    rgb = rgba.convert("RGB")
    width, height = rgb.size
    pixels = list(rgb.getdata())
    sample_width = max(2, min(width, height) // 12)
    samples = []
    for y in range(sample_width):
        for x in range(sample_width):
            samples.extend((
                pixels[y * width + x],
                pixels[y * width + width - 1 - x],
                pixels[(height - 1 - y) * width + x],
                pixels[(height - 1 - y) * width + width - 1 - x],
            ))
    background = tuple(median(sample[channel] for sample in samples) for channel in range(3))

    foreground = Image.new("L", (width, height))
    foreground.putdata([
        255 if sum((pixel[channel] - background[channel]) ** 2 for channel in range(3)) ** 0.5 > 35 else 0
        for pixel in pixels
    ])
    foreground = foreground.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MaxFilter(3))
    foreground = foreground.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MinFilter(3))
    foreground = fill_mask_holes(foreground)
    bbox = foreground.getbbox()
    if bbox is None:
        return Image.new("RGBA", rgba.size, (0, 0, 0, 0))

    margin = BORDER_WIDTH + 2
    x0 = max(0, bbox[0] - margin)
    y0 = max(0, bbox[1] - margin)
    x1 = min(width, bbox[2] + margin)
    y1 = min(height, bbox[3] + margin)
    crop = rgba.crop((x0, y0, x1, y1))
    crop_pixels = list(crop.convert("RGB").getdata())
    crop_alpha = Image.new("L", crop.size)
    crop_alpha.putdata([
        0 if sum((pixel[channel] - background[channel]) ** 2 for channel in range(3)) ** 0.5 <= 28 else 255
        for pixel in crop_pixels
    ])
    crop.putalpha(crop_alpha)
    return crop


def remove_outer_white_bg(image: Image.Image) -> Image.Image | None:
    return remove_border_connected_white(image)


def resize_if_needed(image: Image.Image, max_size: int | None) -> Image.Image:
    if max_size is None:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_size:
        return image
    scale = max_size / longest
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.Resampling.LANCZOS,
    )


def trim_transparent(image: Image.Image) -> Image.Image | None:
    image = image.convert("RGBA")
    bbox = image.getchannel("A").getbbox()
    return image.crop(bbox) if bbox else None


def add_white_fill_and_black_border(
    image: Image.Image,
    border_width: int = BORDER_WIDTH,
    white_margin: int = WHITE_MARGIN,
) -> Image.Image:
    image = image.convert("RGBA")
    pad = border_width + white_margin
    padded = Image.new("RGBA", (image.width + pad * 2, image.height + pad * 2), (0, 0, 0, 0))
    padded.paste(image, (pad, pad))

    shape = padded.getchannel("A").point(lambda value: 255 if value else 0)
    white_alpha = fill_mask_holes(shape)
    if white_margin > 0:
        white_alpha = white_alpha.filter(ImageFilter.MaxFilter(white_margin * 2 + 1))
    black_alpha = white_alpha
    if border_width > 0:
        black_alpha = white_alpha.filter(ImageFilter.MaxFilter(border_width * 2 + 1))

    border_layer = Image.new("RGBA", padded.size, BORDER_COLOR)
    border_layer.putalpha(black_alpha)
    white_layer = Image.new("RGBA", padded.size, (255, 255, 255, 0))
    white_layer.putalpha(white_alpha)

    result = Image.alpha_composite(border_layer, white_layer)
    result = Image.alpha_composite(result, padded)
    bbox = result.getchannel("A").getbbox()
    return result.crop(bbox) if bbox else result


def fit_square(image: Image.Image, size: int = OUTPUT_SIZE) -> Image.Image:
    image = resize_if_needed(image, size)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    position = ((size - image.width) // 2, (size - image.height) // 2)
    canvas.alpha_composite(image, position)
    return canvas


def save_telegram_webp(image: Image.Image, output_path: Path) -> None:
    for quality in range(90, 9, -10):
        encoded = BytesIO()
        image.save(encoded, format="WEBP", quality=quality, method=6)
        if encoded.tell() <= TELEGRAM_MAX_BYTES:
            output_path.write_bytes(encoded.getvalue())
            return
    raise ValueError(f"ไฟล์ WEBP ใหญ่กว่า 512 KB แม้ปรับคุณภาพแล้ว: {output_path.name}")


def process_file(input_path: Path, telegram: bool = False) -> None:
    try:
        with Image.open(input_path) as raw_img:
            image = remove_outer_white_bg(raw_img)
            if image is None:
                print(f"ข้ามไฟล์ว่าง: {input_path.name}")
                return

        image = trim_transparent(image)
        if image is None:
            print(f"ข้ามไฟล์ว่าง: {input_path.name}")
            return
        image = resize_if_needed(image, MAX_SIZE)
        result = add_white_fill_and_black_border(image)
        result = fit_square(result)

        fmt = "WEBP" if telegram else OUTPUT_FORMAT.strip().upper()
        if telegram:
            out_path = OUTPUT_DIR / f"{input_path.stem}_telegram.webp"
            save_telegram_webp(result, out_path)
        elif fmt == "WEBP":
            out_path = OUTPUT_DIR / f"{input_path.stem}_border.webp"
            result.save(
                out_path,
                format="WEBP",
                quality=WEBP_QUALITY,
                method=6,
                lossless=True,
            )
        else:
            out_path = OUTPUT_DIR / f"{input_path.stem}_border.png"
            result.save(out_path, format="PNG", optimize=True, compress_level=9)

        print(f"สำเร็จ: {input_path.name} -> {out_path.name}")
    except Exception as e:
        print(f"ผิดพลาด ({input_path.name}): {e}")


def split_stickers(input_path: Path, columns: int, rows: int, telegram: bool = False) -> None:
    try:
        with Image.open(input_path) as raw_img:
            image = raw_img.convert("RGBA")

        width, height = image.size
        cell_width = width / columns
        cell_height = height / rows

        stem_dir = OUTPUT_DIR / f"{input_path.stem}_stickers"
        stem_dir.mkdir(parents=True, exist_ok=True)
        for old_file in stem_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in {".png", ".webp"}:
                old_file.unlink()
        fmt = "WEBP" if telegram else OUTPUT_FORMAT.strip().upper()

        count = 0
        for row in range(rows):
            for column in range(columns):
                x0 = int(round(column * cell_width))
                y0 = int(round(row * cell_height))
                x1 = int(round((column + 1) * cell_width))
                y1 = int(round((row + 1) * cell_height))

                cell = image.crop((x0, y0, x1, y1))
                sticker = remove_cell_background(cell)
                sticker = trim_transparent(sticker)
                if sticker is None:
                    continue
                sticker = resize_if_needed(sticker, MAX_SIZE)
                sticker = add_white_fill_and_black_border(sticker)
                sticker = fit_square(sticker)

                count += 1
                if telegram:
                    out_path = stem_dir / f"{count:02d}.webp"
                    save_telegram_webp(sticker, out_path)
                elif fmt == "WEBP":
                    out_path = stem_dir / f"{count:02d}.webp"
                    sticker.save(
                        out_path,
                        format="WEBP",
                        quality=WEBP_QUALITY,
                        method=6,
                        lossless=True,
                    )
                else:
                    out_path = stem_dir / f"{count:02d}.png"
                    sticker.save(out_path, format="PNG", optimize=True, compress_level=9)

        print(f"แยกสติ๊กเกอร์สำเร็จ: {input_path.name} -> {count} รูปใน {stem_dir.name}/")
    except Exception as e:
        print(f"ผิดพลาด ({input_path.name}): {e}")


def parse_grid(value: str) -> tuple[int, int]:
    try:
        columns, rows = value.lower().split("x", 1)
        columns_int = int(columns)
        rows_int = int(rows)
        if columns_int < 1 or rows_int < 1:
            raise ValueError
        return columns_int, rows_int
    except (AttributeError, ValueError):
        raise argparse.ArgumentTypeError("รูปแบบตารางต้องเป็นตัวเลขคอลัมน์ x แถว เช่น 4x5")


def main() -> None:
    parser = argparse.ArgumentParser(description="แยกพื้นหลังและสติ๊กเกอร์จากภาพ")
    parser.add_argument(
        "--split",
        action="store_true",
        help="แยกภาพเป็นสติ๊กเกอร์ทีละภาพ",
    )
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="สร้างไฟล์ WEBP สำหรับ Telegram ขนาด 512x512 ไม่เกิน 512 KB",
    )
    parser.add_argument(
        "--grid",
        type=parse_grid,
        default=(4, 4),
        help="จำนวนช่องในภาพ คอลัมน์ x แถว (ค่าเริ่มต้น: 4x4)",
    )
    options = parser.parse_args()

    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        print("สร้างโฟลเดอร์ input แล้ว ให้นำรูปไปใส่แล้วรันใหม่อีกครั้งครับ")
        return

    exts = {".png", ".webp", ".jpg", ".jpeg"}
    files = sorted([p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts])

    if not files:
        print("ไม่พบไฟล์รูปในโฟลเดอร์ input ครับ")
        return

    for f in files:
        if options.split:
            split_stickers(f, options.grid[0], options.grid[1], telegram=options.telegram)
        else:
            process_file(f, telegram=options.telegram)


if __name__ == "__main__":
    main()