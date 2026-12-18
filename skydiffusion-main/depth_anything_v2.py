"""Generate a relative depth PNG for one image with local Depth Anything V2 weights."""

import argparse
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent / 'models' / 'Depth-Anything-V2-Small-hf'


def generate_depth(image_path: Path, output_path: Path) -> None:
    import torch
    from PIL import Image
    from torch.nn.functional import interpolate
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    with Image.open(image_path) as source:
        image = source.convert('RGB')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = AutoImageProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = model.to(device).eval()
    pixels = processor(images=image, return_tensors='pt').pixel_values.to(device)

    with torch.inference_mode():
        prediction = model(pixel_values=pixels).predicted_depth
        depth = interpolate(
            prediction[:, None], size=(image.height, image.width),
            mode='bilinear', align_corners=False,
        )[0, 0]
        minimum, maximum = depth.min(), depth.max()
        value_range = (maximum - minimum).clamp_min(torch.finfo(depth.dtype).eps)
        grayscale = ((depth - minimum) / value_range * 255).round().byte().cpu().numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grayscale).save(output_path, format='PNG')


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate a Depth Anything V2 relative depth PNG.')
    parser.add_argument('image', type=Path, help='Absolute path to the input image.')
    parser.add_argument('-o', '--output', type=Path, help='Output PNG path (default: beside the input).')
    args = parser.parse_args()

    if not args.image.is_absolute() or not args.image.is_file():
        parser.error(f'Expected an absolute path to an existing image: {args.image}')
    output = args.output or args.image.with_name(f'{args.image.stem}_depth.png')
    if output.suffix.lower() != '.png':
        parser.error(f'The output path must end with .png: {output}')
    if output.exists() and output.samefile(args.image):
        parser.error('The output path would overwrite the input image.')

    try:
        generate_depth(args.image, output)
    except (ImportError, OSError) as exc:
        parser.error(str(exc))

    print(output.resolve())


if __name__ == '__main__':
    main()
