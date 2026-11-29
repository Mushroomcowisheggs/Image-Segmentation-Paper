import argparse
import os
import pathlib
import PIL.Image
import PIL.ImageFile
import numpy
import openslide

# Allow loading of truncated TIFF images
PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASET_ROOT = (
    PROJECT_ROOT.parents[1]
    / "materials"
    / "dataset"
    / "Automated Segmentation of Hepatic Vessels and Lobules in Whole-Slide Images Using U-Net Models"
)


def get_largest_factor_in_range(value, min_val, max_val):
    """
    Finds the largest factor of `value` within the range [min_val, max_val].
    This ensures patch_width is a factor of slide_width AND within the specified range.
    """
    factors = [i for i in range(min_val, max_val + 1) if value % i == 0]
    if factors:
        return max(factors)
    else:
        print(f"Warning: No factors of {value} found in range [{min_val}, {max_val}]. Using fallback: {min_val}")
        return min_val


def parse_args():
    parser = argparse.ArgumentParser(description="Stitch patch images back into a full WSI image.")
    parser.add_argument(
        "--input-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "overlay",
        help="Directory containing patch images to stitch.",
    )
    parser.add_argument(
        "--slide-path",
        type=pathlib.Path,
        default=DATASET_ROOT
        / "Testing WSIs"
        / "testndp"
        / "SSES2021 10 LIVER 12 7 21_J-21-153_2_Pig_GS 1-10000 + PSR_RUN12__Liver LL 0h_VAB.ndpi",
        help="Path to the reference .ndpi whole-slide image.",
    )
    parser.add_argument(
        "--output-file",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "stitched_overlay.jpg",
        help="Path to save the stitched JPEG image.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="overlay_patch_",
        help="Filename prefix before patch index (e.g., 'overlay_patch_' or 'mask_patch_').",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = str(args.input_dir)
    slide_path = str(args.slide_path)
    output_file = pathlib.Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Get slide dimensions using openslide
    slide = openslide.OpenSlide(slide_path)
    slide_width, slide_height = slide.dimensions
    slide.close()

    print(f"Slide dimensions: {slide_width} x {slide_height}")

    patch_width = get_largest_factor_in_range(slide_width, 900, 1220)
    patch_height = get_largest_factor_in_range(slide_height, 900, 1200)

    image_width = patch_width
    image_height = patch_height

    print(f"Final patch/image size: {image_width} x {image_height}")
    print(f"Verification: {slide_width} / {patch_width} = {slide_width // patch_width} (exact division: {slide_width % patch_width == 0})")
    print(f"Verification: {slide_height} / {patch_height} = {slide_height // patch_height} (exact division: {slide_height % patch_height == 0})")

    patches_x = int(numpy.ceil(slide_width / patch_width))
    patches_y = int(numpy.ceil(slide_height / patch_height))
    print(f"Number of patches: {patches_x} x {patches_y}")

    rows_per_column = patches_y
    columns = patches_x
    total_images = patches_x * patches_y

    print(f"Grid layout: {rows_per_column} rows x {columns} columns = {total_images} total images")
    print(f"Canvas size will be: {columns * image_width} x {rows_per_column * image_height}")

    canvas = numpy.zeros((rows_per_column * image_height, columns * image_width, 3), dtype=numpy.uint8)
    skipped_images = []

    for i in range(1, total_images + 1):
        img_path = os.path.join(input_dir, f"{args.prefix}{i}.tiff")
        try:
            img = PIL.Image.open(img_path).convert("RGB")
            img = img.crop((0, 0, image_width, image_height))
            img_np = numpy.array(img)

            col = (i - 1) // rows_per_column
            row = (i - 1) % rows_per_column

            y_start = row * image_height
            y_end = y_start + image_height
            x_start = col * image_width
            x_end = x_start + image_width

            canvas[y_start:y_end, x_start:x_end, :] = img_np

            if i % 100 == 0 or i == total_images:
                print(f"Processed image {i}/{total_images}")

        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            skipped_images.append((i, img_path))

    img = PIL.Image.fromarray(canvas)
    print(f"Final canvas size: {img.width} x {img.height}")

    half_size = (img.width // 2, img.height // 2)
    img_resized = img.resize(half_size, PIL.Image.LANCZOS)
    print(f"Resized to: {img_resized.width} x {img_resized.height}")

    img_resized.save(str(output_file), quality=90)
    print(f"\nStitched image saved to: {output_file}")

    if skipped_images:
        skipped_log = output_file.with_name("skipped_images.txt")
        with open(skipped_log, "w") as f:
            for idx, path in skipped_images:
                f.write(f"{idx}: {path}\n")
        print(f"\n{len(skipped_images)} images were skipped due to errors. Details saved to: {skipped_log}")
    else:
        print("\nAll images processed successfully.")

    print("\nSummary:")
    print(f"- Slide dimensions: {slide_width} x {slide_height}")
    print(f"- Patch size: {patch_width} x {patch_height}")
    print(f"- Padded patch size: {image_width} x {image_height}")
    print(f"- Grid: {patches_x} x {patches_y} = {total_images} patches")
    print(f"- Final image size: {img_resized.width} x {img_resized.height}")


if __name__ == "__main__":
    main()