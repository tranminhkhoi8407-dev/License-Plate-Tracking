"""Validate a one-class YOLO license-plate dataset before training."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_split(dataset_root: Path, split_value: str | list[str]) -> list[Path]:
    values = [split_value] if isinstance(split_value, str) else split_value
    images: list[Path] = []
    for value in values:
        location = (dataset_root / value).resolve()
        if location.is_file() and location.suffix.lower() == ".txt":
            for line in location.read_text(encoding="utf-8").splitlines():
                candidate = Path(line.strip())
                if not candidate.is_absolute():
                    candidate = dataset_root / candidate
                if candidate.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(candidate.resolve())
        elif location.is_dir():
            images.extend(
                path
                for path in location.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
    return sorted(set(images))


def label_for(image: Path) -> Path:
    parts = list(image.parts)
    image_indexes = [index for index, part in enumerate(parts) if part == "images"]
    if image_indexes:
        parts[image_indexes[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_label(path: Path) -> list[str]:
    errors: list[str] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 5:
            errors.append(f"{path}:{line_number}: cần 5 giá trị, hiện có {len(fields)}")
            continue
        try:
            class_id = int(fields[0])
            x_center, y_center, width, height = map(float, fields[1:])
        except ValueError:
            errors.append(f"{path}:{line_number}: có giá trị không phải số")
            continue
        if class_id != 0:
            errors.append(f"{path}:{line_number}: class id phải là 0, nhận {class_id}")
        if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, width, height)):
            errors.append(f"{path}:{line_number}: tọa độ YOLO phải nằm trong [0, 1]")
        if width <= 0.0 or height <= 0.0:
            errors.append(f"{path}:{line_number}: width/height phải > 0")
        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            errors.append(f"{path}:{line_number}: box vượt biên ngang")
        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            errors.append(f"{path}:{line_number}: box vượt biên dọc")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/license_plate.yaml"))
    parser.add_argument(
        "--max-errors", type=int, default=50, help="Số lỗi tối đa được in"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    declared_root = Path(config.get("path", ".")).expanduser()
    dataset_root = (
        declared_root.resolve()
        if declared_root.is_absolute()
        else (Path.cwd() / declared_root).resolve()
    )

    if config.get("names") not in ({0: "license_plate"}, ["license_plate"]):
        raise SystemExit("names phải chứa đúng một lớp: 0: license_plate")

    errors: list[str] = []
    hashes: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    summary: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        value = config.get(split)
        if not value:
            summary[split] = {"images": 0, "labeled": 0, "background": 0}
            continue
        images = resolve_split(dataset_root, value)
        labeled = 0
        background = 0
        for image in images:
            if not image.is_file():
                errors.append(f"Không tìm thấy ảnh: {image}")
                continue
            hashes[digest(image)].append((split, image))
            label = label_for(image)
            if label.is_file():
                labeled += 1
                errors.extend(validate_label(label))
            else:
                # Missing label is valid YOLO syntax for a negative/background image.
                background += 1
        summary[split] = {
            "images": len(images),
            "labeled": labeled,
            "background": background,
        }

    for occurrences in hashes.values():
        split_names = {split for split, _ in occurrences}
        if len(split_names) > 1:
            description = ", ".join(f"{split}: {path}" for split, path in occurrences)
            errors.append(f"Ảnh trùng giữa các split: {description}")

    print(f"Dataset root: {dataset_root}")
    for split, counts in summary.items():
        print(
            f"{split:>5}: {counts['images']:>6} ảnh | "
            f"{counts['labeled']:>6} có nhãn | "
            f"{counts['background']:>6} ảnh âm"
        )

    if summary["train"]["images"] == 0:
        errors.append("Train split đang rỗng")
    if summary["val"]["images"] == 0:
        errors.append("Validation split đang rỗng")

    if errors:
        print(f"\nTìm thấy {len(errors)} lỗi:")
        for error in errors[: args.max_errors]:
            print(f"- {error}")
        if len(errors) > args.max_errors:
            print(f"- ... còn {len(errors) - args.max_errors} lỗi chưa in")
        raise SystemExit(1)
    print("\nDataset hợp lệ.")


if __name__ == "__main__":
    main()

