from crop_transform import crop_to_original_box, original_to_crop_box


def test_roundtrip_crop_transform() -> None:
    img_w, img_h = 1280.0, 720.0
    crop_xyxy = [200.0, 150.0, 1000.0, 650.0]

    samples = [
        [300, 250, 500, 450],
        [450, 400, 700, 620],
        [250, 180, 850, 750],
    ]
    max_err = 0
    for box in samples:
        cropped = original_to_crop_box(box, crop_xyxy, img_w, img_h)
        restored = crop_to_original_box(cropped, crop_xyxy, img_w, img_h)
        diffs = [abs(a - b) for a, b in zip(box, restored)]
        max_err = max(max_err, max(diffs))
        assert max(diffs) <= 2, f"Roundtrip error too large: {box} -> {cropped} -> {restored}"

    # Identity crop (full frame) should have 0 error
    full_box = [407, 511, 600, 647]
    assert crop_to_original_box(full_box, [0.0, 0.0, img_w, img_h], img_w, img_h) == full_box
    print(f"test_roundtrip_crop_transform PASSED (max_roundtrip_err={max_err}/1000)")


if __name__ == "__main__":
    test_roundtrip_crop_transform()
