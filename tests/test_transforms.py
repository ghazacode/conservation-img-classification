"""Image loading, train/eval transforms and the box-safe zoom used by the full-frame model."""

import random

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from conservision.dataset import CameraTrapDataset
from conservision.transforms import BoxSafeResizedCrop, ImagePreprocessor, ImageTransformFactory


def _image(w=640, h=360, mode="RGB"):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr).convert(mode)


# ------------------------------------------------------------ preprocessing
def test_crop_bottom_removes_the_info_bar():
    pre = ImagePreprocessor(crop_bottom_ratio=0.1)
    assert pre.crop_bottom(_image(640, 360)).size == (640, 324)  # 10% of 360 = 36 rows removed


def test_zero_ratio_keeps_image_unchanged():
    assert ImagePreprocessor(0.0).crop_bottom(_image(320, 240)).size == (320, 240)


def test_greyscale_ir_frames_load_as_rgb(tmp_path):
    path = tmp_path / "ir.jpg"
    _image(160, 120, mode="L").save(path)
    assert ImagePreprocessor(0.07).load(path).mode == "RGB"


# --------------------------------------------------------------- transforms
def test_train_and_eval_outputs_have_the_same_shape(cfg):
    factory = ImageTransformFactory(cfg.augment, img_size=128)
    img = _image(960, 540)
    for tf in (factory.build_train(), factory.build_eval()):
        x = tf(img)
        assert x.shape == (3, 128, 128)
        assert x.dtype == torch.float32


def test_eval_transform_is_deterministic(cfg):
    tf = ImageTransformFactory(cfg.augment, img_size=96).build_eval()
    img = _image()
    assert torch.equal(tf(img), tf(img))


def test_train_transform_without_crop_leaves_out_random_resized_crop(cfg):
    factory = ImageTransformFactory(cfg.augment, 96)
    assert any(isinstance(t, v2.RandomResizedCrop) for t in factory.build_train().transforms)
    assert not any(isinstance(t, v2.RandomResizedCrop) for t in factory.build_train(crop=False).transforms)


# ------------------------------------------------------------ box-safe zoom
def test_box_safe_crop_always_keeps_the_box_centre():
    crop = BoxSafeResizedCrop(224, (0.4, 1.0), (0.75, 1.78), nobox_min_scale=0.8, rng=random.Random(0))
    rng = np.random.default_rng(6)
    W, H = 640, 324
    for _ in range(500):
        w, h = rng.uniform(0.01, 0.3, 2)
        xc, yc = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
        left, top, cw, ch = crop.get_params(W, H, (xc, yc, w, h), True)
        assert 0 <= left and left + cw <= W and 0 <= top and top + ch <= H
        assert left - 1 <= xc * W <= left + cw + 1 and top - 1 <= yc * H <= top + ch + 1
        if w * W <= cw and h * H <= ch:  # the whole box fits in the window -> it is kept whole
            assert left - 1 <= (xc - w / 2) * W and (xc + w / 2) * W <= left + cw + 1
            assert top - 1 <= (yc - h / 2) * H and (yc + h / 2) * H <= top + ch + 1


def test_box_safe_crop_is_gentle_for_animals_without_a_box():
    crop = BoxSafeResizedCrop(224, (0.4, 1.0), (0.75, 1.78), nobox_min_scale=0.8, rng=random.Random(1))

    def area(params):
        return params[2] * params[3] / (640 * 324)

    animal = [area(crop.get_params(640, 324, None, True)) for _ in range(300)]
    blank = [area(crop.get_params(640, 324, None, False)) for _ in range(300)]
    assert min(animal) >= 0.78  # at least 80% of the frame, minus pixel rounding
    assert min(blank) < 0.7  # blank photos keep the normal 40-100% zoom


def test_box_safe_crop_returns_a_square_image_of_the_model_size():
    crop = BoxSafeResizedCrop(96, (0.4, 1.0), (0.75, 1.78), nobox_min_scale=0.8)
    assert crop(Image.new("RGB", (640, 324)), (0.5, 0.5, 0.1, 0.1), True).size == (96, 96)


def test_dataset_passes_each_images_box_to_the_pre_crop(tmp_path):
    Image.new("RGB", (64, 40)).save(tmp_path / "a.jpg")
    seen = []

    def pre_crop(img, box, is_animal):
        seen.append((box, is_animal))
        return img

    ds = CameraTrapDataset(
        [str(tmp_path / "a.jpg")], ImagePreprocessor(0.1), lambda im: im.size, [3],
        pre_crop=pre_crop, crop_info=[((0.5, 0.5, 0.2, 0.2), True)],
    )
    _, y = ds[0]
    assert seen == [((0.5, 0.5, 0.2, 0.2), True)] and y == 3
