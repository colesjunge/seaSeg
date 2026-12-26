import numpy as np
import pytest

from seaseg.metrics.segmentation import confusion_matrix, iou_per_class, mean_iou


def _hand_worked_inputs():
    """Small example with hand-computable expected results"""
    target = np.array([[0, 0, 1], [1, 2, 255]])

    pred = np.array([[0, 1, 1], [2, 2, 0]])

    return target, pred


def test_hand_worked_example():
    """Assert handworked example outputs expected"""
    target, pred = _hand_worked_inputs()

    expected_conf = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.int64)

    expected_iou = np.array([0.5, 1 / 3, 0.5])

    assert np.array_equal(confusion_matrix(pred, target), expected_conf)
    assert np.allclose(iou_per_class(expected_conf), expected_iou)
    assert mean_iou(expected_conf) == pytest.approx(4 / 9)


def test_perfect_prediction():
    """Assert perfect prediction has appropriate results"""
    target = np.array([[0, 1, 2], [2, 1, 0]])

    conf = confusion_matrix(target, target)

    expected = np.diag([2, 2, 2])

    assert np.array_equal(conf, expected)
    assert np.array_equal(iou_per_class(conf), [1.0, 1.0, 1.0])
    assert mean_iou(conf) == pytest.approx(1.0)


def test_ignore_excluded():
    """Assert ignore pixels are excluded"""
    target, pred = _hand_worked_inputs()

    pred_a = pred.copy()
    pred_b = pred.copy()

    # Change predictions only at the ignored pixel
    pred_a[1, 2] = 0
    pred_b[1, 2] = 2

    conf_a = confusion_matrix(pred_a, target)
    conf_b = confusion_matrix(pred_b, target)

    assert np.array_equal(conf_a, conf_b)


def test_all_ignore_target():
    """Assert all ignore results in nan"""
    target = np.array([[255, 255], [255, 255]])

    pred = np.array([[0, 1], [2, 0]])

    conf = confusion_matrix(pred, target)

    assert np.array_equal(conf, np.zeros((3, 3), dtype=np.int64))
    assert np.all(np.isnan(iou_per_class(conf)))
    assert np.isnan(mean_iou(conf))


def test_absent_class_is_nan():
    """Assert absent classes nan"""
    target = np.array([[0, 0, 1, 1]])

    pred = np.array([[0, 1, 1, 1]])

    conf = confusion_matrix(pred, target)
    iou = iou_per_class(conf)

    assert np.isnan(iou[2])

    assert np.allclose(iou[:2], [0.5, 2 / 3])

    assert mean_iou(conf) == pytest.approx(np.mean([0.5, 2 / 3]))


def test_matrix_sum_equals_valid_pixels():
    """Assert only valid pixels counted"""
    target, pred = _hand_worked_inputs()

    conf = confusion_matrix(pred, target)

    expected_pixels = np.count_nonzero(target != 255)

    assert conf.sum() == expected_pixels


def test_rows_are_truth_cols_are_pred():
    """Assert no silent transpose"""
    target = np.array([[0]])
    pred = np.array([[2]])

    conf = confusion_matrix(pred, target)

    expected = np.zeros((3, 3), dtype=np.int64)
    expected[0, 2] = 1

    assert np.array_equal(conf, expected)


def test_pooled_differs_from_mean_of_images():
    """Assert pooled mean is different from mean of images"""
    # Large image (99 correct predictions, 1 incorrect)
    target_large = np.zeros((1, 100), dtype=np.int64)
    pred_large = np.zeros((1, 100), dtype=np.int64)
    pred_large[0, 99] = 1

    # Tiny image (both predictions are wrong)
    target_small = np.array([[0, 0]])
    pred_small = np.array([[1, 1]])

    c1 = confusion_matrix(pred_large, target_large)
    c2 = confusion_matrix(pred_small, target_small)

    # Calculate IoU separately for each image
    image_mean = np.mean([mean_iou(c1), mean_iou(c2)])

    # Pool counts before calculating IoU
    pooled_mean = mean_iou(c1 + c2)

    assert pooled_mean != pytest.approx(image_mean)

    # Class 0: 99 / (99 + 0 + 3) = 99/102
    # Class 1: 0 / (0 + 3 + 0) = 0
    # Class 2: undefined, so skipped
    expected_pooled = (99 / 102 + 0) / 2

    assert pooled_mean == pytest.approx(expected_pooled)


def test_uint8_inputs():
    """Assert uint8 inputs are counted the same as int64"""
    target, pred = _hand_worked_inputs()

    target = target.astype(np.uint8)
    pred = pred.astype(np.uint8)

    expected = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.int64)

    assert np.array_equal(confusion_matrix(pred, target), expected)


@pytest.mark.parametrize(
    "pred, target",
    [
        # Shape mismatch
        (np.array([[0]]), np.array([[0, 1]])),
        # Prediction too large
        (np.array([[3, 1]]), np.array([[0, 1]])),
        # Negative prediction
        (np.array([[-1, 1]]), np.array([[0, 1]])),
        # Invalid target
        (np.array([[0, 1]]), np.array([[7, 1]])),
        # Float prediction
        (np.array([[0.0, 1.0]]), np.array([[0, 1]])),
    ],
)
def test_bad_inputs_raise(pred, target):
    """Assert shape mismatch, wrong classes raise ValueError"""
    with pytest.raises(ValueError):
        confusion_matrix(pred, target)


def test_output_dtypes():
    """Assert outputs int64, float64, float, respectively"""
    target, pred = _hand_worked_inputs()

    conf = confusion_matrix(pred, target)
    iou = iou_per_class(conf)
    miou = mean_iou(conf)

    assert conf.dtype == np.int64
    assert iou.dtype == np.float64
    assert isinstance(miou, float)
