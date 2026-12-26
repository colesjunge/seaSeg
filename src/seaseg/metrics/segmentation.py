import numpy as np


def confusion_matrix(
    pred: np.ndarray, target: np.ndarray, num_classes: int = 3, ignore_index: int = 255
) -> np.ndarray:
    """Counts (true, pred) pairs over non-ignored pixels;
    raises on shape mismatch or out-of-range values.
    In: pred (H, W) integer array, values in {0...num_classes-1};
        target (H, W) integer array, values in {0...num_classes-1} union {ignore_index};
        num_classes, 3 (0, 1, 2);
        ignore_index, 255
    Out: conf, (num_classes, num_classes) int64, rows = true, cols = predicted
    """

    # Validate shapes
    if pred.shape != target.shape:
        raise ValueError("pred and target must have the same shape")

    # Validate integer dtypes
    if not np.issubdtype(pred.dtype, np.integer):
        raise ValueError("pred must contain integers")

    if not np.issubdtype(target.dtype, np.integer):
        raise ValueError("target must contain integers")

    # Validate prediction values
    if np.any((pred < 0) | (pred >= num_classes)):
        raise ValueError("pred contains out-of-range values")

    # Validate target values (ignore_index is allowed)
    valid_target = (target >= 0) & (target < num_classes)
    valid_target |= target == ignore_index

    if not np.all(valid_target):
        raise ValueError("target contains out-of-range values")

    # Remove ignored pixels
    valid = target != ignore_index

    t = target[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)

    # Encode each (true, pred) pair as one integer
    indices = num_classes * t + p

    # Count occurrences and reshape into confusion matrix
    conf = np.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)

    return conf.astype(np.int64)


def iou_per_class(conf: np.ndarray) -> np.ndarray:
    """IOU (TP / (TP + FP + FN)) for each class.
    In: conf, (C, C) confusion matrix (one image, or a sum over many)
    Out: (C,) float64, NaN for a class with union 0
    """
    conf = np.asarray(conf)

    # True positives (diagonal)
    tp = np.diag(conf).astype(np.float64)

    # False positives (column sum minus TP)
    fp = conf.sum(axis=0) - tp

    # False negatives (row sum minus TP)
    fn = conf.sum(axis=1) - tp

    # Union = TP + FP + FN
    union = tp + fp + fn

    # Initialize with NaN so zero-union classes remain undefined
    iou = np.full(conf.shape[0], np.nan, dtype=np.float64)

    np.divide(tp, union, out=iou, where=(union != 0))

    return iou


def mean_iou(conf: np.ndarray) -> float:
    """Mean of iou_per_class, skipping NaN classes.
    In: conf, (C, C) confusion matrix (one image, or a sum over many)
    Out: scalar
    """

    iou = iou_per_class(conf)

    # Keep only defined IoU values
    valid_iou = iou[~np.isnan(iou)]

    # mIoU undefined if none are valid
    if valid_iou.size == 0:
        return float("nan")

    return float(np.mean(valid_iou))
