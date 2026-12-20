"""Corruptions synthétiques identiques au notebook Kaggle."""
import cv2
import numpy as np


def corrupt(image, kind, level, rng):
    values=image.astype(float)
    if kind=='noise':
        values+=rng.normal(0,level,(*image.shape[:2],1))
    elif kind=='blur':
        return cv2.GaussianBlur(image,(int(level),int(level)),0)
    elif kind=='brightness':
        values*=1+level
    elif kind=='contrast':
        values=(values-127.5)*(1-level)+127.5
    else:
        raise ValueError(kind)
    return np.clip(values,0,255).astype('uint8')
