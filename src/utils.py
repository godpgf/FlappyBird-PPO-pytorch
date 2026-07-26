import cv2
import numpy as np


def pre_processing(image, width, height):
    image = cv2.cvtColor(cv2.resize(image, (width, height)), cv2.COLOR_BGR2GRAY)
    _, image = cv2.threshold(image, 1, 255, cv2.THRESH_BINARY)
    # 归一化到 0/1，与对照 DQN-FlappyBird 一致，避免输入尺度过大
    return (image[None, :, :].astype(np.float32) / 255.0)
