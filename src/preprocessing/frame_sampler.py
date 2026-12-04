import os

import cv2
import torch


def sample_frames(video_path, num_frames=8, size=(224, 224), max_stride=3, allow_empty=True):
    """
    Sample `num_frames` BGR frames from `video_path` resized to `size`.

    Returns a float tensor of shape [num_frames, 3, H, W] scaled to [0, 1].
    When `allow_empty=False`, raises ValueError if the video cannot be opened
    or yields zero readable frames.
    """
    if not os.path.exists(video_path):
        if allow_empty:
            return torch.zeros(num_frames, 3, size[0], size[1])
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        if allow_empty:
            return torch.zeros(num_frames, 3, size[0], size[1])
        raise ValueError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > num_frames:
        stride = min(max_stride, max(1, total_frames // (num_frames * 2)))
    else:
        stride = 1

    frames = []
    count = 0

    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if count % stride == 0:
            frame = cv2.resize(frame, size)
            frame = torch.tensor(frame).permute(2, 0, 1).float() / 255.0
            frames.append(frame)
        count += 1

    cap.release()

    if len(frames) == 0 and not allow_empty:
        raise ValueError(f"No readable frames decoded from video: {video_path}")

    while len(frames) < num_frames:
        if frames:
            frames.append(frames[-1].clone())
        else:
            frames.append(torch.zeros(3, size[0], size[1]))

    return torch.stack(frames)
