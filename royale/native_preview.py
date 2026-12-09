"""Full-pixel local preview in an isolated, read-only native window."""
from __future__ import annotations

import multiprocessing
from queue import Empty, Full

import cv2


def _viewer(frames, stopped):
    window = "Oracle | MuMu native preview | Esc closes preview"
    created = False
    try:
        while not stopped.is_set():
            try:
                image = frames.get(timeout=.03)
            except Empty:
                image = None
            if image is not None:
                height, width = image.shape[:2]
                if not created:
                    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    scale = min(1., 1000 / height)
                    cv2.resizeWindow(window, round(width * scale), round(height * scale))
                    created = True
                cv2.imshow(window, image)
            if created:
                key = cv2.waitKey(10) & 0xff
                if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("1"):
                    cv2.resizeWindow(window, width, height)
    finally:
        if created:
            cv2.destroyWindow(window)
        stopped.set()


class NativePreview:
    viewer = staticmethod(_viewer)

    def __init__(self):
        self.process = self.frames = self.stopped = None
        self.last_frame = None

    @property
    def active(self):
        return self.process is not None and self.process.is_alive() and not self.stopped.is_set()

    def start(self):
        self.close()
        context = multiprocessing.get_context("spawn")
        self.frames = context.Queue(maxsize=1)
        self.stopped = context.Event()
        self.process = context.Process(target=self.viewer, args=(self.frames, self.stopped), daemon=True)
        self.process.start()
        self.last_frame = None

    def publish(self, frame):
        if not self.active or frame is None or frame.id == self.last_frame:
            return
        try:
            self.frames.put_nowait(frame.image.copy())
            self.last_frame = frame.id
        except Full:
            # A full queue drops this display frame, never blocking stop or inference.
            pass

    def close(self):
        if self.stopped:
            self.stopped.set()
        if self.process:
            self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1)
        if self.frames:
            self.frames.cancel_join_thread()
            self.frames.close()
        self.process = self.frames = self.stopped = None
