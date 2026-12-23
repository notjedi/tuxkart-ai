"""Per-env stack of the last few encoded frames, flattened oldest to newest."""
import numpy as np


class FrameStack:
    def __init__(self, num_envs: int, num_frames: int, zdim: int):
        self.num_frames = num_frames
        self.zdim = zdim
        self._buf = np.zeros((num_envs, num_frames, zdim), np.float32)

    def reset_all(self, latents: np.ndarray):
        """Fill every slot of every env with that env's latent."""
        self._buf[:] = np.asarray(latents, np.float32)[:, None, :]

    def reset(self, i: int, latent: np.ndarray):
        """Fill every slot of env `i` with `latent` (start of a new episode)."""
        self._buf[i] = np.asarray(latent, np.float32)

    def push(self, latents: np.ndarray, envs=slice(None)):
        """Add the newest latent of these envs (default: all)."""
        self._buf[envs, :-1] = self._buf[envs, 1:]
        self._buf[envs, -1] = latents

    def get(self) -> np.ndarray:
        return self._buf.reshape(len(self._buf), -1).copy()

    def peek_with(self, i: int, latent: np.ndarray) -> np.ndarray:
        """Env `i`'s stack as if `latent` were pushed, without changing the stack."""
        return np.concatenate([self._buf[i, 1:], np.asarray(latent, np.float32)[None]]).reshape(-1)
