import time
import threading
import numpy as np
import sounddevice as sd


class AudioReactor:
    """
    Real-time audio analysis engine for live visuals.
    Uses fixed-gain scaling (no creeping auto-gain) and spectral-flux kick detection.
    """

    BAND_RANGES = {
        'sub': (20, 60),
        'bass': (60, 150),
        'low_mid': (150, 500),
        'mid': (500, 2500),
        'high': (2500, 16000)
    }

    # Fixed sensitivity multipliers to map raw FFT magnitudes into [0.0, 1.0].
    # High frequencies have less energy per bin than sub-bass, so they get boosted more.
    BAND_SCALES = {
        'sub': 6.0,
        'bass': 8.0,
        'low_mid': 16.0,
        'mid': 35.0,
        'high': 80.0
    }

    def __init__(
        self,
        device=None,
        sample_rate=48000,
        fft_size=2048,
        hop_size=512,
        gain=1.0,
        noise_gate=0.02,
        kick_threshold=0.2,
        kick_cooldown=0.25
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.gain = gain
        self.noise_gate = noise_gate
        self.kick_threshold = kick_threshold
        self.kick_cooldown = kick_cooldown

        # Thread-safe ring buffer for raw PCM audio
        self._ring_buffer = np.zeros(self.fft_size, dtype=np.float32)
        self._lock = threading.Lock()
        self._window = np.hanning(self.fft_size).astype(np.float32)

        # Precompute FFT frequency bins and masks
        self._freqs = np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)
        self._band_masks = {
            name: (self._freqs >= low) & (self._freqs < high)
            for name, (low, high) in self.BAND_RANGES.items()
        }
        self._kick_mask = (self._freqs >= 70) & (self._freqs <= 200)

        # Public outputs
        self.bands = {name: 0.0 for name in self.BAND_RANGES}
        self.rms = 0.0
        self.kick_trigger = False
        self.kick_env = 0.0

        # Internal state for Kick Detection (Low-Band Spectral Flux)
        self._prev_kick_spec = np.zeros(np.sum(self._kick_mask), dtype=np.float32)
        self._flux_avg = 0.0
        self._last_kick_time = 0.0

        self._stream = None

    def start(self):
        """Starts the non-blocking background audio input stream."""
        if self._stream is not None:
            return
        self._stream = sd.InputStream(
            device=self.device,
            channels=1,
            samplerate=self.sample_rate,
            blocksize=self.hop_size,
            dtype=np.float32,
            callback=self._audio_callback
        )
        self._stream.start()
        return self

    def stop(self):
        """Stops and closes the background audio stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def _audio_callback(self, indata, frames, time_info, status):
        """Zero-DSP callback: shifts the ring buffer and copies new samples."""
        mono = indata[:, 0]
        with self._lock:
            n = len(mono)
            if n >= self.fft_size:
                self._ring_buffer[:] = mono[-self.fft_size:]
            else:
                self._ring_buffer[:-n] = self._ring_buffer[n:]
                self._ring_buffer[-n:] = mono

    def update(self, dt: float):
        """
        Run DSP on the latest audio window. Call once per visual frame.
        
        Args:
            dt: Time elapsed since the last frame in seconds.
        """
        dt = max(dt, 1e-4)
        now = time.perf_counter()

        # 1. Grab latest audio snapshot safely
        with self._lock:
            buf = self._ring_buffer.copy()

        # 2. Compute Windowed Real FFT
        windowed = buf * self._window
        spectrum = np.abs(np.fft.rfft(windowed)) / (self.fft_size * 0.5)

        # 3. Overall RMS (Fixed Gain)
        raw_rms = float(np.sqrt(np.mean(buf ** 2))) * 3.0 * self.gain
        target_rms = float(np.clip(raw_rms, 0.0, 1.0)) if raw_rms > self.noise_gate else 0.0
        self.rms = self._smooth(self.rms, target_rms, dt, attack_hz=25.0, release_hz=8.0)

        # 4. Frequency Bands (Fixed Gain + Asymmetric Smoothing)
        for name, mask in self._band_masks.items():
            if not np.any(mask):
                continue
            raw_energy = float(np.sqrt(np.mean(spectrum[mask] ** 2)))
            scaled = raw_energy * self.BAND_SCALES[name] * self.gain

            # Hard gate below noise_gate so silence is strictly 0.0
            if scaled < self.noise_gate:
                scaled = 0.0
            else:
                scaled = float(np.clip(scaled, 0.0, 1.0))

            self.bands[name] = self._smooth(
                self.bands[name], scaled, dt, attack_hz=30.0, release_hz=8.0
            )

        # 5. Kick Detection via Fixed-Scale Low-Band Spectral Flux
        kick_spec = spectrum[self._kick_mask] * self.BAND_SCALES['bass'] * self.gain

        # Mean positive jump across the kick bins
        flux = float(np.mean(np.maximum(0.0, kick_spec - self._prev_kick_spec)))
        self._prev_kick_spec = kick_spec

        self.kick_trigger = False
        time_since_kick = now - self._last_kick_time

        if (
            flux > max(self._flux_avg * 2.0, self.kick_threshold)
            and self.bands['bass'] > 0.25
            and time_since_kick > self.kick_cooldown
        ):
            self.kick_trigger = True
            self.kick_env = 1.0
            self._last_kick_time = now
        else:
            self.kick_env *= float(np.exp(-dt * 10.0))
            if self.kick_env < 0.001:
                self.kick_env = 0.0

        # Update rolling average of flux AFTER trigger check
        flux_alpha = 1.0 - np.exp(-dt * 5.0)
        self._flux_avg = (1.0 - flux_alpha) * self._flux_avg + flux_alpha * flux

    @staticmethod
    def _smooth(current: float, target: float, dt: float, attack_hz: float, release_hz: float) -> float:
        """Asymmetric exponential smoothing filter."""
        rate = attack_hz if target > current else release_hz
        alpha = 1.0 - float(np.exp(-dt * rate))
        return current + alpha * (target - current)

    @staticmethod
    def list_devices():
        """Prints available audio input devices to help pick a device ID."""
        print(sd.query_devices())


# ================================================================
# STANDALONE TERMINAL TESTER
# Run `python audio.py` to test your audio input in the terminal.
# ================================================================
if __name__ == "__main__":
    print("Available Audio Devices:")
    AudioReactor.list_devices()
    print("\nStarting AudioReactor on default input device... (Press Ctrl+C to quit)\n")

    with AudioReactor() as audio:
        last_t = time.perf_counter()
        try:
            while True:
                time.sleep(1 / 60)
                now = time.perf_counter()
                dt = now - last_t
                last_t = now

                audio.update(dt)

                # Build compact ASCII bar meter
                bars = " | ".join(
                    f"{k[:4].upper()}: {'█' * int(v * 10):<10}"
                    for k, v in audio.bands.items()
                )
                kick_str = "💥 KICK!" if audio.kick_env > 0.4 else "        "
                print(f"\r{bars} | {kick_str}", end="", flush=True)
        except KeyboardInterrupt:
            print("\nStopped.")
