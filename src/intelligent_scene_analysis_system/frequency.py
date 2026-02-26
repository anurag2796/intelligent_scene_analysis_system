"""
Module 7: Frequency Domain Processing
Topics: 1D and 2D Fourier Transforms
"""

import cv2
import numpy as np
from scipy import fftpack

class FrequencyDomain:
    def __init__(self):
        pass

    def fft_2d(self, image):
        """
        Compute 2D Fast Fourier Transform
        Returns: complex FFT result
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Compute FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)

        return fshift

    def ifft_2d(self, fft_image):
        """
        Compute Inverse 2D Fast Fourier Transform
        Returns: reconstructed image
        """
        f_ishift = np.fft.ifftshift(fft_image)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.real(img_back)

        return np.uint8(np.clip(img_back, 0, 255))

    def magnitude_spectrum(self, fft_image):
        """Compute magnitude spectrum from FFT"""
        magnitude = 20 * np.log(np.abs(fft_image) + 1)
        return magnitude

    def phase_spectrum(self, fft_image):
        """Compute phase spectrum from FFT"""
        phase = np.angle(fft_image)
        return phase

    def lowpass_filter(self, image, cutoff_frequency=30):
        """
        Apply ideal lowpass filter in frequency domain
        cutoff_frequency: radius in pixels
        """
        fft = self.fft_2d(image)

        rows, cols = image.shape[:2]
        crow, ccol = rows // 2, cols // 2

        # Create mask
        mask = np.zeros((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), cutoff_frequency, 1, thickness=-1)

        # Apply mask
        fft_filtered = fft * mask

        # Inverse FFT
        result = self.ifft_2d(fft_filtered)

        return result

    def highpass_filter(self, image, cutoff_frequency=30):
        """
        Apply ideal highpass filter in frequency domain
        cutoff_frequency: radius in pixels
        """
        fft = self.fft_2d(image)

        rows, cols = image.shape[:2]
        crow, ccol = rows // 2, cols // 2

        # Create mask
        mask = np.ones((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), cutoff_frequency, 0, thickness=-1)

        # Apply mask
        fft_filtered = fft * mask

        # Inverse FFT
        result = self.ifft_2d(fft_filtered)

        return result

    def bandpass_filter(self, image, low_cutoff=20, high_cutoff=60):
        """Apply bandpass filter"""
        fft = self.fft_2d(image)

        rows, cols = image.shape[:2]
        crow, ccol = rows // 2, cols // 2

        # Create mask
        mask = np.zeros((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), high_cutoff, 1, thickness=-1)
        cv2.circle(mask, (ccol, crow), low_cutoff, 0, thickness=-1)

        # Apply mask
        fft_filtered = fft * mask

        # Inverse FFT
        result = self.ifft_2d(fft_filtered)

        return result

    def gaussian_filter_freq(self, image, d0=30):
        """
        Apply Gaussian filter in frequency domain
        d0: cutoff frequency
        """
        fft = self.fft_2d(image)

        rows, cols = image.shape[:2]
        crow, ccol = rows // 2, cols // 2

        # Create Gaussian mask
        u = np.arange(rows)
        v = np.arange(cols)
        u, v = np.meshgrid(u - crow, v - ccol, indexing='ij')
        D = np.sqrt(u**2 + v**2)

        mask = np.exp(-(D**2) / (2 * d0**2))

        # Apply mask
        fft_filtered = fft * mask

        # Inverse FFT
        result = self.ifft_2d(fft_filtered)

        return result

    def remove_periodic_noise(self, image, noise_frequencies):
        """
        Remove periodic noise by notch filtering
        noise_frequencies: list of (u, v) frequency coordinates to suppress
        """
        fft = self.fft_2d(image)

        rows, cols = image.shape[:2]
        crow, ccol = rows // 2, cols // 2

        # Create notch filter
        for (u, v) in noise_frequencies:
            # Remove noise at (u, v) and its symmetric point
            cv2.circle(fft, (ccol + v, crow + u), 5, 0, thickness=-1)
            cv2.circle(fft, (ccol - v, crow - u), 5, 0, thickness=-1)

        # Inverse FFT
        result = self.ifft_2d(fft)

        return result

    def dct_2d(self, image):
        """Compute 2D Discrete Cosine Transform"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        dct = fftpack.dct(fftpack.dct(gray.T, norm='ortho').T, norm='ortho')
        return dct

    def idct_2d(self, dct_image):
        """Compute Inverse 2D Discrete Cosine Transform"""
        idct = fftpack.idct(fftpack.idct(dct_image.T, norm='ortho').T, norm='ortho')
        return np.uint8(np.clip(idct, 0, 255))

if __name__ == "__main__":
    # Example usage
    freq_proc = FrequencyDomain()
    print("FrequencyDomain module ready")
