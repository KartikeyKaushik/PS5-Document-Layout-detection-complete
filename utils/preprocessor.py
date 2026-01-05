import cv2
import numpy as np
from pathlib import Path
from deskew import determine_skew
from skimage.transform import rotate

class ImagePreprocessor:
    def __init__(self, blur_thresh: float = 32.0):
        self.blur_thresh = blur_thresh

    def _calculate_skew_angle(self, image):
        if self._is_blurry(image):
            image = self._sharpen_image(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        angle = determine_skew(gray, num_peaks=30, angle_pm_90=True)
        return angle if angle else 0

    def _rotate(self, image, angle):
        rotated = rotate(image, angle, mode='edge') * 255
        return rotated.astype(np.uint8)

    def _is_blurry(self, img, size=60):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        (h, w) = gray.shape
        (cX, cY) = (int(w / 2.0), int(h / 2.0))
        fft = np.fft.fft2(gray)
        fftShift = np.fft.fftshift(fft)
        fftShift[cY - size:cY + size, cX - size:cX + size] = 0
        fftShift = np.fft.ifftshift(fftShift)
        recon = np.fft.ifft2(fftShift)
        magnitude = 20 * np.log(np.abs(recon))
        return np.mean(magnitude) <= self.blur_thresh

    def _sharpen_image(self, img):
        blurred = cv2.GaussianBlur(img, (7, 7), sigmaX=3)
        return cv2.addWeighted(img, 3.5, blurred, -2.5, 0)

    def preprocess(self, image_path: Path) -> Path:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image at '{image_path}'") 
        is_blur = self._is_blurry(img)
        angle = self._calculate_skew_angle(img)
        if angle == 0 and not is_blur:
            return image_path
        if is_blur:
            img = self._sharpen_image(img)
        if abs(angle) > 0:
            img = self._rotate(img, angle)
        preprocessed_directory = Path(f"preprocessed_{image_path.parent.name}")
        preprocessed_directory.mkdir(exist_ok=True)
        clean_path = preprocessed_directory / f"preprocessed_{image_path.name}"
        cv2.imwrite(str(clean_path), img)
        return clean_path
