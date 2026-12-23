import random
import torch
from abc import ABC, abstractmethod

class RandTransform(ABC):
    @abstractmethod
    def randomize(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def apply_transform(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def inverse_transform(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def forward_image(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def invert_label(self, *args, **kwargs):
        raise NotImplementedError

class RandIntensityDisturbance(RandTransform):
    def __init__(self, p: float = 0.1, brightness_limit: float = 0.5, contrast_limit: float = 0.5, clip: bool = False,
                 beta_by_max: bool = True):
        self.beta = (-brightness_limit, brightness_limit)
        self.alpha = (1 - contrast_limit, 1 + contrast_limit)
        self.clip = clip
        self.beta_by_max = beta_by_max
        self.p = p

        self.alpha_value = None
        self.beta_value = None

        self._do_transform = False

    def randomize(self):
        if random.uniform(0, 1) < self.p:
            self._do_transform = True
            self.alpha_value = random.uniform(self.alpha[0], self.alpha[1])
            self.beta_value = random.uniform(self.beta[0], self.beta[1])

    def apply_transform(self, inputs):
        """
        Apply brightness and contrast transform on image
            Args: inputs, torch.tensor, shape (B, C, H, W)
        """
        if self._do_transform:
            img_t = self.alpha_value * inputs
            if self.beta_by_max:
                img_t = img_t + self.beta_value
            else:
                img_t = img_t + self.beta_value * torch.mean(img_t)
            return torch.clamp(img_t, 0, 1) if self.clip else img_t
        else:
            return inputs

    def inverse_transform(self, img_t):
        raise NotImplementedError

    def forward_image(self, image, randomize=True):
        if randomize:
            self.randomize()
        return self.apply_transform(image)

    def invert_label(self, label_t):
        return label_t

class RandGaussianNoise(RandTransform):
    def __init__(self, p: float = 0.2, mean: float = 0.0, std: float = 0.1, clip: bool = False):
        self.p = p
        self.mean = mean
        self.std = std
        self.clip = clip

        self.std_value = None
        self._do_transform = False

    def randomize(self, inputs):
        if random.uniform(0, 1) < self.p:
            self._do_transform = True
            self.std_value = random.uniform(0, self.std)
            self.noise = torch.normal(self.mean, self.std_value, size=inputs.shape)

    def apply_transform(self, inputs):
        if self._do_transform:
            added = inputs + self.noise.to(inputs.device)
            return torch.clamp(added, 0, 1) if self.clip else added
        else:
            return inputs

    def inverse_transform(self, img_t):
        raise NotImplementedError

    def forward_image(self, image, randomize=True):
        if randomize:
            self.randomize(image)
        return self.apply_transform(image)

    def invert_label(self, label_t):
        return label_t

class FullAugmentor:
    """
    Generate augmented views using intensity disturbance and Gaussian noise.
    """
    def __init__(self):
        self.intensity = RandIntensityDisturbance(p=1, clip=False, beta_by_max=False)
        self.gaussian = RandGaussianNoise(p=0.5, clip=False)

    def forward_image(self, image):
        image = self.intensity.forward_image(image)
        image = self.gaussian.forward_image(image)
        return image
