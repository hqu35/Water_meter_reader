"""Run orientation inference and apply a 180-degree correction when needed."""

from PIL import Image
import torch

from .model import build, letterbox, preprocessing


class OrientationPredictor:
    def __init__(self, checkpoint, device="cuda"):
        self.device = torch.device(device)
        self.model = build(False).to(self.device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.transform = preprocessing(self.model)

    @torch.inference_mode()
    def predict_orientation(self, image):
        probs = self.model(
            self.transform(letterbox(image)).unsqueeze(0).to(self.device)
        ).softmax(-1)[0]
        confidence, label = probs.max(0)
        return (180 if int(label) else 0), float(confidence)

    def correct_orientation(self, image):
        angle, _ = self.predict_orientation(image)
        return (
            image.transpose(Image.Transpose.ROTATE_180)
            if angle == 180
            else image.copy()
        )
