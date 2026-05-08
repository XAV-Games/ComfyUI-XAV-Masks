import torch
import numpy as np
from scipy import ndimage

class FilterMasksByMean:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "threshold": ("FLOAT", {
                    "default": 0.05,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "display": "slider"
                }),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("filtered_masks",)
    FUNCTION = "filter"
    CATEGORY = "XAV/mask/filter"

    def filter(self, masks: torch.Tensor, threshold: float):
        if masks.dim() == 2:
            masks = masks.unsqueeze(0)
        batch_size, height, width = masks.shape
        mean_values = torch.nn.functional.adaptive_avg_pool2d(
            masks.unsqueeze(1), (1, 1)
        ).squeeze()
        keep_mask = mean_values >= threshold
        keep_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        if keep_indices.numel() == 0:
            empty = torch.zeros((0, height, width), dtype=masks.dtype, device=masks.device)
            return (empty,)
        filtered = masks[keep_indices]
        return (filtered,)


class SeparateMaskBlobs:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
                "min_area": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 1000000,
                    "step": 1,
                    "display": "number",
                    "tooltip": "Минимальная площадь блоба в пикселях"
                }),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("blob_masks",)
    FUNCTION = "separate"
    CATEGORY = "XAV/mask/filter"

    def separate(self, masks: torch.Tensor, min_area: int):
        if masks.dim() == 2:
            masks = masks.unsqueeze(0)
        batch_size, height, width = masks.shape
        all_blobs = []
        for i in range(batch_size):
            mask_np = masks[i].cpu().numpy()
            binary = (mask_np > 0.5).astype(np.uint8)
            labeled, num_features = ndimage.label(binary)
            if num_features == 0:
                continue
            for label_id in range(1, num_features + 1):
                blob_mask = np.zeros_like(binary, dtype=np.float32)
                blob_area = np.sum(labeled == label_id)
                if blob_area >= min_area:
                    blob_mask[labeled == label_id] = 1.0
                    all_blobs.append(torch.from_numpy(blob_mask))
        if len(all_blobs) == 0:
            empty = torch.zeros((0, height, width), dtype=torch.float32, device=masks.device)
            return (empty,)
        result = torch.stack(all_blobs, dim=0).to(masks.device)
        return (result,)


NODE_CLASS_MAPPINGS = {
    "XAVFilterMasksByMean": FilterMasksByMean,
    "XAVSeparateMaskBlobs": SeparateMaskBlobs,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XAVFilterMasksByMean": "XAV Filter Masks By Mean",
    "XAVSeparateMaskBlobs": "XAV Separate Mask Blobs",
}