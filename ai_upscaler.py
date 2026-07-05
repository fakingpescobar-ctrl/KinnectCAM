import os

import numpy as np
import torch
import torch.nn.functional as F
from basicsr.archs.srvgg_arch import SRVGGNetCompact

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "realesr-general-x4v3.pth"
)
NATIVE_SCALE = 4
IN_HEIGHT = 480
IN_WIDTH = 640


class RealESRGANUpscaler:
    """Lean direct inference path.

    RealESRGANer's generic enhance() (padding/tiling/color-space bookkeeping meant
    for arbitrary one-off images) costs ~3x more than the model's actual forward
    pass. Since our frame size is always fixed (Kinect's 640x480), we skip that
    wrapper and do the tensor conversion + resize ourselves, keeping everything
    on the GPU until the final copy back to a numpy array.
    """

    def __init__(self, out_scale=2):
        torch.backends.cudnn.benchmark = True
        self.out_scale = out_scale
        self.model = SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_conv=32,
            upscale=NATIVE_SCALE,
            act_type="prelu",
        )
        state = torch.load(MODEL_PATH, map_location="cuda", weights_only=True)
        self.model.load_state_dict(state["params"] if "params" in state else state)
        self.model.eval().half().cuda()

        with torch.no_grad():
            dummy = torch.rand(
                1, 3, IN_HEIGHT, IN_WIDTH, dtype=torch.float16, device="cuda"
            )
            for _ in range(3):
                self.model(dummy)
            torch.cuda.synchronize()

    @torch.no_grad()
    def run(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1]
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).cuda()
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).half() / 255.0

        out = self.model(tensor)

        target_h, target_w = h * self.out_scale, w * self.out_scale
        if out.shape[-2:] != (target_h, target_w):
            out = F.interpolate(
                out, size=(target_h, target_w), mode="bilinear", align_corners=False
            )

        out = out.clamp(0, 1).squeeze(0).permute(1, 2, 0)
        out = (out * 255.0).round().to(torch.uint8).cpu().numpy()
        return np.ascontiguousarray(out[:, :, ::-1])
