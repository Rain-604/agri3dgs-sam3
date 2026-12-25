"""variant_hooks.py - switch training variants with ONE environment variable, so train.py needs only 6 small edits.

  VARIANT=baseline   plain 3DGS (no change)
  VARIANT=mask       saturated pixels (highlights, lamps) are ignored by the loss
  VARIANT=defocus    Gaussian defocus layer (defocus_blur.py) between the render and the loss
  VARIANT=both       both of the above
  optional: DEFOCUS_MODE=depth|uniform   DEFOCUS_START=1000   DEFOCUS_REG=0.01   DEFOCUS_LR=0.01   MASK_V=0.92   MASK_DILATE=9

Test-time renders (render.py) never use these hooks, so they stay sharp. Needs defocus_blur.py in the same folder
(or on sys.path). The author could not run this file (no torch in the build sandbox): the first thing to check is that
the '[variant] ...' line prints at the start of training and defocus.report() lines appear every 500 iterations.

EDITS TO train.py   (line texts are from the graphdeco-inria version that has exposure + depth; if a line differs in
your copy, put the new line in the equivalent place)

 1) at the top, with the other imports:
        import sys; sys.path.insert(0, "/home/<you>/Desktop/agri3dgs/failure_tools")
        from variant_hooks import Variant

 2) right after   gaussians.training_setup(opt)
        variant = Variant.from_env(); variant.setup()

 3) right after   gt_image = viewpoint_cam.original_image.cuda()      (and BEFORE   Ll1 = l1_loss(image, gt_image) )
        image = variant.pre_loss(image, gt_image, render_pkg, iteration)

 4) right before  loss.backward()
        loss = variant.add_reg(loss, iteration)

 5) inside   if iteration < opt.iterations:   in the 'Optimizer step' block, as its first line
        variant.step()

 6) anywhere once per iteration (e.g. just after step 4)
        variant.log(iteration)
"""
import os

import torch

from defocus_blur import DepthDefocus, saturation_mask_t

NAMES = ("baseline", "mask", "defocus", "both")


class Variant:
    def __init__(self, name="baseline", defocus_mode="depth", defocus_start=1000, reg=0.01, lr=1e-2,
                 mask_v=0.92, mask_dilate=9):
        if name not in NAMES:
            raise ValueError(f"VARIANT must be one of {NAMES}, got {name!r}")
        self.name, self.defocus_mode = name, defocus_mode
        self.defocus_start, self.reg, self.lr = int(defocus_start), float(reg), float(lr)
        self.mask_v, self.mask_dilate = float(mask_v), int(mask_dilate)
        self.defocus, self.opt, self._init = None, None, False

    @classmethod
    def from_env(cls):
        e = os.environ.get
        return cls(e("VARIANT", "baseline"), e("DEFOCUS_MODE", "depth"), e("DEFOCUS_START", 1000),
                   e("DEFOCUS_REG", 0.01), e("DEFOCUS_LR", 0.01), e("MASK_V", 0.92), e("MASK_DILATE", 9))

    def setup(self):
        if self.name in ("defocus", "both"):
            self.defocus = DepthDefocus(mode=self.defocus_mode).cuda()
            self.opt = torch.optim.Adam(self.defocus.parameters(), lr=self.lr)
        print(f"[variant] {self.name}  defocus={'on (' + self.defocus_mode + ', from iter ' + str(self.defocus_start) + ')' if self.defocus is not None else 'off'}"
              f"  highlight-mask={'on (v>=' + str(self.mask_v) + ')' if self.name in ('mask', 'both') else 'off'}")

    def pre_loss(self, image, gt_image, render_pkg, iteration):
        """Return the image the loss should see. Blur first, then replace masked pixels by the photo (zero gradient there)."""
        if self.defocus is not None and iteration > self.defocus_start:
            depth = render_pkg.get("depth")                   # inverse depth, (1,H,W) if rasterizer outputs depth
            if depth is None and self.defocus_mode == "depth":
                raise KeyError("DEFOCUS_MODE=depth requires a rasterizer returning render_pkg['depth']; use DEFOCUS_MODE=uniform.")
            if not self._init and depth is not None:
                self.defocus.init_from_depth(depth.detach())
                self._init = True
            image = self.defocus(image, depth)
        if self.name in ("mask", "both"):
            m = saturation_mask_t(gt_image.detach(), self.mask_v, self.mask_dilate)      # (1,H,W): 0 on bright zones
            image = image * m + gt_image.detach() * (1.0 - m)
        return image

    def add_reg(self, loss, iteration):
        if self.defocus is not None and iteration > self.defocus_start:
            loss = loss + self.reg * self.defocus.regulariser()
        return loss

    def step(self):
        if self.opt is not None:
            self.opt.step()                                   # params without gradient (before defocus_start) are skipped
            self.opt.zero_grad(set_to_none=True)

    def log(self, iteration, every=500):
        if self.defocus is not None and iteration > self.defocus_start and iteration % every == 0:
            self.defocus.report()
