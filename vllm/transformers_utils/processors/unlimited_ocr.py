# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image processors for Unlimited-OCR and Unlimited-OCR-2."""

from PIL import Image, ImageOps

from vllm.logger import init_logger
from vllm.transformers_utils.processors.deepseek_ocr import DeepseekOCRProcessor

logger = init_logger(__name__)


class UnlimitedOCR2Processor(DeepseekOCRProcessor):
    """Preserve page aspect ratios and allow cropping for multi-image input."""

    def _prepare_global_view(self, image: Image.Image, cropping: bool) -> Image.Image:
        return ImageOps.pad(
            image,
            (self.base_size, self.base_size),
            color=tuple(int(x * 255) for x in self.image_transform.mean),
        )


class UnlimitedOCRProcessor(UnlimitedOCR2Processor):
    """UnlimitedOCR2Processor with crop mode disabled for multi-image input.

    The crop flag then depends on the image count, so
    `UnlimitedOCRMultiModalProcessor` bypasses the processing cache for
    multi-image requests.
    """

    def tokenize_with_images(
        self,
        conversation: str,
        images: list[Image.Image],
        bos: bool = True,
        eos: bool = True,
        cropping: bool = True,
        do_normalize: bool = True,
    ):
        if len(images) > 1 and cropping:
            logger.warning_once(
                "Unlimited-OCR: crop mode is not supported for multi-image "
                "input. Falling back to cropping=False."
            )
            cropping = False
        return super().tokenize_with_images(
            conversation,
            images,
            bos=bos,
            eos=eos,
            cropping=cropping,
            do_normalize=do_normalize,
        )
