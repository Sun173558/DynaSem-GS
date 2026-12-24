import time
import numpy as np
import cv2
import torch
from PIL import Image
from mmseg.datasets import ADE20KDataset
from mmseg.apis import MMSegInferencer


class SemanticSegmentor:
    """Semantic segmentation and visualization class"""

    def __init__(self,
                 model_name='mask2former_swin-t_8xb2-160k_ade20k-512x512'):
        """Initialize segmentor"""
        self.inferencer = MMSegInferencer(
            model=model_name,
            classes=ADE20KDataset.METAINFO['classes'],
            palette=ADE20KDataset.METAINFO['palette'])

        # Class configurations
        self.seg_classes = {
            'table', 'chair', 'sofa', 'desk', 'lamp', 'computer', 'door',
            'stairs', 'box', 'bottle', 'book', 'monitor', 'ball'
        }
        self.dyna_classes = {'person'}

        # Class mappings
        self.classes = ADE20KDataset.METAINFO['classes']
        self.palette = np.array(ADE20KDataset.METAINFO['palette'])
        self.class_to_idx = {
            name: idx
            for idx, name in enumerate(self.classes)
        }
        self.idx_to_class = {
            idx: name
            for idx, name in enumerate(self.classes)
        }

        # Cache for last segmentation results
        self.last_predictions = None
        self.last_original_image = None
        self.last_reference_input = None

    def get_class_name(self, idx):
        """Get class name by index"""
        return self.idx_to_class.get(idx, 'unknown')

    def get_class_idx(self, class_name):
        """Get class index by name"""
        return self.class_to_idx.get(class_name, -1)

    def _convert_to_numpy_for_inference(self, image):
        """Convert input image to numpy format for inference"""
        if isinstance(image, torch.Tensor):
            if image.dim() == 3 and image.shape[0] == 3:
                image = image.permute(1, 2, 0)
            image = image.cpu().numpy()
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        elif isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[0] == 3:
                image = np.transpose(image, (1, 2, 0))
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        return image

    def _convert_output_format(self, mask, reference_input):
        """Convert output format based on reference input"""
        if isinstance(reference_input, torch.Tensor):
            return torch.from_numpy(mask).to(reference_input.device)
        else:
            return mask

    # def segment_image(self, image):
    #     """
    #     Main segmentation interface

    #     Args:
    #         image: Input image (numpy.ndarray or torch.Tensor)

    #     Returns:
    #         predictions: Segmentation results in same format as input
    #     """
    #     # Convert to numpy for inference
    #     original_image = self._convert_to_numpy_for_inference(image)

    #     print(
    #         f"Running semantic segmentation on image shape: {original_image.shape}"
    #     )

    #     # Run inference
    #     start_time = time.time()
    #     result = self.inferencer(original_image, show=False)
    #     inference_time = time.time() - start_time

    #     predictions = result['predictions']

    #     # Cache results
    #     self.last_predictions = predictions
    #     self.last_original_image = original_image
    #     self.last_reference_input = image

    #     # Log basic statistics
    #     unique_classes = np.unique(predictions)
    #     detected_classes = []

    #     for class_idx in unique_classes:
    #         class_name = self.get_class_name(class_idx)
    #         pixel_count = np.sum(predictions == class_idx)
    #         if class_name in self.seg_classes or class_name in self.dyna_classes:
    #             detected_classes.append(f"{class_name}({pixel_count})")

    #     print(f"Segmentation completed in {inference_time:.3f}s")
    #     print(
    #         f"Detected classes: {', '.join(detected_classes) if detected_classes else 'None'}"
    #     )

    #     # Convert to same format as input
    #     predictions = self._convert_output_format(predictions, image)

    #     return predictions

    #这个是加上了计时的。
    def segment_image(self, image):
        """
        Main segmentation interface

        Args:
            image: Input image (numpy.ndarray or torch.Tensor)

        Returns:
            predictions: Segmentation results in same format as input
        """
        import time
        import torch
        import cv2  # 如果报错，请确保环境里安装了 opencv-python
        import numpy as np

        # 1. 动态初始化耗时记录列表（省去去 __init__ 找地方初始化的麻烦）
        if not hasattr(self, 'inference_times'):
            self.inference_times = []
            
        # ==================== 【救急/调优开关】 ====================
        # 如果你的 GPU 跑得太慢、FPS 很难看，把这里改为 True 即可开启降维打击！
        self.downsample_for_speed = False  
        self.target_size = (512, 512)      # 缩放分辨率 (宽, 高)
        # =========================================================

        # Convert to numpy for inference
        original_image = self._convert_to_numpy_for_inference(image)
        orig_h, orig_w = original_image.shape[:2]

        # 2. 如果开启了加速，对输入图像进行下采样
        if self.downsample_for_speed:
            inference_image = cv2.resize(original_image, self.target_size, interpolation=cv2.INTER_LINEAR)
        else:
            inference_image = original_image

        if getattr(self, "quiet_benchmark", False):
            result = self.inferencer(inference_image, show=False)
            self.last_predictions = result["predictions"]
            self.last_original_image = original_image
            self.last_reference_input = image
            return

        print(
            f"Running semantic segmentation on image shape: {inference_image.shape}"
        )

        # 3. 硬件级精准计时开始
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # 阻塞 CPU 直至 GPU 清空历史任务
            
        start_time = time.perf_counter()  # 用 perf_counter 获得微秒级精度
        
        # 运行推理
        result = self.inferencer(inference_image, show=False)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # 确保 GPU 推理确实执行完毕
            
        # 计算毫秒级耗时
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        predictions = result['predictions']

        # 4. 如果开启了加速，将预测的掩码放大回原始分辨率
        if self.downsample_for_speed:
            # 必须用 INTER_NEAREST (最近邻插值)，防止类别标签（如 1 和 2 之间产生 1.5 这种无效类别）
            predictions = cv2.resize(predictions, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        # 累计时间并计算平均值
        self.inference_times.append(inference_time_ms)
        avg_time = np.mean(self.inference_times)

        # Cache results
        self.last_predictions = predictions
        self.last_original_image = original_image
        self.last_reference_input = image

        # Log basic statistics
        unique_classes = np.unique(predictions)
        detected_classes = []

        for class_idx in unique_classes:
            class_name = self.get_class_name(class_idx)
            pixel_count = np.sum(predictions == class_idx)
            if class_name in self.seg_classes or class_name in self.dyna_classes:
                detected_classes.append(f"{class_name}({pixel_count})")

        # 5. 在控制台输出精细的耗时日志（方便你随时复制到 Excel 里）
        print(f"[Timer] Frame {len(self.inference_times)} completed in {inference_time_ms:.2f} ms (Average: {avg_time:.2f} ms)")
        print(
            f"Detected classes: {', '.join(detected_classes) if detected_classes else 'None'}"
        )







    def get_dynamic_mask(self):
        """Get dynamic object binary mask from last segmentation"""
        if self.last_predictions is None:
            return None

        mask = np.zeros(self.last_predictions.shape, dtype=bool)

        for class_name in self.dyna_classes:
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                mask[self.last_predictions == class_idx] = True

        return self._convert_output_format(mask, self.last_reference_input)

    def get_static_mask(self):
        """Get static object binary mask from last segmentation"""
        if self.last_predictions is None:
            return None

        mask = np.zeros(self.last_predictions.shape, dtype=bool)

        for class_name in self.seg_classes:
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                mask[self.last_predictions == class_idx] = True

        return self._convert_output_format(mask, self.last_reference_input)

    def get_class_mask(self, class_names):
        """
        Get binary mask for specified classes from last segmentation

        Args:
            class_names: Class name(s) - string or list of strings

        Returns:
            mask: Binary mask (0/1) for specified classes
        """
        if self.last_predictions is None:
            return None

        if isinstance(class_names, str):
            class_names = [class_names]

        mask = np.zeros(self.last_predictions.shape, dtype=bool)

        for class_name in class_names:
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                mask[self.last_predictions == class_idx] = True

        return self._convert_output_format(mask, self.last_reference_input)

    def get_semantic_image(self):
        if self.last_predictions is None:
            return None

        h, w = self.last_predictions.shape
        color_image = np.zeros((h, w, 3), dtype=np.uint8)

        for class_name in self.seg_classes:
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                mask = self.last_predictions == class_idx
                if np.any(mask):
                    color = self.palette[class_idx]
                    color_image[mask] = color

        if isinstance(self.last_reference_input, torch.Tensor):
            result = torch.from_numpy(color_image).to(
                self.last_reference_input.device)
            if self.last_reference_input.dim(
            ) == 3 and self.last_reference_input.shape[0] == 3:
                result = result.permute(2, 0, 1)
            if self.last_reference_input.max() <= 1.0:
                result = result.float() / 255.0
            return result

        return color_image

    def get_overlay_image(self, alpha=0.8):
        if self.last_predictions is None or self.last_original_image is None:
            return None

        h, w = self.last_predictions.shape
        visualization_mask = np.zeros((h, w, 3), dtype=np.uint8)
        alpha_mask = np.zeros((h, w), dtype=np.float32)

        for class_name in self.seg_classes:
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                mask = self.last_predictions == class_idx
                if np.any(mask):
                    color = self.palette[class_idx]
                    visualization_mask[mask] = color
                    alpha_mask[mask] = alpha

        for class_name in self.dyna_classes:
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                mask = self.last_predictions == class_idx
                if np.any(mask):
                    visualization_mask[mask] = [0, 0, 0]
                    alpha_mask[mask] = alpha

        result_image = self.last_original_image.copy().astype(np.float32)
        for i in range(3):
            result_image[:, :, i] = (self.last_original_image[:, :, i] *
                                     (1 - alpha_mask) +
                                     visualization_mask[:, :, i] * alpha_mask)

        result_image = result_image.astype(np.uint8)

        if isinstance(self.last_reference_input, torch.Tensor):
            result = torch.from_numpy(result_image).to(
                self.last_reference_input.device)
            if self.last_reference_input.dim(
            ) == 3 and self.last_reference_input.shape[0] == 3:
                result = result.permute(2, 0, 1)
            if self.last_reference_input.max() <= 1.0:
                result = result.float() / 255.0
            return result

        return result_image
