import torch
import torch.nn.functional as F

class ParallaxMorphAnimatorPT:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "total_frames": ("INT", {"default": 12, "min": 2, "max": 120, "step": 1, "display": "number"}),
                "bg_top_percent": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 300.0, "step": 1.0}),
                "bg_bot_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0, "step": 1.0}),
                "fg_top_percent": ("FLOAT", {"default": 40.0, "min": 0.0, "max": 300.0, "step": 1.0}),
                "fg_bot_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0, "step": 1.0}),
            },
            "optional": {
                # 第一组 (基准组)
                "set1_fg": ("IMAGE",), "set1_fg_mask": ("MASK",),
                "set1_sub": ("IMAGE",), "set1_sub_mask": ("MASK",),
                "set1_bg": ("IMAGE",),
                # 第二组
                "set2_fg": ("IMAGE",), "set2_fg_mask": ("MASK",),
                "set2_sub": ("IMAGE",), "set2_sub_mask": ("MASK",),
                "set2_bg": ("IMAGE",),
                # 第三组
                "set3_fg": ("IMAGE",), "set3_fg_mask": ("MASK",),
                "set3_sub": ("IMAGE",), "set3_sub_mask": ("MASK",),
                "set3_bg": ("IMAGE",),
                # 第四组
                "set4_fg": ("IMAGE",), "set4_fg_mask": ("MASK",),
                "set4_sub": ("IMAGE",), "set4_sub_mask": ("MASK",),
                "set4_bg": ("IMAGE",),
            }
        }
    
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("video_frames",)
    FUNCTION = "generate_frames"
    CATEGORY = "Animation/Parallax"

    def prepare_layer(self, img_tensor, mask_tensor, target_h, target_w, device):
        """核心预处理：转为 [1, 4, H, W] 的 RGBA 格式并全部驻留在 GPU"""
        if img_tensor is None:
            return None
        
        # ComfyUI 的图是 [B, H, W, C]。取第一张并转置为 PyTorch 原生 [1, C, H, W]
        img = img_tensor[0:1].to(device).permute(0, 3, 1, 2)
        B, C, H, W = img.shape
        
        # 提取或补全 Alpha 通道
        if C == 3:
            alpha = torch.ones((1, 1, H, W), device=device, dtype=img.dtype)
        else:
            alpha = img[:, 3:4, :, :]
            img = img[:, :3, :, :]
            
        # 外部输入的 Mask 优先级最高
        if mask_tensor is not None:
            mask = mask_tensor.to(device)
            if mask.ndim == 2:     # [H, W]
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.ndim == 3:   # [B, H, W]
                mask = mask[0:1].unsqueeze(1)
            alpha = mask
            
        # 拼接成纯正的 RGBA 张量
        rgba = torch.cat([img, alpha], dim=1) 
        
        # 双线性插值统一分辨率 (在显卡上眨眼间完成)
        if H != target_h or W != target_w:
            rgba = F.interpolate(rgba, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
        return rgba

    def blend(self, bg, fg):
        """全张量矢量化 Alpha 蒙版混合，秒杀 PIL.paste"""
        if fg is None: return bg
        if bg is None: return fg
        
        fg_rgb = fg[:, :3, :, :]
        fg_a = fg[:, 3:4, :, :]
        bg_rgb = bg[:, :3, :, :]
        bg_a = bg[:, 3:4, :, :]
        
        # 张量乘法：前景 * 透明度 + 背景 * (1 - 前景透明度)
        out_rgb = fg_rgb * fg_a + bg_rgb * (1 - fg_a)
        out_a = fg_a + bg_a * (1 - fg_a)
        
        return torch.cat([out_rgb, out_a], dim=1)

    def create_warp_grid(self, H, W, k_top, k_bot, shift_ratio, device):
        """黑科技：生成用于 F.grid_sample 的非线性透视偏移网格"""
        ny = torch.linspace(-1, 1, H, device=device).view(H, 1).expand(H, W)
        nx = torch.linspace(-1, 1, W, device=device).view(1, W).expand(H, W)
        
        # 根据 Y 轴高度 (ny) 动态插值计算宽度拉伸系数 (k)
        k = k_top * (1 - ny) / 2 + k_bot * (ny + 1) / 2
        
        # 推导透视偏移映射 (数学魔法)
        nu = (nx + 1 + 2 * (k - 1) * shift_ratio) / k - 1
        nv = ny  # 垂直方向不拉伸
        
        # 返回格式[1, H, W, 2] 供显卡硬件采样
        grid = torch.stack([nu, nv], dim=-1).unsqueeze(0)
        return grid

    def generate_frames(self, total_frames, bg_top_percent, bg_bot_percent, fg_top_percent, fg_bot_percent, **kwargs):
        
        # 1. 扫描输入，寻找宿主设备 (GPU) 和基准分辨率
        device = None
        base_H, base_W = None, None
        
        for i in range(1, 5):
            for layer in ['sub', 'bg', 'fg']:
                t = kwargs.get(f"set{i}_{layer}")
                if t is not None:
                    if device is None: device = t.device
                    if base_H is None:
                        base_H, base_W = t.shape[1], t.shape[2]
        
        if base_H is None:
            raise ValueError("Parallax Animator: 请至少输入一张图像！")

        # 2. 将所有图层预处理为显存中的标准 RGBA 张量，实现“智能继承”
        active_fg_img, active_fg_mask = None, None
        active_sub_img, active_sub_mask = None, None
        active_bg_img = None
        
        sets_data =[]
        for i in range(1, 5):
            fg = kwargs.get(f"set{i}_fg")
            fg_mask = kwargs.get(f"set{i}_fg_mask")
            sub = kwargs.get(f"set{i}_sub")
            sub_mask = kwargs.get(f"set{i}_sub_mask")
            bg = kwargs.get(f"set{i}_bg")
            
            has_content = any(x is not None for x in [fg, sub, bg])
            if has_content:
                if fg is not None: active_fg_img, active_fg_mask = fg, fg_mask
                if sub is not None: active_sub_img, active_sub_mask = sub, sub_mask
                if bg is not None: active_bg_img = bg
                
                # 在送进循环前，一次性在 GPU 上缩放、装配好 RGBA
                bg_tensor = self.prepare_layer(active_bg_img, None, base_H, base_W, device)
                sub_tensor = self.prepare_layer(active_sub_img, active_sub_mask, base_H, base_W, device)
                fg_tensor = self.prepare_layer(active_fg_img, active_fg_mask, base_H, base_W, device)
                
                sets_data.append({"bg": bg_tensor, "sub": sub_tensor, "fg": fg_tensor})
        
        # 3. 帧率均匀切割 (支持 1组~4组任意搭配)
        num_sets = len(sets_data)
        set_indices =[]
        for i in range(num_sets):
            count = total_frames // num_sets + (1 if i < total_frames % num_sets else 0)
            set_indices.extend([i] * count)

        # 透视倍率预计算
        bg_k_top = 1.0 + bg_top_percent / 100.0
        bg_k_bot = 1.0 + bg_bot_percent / 100.0
        fg_k_top = 1.0 + fg_top_percent / 100.0
        fg_k_bot = 1.0 + fg_bot_percent / 100.0

        out_frames =[]

        # 4. 显卡上的极速渲染循环
        for i in range(total_frames):
            # 时间轴推进 t (0 -> 1.0)
            t = i / (total_frames - 1) if total_frames > 1 else 0
            current_set = sets_data[set_indices[i]]
            
            bg = current_set["bg"]
            sub = current_set["sub"]
            fg = current_set["fg"]
            
            frame = None
            
            # A. 渲染背景 (使用 padding_mode='border' 边缘像素延伸填补空白)
            if bg is not None:
                bg_grid = self.create_warp_grid(base_H, base_W, bg_k_top, bg_k_bot, 1.0 - t, device)
                frame = F.grid_sample(bg, bg_grid, mode='bicubic', padding_mode='border', align_corners=False)
                
            # B. 贴合绝对静止主体
            if sub is not None:
                frame = self.blend(frame, sub)
                
            # C. 渲染前景 (反向视差，使用 padding_mode='zeros' 让边缘透明)
            if fg is not None:
                fg_grid = self.create_warp_grid(base_H, base_W, fg_k_top, fg_k_bot, t, device)
                fg_warped = F.grid_sample(fg, fg_grid, mode='bicubic', padding_mode='zeros', align_corners=False)
                frame = self.blend(frame, fg_warped)
                
            # 防空阵列
            if frame is None:
                frame = torch.zeros((1, 4, base_H, base_W), device=device)
                
            out_frames.append(frame)

        # 5. 堆叠所有的张量帧并返回给 ComfyUI
        final_video = torch.cat(out_frames, dim=0) # [Frames, 4, H, W]
        final_video = final_video.permute(0, 2, 3, 1)[..., :3] # 转回 [Frames, H, W, 3] 并丢弃最终 Alpha
        final_video = torch.clamp(final_video, 0.0, 1.0) # 裁切防止溢出

        return (final_video,)

NODE_CLASS_MAPPINGS = {
    "ParallaxMorphAnimatorPT": ParallaxMorphAnimatorPT
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ParallaxMorphAnimatorPT": "Parallax 3D Morph Animator ⚡ (GPU 提速版)"
}