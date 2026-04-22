import torch
import torch.nn.functional as F

# ================= 通配符定义：允许连接一切节点 =================
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False
ANY = AnyType("*")
# =============================================================

# 类名重命名为 V2，彻底隔离
class ParallaxMorphAnimatorV2:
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
                # 端口全部设定为 ANY，内部严格校验过滤
                "set1_fg": (ANY,), "set1_sub": (ANY,), "set1_bg": (ANY,),
                "set2_fg": (ANY,), "set2_sub": (ANY,), "set2_bg": (ANY,),
                "set3_fg": (ANY,), "set3_sub": (ANY,), "set3_bg": (ANY,),
                "set4_fg": (ANY,), "set4_sub": (ANY,), "set4_bg": (ANY,),
            }
        }
    
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("video_frames",)
    FUNCTION = "generate_frames"
    CATEGORY = "Animation/Parallax"

    def is_valid_image(self, t):
        """类型探测：只接受 PyTorch 格式的标准图像张量 [B, H, W, C]"""
        return isinstance(t, torch.Tensor) and t.ndim == 4

    def prepare_layer(self, img_tensor, target_h, target_w, device):
        """预处理：转换为[1, 4, H, W] 的 RGBA 格式并全都在 GPU 上处理"""
        if not self.is_valid_image(img_tensor):
            return None
        
        # 提取并转置为[1, C, H, W]
        img = img_tensor[0:1].to(device).permute(0, 3, 1, 2)
        B, C, H, W = img.shape
        
        # 如果是3通道(RGB)，补全为全不透明的 RGBA
        if C == 3:
            alpha = torch.ones((1, 1, H, W), device=device, dtype=img.dtype)
            rgba = torch.cat([img, alpha], dim=1)
        elif C == 4:
            rgba = img
        else:
            return None # 奇怪通道的图像无视
            
        # 双线性插值统一分辨率
        if H != target_h or W != target_w:
            rgba = F.interpolate(rgba, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
        return rgba

    def blend(self, bg, fg):
        """全张量矢量化 Alpha 蒙版混合"""
        if fg is None: return bg
        if bg is None: return fg
        
        fg_rgb = fg[:, :3, :, :]
        fg_a = fg[:, 3:4, :, :]
        bg_rgb = bg[:, :3, :, :]
        bg_a = bg[:, 3:4, :, :]
        
        out_rgb = fg_rgb * fg_a + bg_rgb * (1 - fg_a)
        out_a = fg_a + bg_a * (1 - fg_a)
        
        return torch.cat([out_rgb, out_a], dim=1)

    def create_warp_grid(self, H, W, k_top, k_bot, shift_ratio, device):
        """生成用于 F.grid_sample 的非线性透视偏移网格"""
        ny = torch.linspace(-1, 1, H, device=device).view(H, 1).expand(H, W)
        nx = torch.linspace(-1, 1, W, device=device).view(1, W).expand(H, W)
        
        k = k_top * (1 - ny) / 2 + k_bot * (ny + 1) / 2
        nu = (nx + 1 + 2 * (k - 1) * shift_ratio) / k - 1
        nv = ny
        
        grid = torch.stack([nu, nv], dim=-1).unsqueeze(0)
        return grid

    def generate_frames(self, total_frames, bg_top_percent, bg_bot_percent, fg_top_percent, fg_bot_percent, **kwargs):
        raw_sets =[]

        # 1. 严格隔离检索：只留下真实有效的图像组
        for i in range(1, 5):
            fg = kwargs.get(f"set{i}_fg")
            sub = kwargs.get(f"set{i}_sub")
            bg = kwargs.get(f"set{i}_bg")
            
            # 只要这三个输入里有一个是真正的图片 Tensor，这一组就算成立
            if self.is_valid_image(fg) or self.is_valid_image(sub) or self.is_valid_image(bg):
                raw_sets.append({
                    "fg": fg if self.is_valid_image(fg) else None,
                    "sub": sub if self.is_valid_image(sub) else None,
                    "bg": bg if self.is_valid_image(bg) else None
                })

        if len(raw_sets) == 0:
            raise ValueError("Parallax Animator V2 错误: 您没有连入任何有效的图像！")

        # 2. 寻找宿主设备和基准分辨率 (以连入的第一张有效图为准)
        device = None
        base_H, base_W = None, None
        
        for s in raw_sets:
            for layer in ['sub', 'bg', 'fg']:
                t = s[layer]
                if t is not None:
                    if device is None: device = t.device
                    if base_H is None:
                        base_H, base_W = t.shape[1], t.shape[2]
                    break
            if base_H is not None:
                break

        # 3. 将有效组进行独立的预处理
        processed_sets =[]
        for s in raw_sets:
            bg_tensor = self.prepare_layer(s["bg"], base_H, base_W, device)
            sub_tensor = self.prepare_layer(s["sub"], base_H, base_W, device)
            fg_tensor = self.prepare_layer(s["fg"], base_H, base_W, device)
            processed_sets.append({"bg": bg_tensor, "sub": sub_tensor, "fg": fg_tensor})

        # 4. 智能帧率分配 (只平分给有效的组数)
        num_sets = len(processed_sets)
        set_indices =[]
        for i in range(num_sets):
            # 将总帧数切分，如果有余数自动补在前几组
            count = total_frames // num_sets + (1 if i < total_frames % num_sets else 0)
            set_indices.extend([i] * count)

        # 透视倍率预计算
        bg_k_top = 1.0 + bg_top_percent / 100.0
        bg_k_bot = 1.0 + bg_bot_percent / 100.0
        fg_k_top = 1.0 + fg_top_percent / 100.0
        fg_k_bot = 1.0 + fg_bot_percent / 100.0

        out_frames =[]

        # 5. 显卡极速透视渲染循环
        for i in range(total_frames):
            # 全局时间轴 t，统一位移，不随换装打断
            t = i / (total_frames - 1) if total_frames > 1 else 0
            
            # 当前帧属于第几套图层 (各自独立，无继承)
            current_set = processed_sets[set_indices[i]]
            bg = current_set["bg"]
            sub = current_set["sub"]
            fg = current_set["fg"]
            
            frame = None
            
            # A. 渲染背景
            if bg is not None:
                bg_grid = self.create_warp_grid(base_H, base_W, bg_k_top, bg_k_bot, 1.0 - t, device)
                frame = F.grid_sample(bg, bg_grid, mode='bicubic', padding_mode='border', align_corners=False)
                
            # B. 贴合主体
            if sub is not None:
                frame = self.blend(frame, sub)
                
            # C. 渲染前景
            if fg is not None:
                fg_grid = self.create_warp_grid(base_H, base_W, fg_k_top, fg_k_bot, t, device)
                fg_warped = F.grid_sample(fg, fg_grid, mode='bicubic', padding_mode='zeros', align_corners=False)
                frame = self.blend(frame, fg_warped)
                
            # 如果这组连一张图都没传，补纯黑透明底防报错
            if frame is None:
                frame = torch.zeros((1, 4, base_H, base_W), device=device)
                
            out_frames.append(frame)

        # 6. 打包视频输出
        final_video = torch.cat(out_frames, dim=0)                             #[Frames, 4, H, W]
        final_video = final_video.permute(0, 2, 3, 1)[..., :3]                 # 转为 ComfyUI 的 [Frames, H, W, 3]
        final_video = torch.clamp(final_video, 0.0, 1.0)                       # 修剪防溢出

        return (final_video,)

# 使用全新独一无二的注册ID
NODE_CLASS_MAPPINGS = {
    "ParallaxMorphAnimatorV2": ParallaxMorphAnimatorV2
}

# 全新的 UI 搜索名字
NODE_DISPLAY_NAME_MAPPINGS = {
    "ParallaxMorphAnimatorV2": "Parallax 3D Morph V2 🛡️ (独立图层版)"
}
