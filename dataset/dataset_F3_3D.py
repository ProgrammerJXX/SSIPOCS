import glob
import os
import pickle
import random

import numpy as np
import torch

from dataset.dataset_base import BaseDataset


class Dataset_F3_3D(BaseDataset):
    """PKL 存 [I,T,X]，网络使用 [C,T,I,X]；每条 (I,X) 道沿时间整体缺失。"""

    def __init__(self, config, img_paths, sampler, mode, dtype=torch.float32, add_gussian=False):
        super(Dataset_F3_3D, self).__init__(dtype=dtype)
        if mode not in ('train', 'val', 'test'):
            raise ValueError('mode 应为 train/val/test')
        self.config = config.dataset
        self.mode, self.dtype, self.sampler = mode, dtype, sampler
        self.seed = config.hyp.seed
        self.noise_level_img = self.config.noise_level_img
        self.global_masking = self.config.global_masking
        if not str(img_paths).endswith('.pkl'):
            paths = sorted(glob.glob(os.path.join(img_paths, f'*{mode}_meta_*.pkl')))
            if len(paths) != 1:
                raise ValueError('请配置唯一的三维 PKL 文件路径')
            img_paths = paths[0]
        print(f'Loading F3 3D dataset: {img_paths} | Mode: {mode}', flush=True)
        with open(img_paths, 'rb') as f:
            saved = pickle.load(f)
        self.global_info = saved['global_info']
        self.metadata = saved['patches']
        if self.global_info['axis_order'] != ['Inline', 'Time', 'Crossline']:
            raise ValueError('PKL 轴顺序必须为 [Inline, Time, Crossline]')
        patch_size = (self.config.resolution_i, self.config.resolution_t, self.config.resolution_x)
        if tuple(self.global_info['patch_size']) != patch_size:
            raise ValueError('配置的 I/T/X 尺寸与 PKL 不一致')
        self.meta_keys = list(self.metadata)
        self.indices = list(range(len(self.meta_keys)))
        if mode == 'train' and self.config.data_use != -1.0:
            if not 0 < self.config.data_use <= 1:
                raise ValueError('data_use 应为 -1 或 (0,1]')
            random.Random(42).shuffle(self.indices)
            self.indices = self.indices[:int(len(self.indices) * self.config.data_use)]
        if not self.indices:
            raise ValueError('数据集为空')
        self.full_mask = None
        if mode == 'test':
            if not self.global_masking:
                raise ValueError('三维测试须启用 global_masking，保证重叠 patch 的观测一致')
            a, b = self.global_info['split_inline_range']
            full_traces = len(self.global_info['crossline_numbers'])
            self.full_mask = self.generate_mask(b-a, full_traces, a, flag=True)
        print(f'Dataset initialized. Samples: {len(self.indices)}; network axes: [C,T,I,X]')

    def __len__(self):
        return len(self.indices)

    def sampler_select(self, sampler_name):
        samplers = {'random': self.random_seismic_sampler,
                    'continus': self.continus_seismic_sampler,
                    'multiple': self.modified_multiple_seismic_sampler,
                    'half': self.binary_seismic_sampler_half,
                    'regular': self.regular_seismic_sampler}
        if sampler_name not in samplers:
            raise ValueError(f'未知采样方式: {sampler_name}')
        return samplers[sampler_name]

    def generate_mask(self, inline, trace, index, flag=False):
        """逐 inline 复用二维采样器；连续缺道仍沿 crossline，不改变采样规则。"""
        sampler = self.sampler_select(self.sampler)
        masks = []
        # 验证/测试局部设置种子，不污染模型初始化和训练的随机数状态。
        if flag:
            random_state = random.getstate()
            try:
                with torch.random.fork_rng(devices=[]):
                    for row in range(inline):
                        seed = self.seed + index + row
                        random.seed(seed)
                        mask, _ = sampler(1, trace, self.config.missing_p, seed, True)
                        masks.append(mask[0])
            finally:
                random.setstate(random_state)
        else:
            for row in range(inline):
                mask, _ = sampler(1, trace, self.config.missing_p, index + row, False)
                masks.append(mask[0])
        return torch.stack(masks)

    def global_mask(self, coords, size):
        """从测试子体的统一 [I,X] 掩码截取 patch，与原 global_mask 形式一致。"""
        i_start, t_start, x_start = coords
        inline, time, trace = size
        a, b = self.global_info['split_inline_range']
        mask = self.full_mask[i_start-a:i_start-a+inline, x_start:x_start+trace]
        if mask.shape != (inline, trace):
            raise ValueError('patch 坐标超出测试子体掩码范围')
        return mask

    def get_transform(self, patch, target_size=None, toCrop=False, pad=False):
        # 三维体不能交给 torchvision.ToTensor 按 HWC 图像解释。
        return torch.from_numpy(np.ascontiguousarray(patch)).permute(1, 0, 2).unsqueeze(0).contiguous()

    def __getitem__(self, idx):
        key_idx = self.indices[idx]
        patch_name = self.meta_keys[key_idx]
        info = self.metadata[patch_name]
        patch_H = self.get_transform(info['patch_data']).to(self.dtype)
        valid = torch.as_tensor(info['valid_mask'], dtype=torch.bool)
        inline, time, trace = info['patch_data'].shape
        if valid.shape != (inline, trace) or not valid.any():
            raise ValueError('valid_mask 形状错误或 patch 没有有效道')
        if self.mode != 'test' and not valid.all():
            raise ValueError('训练/验证只使用全有效 patch，避免将填零视为标签')
        if self.mode == 'test':
            artificial = self.global_mask(info['coords'], (inline, time, trace))
        else:
            artificial = self.generate_mask(inline, trace, key_idx * inline, self.mode != 'train')
        observed = artificial * valid
        patch_mask = observed[None, None].expand(1, time, inline, trace).contiguous()
        patch_L = patch_H.clone()
        levels = list(self.noise_level_img)
        if any(level != 0 for level in levels):
            generator = None
            if self.mode != 'train':
                generator = torch.Generator().manual_seed(self.seed + key_idx)
            shape = (1, 1, inline, trace) if self.config.is_vertical else (1, 1, 1, 1)
            low, high = min(levels), max(levels)
            std = torch.empty(shape, dtype=self.dtype).uniform_(low, high, generator=generator)
            noise = torch.randn(patch_L.shape, dtype=self.dtype, generator=generator) * std
            patch_L = ((patch_L * 2 - 1 + noise).clamp(-1, 1) + 1) / 2
        patch_L = patch_L * patch_mask
        ratio = ((artificial == 0) & valid).sum().item() / valid.sum().item()
        # 避免 DataLoader 再次堆叠一份完整 patch_data；原 PKL 内容不变。
        patch_dict = {key: value for key, value in info.items() if key != 'patch_data'}
        patch_dict['valid_mask'] = valid
        return patch_H, patch_L, patch_name, patch_mask, patch_dict, ratio
