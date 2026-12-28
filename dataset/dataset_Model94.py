import os
import numpy as np
import random
import torch
import glob
import pickle
from torch.utils.data import Dataset

from dataset.dataset_base import BaseDataset
from dataset.mask import random_seismic_sampler_1, continuous_seismic_sampler_1


class Dataset_Model94(BaseDataset):
    def __init__(self, config, img_paths, sampler, mode, dtype=torch.float32, add_gussian=False):
        """
        Initialize the Dataset_Model94 class.

        This function sets up the dataset with the given configuration, image paths, sampler, and mode.

        Args:
            config (object): Configuration object containing dataset parameters.
            img_paths (str or list): Path(s) to the image files or directory.
            sampler (str): The type of sampling method to use.
            mode (str): The mode of operation ('train' or 'test').
            add_gussian (bool, optional): Flag to add Gaussian noise. Defaults to False.

        Returns:
            None

        Note:
            This method initializes various attributes of the Dataset_Model94 class,
            including configuration, image paths, seed, sampler, mode, and noise level.
        """
        super(Dataset_Model94, self).__init__() # 没有的话不继承BaseDataset的方法

        self.config = config.dataset
        self.mode = mode
        self.dtype = dtype
        self.noise_level_img = self.config.noise_level_img
        self.sampler = sampler
        self.seed = config.hyp.seed
        # 只有当 global_masking=True 时，才会启用基于完整数据的道缺失逻辑
        self.global_masking = self.config.global_masking

        print(f"Loading MAVG dataset from directory: {img_paths} | Mode: {mode}")

        # -----------------------------------------------------------
        # Locate files based on mode keywords
        # -----------------------------------------------------------
        # Define keywords based on user requirement:
        # train -> train_meta, val -> val_meta, test -> test_meta
        if mode == 'train':
            meta_keyword = f'train_meta_{self.config.resolution_h}_{self.config.resolution_w}'
        elif mode == 'val':
            meta_keyword = f'val_meta_{self.config.resolution_h}_{self.config.resolution_w}'
        elif mode == 'test':
            meta_keyword = f'test_meta_{self.config.resolution_h}_{self.config.resolution_w}'
        else:
            raise ValueError(f"Dataset mode must be 'train', 'val', or 'test', got {mode}")

        # Find Metadata PKL file
        if img_paths.endswith('.pkl'):
            pkl_path = img_paths
        else:
            # Look for *train_meta*.pkl, etc.
            print(img_paths)
            pkl_search_pattern = os.path.join(img_paths, f'*{meta_keyword}*.pkl')
            pkl_candidates = glob.glob(pkl_search_pattern)
            print(pkl_search_pattern, pkl_candidates)
            pkl_path = pkl_candidates[0]
        print(f"Found metadata file: {pkl_path}")

        # -----------------------------------------------------------
        # Load Data
        # -----------------------------------------------------------
        with open(pkl_path, 'rb') as f:
            self.metadata = pickle.load(f)
            self.metadata = self.metadata['patches']

        # Store keys
        self.meta_keys = list(self.metadata.keys())
        # print("self.meta_keys:", self.meta_keys)

        # Create indices list for iterating
        self.indices = list(range(len(self.meta_keys)))

        # -----------------------------------------------------------
        # Apply Limits and Shuffling
        # -----------------------------------------------------------
        if mode == 'train':
            # Original limit logic
            limit = min(len(self.indices), 10000)
            self.indices = self.indices[:limit]

            if isinstance(self.config.data_use, float) and self.config.data_use != -1.0:
                random.seed(42)
                print("data_use_seed:", 42)
                random.shuffle(self.indices)
                data_num = int(self.config.data_use * len(self.indices))
                self.indices = self.indices[:data_num]
        elif mode == 'val':
                # Val limit
            limit = min(len(self.indices), 3000)
            self.indices = self.indices[:limit]
        else:
            # Test limit
            # print("indices", len(self.indices))
            limit = len(self.indices)
            # limit = min(len(self.indices), 100000) # 6336 13920
            self.indices = self.indices[:limit]

        print(f"Dataset initialized. Samples: {len(self.indices)}")


    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        if self.mode == 'train':
            flag = False
        else:
            flag = True

        # Get the key for this sample
        key_idx = self.indices[idx]
        patch_name = self.meta_keys[key_idx]
        # print("patch_name:", patch_name)
        # print(self.metadata.keys())

        # --------------------------------
        # get patch_H from loaded Metadata using derived index
        # --------------------------------
        patch_H = self.metadata[patch_name]['patch_data'] # Shape: (Time, Trace)

        patch_dict = self.metadata[patch_name]
        #获取 Patch 在原始数据中的绝对坐标信息
        # trace_start: 该 Patch 在完整剖面中的起始道号
        coords = patch_dict.get('coords')
        shot_idx = patch_dict.get('shot_idx')

        # Transform
        transform_image = self.get_transform(patch_H, (self.config.resolution_h, self.config.resolution_w)) # pad=False
        patch_H = transform_image(patch_H)
        _, traindim_time, traindim_trace = patch_H.size()

        # add AWGN
        if self.noise_level_img:
            patch_H_noise = patch_H * 2 - 1
            patch_H_noise = self.add_gussian_noise(patch_H_noise, self.noise_level_img, idx, flag, is_vertical=self.config.is_vertical)
            patch_H_noise = patch_H_noise / 2 + 0.5
        else:
            patch_H_noise = patch_H

        # --------------------------------
        # get patch_mask
        # --------------------------------
        # 在测试且开启global_masking时，按完整地震数据进行整道缺失
        sampler = self.sampler_select(self.sampler)
        c,h,w =patch_H.size()
        if self.global_masking and self.mode == 'test' and coords is not None:
            patch_mask, ratio = self.global_mask(sampler=sampler, shot_idx=shot_idx, coords=coords, size=(h,w))
        else:
            patch_mask, ratio = sampler(traindim_time, traindim_trace, self.config.missing_p, idx, flag)
        # --------------------------------
        # get patch_L
        # --------------------------------
        patch_mask = patch_mask.unsqueeze(0)
        if self.noise_level_img:
            patch_L = patch_H_noise.clone()
        else:
            patch_L = patch_H.clone()
        # patch_mask = patch_mask.permute(0, 2, 1)
        # print("shape:", patch_L.shape, patch_mask.shape)
        patch_L[patch_mask == 0] = 0

        # dtype conversion
        patch_H = patch_H.to(dtype=self.dtype)
        patch_L = patch_L.to(dtype=self.dtype)
        patch_mask = patch_mask.to(dtype=self.dtype)

        if self.noise_level_img != [0]:
            patch_H_noise = patch_H_noise.to(dtype=self.dtype)
            return patch_H, [patch_L, patch_H_noise], patch_name, patch_mask, patch_dict, ratio
        else:
            return patch_H, patch_L, patch_name, patch_mask, patch_dict, ratio

    def sampler_select(self, sampler_name):

        if sampler_name == 'random':
            sampler = self.random_seismic_sampler
        elif sampler_name == 'continus':
            sampler = self.continus_seismic_sampler
        elif sampler_name == 'multiple':
            sampler = self.modified_multiple_seismic_sampler
        elif sampler_name == 'half':
            sampler = self.binary_seismic_sampler_half
        elif sampler_name == 'regular':
            keep = getattr(self.config, 'regular_keep', None)
            from functools import partial
            if keep is None:
                sampler = self.regular_seismic_sampler
            else:
                sampler = partial(
                    self.regular_seismic_sampler,
                    keep=keep,
                    skip_fixed=getattr(self.config, 'regular_skip', None),)

        return sampler

    def global_mask(self, sampler, shot_idx, coords, size):

        # 解包坐标信息
        t_start, tr_start = coords

        #设定完整地震数据的道数 (假设为201道)
        full_traces = 480

        # 这里的目的是保证拼接回完整数据时，缺失的 Trace 是一致的。
        # 做法：
        # 1. 针对整个 Shot (shot_idx) 生成一个全局的 Mask (1, 201)。
        # 2. 使用 shot_idx 强制作为随机种子 (flag=True)。
        #    这意味着，无论当前处理的是该 Shot 下的哪个 Patch，生成的 full_mask 都是完全一样的。
        #    例如：如果 full_mask 第 10 道是 0 (缺失)，那么所有包含第 10 道的 Patch，其对应位置都会是 0。
        # 3. time=1 表示生成的是一维的道掩码，意味着这一道在所有时间点上都是缺失的（整道缺失）。

        full_mask, _ = sampler(1, full_traces, self.config.missing_p, shot_idx, flag=True)

        # 获取当前 Patch 的宽度
        patch_h = size[0]
        patch_w = size[1]

        # 映射逻辑：
        # 根据当前 Patch 的起始道号 tr_start，从全局 full_mask 中截取对应片段。
        # 这样就实现了“将该trace缺失对应到其裁剪后的patch中去”。

        # 边界处理：防止索引越界 (比如 Patch 如果做了 Padding 可能会超出 full_traces)
        if tr_start + patch_w <= full_traces:
            mask_slice = full_mask[:, tr_start : tr_start + patch_w]
        else:
            # 如果 Patch 超出了边界 (通常是 padding 情况)，截取有效部分
            valid_w = full_traces - tr_start
            if valid_w > 0:
                valid_mask = full_mask[:, tr_start:]
                # 超出部分假设不缺失 (补1)，或者补0，视具体 padding 策略而定。这里补1保持数据。
                padding = torch.ones((1, patch_w - valid_w), dtype=full_mask.dtype, device=full_mask.device)
                mask_slice = torch.cat([valid_mask, padding], dim=1)
            else:
                # 极其罕见情况：tr_start 本身就超出了
                mask_slice = torch.ones((1, patch_w), dtype=full_mask.dtype, device=full_mask.device)

        # [中文标注] 维度扩展：将截取到的 (1, W) 扩展为 (Time, W) 以匹配 Patch 形状
        # 这样对于 Patch 中的每一列，它是整列缺失的。
        patch_mask = mask_slice.repeat(patch_h, 1)

        # 计算当前 Patch 的缺失率 (仅供参考，因为全局缺失率是固定的，但局部可能波动)
        ratio = (patch_mask == 0).sum().item() / (patch_h * patch_w)
        # print("patch_mask:", patch_mask.shape)
        return patch_mask, ratio