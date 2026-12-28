import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import numpy as np
import os
import random
from omegaconf import ListConfig

class BaseDataset(data.Dataset):
    """_summary_

    Args:
        data (_type_): _description_
    """

    def __init__(self, dtype=torch.dtype):
        super(BaseDataset, self).__init__()
        self.dtype = dtype

    def get_transform(self, patch, target_size, toCrop=False, pad=False):

        h, w = patch.shape

        transform_list = []
        transform_list.append(transforms.ToTensor())
        if toCrop =='CenterCrop':
            transform_list.append(transforms.CenterCrop(target_size))
        if pad == True:
            transform_list.append(transforms.Pad(padding=(0, 0, target_size-w, 0)))

        return transforms.Compose(transform_list)

    def add_gussian_noise(self, img, noise_level_img, index, flag=False, is_vertical=False):  # __类中的私有方法或属性  普通的可以调用

        seed = index
        if flag:
            torch.manual_seed(seed)  # 保证结果可复现

        # 确保输入是 tensor 类型
        if not isinstance(img, torch.Tensor):
            img = torch.tensor(img, dtype=self.dtype)

        # 生成和 img 相同形状的高斯噪声
        if noise_level_img != [0.0]:
            if is_vertical: # 如果开启按道添加噪声
                if len(noise_level_img) > 1:
                    # 为每一道生成一个随机的噪声标准差，形状 (1, W)
                    noise_std = torch.zeros((1, img.shape[1]), dtype=self.dtype, device=img.device).uniform_(noise_level_img[0], noise_level_img[1])
                else:
                    noise_std = torch.full((1, img.shape[1]), noise_level_img[0], dtype=self.dtype, device=img.device)

                # 生成标准正态分布噪声，并乘以对应的道标准差
                gussian_noise = torch.normal(mean=0.0, std=1.0, size=img.shape).to(img.device) * noise_std
            else:
                if len(noise_level_img)>1:
                    noise_std = random.uniform(noise_level_img[0], noise_level_img[1])
                    gussian_noise = torch.normal(mean=0.0, std=noise_std, size=img.shape).to(img.device)
                else:
                    gussian_noise = torch.normal(mean=0.0, std=noise_level_img[0], size=img.shape).to(img.device)
        else:
            gussian_noise = 0

        # 将高斯噪声加到原图像上
        img = img + gussian_noise

        # 如果需要，可以选择剪裁到 [0, 1] 范围（或者其他合适的范围）
        img = torch.clamp(img, -1, 1)
        return img

    def list_txt_files(self, directory):
        txt_files = []
        # 遍历目录中的所有文件
        for file in os.listdir(directory):
            # 检查文件是否以 .txt 结尾，并加入列表
            if file.endswith('.txt'):
                txt_files.append(os.path.join(directory, file))
        return txt_files

    def random_seismic_sampler(self, time, trace, p, index, flag=False, *arg):
        """随机去除道集的函数

        Args:
            time (_type_): 时间步数（每个样本的行数）
            trace (_type_): 道数（每个样本的列数）
            p (_type_): 固定缺失道数比例(范围从 0 到 1)
            flag (bool, optional):是否使用随机种子. Defaults to False.

        Returns:
            binary_random_matrix: 缺失数据的三维数组 ans(转换为浮点数格式)
            ratio: 实际缺失的比例
        """
        ans = torch.ones([time, trace], dtype=self.dtype)

        seed = index
        if flag:
            torch.manual_seed(seed)  # 保证结果可复现
        # print("isinstance(p, ListConfig):", isinstance(p, ListConfig))

        if isinstance(p, ListConfig):
            p = list(p)
            p = random.choice(p)

        # 移除原来的 min_missing_traces 和 max_missing_traces 计算逻辑
        # 直接根据固定的缺失率 p，计算需要缺失的精确列数
        num_missing_traces = int(p * trace)

        # 随机选择列进行缺失
        missing_indices = torch.randperm(trace)[:num_missing_traces]
        ans[:, missing_indices] = 0

        ratio = (ans == 0).sum().item() / (time * trace)

        binary_random_matrix = ans
        return binary_random_matrix, ratio

    def continus_seismic_sampler(self, time, trace, p, index, flag=False, *arg):
        """随机去除连续道集的函数

        Args:
            time (_type_): _description_
            trace (_type_): _description_
            p (_type_): 固定连续缺失比例
            index (_type_): _description_
            flag (bool, optional): _description_. Defaults to False.

        Returns:
            _type_: _description_
        """
        ans = torch.ones([time, trace], dtype=self.dtype)

        seed = index
        if flag:
            torch.manual_seed(seed)  # 设置随机种子

        if isinstance(p, ListConfig):
            p = list(p)
            p = random.choice(p)

        # 1. 直接计算固定的连续缺失宽度 (道数)
        missing_width = int(p * trace)

        # 2. 计算能够放置这个固定宽度缺失块的最大合发起点
        # 否则起始点如果太靠后，加上 missing_width 就会超出 trace 的总长度
        max_start_idx = trace - missing_width

        # 3. 在 [0, max_start_idx] 范围内随机选择一个起始点
        if max_start_idx > 0:
            start = torch.randint(0, max_start_idx + 1, (1,)).item()
        else:
            start = 0 # 如果缺失率达到 100%，起点只能是 0

        end = start + missing_width

        ans[:, start:end] = 0
        ratio = (ans == 0).sum().item() / (time * trace)
        # print(ratio)

        binary_random_matrix = ans
        return binary_random_matrix, ratio

    def modified_multiple_seismic_sampler(self, time, trace, p, index, flag=True, p_continuous=0.1, *arg):
        """下面写多种缺失共存的道集的函数
        连续和随机缺失缺失:总缺失率 0.2-0.9(p), 连续缺失的比例 0.1-0.4(p_continuous)

        Args:
            time (_type_): _description_
            trace (_type_): _description_
            p (_type_): _description_
            index (_type_): _description_
            flag (bool, optional): _description_. Defaults to True.
            p_continuous (float, optional): _description_. Defaults to 0.4.

        Returns:
            _type_: _description_
        """
        # -------------------------
        ans = torch.ones([time, trace], dtype=self.dtype)

        seed = index
        if flag:
            torch.manual_seed(seed)

        if isinstance(p, ListConfig):
            p = list(p)
            total_missing_rate = random.choice(p)
        else:
            total_missing_rate = p

        # 随机分配连续缺失的比例 0.1-0.4
        if isinstance(p_continuous, (list, tuple)) and len(p_continuous) == 2:
            continuous_missing_rate = random.uniform(p_continuous[0], p_continuous[1])
        else:
            continuous_missing_rate = p_continuous

        # # 随机生成总缺失率 0.2-0.9（p）
        # total_missing_rate = 0.2 + (p - 0.2) * torch.rand(1).item()
        # # 随机分配连续缺失的比例 0.1-0.4
        # continuous_missing_rate = 0.1 + (p_continuous - 0.1) * torch.rand(1).item()
        # 计算连续缺失的列数
        num_continuous_missing_cols = int(trace * continuous_missing_rate)
        # 随机选择连续缺失的起始列
        start_col = torch.randint(0, trace - num_continuous_missing_cols + 1, (1,)).item()
        # 应用连续缺失
        ans[:, start_col:start_col + num_continuous_missing_cols] = 0

        # 应用随机缺失
        if p_continuous == 0.4:
            for col in range(trace):
                if col < start_col or col >= start_col + num_continuous_missing_cols:
                    if torch.rand(1).item() < (total_missing_rate - continuous_missing_rate):
                        ans[:, col] = 0

            ratio = (ans == 0).sum().item() / (time * trace)
        else:
            # 收集所有符合条件的列号
            eligible_cols = [
                col for col in range(trace)
                if col < start_col or col >= (start_col + num_continuous_missing_cols)
            ]

            # 计算需要缺失的列数（按比例）
            # missing_rate = (total_missing_rate - continuous_missing_rate)
            missing_rate = (trace*total_missing_rate - trace*continuous_missing_rate)/(trace - trace*p_continuous)
            num_missing_cols = int(round(len(eligible_cols) * missing_rate))

            # 随机选取列并置零
            if eligible_cols and num_missing_cols > 0:
                selected_cols = torch.randperm(len(eligible_cols))[:num_missing_cols].tolist()
                for col_idx in selected_cols:
                    ans[:, eligible_cols[col_idx]] = 0

            ratio = (ans == 0).sum().item() / (time * trace)

        binary_random_matrix = ans
        return binary_random_matrix, ratio

    def binary_seismic_sampler_half(self, time, trace, p, index, flag=False, *arg):
        """下面写随机去除连续道集的函数 只在训练、验证默认为True
        从trace=0开始或者trace=num_trace结束
        这里注意flag=true 没有unif_random = 0.1 + (p - 0.1) * torch.rand(1)

        Args:
            time (_type_): _description_
            trace (_type_): _description_
            p (_type_): _description_
            index (_type_): _description_
            flag (bool, optional): True False None. Defaults to False.

        Returns:
            _type_: _description_
        """
        ans = torch.ones((time, trace), dtype=self.dtype)

        if isinstance(p, ListConfig):
            p = list(p)
            p = random.choice(p)

        seed = index + 35000
        if flag == True:
            torch.manual_seed(seed)  # 设置随机种子
            unif_random = 0.1 + (p - 0.1) * torch.rand(1)  # 生成0.1-p均匀分布的随机数
        elif flag == False:
            unif_random = 0.1 + (p - 0.1) * torch.rand(1)
        else:
            unif_random = torch.ones(1) * p
        pflag = torch.rand(1)  # 生成pflag

        if isinstance(p, (list, tuple)) and len(p) == 2:
            # half 模式需要特殊处理：范围采样后重新计算 unif_random
            actual_p = random.uniform(p[0], p[1])
            unif_random = 0.1 + (actual_p - 0.1) * torch.rand(1)

        if pflag < 0.5:
            # 如果 pflag 小于 0.5 计算缺失的结束位置 end，将从开始到 end 的所有道的数据设置为 0
            end = (trace * unif_random).to(torch.int16)
            ans[:, :end.item() + 1] = 0  # 从开始到 end 的数据设置为 0
        else:
            # 如果 pflag 大于或等于 0.5 计算缺失的起始位置 start，将从 start（末尾） 到最后的所有道的数据设置为 0
            start = (trace * unif_random).to(torch.int16)
            ans[:, -start.item():] = 0  # 从 start 到最后的道设置为 0

        ratio = (ans == 0).sum().item() / (time * trace)
        binary_random_matrix = ans

        return binary_random_matrix, ratio

    def regular_seismic_sampler(self, time, trace, p, index, flag=False, keep=None, *arg):
        """规则周期掩码 — 地震数据插值学术 benchmark.

        生成 [保留 keep 道] [缺失 skip 道] 的循环模式，
        (keep, skip) 自动搜索使得缺失率尽可能接近目标 p。

        训练 (flag=False): 随机 phase 偏移 + 多组近似中随机选取，增加多样性。
        验证/测试 (flag=True): 固定 seed 确定性生成，保证可复现评估。

        模拟规则采集几何导致的均匀缺失 (e.g. streamer spacing,
        crossline decimation)，是地震插值文献中的标准测试模式。

        Args:
            time:  时间采样点数
            trace: 道数
            p:     目标缺失率 [0, 1]
            index: 样本索引，用于确定性种子
            flag:  False=训练随机模式, True=验证/测试确定性模式
            keep:  可选固定保留道数，None 则自动从 p 推算

        Returns:
            mask:  (time, trace), 1=保留, 0=缺失
            ratio: 实际缺失率

        Refs:
            Wang et al., "Seismic trace interpolation with deep
                learning", Geophysics, 2020.
        """
        ans = torch.ones([time, trace], dtype=self.dtype)

        seed = index
        if flag:
            torch.manual_seed(seed)

        if isinstance(p, ListConfig):
            p = list(p)
            p = random.choice(p)

        # ---- 边界情况 ----
        if p <= 0.0:
            return ans, 0.0
        if p >= 1.0:
            ans[:, :] = 0
            return ans, 1.0

        # ---- 搜索最优 (keep, skip) 逼近目标 p ----
        # 分母上限取 min(trace, 20)，避免周期过小或过大
        max_period = min(trace - 1, 20)
        candidates = []  # (keep, skip, error)

        for period in range(2, max_period + 1):
            s = max(1, min(period - 1, int(round(p * period))))
            k = period - s
            actual_p = s / period
            error = abs(actual_p - p)
            candidates.append((k, s, error))

        # 按误差排序
        candidates.sort(key=lambda x: x[2])

        if flag:
            # 验证/测试: 确定性选择（最优 top-3 中按 index 确定性取一组）
            torch.manual_seed(index)
            top_n = min(3, len(candidates))
            pick = candidates[index % top_n]
            keep, skip, _ = pick
            offset = 0  # 无随机偏移，固定相位
        else:
            # 训练: 在 top-3 近似中随机选一组 + 随机 phase 偏移
            top_n = min(3, len(candidates))
            pick = candidates[torch.randint(0, top_n, (1,)).item()]
            keep, skip, _ = pick
            period = keep + skip
            offset = torch.randint(0, period, (1,)).item()

        period = keep + skip

        # ---- 生成周期掩码 ----
        for col_start in range(offset, trace, period):
            mask_start = col_start + keep
            mask_end = min(col_start + period, trace)
            if mask_start < trace:
                ans[:, mask_start:mask_end] = 0

        ratio = (ans == 0).sum().item() / (time * trace)
        return ans, ratio



