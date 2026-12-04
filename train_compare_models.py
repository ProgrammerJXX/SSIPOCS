import os
import argparse
import json
import wandb
import swanlab
import time
from datetime import datetime
from operator import itemgetter
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from typing import Any, List, Tuple
from kornia.losses import SSIMLoss
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
import matplotlib.pyplot as plt
from collections import defaultdict
import pickle # 导入pickle用于保存结果
import hydra
from omegaconf import DictConfig, OmegaConf
import socket
swanlab.login(api_key='I4Ge4KHvI92q1Bg5DkrRl')
# 获取当前主机的主机名
hostname = socket.gethostname()

from data.SEGC3 import reconstruct, PatchMetadataManager
from dataset.dataset_SEGC3 import Dataset_SEGC3
from dataset.dataset_MAVG import Dataset_MAVG
from dataset.dataset_BP2004 import Dataset_BP2004
from dataset.dataset_F3 import Dataset_F3
from dataset.dataset_Model94 import Dataset_Model94
from dataset.dataset_F3_3D import Dataset_F3_3D
from utils.meta_optimizers import MetaSGD
from models.compare_models import HaarDWT2D, curvelet_reconstruct
from models.compare_models import curvelet_reconstruct_3D
from utils.utils import AverageMeter, load_trained_model, seed_rng, makedirs, get_project_path, load_model, count_parameters, format_parameters_as_million, format_times_as_hms, torch_dtype, get_noise
from utils.utils import signal_to_noise as snr
from utils.utils import peak_signal_to_noise as psnr
from utils.utils import structural_similarity as ssim
from utils.loss import TVLoss, DiscriminatorLoss, LossCalculator, D3UNetLoss, SPNetLoss, loss_dict
from utils.loss import LossCalculator_3D, loss_dict_3D
from utils.utils import structural_similarity_3D, signal_to_noise_3D, peak_signal_to_noise_3D
from utils.plot import train_loss_figure, val_loss_figure, train_SNR_figre, val_SNR_figre, \
    train_PSNR_figre, val_PSNR_figre, train_SSIM_figre, val_SSIM_figre, SNR_figre, PSNR_figre, SSIM_figre
from utils.plot import plot_seismic, plot_difference, plot_mask

def train(config, model, train_loader, optimizer, scheduler, loss_list, SNR_function, PSNR_function, SSIM_function, device, epoch, run):

    # model
    model = model[0]
    model.train()

    # optimizer
    optimizer = optimizer[0]

    # Initialize AverageMeters
    metrics = {
        'SSIM': AverageMeter(),
        'total_loss': AverageMeter(),
        'SNR': AverageMeter(),
        'PSNR': AverageMeter(),
    }

    # Add meters for all potential losses (standard + extra)
    # all_potential_losses = ['L1Loss', 'SSIMLoss', 'MSELoss', 'PerceptLoss','Pocsnet_loss', 'discrepancy_loss', 'constraint_loss']
    for k in loss_list:
        metrics[k] = AverageMeter()

    # loss initialization
    # Note: loss_list[0] is used for the main loss calculator based on original code logic
    if config.dataset.name == 'F3_3D':
        loss_objects = {name: loss_dict_3D[name](device) for name in loss_list}
        loss_function = LossCalculator_3D(config, loss_objects, config.loss.loss_weight, device)
    else:
        loss_objects = {name: loss_dict[name](device) for name in loss_list if name in loss_dict}
        loss_function = LossCalculator(config, loss_objects, config.loss.loss_weight, device)

    # # 用于收集所有Batch数据的列表，用于Epoch结束时计算全局指标
    # train_preds_list = []
    # train_targets_list = []

    # results
    results_dict  = {}

    min_ratio, max_ratio = 1.0, 0.0

    for step, (patch_H, patch_L, patch_name, patch_mask, patch_dict, ratio) in enumerate(train_loader):
        # print(type(patch_H), type(patch_L), type(patch_mask),len(patch_L),len(patch_L[0]),len(patch_L[1]))
        patch_H, patch_L, patch_mask = patch_H.to(device), patch_L.to(device), patch_mask.to(device)
        max = ratio.max().item()
        min = ratio.min().item()
        if max >= max_ratio:
            max_ratio = max
        if min <= min_ratio:
            min_ratio = min

        # Input generation (DIP style input)
        batch_size = patch_H.size(0)
        out = patch_L # Default init
        state = {} # Reset state for current batch
        total_loss = 0.0

        if config.model.name == 'POCS':
            # POCS logic (aDPOCSted for batch training)
            th = config.threshold - (config.threshold / config.Epoch) * epoch
            out = model(out, patch_H, mask=patch_mask, th=th)
            # Loss calculation
            total_loss, state = loss_function(state, patch_H, out, patch_mask, model)

        elif config.model.name == 'DIPOCS':
            optimizer.zero_grad()
            net_input = get_noise(batch_size, config.hyp.input_dim, config.dip_input_type, (config.dataset.resolution_h,config.dataset.resolution_w), noise_type='u', var=1./10).to(device)
            if config.dataset.reg_noise_std > 0:
                net_input = net_input + (torch.randn_like(net_input) * config.dataset.reg_noise_std)

            # Threshold schedule
            th = config.threshold - (config.threshold / config.Epoch) * epoch

            out, pocs_out = model(net_input, patch_H, mask=patch_mask, th=th)

            # Main Loss
            mse_loss_val, state = loss_function(state, patch_H, out, patch_mask, model)

            # Reg Loss
            loss_objects_reg = {name: loss_dict[name](device) for name in loss_list[1] if name in loss_dict}
            beta = np.linspace(config.loss_weight[1], 2, config.Epoch)
            current_beta = beta[epoch] if epoch > 2000 else config.loss_weight[1]
            loss_function_reg = LossCalculator(config, loss_objects_reg, [current_beta], device)

            reg_loss_val, state = loss_function_reg(state, out, pocs_out, patch_mask, model)

            total_loss = mse_loss_val + reg_loss_val
            total_loss.backward()
            optimizer.step()

        elif config.model.name == 'POCSNet':
            # POCSNet Logic
            optimizer.zero_grad()
            # Note: loss_list passed entire list for POCSNet in original code?
            # Re-init loss function for POCSNet if needed to include all losses
            loss_objects_pocs = {name: loss_dict[name](device) for name in loss_list if name in loss_dict}
            loss_function_pocs = LossCalculator(config, loss_objects_pocs, config.loss.loss_weight, device)

            out, layers_sym = model(Phi=patch_mask, b=patch_L, x0=patch_L)
            total_loss, state = loss_function_pocs(state, patch_H, [out, layers_sym], patch_mask, model)

            total_loss.backward()
            optimizer.step()

        elif config.model.name == 'POCSNet3D':
            optimizer.zero_grad()
            out, layers_sym = model(Phi=patch_mask, b=patch_L, x0=patch_L)
            total_loss, state = loss_function(state, patch_H, [out, layers_sym], patch_mask, model)
            total_loss.backward()
            optimizer.step()

        elif config.model.name == 'D3UNet_3D':
            with torch.no_grad():
                theta_gt = model.dwt(patch_H)
            optimizer.zero_grad()
            out, theta_hat = model(patch_L, patch_mask)
            total_loss, state = loss_function(state, [patch_H, theta_gt], [out, theta_hat], patch_mask, model)
            total_loss.backward()
            optimizer.step()
        elif config.model.name == 'SPNet_3D':
            optimizer.zero_grad()
            out, sym_loss = model(patch_L, patch_mask)
            total_loss, state = loss_function(state, patch_H, [out, sym_loss], patch_mask, model)
            total_loss.backward()
            optimizer.step()

        elif config.model.name == 'D3UNet':
            dwt_module = HaarDWT2D().to(device)
            with torch.no_grad():
                theta_gt = dwt_module(patch_H)
            optimizer.zero_grad()
            out, theta_hat = model(patch_L, patch_mask)
            total_loss, state = loss_function(state, [patch_H, theta_gt], [out, theta_hat], patch_mask, model)

            total_loss.backward()
            optimizer.step()
        elif config.model.name == 'SPNet':
            optimizer.zero_grad()
            out, sym_loss = model(patch_L, patch_mask)
            total_loss, state = loss_function(state, patch_H, [out, sym_loss], patch_mask, model)

            total_loss.backward()
            optimizer.step()
        else:
             # Default/DIP Generic Logic
             optimizer.zero_grad()
             if config.model.name == 'DIP':
                 out = model(net_input)
             else:
                 out = model(patch_L)

             total_loss, state = loss_function(state, patch_H, out, patch_mask, model)
             total_loss.backward()
             optimizer.step()

        # Update Metrics
        with torch.no_grad():
            if config.dataset.name == 'F3_3D':
                cur_ssim = structural_similarity_3D(patch_H, out)
                cur_snr = signal_to_noise_3D(out, patch_H)
                cur_psnr = peak_signal_to_noise_3D(out, patch_H)
            else:
                cur_ssim = SSIM_function(patch_H, out)
                cur_snr = SNR_function(patch_H, out)
                cur_psnr = PSNR_function(out, patch_H, max_val=1.0)

            metrics['SSIM'].update(cur_ssim, batch_size)
            metrics['SNR'].update(cur_snr, batch_size)
            metrics['PSNR'].update(cur_psnr, batch_size)
            metrics['total_loss'].update(total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss, batch_size)

            # Update dynamic losses from state
            for key in state:
                if key in metrics:
                    val = state[key]
                    val_float = val.item() if isinstance(val, torch.Tensor) else val
                    metrics[key].update(val_float, batch_size)

            # # 收集数据用于全局计算，转移到CPU防止显存爆炸
            # train_preds_list.append(out.detach().cpu())
            # train_targets_list.append(patch_H.detach().cpu())

    scheduler.step()
    results_dict = {k: v.avg for k, v in metrics.items() if v.count > 0}

    # # 计算全局 SNR 和 PSNR
    # global_preds = torch.cat(train_preds_list, dim=0)
    # global_targets = torch.cat(train_targets_list, dim=0)

    # # 假设 SNR_function 和 PSNR_function 可以处理 CPU Tensor
    # global_snr = SNR_function(global_targets, global_preds)
    # global_psnr = PSNR_function(global_preds, global_targets, max_val=1.0)
    # results_dict['SNR'] = global_snr
    # results_dict['PSNR'] = global_psnr

    return results_dict, min_ratio, max_ratio


def val(config, model, val_data_loader, loss_list, SNR_function, PSNR_function, SSIM_function, state, device):

    model.eval()

    # loss
    if config.dataset.name == 'F3_3D':
        loss_objects = {name: loss_dict_3D[name](device) for name in loss_list}
        loss_function = LossCalculator_3D(config, loss_objects, config.loss.loss_weight, device)
    else:
        loss_objects = {name: loss_dict[name](device) for name in loss_list if name in loss_dict}
        loss_function = LossCalculator(config, loss_objects, config.loss.loss_weight, device)

    # Metrics Meters
    metrics = {
        'total_loss': AverageMeter(),
        'SSIM': AverageMeter(),
        'SNR': AverageMeter(),
        'PSNR': AverageMeter(),
    }
    # Track individual losses
    # known_losses = ['L1Loss', 'SSIMLoss', 'MSELoss', 'PerceptLoss','Pocsnet_loss', 'discrepancy_loss', 'constraint_loss']
    for k in loss_list: metrics[k] = AverageMeter()

    # val_preds_list = []
    # val_targets_list = []

    results_dict = {}
    min_ratio, max_ratio = 1.0, 0.0

    for step, (patch_H, patch_L, patch_name, patch_mask, patch_dict, ratio) in enumerate(val_data_loader):
        patch_H, patch_L, patch_mask = patch_H.to(device), patch_L.to(device), patch_mask.to(device)

        max = ratio.max().item()
        min = ratio.min().item()
        if max >= max_ratio:
            max_ratio = max
        if min <= min_ratio:
            min_ratio = min

        batch_size = patch_H.size(0)

        with torch.no_grad():
            if config.model.name == 'POCSNet3D':
                out, layers_sym = model(Phi=patch_mask, b=patch_L, x0=patch_L)
                total_loss, state = loss_function(state, patch_H, [out, layers_sym], patch_mask, model)
            elif config.model.name == 'POCSNet':
                out, layers_sym = model(Phi=patch_mask, b=patch_L, x0=patch_L)
                total_loss, state = loss_function(state, patch_H, [out, layers_sym], patch_mask, model)
            elif config.model.name == 'D3UNet_3D':
                theta_gt = model.dwt(patch_H)
                out, theta_hat = model(patch_L, patch_mask)
                total_loss, state = loss_function(state, [patch_H, theta_gt], [out, theta_hat], patch_mask, model)
            elif config.model.name == 'SPNet_3D':
                out, sym_loss = model(patch_L, patch_mask)
                total_loss, state = loss_function(state, patch_H, [out, sym_loss], patch_mask, model)
            elif config.model.name == 'D3UNet':
                dwt_module = HaarDWT2D().to(device)
                with torch.no_grad():
                    theta_gt = dwt_module(patch_H)
                out, theta_hat = model(patch_L, patch_mask)
                total_loss, state = loss_function(state, [patch_H, theta_gt], [out, theta_hat], patch_mask, model)
            elif config.model.name == 'SPNet':
                out, sym_loss = model(patch_L, patch_mask)
                total_loss, state = loss_function(state, patch_H, [out, sym_loss], patch_mask, model)
            else:
                out = model(patch_L)
                total_loss, state = loss_function(state, patch_H, out, patch_mask, model)

            # Record losses
            metrics['total_loss'].update(total_loss.item(), batch_size)
            for k, v in state.items():
                if k in metrics:
                     metrics[k].update(v.item() if isinstance(v, torch.Tensor) else v, batch_size)

            if config.dataset.name == 'F3_3D':
                cur_ssim = structural_similarity_3D(patch_H, out)
                cur_snr = signal_to_noise_3D(out, patch_H)
                cur_psnr = peak_signal_to_noise_3D(out, patch_H)
            else:
                cur_ssim = SSIM_function(patch_H, out)
                cur_snr = SNR_function(patch_H, out)
                cur_psnr = PSNR_function(out, patch_H, max_val=1.0)

            metrics['SSIM'].update(cur_ssim, batch_size)
            metrics['SNR'].update(cur_snr, batch_size)
            metrics['PSNR'].update(cur_psnr, batch_size)
            # Record SSIM (average)

            # # Collect for global metrics
            # val_preds_list.append(out.detach().cpu())
            # val_targets_list.append(patch_H.detach().cpu())


    # # Calculate Global Metrics
    # global_preds = torch.cat(val_preds_list, dim=0)
    # global_targets = torch.cat(val_targets_list, dim=0)

    # global_snr = SNR_function(global_targets, global_preds)
    # global_psnr = PSNR_function(global_preds, global_targets, max_val=1.0)

    results_dict = {k: v.avg for k, v in metrics.items() if v.count > 0}
    # results_dict['SNR'] = global_snr
    # results_dict['PSNR'] = global_psnr

    return results_dict, min_ratio, max_ratio

def test(config, model, test_data_loader, loss_list, SNR_function, PSNR_function, SSIM_function, state, device):
    model.eval()

    # Initialize AverageMeters
    metrics = {
        'SSIM': AverageMeter(),
        'total_loss': AverageMeter(),
    }

    # Add meters for all potential losses (standard + extra)
    # all_potential_losses = ['L1Loss', 'SSIMLoss', 'MSELoss', 'PerceptLoss','Pocsnet_loss', 'discrepancy_loss', 'constraint_loss']
    for k in loss_list:
        metrics[k] = AverageMeter()

    # loss
    if config.dataset.name == 'F3_3D':
        loss_objects = {name: loss_dict_3D[name](device) for name in loss_list}
        loss_function = LossCalculator_3D(config, loss_objects, config.loss.test_loss_weight, device)
        signal_sum_3D, error_sum_3D, valid_count_3D = 0.0, 0.0, 0
    else:
        loss_objects = {name: loss_dict[name](device) for name in loss_list if name in loss_dict}
        loss_function = LossCalculator(config, loss_objects, config.loss.test_loss_weight, device)

    min_ratio, max_ratio = 1.0, 0.0

    # 用于收集所有切片的字典 {patch_name: output_tensor_cpu}
    results_dict = {}

    # 临时列表用于计算全局指标
    all_patch_Hs = []
    all_test_outputs = []

    pbar = tqdm(total=len(test_data_loader), ncols=200)
    for step, (patch_H, patch_L, patch_name, patch_mask, patch_dict, ratio) in enumerate(test_data_loader):
        # print(type(patch_H), type(patch_L), type(patch_name), type(patch_mask))
        if isinstance(patch_L, list):
                patch_L = patch_L[0] # 取出mask后的数据
        patch_H, patch_L, patch_mask = patch_H.to(device), patch_L.to(device), patch_mask.to(device)

        num = step + 1
        max_val = ratio.max().item()
        min_val = ratio.min().item()
        if max_val >= max_ratio:
            max_ratio = max_val
        if min_val <= min_ratio:
            min_ratio = min_val

        batch_size = patch_H.size(0)

        with torch.no_grad():
            if config.model.name == 'POCSNet3D':
                valid_mask = patch_dict['valid_mask'].to(device)[:, None, None].expand_as(patch_H)
                out, layers_sym = model(Phi=patch_mask, b=patch_L, x0=patch_L)
                total_loss, state = loss_function({}, patch_H, [out, layers_sym], patch_mask,
                                                  model, test=True, valid_mask=valid_mask)
            elif config.model.name in ['D3UNet_3D', 'SPNet_3D']:
                valid_mask = patch_dict['valid_mask'].to(device)[:, None, None].expand_as(patch_H)
                out, auxiliary = model(patch_L, patch_mask)
                total_loss, state = loss_function({}, patch_H, [out, auxiliary], patch_mask,
                                                  model, test=True, valid_mask=valid_mask)
            elif config.model.name == 'Curvelet_3D':
                valid_mask = patch_dict['valid_mask'].to(device)[:, None, None].expand_as(patch_H)
                out = curvelet_reconstruct_3D(patch_L, patch_mask, method=config.model.method, decay=config.model.decay, nbscales=config.model.nbscales, nbangles_coarse=config.model.nbangles_coarse, niter=config.model.niter, eps=config.model.eps, thresh_max=config.model.thresh_max, thresh_min=config.model.thresh_min)
                total_loss, state = loss_function({}, patch_H, out, patch_mask,
                                                  model, test=True, valid_mask=valid_mask)
            elif config.model.name == 'POCSNet':
                out, layers_sym = model(Phi=patch_mask, b=patch_L, x0=patch_L)
                total_loss, state = loss_function(state, patch_H, out, patch_mask, model, test=True)
            elif config.model.name == 'D3UNet':
                dwt_module = HaarDWT2D().to(device)
                with torch.no_grad():
                    theta_gt = dwt_module(patch_H)
                out, theta_hat = model(patch_L, patch_mask)
                total_loss, state = loss_function(state, [patch_H, theta_gt], [out, theta_hat], patch_mask, model, test=True)
            elif config.model.name == 'SPNet':
                out, sym_loss = model(patch_L, patch_mask)
                total_loss, state = loss_function(state, patch_H, [out, sym_loss], patch_mask, model, test=True)
            elif config.model.name == 'Curvelet':
                out = curvelet_reconstruct(patch_L, patch_mask, method=config.model.method, decay=config.model.decay, nbscales=config.model.nbscales, nbangles_coarse=config.model.nbangles_coarse, niter=config.model.niter, eps=config.model.eps, thresh_max=config.model.thresh_max, thresh_min=config.model.thresh_min)
                total_loss, state = loss_function(state, patch_H, out, patch_mask, model, test=True)
            else:
                out = model(patch_L)
                total_loss, state = loss_function(state, patch_H, out, patch_mask, model, test=True)

            # 计算插补数据 (Imputed Data)
            # Imputed = Mask * GT + (1 - Mask) * Output
            imputed_data = patch_mask * patch_H + (1 - patch_mask) * out

            # 转换为 Numpy，从 GPU 移到 CPU
            patch_H_np = patch_H.cpu().detach().numpy()
            patch_L_np = patch_L.cpu().detach().numpy()
            patch_mask_np = patch_mask.cpu().detach().numpy()
            out_np = out.cpu().detach().numpy()
            imputed_np = imputed_data.cpu().detach().numpy()

            # [中文标注] 新增：将详细结果存入 results_dict，Key 为 patch_name
            # 根据要求：根据patch_name按照对应关系加入patch_H, patch_L, patch_mask, test_output, imputed_data
            for b in range(batch_size):
                name = patch_name[b]
                if config.dataset.name == 'F3_3D':
                    # 网络 [C,T,I,X] 转回重建器 [I,T,X]；原始目标已在数据 PKL 内。
                    results_dict[name] = {
                        # 'test_output': out_np[b, 0].transpose(1, 0, 2).copy(),
                        'imputed_data': imputed_np[b, 0].transpose(1, 0, 2).copy(),
                    }
                    continue
                results_dict[name] = {
                    'patch_H': patch_H_np[b],        # 原始高质图
                    'patch_L': patch_L_np[b],        # 输入低质图
                    'patch_mask': patch_mask_np[b],  # 采样Mask
                    # 'test_output': out_np[b],        # 模型直接输出
                    'imputed_data': imputed_np[b]    # 最终重建结果 (保留观测值)
                }

            # Record losses
            metrics['total_loss'].update(total_loss.item(), batch_size)
            for k, v in state.items():
                if k in metrics:
                     metrics[k].update(v.item() if isinstance(v, torch.Tensor) else v, batch_size)

            # Record SSIM (average)
            if config.dataset.name == 'F3_3D':
                metrics['SSIM'].update(structural_similarity_3D(patch_H, out, valid_mask=valid_mask), batch_size)
                # 累计有效体素的全局指标，避免再拼接一份完整三维测试集。
                target_valid, output_valid = patch_H[valid_mask].double(), out[valid_mask].double()
                signal_sum_3D += target_valid.square().sum().item()
                error_sum_3D += (target_valid - output_valid).square().sum().item()
                valid_count_3D += target_valid.numel()
            else:
                metrics['SSIM'].update(SSIM_function(patch_H, out), batch_size)

                # 记录全局指标所需数据
                all_patch_Hs.append(patch_H_np)
                all_test_outputs.append(out_np)

        pbar.set_description(' '.join(['Step: [{0}/{1}]  '.format(step, len(test_data_loader))] ))
        pbar.update(1)
    pbar.close()

    if config.dataset.name == 'F3_3D':
        if valid_count_3D == 0:
            raise ValueError('三维测试没有可评分的有效体素')
        results_dict.update({k: v.avg for k, v in metrics.items() if v.count > 0})
        results_dict['SNR'] = 10 * np.log10(signal_sum_3D / (error_sum_3D + 1e-9))
        results_dict['PSNR'] = (float('inf') if error_sum_3D == 0
                                else 10 * np.log10(valid_count_3D / error_sum_3D))
        return results_dict, min_ratio, max_ratio

    # 计算全局 SNR 和 PSNR
    final_patch_Hs = np.concatenate(all_patch_Hs, axis=0)
    final_test_outputs = np.concatenate(all_test_outputs, axis=0)

    global_snr = SNR_function(final_test_outputs, final_patch_Hs)
    global_psnr = PSNR_function(final_test_outputs, final_patch_Hs, max_val=1.0)

    results_dict.update({k: v.avg for k, v in metrics.items() if v.count > 0})
    results_dict['SNR'] = global_snr
    results_dict['PSNR'] = global_psnr
    return results_dict, min_ratio, max_ratio

@hydra.main(config_path="../DPOCS/config", config_name="train", version_base="1.1")
def main(config: DictConfig): # 将 config 参数改为 cfg: DictConfig
    if config.dataset.name == 'F3_3D':
        if config.model.name not in ['POCSNet3D', 'D3UNet_3D', 'SPNet_3D', 'Curvelet_3D']:
            raise ValueError('此比较入口支持 POCSNet3D、D3UNet_3D、SPNet_3D、Curvelet_3D；ADPOCStiveDP3D 使用 train_DP_BLO.py')
        for names, weights in ((config.loss.loss_list, config.loss.loss_weight),
                               (config.loss.test_loss_list, config.loss.test_loss_weight)):
            if len(names) != len(weights) or any(name not in loss_dict_3D for name in names):
                raise ValueError('三维损失必须已注册，且名称与权重一一对应')
    if config.model.name == 'Curvelet_3D':
        if config.hyp.mode != 'test':
            raise ValueError('Curvelet_3D 无需训练，请设置 hyp.mode=test')
        from models.compare_models import FDCT3D
        if FDCT3D is None:
            raise ImportError('Curvelet_3D 需要服务器环境中的 curvelops.FDCT3D')
    # Base setting
    seed_rng(config.hyp.seed)
    print("\nconfig:", OmegaConf.to_yaml(config)) # 使用 OmegaConf.to_yaml() 打印配置，更符合 Hydra 风格
    print("Exp PID = {}".format(os.getpid()))
    device = torch.device('cuda:' + str(config.hyp.gpu) if torch.cuda.is_available() else 'cpu')
    time_now = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    config.save = os.path.join(config.save, time_now)
    if config.hyp.online_vis == 'wandb':
        run = wandb.init(
                        project="DPOCS",
                        name='{}'.format('{}_{}'.format(config.save.split('/')[-2], config.save.split('/')[-1])),
                        config=OmegaConf.to_container(config, resolve=True),
                        settings=wandb.Settings(init_timeout=300))
    elif config.hyp.online_vis == 'swanlab':
        run = swanlab.init(
                        project="DPOCS",
                        experiment_name='{}'.format('{}_{}'.format(config.save.split('/')[-2], config.save.split('/')[-1])),
                        config=OmegaConf.to_container(config, resolve=True),)
    else:
        run = None

    # Path
    root_path = get_project_path()
    if hostname == "ubuntu":
        root_path = root_path.replace('cxg_jbs/code/DPOCS', '14.6T/jbs_data')
        config.dataset.data_dir = os.path.join(root_path, config.dataset.data_dir)
        config.save = os.path.join(root_path, config.save)
        config.pt_path = os.path.join(root_path, config.pt_path)
        root_path = os.path.join(root_path, 'Hint_seismic/data')
    elif hostname == "xjtu-Sun-04":
        print("root_path:", root_path)
        root_path = root_path.replace('code/DPOCS', 'data')
        config.dataset.data_dir = os.path.join(root_path, config.dataset.data_dir)
        config.save = os.path.join(root_path, config.save)
        config.pt_path = os.path.join(root_path, config.pt_path)
    elif hostname == "xjtu-Sun-08":
        root_path = root_path.replace('demo', 'data')
        config.dataset.data_dir = os.path.join(root_path, config.dataset.data_dir)
        config.save = os.path.join(root_path, config.save)
        config.pt_path = os.path.join(root_path, config.pt_path)
    elif hostname == "xjtu-SYJ-03":
        root_path = root_path.replace('code/DPOCS', 'data')
        config.dataset.data_dir = os.path.join(root_path, config.dataset.data_dir)
        config.save = os.path.join(root_path, config.save)
        config.pt_path = os.path.join(root_path, config.pt_path)
    elif hostname == "PC-20201112YXPH":
        root_path = 'H:/seismic data/Hint_seismic/data'
        config.dataset.data_dir = os.path.join('H:/seismic data', config.dataset.data_dir)
        config.save = os.path.join('G:', config.save)
        config.pt_path = os.path.join('G:/DPOCS/results',  config.pt_path)
        print("config.pt_path:", config.pt_path)
    else:
        print("hostname:", hostname, "Unkown")
    print("data_path ", os.path.join(root_path, f'{config.dataset.name}'))
    print("\nconfig:", OmegaConf.to_yaml(config)) # 使用 OmegaConf.to_yaml() 打印配置，更符合 Hydra 风格

    # data
    if config.dataset.name == 'SEGC3':
        train_dataset = Dataset_SEGC3(config, os.path.join(config.dataset.data_dir, config.dataset.train_data_dir), config.dataset.sampler, config.hyp.mode)
        val_dataset = Dataset_SEGC3(config, os.path.join(config.dataset.data_dir, config.dataset.val_data_dir), config.dataset.sampler, 'val')
        test_dataset = Dataset_SEGC3(config, os.path.join(config.dataset.data_dir, config.dataset.test_data_dir), config.dataset.sampler, 'test')
    elif config.dataset.name == 'MAVG':
        train_dataset = Dataset_MAVG(config, os.path.join(config.dataset.data_dir, config.dataset.train_data_dir), config.dataset.sampler, config.hyp.mode)
        val_dataset = Dataset_MAVG(config, os.path.join(config.dataset.data_dir, config.dataset.val_data_dir), config.dataset.sampler, 'val')
        test_dataset = Dataset_MAVG(config, os.path.join(config.dataset.data_dir, config.dataset.test_data_dir), config.dataset.sampler, 'test')
    elif config.dataset.name == 'F3':
        train_dataset = Dataset_F3(config, os.path.join(config.dataset.data_dir, config.dataset.train_data_dir), config.dataset.sampler, config.hyp.mode)
        val_dataset = Dataset_F3(config, os.path.join(config.dataset.data_dir, config.dataset.val_data_dir), config.dataset.sampler, 'val')
        test_dataset = Dataset_F3(config, os.path.join(config.dataset.data_dir, config.dataset.test_data_dir), config.dataset.sampler, 'test')
    elif config.dataset.name == 'F3_3D':
        train_dataset = Dataset_F3_3D(config, os.path.join(config.dataset.data_dir, config.dataset.train_data_dir), config.dataset.sampler, 'train') if config.hyp.mode != 'test' else None
        val_dataset = Dataset_F3_3D(config, os.path.join(config.dataset.data_dir, config.dataset.val_data_dir), config.dataset.sampler, 'val') if config.hyp.mode != 'test' else None
        test_dataset = Dataset_F3_3D(config, os.path.join(config.dataset.data_dir, config.dataset.test_data_dir), config.dataset.sampler, 'test')
    elif config.dataset.name == 'BP2004':
        train_dataset = Dataset_BP2004(config, os.path.join(config.dataset.data_dir, config.dataset.train_data_dir), config.dataset.sampler, config.hyp.mode)
        val_dataset = Dataset_BP2004(config, os.path.join(config.dataset.data_dir, config.dataset.val_data_dir), config.dataset.sampler, 'val')
        test_dataset = Dataset_BP2004(config, os.path.join(config.dataset.data_dir, config.dataset.test_data_dir), config.dataset.sampler, 'test')
    elif config.dataset.name == 'Model94':
        train_dataset = Dataset_Model94(config, os.path.join(config.dataset.data_dir, config.dataset.train_data_dir), config.dataset.sampler, config.hyp.mode)
        val_dataset = Dataset_Model94(config, os.path.join(config.dataset.data_dir, config.dataset.val_data_dir), config.dataset.sampler, 'val')
        test_dataset = Dataset_Model94(config, os.path.join(config.dataset.data_dir, config.dataset.test_data_dir), config.dataset.sampler, 'test')

    train_data_loader = DataLoader(train_dataset, config.hyp.batch_train, shuffle=True, drop_last=True, pin_memory=True, num_workers=config.hyp.num_workers) if train_dataset is not None else None
    val_data_loader = DataLoader(val_dataset, config.hyp.batch_val, shuffle=False, drop_last=False, num_workers=config.hyp.num_workers) if val_dataset is not None else None
    test_data_loader = DataLoader(test_dataset, config.hyp.batch_test, shuffle=False, drop_last=False, num_workers=config.hyp.num_workers)

    # Model initialization (Moved outside loop)
    model = load_model(config, device=device)
    print("\nmodel", model)
    model_parameters = list(model.parameters())
    model_params_count = count_parameters(model)
    print("params_count", format_parameters_as_million(model_params_count))
    state = {}

    # Optimizers & scheduler (Moved outside loop)
    if config.hyp.optimizer == 'ADAM':
        optimizer = optim.Adam(model_parameters, lr=config.hyp.lr, weight_decay=config.hyp.wd)
    elif config.hyp.optimizer == 'SGD':
        optimizer = optim.SGD(model_parameters, lr=config.hyp.lr, weight_decay=config.hyp.wd)
    else:
        optimizer = optim.Adam(model_parameters, lr=config.hyp.lr, weight_decay=config.hyp.wd)

    if config.hyp.scheduler == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config.hyp.step_size, gamma=config.hyp.gamma, last_epoch=-1)
    elif config.hyp.scheduler == 'CosineAnnealingLR':
        scheduler =  optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.hyp.Epoch)

    # Pack for function call
    model_pkg = [model]
    optimizer_pkg = [optimizer]

    # TRAIN
    start_time_all = time.time()

    # 初始化最佳SNR
    best_val_snr = -float('inf')
    best_model_path = ''

    if config.hyp.mode != 'test':
        pbar = tqdm(total=config.hyp.Epoch, ncols=200)
        for epoch in range(config.hyp.Epoch):
            start_time_epoch = time.time()

            # Train one epoch
            results_dict_train, min_ratio, max_ratio = train(config, model_pkg, train_data_loader, optimizer_pkg, scheduler, config.loss.loss_list, snr, psnr, ssim, device, epoch, run)

            # Log to wandb/swanlab
            if run is not None:
                # Create log dict with prefix
                log_dict = {f"train_{k}": f"{v:.7f}" for k, v in results_dict_train.items()}
                run.log(log_dict)

            # Validation Step
            # print(f"Running Validation for Epoch {epoch}...")
            results_dict_val, min_ratio, max_ratio = val(config, model, val_data_loader, config.loss.loss_list, snr, psnr, ssim, state, device)

            current_val_snr = results_dict_val['SNR']
            if torch.cuda.is_available() and epoch ==0:
                allocated_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)  # 实际使用的显存
                reserved_mb = torch.cuda.memory_reserved(device) / (1024 * 1024)     # PyTorch缓存的显存(分配给进程但未被tensor占用的那部分)
                # 你可以根据需要取消注释下面的print直接打印，或者选择把它拼接到下方的 pbar.set_description 里面
                print(f"\n[当前 Epoch {epoch+1} 运行显存] 实际占用 (Allocated): {allocated_mb:.2f} MB | 总保留 (Reserved): {reserved_mb:.2f} MB")
            # Log to wandb/swanlab
            if run is not None:
                # Create log dict with prefix
                log_dict = {f"val_{k}": f"{v:.7f}" for k, v in results_dict_val.items()}
                run.log(log_dict)
                if epoch ==0:
                    run.log({'Allocated(MB)': f'{allocated_mb:.2f}', 'Reserved(MB)': f'{reserved_mb:.2f}'})
            pbar.update(1)
            pbar.set_description(f"Epoch {epoch+1} | Loss: {results_dict_train['total_loss']:.4f} | train_SNR: {results_dict_train['SNR']:.4f} | train_PSNR: {results_dict_train['PSNR']:.4f} | train_SSIM: {results_dict_train['SSIM']:.4f} | val_SNR: {results_dict_val['SNR']:.4f} | val_SSIM: {results_dict_val['SSIM']:.4f}| val_PSNR: {results_dict_val['PSNR']:.4f} ")
            # print(f"Validation SNR: {current_val_snr:.4f} (Best: {best_val_snr:.4f})")

            # Save Best Model
            if current_val_snr > best_val_snr:
                best_val_snr = current_val_snr
                save_dir = config.save
                if not os.path.exists(save_dir):
                    makedirs(save_dir)
                best_model_path = os.path.join(save_dir, "best_model.pth")
                torch.save(model.state_dict(), best_model_path)
                # print(f"Saved new best model to {best_model_path}")

            end_time_epoch = time.time()
            h, m, s = format_times_as_hms(end_time_epoch - start_time_epoch)
        # print(f"\nEpoch {epoch} finished in {h}h {m}m {s:.2f}s")
        pbar.close()
        print(f"Saved new best model to {best_model_path}")
        print("Training Finished!")
    else:
        best_model_path = os.path.join(config.pt_path, "best_model.pth")

    # Run Testing and Save Reconstruction Data
    print("Running Final Test...")
    if config.dataset.name == 'F3_3D':
        # 三维检查点加载失败必须报错，不能用随机初始化模型继续测试。
        trained_model = model if config.model.name == 'Curvelet_3D' else load_trained_model(best_model_path, model, device)
    else:
        try:
            if config.model.name == 'Curvelet':
                trained_model = model
            else:
                trained_model = load_trained_model(best_model_path, model, device)
        except Exception as e:
            print(e)
            trained_model = model
    results_dict_test, min_ratio, max_ratio  = test(
        config, trained_model, test_data_loader, config.loss.test_loss_list, snr, psnr, ssim, state, device
    )

    # Log to wandb/swanlab
    if run is not None:
        # Create log dict with prefix
        log_dict = {f"test_{k}": f"{v:.7f}" for k, v in results_dict_test.items() if k in ['SNR', 'PSNR', 'SSIM', 'L1Loss', 'SSIMLoss', 'MSELoss']}
        run.log(log_dict)
        print({f"test_{k}": f"{v:.7f}" for k, v in results_dict_test.items() if k in ['SNR', 'PSNR', 'SSIM', 'L1Loss', 'SSIMLoss', 'MSELoss']})
    else:
        print({f"test_{k}": f"{v:.7f}" for k, v in results_dict_test.items() if k in ['SNR', 'PSNR', 'SSIM', 'L1Loss', 'SSIMLoss', 'MSELoss']})

    # save_path = config.pt_path
    save_path = os.path.join(config.pt_path, 'test_'+time_now)
    if config.dataset.name == 'F3_3D':
        save_path = os.path.join(config.save if config.model.name == 'Curvelet_3D' else os.path.dirname(best_model_path), 'test_'+time_now)
    print("test_save_path:", save_path)
    if config.save_test_plot:
        # 保存结果到pkl文件，用于后续重建
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 生成文件名，包含模型和时间戳
        pkl_filename = f"{config.dataset.name}_test_results_{config.model.name}.pkl"
        pkl_full_path = os.path.join(save_path, pkl_filename)
        print(f"Saving test results dictionary to {pkl_full_path}...")
        with open(pkl_full_path, 'wb') as f:
            pickle.dump(results_dict_test, f)
        print("Results saved.")

        path_image = os.path.join(save_path, "image/")
        path_difference = os.path.join(save_path, "difference/")
        makedirs(path_image)
        makedirs(path_difference)
        metadata_path = os.path.join(config.dataset.data_dir, config.dataset.test_data_dir)

        data_path = os.path.join(root_path, f'{config.dataset.name}')
        print("data_path:", data_path)
        # 三维 reconstruct 自己读取 metadata，不再额外加载一份。
        if config.dataset.name != 'F3_3D':
            metadata_manager = PatchMetadataManager()
            metadata_manager.load_metadata(metadata_path)
        if config.dataset.name == 'MAVG':
            from data.MAVO import reconstruct
            reconstruct(data_path, metadata_manager, results_dict_test, patch_sizetime=256, patch_sizetrace=112, reconstruct_strategy=config.hyp.reconstruct_strategy, do_reconstruct_denorm=True, save_path=save_path)
        elif config.dataset.name == 'SEGC3':
            from data.SEGC3 import reconstruct
            reconstruct(data_path, metadata_manager, results_dict_test, patch_sizetime=128, patch_sizetrace=128, reconstruct_strategy=config.hyp.reconstruct_strategy, do_reconstruct_denorm=True, shot_n=config.hyp.shot_n, xline_idx=config.hyp.xline_idx, yline_idx=config.hyp.yline_idx, save_path=save_path)
        elif config.dataset.name == 'Model94':
            from data.MODEL94 import reconstruct
            reconstruct(data_path, metadata_manager, results_dict_test, patch_sizetime=128, patch_sizetrace=128, reconstruct_strategy=config.hyp.reconstruct_strategy, do_reconstruct_denorm=True, Cutting_time = [0, 1000], save_path=save_path)
        elif config.dataset.name == 'F3':
            from data.F3_Netherlands import reconstruct
            reconstruct(data_path, metadata_manager, results_dict_test, patch_sizetime=128, patch_sizetrace=128, reconstruct_strategy=config.hyp.reconstruct_strategy, do_reconstruct_denorm=True, save_path=save_path)
        elif config.dataset.name == 'F3_3D':
            from data.F3_Netherlands_3D import reconstruct

            # 1. 当前 Miss 的生成方式对应未额外加噪的测试。
            if any(float(level) != 0
                   for level in config.dataset.noise_level_img):
                raise ValueError(
                    '当前三维 Miss 绘图仅支持 noise_level_img=[0]；'
                    '带噪输入需要另行保存和融合 patch_L'
                )

            # 2. 使用测试时实际生成的掩码，不重新设置种子生成。
            full_mask = (
                test_dataset.full_mask.detach().cpu().numpy()
            )

            # 3. 模型 patch 大小仍从原配置读取。
            #    128³ 只用于融合后的展示裁剪。
            reconstruct(
                config.dataset.source_dir,
                metadata_path,
                results_dict_test,
                patch_sizeinline=config.dataset.resolution_i,
                patch_sizetime=config.dataset.resolution_t,
                patch_sizetrace=config.dataset.resolution_x,
                reconstruct_strategy=config.hyp.reconstruct_strategy,
                do_reconstruct_denorm=True,
                save_path=save_path,
                save_common=False,
                save_cubes_3D=True,
                display_size=(128, 128, 128),
                display_stride=(128, 128, 128),
                full_mask=full_mask,
            )
        # 删除临时pkl文件
        if os.path.exists(pkl_full_path) and config.model.name != 'Curvelet':
            os.remove(pkl_full_path)
            print(f"Deleted temporary pkl file: {pkl_full_path}")
    # Finish the run and upload any remaining data.
    if run is not None:
        run.finish()
if __name__ == '__main__':
    main()


