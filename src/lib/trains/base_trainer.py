from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import time
import torch
from progress.bar import Bar
from models.data_parallel import DataParallel
from models.decode import grasp_pose_decode,_center_branch_decode_ori,_topk,_transpose_and_gather_feat,_gather_feat
from utils.utils import AverageMeter
import pdb
from numpy import array
from scipy.spatial.transform import Rotation as R
import cv2
import sys
import math
import yaml
sys.path.append('../EPro-PnP-6DoF_v2/lib/ops/pnp')
from levenberg_marquardt import LMSolver, RSLMSolver
from epropnp import EProPnP6DoF
from camera import PerspectiveCamera
from cost_fun import AdaptiveHuberPnPCost
import matplotlib.pyplot as plt
import numpy as np
#from cost_fun import AdaptiveHuberPnPCost
#from camera import PerspectiveCamera
sys.path.append('../EPro-PnP-6DoF_v2/lib')
print(sys.path)
from config import config
from ops.rotation_conversions import matrix_to_quaternion
from models.monte_carlo_pose_loss import MonteCarloPoseLoss
from functools import partial
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap


def evaluate_pnp(x3d, x2d, w2d, pose, camera, cost_fun,
                 out_jacobian=False, out_residual=False, out_cost=False, **kwargs):
    x2d_proj, jac_cam = camera.project(
        x3d, pose, out_jac=(
            out_jacobian.view(x2d.shape[:-1] + (2, out_jacobian.size(-1))
                              ) if isinstance(out_jacobian, torch.Tensor)
            else out_jacobian), **kwargs)

    residual, cost, jacobian = cost_fun.compute(
        x2d_proj, x2d, w2d, jac_cam=jac_cam,
        out_residual=out_residual,
        out_cost=out_cost,
        out_jacobian=out_jacobian)

    return residual, cost, jacobian


class ProbabilisticPnPLoss(torch.nn.Module):
  def __init__(self, opt):
    super(ProbabilisticPnPLoss, self).__init__()
    self.opt = opt
    self.epropnp = EProPnP6DoF(
      mc_samples=opt.pnp_mc_samples,
      num_iter=opt.pnp_num_iter,
      solver=LMSolver(
        dof=6,
        num_iter=5,
        init_solver=RSLMSolver(
          dof=6,
          num_points=4,
          num_proposals=4,
          num_iter=3)))
    self.monte_carlo_pose_loss = MonteCarloPoseLoss(init_norm_factor=1.0, momentum=0.01)

  def forward(self, output, batch):
    if 'pnp_pose' not in batch or 'pnp_camera' not in batch:
      return output['hm'].new_zeros(())

    x3d, x2d, w2d, pose_gt, camera, norm_factor = self._build_inputs(output, batch)
    if x2d.size(0) == 0:
      return output['hm'].sum() * 0.0

    cost_fun = AdaptiveHuberPnPCost(relative_delta=0.1)
    cost_fun.set_param(x2d, w2d)
    _, _, _, _, pose_sample_logweights, cost_target = self.epropnp.monte_carlo_forward(
      x3d, x2d, w2d, camera, cost_fun,
      pose_init=pose_gt,
      force_init_solve=True)
    return self.monte_carlo_pose_loss(
      pose_sample_logweights, cost_target, norm_factor)

  def _build_inputs(self, output, batch):
    device = output['hm'].device
    dtype = output['hm'].dtype
    batch_size, ori_num, height, width = output['hm'].shape
    num_kpts = output['kpts_center_offset'].shape[1] // (2 * ori_num)

    ind = batch['ind'].to(device=device).long().clamp(min=0, max=height * width - 1)
    ori = batch['ori_clses'].to(device=device).long().clamp(min=0, max=ori_num - 1)
    pnp_pose = batch['pnp_pose'].to(device=device)
    pnp_width = batch['pnp_width'].to(device=device)
    pnp_camera = batch['pnp_camera'].to(device=device)
    max_grasps = ind.size(1)

    kpts = _transpose_and_gather_feat(output['kpts_center_offset'], ind)
    kpts = kpts.view(batch_size * max_grasps, ori_num, num_kpts * 2)
    kpts = _gather_feat(kpts, ori.view(batch_size * max_grasps, 1)).view(
      batch_size, max_grasps, num_kpts, 2)

    center_x = (ind % width).to(dtype=dtype)
    center_y = (ind // width).to(dtype=dtype)
    centers = torch.stack([center_x, center_y], dim=-1).unsqueeze(2)
    x2d = centers + kpts

    valid = batch['reg_mask'].to(device=device).bool()
    if 'pnp_pose_mask' in batch:
      valid = valid & batch['pnp_pose_mask'].to(device=device).bool()
    valid = valid & torch.isfinite(pnp_pose).flatten(2).all(dim=-1)

    valid_indices = valid.nonzero(as_tuple=False)
    if valid_indices.size(0) > self.opt.pnp_max_grasps:
      if self.training:
        selected = torch.randperm(valid_indices.size(0), device=device)[:self.opt.pnp_max_grasps]
      else:
        selected = torch.arange(self.opt.pnp_max_grasps, device=device)
      keep = valid_indices[selected]
      valid = torch.zeros_like(valid)
      valid[keep[:, 0], keep[:, 1]] = True

    if valid.sum() == 0:
      empty_x2d = x2d.new_empty((0, num_kpts, 2))
      empty_x3d = x2d.new_empty((0, num_kpts, 3))
      empty_w2d = x2d.new_empty((0, num_kpts, 2))
      empty_pose = x2d.new_empty((0, 7))
      empty_cam = x2d.new_empty((0, 3, 3))
      empty_bounds = x2d.new_empty((0, 2))
      camera = PerspectiveCamera(cam_mats=empty_cam, z_min=0.01, lb=empty_bounds, ub=empty_bounds)
      return empty_x3d, empty_x2d, empty_w2d, empty_pose, camera, x2d.new_tensor(1.0)

    all_x2d = x2d
    x2d = x2d[valid].to(dtype=dtype)
    widths = pnp_width[valid].to(dtype=dtype).clamp_min(1e-4)
    x3d = self._make_grasp_kpts_3d(widths)
    w2d = self._sample_w2d(output, all_x2d, valid, height, width)

    poses = pnp_pose[valid].to(dtype=dtype)
    pose_gt = torch.cat(
      [poses[:, :3, 3], matrix_to_quaternion(poses[:, :3, :3])],
      dim=-1)

    cam_mats = pnp_camera.to(dtype=dtype)
    cam_mats = cam_mats[:, None, :, :].expand(batch_size, max_grasps, 3, 3)[valid]
    border = 30.0
    lb = x2d.new_tensor([-border, -border]).expand(x2d.size(0), 2)
    ub = x2d.new_tensor([width - 1 + border, height - 1 + border]).expand(x2d.size(0), 2)
    camera = PerspectiveCamera(cam_mats=cam_mats, z_min=0.01, lb=lb, ub=ub)
    norm_factor = widths.detach().mean().clamp_min(1e-4)
    return x3d, x2d, w2d, pose_gt, camera, norm_factor

  def _sample_w2d(self, output, all_x2d, valid, height, width):
    if 'w2d' not in output:
      num_valid = int(valid.sum().item())
      return all_x2d.new_ones((num_valid, all_x2d.size(2), 2))

    w2d_map = output['w2d']
    if w2d_map.shape[-2:] != (height, width):
      w2d_map = F.interpolate(
        w2d_map, size=(height, width), mode='bilinear', align_corners=True)

    grid_x = all_x2d[..., 0] / max(width - 1, 1) * 2.0 - 1.0
    grid_y = all_x2d[..., 1] / max(height - 1, 1) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).view(all_x2d.size(0), -1, 1, 2)
    weights = F.grid_sample(
      w2d_map, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    weights = weights.squeeze(-1).permute(0, 2, 1).contiguous()
    weights = weights.view(all_x2d.size(0), all_x2d.size(1), all_x2d.size(2), 2)
    weights = weights[valid]
    return weights.softmax(dim=1) * weights.size(1)

  def _make_grasp_kpts_3d(self, widths):
    half_w = widths * 0.5
    zeros = torch.zeros_like(widths)
    if self.opt.kpt_type == 'box':
      points = torch.stack([
        torch.stack([zeros, zeros, half_w], dim=-1),
        torch.stack([zeros, zeros, -half_w], dim=-1),
        torch.stack([-widths, zeros, half_w], dim=-1),
        torch.stack([-widths, zeros, -half_w], dim=-1),
      ], dim=1)
    elif self.opt.kpt_type == 'hedron':
      diag = widths * (math.sqrt(2.0) * 0.5)
      points = torch.stack([
        torch.stack([zeros, zeros, half_w], dim=-1),
        torch.stack([zeros, zeros, -half_w], dim=-1),
        torch.stack([-diag, -half_w, zeros], dim=-1),
        torch.stack([-diag, half_w, zeros], dim=-1),
      ], dim=1)
    elif self.opt.kpt_type == 'tail':
      tail_mid = widths * (math.sqrt(3.0) * 0.5)
      tail = widths * (math.sqrt(2.0) * 0.5 + 1.0)
      points = torch.stack([
        torch.stack([zeros, zeros, half_w], dim=-1),
        torch.stack([zeros, zeros, -half_w], dim=-1),
        torch.stack([-tail_mid, zeros, zeros], dim=-1),
        torch.stack([-tail, zeros, zeros], dim=-1),
      ], dim=1)
    else:
      raise NotImplementedError('Unsupported grasp keypoint type: {}'.format(self.opt.kpt_type))
    return points


class ModelWithLoss(torch.nn.Module):
  def __init__(self, model, loss):
    super(ModelWithLoss, self).__init__()
    self.model = model
    self.loss = loss
  
  def forward(self, batch):
    outputs = self.model(batch['input'])
    loss, loss_stats = self.loss(outputs, batch)

    return outputs[-1], loss, loss_stats

 
class BaseTrainer(object):
  def __init__(
    self, opt, model, optimizer=None):
    self.opt = opt
    self.optimizer = optimizer
    self.loss_stats, self.loss = self._get_losses(opt)
    self.model_with_loss = ModelWithLoss(model, self.loss)
    self.pnp_loss = ProbabilisticPnPLoss(opt)

  def set_device(self, gpus, chunk_sizes, device):
    if len(gpus) > 1:
      self.model_with_loss = DataParallel(
        self.model_with_loss, device_ids=gpus, 
        chunk_sizes=chunk_sizes).to(device)
    else:
      self.model_with_loss = self.model_with_loss.to(device)
    self.pnp_loss = self.pnp_loss.to(device)
    
    for state in self.optimizer.state.values():
      for k, v in state.items():
        if isinstance(v, torch.Tensor):
          state[k] = v.to(device=device, non_blocking=True)

  
  
  def debug(self, batch, output, iter_id):
    raise NotImplementedError

  def save_result(self, output, batch, results):
    raise NotImplementedError

  def _get_losses(self, opt):
    raise NotImplementedError
  
  def val(self, epoch, data_loader,cfg):
    return self.run_epoch('val', epoch, data_loader,cfg)

  def train(self, epoch, data_loader,cfg):
    return self.run_epoch('train', epoch, data_loader, cfg)
  



  def run_epoch(self, phase, epoch, data_loader,cfg):
    model_with_loss = self.model_with_loss
    if phase == 'train':
      model_with_loss.train()
      self.pnp_loss.train()
    else:
      if len(self.opt.gpus) > 1:
        model_with_loss = self.model_with_loss.module
      model_with_loss.eval()
      self.pnp_loss.eval()
      torch.cuda.empty_cache()

    opt = self.opt
    results = {}
    data_time, batch_time = AverageMeter(), AverageMeter()
    avg_loss_stats = {l: AverageMeter() for l in self.loss_stats}
    # train_num * 5 / batch_size = 66
    num_iters = len(data_loader) if opt.num_iters < 0 else opt.num_iters
    bar = Bar('{}/{}'.format(opt.task, opt.exp_id), max=num_iters)
    end = time.time()
    # iter_id 0-66 
    for iter_id, batch in enumerate(data_loader):
      if iter_id >= num_iters:
        break
      data_time.update(time.time() - end)
      
      for k in batch:
        if k != 'meta':
          batch[k] = batch[k].to(device=opt.device, non_blocking=True)    


      
      output, loss, loss_stats = model_with_loss(batch)
      model = self.model_with_loss
      l1_regularization = torch.tensor(0.0, device=model.parameters().__next__().device)

      for param in model.parameters():
          l1_regularization += torch.norm(param, p=1)

      loss_mc_all = compute_loss(output, self, cfg, loss_stats, batch)
      loss_stats['loss_mc_all'] = loss_mc_all
      loss = loss_mc_all * self.opt.loss_mc_weight  + loss
      loss = loss + l1_regularization * float(self.opt.L1_weight)

      loss = loss.mean()
      loss_stats['loss'] = loss
      if phase == 'train':
        self.optimizer.zero_grad()
        loss.backward()
        # for name, param in model_with_loss.named_parameters():
        #   if "kpts_offset" in name:
        #     print(name, param.grad)
        # exit()
        self.optimizer.step()
      batch_time.update(time.time() - end)
      end = time.time()

      Bar.suffix = '{phase}: [{0}][{1}/{2}]|Tot: {total:} |ETA: {eta:} '.format(
        epoch, iter_id, num_iters, phase=phase,
        total=bar.elapsed_td, eta=bar.eta_td)
      for l in avg_loss_stats:
        avg_loss_stats[l].update(
          loss_stats[l].mean().item(), batch['input'].size(0))
        Bar.suffix = Bar.suffix + '|{} {:.4f} '.format(l, avg_loss_stats[l].avg)
      if not opt.hide_data_time:
        Bar.suffix = Bar.suffix + '|Data {dt.val:.3f}s({dt.avg:.3f}s) ' \
          '|Net {bt.avg:.3f}s'.format(dt=data_time, bt=batch_time)
      if opt.print_iter > 0:
        if iter_id % opt.print_iter == 0:
          print('{}/{}| {}'.format(opt.task, opt.exp_id, Bar.suffix)) 
      else:
        bar.next()
      
      if opt.debug > 0:
        self.debug(batch, output, iter_id)
      
      if opt.test:
        self.save_result(output, batch, results)
      del output, loss, loss_stats, loss_mc_all
    
    bar.finish()
    ret = {k: v.avg for k, v in avg_loss_stats.items()}
    ret['time'] = bar.elapsed_td.total_seconds() / 60.
    return ret, results



def get_config_path():
    return '../EPro-PnP-6DoF_v2/tools/exps_cfg/epropnp_v2_cdpn_init.yaml'
def load_config():
    config_path = get_config_path()
    with open(config_path, 'r') as file:
        cfg = yaml.safe_load(file)
    return cfg




class Config:
    def __init__(self, config_path):
        self.config_path = config_path

    def parse(self):
        with open(self.config_path, 'r') as file:
            config_data = yaml.safe_load(file)
        return config_data


def convert_pose(pose_init):
    if pose_init.dim() == 4:
       batchsize, num_poses, _, _ = pose_init.size()
    else:
      pose_init = pose_init.unsqueeze(1)
      batchsize, num_poses, _, _ = pose_init.size()

    poses_7d = torch.zeros((batchsize, num_poses, 7))
    for i in range(batchsize):
        for j in range(num_poses):
            translation = pose_init[i, j, :3, 3]
            rotation_matrix = pose_init[i, j, :3, :3].cpu().numpy()
            rotation = R.from_matrix(rotation_matrix)
            quaternion = torch.from_numpy(rotation.as_quat()).float()
            poses_7d[i, j, :3] = translation
            poses_7d[i, j, 3:] = quaternion

    return poses_7d



def compute_loss(output, self, cfg, loss_stats, batch):
    if self.opt.loss_mc_weight <= 0:
        return output['hm'].new_zeros(())
    return self.pnp_loss(output, batch)
