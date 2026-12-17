from logging import getLogger

import torch
from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

from VRPModel import VRPModel as Model
from VRPEnv import VRPEnv as Env
from utils.utils import (
    AverageMeter,
    LogData,
    TimeEstimator,
    get_result_folder,
    util_print_log_array,
    util_save_log_image_with_label,
)
from draw_image_field import draw_image_field


class VRPTrainer:
    def __init__(self, env_params, model_params, optimizer_params, trainer_params):
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()
        self.result_log = LogData()

        random_seed = self.trainer_params.get('seed', 22)
        torch.manual_seed(random_seed)

        use_cuda = self.trainer_params['use_cuda']
        if use_cuda:
            cuda_device_num = self.trainer_params['cuda_device_num']
            torch.cuda.set_device(cuda_device_num)
            device = torch.device('cuda', cuda_device_num)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            device = torch.device('cpu')
            torch.set_default_tensor_type('torch.FloatTensor')
        self.device = device

        self.model = Model(**self.model_params).to(device)
        self.env = Env(**self.env_params)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = Optimizer(trainable_params, **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])

        self.start_epoch = 1
        model_load = trainer_params['model_load']
        if model_load['enable']:
            checkpoint_fullname = model_load.get('checkpoint_path') or '{path}/checkpoint-{epoch}.pt'.format(**model_load)
            checkpoint = torch.load(checkpoint_fullname, map_location=device, weights_only=False)
            self.model.load_trainable_state_dict(checkpoint['model_state_dict'], strict=False)
            if 'optimizer_state_dict' in checkpoint and model_load.get('resume_optimizer', False):
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.start_epoch = 1 + checkpoint.get('epoch', model_load.get('epoch', 0))
                self.scheduler.last_epoch = self.start_epoch - 2
            if 'result_log' in checkpoint and model_load.get('resume_optimizer', False):
                self.result_log.set_raw_data(checkpoint['result_log'])
            self.logger.info('Saved Model Loaded from %s', checkpoint_fullname)

        self.time_estimator = TimeEstimator()

    def run(self):
        self.time_estimator.reset(self.start_epoch)
        self.env.load_raw_data(self.trainer_params['train_episodes'], device=self.device)

        for epoch in range(self.start_epoch, self.trainer_params['epochs'] + 1):
            self.logger.info('=================================================================')
            self.env.shuffle_data()
            train_score, train_student_score, train_loss = self._train_one_epoch(epoch)
            self.result_log.append('train_score', epoch, train_score)
            self.result_log.append('train_student_score', epoch, train_student_score)
            self.result_log.append('train_loss', epoch, train_loss)
            self.scheduler.step()

            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(
                epoch, self.trainer_params['epochs']
            )
            self.logger.info(
                'Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]'.format(
                    epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str
                )
            )

            all_done = epoch == self.trainer_params['epochs']
            model_save_interval = self.trainer_params['logging']['model_save_interval']
            img_save_interval = self.trainer_params['logging']['img_save_interval']

            if epoch > 1:
                self.logger.info('Saving log_image')
                image_prefix = '{}/latest'.format(self.result_folder)
                util_save_log_image_with_label(
                    image_prefix, self.trainer_params['logging']['log_image_params_1'],
                    self.result_log, labels=['train_score']
                )
                util_save_log_image_with_label(
                    image_prefix, self.trainer_params['logging']['log_image_params_2'],
                    self.result_log, labels=['train_loss']
                )

            if all_done or (epoch % model_save_interval) == 0:
                self.logger.info('Saving trained_model')
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': self.model.trainable_state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': self.result_log.get_raw_data(),
                }
                torch.save(checkpoint_dict, '{}/checkpoint-{}.pt'.format(self.result_folder, epoch))

            if all_done or (epoch % img_save_interval) == 0:
                image_prefix = '{}/img/checkpoint-{}'.format(self.result_folder, epoch)
                util_save_log_image_with_label(
                    image_prefix, self.trainer_params['logging']['log_image_params_1'],
                    self.result_log, labels=['train_score']
                )
                util_save_log_image_with_label(
                    image_prefix, self.trainer_params['logging']['log_image_params_2'],
                    self.result_log, labels=['train_loss']
                )

            if all_done:
                self.logger.info(' *** Training Done *** ')
                util_print_log_array(self.logger, self.result_log)

    def _train_one_epoch(self, epoch):
        score_AM = AverageMeter()
        score_student_AM = AverageMeter()
        loss_AM = AverageMeter()

        train_num_episode = self.trainer_params['train_episodes']
        episode = 0
        while episode < train_num_episode:
            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)
            avg_score, score_student_mean, avg_loss = self._train_one_batch(episode, batch_size, epoch)
            score_AM.update(avg_score, batch_size)
            score_student_AM.update(score_student_mean, batch_size)
            loss_AM.update(avg_loss, batch_size)

            episode += batch_size
            print(
                '\rEpoch {:3d}: Train {:3d}/{:3d}({:1.1f}%)  Score: {:.4f}, Score_student: {:.4f},  Loss: {:.4f}'.format(
                    epoch, episode, train_num_episode, 100.0 * episode / train_num_episode,
                    score_AM.avg, score_student_AM.avg, loss_AM.avg
                ),
                end='',
            )

        self.logger.info(
            'Epoch {:3d}: Train ({:3.0f}%)  Score: {:.4f}, Score_student: {:.4f}, Loss: {:.4f}'.format(
                epoch, 100.0 * episode / train_num_episode,
                score_AM.avg, score_student_AM.avg, loss_AM.avg
            )
        )
        return score_AM.avg, score_student_AM.avg, loss_AM.avg

    def _train_one_batch(self, episode, batch_size, epoch):
        self.model.train()
        self.env.load_problems(episode, batch_size)
        reset_state, _, _ = self.env.reset(self.env_params['mode'])

        image_param = reset_state.problems.clone().detach()
        capacity_weights = self.env.Batch_capacity.clone().detach()
        image_param[:, 0, 2] = -capacity_weights[:, 0]
        raw_problem_size = image_param.size(1) - 1
        raw_images = draw_image_field(
            image_param,
            raw_problem_size,
            image_size=self.model_params['image_resolution'],
            apply_coords_transform=self.model_params.get('apply_coords_transform', True),
        )
        self.model.decoder.visual_node = self.model.get_visual_node(raw_images.permute(0, 3, 1, 2))

        loss_list = []
        state, reward, reward_student, done = self.env.pre_step()
        current_step = 0

        while not done:
            if current_step == 0:
                selected_teacher = self.env.solution[:, 0, 0]
                selected_flag_teacher = self.env.solution[:, 0, 1]
                selected_student = selected_teacher
                selected_flag_student = selected_flag_teacher
                loss_val = 0.0
            else:
                loss_node, selected_teacher, selected_student, selected_flag_teacher, selected_flag_student = (
                    self.model(
                        state,
                        self.env.selected_node_list,
                        self.env.solution,
                        current_step,
                        raw_data_capacity=self.env.raw_data_capacity,
                    )
                )
                self.optimizer.zero_grad()
                loss_node.backward()
                self.optimizer.step()
                loss_val = loss_node.item()

            current_step += 1
            state, reward, reward_student, done = self.env.step(
                selected_teacher, selected_student, selected_flag_teacher, selected_flag_student
            )
            loss_list.append(loss_val)

        avg_loss = sum(loss_list) / max(len(loss_list), 1)
        return 0, 0, avg_loss
