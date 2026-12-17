from logging import getLogger

import numpy as np
import torch

from TSPModel import TSPModel as Model
from TSPEnv_inTSPlib import TSPEnv as Env
from utils.utils import AverageMeter, TimeEstimator, get_result_folder
from draw_image_field import draw_image_field


class TSPTester:
    def __init__(self, env_params, model_params, tester_params):
        self.env_params = env_params
        self.model_params = model_params
        self.tester_params = tester_params

        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()

        use_cuda = self.tester_params['use_cuda']
        if use_cuda:
            cuda_device_num = self.tester_params['cuda_device_num']
            torch.cuda.set_device(cuda_device_num)
            device = torch.device('cuda', cuda_device_num)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            device = torch.device('cpu')
            torch.set_default_tensor_type('torch.FloatTensor')
        self.device = device

        self.env = Env(**self.env_params)
        self.model = Model(**self.model_params).to(device)

        model_load = tester_params['model_load']
        checkpoint_fullname = model_load.get('checkpoint_path') or '{path}/checkpoint-{epoch}.pt'.format(**model_load)
        checkpoint = torch.load(checkpoint_fullname, map_location=device, weights_only=False)
        self.model.load_trainable_state_dict(checkpoint['model_state_dict'], strict=True)
        self.logger.info('Loaded checkpoint from %s', checkpoint_fullname)

        self.time_estimator = TimeEstimator()
        self.time_estimator_2 = TimeEstimator()

    def run(self):
        self.time_estimator.reset()
        self.time_estimator_2.reset()

        if not self.env_params['test_in_tsplib']:
            self.env.load_raw_data(self.tester_params['test_episodes'])

        score_AM = AverageMeter()
        score_student_AM = AverageMeter()

        test_num_episode = self.tester_params['test_episodes']
        episode = 0
        problems_le_1000 = []
        problems_gt_1000 = []
        all_gaps = []

        while episode < test_num_episode:
            remaining = test_num_episode - episode
            batch_size = min(self.tester_params['test_batch_size'], remaining)
            score_teacher, score_student, problems_size = self._test_one_batch(
                episode, batch_size, clock=self.time_estimator_2
            )
            current_gap = (score_student - score_teacher) / score_teacher * 100.0
            all_gaps.append(current_gap)
            if problems_size <= 1000:
                problems_le_1000.append(current_gap)
            else:
                problems_gt_1000.append(current_gap)

            score_AM.update(score_teacher, batch_size)
            score_student_AM.update(score_student, batch_size)
            episode += batch_size

            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(episode, test_num_episode)
            self.logger.info(
                'episode {:3d}/{:3d}, Elapsed[{}], Remain[{}], Score_teacher:{:.4f}, Score_student:{:.4f}, Gap:{:.4f}%'.format(
                    episode, test_num_episode, elapsed_time_str, remain_time_str,
                    score_teacher, score_student, current_gap
                )
            )

        mean_gap = float(np.mean(all_gaps)) if all_gaps else 0.0
        self.logger.info(' *** TSPLIB Test Done *** ')
        if problems_le_1000:
            self.logger.info(' n <= 1000 mean gap: {:.4f}% ({} instances)'.format(np.mean(problems_le_1000), len(problems_le_1000)))
        if problems_gt_1000:
            self.logger.info(' n >  1000 mean gap: {:.4f}% ({} instances)'.format(np.mean(problems_gt_1000), len(problems_gt_1000)))
        self.logger.info(' Overall mean gap: {:.4f}% ({} instances)'.format(mean_gap, len(all_gaps)))
        return score_AM.avg, score_student_AM.avg, mean_gap

    def decide_whether_to_repair_solution(
        self,
        after_repair_sub_solution,
        before_reward,
        after_reward,
        first_node_index,
        length_of_subpath,
        double_solution,
    ):
        the_whole_problem_size = int(double_solution.shape[1] / 2)
        other_part_1 = double_solution[:, :first_node_index]
        other_part_2 = double_solution[:, first_node_index + length_of_subpath:]
        origin_sub_solution = double_solution[:, first_node_index:first_node_index + length_of_subpath]

        jjj, _ = torch.sort(origin_sub_solution, dim=1, descending=False)
        index = torch.arange(jjj.shape[0], device=jjj.device)[:, None].repeat(1, jjj.shape[1])
        kkk_2 = jjj[index, after_repair_sub_solution]

        if_repair = before_reward > after_reward
        double_solution[if_repair] = torch.cat(
            (other_part_1[if_repair], kkk_2[if_repair], other_part_2[if_repair]), dim=1
        )
        return double_solution[:, first_node_index:first_node_index + the_whole_problem_size]

    def _test_one_batch(self, episode, batch_size, clock=None):
        self.model.eval()
        with torch.no_grad():
            self.env.load_problems(episode, batch_size)
            self.origin_problem = self.env.problems
            reset_state, _, _ = self.env.reset(self.env_params['mode'])

            raw_problem_size = reset_state.problems.size(1)
            raw_images = draw_image_field(
                reset_state.problems,
                raw_problem_size,
                image_size=self.model_params['image_resolution'],
                apply_coords_transform=False,
            )
            self.model.decoder.visual_node = self.model.get_visual_node(raw_images.permute(0, 3, 1, 2))

            if self.env.test_in_tsplib:
                self.optimal_length, name = self.env._get_travel_distance_2(self.origin_problem, self.env.solution)
            else:
                self.optimal_length = self.env._get_travel_distance_2(self.origin_problem, self.env.solution)
                name = 'TSP' + str(self.origin_problem.shape[1])

            current_step = 0
            state, reward, reward_student, done = self.env.pre_step()
            while not done:
                if current_step == 0:
                    selected_teacher = torch.zeros(batch_size, dtype=torch.int64, device=self.device)
                    selected_student = selected_teacher
                else:
                    selected_teacher, _, _, selected_student = self.model(
                        state, self.env.selected_node_list, self.env.solution, current_step
                    )
                current_step += 1
                state, reward, reward_student, done = self.env.step(selected_teacher, selected_student)

            best_select_node_list = self.env.selected_node_list
            current_best_length = self.env._get_travel_distance_2(
                self.origin_problem, best_select_node_list, need_optimal=False
            )
            escape_time, _ = clock.get_est_string(1, 1)
            gap = ((current_best_length.mean() - self.optimal_length.mean()) / self.optimal_length.mean()).item() * 100
            self.logger.info(
                'greedy, name:{}, gap:{:.4f} %, Elapsed[{}], stu_l:{:.4f}, opt_l:{:.4f}'.format(
                    name, gap, escape_time, current_best_length.mean().item(), self.optimal_length.mean().item()
                )
            )

            budget = self.env_params['RRC_budget']
            for step_idx in range(budget):
                self.env.load_problems(episode, batch_size)
                if torch.randint(low=0, high=100, size=(1,)).item() >= 50:
                    best_select_node_list = torch.flip(best_select_node_list, dims=[1])

                partial_solution_length, first_node_index, length_of_subpath, double_solution = (
                    self.env.destroy_solution(self.env.problems, best_select_node_list)
                )
                before_reward = partial_solution_length

                current_step = 0
                reset_state, _, _ = self.env.reset(self.env_params['mode'])
                state, reward, reward_student, done = self.env.pre_step()
                raw_images = draw_image_field(
                    reset_state.problems,
                    raw_problem_size,
                    image_size=self.model_params['image_resolution'],
                    apply_coords_transform=False,
                )
                self.model.decoder.visual_node = self.model.get_visual_node(raw_images.permute(0, 3, 1, 2))

                while not done:
                    if current_step == 0:
                        selected_teacher = self.env.solution[:, -1]
                        selected_student = self.env.solution[:, -1]
                    elif current_step == 1:
                        selected_teacher = self.env.solution[:, 0]
                        selected_student = self.env.solution[:, 0]
                    else:
                        selected_teacher, _, _, selected_student = self.model(
                            state, self.env.selected_node_list, self.env.solution, current_step, repair=True
                        )
                    current_step += 1
                    state, reward, reward_student, done = self.env.step(selected_teacher, selected_student)

                after_repair_sub_solution = torch.roll(self.env.selected_node_list, shifts=-1, dims=1)
                after_reward = reward_student

                best_select_node_list = self.decide_whether_to_repair_solution(
                    after_repair_sub_solution,
                    before_reward,
                    after_reward,
                    first_node_index,
                    length_of_subpath,
                    double_solution,
                )
                current_best_length = self.env._get_travel_distance_2(
                    self.origin_problem, best_select_node_list, need_optimal=False
                )
                if step_idx in (49, 99, 299, 499, 999):
                    escape_time, _ = clock.get_est_string(1, 1)
                    gap = (
                        (current_best_length.mean() - self.optimal_length.mean()) / self.optimal_length.mean()
                    ).item() * 100
                    self.logger.info(
                        'RRC step {}, name:{}, gap:{:.4f} %, Elapsed[{}], stu_l:{:.4f}, opt_l:{:.4f}'.format(
                            step_idx + 1, name, gap, escape_time,
                            current_best_length.mean().item(), self.optimal_length.mean().item()
                        )
                    )

            current_best_length = self.env._get_travel_distance_2(
                self.origin_problem, best_select_node_list, need_optimal=False
            )
            return self.optimal_length.mean().item(), current_best_length.mean().item(), self.env.problem_size
