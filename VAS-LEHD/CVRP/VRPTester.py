from logging import getLogger

import torch

from VRPModel import VRPModel as Model
from VRPEnv import VRPEnv as Env
from utils.utils import AverageMeter, TimeEstimator, get_result_folder
from draw_image_field import draw_image_field


class VRPTester:
    def __init__(self, env_params, model_params, tester_params):
        self.env_params = env_params
        self.model_params = model_params
        self.tester_params = tester_params

        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()
        random_seed = self.tester_params.get('seed', 22)
        torch.manual_seed(random_seed)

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

        self.env.load_raw_data(self.tester_params['test_episodes'], device=self.device)

        score_AM = AverageMeter()
        score_student_AM = AverageMeter()

        test_num_episode = self.tester_params['test_episodes']
        episode = 0
        gap_ = 0.0
        all_optimal_gap = None

        while episode < test_num_episode:
            remaining = test_num_episode - episode
            batch_size = min(self.tester_params['test_batch_size'], remaining)

            score_teacher, score_student, _, optimal_gap = self._test_one_batch(
                episode, batch_size, clock=self.time_estimator_2
            )
            all_optimal_gap = optimal_gap if all_optimal_gap is None else torch.cat((all_optimal_gap, optimal_gap), dim=0)

            score_AM.update(score_teacher, batch_size)
            score_student_AM.update(score_student, batch_size)
            episode += batch_size

            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(episode, test_num_episode)
            self.logger.info(
                'episode {:3d}/{:3d}, Elapsed[{}], Remain[{}], Score_teacher:{:.4f}, Score_student: {:.4f}'.format(
                    episode, test_num_episode, elapsed_time_str, remain_time_str, score_teacher, score_student
                )
            )

            if episode == test_num_episode:
                gap_ = (score_student_AM.avg - score_AM.avg) / score_AM.avg * 100.0
                self.logger.info(' *** Test Done *** ')
                self.logger.info(' Teacher SCORE: {:.4f} '.format(score_AM.avg))
                self.logger.info(' Student SCORE: {:.4f} '.format(score_student_AM.avg))
                self.logger.info(' Gap: {:.4f}%'.format(gap_))
                for index in (0, 50, 100, 300, 500, 1000):
                    if index < all_optimal_gap.shape[1]:
                        self.logger.info(
                            ' Optimal Gap std at step {}: {:.4f}%'.format(
                                index, all_optimal_gap[:, index].std().item() * 100.0
                            )
                        )

        return score_AM.avg, score_student_AM.avg, gap_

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
        batch_size = len(double_solution)
        device = double_solution.device

        temp = torch.arange(double_solution.shape[1], device=device)
        x3 = temp >= first_node_index[:, None].long()
        x4 = temp < (first_node_index[:, None] + length_of_subpath).long()
        x5 = x3 * x4

        origin_sub_solution = double_solution[x5.unsqueeze(2).repeat(1, 1, 2)].reshape(
            batch_size, length_of_subpath, 2
        )
        jjj, _ = torch.sort(origin_sub_solution[:, :, 0], dim=1, descending=False)
        index = torch.arange(batch_size, device=device)[:, None].repeat(1, jjj.shape[1])
        kkk_2 = jjj[index, after_repair_sub_solution[:, :, 0] - 1]
        after_repair_sub_solution[:, :, 0] = kkk_2

        if_repair = before_reward > after_reward
        need_to_repair = double_solution[if_repair]
        need_to_repair[x5[if_repair].unsqueeze(2).repeat(1, 1, 2)] = after_repair_sub_solution[if_repair].ravel()
        double_solution[if_repair] = need_to_repair

        x6 = temp >= (first_node_index[:, None] + length_of_subpath - the_whole_problem_size).long()
        x7 = temp < (first_node_index[:, None] + length_of_subpath).long()
        x8 = x6 * x7

        return double_solution[x8.unsqueeze(2).repeat(1, 1, 2)].reshape(batch_size, the_whole_problem_size, -1)

    def _test_one_batch(self, episode, batch_size, clock=None):
        torch.manual_seed(12)
        self.model.eval()

        with torch.no_grad():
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
                apply_coords_transform=False,
            )
            self.model.decoder.visual_node = self.model.get_visual_node(raw_images.permute(0, 3, 1, 2))

            current_step = 0
            state, reward, reward_student, done = self.env.pre_step()
            self.origin_problem = self.env.problems.clone().detach()
            self.optimal_length = self.env._get_travel_distance_2(self.origin_problem, self.env.solution)
            name = 'vrp' + str(self.env.solution.shape[1])

            while not done:
                _, selected_teacher, selected_student, selected_flag_teacher, selected_flag_student = self.model(
                    state,
                    self.env.selected_node_list,
                    self.env.solution,
                    current_step,
                    raw_data_capacity=self.env.raw_data_capacity,
                )
                if current_step == 0:
                    selected_flag_teacher = torch.ones(batch_size, dtype=torch.int, device=self.device)
                    selected_flag_student = selected_flag_teacher
                current_step += 1
                state, reward, reward_student, done = self.env.step(
                    selected_teacher, selected_student, selected_flag_teacher, selected_flag_student
                )

            best_select_node_list = torch.cat(
                (
                    self.env.selected_student_list.reshape(batch_size, -1, 1),
                    self.env.selected_student_flag.reshape(batch_size, -1, 1),
                ),
                dim=2,
            )
            current_best_length = self.env._get_travel_distance_2(self.origin_problem, best_select_node_list)
            escape_time, _ = clock.get_est_string(1, 1)
            optimal_gap = [(current_best_length - self.optimal_length) / self.optimal_length]

            self.logger.info(
                'Greedy, name:{}, gap:{:.5f} %, Elapsed[{}], stu_l:{:.5f}, opt_l:{:.5f}'.format(
                    name,
                    ((current_best_length.mean() - self.optimal_length.mean()) / self.optimal_length.mean()).item() * 100,
                    escape_time,
                    current_best_length.mean().item(),
                    self.optimal_length.mean().item(),
                )
            )

            budget = self.env_params['RRC_budget']
            for step_idx in range(budget):
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()

                self.env.load_problems(episode, batch_size)
                best_select_node_list = self.env.vrp_whole_and_solution_subrandom_inverse(best_select_node_list)

                partial_solution_length, first_node_index, length_of_subpath, double_solution = (
                    self.env.destroy_solution(self.env.problems, best_select_node_list)
                )
                before_reward = partial_solution_length

                current_step = 0
                reset_state, _, _ = self.env.reset(self.env_params['mode'])
                image_param = reset_state.problems.clone().detach()
                image_param[:, 0, 2] = -capacity_weights[:, 0]
                raw_images = draw_image_field(
                    image_param,
                    raw_problem_size,
                    image_size=self.model_params['image_resolution'],
                    apply_coords_transform=False,
                )
                self.model.decoder.visual_node = self.model.get_visual_node(raw_images.permute(0, 3, 1, 2))

                state, reward, reward_student, done = self.env.pre_step()
                while not done:
                    if current_step == 0:
                        selected_teacher = self.env.solution[:, 0, 0]
                        selected_flag_teacher = self.env.solution[:, 0, 1]
                        selected_student = selected_teacher
                        selected_flag_student = selected_flag_teacher
                    else:
                        _, selected_teacher, selected_student, selected_flag_teacher, selected_flag_student = (
                            self.model(
                                state,
                                self.env.selected_node_list,
                                self.env.solution,
                                current_step,
                                raw_data_capacity=self.env.raw_data_capacity,
                            )
                        )
                    current_step += 1
                    state, reward, reward_student, done = self.env.step(
                        selected_teacher, selected_student, selected_flag_teacher, selected_flag_student
                    )

                after_repair_sub_solution = torch.cat(
                    (self.env.selected_student_list.unsqueeze(2), self.env.selected_student_flag.unsqueeze(2)),
                    dim=2,
                )
                after_reward = -reward_student

                best_select_node_list = self.decide_whether_to_repair_solution(
                    after_repair_sub_solution,
                    before_reward,
                    after_reward,
                    first_node_index,
                    length_of_subpath,
                    double_solution,
                )
                current_best_length = self.env._get_travel_distance_2(self.origin_problem, best_select_node_list)
                optimal_gap.append((current_best_length - self.optimal_length) / self.optimal_length)

                if (step_idx + 1) in (50, 100, 300, 500, 1000):
                    escape_time, _ = clock.get_est_string(1, 1)
                    self.logger.info(
                        'RRC step {}, name:{}, gap:{:.5f} %, Elapsed[{}], stu_l:{:.5f}, opt_l:{:.5f}'.format(
                            step_idx + 1,
                            name,
                            ((current_best_length.mean() - self.optimal_length.mean()) / self.optimal_length.mean()).item() * 100,
                            escape_time,
                            current_best_length.mean().item(),
                            self.optimal_length.mean().item(),
                        )
                    )

            optimal_gap = torch.stack(optimal_gap, dim=1)
            current_best_length = self.env._get_travel_distance_2(self.origin_problem, best_select_node_list)
            self.env.valida_solution_legal(self.origin_problem, best_select_node_list)
            return self.optimal_length.mean().item(), current_best_length.mean().item(), self.env.problem_size, optimal_gap
