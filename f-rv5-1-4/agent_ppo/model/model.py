#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch
import torch.nn as nn
from torch.nn import ModuleDict

import numpy as np
from typing import List

from agent_ppo.conf.conf import DimConfig, Config


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        # feature configure parameter
        # 特征配置参数
        self.model_name = Config.NETWORK_NAME
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.lstm_unit_size = Config.GRU_UNIT_SIZE
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self.m_learning_rate = Config.INIT_LEARNING_RATE_START
        self.m_var_beta = Config.BETA_START
        self.log_epsilon = Config.LOG_EPSILON
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.is_reinforce_task_list = Config.IS_REINFORCE_TASK_LIST
        self.min_policy = Config.MIN_POLICY
        self.clip_param = Config.CLIP_PARAM
        self.restore_list = []
        self.var_beta = self.m_var_beta
        self.learning_rate = self.m_learning_rate
        self.target_embed_dim = Config.TARGET_EMBED_DIM
        self.cut_points = [value[0] for value in Config.data_shapes]
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST

        self.feature_dim = Config.SERI_VEC_SPLIT_SHAPE[0][0]
        self.legal_action_dim = np.sum(Config.LEGAL_ACTION_SIZE_LIST)
        self.lstm_hidden_dim = Config.GRU_UNIT_SIZE

        # NETWORK DIM
        # 网络维度
        self.hero_data_len = sum(Config.data_shapes[0])
        self.feature_dim = int(DimConfig.DIM_OF_FEATURE[0])
        fc_concat_dim_list = [self.feature_dim, 512, 256]
        self.concat_mlp = MLP(fc_concat_dim_list, "concat_mlp", non_linearity_last=True)

        # GRU: 3个门（reset, update, new）替代 LSTM 的4个门, hidden_size=592 以维持参数量
        self.gru = torch.nn.GRU(
            input_size=256,
            hidden_size=self.lstm_unit_size,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0,
            bidirectional=False,
        )

        # 自回归动作 Embedding 层：将离散动作编号映射为16维连续向量
        self.action_embed_main = nn.Embedding(12, 16)
        self.action_embed_skill1 = nn.Embedding(16, 16)
        self.action_embed_skill2 = nn.Embedding(16, 16)
        self.action_embed_skill3 = nn.Embedding(16, 16)
        self.action_embed_summoner = nn.Embedding(16, 16)

        # 自回归 label_mlp：输入维度随前置动作 Embedding 逐步增大
        # 基向量为 gru_out(592维)，每一步拼接前置动作的 16 维 Embedding
        self.label_mlp = ModuleDict(
            {
                "hero_label0_mlp": MLP([592, 256, self.label_size_list[0]], "hero_label0_mlp"),
                "hero_label1_mlp": MLP([608, 256, self.label_size_list[1]], "hero_label1_mlp"),
                "hero_label2_mlp": MLP([624, 256, self.label_size_list[2]], "hero_label2_mlp"),
                "hero_label3_mlp": MLP([640, 256, self.label_size_list[3]], "hero_label3_mlp"),
                "hero_label4_mlp": MLP([656, 256, self.label_size_list[4]], "hero_label4_mlp"),
                "hero_label5_mlp": MLP([672, 256, self.label_size_list[5]], "hero_label5_mlp"),
            }
        )
        self.gru_tar_embed_mlp = make_fc_layer(self.lstm_unit_size, self.target_embed_dim)

        self.value_mlp = MLP([592, 256, 1], "hero_value_mlp")

        self.target_embed_mlp = make_fc_layer(self.target_embed_dim, self.target_embed_dim, use_bias=False)

    def forward(self, data_list, inference=False):
        if inference:
            feature_vec, gru_hidden_init = data_list
            labels = None
        else:
            feature_vec, gru_hidden_init = data_list[:2]
            labels = data_list[2:]

        result_list = []

        # public concat
        # 公共连接层
        fc_public_result = self.concat_mlp(feature_vec)

        # GRU: 不需要 cell state
        gru_input = fc_public_result.unsqueeze(1)  # [batch, seq_len=1, 256]
        gru_hidden = gru_hidden_init.unsqueeze(0)
        gru_out, gru_hidden_out = self.gru(gru_input, gru_hidden)
        gru_out = gru_out.squeeze(1)  # [batch, 592]

        self.gru_hidden_output = gru_hidden_out

        if inference:
            # 推理时：自回归 argmax 采样
            # main
            main_logits = self.label_mlp["hero_label0_mlp"](gru_out)
            main_action = torch.argmax(main_logits, dim=1)
            main_embed = self.action_embed_main(main_action)

            # skill1
            skill1_input = torch.cat([gru_out, main_embed], dim=1)
            skill1_logits = self.label_mlp["hero_label1_mlp"](skill1_input)
            skill1_action = torch.argmax(skill1_logits, dim=1)
            skill1_embed = self.action_embed_skill1(skill1_action)

            # skill2
            skill2_input = torch.cat([gru_out, main_embed, skill1_embed], dim=1)
            skill2_logits = self.label_mlp["hero_label2_mlp"](skill2_input)
            skill2_action = torch.argmax(skill2_logits, dim=1)
            skill2_embed = self.action_embed_skill2(skill2_action)

            # skill3
            skill3_input = torch.cat([gru_out, main_embed, skill1_embed, skill2_embed], dim=1)
            skill3_logits = self.label_mlp["hero_label3_mlp"](skill3_input)
            skill3_action = torch.argmax(skill3_logits, dim=1)
            skill3_embed = self.action_embed_skill3(skill3_action)

            # summoner
            summoner_input = torch.cat([gru_out, main_embed, skill1_embed, skill2_embed, skill3_embed], dim=1)
            summoner_logits = self.label_mlp["hero_label4_mlp"](summoner_input)
            summoner_action = torch.argmax(summoner_logits, dim=1)
            summoner_embed = self.action_embed_summoner(summoner_action)

            # target
            target_input = torch.cat(
                [gru_out, main_embed, skill1_embed, skill2_embed, skill3_embed, summoner_embed], dim=1
            )
            target_logits = self.label_mlp["hero_label5_mlp"](target_input)

            # concat all logits
            logits = torch.cat(
                [main_logits, skill1_logits, skill2_logits, skill3_logits, summoner_logits, target_logits], dim=1
            )

            # value
            value_result = self.value_mlp(gru_out)

            return [logits, value_result, self.gru_hidden_output]

        else:
            # 训练时：Teacher Forcing，使用真实标签
            main_label = labels[0]
            skill1_label = labels[1]
            skill2_label = labels[2]
            skill3_label = labels[3]
            summoner_label = labels[4]
            target_label = labels[5]

            # main
            main_logits = self.label_mlp["hero_label0_mlp"](gru_out)
            result_list.append(main_logits)
            main_embed = self.action_embed_main(main_label)

            # skill1
            skill1_input = torch.cat([gru_out, main_embed], dim=1)
            skill1_logits = self.label_mlp["hero_label1_mlp"](skill1_input)
            result_list.append(skill1_logits)
            skill1_embed = self.action_embed_skill1(skill1_label)

            # skill2
            skill2_input = torch.cat([gru_out, main_embed, skill1_embed], dim=1)
            skill2_logits = self.label_mlp["hero_label2_mlp"](skill2_input)
            result_list.append(skill2_logits)
            skill2_embed = self.action_embed_skill2(skill2_label)

            # skill3
            skill3_input = torch.cat([gru_out, main_embed, skill1_embed, skill2_embed], dim=1)
            skill3_logits = self.label_mlp["hero_label3_mlp"](skill3_input)
            result_list.append(skill3_logits)
            skill3_embed = self.action_embed_skill3(skill3_label)

            # summoner
            summoner_input = torch.cat([gru_out, main_embed, skill1_embed, skill2_embed, skill3_embed], dim=1)
            summoner_logits = self.label_mlp["hero_label4_mlp"](summoner_input)
            result_list.append(summoner_logits)
            summoner_embed = self.action_embed_summoner(summoner_label)

            # target
            target_input = torch.cat(
                [gru_out, main_embed, skill1_embed, skill2_embed, skill3_embed, summoner_embed], dim=1
            )
            target_logits = self.label_mlp["hero_label5_mlp"](target_input)
            result_list.append(target_logits)

            # value
            value_result = self.value_mlp(gru_out)
            result_list.append(value_result)

            return result_list

    def compute_loss(self, data_list, rst_list):
        seri_vec = data_list[0].reshape(-1, self.data_split_shape[0])
        usq_reward = data_list[1].reshape(-1, self.data_split_shape[1])
        usq_advantage = data_list[2].reshape(-1, self.data_split_shape[2])
        # is_train is at data_list index 16 (after sub_action, before 6 weights)
        # is_train 在 data_list 索引 16 处（sub_action 之后，6个权重之前）
        usq_is_train = data_list[16].reshape(-1, self.data_split_shape[16])

        usq_label_list = data_list[3 : 3 + len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            usq_label_list[shape_index] = (
                usq_label_list[shape_index].reshape(-1, self.data_split_shape[3 + shape_index]).long()
            )

        old_label_probability_list = data_list[3 + len(self.label_size_list) : 3 + 2 * len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            old_label_probability_list[shape_index] = old_label_probability_list[shape_index].reshape(
                -1, self.data_split_shape[3 + len(self.label_size_list) + shape_index]
            )

        # weights are at data_list indices 17-22 (after sub_action[15] and is_train[16])
        # 权重在 data_list 索引 17-22 处（sub_action[15] 和 is_train[16] 之后）
        usq_weight_list = data_list[17 : 17 + len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            usq_weight_list[shape_index] = usq_weight_list[shape_index].reshape(
                -1,
                self.data_split_shape[17 + shape_index],
            )

        # squeeze tensor
        # 压缩张量
        reward = usq_reward.squeeze(dim=1)
        advantage = usq_advantage.squeeze(dim=1)
        label_list = []
        for ele in usq_label_list:
            label_list.append(ele.squeeze(dim=1))
        weight_list = []
        for weight in usq_weight_list:
            weight_list.append(weight.squeeze(dim=1))
        frame_is_train = usq_is_train.squeeze(dim=1)

        label_result = rst_list[:-1]

        value_result = rst_list[-1]

        _, split_feature_legal_action = torch.split(
            seri_vec,
            [
                np.prod(self.seri_vec_split_shape[0]),
                np.prod(self.seri_vec_split_shape[1]),
            ],
            dim=1,
        )
        feature_legal_action_shape = list(self.seri_vec_split_shape[1])
        feature_legal_action_shape.insert(0, -1)
        feature_legal_action = split_feature_legal_action.reshape(feature_legal_action_shape)

        legal_action_flag_list = torch.split(feature_legal_action, self.label_size_list, dim=1)

        # loss of value net
        # 值网络的损失
        fc2_value_result_squeezed = value_result.squeeze(dim=1)
        new_advantage = reward - fc2_value_result_squeezed
        self.value_cost = 0.5 * torch.mean(torch.square(new_advantage), dim=0)

        # for entropy loss calculate
        # 用于熵损失计算
        label_probability_list = []

        epsilon = 1e-5

        # policy loss: ppo clip loss
        # 策略损失：PPO剪辑损失
        self.policy_cost = torch.tensor(0.0)
        for task_index in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_index]:
                final_log_p = torch.tensor(0.0)
                boundary = torch.pow(torch.tensor(10.0), torch.tensor(20.0))
                one_hot_actions = nn.functional.one_hot(label_list[task_index].long(), self.label_size_list[task_index])

                legal_action_flag_list_max_mask = (1 - legal_action_flag_list[task_index]) * boundary

                label_logits_subtract_max = torch.clamp(
                    label_result[task_index]
                    - torch.max(
                        label_result[task_index] - legal_action_flag_list_max_mask,
                        dim=1,
                        keepdim=True,
                    ).values,
                    -boundary,
                    1,
                )

                label_exp_logits = (
                    legal_action_flag_list[task_index] * torch.exp(label_logits_subtract_max) + self.min_policy
                )

                label_sum_exp_logits = label_exp_logits.sum(1, keepdim=True)

                label_probability = 1.0 * label_exp_logits / label_sum_exp_logits
                label_probability_list.append(label_probability)

                policy_p = (one_hot_actions * label_probability).sum(1)
                policy_log_p = torch.log(policy_p + epsilon)
                old_policy_p = (one_hot_actions * old_label_probability_list[task_index] + epsilon).sum(1)
                old_policy_log_p = torch.log(old_policy_p)
                final_log_p = final_log_p + policy_log_p - old_policy_log_p
                ratio = torch.exp(final_log_p)
                clip_ratio = ratio.clamp(0.0, 3.0)

                surr1 = clip_ratio * advantage
                surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
                temp_policy_loss = -torch.sum(
                    torch.minimum(surr1, surr2) * (weight_list[task_index].float()) * frame_is_train
                ) / torch.maximum(torch.sum((weight_list[task_index].float()) * frame_is_train), torch.tensor(1.0))

                self.policy_cost = self.policy_cost + temp_policy_loss

        # cross entropy loss
        # 交叉熵损失
        current_entropy_loss_index = 0
        entropy_loss_list = []
        for task_index in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_index]:
                temp_entropy_loss = -torch.sum(
                    label_probability_list[current_entropy_loss_index]
                    * legal_action_flag_list[task_index]
                    * torch.log(label_probability_list[current_entropy_loss_index] + epsilon),
                    dim=1,
                )

                temp_entropy_loss = -torch.sum(
                    (temp_entropy_loss * weight_list[task_index].float() * frame_is_train)
                ) / torch.maximum(torch.sum(weight_list[task_index].float() * frame_is_train), torch.tensor(1.0))

                entropy_loss_list.append(temp_entropy_loss)
                current_entropy_loss_index = current_entropy_loss_index + 1
            else:
                temp_entropy_loss = torch.tensor(0.0)
                entropy_loss_list.append(temp_entropy_loss)

        self.entropy_cost = torch.tensor(0.0)
        for entropy_element in entropy_loss_list:
            self.entropy_cost = self.entropy_cost + entropy_element

        self.entropy_cost_list = entropy_loss_list

        self.loss = self.value_cost + self.policy_cost + self.var_beta * self.entropy_cost

        return self.loss, [
            self.loss,
            [self.value_cost, self.policy_cost, self.entropy_cost],
        ]

    def set_train_mode(self):
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.train()

    def set_eval_mode(self):
        self.lstm_time_steps = 1
        self.eval()


def make_fc_layer(in_features: int, out_features: int, use_bias=True):
    fc_layer = nn.Linear(in_features, out_features, bias=use_bias)

    nn.init.orthogonal(fc_layer.weight)
    if use_bias:
        nn.init.zeros_(fc_layer.bias)

    return fc_layer


class MLP(nn.Module):
    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super(MLP, self).__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module("{0}_fc{1}".format(name, i + 1), fc_layer)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module("{0}_non_linear{1}".format(name, i + 1), non_linearity())

    def forward(self, data):
        return self.fc_layers(data)
