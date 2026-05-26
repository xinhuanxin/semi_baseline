#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


class GameConfig:
    # Set the weight of each reward item and use it in reward_manager
    # 设置各个回报项的权重，在reward_manager中使用
    REWARD_WEIGHT_DICT = {
        "hp_point": 1.5,
        "tower_hp_point": 8.0,
        "money": 0.006,
        "exp": 0.006,
        "ep_rate": 0.6,
        "death": -1.0,
        "kill": 1.2,
        "last_hit": 0.4,
        "forward": 0.01,
        "crab_kill": 0.7,
        "crab_vision": 0.3,
        "skill_hit_hero": 0.3,
        "skill2atk_combo": 0.25,
        "push_with_minion": 2.0,
    }
    # Time decay factor, used in reward_manager
    # 时间衰减因子，在reward_manager中使用
    TIME_SCALE_ARG = 8000
    # Model save interval configuration, used in workflow
    # 模型保存间隔配置，在workflow中使用
    MODEL_SAVE_INTERVAL = 1800


# Dimension configuration, used when building the model
# 维度配置，构建模型时使用
class DimConfig:
    DIM_OF_FEATURE = [359]


# Configuration related to model and algorithms used
# 模型和算法使用的相关配置
class Config:
    NETWORK_NAME = "network"
    LSTM_TIME_STEPS = 16
    GRU_UNIT_SIZE = 592
    DATA_SPLIT_SHAPE = [
        359 + 85,   # 0: seri_vec (feature + legal_action)
        1,          # 1: reward
        1,          # 2: advantage
        1,          # 3: label_0 (which_button)
        1,          # 4: label_1 (move_x)
        1,          # 5: label_2 (move_z)
        1,          # 6: label_3 (skill_x)
        1,          # 7: label_4 (skill_z)
        1,          # 8: label_5 (target)
        12,         # 9: old_prob_0 (12 classes)
        16,         # 10: old_prob_1
        16,         # 11: old_prob_2
        16,         # 12: old_prob_3
        16,         # 13: old_prob_4
        9,          # 14: old_prob_5 (9 target classes)
        6,          # 15: sub_action (6 dims per frame)
        1,          # 16: is_train
        1,          # 17: weight_0
        1,          # 18: weight_1
        1,          # 19: weight_2
        1,          # 20: weight_3
        1,          # 21: weight_4
        1,          # 22: weight_5
        GRU_UNIT_SIZE,  # 23: lstm_hidden
    ]
    SERI_VEC_SPLIT_SHAPE = [(359,), (85,)]
    INIT_LEARNING_RATE_START = 1.2e-3
    TARGET_LR = 1e-4
    TARGET_STEP = 5000
    BETA_START = 0.03
    BETA_END = 0.005
    BETA_DECAY_STEPS = 20000
    LOG_EPSILON = 1e-6

    # Entropy adaptive beta parameters (方案C — 加速收敛)
    # 熵自适应beta参数
    TARGET_ENTROPY = 7.0
    P0_ADAPTIVE_UP_RATE = 0.02
    P0_ADAPTIVE_DOWN_RATE = 0.1
    P0_BETA_MAX = 0.08
    P0_BETA_MIN = 0.0001
    P0_MAX_UP_RATE = 0.3
    P0_MAX_DOWN_RATE = 1.5
    # The target head has 9 classes; the raw environment legal mask for that head is 12 x 9 = 108.
    LABEL_SIZE_LIST = [12, 16, 16, 16, 16, 9]
    IS_REINFORCE_TASK_LIST = [
        True,
        True,
        True,
        True,
        True,
        True,
    ]

    CLIP_PARAM = 0.2

    MIN_POLICY = 0.00001

    TARGET_EMBED_DIM = 32

    data_shapes = [
        [(359 + 85) * 16],  # 0: seri_vec (feature + legal_action) × 16 frames = 7104
        [16],   # 1: reward × 16
        [16],   # 2: advantage × 16
        [16],   # 3: label_0 (which_button)
        [16],   # 4: label_1 (move_x)
        [16],   # 5: label_2 (move_z)
        [16],   # 6: label_3 (skill_x)
        [16],   # 7: label_4 (skill_z)
        [16],   # 8: label_5 (target)
        [192],  # 9: old_prob_0 (12 × 16)
        [256],  # 10: old_prob_1 (16 × 16)
        [256],  # 11: old_prob_2 (16 × 16)
        [256],  # 12: old_prob_3 (16 × 16)
        [256],  # 13: old_prob_4 (16 × 16)
        [144],  # 14: old_prob_5 (9 × 16)
        [96],   # 15: sub_action (6 × 16)
        [16],   # 16: is_train × 16
        [16],   # 17: weight_0 × 16
        [16],   # 18: weight_1 × 16
        [16],   # 19: weight_2 × 16
        [16],   # 20: weight_3 × 16
        [16],   # 21: weight_4 × 16
        [16],   # 22: weight_5 × 16
        [592],  # 23: lstm_hidden (frame-independent)
    ]

    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()
    LEGAL_ACTION_SIZE_LIST[-1] = LEGAL_ACTION_SIZE_LIST[-1] * LEGAL_ACTION_SIZE_LIST[0]

    GAMMA = 0.995
    LAMDA = 0.95

    USE_GRAD_CLIP = True
    GRAD_CLIP_RANGE = 0.5

    # The input dimension of samples on the learner from Reverb varies depending on the algorithm used.
    # learner上reverb样本的输入维度, 注意不同的算法维度不一样
    # SAMPLE_DIM = sum(frame-dependent per-frame dims) * LSTM_TIME_STEPS + lstm_hidden_dim
    SAMPLE_DIM = sum(DATA_SPLIT_SHAPE[:-1]) * LSTM_TIME_STEPS + DATA_SPLIT_SHAPE[-1]
