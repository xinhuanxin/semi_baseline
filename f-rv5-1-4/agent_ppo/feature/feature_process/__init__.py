#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import math

from agent_ppo.feature.feature_process.hero_process import HeroProcess
from agent_ppo.feature.feature_process.organ_process import OrganProcess
from agent_ppo.feature.feature_process.soldier_process import SoldierProcess
from agent_ppo.feature.feature_process.crab_process import CrabProcess
from agent_ppo.feature.feature_process.rune_process import RuneProcess
from agent_ppo.feature.feature_process.bullet_process import BulletProcess


class FeatureProcess:
    def __init__(self, camp):
        self.camp = camp
        self.hero_process = HeroProcess(camp)
        self.organ_process = OrganProcess(camp)
        self.soldier_process = SoldierProcess(camp)
        self.crab_process = CrabProcess(camp)
        self.rune_process = RuneProcess(camp)
        self.bullet_process = BulletProcess(camp)
        # 缓存上一帧数据，用于计算帧间差分特征
        self.prev_frame_data = None

    def reset(self, camp):
        self.camp = camp
        self.hero_process = HeroProcess(camp)
        self.organ_process = OrganProcess(camp)
        self.soldier_process = SoldierProcess(camp)
        self.crab_process = CrabProcess(camp)
        self.rune_process = RuneProcess(camp)
        self.bullet_process = BulletProcess(camp)
        self.prev_frame_data = None

    def process_organ_feature(self, frame_state):
        return self.organ_process.process_vec_organ(frame_state)

    def process_hero_feature(self, frame_state):
        return self.hero_process.process_vec_hero(frame_state)

    def process_feature(self, observation):
        frame_state = observation["frame_state"]

        main_camp_hero_vector_feature = self.process_hero_feature(frame_state)
        organ_feature = self.process_organ_feature(frame_state)
        rune_feature = self.rune_process.process_vec_rune(frame_state)
        soldier_feature = self.soldier_process.process_vec_soldier(frame_state)
        crab_feature = self.crab_process.process_vec_crab(frame_state)
        bullet_feature = self.bullet_process.process_vec_bullet(frame_state)

        feature = (
            main_camp_hero_vector_feature
            + organ_feature
            + rune_feature
            + soldier_feature
            + crab_feature
            + bullet_feature
        )

        # 帧间差分特征（7维），为 LSTM 提供速度感/趋势感知
        diff_feature = self._compute_diff_feature(frame_state)
        feature = feature + diff_feature

        # 缓存当前帧数据供下一帧使用
        self._cache_frame(frame_state)

        return feature

    def _get_hero_positions(self, frame_state):
        """从 frame_state 中提取己方和敌方英雄的位置、血量"""
        hero_states = frame_state.get("hero_states", [])
        my_hero = None
        enemy_hero = None
        for hero in hero_states:
            if hero.get("camp") == self.camp:
                my_hero = hero
            else:
                enemy_hero = hero
        return my_hero, enemy_hero

    def _extract_frame_data(self, frame_state):
        """提取用于差分计算的原始帧数据"""
        my_hero, enemy_hero = self._get_hero_positions(frame_state)
        data = {}
        if my_hero and my_hero.get("hp", 0) > 0:
            loc = my_hero.get("location", {})
            data["hero_x"] = float(loc.get("x", 0))
            data["hero_z"] = float(loc.get("z", 0))
            data["hero_hp_rate"] = float(my_hero.get("hp", 0)) / max(float(my_hero.get("max_hp", 1)), 1.0)
        else:
            data["hero_x"] = 0.0
            data["hero_z"] = 0.0
            data["hero_hp_rate"] = 0.0

        if enemy_hero and enemy_hero.get("hp", 0) > 0:
            loc = enemy_hero.get("location", {})
            data["enemy_x"] = float(loc.get("x", 0))
            data["enemy_z"] = float(loc.get("z", 0))
            data["enemy_hp_rate"] = float(enemy_hero.get("hp", 0)) / max(float(enemy_hero.get("max_hp", 1)), 1.0)
        else:
            data["enemy_x"] = 0.0
            data["enemy_z"] = 0.0
            data["enemy_hp_rate"] = 0.0

        # 双方距离
        dx = data["hero_x"] - data["enemy_x"]
        dz = data["hero_z"] - data["enemy_z"]
        data["dist"] = math.sqrt(dx * dx + dz * dz)

        return data

    def _compute_diff_feature(self, frame_state):
        """计算帧间差分特征，共7维。第一帧或无上一帧数据时填0"""
        cur_data = self._extract_frame_data(frame_state)

        if self.prev_frame_data is None:
            return [0.0] * 7

        prev = self.prev_frame_data

        # 位移差分，除以200做归一化后截断到[-1, 1]
        hero_dx = max(-1.0, min(1.0, (cur_data["hero_x"] - prev["hero_x"]) / 200.0))
        hero_dz = max(-1.0, min(1.0, (cur_data["hero_z"] - prev["hero_z"]) / 200.0))
        enemy_dx = max(-1.0, min(1.0, (cur_data["enemy_x"] - prev["enemy_x"]) / 200.0))
        enemy_dz = max(-1.0, min(1.0, (cur_data["enemy_z"] - prev["enemy_z"]) / 200.0))

        # 血量变化率差分，已在[-1,1]范围
        hero_dhp = max(-1.0, min(1.0, cur_data["hero_hp_rate"] - prev["hero_hp_rate"]))
        enemy_dhp = max(-1.0, min(1.0, cur_data["enemy_hp_rate"] - prev["enemy_hp_rate"]))

        # 距离变化差分，除以200后截断到[-1, 1]
        d_dist = max(-1.0, min(1.0, (cur_data["dist"] - prev["dist"]) / 200.0))

        return [hero_dx, hero_dz, enemy_dx, enemy_dz, hero_dhp, enemy_dhp, d_dist]

    def _cache_frame(self, frame_state):
        """缓存当前帧原始数据"""
        self.prev_frame_data = self._extract_frame_data(frame_state)
