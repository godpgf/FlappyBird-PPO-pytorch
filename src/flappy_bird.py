from collections import deque
from itertools import cycle
from numpy.random import randint
from pygame import Rect, init, time, display
from pygame.event import pump
from pygame.image import load
from pygame.surfarray import array3d, pixels_alpha
from pygame.transform import rotate
import numpy as np
import matplotlib.pyplot as plt
import os
print(os.getcwd())

from  src.utils import pre_processing
import torch



class FlappyBird(object):
    init()
    fps_clock = time.Clock()
    screen_width = 288
    screen_height = 512
    screen = display.set_mode((screen_width, screen_height))
    display.set_caption('Deep Q-Network Flappy Bird')
    base_image = load('assets/sprites/base.png').convert_alpha()
    background_image = load('assets/sprites/background-black.png').convert()

    pipe_images = [rotate(load('assets/sprites/pipe-green.png').convert_alpha(), 180),
                   load('assets/sprites/pipe-green.png').convert_alpha()]
    bird_images = [load('assets/sprites/redbird-upflap.png').convert_alpha(),
                   load('assets/sprites/redbird-midflap.png').convert_alpha(),
                   load('assets/sprites/redbird-downflap.png').convert_alpha()]
    # number_images = [load('assets/sprites/{}.png'.format(i)).convert_alpha() for i in range(10)]

    bird_hitmask = [pixels_alpha(image).astype(bool) for image in bird_images]
    pipe_hitmask = [pixels_alpha(image).astype(bool) for image in pipe_images]

    fps = 30
    pipe_gap_size = 100
    pipe_velocity_x = -4

    # parameters for bird（与对照 DQN-FlappyBird 一致）
    min_velocity_y = -8
    max_velocity_y = 10
    downward_speed = 1
    upward_speed = -7

    bird_index_generator = cycle([0, 1, 2, 1])
    image_size = 84
    def __init__(self, name="FlappyBird"):
        self.name = name
        display.set_caption(self.name)
        self.iter = self.bird_index = self.score = 0

        self.bird_width = self.bird_images[0].get_width()
        self.bird_height = self.bird_images[0].get_height()
        self.pipe_width = self.pipe_images[0].get_width()
        self.pipe_height = self.pipe_images[0].get_height()

        self.bird_x = int(self.screen_width / 5)
        self.bird_y = int((self.screen_height - self.bird_height) / 2)

        self.base_x = 0
        self.base_y = self.screen_height * 0.79
        self.base_shift = self.base_image.get_width() - self.background_image.get_width()

        pipes = [self.generate_pipe(), self.generate_pipe()]
        pipes[0]["x_upper"] = pipes[0]["x_lower"] = self.screen_width
        pipes[1]["x_upper"] = pipes[1]["x_lower"] = self.screen_width * 1.5
        self.pipes = pipes

        self.current_velocity_y = 0
        self.is_flapped = False
        # 连续 4 帧堆叠，提供运动信息（速度/加速度）
        self.frames = deque(maxlen=4)

    def generate_pipe(self):
        x = self.screen_width + 10
        gap_y = randint(2, 10) * 10 + int(self.base_y / 5)
        return {"x_upper": x, "y_upper": gap_y - self.pipe_height, "x_lower": x, "y_lower": gap_y + self.pipe_gap_size}

    def is_collided(self):
        # 检测小鸟是否撞到地面（底座）
        if self.bird_height + self.bird_y + 1 >= self.base_y:
            return True
        bird_bbox = Rect(self.bird_x, self.bird_y, self.bird_width, self.bird_height)
        # 先收集全部水管包围盒，再统一粗判（避免第一根不相交就提前 return False）
        pipe_boxes = []
        for pipe in self.pipes:
            pipe_boxes.append(Rect(pipe["x_upper"], pipe["y_upper"], self.pipe_width, self.pipe_height))
            pipe_boxes.append(Rect(pipe["x_lower"], pipe["y_lower"], self.pipe_width, self.pipe_height))
        if bird_bbox.collidelist(pipe_boxes) == -1:
            return False
        # 包围盒相交后再用像素级 hitmask 细判是否真正碰到水管
        for i, pipe_box in enumerate(pipe_boxes):
            cropped_bbox = bird_bbox.clip(pipe_box)
            if cropped_bbox.width == 0 or cropped_bbox.height == 0:
                continue
            min_x1 = cropped_bbox.x - bird_bbox.x
            min_y1 = cropped_bbox.y - bird_bbox.y
            min_x2 = cropped_bbox.x - pipe_box.x
            min_y2 = cropped_bbox.y - pipe_box.y
            # pipe_boxes 按 [上, 下, 上, 下, ...] 排列，hitmask 索引为 i % 2
            pipe_mask = self.pipe_hitmask[i % 2]
            if np.any(self.bird_hitmask[self.bird_index][min_x1:min_x1 + cropped_bbox.width,
                   min_y1:min_y1 + cropped_bbox.height] * pipe_mask[min_x2:min_x2 + cropped_bbox.width,
                                                          min_y2:min_y2 + cropped_bbox.height]):
                return True
        return False

    def step(self, action):
        image, reward, terminal = self.next_frame(action)
        # 裁掉小鸟左侧无用区域 + 地面以下，再 resize 成 84x84 二值图
        # array3d 形状为 (W, H, C)；鸟 x 固定。裁起点略左于鸟身，留余量保住尾巴
        crop_x = max(0, self.bird_x - 8)
        image = pre_processing(
            image[crop_x:self.screen_width, :int(self.base_y)],
            self.image_size, self.image_size)

        image = torch.tensor(image)  # [1, 84, 84]

        # 开局或撞管/撞地重置后 frames 为空：用当前帧填满 4 槽
        if len(self.frames) == 0:
            for _ in range(4):
                self.frames.append(image)
        else:
            self.frames.append(image)

        state = torch.cat(list(self.frames), dim=0)[None, :, :, :]  # [1, 4, 84, 84]
        if torch.cuda.is_available():
            state = state.cuda()
        return state, reward, terminal

    def next_frame(self, action):
        pump()
        # 稠密存活奖励 +0.1；过管 +1；撞死 -5（对齐对照 DQN-FlappyBird）
        reward = 0.1
        terminal = False
        # action==1 表示扇翅起飞，给向上初速度
        if action == 1:
            self.current_velocity_y = self.upward_speed
            self.is_flapped = True

        # 穿过水管中心附近时得分
        bird_center_x = self.bird_x + self.bird_width / 2
        for pipe in self.pipes:
            pipe_center_x = pipe["x_upper"] + self.pipe_width / 2
            if pipe_center_x < bird_center_x < pipe_center_x + 4:
                self.score += 1
                reward = 1
                break

        # 更新小鸟翅膀动画帧与地面滚动位置
        if (self.iter + 1) % 3 == 0:
            self.bird_index = next(self.bird_index_generator)
            self.iter = 0
        self.base_x = -((-self.base_x + 100) % self.base_shift)

        # 更新小鸟竖直速度与位置（重力下落 / 扇翅上升）
        if self.current_velocity_y < self.max_velocity_y and not self.is_flapped:
            self.current_velocity_y += self.downward_speed
        if self.is_flapped:
            self.is_flapped = False
        # 下落时不超过地面：用 base_y 限制位移
        self.bird_y += min(self.current_velocity_y, self.base_y - self.bird_y - self.bird_height)
        # 碰到天花板：位置钳制到 y=0，不结束对局、不额外惩罚（与对照一致）
        if self.bird_y < 0:
            self.bird_y = 0

        # 更新水管水平位置，并按需生成/删除水管
        for pipe in self.pipes:
            pipe["x_upper"] += self.pipe_velocity_x
            pipe["x_lower"] += self.pipe_velocity_x
        if 0 < self.pipes[0]["x_lower"] < 5:
            self.pipes.append(self.generate_pipe())
        if self.pipes[0]["x_lower"] < -self.pipe_width:
            del self.pipes[0]
        # 撞到地面或水管：-5 惩罚，结束本局并重置环境
        if self.is_collided():
            terminal = True
            reward = -5
            self.__init__(self.name)

        # 绘制背景、地面、小鸟与水管，并返回当前画面
        self.screen.blit(self.background_image, (0, 0))
        self.screen.blit(self.base_image, (self.base_x, self.base_y))
        self.screen.blit(self.bird_images[self.bird_index], (self.bird_x, self.bird_y))
        for pipe in self.pipes:
            self.screen.blit(self.pipe_images[0], (pipe["x_upper"], pipe["y_upper"]))
            self.screen.blit(self.pipe_images[1], (pipe["x_lower"], pipe["y_lower"]))
        image = array3d(display.get_surface())
        display.update()
        # fps<=0 时不限帧，加快训练墙钟时间
        if self.fps > 0:
            self.fps_clock.tick(self.fps)
        return image, reward, terminal
