import cv2
import mediapipe as mp
import pygame
import numpy as np
import math
import random

# --- 1. 配置 ---
WIDTH, HEIGHT = 1280, 720
SWORD_COUNT = 300
FOV = 800

# 灵敏度控制 (0.1 = 慢, 0.3 = 适中, 0.8 = 极快锁定)
# 调大这个数字，跟随就会变得非常“硬”和快
FOLLOW_SPEED = 0.2

# 颜色表
COLORS = [
    (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 255, 100), (255, 50, 50)
]

# --- 2. 初始化 ---
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Direct Control - Hive Mind")
clock = pygame.time.Clock()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,  # 提高准确度
    min_tracking_confidence=0.8
)


# --- 3. 浮游炮剑类 ---
class HiveSword:
    def __init__(self):
        # 初始位置
        self.x, self.y, self.z = 0, 0, 1000

        # 阵列参数：每一把剑在球体上的固定位置
        # 我们用球坐标系生成一个球体阵列
        self.theta = random.uniform(0, math.pi * 2)  # 水平角度
        self.phi = random.uniform(0, math.pi)  # 垂直角度
        self.orbit_radius = random.uniform(150, 300)  # 离手的距离范围

        # 旋转速度 (让阵列自己在转动)
        self.spin_speed = random.uniform(0.02, 0.05)

        # 外观
        self.color = random.choice(COLORS)
        self.length = random.randint(30, 80)
        self.thickness = random.randint(2, 4)

    def update(self, hand_x, hand_y, hand_z, is_fist, is_open):
        # --- A. 计算目标位置 (Target Calculation) ---

        # 1. 阵列自转
        self.theta += self.spin_speed

        # 2. 状态控制半径
        current_radius = self.orbit_radius
        if is_fist:
            current_radius = 50  # 握拳：极度收缩，像蓄能球
        elif is_open:
            current_radius = 500  # 张手：瞬间炸开/扩散

        # 3. 计算在手旁边的目标坐标 (球坐标转直角坐标)
        # 目标 = 手的位置 + 偏移量
        offset_x = current_radius * math.sin(self.phi) * math.cos(self.theta)
        offset_y = current_radius * math.sin(self.phi) * math.sin(self.theta)
        offset_z = current_radius * math.cos(self.phi)

        target_x = hand_x + offset_x
        target_y = hand_y + offset_y
        target_z = hand_z + offset_z

        # --- B. 运动控制 (Lerp) - 核心修改 ---
        # 不使用物理加速度，直接按百分比逼近目标
        # 这种算法没有惯性，只有平滑的“吸附感”

        self.x += (target_x - self.x) * FOLLOW_SPEED
        self.y += (target_y - self.y) * FOLLOW_SPEED
        self.z += (target_z - self.z) * FOLLOW_SPEED

        # 限制Z轴防止穿模
        if self.z < 100: self.z = 100

    def draw(self, surface):
        if self.z < 1: return

        scale = FOV / self.z
        cx, cy = WIDTH / 2, HEIGHT / 2

        # 头部屏幕坐标
        sx = int(self.x * scale + cx)
        sy = int(self.y * scale + cy)

        # 尾部计算：为了让它看起来像围绕中心旋转
        # 尾部指向旋转的反方向，或者指向圆心
        # 这里为了酷炫，我们让它指向圆心 (刺猬状/光芒状)

        # 简单的长条：根据刚才的运动增量画尾巴 (Motion Blur)
        # 这里我们用一种更帅的画法：总是指向圆心 (Look At Center)
        # 但为了保留你喜欢的长条感，我们沿切线方向画

        tail_len = self.length
        # 简单的拖尾算法：利用旋转角度的反方向
        tx = self.x + math.sin(self.theta) * tail_len
        ty = self.y - math.cos(self.theta) * tail_len
        tz = self.z  # Z轴简单处理

        tail_scale = FOV / tz
        ex = int(tx * tail_scale + cx)
        ey = int(ty * tail_scale + cy)

        if not (0 <= sx < WIDTH and 0 <= sy < HEIGHT): return

        # 绘制
        pygame.draw.line(surface, self.color, (sx, sy), (ex, ey), int(self.thickness * scale))
        pygame.draw.circle(surface, (255, 255, 255), (sx, sy), int(2 * scale))


# --- 4. 主程序 ---
def main():
    cap = cv2.VideoCapture(0)
    swords = [HiveSword() for _ in range(SWORD_COUNT)]

    # 手部坐标平滑
    hx, hy, hz = 0, 0, 1000

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return

        # 1. 视觉处理
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # 2. 控制逻辑
        is_fist = False
        is_open = False
        has_hand = False

        target_hx, target_hy = 0, 0

        if results.multi_hand_landmarks:
            has_hand = True
            lm = results.multi_hand_landmarks[0].landmark

            # 映射屏幕坐标
            # 中心点定在掌心 (索引9)
            raw_x = (lm[9].x - 0.5) * WIDTH * 2.5  # 乘系数让手移动范围覆盖全屏
            raw_y = (lm[9].y - 0.5) * HEIGHT * 2.5

            # 简单的深度估算 (手越大越近)
            # 比较手腕(0)到中指根(9)的距离
            hand_size = math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y)
            target_hz = 1500 - (hand_size * 2000)  # 手越近(size大)，z越小

            target_hx, target_hy = raw_x, raw_y

            # 手势判定
            # 握拳：指尖(8)到掌心(0)距离极短
            tip_dist = math.hypot(lm[8].x - lm[0].x, lm[8].y - lm[0].y)
            # 张手：小指(20)高于关节(18)
            pinky_up = lm[20].y < lm[18].y

            if tip_dist < 0.25:
                is_fist = True
            elif pinky_up and tip_dist > 0.3:
                is_open = True

        else:
            # 没手时回正
            target_hx, target_hy = 0, 0
            target_hz = 1500

        # 平滑手部坐标 (让手的中心不抖动，但跟手依然要快)
        hx += (target_hx - hx) * 0.3
        hy += (target_hy - hy) * 0.3
        hz += (target_hz - hz) * 0.1

        # 3. 绘制
        screen.fill((0, 0, 0))  # 纯黑

        for sword in swords:
            sword.update(hx, hy, hz, is_fist, is_open)
            sword.draw(screen)

        # 绘制手部核心 (Energy Core) - 让你知道手在哪里
        if has_hand:
            cx = int(hx * (FOV / hz) + WIDTH / 2)
            cy = int(hy * (FOV / hz) + HEIGHT / 2)

            # 核心颜色随状态变
            if is_fist:
                core_col = (255, 255, 0)  # 黄
            elif is_open:
                core_col = (255, 0, 0)  # 红
            else:
                core_col = (0, 255, 255)  # 青

            pygame.draw.circle(screen, core_col, (cx, cy), 10)
            pygame.draw.circle(screen, core_col, (cx, cy), 30, 1)

        pygame.display.flip()
        clock.tick(60)

    cap.release()
    pygame.quit()


if __name__ == "__main__":
    main()