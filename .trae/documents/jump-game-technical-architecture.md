## 1. 架构设计

```mermaid
graph TD
  A[用户浏览器] --> B[React前端应用]
  B --> C[游戏引擎模块]
  B --> D[物理引擎模块]
  B --> E[渲染引擎模块]
  C --> F[游戏状态管理]
  D --> G[碰撞检测系统]
  E --> H[动画渲染系统]

  subgraph "前端层"
    B
    C
    D
    E
  end

  subgraph "游戏核心模块"
    F
    G
    H
  end
```

## 2. 技术栈描述

- **前端框架**: React@18 + TypeScript@5
- **样式方案**: TailwindCSS@3 + CSS Modules
- **构建工具**: Vite@5
- **状态管理**: React Hooks (useState, useEffect, useReducer)
- **动画库**: Framer Motion@10
- **数学库**: 自定义物理引擎算法

## 3. 路由定义

| 路由路径 | 页面用途 |
|---------|---------|
| / | 开始页面，显示游戏标题和开始按钮 |
| /game | 游戏主页面，核心游戏逻辑和渲染 |
| /game-over | 游戏结束页面，显示分数和重新开始选项 |

## 4. 核心组件定义

### 4.1 游戏状态接口
```typescript
interface GameState {
  score: number;
  isPlaying: boolean;
  isGameOver: boolean;
  platforms: Platform[];
  player: Player;
  bestScore: number;
}

interface Player {
  x: number;
  y: number;
  velocityX: number;
  velocityY: number;
  isJumping: boolean;
  size: number;
}

interface Platform {
  x: number;
  y: number;
  width: number;
  height: number;
  color: string;
}

interface JumpPower {
  power: number;
  maxPower: number;
  isCharging: boolean;
}
```

### 4.2 游戏控制接口
```typescript
interface GameControls {
  startGame: () => void;
  jump: (power: number, angle: number) => void;
  restartGame: () => void;
  pauseGame: () => void;
  resumeGame: () => void;
}

interface PhysicsEngine {
  calculateTrajectory: (startX: number, startY: number, power: number, angle: number) => TrajectoryPoint[];
  checkCollision: (player: Player, platform: Platform) => boolean;
  applyGravity: (player: Player, deltaTime: number) => Player;
}

interface TrajectoryPoint {
  x: number;
  y: number;
  time: number;
}
```

## 5. 游戏架构设计

```mermaid
graph TD
  A[游戏主组件] --> B[游戏循环管理器]
  A --> C[物理引擎服务]
  A --> D[渲染引擎服务]
  A --> E[输入处理服务]
  
  B --> F[状态更新循环]
  B --> G[渲染循环]
  
  C --> H[碰撞检测]
  C --> I[物理计算]
  
  D --> J[角色渲染]
  D --> K[平台渲染]
  D --> L[特效渲染]
  
  E --> M[触摸事件]
  E --> N[点击事件]
  E --> O[键盘事件]

  subgraph "游戏核心服务"
    B
    C
    D
    E
  end

  subgraph "渲染子系统"
    J
    K
    L
  end

  subgraph "物理子系统"
    H
    I
  end
```

## 6. 游戏物理引擎算法

### 6.1 跳跃轨迹计算
```typescript
// 抛物线运动方程
function calculateJumpTrajectory(
  startX: number,
  startY: number,
  power: number,
  angle: number,
  gravity: number = 0.5
): TrajectoryPoint[] {
  const trajectory: TrajectoryPoint[] = [];
  const velocityX = power * Math.cos(angle);
  const velocityY = power * Math.sin(angle);
  
  for (let t = 0; t < 100; t += 0.1) {
    const x = startX + velocityX * t;
    const y = startY - (velocityY * t - 0.5 * gravity * t * t);
    
    if (y > 1000) break; // 超出屏幕范围
    
    trajectory.push({ x, y, time: t });
  }
  
  return trajectory;
}
```

### 6.2 碰撞检测算法
```typescript
function checkPlatformCollision(
  player: Player,
  platform: Platform
): boolean {
  // AABB碰撞检测
  const playerLeft = player.x - player.size / 2;
  const playerRight = player.x + player.size / 2;
  const playerTop = player.y - player.size / 2;
  const playerBottom = player.y + player.size / 2;
  
  const platformLeft = platform.x;
  const platformRight = platform.x + platform.width;
  const platformTop = platform.y;
  const platformBottom = platform.y + platform.height;
  
  return (
    playerLeft < platformRight &&
    playerRight > platformLeft &&
    playerTop < platformBottom &&
    playerBottom > platformTop &&
    player.velocityY > 0 // 只在下落时检测
  );
}
```

## 7. 平台生成算法

### 7.1 随机平台生成
```typescript
function generateRandomPlatforms(
  count: number,
  startX: number,
  startY: number
): Platform[] {
  const platforms: Platform[] = [];
  let currentX = startX;
  let currentY = startY;
  
  for (let i = 0; i < count; i++) {
    const distance = 80 + Math.random() * 120; // 80-200像素距离
    const heightDiff = -20 + Math.random() * 40; // -20到+20像素高度差
    const width = 60 + Math.random() * 40; // 60-100像素宽度
    
    currentX += distance;
    currentY += heightDiff;
    
    platforms.push({
      x: currentX,
      y: currentY,
      width: width,
      height: 20,
      color: getRandomPlatformColor()
    });
  }
  
  return platforms;
}
```

## 8. 动画和特效系统

### 8.1 跳跃动画
```typescript
interface JumpAnimation {
  startTime: number;
  duration: number;
  startScale: number;
  endScale: number;
  easing: string;
}

function createJumpAnimation(): JumpAnimation {
  return {
    startTime: Date.now(),
    duration: 300,
    startScale: 1.0,
    endScale: 1.2,
    easing: 'ease-out'
  };
}
```

### 8.2 粒子特效
```typescript
interface Particle {
  x: number;
  y: number;
  velocityX: number;
  velocityY: number;
  life: number;
  maxLife: number;
  color: string;
  size: number;
}

function createLandingParticles(
  x: number,
  y: number,
  count: number = 8
): Particle[] {
  const particles: Particle[] = [];
  
  for (let i = 0; i < count; i++) {
    const angle = (Math.PI * 2 * i) / count;
    const speed = 2 + Math.random() * 3;
    
    particles.push({
      x: x,
      y: y,
      velocityX: Math.cos(angle) * speed,
      velocityY: Math.sin(angle) * speed,
      life: 30,
      maxLife: 30,
      color: '#FFD700',
      size: 3 + Math.random() * 2
    });
  }
  
  return particles;
}
```