import torch
import torch.nn as nn

"""
Debug 高手试炼场
任务：找出导致模型无法训练、NaN 爆炸或数据错乱的元凶。
注意：这些代码都能跑通，不会报错！你需要发现“不报错的错误”。
"""


def boss_1_the_broken_chain():
    print("\n=== Boss 1: 断裂的锁链 (梯度消失) ===")
    # 场景：写了一个很复杂的处理流程，但是 Loss 怎么都不降。
    # 你的任务：找出梯度是在哪里断掉的。

    # 模拟一个可学习的参数 (比如变换矩阵)
    transform_matrix = torch.randn(3, 3, requires_grad=True)
    points = torch.randn(4, 10, 3)  # (B, N, 3)
    target = torch.randn(4, 10, 3)

    print("Step 1: 初始梯度:", transform_matrix.grad)

    # --- 前向传播过程 ---
    # 1. 矩阵乘法
    rotated = torch.matmul(points, transform_matrix)

    # 2. 这里的 Bug 极其隐蔽，常出现在只想“临时处理一下数据”时
    # [Debug 提示]: 在这一行下面打断点。
    # 检查 rotated 的属性 `grad_fn`。如果不为 None，说明连着线。
    # 检查 processed 的属性 `grad_fn`。如果是 None，说明链条断了。

    # --- 危险区域 ---
    # 开发者想把数据归一化，为了防止除0，先转成 numpy 处理了一下（模拟复杂操作）
    temp_data = rotated.detach().cpu().numpy()
    processed = torch.from_numpy(temp_data) / (torch.abs(torch.from_numpy(temp_data)).max() + 1e-6)
    processed.requires_grad = True  # 开发者以为加上这行就能恢复梯度
    # ----------------

    # 3. 计算 Loss
    loss = nn.MSELoss()(processed, target)

    # 4. 反向传播
    loss.backward()

    # [验证点]: 看看 transform_matrix 有没有梯度？
    print("Step 2: 反向传播后的梯度:", transform_matrix.grad)

    if transform_matrix.grad is None or transform_matrix.grad.sum() == 0:
        print("❌ 失败！梯度断了，参数永远不会更新。")
    else:
        print("✅ 成功！链条完整。")


def boss_2_the_nan_assassin():
    print("\n=== Boss 2: NaN 刺客 (数值不稳) ===")
    # 场景：训练跑了1000个batch都很好，突然在一个瞬间 Loss 变成了 NaN。
    # 你的任务：找出导致 NaN 的数学陷阱。

    # 模拟网络的输出 logits
    logits = torch.tensor([[-10.0, 5.0, 10.0],
                           [0.0, 0.0, 0.0]])

    # 模拟一个很极端的输入，比如归一化后的距离
    # 注意：距离有时候会是 0
    distances = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)

    # --- 危险区域 ---
    # 我们想求距离的平方根作为特征
    # [Debug 提示]: 对 distances 求导时，sqrt(x) 的导数是 1/(2*sqrt(x))
    # 如果 x=0，导数是多少？
    feat = torch.sqrt(distances)

    # 我们自定义一个 Loss
    loss = feat.sum()
    loss.backward()
    # ----------------

    print("输入距离:", distances)
    print("距离的梯度:", distances.grad)

    if torch.isnan(distances.grad).any():
        print("❌ 失败！梯度里出现了 NaN，模型已暴毙。")
    else:
        print("✅ 成功！数值稳定。")


def boss_3_the_view_trap():
    print("\n=== Boss 3: View 的视觉欺诈 (内存排布) ===")
    # 场景：这是 3D/CV 领域最经典、最可怕的 Bug。
    # 把图片或点云 reshape 错了，数据变成了马赛克，但程序依然能跑。

    # 假设我们有一张图 (Batch=1, Channels=3, H=2, W=2)
    # 为了简单，我们手动构造一个很有规律的数据
    # R通道全1，G通道全2，B通道全3
    img = torch.zeros(1, 3, 2, 2)
    img[:, 0, :, :] = 1  # R
    img[:, 1, :, :] = 2  # G
    img[:, 2, :, :] = 3  # B

    print("原始数据 (1, 3, 2, 2):")
    print(img)

    # 现在的任务是：把 Channel 移到最后去 -> (1, 2, 2, 3)
    # 这是常见的操作，比如为了送入 matplotlib 显示，或者某些 Linear 层要求

    # --- 危险区域 ---
    # 错误做法：直接用 view (也就是 reshape)
    # [Debug 提示]:
    # 1. 运行到这里，看 wrong_transform 里的第一个像素 (0,0) 位置的值。
    #    它应该是 [1, 2, 3] (RGB)，但你会发现它是 [1, 1, 1]。
    # 2. 为什么？因为 view 只是按顺序把内存里的数字切块，它不懂“RGB”在一起。
    wrong_transform = img.view(1, 2, 2, 3)
    # ----------------

    # 正确做法应该是 permute
    correct_transform = img.permute(0, 2, 3, 1)

    print("\n错误的变换 (View):")
    print(wrong_transform)
    print("\n正确的变换 (Permute):")
    print(correct_transform)

    # 验证第一个像素
    pixel_00_wrong = wrong_transform[0, 0, 0]
    if torch.equal(pixel_00_wrong, torch.tensor([1., 2., 3.])):
        print("✅ 奇迹发生了？(不可能)")
    else:
        print(f"❌ 失败！第一个像素变成了 {pixel_00_wrong.tolist()}，而不是 [1, 2, 3]。图片已经花屏了。")


if __name__ == "__main__":
    # 建议一个个开，这都是深坑

    boss_1_the_broken_chain()
    # boss_2_the_nan_assassin()
    # boss_3_the_view_trap()