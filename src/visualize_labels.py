# visualize_labels.py
import json
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# 动作类别配色（可自定义）
ACTION_COLORS = {
    "idle": "#f0f0f0",
    "grasp": "#ff6b6b",
    "release": "#4ecdc4",
    "move": "#45b7d1",
    # "approaching/leaving object": "#f9ca24",
    "other": "#a55eea",
}

# 用于图例的规范动作顺序（避免乱序）
ACTION_ORDER = [
    "grasp",
    "release",
    # "carrying object",
    # "approaching/leaving object",
    "move",
    "other",
    "idle"
]

def load_label_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def extract_segments(data, arm_key):
    """提取连续相同 (label, direction) 的段"""
    if not data:
        return []
    segments = []
    current_label, current_dir = data[0][arm_key]
    start = 0
    for i in range(1, len(data)):
        label, direction = data[i][arm_key]
        if label != current_label or direction != current_dir:
            segments.append((start, i - 1, current_label, current_dir))
            current_label, current_dir = label, direction
            start = i
    segments.append((start, len(data) - 1, current_label, current_dir))
    return segments

def plot_arm(ax, segments, total_frames, arm_name, action_colors):
    ax.set_ylim(0, 1)
    ax.set_xlim(0, total_frames - 1)
    ax.set_ylabel(arm_name, fontsize=12, fontweight='bold')
    ax.set_yticks([])
    ax.tick_params(axis='x', labelsize=9)
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)

    # 绘制每个段
    for start, end, label, direction in segments:
        width = end - start + 1
        color = action_colors.get(label, "#cccccc")
        rect = patches.Rectangle(
            (start, 0), width, 1,
            linewidth=0.5,
            facecolor=color,
            edgecolor='black',
            alpha=0.85
        )
        ax.add_patch(rect)

        # 仅当有方向时才显示文字
        if direction and direction.strip():
            mid = (start + end) / 2
            ax.text(
                mid, 0.5, direction,
                ha='center', va='center',
                fontsize=8.5,
                fontweight='bold',
                color='black',
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7)
            )

def create_legend(ax, action_colors, action_order):
    """在指定 axes 上创建统一图例"""
    legend_elements = []
    for action in action_order:
        if action in action_colors:
            label_display = action
            # 可选：美化显示名
            display_map = {
                "carrying object": "Carrying",
                "approaching/leaving object": "Approaching/Leaving",
                "idle": "Idle",
                "grasp": "Grasp",
                "release": "Release",
                "other": "Other"
            }
            legend_elements.append(
                patches.Patch(facecolor=action_colors[action], edgecolor='black', label=display_map.get(action, action))
            )
    ax.legend(handles=legend_elements, loc='center', ncol=len(legend_elements), fontsize=10)
    ax.axis('off')  # 隐藏坐标轴

def main():
    parser = argparse.ArgumentParser(description="Visualize arm action labels with legend and clean direction labels.")
    parser.add_argument("--input", required=True, help="Path to the labeled JSON file")
    parser.add_argument("--output", help="Path to save the visualization image (e.g., labels_viz.png)")
    parser.add_argument("--show", action="store_true", help="Show plot in window")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Input file not found: {args.input}")
        return

    data = load_label_data(args.input)
    total_frames = len(data)

    left_segments = extract_segments(data, "left_arm")
    right_segments = extract_segments(data, "right_arm")

    # 创建图形：3 行，中间两行为左右臂，第3行为图例
    fig = plt.figure(figsize=(18, 7))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.2], hspace=0.3)
    
    ax_left = fig.add_subplot(gs[0])
    ax_right = fig.add_subplot(gs[1], sharex=ax_left)
    ax_legend = fig.add_subplot(gs[2])

    fig.suptitle("Arm Action Label Visualization", fontsize=16, fontweight='bold')

    plot_arm(ax_left, left_segments, total_frames, "Left Arm", ACTION_COLORS)
    plot_arm(ax_right, right_segments, total_frames, "Right Arm", ACTION_COLORS)
    create_legend(ax_legend, ACTION_COLORS, ACTION_ORDER)

    ax_right.set_xlabel("Frame Index", fontsize=12)

    # ✅ 移除 plt.tight_layout()，改用 figure-level 调整（可选）
    # 或者完全依赖 gridspec + bbox_inches='tight' 保存
    # 这里我们只调整顶部留出 suptitle 空间
    fig.subplots_adjust(top=0.92)  # 为 suptitle 留空间

    # ✅ 不再调用 plt.tight_layout()

    # 保存或显示
    if args.output:
        plt.savefig(args.output, dpi=200, bbox_inches='tight')
        print(f"Visualization saved to: {args.output}")
    elif not args.show:
        default_out = os.path.splitext(args.input)[0] + "_viz.png"
        plt.savefig(default_out, dpi=200, bbox_inches='tight')
        print(f"Visualization saved to: {default_out}")

    if args.show:
        plt.show()

if __name__ == "__main__":
    main()