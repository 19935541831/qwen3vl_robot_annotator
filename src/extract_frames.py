# extract_frames.py
import cv2
import os
import argparse

def extract_frames(video_path: str, output_dir: str, start_frame: int = 0, max_frames: int = -1):
    """
    从视频中提取帧图像并保存为 frame_00000.jpg 格式
    
    Args:
        video_path: 输入视频路径
        output_dir: 输出图像目录（会自动创建）
        start_frame: 起始帧编号（默认 0）
        max_frames: 最大提取帧数（-1 表示全部）
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {fps:.2f}, Total frames: {total_frames}")
    
    frame_id = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_id < start_frame:
            frame_id += 1
            continue
            
        if max_frames > 0 and saved_count >= max_frames:
            break
            
        # 保存为 frame_00000.jpg 格式（5 位零填充）
        img_name = f"frame_{frame_id:05d}.jpg"
        img_path = os.path.join(output_dir, img_name)
        cv2.imwrite(img_path, frame)
        
        saved_count += 1
        frame_id += 1
    
    cap.release()
    print(f"Done. Saved {saved_count} frames to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract video frames as images")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("output_dir", help="Directory to save frames")
    parser.add_argument("--start", type=int, default=0, help="Start frame index (default: 0)")
    parser.add_argument("--max", type=int, default=-1, help="Max number of frames to extract (default: all)")
    
    args = parser.parse_args()
    
    extract_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        start_frame=args.start,
        max_frames=args.max
    )